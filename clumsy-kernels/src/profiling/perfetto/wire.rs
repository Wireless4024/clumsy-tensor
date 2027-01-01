//! Write just the non-interned TrackEvent subset of the Perfetto trace format.
//! Field numbers: <https://github.com/google/perfetto/tree/v60.0/protos/perfetto/trace>
//! Each Trace.packet is independent; no generated bindings or seekable output.
use super::{
    property,
    timeline::{
        Action,
        Lane,
        Slice,
        Timeline,
    },
};
use clumsy_gpu_driver::profiling::record;
use std::io::{
    self,
    Write,
};
use std::{
    borrow::Cow,
    collections::HashSet,
};

#[derive(Default)]
struct Message(Vec<u8>);

impl Message {
    fn varint(&mut self, mut value: u64) {
        while value >= 128 {
            self.0.push(value as u8 | 0x80);
            value >>= 7;
        }
        self.0.push(value as u8);
    }

    fn uint(&mut self, field: u64, value: u64) {
        self.varint(field << 3);
        self.varint(value);
    }

    fn fixed64(&mut self, field: u64, value: u64) {
        self.varint(field << 3 | 1);
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    fn bytes(&mut self, field: u64, bytes: &[u8]) {
        self.varint(field << 3 | 2);
        self.varint(bytes.len() as u64);
        self.0.extend_from_slice(bytes);
    }

    fn text(&mut self, field: u64, value: &str) {
        self.bytes(field, value.as_bytes());
    }
}

/// Reuse the three short buffers across packets, including across annotations.
#[derive(Default)]
struct Packet {
    header: Message,
    body: Message,
    detail: Message,
}

impl Packet {
    fn send(&mut self, out: &mut impl Write, field: u64) -> io::Result<()> {
        self.header.uint(10, 1); // trusted_packet_sequence_id
        self.header.bytes(field, &self.body.0);
        self.body.0.clear();
        self.body.varint(1 << 3 | 2); // Trace.packet
        self.body.varint(self.header.0.len() as u64);
        out.write_all(&self.body.0)?;
        out.write_all(&self.header.0)?;
        self.header.0.clear();
        self.body.0.clear();
        Ok(())
    }

    fn annotation(&mut self, key: &str, value: &str) {
        self.detail.text(10, key);
        self.detail.text(6, value);
        self.body.bytes(4, &self.detail.0);
        self.detail.0.clear();
    }

    fn properties(&mut self, entries: &[(Cow<'_, str>, Cow<'_, str>)]) {
        // Perfetto folds dots and brackets to underscores, then keeps only
        // the last annotation of a given name. Preserve collisions by index.
        let separators = ['.', '[', ']'];
        let mut seen = HashSet::new();
        for (i, (key, value)) in entries.iter().enumerate() {
            let name = if key.contains(separators) {
                Cow::Owned(key.replace(separators, "_"))
            } else {
                Cow::Borrowed(key.as_ref())
            };
            if matches!(name.as_ref(), "trace_id" | "span_id" | "parent_id" | "record")
                || name.starts_with("link_")
                || name.starts_with("property_")
                || !seen.insert(name)
            {
                self.annotation(&format!("property_{i}: {key}"), value);
            } else {
                self.annotation(key, value);
            }
        }
    }

    fn ids(&mut self, span: &fastrace::collector::SpanRecord) {
        self.annotation("trace_id", &format!("{:032x}", span.trace_id.0));
        self.annotation("span_id", &format!("{:016x}", span.span_id.0));
    }

    fn start(&mut self, slice: &Slice<'_>) {
        let span = slice.span;
        self.body.uint(9, if slice.end == slice.start { 3 } else { 1 }); // instant or slice begin
        if let Lane::Activity(..) = slice.lane {
            let kind = property(span, record::KIND).unwrap_or("activity");
            let operation = property(span, record::OPERATION).unwrap_or(&span.name);
            self.body.text(23, &format!("{kind}: {operation}"));
            self.annotation("record", &span.name);
        } else {
            self.body.text(23, &span.name);
        }
        self.ids(span);
        self.annotation("parent_id", &format!("{:016x}", span.parent_id.0));
        self.properties(&span.properties);
        for (i, link) in span.links.iter().enumerate() {
            self.annotation(&format!("link_{i}"), &link.encode_w3c_traceparent());
        }
        for &id in &slice.outgoing {
            self.body.fixed64(47, id); // flow_ids
        }
        for &id in &slice.incoming {
            self.body.fixed64(48, id); // terminating_flow_ids
        }
    }
}

pub(super) fn write(timeline: &Timeline<'_>, out: &mut impl Write) -> io::Result<()> {
    let mut packet = Packet::default();
    // All endpoints are Unix nanoseconds, not time since a shared system boot.
    const REALTIME: u64 = 1;
    packet.header.uint(13, 1); // start the sequence with cleared incremental state
    packet.body.uint(2, REALTIME); // primary_trace_clock
    packet.detail.uint(1, REALTIME);
    packet.detail.uint(2, timeline.points[0].time);
    packet.body.bytes(1, &packet.detail.0);
    packet.detail.0.clear();
    packet.send(out, 6)?; // clock_snapshot

    for track in &timeline.tracks {
        packet.body.uint(1, track.id);
        packet.body.text(2, &track.name);
        if let Some(parent) = track.parent {
            packet.body.uint(5, parent);
        }
        if let Some(unit) = track.unit {
            packet.detail.text(6, unit);
            packet.body.bytes(8, &packet.detail.0); // CounterDescriptor
            packet.detail.0.clear();
        }
        packet.send(out, 60)?; // track_descriptor
    }
    for point in &timeline.points {
        packet.header.uint(8, point.time);
        packet.header.uint(58, REALTIME);
        packet.body.uint(11, point.track);
        match point.action {
            Action::Start(i) => packet.start(&timeline.slices[i]),
            Action::End => packet.body.uint(9, 2),
            Action::Event(owner, event) => {
                packet.body.uint(9, 3);
                packet.body.text(23, &event.name);
                packet.ids(owner);
                packet.properties(&event.properties);
            }
            Action::Counter(value) => {
                packet.body.uint(9, 4);
                packet.body.fixed64(44, value.to_bits());
            }
        }
        packet.send(out, 11)?; // track_event
    }
    Ok(())
}
