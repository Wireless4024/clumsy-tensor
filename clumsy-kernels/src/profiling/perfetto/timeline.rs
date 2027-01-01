//! Perfetto infers a stack from timestamps on each track. A fastrace parent,
//! in contrast, can end before its children even begin.
use super::{
    Process,
    property,
};
use clumsy_gpu_driver::profiling::record;
use fastrace::collector::{
    EventRecord,
    SpanRecord,
};
use std::{
    cmp::Reverse,
    collections::{
        BinaryHeap,
        HashMap,
    },
    io,
};

pub(super) struct Timeline<'a> {
    pub tracks: Vec<Track>,
    pub slices: Vec<Slice<'a>>,
    pub points: Vec<Point<'a>>,
}

pub(super) struct Track {
    pub id: u64,
    pub name: Box<str>,
    pub parent: Option<u64>,
    pub unit: Option<&'static str>,
}

pub(super) struct Slice<'a> {
    pub span: &'a SpanRecord,
    pub start: u64,
    pub end: u64,
    pub lane: Lane<'a>,
    pub outgoing: Vec<u64>,
    pub incoming: Vec<u64>,
    process: usize,
    track: u64,
    nested_until: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Lane<'a> {
    Host,
    Uncalibrated,
    Activity(&'a str, &'a str, &'a str),
    Samples(&'a str, &'a str),
}

impl Lane<'_> {
    fn name(self) -> String {
        match self {
            Self::Host => "Host".into(),
            Self::Uncalibrated => "Uncalibrated GPU records (host observation)".into(),
            Self::Activity(backend, device, stream) => format!("{backend} {device} · stream {stream}"),
            Self::Samples(backend, device) => format!("{backend} {device} · device samples"),
        }
    }
}

impl<'a> Slice<'a> {
    fn new(process: usize, span: &'a SpanRecord) -> io::Result<Self> {
        let host = span.begin_time_unix_ns;
        let (lane, start, end) = match span.name.as_ref() {
            record::ACTIVITY | record::COUNTER => {
                // The raw device clock and the callback timestamp are neither
                // interchangeable nor a fallback for the calibrated endpoints.
                let time = |key| property(span, key)?.parse::<u64>().ok();
                let device = property(span, record::DEVICE).unwrap_or("?");
                let backend = property(span, record::BACKEND).unwrap_or("GPU");
                match (time(record::START_UNIX_NS), time(record::END_UNIX_NS)) {
                    (Some(start), Some(end)) if start <= end => {
                        let lane = if span.name == record::COUNTER {
                            Lane::Samples(backend, device)
                        } else {
                            Lane::Activity(backend, device, property(span, record::STREAM).unwrap_or("?"))
                        };
                        (lane, start, end)
                    }
                    _ => (Lane::Uncalibrated, host, host),
                }
            }
            // Includes gpu.completion. Its elapsed_ns is an annotation, not a clock.
            _ => (
                Lane::Host,
                host,
                host.checked_add(span.duration_ns)
                    .ok_or_else(|| invalid("span end overflows"))?,
            ),
        };
        Ok(Self {
            span,
            start,
            end,
            lane,
            process,
            track: 0,
            nested_until: start,
            outgoing: Vec::new(),
            incoming: Vec::new(),
        })
    }
}

pub(super) struct Point<'a> {
    pub time: u64,
    pub track: u64,
    pub action: Action<'a>,
}

pub(super) enum Action<'a> {
    Start(usize),
    End,
    Event(&'a SpanRecord, &'a EventRecord),
    Counter(f64),
}

/// Reuse a lane once its outermost slice has ended. Overlapping siblings
/// never become one another's children, even if one fully contains the other.
#[derive(Default)]
struct Group<'a> {
    lanes: HashMap<Lane<'a>, BinaryHeap<Reverse<(u64, u64)>>>,
    counters: HashMap<(&'a str, &'a str, &'a str), u64>,
    events: Option<u64>,
    id: u64,
}

impl<'a> Group<'a> {
    fn lane(&mut self, timeline: &mut Timeline<'a>, lane: Lane<'a>, start: u64, end: u64) -> u64 {
        let busy = self.lanes.entry(lane).or_default();
        let id = if busy.peek().is_some_and(|Reverse((until, _))| *until <= start) {
            busy.pop().unwrap().0.1
        } else {
            let mut name = lane.name();
            if !busy.is_empty() {
                name.push_str(&format!(" #{}", busy.len() + 1));
            }
            timeline.add_track(name, Some(self.id), None)
        };
        busy.push(Reverse((end, id)));
        id
    }

    fn samples(&mut self, timeline: &mut Timeline<'a>, s: &Slice<'a>, backend: &'a str, device: &'a str) {
        for (key, value) in &s.span.properties {
            let key = key.as_ref();
            let unit = if key == record::ACTIVE_PCT {
                "%"
            } else if record::CUDA_CYCLES
                .iter()
                .chain(&record::HIP_CYCLES)
                .any(|name| name.to_bytes() == key.as_bytes())
            {
                "cycles"
            } else {
                continue;
            };
            let Ok(value) = value.parse::<f64>() else { continue };
            let track = *self.counters.entry((backend, device, key)).or_insert_with(|| {
                timeline.add_track(format!("{backend} {device} · {key}"), Some(self.id), Some(unit))
            });
            timeline.points.push(Point {
                time: s.start,
                track,
                action: Action::Counter(value),
            });
        }
    }
}

fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

impl<'a> Timeline<'a> {
    fn add_track(&mut self, name: impl Into<Box<str>>, parent: Option<u64>, unit: Option<&'static str>) -> u64 {
        // Track zero is Perfetto's implicit global track.
        let id = self.tracks.len() as u64 + 1;
        self.tracks.push(Track {
            id,
            name: name.into(),
            parent,
            unit,
        });
        id
    }

    pub fn build(processes: &'a [Process]) -> io::Result<Self> {
        let mut slices = Vec::new();
        let mut ids = HashMap::new();
        for (process, source) in processes.iter().enumerate() {
            for span in &source.spans {
                let id = (span.trace_id.0, span.span_id.0);
                if span.span_id.0 == 0 || ids.insert(id, slices.len()).is_some() {
                    return Err(invalid("zero or duplicate span ID in trace"));
                }
                slices.push(Slice::new(process, span)?);
            }
        }
        if slices.is_empty() {
            return Err(invalid("no recorded spans"));
        }

        let parent = |s: &SpanRecord| ids.get(&(s.trace_id.0, s.parent_id.0)).copied();
        let mut timeline = Self {
            tracks: Vec::new(),
            slices: Vec::new(),
            points: Vec::with_capacity(slices.len()),
        };
        let mut groups = HashMap::new();
        let mut ends = Vec::with_capacity(slices.len());
        let mut flow_id = 0;
        for i in chronological(&slices, parent)? {
            let Slice {
                process,
                span,
                start,
                end,
                lane,
                ..
            } = slices[i];
            let group = groups.entry((process, span.trace_id.0)).or_insert_with(|| Group {
                id: timeline.add_track(
                    format!("{} · {:032x}", processes[process].label, span.trace_id.0),
                    None,
                    None,
                ),
                ..Group::default()
            });
            // Each nested child fits fully inside its parent, so the last such
            // child's end also bounds all its descendants on that track.
            let nested = parent(span).filter(|&p| {
                let above = &slices[p];
                lane == Lane::Host
                    && above.lane == lane
                    && above.process == process
                    && above.nested_until <= start
                    && start < above.end
                    && end <= above.end
            });
            let track = if let Some(p) = nested {
                slices[p].nested_until = end;
                slices[p].track
            } else {
                group.lane(&mut timeline, lane, start, end)
            };
            // Perfetto orients flows by timestamp. Never draw an inverted arrow
            // after a clock step or across skewed hosts. IDs survive either way.
            let links = span
                .links
                .iter()
                .filter_map(|link| ids.get(&(link.trace_id.0, link.span_id.0)).copied());
            for p in parent(span).filter(|_| nested.is_none()).into_iter().chain(links) {
                if slices[p].track != 0 {
                    flow_id += 1;
                    slices[p].outgoing.push(flow_id);
                    slices[i].incoming.push(flow_id);
                }
            }
            slices[i].track = track;
            timeline.points.push(Point {
                time: start,
                track,
                action: Action::Start(i),
            });
            if end > start {
                ends.push(Point {
                    time: end,
                    track,
                    action: Action::End,
                });
            }
            for event in &span.events {
                let time = event.timestamp_unix_ns;
                // Markers may arrive in any order and never occupy an interval.
                let track = *group
                    .events
                    .get_or_insert_with(|| timeline.add_track("Events", Some(group.id), None));
                timeline.points.push(Point {
                    time,
                    track,
                    action: Action::Event(span, event),
                });
            }
            if let Lane::Samples(backend, device) = lane {
                group.samples(&mut timeline, &slices[i], backend, device);
            }
        }
        // End inside-out before opening siblings at the same nanosecond.
        ends.reverse();
        ends.append(&mut timeline.points);
        ends.sort_by_key(|point| point.time);
        timeline.points = ends;
        timeline.slices = slices;
        Ok(timeline)
    }
}

/// Parent-first order breaks ties on coarse clocks, even for equal-length
/// spans delivered in reverse order. An absent parent leaves a visible root.
fn chronological(slices: &[Slice<'_>], parent: impl Fn(&SpanRecord) -> Option<usize>) -> io::Result<Vec<usize>> {
    let mut children = vec![Vec::new(); slices.len()];
    let mut order = Vec::with_capacity(slices.len());
    for (i, s) in slices.iter().enumerate() {
        if let Some(p) = parent(s.span) {
            children[p].push(i);
        } else {
            order.push(i);
        }
    }
    let mut cursor = 0;
    while cursor < order.len() {
        order.extend_from_slice(&children[order[cursor]]);
        cursor += 1;
    }
    if order.len() != slices.len() {
        return Err(invalid("cycle in span parent IDs"));
    }
    drop(children);
    order.sort_by_key(|&i| slices[i].start);
    Ok(order)
}
