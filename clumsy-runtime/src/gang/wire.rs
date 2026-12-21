//! Frames of the meeting point and of a session's preamble: a length, then fields in order.
//! Integers are big-endian and a text or a byte string follows its length.

use crate::{
    net::TcpStream,
    tagged::read_exact,
};
use std::io::{
    self,
    Read,
    Write,
};

/// No frame is longer. A table of many members with long settings stays far below it.
const FRAME_MAX: usize = 1 << 20;

pub(super) fn malformed(what: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

#[derive(Default)]
pub(super) struct Writer(Vec<u8>);

impl Writer {
    pub fn u8(&mut self, value: u8) {
        self.0.push(value);
    }

    pub fn u32(&mut self, value: u32) {
        self.0.extend(value.to_be_bytes());
    }

    pub fn u64(&mut self, value: u64) {
        self.0.extend(value.to_be_bytes());
    }

    pub fn text(&mut self, text: &str) {
        self.u32(text.len() as u32);
        self.0.extend(text.as_bytes());
    }

    /// The fields behind their length.
    pub fn frame(self) -> Vec<u8> {
        let mut frame = (self.0.len() as u32).to_be_bytes().to_vec();
        frame.extend(self.0);
        frame
    }
}

pub(super) struct Reader<'a>(pub &'a [u8]);

impl Reader<'_> {
    fn take(&mut self, count: usize) -> io::Result<&[u8]> {
        let (taken, rest) = self
            .0
            .split_at_checked(count)
            .ok_or_else(|| malformed("a frame ends inside a field"))?;
        self.0 = rest;
        Ok(taken)
    }

    pub fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }

    pub fn text(&mut self) -> io::Result<Box<str>> {
        let length = self.u32()? as usize;
        let text =
            std::str::from_utf8(self.take(length)?).map_err(|_| malformed("a frame holds text that is not UTF-8"))?;
        Ok(text.into())
    }

    /// Bytes that come after their own length.
    pub fn bytes(&mut self) -> io::Result<&[u8]> {
        let length = self.u32()? as usize;
        self.take(length)
    }

    /// The frame holds nothing past its last field.
    pub fn end(self) -> io::Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(malformed("a frame is longer than its fields"))
        }
    }
}

fn length(header: &[u8]) -> io::Result<usize> {
    let length = u32::from_be_bytes(header.try_into().unwrap()) as usize;
    if length > FRAME_MAX {
        return Err(malformed("a frame is too long"));
    }
    Ok(length)
}

/// Read one frame's fields from a blocking stream.
pub(super) fn read_frame(stream: &mut impl Read) -> io::Result<Vec<u8>> {
    let mut header = [0; 4];
    stream.read_exact(&mut header)?;
    let mut fields = vec![0; length(&header)?];
    stream.read_exact(&mut fields)?;
    Ok(fields)
}

pub(super) fn write_frame(stream: &mut impl Write, frame: &[u8]) -> io::Result<()> {
    stream.write_all(frame)
}

/// Read one frame's fields.
pub(super) async fn receive_frame(stream: &TcpStream) -> io::Result<Vec<u8>> {
    let header = read_exact(stream, 4).await?;
    read_exact(stream, length(&header)?).await
}

pub(super) async fn send_frame(stream: &TcpStream, frame: Vec<u8>) -> io::Result<()> {
    stream.write_all(frame).await.0
}
