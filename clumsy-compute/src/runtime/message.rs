//! Private, allocation-free C-string buffer for the device panic reporters.
//! fmt::Write errors stop formatting once full; finish always leaves a NUL.
use core::fmt;

pub(super) struct Message {
    pub(super) bytes: [u8; 256],
    used: usize,
    truncated: bool,
}
impl Message {
    pub(super) fn new() -> Self {
        Self {
            bytes: [0; 256],
            used: 0,
            truncated: false,
        }
    }
    pub(super) fn as_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }
    pub(super) fn finish(&mut self, failed: bool) {
        let suffix: &[u8] = if self.truncated {
            b"...[truncated]"
        } else if failed {
            b"...[format error]"
        } else {
            return;
        };
        let mut end = self.used.min(255 - suffix.len());
        // Do not cut a UTF-8 codepoint when making space for the suffix.
        while end > 0 && self.bytes[end] & 0xc0 == 0x80 {
            end -= 1;
        }
        self.bytes[end..end + suffix.len()].copy_from_slice(suffix);
        self.used = end + suffix.len();
        self.bytes[self.used] = 0;
    }
}
impl fmt::Write for Message {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if self.truncated {
            return Err(fmt::Error);
        }
        let mut count = text.len().min(255 - self.used);
        while !text.is_char_boundary(count) {
            count -= 1;
        }
        for (i, &byte) in text.as_bytes()[..count].iter().enumerate() {
            // An embedded NUL must not silently hide the rest of the diagnostic.
            self.bytes[self.used + i] = if byte == 0 { b'?' } else { byte };
        }
        self.used += count;
        self.bytes[self.used] = 0;
        self.truncated = count != text.len();
        if self.truncated { Err(fmt::Error) } else { Ok(()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::{
        ffi::CStr,
        fmt::Write,
    };

    fn text(message: &Message) -> &str {
        let value = CStr::from_bytes_until_nul(&message.bytes).unwrap();
        assert_eq!(value.as_ptr().cast::<u8>(), message.as_ptr());
        value.to_str().unwrap()
    }
    #[test]
    fn empty_formatted_and_embedded_nul() {
        let mut message = Message::new();
        assert_eq!(text(&message), "");
        write!(&mut message, "index={} / {}\0tail", 7, 4).unwrap();
        message.finish(false);
        assert_eq!(text(&message), "index=7 / 4?tail");
    }
    #[test]
    fn exact_capacity_is_not_truncated_but_one_extra_byte_is() {
        let mut message = Message::new();
        let bytes = [b'x'; 255];
        let full = clumsy_simd::utf8::from_utf8(&bytes).unwrap();
        message.write_str(full).unwrap();
        message.finish(false);
        assert_eq!(text(&message), full);
        assert!(message.write_str("y").is_err());
        message.finish(true);
        assert_eq!(text(&message).len(), 255);
        assert!(text(&message).ends_with("...[truncated]"));
    }
    #[test]
    fn truncated_utf8_and_suffix_stay_on_character_boundaries() {
        for width in ["é", "€", "💀"] {
            for prefix in 0..8 {
                let mut message = Message::new();
                for _ in 0..prefix {
                    message.write_str("a").unwrap();
                }
                while message.write_str(width).is_ok() {}
                message.finish(true);
                assert!(text(&message).ends_with("...[truncated]"));
                assert!(text(&message).len() <= 255);
            }
        }
    }
    #[test]
    fn formatting_stops_on_full_buffer_and_errors_are_not_panics() {
        struct Long<'a>(&'a core::cell::Cell<usize>);
        impl fmt::Display for Long<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                for _ in 0..500 {
                    self.0.set(self.0.get() + 1);
                    f.write_str("0123456789")?;
                }
                Ok(())
            }
        }
        let calls = core::cell::Cell::new(0);
        let mut message = Message::new();
        assert!(write!(&mut message, "{}", Long(&calls)).is_err());
        message.finish(true);
        assert_eq!(calls.get(), 26);
        assert!(text(&message).ends_with("...[truncated]"));
        let mut message = Message::new();
        message.write_str("partial").unwrap();
        message.finish(true);
        assert_eq!(text(&message), "partial...[format error]");
    }
}
