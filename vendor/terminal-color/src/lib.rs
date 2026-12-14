//! Foreground styling used by Logforth's level labels and Xet's permission warning.

use std::env;
use std::fmt;
use std::io::{self, IsTerminal};
use std::sync::LazyLock;

pub use anstyle::AnsiColor as Color;

// Both callers use stdout's terminal policy, even when the message goes to stderr.
static USE_COLOR: LazyLock<bool> = LazyLock::new(|| {
    let force = env::var_os("CLICOLOR_FORCE").is_some_and(|v| v != "0");
    let enabled = force
        || (io::stdout().is_terminal()
            && env::var_os("NO_COLOR").is_none()
            && env::var_os("CLICOLOR").is_none_or(|v| v != "0"));
    #[cfg(windows)]
    if enabled {
        // Enable VT processing on attached consoles; a forced pipe needs no setup.
        let _ = anstyle_query::windows::enable_ansi_colors();
    }
    enabled
});

/// Owned, optionally styled text. Alignment applies to the text, not its escapes.
pub struct ColoredString {
    text: String,
    foreground: Option<Color>,
}

impl From<String> for ColoredString {
    fn from(text: String) -> Self {
        Self { text, foreground: None }
    }
}

impl fmt::Display for ColoredString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(color) = self.foreground
            && *USE_COLOR
        {
            write!(f, "{}", color.render_fg())?;
            f.pad(&self.text)?;
            write!(f, "{}", anstyle::Reset)
        } else {
            f.pad(&self.text)
        }
    }
}

/// Foreground selection shared by the two consumers.
pub trait Colorize: Into<ColoredString> {
    fn color(self, foreground: Color) -> ColoredString {
        let mut text = self.into();
        text.foreground = Some(foreground);
        text
    }

    fn bright_blue(self) -> ColoredString {
        self.color(Color::BrightBlue)
    }
}

impl Colorize for ColoredString {}
impl Colorize for String {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatted_level_and_warning() {
        let level = ColoredString::from(String::from("INFO"));
        assert_eq!(format!("{level:>6}"), "  INFO");
        let level = level.color(Color::Green);
        let warning = String::from("warning").bright_blue();
        if *USE_COLOR {
            assert_eq!(format!("{level:>6}"), "\x1b[32m  INFO\x1b[0m");
            assert_eq!(warning.to_string(), "\x1b[94mwarning\x1b[0m");
        } else {
            assert_eq!(format!("{level:>6}"), "  INFO");
            assert_eq!(warning.to_string(), "warning");
        }
    }
}
