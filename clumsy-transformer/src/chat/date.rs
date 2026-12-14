use anyhow::{
    Context,
    Result,
    ensure,
};
use minijinja::{
    Error,
    ErrorKind,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    fmt::{
        self,
        Write,
    },
    str::FromStr,
};

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const DAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

/// A reproducible Gregorian date, parsed and serialized as `DD Month YYYY` in English.
/// Templates can format calendar fields with `strftime_now`; no wall clock is implied.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChatDate {
    year: u16,
    month: u8,
    day: u8,
}

fn month_lengths(year: u16) -> [u8; 12] {
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    [31, 28 + u8::from(leap), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
}

impl ChatDate {
    /// Construct from one-based calendar fields. Years range from 1 through 9999.
    pub fn from_ymd(year: i32, month: u8, day: u8) -> Result<Self> {
        ensure!(
            (1..=9999).contains(&year) && (1..=12).contains(&month),
            "invalid chat year or month"
        );
        let year = year as u16;
        ensure!(
            (1..=month_lengths(year)[usize::from(month - 1)]).contains(&day),
            "invalid chat day"
        );
        Ok(Self { year, month, day })
    }

    pub(super) fn strftime(self, format: &str) -> Result<String, Error> {
        let Self { year, month, day } = self;
        let index = usize::from(month - 1);
        let ordinal = month_lengths(year)[..index].iter().copied().map(u32::from).sum::<u32>() + u32::from(day);
        // 1 January 0001 was a Monday. Count whole years and their leap days.
        let y = u32::from(year - 1);
        let weekday = (365 * y + y / 4 - y / 100 + y / 400 + ordinal - 1) % 7;
        let name = DAYS[weekday as usize];
        let mut output = String::new();
        let mut chars = format.chars();
        while let Some(ch) = chars.next() {
            if ch != '%' {
                output.push(ch);
                continue;
            }
            match chars
                .next()
                .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "incomplete chat date directive"))?
            {
                '%' => output.push('%'),
                'a' => output.push_str(&name[..3]),
                'A' => output.push_str(name),
                'b' | 'h' => output.push_str(&MONTHS[index][..3]),
                'B' => output.push_str(MONTHS[index]),
                'd' => write!(output, "{day:02}").unwrap(),
                'e' => write!(output, "{day:2}").unwrap(),
                'm' => write!(output, "{month:02}").unwrap(),
                'y' => write!(output, "{:02}", year % 100).unwrap(),
                'Y' => write!(output, "{year:04}").unwrap(),
                'j' => write!(output, "{ordinal:03}").unwrap(),
                'w' => write!(output, "{}", (weekday + 1) % 7).unwrap(),
                'u' => write!(output, "{}", weekday + 1).unwrap(),
                'F' => write!(output, "{year:04}-{month:02}-{day:02}").unwrap(),
                'D' | 'x' => write!(output, "{month:02}/{day:02}/{:02}", year % 100).unwrap(),
                other => {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        format!("unsupported chat date directive %{other}"),
                    ));
                }
            }
        }
        Ok(output)
    }
}

impl FromStr for ChatDate {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        const EXPECTED: &str = "expected chat date as DD Month YYYY";
        let (day, rest) = value.split_once(' ').context(EXPECTED)?;
        let (month, year) = rest.split_once(' ').context(EXPECTED)?;
        ensure!(
            day.len() == 2 && year.len() == 4 && day.bytes().chain(year.bytes()).all(|b| b.is_ascii_digit()),
            EXPECTED
        );
        let index = MONTHS.iter().position(|&name| name == month).context(EXPECTED)?;
        Self::from_ymd(year.parse()?, index as u8 + 1, day.parse()?)
    }
}

impl fmt::Display for ChatDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:02} {} {:04}",
            self.day,
            MONTHS[usize::from(self.month - 1)],
            self.year
        )
    }
}

impl Serialize for ChatDate {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}
impl<'de> Deserialize<'de> for ChatDate {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Box::<str>::deserialize(deserializer)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}
