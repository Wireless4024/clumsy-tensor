//! Shared lexical view of PTX metadata. It carries no instruction semantics.
use nom::{
    IResult,
    branch::alt,
    bytes::complete::{
        escaped,
        is_not,
        tag,
        take_until,
        take_while1,
    },
    character::complete::{
        multispace1,
        not_line_ending,
        one_of,
        satisfy,
    },
    combinator::recognize,
    multi::many0,
    sequence::{
        delimited,
        pair,
    },
};

fn space(input: &str) -> IResult<&str, &str> {
    recognize(many0(alt((
        multispace1,
        recognize(pair(tag("//"), not_line_ending)),
        recognize(delimited(tag("/*"), take_until("*/"), tag("*/"))),
    ))))(input)
}
fn lexeme(input: &str) -> IResult<&str, &str> {
    alt((
        recognize(delimited(
            tag("\""),
            escaped(is_not("\"\\\r\n"), '\\', satisfy(|c| c != '\n' && c != '\r')),
            tag("\""),
        )),
        recognize(one_of("{}()[];,<>:@!|+-=")),
        take_while1(|c: char| c.is_ascii() && !c.is_ascii_whitespace() && !"{}()[];,<>:@!|+-=\"/".contains(c)),
    ))(input)
}
/// Split PTX text into words, skipping whitespace and comments. Text that is not a
/// PTX lexeme yields one character at a time, so module directives can be inspected
/// without allocating a token table or understanding the instruction bodies.
pub(crate) fn words(mut input: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        input = space(input).ok()?.0;
        let ch = input.chars().next()?;
        let (rest, word) = lexeme(input).unwrap_or_else(|_| {
            let (word, rest) = input.split_at(ch.len_utf8());
            (rest, word)
        });
        input = rest;
        Some(word)
    })
}
