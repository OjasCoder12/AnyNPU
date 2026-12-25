//! Small dependency-free JSON value/parser/serializer used by the Rust core.
//!
//! Keeping this in-tree avoids adding third-party dependencies solely for
//! manifest, config and diagnostics output. It is a strict parser for the JSON
//! subset needed by AnyNPU (objects, arrays, strings, numbers, booleans, null).

use crate::{Error, Result};
use std::collections::BTreeMap;
use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    pub fn object() -> Self {
        Json::Object(BTreeMap::new())
    }

    pub fn parse(text: &str) -> Result<Json> {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            pos: 0,
        };
        parser.skip_ws();
        let value = parser.value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(Error::Parse(format!(
                "trailing data at byte {}",
                parser.pos
            )));
        }
        Ok(value)
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(map) => map.get(key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(value) => Some(value),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Number(value) if *value >= 0.0 && value.fract() == 0.0 => Some(*value as u64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, Json>> {
        match self {
            Json::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn to_string_compact(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out);
        out
    }

    pub fn to_string_pretty(&self) -> String {
        let mut out = String::new();
        write_pretty(self, &mut out, 0);
        out
    }
}

impl From<&str> for Json {
    fn from(value: &str) -> Self {
        Json::String(value.to_string())
    }
}

impl From<String> for Json {
    fn from(value: String) -> Self {
        Json::String(value)
    }
}

impl From<bool> for Json {
    fn from(value: bool) -> Self {
        Json::Bool(value)
    }
}

impl From<f64> for Json {
    fn from(value: f64) -> Self {
        Json::Number(value)
    }
}

impl From<usize> for Json {
    fn from(value: usize) -> Self {
        Json::Number(value as f64)
    }
}

impl From<u64> for Json {
    fn from(value: u64) -> Self {
        Json::Number(value as f64)
    }
}

impl From<u32> for Json {
    fn from(value: u32) -> Self {
        Json::Number(value as f64)
    }
}

impl<T: Into<Json>> From<Vec<T>> for Json {
    fn from(values: Vec<T>) -> Self {
        Json::Array(values.into_iter().map(Into::into).collect())
    }
}

impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(value: Option<T>) -> Self {
        match value {
            Some(inner) => inner.into(),
            None => Json::Null,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, byte: u8) -> Result<()> {
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            Err(Error::Parse(format!(
                "expected '{}' at byte {}",
                byte as char, self.pos
            )))
        }
    }

    fn value(&mut self) -> Result<Json> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b't') => {
                self.literal(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.literal(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.literal(b"null")?;
                Ok(Json::Null)
            }
            Some(b'-') | Some(b'0'..=b'9') => self.number(),
            Some(other) => Err(Error::Parse(format!(
                "unexpected byte '{}' at {}",
                other as char, self.pos
            ))),
            None => Err(Error::Parse("unexpected end of JSON".to_string())),
        }
    }

    fn literal(&mut self, expected: &[u8]) -> Result<()> {
        if self.bytes.len().saturating_sub(self.pos) < expected.len()
            || &self.bytes[self.pos..self.pos + expected.len()] != expected
        {
            return Err(Error::Parse(format!("invalid literal at byte {}", self.pos)));
        }
        self.pos += expected.len();
        Ok(())
    }

    fn object(&mut self) -> Result<Json> {
        self.expect(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            self.expect(b':')?;
            let value = self.value()?;
            map.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(Error::Parse(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )))
                }
            }
        }
        Ok(Json::Object(map))
    }

    fn array(&mut self) -> Result<Json> {
        self.expect(b'[')?;
        let mut values = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Array(values));
        }
        loop {
            values.push(self.value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(Error::Parse(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )))
                }
            }
        }
        Ok(Json::Array(values))
    }

    fn string(&mut self) -> Result<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let byte = self
                .peek()
                .ok_or_else(|| Error::Parse("unterminated string".to_string()))?;
            self.pos += 1;
            match byte {
                b'"' => break,
                b'\\' => {
                    let escaped = self
                        .peek()
                        .ok_or_else(|| Error::Parse("unterminated escape".to_string()))?;
                    self.pos += 1;
                    match escaped {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.peek() == Some(b'\\') {
                                    self.pos += 1;
                                    self.expect(b'u')?;
                                    let low = self.hex4()?;
                                    if !(0xDC00..=0xDFFF).contains(&low) {
                                        return Err(Error::Parse(
                                            "invalid unicode surrogate pair".to_string(),
                                        ));
                                    }
                                    let combined =
                                        0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                                    out.push(
                                        char::from_u32(combined).ok_or_else(|| {
                                            Error::Parse("invalid unicode scalar".to_string())
                                        })?,
                                    );
                                } else {
                                    return Err(Error::Parse(
                                        "missing low surrogate".to_string(),
                                    ));
                                }
                            } else {
                                out.push(char::from_u32(code).ok_or_else(|| {
                                    Error::Parse("invalid unicode scalar".to_string())
                                })?);
                            }
                        }
                        other => {
                            return Err(Error::Parse(format!(
                                "invalid escape \\{}",
                                other as char
                            )))
                        }
                    }
                }
                byte if byte < 0x20 => {
                    return Err(Error::Parse("control character in string".to_string()))
                }
                byte => {
                    // Decode UTF-8 sequences by slicing original bytes and letting str validate.
                    let start = self.pos - 1;
                    let width = utf8_width(byte);
                    if width == 0 || start + width > self.bytes.len() {
                        return Err(Error::Parse("invalid UTF-8 in string".to_string()));
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..start + width])
                        .map_err(|_| Error::Parse("invalid UTF-8 in string".to_string()))?;
                    out.push_str(slice);
                    self.pos = start + width;
                }
            }
        }
        Ok(out)
    }

    fn hex4(&mut self) -> Result<u32> {
        if self.pos + 4 > self.bytes.len() {
            return Err(Error::Parse("truncated unicode escape".to_string()));
        }
        let text = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| Error::Parse("invalid unicode escape".to_string()))?;
        let value = u32::from_str_radix(text, 16)
            .map_err(|_| Error::Parse("invalid unicode escape".to_string()))?;
        self.pos += 4;
        Ok(value)
    }

    fn number(&mut self) -> Result<Json> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut has_digit = false;
        while let Some(byte) = self.peek() {
            if byte.is_ascii_digit() {
                has_digit = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        if !has_digit {
            return Err(Error::Parse(format!("invalid number at byte {start}")));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let mut frac_digit = false;
            while let Some(byte) = self.peek() {
                if byte.is_ascii_digit() {
                    frac_digit = true;
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if !frac_digit {
                return Err(Error::Parse(format!("invalid fraction at byte {start}")));
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            let mut exp_digit = false;
            while let Some(byte) = self.peek() {
                if byte.is_ascii_digit() {
                    exp_digit = true;
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if !exp_digit {
                return Err(Error::Parse(format!("invalid exponent at byte {start}")));
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| Error::Parse("invalid number".to_string()))?;
        let value: f64 = text
            .parse()
            .map_err(|_| Error::Parse(format!("invalid number {text:?}")))?;
        if !value.is_finite() {
            return Err(Error::Parse("non-finite number".to_string()));
        }
        Ok(Json::Number(value))
    }
}

fn utf8_width(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first & 0xE0 == 0xC0 {
        2
    } else if first & 0xF0 == 0xE0 {
        3
    } else if first & 0xF8 == 0xF0 {
        4
    } else {
        0
    }
}

fn write_escaped_string(value: &str, out: &mut String) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json(value: &Json, out: &mut String) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::Number(number) => {
            if number.fract() == 0.0 && number.abs() < 1e15 {
                let _ = write!(out, "{}", *number as i64);
            } else {
                let _ = write!(out, "{number}");
            }
        }
        Json::String(text) => write_escaped_string(text, out),
        Json::Array(values) => {
            out.push('[');
            for (index, item) in values.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Json::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_escaped_string(key, out);
                out.push(':');
                write_json(item, out);
            }
            out.push('}');
        }
    }
}

fn write_pretty(value: &Json, out: &mut String, indent: usize) {
    let pad = "  ".repeat(indent);
    let child_pad = "  ".repeat(indent + 1);
    match value {
        Json::Array(values) if !values.is_empty() => {
            out.push_str("[\n");
            for (index, item) in values.iter().enumerate() {
                out.push_str(&child_pad);
                write_pretty(item, out, indent + 1);
                if index + 1 < values.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str(&pad);
            out.push(']');
        }
        Json::Object(map) if !map.is_empty() => {
            out.push_str("{\n");
            for (index, (key, item)) in map.iter().enumerate() {
                out.push_str(&child_pad);
                write_escaped_string(key, out);
                out.push_str(": ");
                write_pretty(item, out, indent + 1);
                if index + 1 < map.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str(&pad);
            out.push('}');
        }
        other => write_json(other, out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_serializes_nested_json() {
        let value = Json::parse(
            r#"{"a": [1, -2.5, true, null], "b": "hi\n\"there\" \u0041", "c": {"d": 4}}"#,
        )
        .unwrap();
        assert_eq!(value.get("a").unwrap().as_array().unwrap().len(), 4);
        assert_eq!(value.get("b").unwrap().as_str().unwrap(), "hi\n\"there\" A");
        assert_eq!(
            value.get("c").unwrap().get("d").unwrap().as_u64().unwrap(),
            4
        );
        let round = Json::parse(&value.to_string_compact()).unwrap();
        assert_eq!(value, round);
    }

    #[test]
    fn rejects_trailing_and_malformed_json() {
        assert!(Json::parse("{}x").is_err());
        assert!(Json::parse("{\"a\": }").is_err());
        assert!(Json::parse("[1, 2").is_err());
        assert!(Json::parse("\"unterminated").is_err());
    }

    #[test]
    fn pretty_output_is_valid_json() {
        let value = Json::parse(r#"{"a":[1,2],"b":"x"}"#).unwrap();
        let pretty = value.to_string_pretty();
        assert_eq!(Json::parse(&pretty).unwrap(), value);
    }
}
