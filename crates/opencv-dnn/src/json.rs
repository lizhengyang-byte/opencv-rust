//! Minimal JSON parser and serializer, implemented with the Rust standard
//! library only. It supports the subset of JSON needed by the model
//! serialization format: objects, arrays, strings, numbers, booleans and
//! `null`.

use opencv_core::{CvError, CvResult, ErrorCode};

/// A generic JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number (stored as `f64`).
    Num(f64),
    /// JSON string.
    Str(String),
    /// JSON array.
    Arr(Vec<JsonValue>),
    /// JSON object, preserving insertion order.
    Obj(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Look up an object field by name.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Obj(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Interpret the value as a `f64`.
    pub fn as_f64(&self) -> CvResult<f64> {
        match self {
            JsonValue::Num(v) => Ok(*v),
            other => Err(CvError::with_code(
                ErrorCode::BadScalar,
                format!("expected JSON number, got {other:?}"),
            )),
        }
    }

    /// Interpret the value as a string.
    pub fn as_str(&self) -> CvResult<&str> {
        match self {
            JsonValue::Str(v) => Ok(v),
            other => Err(CvError::with_code(
                ErrorCode::BadScalar,
                format!("expected JSON string, got {other:?}"),
            )),
        }
    }

    /// Interpret the value as a boolean.
    pub fn as_bool(&self) -> CvResult<bool> {
        match self {
            JsonValue::Bool(v) => Ok(*v),
            other => Err(CvError::with_code(
                ErrorCode::BadScalar,
                format!("expected JSON boolean, got {other:?}"),
            )),
        }
    }

    /// Interpret the value as an array.
    pub fn as_arr(&self) -> CvResult<&[JsonValue]> {
        match self {
            JsonValue::Arr(v) => Ok(v),
            other => Err(CvError::with_code(
                ErrorCode::BadSize,
                format!("expected JSON array, got {other:?}"),
            )),
        }
    }

    /// Serialize the value to a pretty-printed JSON string.
    pub fn to_string_pretty(&self) -> String {
        let mut out = String::new();
        write_value(&mut out, self, 0);
        out
    }
}

fn write_value(out: &mut String, value: &JsonValue, indent: usize) {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Num(v) => {
            if v.fract() == 0.0 && v.is_finite() {
                out.push_str(&format!("{}", *v as i64));
            } else {
                out.push_str(&format!("{v}"));
            }
        }
        JsonValue::Str(s) => write_json_string(out, s),
        JsonValue::Arr(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            for (i, item) in items.iter().enumerate() {
                push_indent(out, indent + 1);
                write_value(out, item, indent + 1);
                if i + 1 < items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            push_indent(out, indent);
            out.push(']');
        }
        JsonValue::Obj(fields) => {
            if fields.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            for (i, (k, v)) in fields.iter().enumerate() {
                push_indent(out, indent + 1);
                write_json_string(out, k);
                out.push_str(": ");
                write_value(out, v, indent + 1);
                if i + 1 < fields.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            push_indent(out, indent);
            out.push('}');
        }
    }
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push_str("  ");
    }
}

fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Recursive-descent JSON parser.
pub struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    /// Parse the whole input string.
    pub fn parse(input: &'a str) -> CvResult<JsonValue> {
        let mut p = Parser { bytes: input.as_bytes(), pos: 0 };
        p.skip_ws();
        let value = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "trailing characters after JSON value",
            ));
        }
        Ok(value)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.bytes.get(self.pos) {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> CvResult<JsonValue> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => Ok(JsonValue::Str(self.parse_string()?)),
            Some(b't') => self.parse_literal("true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal("false", JsonValue::Bool(false)),
            Some(b'n') => self.parse_literal("null", JsonValue::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_number(),
            other => Err(CvError::with_code(
                ErrorCode::Generic,
                format!("unexpected JSON character: {other:?}"),
            )),
        }
    }

    fn parse_literal(&mut self, literal: &str, value: JsonValue) -> CvResult<JsonValue> {
        if self.bytes[self.pos..].starts_with(literal.as_bytes()) {
            self.pos += literal.len();
            Ok(value)
        } else {
            Err(CvError::with_code(ErrorCode::Generic, "invalid JSON literal"))
        }
    }

    fn parse_number(&mut self) -> CvResult<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || c == b'.' || c == b'e' || c == b'E' || c == b'+' || c == b'-' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| CvError::with_code(ErrorCode::Generic, "invalid JSON number"))?;
        text.parse::<f64>()
            .map(JsonValue::Num)
            .map_err(|_| CvError::with_code(ErrorCode::Generic, "invalid JSON number"))
    }

    fn parse_string(&mut self) -> CvResult<String> {
        self.pos += 1; // opening quote
        let mut out = String::new();
        while let Some(c) = self.peek() {
            match c {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| {
                        CvError::with_code(ErrorCode::Generic, "dangling JSON escape")
                    })?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'r' => out.push('\r'),
                        b'u' => {
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| CvError::with_code(ErrorCode::Generic, "bad unicode escape"))?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| CvError::with_code(ErrorCode::Generic, "bad unicode escape"))?;
                            self.pos += 4;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(CvError::with_code(
                                ErrorCode::Generic,
                                format!("invalid JSON escape \\{other}"),
                            ))
                        }
                    }
                }
                _ => {
                    out.push(c as char);
                    self.pos += 1;
                }
            }
        }
        Err(CvError::with_code(ErrorCode::Generic, "unterminated JSON string"))
    }

    fn parse_array(&mut self) -> CvResult<JsonValue> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Arr(items));
                }
                other => {
                    return Err(CvError::with_code(
                        ErrorCode::Generic,
                        format!("expected ',' or ']' in JSON array, got {other:?}"),
                    ))
                }
            }
        }
    }

    fn parse_object(&mut self) -> CvResult<JsonValue> {
        self.pos += 1;
        let mut fields = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Obj(fields));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(CvError::with_code(ErrorCode::Generic, "expected ':' in JSON object"));
            }
            self.pos += 1;
            let value = self.parse_value()?;
            fields.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Obj(fields));
                }
                other => {
                    return Err(CvError::with_code(
                        ErrorCode::Generic,
                        format!("expected ',' or '}}' in JSON object, got {other:?}"),
                    ))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_object_roundtrip() {
        let text = r#"{ "name": "conv1", "bias": true, "kernel_h": 3, "blobs": [1.5, 2.5] }"#;
        let value = Parser::parse(text).unwrap();
        assert_eq!(value.get("name").unwrap().as_str().unwrap(), "conv1");
        assert!(value.get("bias").unwrap().as_bool().unwrap());
        assert_eq!(value.get("kernel_h").unwrap().as_f64().unwrap(), 3.0);
        let arr = value.get("blobs").unwrap().as_arr().unwrap();
        assert_eq!(arr.len(), 2);
        let back = value.to_string_pretty();
        let reparsed = Parser::parse(&back).unwrap();
        assert_eq!(reparsed, value);
    }
}
