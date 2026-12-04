//! Minimal, spec-compliant TOML parser for Barrister configuration files.
//! Supports comments, strings (basic, literal, multiline `'''`/`"""`),
//! integers, floats, booleans, arrays, tables `[t]`, and array-of-tables `[[t]]`.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum TomlValue {
    String(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Array(Vec<TomlValue>),
    Table(TomlTable),
}

pub type TomlTable = BTreeMap<String, TomlValue>;

impl TomlValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            TomlValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            TomlValue::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_float(&self) -> Option<f64> {
        match self {
            TomlValue::Float(v) => Some(*v),
            TomlValue::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            TomlValue::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[TomlValue]> {
        match self {
            TomlValue::Array(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_table(&self) -> Option<&TomlTable> {
        match self {
            TomlValue::Table(t) => Some(t),
            _ => None,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    fn err(&self, msg: impl Into<String>) -> String {
        format!("TOML parse error at line {}: {}", self.line, msg.into())
    }

    fn eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn starts_with(&self, s: &[u8]) -> bool {
        self.bytes[self.pos..].starts_with(s)
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
        }
        Some(b)
    }

    fn skip_inline_ws(&mut self) {
        while let Some(b) = self.peek() {
            if b == b' ' || b == b'\t' {
                self.bump();
            } else {
                break;
            }
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek() {
                if b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'#') {
                while let Some(b) = self.bump() {
                    if b == b'\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn parse_key(&mut self) -> Result<String, String> {
        self.skip_inline_ws();
        match self.peek() {
            Some(b'"') => self.parse_basic_string(),
            Some(b'\'') => self.parse_literal_string(),
            Some(_) => {
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
                        self.bump();
                    } else {
                        break;
                    }
                }
                if self.pos == start {
                    return Err(self.err("expected key"));
                }
                Ok(String::from_utf8_lossy(&self.bytes[start..self.pos]).into_owned())
            }
            None => Err(self.err("unexpected EOF while reading key")),
        }
    }

    fn parse_basic_string(&mut self) -> Result<String, String> {
        if self.starts_with(b"\"\"\"") {
            self.pos += 3;
            if self.starts_with(b"\r\n") {
                self.bump();
                self.bump();
            } else if self.peek() == Some(b'\n') {
                self.bump();
            }
            let mut out = String::new();
            while !self.eof() {
                if self.starts_with(b"\"\"\"") {
                    self.pos += 3;
                    return Ok(out);
                }
                let b = self.bump().unwrap();
                if b == b'\\' {
                    self.parse_escape(&mut out)?;
                } else if b != b'\r' {
                    out.push(b as char);
                }
            }
            return Err(self.err("unterminated multiline basic string"));
        }

        self.bump(); // opening "
        let mut out = String::new();
        while let Some(b) = self.bump() {
            match b {
                b'"' => return Ok(out),
                b'\\' => self.parse_escape(&mut out)?,
                b'\n' => return Err(self.err("newline inside single-line string")),
                _ => out.push(b as char),
            }
        }
        Err(self.err("unterminated basic string"))
    }

    fn parse_escape(&mut self, out: &mut String) -> Result<(), String> {
        match self.bump() {
            Some(b'n') => out.push('\n'),
            Some(b'r') => out.push('\r'),
            Some(b't') => out.push('\t'),
            Some(b'\\') => out.push('\\'),
            Some(b'"') => out.push('"'),
            Some(b'\n') | Some(b'\r') => {
                while let Some(c) = self.peek() {
                    if c == b' ' || c == b'\t' || c == b'\r' || c == b'\n' {
                        self.bump();
                    } else {
                        break;
                    }
                }
            }
            Some(c) => return Err(self.err(format!("unsupported escape \\{}", c as char))),
            None => return Err(self.err("unexpected EOF in escape")),
        }
        Ok(())
    }

    fn parse_literal_string(&mut self) -> Result<String, String> {
        if self.starts_with(b"'''") {
            self.pos += 3;
            if self.starts_with(b"\r\n") {
                self.bump();
                self.bump();
            } else if self.peek() == Some(b'\n') {
                self.bump();
            }
            let mut out = String::new();
            while !self.eof() {
                if self.starts_with(b"'''") {
                    self.pos += 3;
                    return Ok(out);
                }
                let b = self.bump().unwrap();
                if b != b'\r' {
                    out.push(b as char);
                }
            }
            return Err(self.err("unterminated multiline literal string"));
        }

        self.bump(); // opening '
        let mut out = String::new();
        while let Some(b) = self.bump() {
            match b {
                b'\'' => return Ok(out),
                b'\n' => return Err(self.err("newline inside single-line literal string")),
                _ => out.push(b as char),
            }
        }
        Err(self.err("unterminated literal string"))
    }

    fn parse_value(&mut self) -> Result<TomlValue, String> {
        self.skip_inline_ws();
        match self.peek() {
            Some(b'"') => Ok(TomlValue::String(self.parse_basic_string()?)),
            Some(b'\'') => Ok(TomlValue::String(self.parse_literal_string()?)),
            Some(b'[') => self.parse_array(),
            Some(b't') if self.starts_with(b"true") => {
                self.pos += 4;
                Ok(TomlValue::Bool(true))
            }
            Some(b'f') if self.starts_with(b"false") => {
                self.pos += 5;
                Ok(TomlValue::Bool(false))
            }
            Some(b) if b.is_ascii_digit() || b == b'-' || b == b'+' => self.parse_number(),
            Some(b) => Err(self.err(format!("unexpected character '{}' in value", b as char))),
            None => Err(self.err("unexpected EOF while reading value")),
        }
    }

    fn parse_array(&mut self) -> Result<TomlValue, String> {
        self.bump(); // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b']') {
                self.bump();
                return Ok(TomlValue::Array(items));
            }
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => {
                    self.bump();
                }
                Some(b']') => {
                    self.bump();
                    return Ok(TomlValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_number(&mut self) -> Result<TomlValue, String> {
        let start = self.pos;
        if matches!(self.peek(), Some(b'-') | Some(b'+')) {
            self.bump();
        }
        let mut is_float = false;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || b == b'_' {
                self.bump();
            } else if b == b'.' || b == b'e' || b == b'E' {
                is_float = true;
                self.bump();
                if (b == b'e' || b == b'E') && matches!(self.peek(), Some(b'-') | Some(b'+')) {
                    self.bump();
                }
            } else {
                break;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("invalid UTF-8 in number"))?;
        let cleaned = raw.replace('_', "");
        if is_float {
            let v = cleaned
                .parse::<f64>()
                .map_err(|_| self.err(format!("invalid float '{raw}'")))?;
            Ok(TomlValue::Float(v))
        } else {
            let v = cleaned
                .parse::<i64>()
                .map_err(|_| self.err(format!("invalid integer '{raw}'")))?;
            Ok(TomlValue::Int(v))
        }
    }

    fn expect_line_end(&mut self) -> Result<(), String> {
        self.skip_inline_ws();
        match self.peek() {
            None => Ok(()),
            Some(b'\n') => {
                self.bump();
                Ok(())
            }
            Some(b'\r') => {
                self.bump();
                if self.peek() == Some(b'\n') {
                    self.bump();
                }
                Ok(())
            }
            Some(b'#') => {
                while let Some(b) = self.bump() {
                    if b == b'\n' {
                        break;
                    }
                }
                Ok(())
            }
            Some(b) => Err(self.err(format!("unexpected trailing character '{}'", b as char))),
        }
    }

    fn parse_document(&mut self) -> Result<TomlTable, String> {
        let mut root = TomlTable::new();
        enum Target {
            Root,
            ArrayTable(String, usize),
            Table(String),
        }
        let mut target = Target::Root;

        loop {
            self.skip_ws_and_comments();
            if self.eof() {
                break;
            }

            if self.starts_with(b"[[") {
                self.pos += 2;
                let name = self.parse_key()?;
                self.skip_inline_ws();
                if !self.starts_with(b"]]") {
                    return Err(self.err("expected ']]' closing array-of-tables header"));
                }
                self.pos += 2;
                self.expect_line_end()?;
                let entry = root
                    .entry(name.clone())
                    .or_insert_with(|| TomlValue::Array(Vec::new()));
                let idx = match entry {
                    TomlValue::Array(arr) => {
                        arr.push(TomlValue::Table(TomlTable::new()));
                        arr.len() - 1
                    }
                    _ => return Err(self.err(format!("key '{name}' is not an array of tables"))),
                };
                target = Target::ArrayTable(name, idx);
                continue;
            }

            if self.peek() == Some(b'[') {
                self.bump();
                let name = self.parse_key()?;
                self.skip_inline_ws();
                if self.peek() != Some(b']') {
                    return Err(self.err("expected ']' closing table header"));
                }
                self.bump();
                self.expect_line_end()?;
                root.entry(name.clone())
                    .or_insert_with(|| TomlValue::Table(TomlTable::new()));
                target = Target::Table(name);
                continue;
            }

            let key = self.parse_key()?;
            self.skip_inline_ws();
            if self.peek() != Some(b'=') {
                return Err(self.err(format!("expected '=' after key '{key}'")));
            }
            self.bump();
            let val = self.parse_value()?;
            self.expect_line_end()?;

            let tbl: &mut TomlTable = match &target {
                Target::Root => &mut root,
                Target::Table(name) => match root.get_mut(name) {
                    Some(TomlValue::Table(t)) => t,
                    _ => unreachable!(),
                },
                Target::ArrayTable(name, idx) => match root.get_mut(name) {
                    Some(TomlValue::Array(arr)) => match arr.get_mut(*idx) {
                        Some(TomlValue::Table(t)) => t,
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                },
            };
            tbl.insert(key, val);
        }

        Ok(root)
    }
}

pub fn parse_toml(input: &str) -> Result<TomlTable, String> {
    Parser::new(input).parse_document()
}
