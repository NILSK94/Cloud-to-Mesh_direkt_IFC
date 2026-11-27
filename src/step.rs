//! Minimal ISO 10303-21 (STEP physical file) parser, sufficient for IFC files.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum Value {
    Null,
    Derived,
    Int(i64),
    Real(f64),
    Str(String),
    Enum(String),
    Ref(u32),
    List(Vec<Value>),
    /// Typed value such as IFCLENGTHMEASURE(1.0)
    Typed(String, Box<Value>),
}

impl Value {
    pub fn as_ref_id(&self) -> Option<u32> {
        match self {
            Value::Ref(r) => Some(*r),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Real(r) => Some(*r),
            Value::Int(i) => Some(*i as f64),
            Value::Typed(_, v) => v.as_f64(),
            _ => None,
        }
    }
    pub fn as_list(&self) -> Option<&[Value]> {
        match self {
            Value::List(l) => Some(l),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            Value::Typed(_, v) => v.as_str(),
            _ => None,
        }
    }
    pub fn as_enum(&self) -> Option<&str> {
        match self {
            Value::Enum(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self.as_enum()? {
            "T" => Some(true),
            "F" => Some(false),
            _ => None,
        }
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null | Value::Derived)
    }
}

#[derive(Debug, Clone)]
pub struct Entity {
    pub ty: String, // upper case
    pub args: Vec<Value>,
}

impl Entity {
    pub fn arg(&self, i: usize) -> &Value {
        static NULL: Value = Value::Null;
        self.args.get(i).unwrap_or(&NULL)
    }
}

pub struct StepFile {
    pub entities: HashMap<u32, Entity>,
    pub schema: String,
}

impl StepFile {
    pub fn get(&self, id: u32) -> Option<&Entity> {
        self.entities.get(&id)
    }
    pub fn get_ref(&self, v: &Value) -> Option<(u32, &Entity)> {
        let id = v.as_ref_id()?;
        Some((id, self.entities.get(&id)?))
    }
}

struct Parser<'a> {
    s: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        loop {
            while self.pos < self.s.len() && self.s[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
            if self.pos + 1 < self.s.len() && self.s[self.pos] == b'/' && self.s[self.pos + 1] == b'*' {
                self.pos += 2;
                while self.pos + 1 < self.s.len() && !(self.s[self.pos] == b'*' && self.s[self.pos + 1] == b'/') {
                    self.pos += 1;
                }
                self.pos = (self.pos + 2).min(self.s.len());
                continue;
            }
            break;
        }
    }

    fn peek(&self) -> u8 {
        if self.pos < self.s.len() {
            self.s[self.pos]
        } else {
            0
        }
    }

    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_ws();
        let c = self.peek();
        match c {
            b'$' => {
                self.pos += 1;
                Ok(Value::Null)
            }
            b'*' => {
                self.pos += 1;
                Ok(Value::Derived)
            }
            b'#' => {
                self.pos += 1;
                let start = self.pos;
                while self.pos < self.s.len() && self.s[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                let n: u32 = std::str::from_utf8(&self.s[start..self.pos])
                    .unwrap()
                    .parse()
                    .map_err(|_| "bad ref".to_string())?;
                Ok(Value::Ref(n))
            }
            b'\'' => {
                self.pos += 1;
                let mut out = Vec::new();
                loop {
                    if self.pos >= self.s.len() {
                        return Err("unterminated string".into());
                    }
                    let ch = self.s[self.pos];
                    if ch == b'\'' {
                        if self.pos + 1 < self.s.len() && self.s[self.pos + 1] == b'\'' {
                            out.push(b'\'');
                            self.pos += 2;
                            continue;
                        }
                        self.pos += 1;
                        break;
                    }
                    out.push(ch);
                    self.pos += 1;
                }
                Ok(Value::Str(decode_step_string(&out)))
            }
            b'.' => {
                self.pos += 1;
                let start = self.pos;
                while self.pos < self.s.len() && self.s[self.pos] != b'.' {
                    self.pos += 1;
                }
                let e = String::from_utf8_lossy(&self.s[start..self.pos]).to_string();
                self.pos += 1;
                Ok(Value::Enum(e))
            }
            b'(' => {
                self.pos += 1;
                let mut items = Vec::new();
                self.skip_ws();
                if self.peek() == b')' {
                    self.pos += 1;
                    return Ok(Value::List(items));
                }
                loop {
                    items.push(self.parse_value()?);
                    self.skip_ws();
                    match self.peek() {
                        b',' => self.pos += 1,
                        b')' => {
                            self.pos += 1;
                            break;
                        }
                        _ => return Err(format!("unexpected char in list at {}", self.pos)),
                    }
                }
                Ok(Value::List(items))
            }
            b'"' => {
                // binary
                self.pos += 1;
                while self.pos < self.s.len() && self.s[self.pos] != b'"' {
                    self.pos += 1;
                }
                self.pos += 1;
                Ok(Value::Null)
            }
            c if c == b'-' || c == b'+' || c.is_ascii_digit() => {
                let start = self.pos;
                self.pos += 1;
                let mut is_real = false;
                while self.pos < self.s.len() {
                    let ch = self.s[self.pos];
                    if ch.is_ascii_digit() {
                        self.pos += 1;
                    } else if ch == b'.' || ch == b'E' || ch == b'e' {
                        is_real = true;
                        self.pos += 1;
                    } else if (ch == b'-' || ch == b'+') && matches!(self.s[self.pos - 1], b'E' | b'e') {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let t = std::str::from_utf8(&self.s[start..self.pos]).unwrap();
                if is_real {
                    Ok(Value::Real(t.parse().map_err(|_| format!("bad real {t}"))?))
                } else {
                    Ok(Value::Int(t.parse().map_err(|_| format!("bad int {t}"))?))
                }
            }
            c if c.is_ascii_alphabetic() => {
                let start = self.pos;
                while self.pos < self.s.len() && (self.s[self.pos].is_ascii_alphanumeric() || self.s[self.pos] == b'_') {
                    self.pos += 1;
                }
                let name = String::from_utf8_lossy(&self.s[start..self.pos]).to_ascii_uppercase();
                self.skip_ws();
                if self.peek() == b'(' {
                    let inner = self.parse_value()?;
                    let inner = match inner {
                        Value::List(mut l) if l.len() == 1 => l.pop().unwrap(),
                        v => v,
                    };
                    Ok(Value::Typed(name, Box::new(inner)))
                } else {
                    Ok(Value::Enum(name))
                }
            }
            _ => Err(format!("unexpected char '{}' at {}", c as char, self.pos)),
        }
    }
}

fn decode_step_string(raw: &[u8]) -> String {
    // Handle \X2\....\X0\ (UTF-16 hex), \X\hh (ISO 8859-1), \S\c
    let s = String::from_utf8_lossy(raw).to_string();
    if !s.contains('\\') {
        return s;
    }
    let b = s.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 3 < b.len() && &b[i..i + 4] == b"\\X2\\" {
            i += 4;
            let mut units = Vec::new();
            while i + 4 <= b.len() && b[i] != b'\\' {
                if let Ok(u) = u16::from_str_radix(&s[i..i + 4], 16) {
                    units.push(u);
                }
                i += 4;
            }
            out.push_str(&String::from_utf16_lossy(&units));
            if i + 4 <= b.len() && &b[i..i + 4] == b"\\X0\\" {
                i += 4;
            }
        } else if b[i] == b'\\' && i + 4 < b.len() && &b[i..i + 3] == b"\\X\\" {
            if let Ok(v) = u8::from_str_radix(&s[i + 3..i + 5], 16) {
                out.push(v as char);
            }
            i += 5;
        } else if b[i] == b'\\' && i + 3 < b.len() && &b[i..i + 3] == b"\\S\\" {
            out.push((b[i + 3] + 128) as char);
            i += 4;
        } else {
            // copy one utf8 char
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

pub fn parse_step(data: &[u8]) -> Result<StepFile, String> {
    // Schema
    let head_end = find(data, b"DATA;").ok_or("No DATA section found - is this an IFC (STEP) file?")?;
    let header = String::from_utf8_lossy(&data[..head_end]).to_string();
    let schema = header
        .find("FILE_SCHEMA")
        .and_then(|p| {
            let rest = &header[p..];
            let a = rest.find('\'')?;
            let b = rest[a + 1..].find('\'')?;
            Some(rest[a + 1..a + 1 + b].to_string())
        })
        .unwrap_or_default();

    let body_start = head_end + 5;
    let body_end = find(&data[body_start..], b"ENDSEC;")
        .map(|e| body_start + e)
        .unwrap_or(data.len());
    let body = &data[body_start..body_end];

    // Split into statements at ';' outside strings. Done sequentially (fast enough).
    let mut statements: Vec<(usize, usize)> = Vec::new();
    {
        let mut in_str = false;
        let mut in_comment = false;
        let mut start = 0;
        let mut i = 0;
        while i < body.len() {
            let c = body[i];
            if in_comment {
                if c == b'*' && i + 1 < body.len() && body[i + 1] == b'/' {
                    in_comment = false;
                    i += 1;
                }
            } else if in_str {
                if c == b'\'' {
                    in_str = false; // '' escape handled naturally: re-enters on next quote
                }
            } else if c == b'\'' {
                in_str = true;
            } else if c == b'/' && i + 1 < body.len() && body[i + 1] == b'*' {
                in_comment = true;
                i += 1;
            } else if c == b';' {
                statements.push((start, i));
                start = i + 1;
            }
            i += 1;
        }
    }

    use rayon::prelude::*;
    let parsed: Vec<Option<(u32, Entity)>> = statements
        .par_iter()
        .map(|&(a, b)| parse_statement(&body[a..b]))
        .collect();
    let mut entities = HashMap::with_capacity(parsed.len());
    for (id, e) in parsed.into_iter().flatten() {
        entities.insert(id, e);
    }
    Ok(StepFile { entities, schema })
}

fn parse_statement(s: &[u8]) -> Option<(u32, Entity)> {
    let mut p = Parser { s, pos: 0 };
    p.skip_ws();
    if p.peek() != b'#' {
        return None;
    }
    let id = match p.parse_value().ok()? {
        Value::Ref(r) => r,
        _ => return None,
    };
    p.skip_ws();
    if p.peek() != b'=' {
        return None;
    }
    p.pos += 1;
    p.skip_ws();
    // Complex entity instances "(A(...)B(...))" are rare in IFC - handle simple ones only
    if p.peek() == b'(' {
        // try to parse as list of typed values, keep the first
        let v = p.parse_value().ok()?;
        if let Value::List(items) = v {
            // Merge: use the name of the first, concat args
            let mut ty = String::new();
            let mut args = Vec::new();
            for it in items {
                if let Value::Typed(n, inner) = it {
                    if ty.is_empty() {
                        ty = n;
                    }
                    match *inner {
                        Value::List(l) => args.extend(l),
                        other => args.push(other),
                    }
                }
            }
            return Some((id, Entity { ty, args }));
        }
        return None;
    }
    let start = p.pos;
    while p.pos < s.len() && (s[p.pos].is_ascii_alphanumeric() || s[p.pos] == b'_') {
        p.pos += 1;
    }
    let ty = String::from_utf8_lossy(&s[start..p.pos]).to_ascii_uppercase();
    p.skip_ws();
    let args = match p.parse_value().ok()? {
        Value::List(l) => l,
        _ => Vec::new(),
    };
    Some((id, Entity { ty, args }))
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}
