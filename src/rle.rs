//! LifeHistory and standard B3/S23 RLE parser and encoder.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RlePattern {
    pub width: usize,
    pub height: usize,
    /// Cells stored as `(x, y, state)` where state is in `1..=6` (LifeHistory).
    pub cells: Vec<(i32, i32, u8)>,
}

/// Parse a LifeHistory (or 2-state) RLE string.
/// State mapping:
///   `.` / `b` -> 0 (off)
///   `A` / `o` -> 1 (green: active)
///   `B`       -> 2 (blue: unknown catalyst search area)
///   `C`       -> 3 (pale green: catalyst ON / filter ON)
///   `D`       -> 4 (red: catalyst ON initially OFF / filter OFF)
///   `E`       -> 5 (yellow: stator ON)
///   `F`       -> 6 (grey: unused)
pub fn parse_rle(input: &str) -> Result<RlePattern, String> {
    let mut body = String::new();
    let mut header_w: Option<usize> = None;
    let mut header_h: Option<usize> = None;

    for raw_line in input.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('x') && line.contains('=') {
            // Header line: x = W, y = H, rule = ...
            for part in line.split(',') {
                let mut kv = part.splitn(2, '=');
                if let (Some(k), Some(v)) = (kv.next(), kv.next()) {
                    let k = k.trim();
                    let v = v.trim();
                    if k == "x" {
                        header_w = v.parse::<usize>().ok();
                    } else if k == "y" {
                        header_h = v.parse::<usize>().ok();
                    }
                }
            }
            continue;
        }
        body.push_str(line);
    }

    let mut cells = Vec::new();
    let mut x: i32 = 0;
    let mut y: i32 = 0;
    let mut max_x: i32 = 0;
    let mut max_y: i32 = 0;
    let mut count: i32 = 0;

    let bytes = body.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i];
        i += 1;
        if ch.is_ascii_whitespace() {
            continue;
        }
        if ch.is_ascii_digit() {
            count = count * 10 + (ch - b'0') as i32;
            continue;
        }
        let n = if count == 0 { 1 } else { count };
        count = 0;

        match ch {
            b'!' => break,
            b'$' => {
                y += n;
                x = 0;
            }
            b'.' | b'b' => {
                x += n;
            }
            b'o' | b'A' => {
                for k in 0..n {
                    cells.push((x + k, y, 1));
                }
                x += n;
                max_x = max_x.max(x);
                max_y = max_y.max(y + 1);
            }
            b'B' | b'C' | b'D' | b'E' | b'F' => {
                let st = (ch - b'A') + 1;
                for k in 0..n {
                    cells.push((x + k, y, st));
                }
                x += n;
                max_x = max_x.max(x);
                max_y = max_y.max(y + 1);
            }
            b'p' | b'q' | b'r' | b's' | b't' | b'u' | b'v' | b'w' | b'x' | b'y' => {
                // Extended Golly multi-char state prefix (ignore high states > 6)
                if i < bytes.len() {
                    i += 1;
                }
                x += n;
            }
            other => {
                return Err(format!("unexpected RLE character '{}'", other as char));
            }
        }
    }

    let width = header_w.unwrap_or(max_x as usize).max(max_x as usize);
    let height = header_h.unwrap_or(max_y as usize).max(max_y as usize);

    Ok(RlePattern {
        width,
        height,
        cells,
    })
}

/// Encode a 2D state array (`states[y][x]` in `0..=6`) to LifeHistory RLE.
pub fn encode_lifehistory_rle(width: usize, height: usize, states: &[Vec<u8>]) -> String {
    let mut out = format!("x = {width}, y = {height}, rule = LifeHistory\n");
    let mut line_len = 0usize;
    let mut pending_newlines = 0usize;

    let push_token = |out: &mut String, line_len: &mut usize, count: usize, ch: char| {
        let tok = if count == 1 {
            ch.to_string()
        } else {
            format!("{count}{ch}")
        };
        if *line_len + tok.len() > 70 {
            out.push('\n');
            *line_len = 0;
        }
        out.push_str(&tok);
        *line_len += tok.len();
    };

    for row in states.iter().take(height) {
        // Trim trailing zeros on each row
        let mut end = width.min(row.len());
        while end > 0 && row[end - 1] == 0 {
            end -= 1;
        }
        if end == 0 {
            pending_newlines += 1;
            continue;
        }
        if pending_newlines > 0 {
            push_token(&mut out, &mut line_len, pending_newlines, '$');
        }

        let mut x = 0;
        while x < end {
            let st = row[x];
            let mut run = 1;
            while x + run < end && row[x + run] == st {
                run += 1;
            }
            let ch = match st {
                0 => '.',
                1 => 'A',
                2 => 'B',
                3 => 'C',
                4 => 'D',
                5 => 'E',
                6 => 'F',
                _ => '.',
            };
            push_token(&mut out, &mut line_len, run, ch);
            x += run;
        }
        pending_newlines = 1;
    }

    out.push_str("!\n");
    out
}

/// Encode a 2-state pattern (`0` or `1`) to standard B3/S23 RLE.
#[allow(dead_code)]
pub fn encode_b3s23_rle(width: usize, height: usize, states: &[Vec<u8>]) -> String {
    let mut out = format!("x = {width}, y = {height}, rule = B3/S23\n");
    let mut line_len = 0usize;
    let mut pending_newlines = 0usize;

    let push_token = |out: &mut String, line_len: &mut usize, count: usize, ch: char| {
        let tok = if count == 1 {
            ch.to_string()
        } else {
            format!("{count}{ch}")
        };
        if *line_len + tok.len() > 70 {
            out.push('\n');
            *line_len = 0;
        }
        out.push_str(&tok);
        *line_len += tok.len();
    };

    for row in states.iter().take(height) {
        let mut end = width.min(row.len());
        while end > 0 && row[end - 1] == 0 {
            end -= 1;
        }
        if end == 0 {
            pending_newlines += 1;
            continue;
        }
        if pending_newlines > 0 {
            push_token(&mut out, &mut line_len, pending_newlines, '$');
        }

        let mut x = 0;
        while x < end {
            let st = row[x] != 0;
            let mut run = 1;
            while x + run < end && (row[x + run] != 0) == st {
                run += 1;
            }
            push_token(&mut out, &mut line_len, run, if st { 'o' } else { 'b' });
            x += run;
        }
        pending_newlines = 1;
    }

    out.push_str("!\n");
    out
}
