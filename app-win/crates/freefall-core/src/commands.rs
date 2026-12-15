use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedCommand {
    Move { x: i32, y: i32 },
    Click { x: i32, y: i32, button: MouseButton, count: u8 },
    Double { x: i32, y: i32 },
    Drag { x1: i32, y1: i32, x2: i32, y2: i32 },
    Scroll { x: i32, y: i32, dx: i32, dy: i32 },
    TypeText { text: String },
    Press { keys: Vec<String> },
    HoldKey { key: String },
    ReleaseKey { key: String },
    HoldMouse { button: MouseButton },
    ReleaseMouse { button: MouseButton },
    Wait { ms: u32 },
    WaitChange { ms: u32 },
    WaitUi { text: String, ms: u32 },
    Inspect { x: i32, y: i32, w: i32, h: i32 },
    NonInput { verb: String },
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CommandParseError {
    #[error("empty or comment line")]
    Ignored,
    #[error("{0}")]
    Invalid(String),
}

pub fn normalize_key_name(raw: &str) -> Option<String> {
    let k = raw.trim().to_ascii_lowercase();
    if k.is_empty() {
        return None;
    }
    let canonical = match k.as_str() {
        "command" | "meta" | "super" | "win" | "⌘" => "cmd",
        "alt" | "opt" | "⌥" => "option",
        "ctrl" | "ctl" | "⌃" => "control",
        "⇧" => "shift",
        "enter" | "ret" | "↩" => "return",
        "esc" => "escape",
        "backspace" | "bksp" => "delete",
        "del" => "forwarddelete",
        "pgup" | "page_up" => "pageup",
        "pgdn" | "page_down" => "pagedown",
        "arrowleft" => "left",
        "arrowright" => "right",
        "arrowup" => "up",
        "arrowdown" => "down",
        "spacebar" => "space",
        "minus" => "-",
        "equal" | "equals" | "plus" => "=",
        "comma" => ",",
        "period" => ".",
        "slash" => "/",
        "backslash" => "\\",
        "semicolon" => ";",
        "quote" => "'",
        "backtick" | "grave" => "`",
        other => other,
    };
    Some(canonical.to_string())
}

pub fn parse_key_combo(combo: &str) -> Option<Vec<String>> {
    let trimmed = combo.trim();
    if trimmed.is_empty() || trimmed == "+" {
        return None;
    }
    let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    let mut parts: Vec<&str> = compact.split('+').collect();
    if parts.last() == Some(&"") && compact.ends_with("++") && parts.len() >= 2 {
        parts.pop();
        if let Some(last) = parts.last_mut() {
            *last = "=";
        }
    }
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_empty() {
            return None;
        }
        out.push(normalize_key_name(part)?);
    }
    if out.is_empty() { None } else { Some(out) }
}

fn unquote(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\''))) {
        let inner = &s[1..s.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\'') => out.push('\''),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(ch);
            }
        }
        out
    } else {
        s.to_string()
    }
}

fn clean_prefix(line: &str) -> String {
    let replaced: String = line
        .chars()
        .map(|c| match c {
            '“' | '”' | '„' => '"',
            '‘' | '’' => '\'',
            _ => c,
        })
        .collect();
    let mut s = replaced.trim().to_string();
    // Strip bullet/numbering prefixes like "- ", "* ", "1. ", "`"
    loop {
        let t = s.trim_start();
        if let Some(rest) = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")).or_else(|| t.strip_prefix("• ")).or_else(|| t.strip_prefix("> ")) {
            s = rest.to_string();
        } else if let Some(pos) = t.find(|c: char| !c.is_ascii_digit()) {
            if pos > 0 && (t[pos..].starts_with(". ") || t[pos..].starts_with(") ")) {
                s = t[pos + 2..].to_string();
            } else {
                s = t.to_string();
                break;
            }
        } else {
            s = t.to_string();
            break;
        }
    }
    let s = s.trim_start_matches('`').trim_end_matches('`').trim().to_string();
    if let Some(open) = s.find('(') {
        if let Some(stripped) = s.trim_end_matches(';').trim().strip_suffix(')') {
            let head = &stripped[..open];
            if !head.is_empty() && head.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return format!("{} {}", head, &stripped[open + 1..]);
            }
        }
    }
    s
}

fn parse_i32_token(tok: &str) -> Result<i32, CommandParseError> {
    let f: f64 = tok.parse().map_err(|_| CommandParseError::Invalid(format!("invalid number {tok:?}")))?;
    if !f.is_finite() || f < (i32::MIN as f64) || f > (i32::MAX as f64) {
        return Err(CommandParseError::Invalid(format!("number out of range {tok:?}")));
    }
    Ok(f.round() as i32)
}

fn split_args(rest: &str) -> Vec<&str> {
    rest.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect()
}

pub fn parse_command_line(line: &str) -> Result<ParsedCommand, CommandParseError> {
    let cleaned = clean_prefix(line);
    if cleaned.is_empty() || cleaned.starts_with('#') || cleaned.starts_with("//") {
        return Err(CommandParseError::Ignored);
    }
    let split_idx = cleaned
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(cleaned.len());
    if split_idx == 0 {
        return Err(CommandParseError::Ignored);
    }
    let raw_verb = cleaned[..split_idx].to_ascii_lowercase();
    let rest = cleaned[split_idx..].trim();
    let verb = match raw_verb.as_str() {
        "doubleclick" | "double_click" | "dblclick" => "double",
        "rightclick" | "right_click" => "click",
        "mouse_move" | "hover" => "move",
        "key" | "hotkey" | "keypress" => "press",
        "sleep" => "wait",
        "write" => "type",
        "finish" => "done",
        other => other,
    };

    match verb {
        "move" => {
            let toks = split_args(rest);
            if toks.len() < 2 {
                return Err(CommandParseError::Invalid("move needs X Y".into()));
            }
            Ok(ParsedCommand::Move {
                x: parse_i32_token(toks[0])?,
                y: parse_i32_token(toks[1])?,
            })
        }
        "double" => {
            let toks = split_args(rest);
            if toks.len() < 2 {
                return Err(CommandParseError::Invalid("double needs X Y".into()));
            }
            Ok(ParsedCommand::Double {
                x: parse_i32_token(toks[0])?,
                y: parse_i32_token(toks[1])?,
            })
        }
        "click" => {
            let toks = split_args(rest);
            if toks.len() < 2 {
                return Err(CommandParseError::Invalid("click needs X Y".into()));
            }
            let x = parse_i32_token(toks[0])?;
            let y = parse_i32_token(toks[1])?;
            let mut button = if raw_verb == "rightclick" || raw_verb == "right_click" {
                MouseButton::Right
            } else {
                MouseButton::Left
            };
            let mut count = 1u8;
            for opt in &toks[2..] {
                match opt.to_ascii_lowercase().as_str() {
                    "left" => button = MouseButton::Left,
                    "right" => button = MouseButton::Right,
                    "middle" => button = MouseButton::Middle,
                    "x1" => count = 1,
                    "x2" => count = 2,
                    "x3" => count = 3,
                    other => {
                        return Err(CommandParseError::Invalid(format!("unknown click option {other:?}")));
                    }
                }
            }
            Ok(ParsedCommand::Click { x, y, button, count })
        }
        "drag" => {
            let toks = split_args(rest);
            if toks.len() < 4 {
                return Err(CommandParseError::Invalid("drag needs X1 Y1 X2 Y2".into()));
            }
            Ok(ParsedCommand::Drag {
                x1: parse_i32_token(toks[0])?,
                y1: parse_i32_token(toks[1])?,
                x2: parse_i32_token(toks[2])?,
                y2: parse_i32_token(toks[3])?,
            })
        }
        "scroll" => {
            let toks = split_args(rest);
            if toks.len() < 4 {
                return Err(CommandParseError::Invalid("scroll needs X Y DX DY".into()));
            }
            Ok(ParsedCommand::Scroll {
                x: parse_i32_token(toks[0])?,
                y: parse_i32_token(toks[1])?,
                dx: parse_i32_token(toks[2])?,
                dy: parse_i32_token(toks[3])?,
            })
        }
        "inspect" => {
            let toks = split_args(rest);
            if toks.len() < 4 {
                return Err(CommandParseError::Invalid("inspect needs X Y W H".into()));
            }
            Ok(ParsedCommand::Inspect {
                x: parse_i32_token(toks[0])?,
                y: parse_i32_token(toks[1])?,
                w: parse_i32_token(toks[2])?,
                h: parse_i32_token(toks[3])?,
            })
        }
        "type" => {
            let body = rest.strip_prefix(':').unwrap_or(rest).trim();
            let text = unquote(body);
            if text.is_empty() {
                return Err(CommandParseError::Invalid("type needs non-empty text".into()));
            }
            Ok(ParsedCommand::TypeText { text })
        }
        "press" => {
            let combo = rest;
            let keys = parse_key_combo(combo)
                .ok_or_else(|| CommandParseError::Invalid(format!("unknown key combo {combo:?}")))?;
            Ok(ParsedCommand::Press { keys })
        }
        "hold" | "release" => {
            let toks = split_args(rest);
            if toks.is_empty() {
                return Err(CommandParseError::Invalid(format!("{verb} needs target")));
            }
            if toks[0].eq_ignore_ascii_case("mouse") {
                let button = match toks.get(1).map(|s| s.to_ascii_lowercase()).as_deref() {
                    None | Some("left") => MouseButton::Left,
                    Some("right") => MouseButton::Right,
                    Some("middle") => MouseButton::Middle,
                    Some(other) => {
                        return Err(CommandParseError::Invalid(format!("unknown mouse button {other:?}")));
                    }
                };
                return Ok(if verb == "hold" {
                    ParsedCommand::HoldMouse { button }
                } else {
                    ParsedCommand::ReleaseMouse { button }
                });
            }
            let key = normalize_key_name(toks[0])
                .ok_or_else(|| CommandParseError::Invalid(format!("unknown key {:?}", toks[0])))?;
            Ok(if verb == "hold" {
                ParsedCommand::HoldKey { key }
            } else {
                ParsedCommand::ReleaseKey { key }
            })
        }
        "wait" => {
            let toks = split_args(rest);
            if toks.is_empty() {
                return Err(CommandParseError::Invalid("wait needs MS".into()));
            }
            let ms = parse_i32_token(toks[0])?;
            if ms < 0 || ms > 10_000 {
                return Err(CommandParseError::Invalid("wait MS out of range (0..10000)".into()));
            }
            Ok(ParsedCommand::Wait { ms: ms as u32 })
        }
        "wait_change" => {
            let toks = split_args(rest);
            let ms = if let Some(tok) = toks.first() {
                parse_i32_token(tok)?
            } else {
                1_000
            };
            if ms < 1 || ms > 10_000 {
                return Err(CommandParseError::Invalid(
                    "wait_change MS out of range (1..10000)".into(),
                ));
            }
            Ok(ParsedCommand::WaitChange { ms: ms as u32 })
        }
        "wait_ui" => {
            let body = rest.trim();
            if body.is_empty() {
                return Err(CommandParseError::Invalid("wait_ui needs needle text".into()));
            }
            let (text, ms) = if let Some(q) = body.chars().next().filter(|&c| c == '"' || c == '\'') {
                if let Some(end_idx) = body[1..].find(q) {
                    let quoted = &body[..end_idx + 2];
                    let tail = body[end_idx + 2..].trim();
                    let ms = if tail.is_empty() {
                        2_000
                    } else {
                        let toks = split_args(tail);
                        parse_i32_token(toks[0])?
                    };
                    (unquote(quoted), ms)
                } else {
                    (unquote(body), 2_000)
                }
            } else {
                let parts: Vec<&str> = body.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Ok(ms_val) = parse_i32_token(parts[parts.len() - 1]) {
                        (parts[..parts.len() - 1].join(" "), ms_val)
                    } else {
                        (body.to_string(), 2_000)
                    }
                } else {
                    (body.to_string(), 2_000)
                }
            };
            if text.trim().is_empty() {
                return Err(CommandParseError::Invalid("wait_ui needs non-empty needle".into()));
            }
            if ms < 1 || ms > 10_000 {
                return Err(CommandParseError::Invalid(
                    "wait_ui MS out of range (1..10000)".into(),
                ));
            }
            Ok(ParsedCommand::WaitUi {
                text,
                ms: ms as u32,
            })
        }
        "say" | "done" | "task" | "note" => Ok(ParsedCommand::NonInput {
            verb: verb.to_string(),
        }),
        _ => Err(CommandParseError::Ignored),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_freefall_commands_and_aliases() {
        assert_eq!(
            parse_command_line("click 120 340 right x2").unwrap(),
            ParsedCommand::Click {
                x: 120,
                y: 340,
                button: MouseButton::Right,
                count: 2
            }
        );
        assert_eq!(
            parse_command_line("1. `click(50, 60)`").unwrap(),
            ParsedCommand::Click {
                x: 50,
                y: 60,
                button: MouseButton::Left,
                count: 1
            }
        );
        assert_eq!(
            parse_command_line("press ctrl+shift+t").unwrap(),
            ParsedCommand::Press {
                keys: vec!["control".into(), "shift".into(), "t".into()]
            }
        );
        assert_eq!(
            parse_command_line("type \"Hello\\nWorld\"").unwrap(),
            ParsedCommand::TypeText {
                text: "Hello\nWorld".into()
            }
        );
        assert_eq!(
            parse_command_line("hold mouse left").unwrap(),
            ParsedCommand::HoldMouse { button: MouseButton::Left }
        );
        assert_eq!(
            parse_command_line("wait_change 650").unwrap(),
            ParsedCommand::WaitChange { ms: 650 }
        );
        assert_eq!(
            parse_command_line("wait_change").unwrap(),
            ParsedCommand::WaitChange { ms: 1000 }
        );
        assert_eq!(
            parse_command_line("wait_ui \"Save As\" 1500").unwrap(),
            ParsedCommand::WaitUi {
                text: "Save As".into(),
                ms: 1500
            }
        );
    }
}
