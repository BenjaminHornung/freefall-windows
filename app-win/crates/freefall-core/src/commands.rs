use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SemanticTarget {
    UiName(String),
    UiId(String),
    OcrText(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpectTarget {
    Ui(String),
    Text(String),
    Window(String),
    Visual(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedCommand {
    Move { x: i32, y: i32 },
    Click { x: i32, y: i32, button: MouseButton, count: u8 },
    Double { x: i32, y: i32 },
    Drag { x1: i32, y1: i32, x2: i32, y2: i32 },
    Stroke { points: Vec<(i32, i32)> },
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
    WaitSettle { quiet_ms: u64, max_ms: u64 },
    ClickSemantic { target: SemanticTarget },
    TypeSemantic { target: SemanticTarget, text: String },
    Expect { target: ExpectTarget, timeout_ms: u64 },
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
        "backspace" | "bksp" => "backspace",
        "del" | "delete" | "forwarddelete" | "entf" => "delete",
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

fn tokenize_args(input: &str) -> Result<Vec<String>, CommandParseError> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut has_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars();
    while let Some(ch) = chars.next() {
        match quote {
            Some(delimiter) => {
                if ch == '\\' {
                    match chars.next() {
                        Some('n') => current.push('\n'),
                        Some('t') => current.push('\t'),
                        Some('"') => current.push('"'),
                        Some('\'') => current.push('\''),
                        Some('\\') => current.push('\\'),
                        Some(other) => {
                            current.push('\\');
                            current.push(other);
                        }
                        None => current.push('\\'),
                    }
                } else if ch == delimiter {
                    quote = None;
                } else {
                    current.push(ch);
                }
            }
            None => {
                if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                    has_token = true;
                } else if ch.is_whitespace() {
                    if has_token {
                        tokens.push(std::mem::take(&mut current));
                        has_token = false;
                    }
                } else {
                    current.push(ch);
                    has_token = true;
                }
            }
        }
    }
    if quote.is_some() {
        return Err(CommandParseError::Invalid("unterminated quoted string".into()));
    }
    if has_token {
        tokens.push(current);
    }
    Ok(tokens)
}

fn parse_u64_token(tok: &str, label: &str) -> Result<u64, CommandParseError> {
    if tok.starts_with('-') {
        return Err(CommandParseError::Invalid(format!(
            "{label} must be non-negative (got {tok:?})"
        )));
    }
    tok.parse::<u64>()
        .map_err(|_| CommandParseError::Invalid(format!("invalid {label} {tok:?}")))
}

fn is_semantic_target_token(raw: &str) -> bool {
    raw.starts_with("ui:") || raw.starts_with("ui#") || raw.starts_with("text:")
}

fn non_empty_target_value(value: &str, kind: &str) -> Result<String, CommandParseError> {
    if value.trim().is_empty() {
        return Err(CommandParseError::Invalid(format!(
            "{kind} target needs a non-empty value"
        )));
    }
    Ok(value.to_string())
}

fn parse_semantic_target(raw: &str) -> Result<SemanticTarget, CommandParseError> {
    if let Some(value) = raw.strip_prefix("ui:") {
        return Ok(SemanticTarget::UiName(non_empty_target_value(value, "ui")?));
    }
    if let Some(value) = raw.strip_prefix("ui#") {
        return Ok(SemanticTarget::UiId(non_empty_target_value(value, "ui")?));
    }
    if let Some(value) = raw.strip_prefix("text:") {
        return Ok(SemanticTarget::OcrText(non_empty_target_value(value, "text")?));
    }
    Err(CommandParseError::Invalid(format!(
        "expected semantic target ui:\"...\", ui#id, or text:\"...\" (got {raw:?})"
    )))
}

fn parse_expect_target(raw: &str) -> Result<ExpectTarget, CommandParseError> {
    if let Some(value) = raw.strip_prefix("ui:") {
        return Ok(ExpectTarget::Ui(non_empty_target_value(value, "ui")?));
    }
    if let Some(value) = raw.strip_prefix("text:") {
        return Ok(ExpectTarget::Text(non_empty_target_value(value, "text")?));
    }
    if let Some(value) = raw.strip_prefix("window:") {
        return Ok(ExpectTarget::Window(non_empty_target_value(value, "window")?));
    }
    if let Some(value) = raw.strip_prefix("visual:") {
        return Ok(ExpectTarget::Visual(non_empty_target_value(value, "visual")?));
    }
    Err(CommandParseError::Invalid(format!(
        "expected expect target ui:\"...\", text:\"...\", window:\"...\", or visual:\"...\" (got {raw:?})"
    )))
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
            if is_semantic_target_token(rest) {
                let toks = tokenize_args(rest)?;
                if toks.len() != 1 {
                    return Err(CommandParseError::Invalid(
                        "click semantic target takes a single target".into(),
                    ));
                }
                let target = parse_semantic_target(&toks[0])?;
                return Ok(ParsedCommand::ClickSemantic { target });
            }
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
        "stroke" => {
            let toks = split_args(rest);
            if toks.len() % 2 != 0 {
                return Err(CommandParseError::Invalid(
                    "stroke needs an even number of coordinates (x y pairs)".into(),
                ));
            }
            if toks.len() < 4 {
                return Err(CommandParseError::Invalid(
                    "stroke needs at least 2 points (x1 y1 x2 y2 ...)".into(),
                ));
            }
            if toks.len() > 128 {
                return Err(CommandParseError::Invalid(
                    "stroke supports at most 64 points".into(),
                ));
            }
            let mut points = Vec::with_capacity(toks.len() / 2);
            for pair in toks.chunks_exact(2) {
                points.push((parse_i32_token(pair[0])?, parse_i32_token(pair[1])?));
            }
            Ok(ParsedCommand::Stroke { points })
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
            if is_semantic_target_token(body) {
                let toks = tokenize_args(body)?;
                let target = parse_semantic_target(&toks[0])?;
                let text = toks[1..].join(" ");
                if text.is_empty() {
                    return Err(CommandParseError::Invalid(
                        "type semantic target needs non-empty text".into(),
                    ));
                }
                return Ok(ParsedCommand::TypeSemantic { target, text });
            }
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
        "wait_settle" => {
            let toks = tokenize_args(rest)?;
            if toks.len() > 2 {
                return Err(CommandParseError::Invalid(
                    "wait_settle takes at most quiet_ms and max_ms".into(),
                ));
            }
            let quiet_ms = match toks.first() {
                Some(tok) => parse_u64_token(tok, "wait_settle quiet_ms")?,
                None => 120,
            };
            let max_ms = match toks.get(1) {
                Some(tok) => parse_u64_token(tok, "wait_settle max_ms")?,
                None => 1_200,
            };
            Ok(ParsedCommand::WaitSettle { quiet_ms, max_ms })
        }
        "expect" => {
            let toks = tokenize_args(rest)?;
            if toks.is_empty() {
                return Err(CommandParseError::Invalid("expect needs a target".into()));
            }
            if toks.len() > 2 {
                return Err(CommandParseError::Invalid(
                    "expect takes a target and optional timeout_ms".into(),
                ));
            }
            let target = parse_expect_target(&toks[0])?;
            let timeout_ms = match toks.get(1) {
                Some(tok) => parse_u64_token(tok, "expect timeout_ms")?,
                None => 0,
            };
            Ok(ParsedCommand::Expect { target, timeout_ms })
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

    #[test]
    fn maps_delete_and_backspace_to_windows_semantics() {
        assert_eq!(
            parse_command_line("press delete").unwrap(),
            ParsedCommand::Press {
                keys: vec!["delete".into()]
            }
        );
        assert_eq!(
            parse_command_line("press del").unwrap(),
            ParsedCommand::Press {
                keys: vec!["delete".into()]
            }
        );
        assert_eq!(
            parse_command_line("press forwarddelete").unwrap(),
            ParsedCommand::Press {
                keys: vec!["delete".into()]
            }
        );
        assert_eq!(
            parse_command_line("press entf").unwrap(),
            ParsedCommand::Press {
                keys: vec!["delete".into()]
            }
        );
        assert_eq!(
            parse_command_line("press backspace").unwrap(),
            ParsedCommand::Press {
                keys: vec!["backspace".into()]
            }
        );
        assert_eq!(
            parse_command_line("press bksp").unwrap(),
            ParsedCommand::Press {
                keys: vec!["backspace".into()]
            }
        );
    }

    #[test]
    fn parses_stroke_polyline_and_rejects_invalid_point_counts() {
        assert_eq!(
            parse_command_line("stroke 10 20 30 40 50 60").unwrap(),
            ParsedCommand::Stroke {
                points: vec![(10, 20), (30, 40), (50, 60)]
            }
        );
        let max_points: Vec<String> = (0..64).map(|i| format!("{} {}", i, i * 2)).collect();
        assert_eq!(
            parse_command_line(&format!("stroke {}", max_points.join(" "))).unwrap(),
            ParsedCommand::Stroke {
                points: (0..64).map(|i| (i, i * 2)).collect()
            }
        );
        assert_invalid("stroke");
        assert_invalid("stroke 1 2");
        assert_invalid("stroke 1 2 3");
        assert_invalid("stroke 1 2 3 4 5");
        let too_many: Vec<String> = (0..65).map(|i| format!("{} {}", i, i)).collect();
        assert_invalid(&format!("stroke {}", too_many.join(" ")));
    }

    fn assert_invalid(line: &str) {
        match parse_command_line(line) {
            Err(CommandParseError::Invalid(_)) => {}
            other => panic!("expected Invalid for {line:?}, got {other:?}"),
        }
    }

    #[test]
    fn parses_wait_settle_defaults_and_custom_timings() {
        assert_eq!(
            parse_command_line("wait_settle").unwrap(),
            ParsedCommand::WaitSettle {
                quiet_ms: 120,
                max_ms: 1_200,
            }
        );
        assert_eq!(
            parse_command_line("wait_settle 100 900").unwrap(),
            ParsedCommand::WaitSettle {
                quiet_ms: 100,
                max_ms: 900,
            }
        );
        assert_eq!(
            parse_command_line("wait_settle 250").unwrap(),
            ParsedCommand::WaitSettle {
                quiet_ms: 250,
                max_ms: 1_200,
            }
        );
        assert_invalid("wait_settle -1");
        assert_invalid("wait_settle 100 900 1200");
    }

    #[test]
    fn parses_semantic_click_targets() {
        assert_eq!(
            parse_command_line("click ui:\"Speichern\"").unwrap(),
            ParsedCommand::ClickSemantic {
                target: SemanticTarget::UiName("Speichern".into()),
            }
        );
        assert_eq!(
            parse_command_line("click ui:Speichern").unwrap(),
            ParsedCommand::ClickSemantic {
                target: SemanticTarget::UiName("Speichern".into()),
            }
        );
        assert_eq!(
            parse_command_line("click ui:'Save As'").unwrap(),
            ParsedCommand::ClickSemantic {
                target: SemanticTarget::UiName("Save As".into()),
            }
        );
        assert_eq!(
            parse_command_line(r#"click ui:"Say \"Hi\"""#).unwrap(),
            ParsedCommand::ClickSemantic {
                target: SemanticTarget::UiName("Say \"Hi\"".into()),
            }
        );
        assert_eq!(
            parse_command_line("click ui#e12").unwrap(),
            ParsedCommand::ClickSemantic {
                target: SemanticTarget::UiId("e12".into()),
            }
        );
        assert_eq!(
            parse_command_line("click text:\"OK\"").unwrap(),
            ParsedCommand::ClickSemantic {
                target: SemanticTarget::OcrText("OK".into()),
            }
        );
        assert_eq!(
            parse_command_line("click text:OK").unwrap(),
            ParsedCommand::ClickSemantic {
                target: SemanticTarget::OcrText("OK".into()),
            }
        );
    }

    #[test]
    fn parses_semantic_type_targets_and_text() {
        assert_eq!(
            parse_command_line("type ui:\"Name\" \"Hello World\"").unwrap(),
            ParsedCommand::TypeSemantic {
                target: SemanticTarget::UiName("Name".into()),
                text: "Hello World".into(),
            }
        );
        assert_eq!(
            parse_command_line("type ui#e3 \"Hello\"").unwrap(),
            ParsedCommand::TypeSemantic {
                target: SemanticTarget::UiId("e3".into()),
                text: "Hello".into(),
            }
        );
        assert_eq!(
            parse_command_line(r#"type ui:'Name' 'It\'s fine'"#).unwrap(),
            ParsedCommand::TypeSemantic {
                target: SemanticTarget::UiName("Name".into()),
                text: "It's fine".into(),
            }
        );
        assert_eq!(
            parse_command_line(r#"type ui:"Name" "Hello \"World\"""#).unwrap(),
            ParsedCommand::TypeSemantic {
                target: SemanticTarget::UiName("Name".into()),
                text: "Hello \"World\"".into(),
            }
        );
        assert_eq!(
            parse_command_line("type ui:Name unquoted text").unwrap(),
            ParsedCommand::TypeSemantic {
                target: SemanticTarget::UiName("Name".into()),
                text: "unquoted text".into(),
            }
        );
        assert_invalid("type ui:Name");
        assert_invalid("type ui:Name \"\"");
    }

    #[test]
    fn parses_expect_targets_and_optional_timeout() {
        assert_eq!(
            parse_command_line("expect ui:\"Saved\"").unwrap(),
            ParsedCommand::Expect {
                target: ExpectTarget::Ui("Saved".into()),
                timeout_ms: 0,
            }
        );
        assert_eq!(
            parse_command_line("expect text:\"Done\" 500").unwrap(),
            ParsedCommand::Expect {
                target: ExpectTarget::Text("Done".into()),
                timeout_ms: 500,
            }
        );
        assert_eq!(
            parse_command_line("expect window:\"Notepad\"").unwrap(),
            ParsedCommand::Expect {
                target: ExpectTarget::Window("Notepad".into()),
                timeout_ms: 0,
            }
        );
        assert_eq!(
            parse_command_line("expect window:'Untitled - Notepad' 1500").unwrap(),
            ParsedCommand::Expect {
                target: ExpectTarget::Window("Untitled - Notepad".into()),
                timeout_ms: 1_500,
            }
        );
        assert_eq!(
            parse_command_line("expect text:Done 250").unwrap(),
            ParsedCommand::Expect {
                target: ExpectTarget::Text("Done".into()),
                timeout_ms: 250,
            }
        );
        assert_eq!(
            parse_command_line("expect visual:\"Orange table is visible\" 1500").unwrap(),
            ParsedCommand::Expect {
                target: ExpectTarget::Visual("Orange table is visible".into()),
                timeout_ms: 1500,
            }
        );
    }

    #[test]
    fn rejects_malformed_and_empty_semantic_targets() {
        for line in [
            "click ui:\"\"",
            "click ui#",
            "click text:",
            "click ui:\"Save",
            "click ui:\"Save\" extra",
            "expect",
            "expect ui:\"\"",
            "expect text:",
            "expect window:",
            "expect visual:\"\"",
            "expect bogus:\"value\"",
            "expect text:\"Done\" -5",
            "expect text:\"Done\" later",
            "expect text:\"Done\" 500 600",
        ] {
            assert_invalid(line);
        }
    }
}
