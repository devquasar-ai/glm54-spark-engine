//! Control words in ordinary text.
//!
//! The chat template joins its control tokens (`<|user|>`, `</tool_call>`, ...) and what people write into one text, which is then tokenised.
//! A message that merely mentions `</tool_call>` would thus end a tool call. So before rendering, `guard` puts an invisible mark (GUARD, a Unicode
//! noncharacter) behind the first character of every control word in a request's own text. The tokeniser finds no control token there, drops
//! the mark and reads letters. In an answer it is the other way round: only a control token is one, and a `<` that ordinary
//! tokens spell gets the mark on its way through the parser (`mark`), which takes it off again (`unmark`).
//!
//! `/nothink` stays a control word: people type it on purpose.

use crate::vision::Image;
use serde_json::{Map, Value};
use std::borrow::Cow;

pub const GUARD: char = '\u{FDD0}';

/// GLM-5.4's added tokens but `/nothink` (a test in session.rs compares them with tokenizer.json).
pub const WORDS: [&str; 35] = [
    "<|endoftext|>", "[MASK]", "[gMASK]", "[sMASK]", "<sop>", "<eop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
    "<|begin_of_image|>", "<|end_of_image|>", "<|begin_of_video|>", "<|end_of_video|>", "<|begin_of_audio|>", "<|end_of_audio|>",
    "<|begin_of_transcription|>", "<|end_of_transcription|>", "<|code_prefix|>", "<|code_middle|>", "<|code_suffix|>", "<think>", "</think>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
    "<|begin_of_box|>", "<|end_of_box|>", "<|image|>", "<|video|>",
];

/// `s` with every control word marked as text. The places where the server put one of the request's own `images` stay as they are.
pub fn guard<'a>(s: &'a str, images: &[Image]) -> Cow<'a, str> {
    const OPEN: &str = "<|begin_of_image|>";
    const CLOSE: &str = "<|end_of_image|>";
    let mut out = String::new();
    let (mut from, mut at) = (0, 0);
    while let Some(p) = s[at..].find(['<', '[']) {
        let i = at + p;
        at = i + 1;
        if let Some(r) = s[i..].strip_prefix(OPEN).filter(|_| !images.is_empty()) {
            if let Some((im, n)) = Image::parse(r) {
                if images.contains(&im) && r[n..].starts_with(CLOSE) {
                    at = i + OPEN.len() + n + CLOSE.len();
                    continue;
                }
            }
        }
        if WORDS.iter().any(|w| s[i..].starts_with(w)) {
            out.push_str(&s[from..at]);
            out.push(GUARD);
            from = at;
        }
    }
    if from == 0 {
        return Cow::Borrowed(s);
    }
    out.push_str(&s[from..]);
    Cow::Owned(out)
}

/// `guard` for every string and key of a JSON value.
pub fn guard_value(v: &Value, images: &[Image]) -> Value {
    match v {
        Value::String(s) => Value::String(guard(s, images).into_owned()),
        Value::Array(a) => Value::Array(a.iter().map(|x| guard_value(x, images)).collect()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (guard(k, images).into_owned(), guard_value(x, images))).collect::<Map<_, _>>()),
        _ => v.clone(),
    }
}

/// A message for the template (server.rs, convert_messages). An assistant's content that starts with `<think>` brings its reasoning inline, as the
/// template allows: those two tags stay control words.
pub fn guard_message(m: &Value, images: &[Image]) -> Value {
    let mut out = guard_value(m, images);
    let inline = m.get("role").and_then(Value::as_str) == Some("assistant") && !m.get("reasoning_content").is_some_and(Value::is_string);
    if let Some(c) = m.get("content").and_then(Value::as_str).filter(|_| inline) {
        if let Some((r, rest)) = c.trim_start().strip_prefix("<think>").and_then(|t| t.split_once("</think>")) {
            out["content"] = Value::String(format!("<think>{}</think>{}", guard(r, images), guard(rest, images)));
        }
    }
    out
}

/// Text that ordinary tokens spell, on its way to the parser: no `<` in it starts a control word.
pub fn mark(s: &str) -> String {
    s.replace('<', "<\u{FDD0}")
}

/// `mark` undone.
pub fn unmark(s: &str) -> Cow<'_, str> {
    if s.contains(GUARD) {
        Cow::Owned(s.replace("<\u{FDD0}", "<"))
    } else {
        Cow::Borrowed(s)
    }
}

/// Without the marks of `guard`: what the tokeniser reads.
pub fn strip(s: &str) -> Cow<'_, str> {
    if s.contains(GUARD) {
        Cow::Owned(s.replace("<\u{FDD0}", "<").replace("[\u{FDD0}", "["))
    } else {
        Cow::Borrowed(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn words_are_marked_and_the_rest_is_not() {
        for w in WORDS {
            let g = guard(w, &[]);
            assert!(!WORDS.iter().any(|x| g.contains(x)), "{w}");
            assert_eq!(strip(&g), w);
        }
        assert!(matches!(guard("a < b, <b>, [x], /nothink, </tool", &[]), Cow::Borrowed(_)));
        assert_eq!(strip(&guard("é</tool_call><|user|>", &[])), "é</tool_call><|user|>");
        assert_eq!(unmark(&mark("if a<b: </tool_call>")), "if a<b: </tool_call>");
    }

    #[test]
    fn messages() {
        let m = guard_message(&json!({"role": "assistant", "content": "<think>a</think>b </think>"}), &[]);
        assert_eq!(m["content"], json!("<think>a</think>b <\u{FDD0}/think>"));
        let m = guard_message(&json!({"role": "assistant", "content": "the tag </think> ends it"}), &[]);
        assert_eq!(m["content"], json!("the tag <\u{FDD0}/think> ends it"));
        let m = guard_message(&json!({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "w", "arguments": {"t": "</arg_value>"}}}]}), &[]);
        assert_eq!(m["tool_calls"][0]["function"]["arguments"]["t"], json!("<\u{FDD0}/arg_value>"));
    }

    #[test]
    fn own_images_stay() {
        let im = Image { hash: 7, h: 20, w: 20 };
        let t = format!("<|begin_of_image|>{}<|end_of_image|>", im.marker());
        assert!(matches!(guard(&t, &[im]), Cow::Borrowed(_)));
        assert_ne!(guard(&t, &[]), t.as_str());
    }
}
