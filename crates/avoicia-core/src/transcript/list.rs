//! Deterministic list extraction from a cleaned transcript.
//!
//! Pure text: no model, no heap work beyond the item `Vec<String>` and the
//! per-item token iterator. This is what lets the confirm-and-extract phase
//! run while the ASR model is unloaded (see `asr/recognizer/runtime.rs`
//! unload-on-approval).
//!
//! Two emission modes share this parser:
//!   - Item-by-item: `extract_list_items` returns `Vec<String>`; the kernel
//!     emits one `ListItem { index, text, done: true }` per item.
//!   - Token-streaming within an item: `ListTokenStream` yields cumulative
//!     prefixes of one item ("buy", "buy milk", "buy milk and"); the kernel
//!     emits `ListItem { index, text: cumulative, done: false }` and the UI
//!     replaces the row's text rather than appending.

use super::{Transcript, TranscriptLanguage};

/// Hard cap on extracted items. Matches the spirit of the transcript bounds:
/// a spoken list longer than this is almost certainly a mis-split, and the UI
/// list model is bounded too.
pub const MAX_LIST_ITEMS: usize = 32;

/// Hard cap on one item's byte length, matching the transcript token bounds.
pub const MAX_ITEM_BYTES: usize = 256;

/// Leading phrases that name the list command rather than its content. Stripped
/// from the cleaned transcript before parsing so the extracted items are the
/// payload. Matched case-insensitively (ASCII); the longest prefix wins.
///
/// English, French, and Hindi phrases are all listed here. The `split_fragments`
/// pass still uses `TranscriptLanguage` for connectives, so a French utterance
/// with a French command prefix (e.g. "faire une liste de pommes et poires")
/// strips the prefix (matched here) and then splits on " et " (matched in
/// `split_fragments` for `TranscriptLanguage::French`).
const LIST_COMMAND_PREFIXES: &[&str] = &[
    // ── English ─────────────────────────────────────────────────────────────
    "let's make a list of",
    "let's make a list",
    "lets make a list of",
    "lets make a list",
    "let us make a list of",
    "let us make a list",
    "make a list of",
    "make a list",
    "make this a list of",
    "make this a list",
    "make it a list of",
    "make it a list",
    "make these a list of",
    "make these a list",
    "make them a list of",
    "make them a list",
    "turn this into a list of",
    "turn this into a list",
    "turn these into a list of",
    "turn these into a list",
    "list these out",
    "list this out",
    "list them out",
    "list these",
    "list this",
    "list them",
    "list out",
    "as a list of",
    "as a list",
    "bulleted list of",
    "bulleted list",
    "bullets of",
    "bullets",
    "itemize this",
    "itemize these",
    "itemize",
    // ── French ──────────────────────────────────────────────────────────────
    "fais une liste de",
    "fais une liste",
    "faire une liste de",
    "faire une liste",
    "faisons une liste de",
    "faisons une liste",
    "crée une liste de",
    "crée une liste",
    "cree une liste de",
    "cree une liste",
    "mettre cela en liste",
    "mettre ceci en liste",
    "mettre en liste",
    "mets cela en liste",
    "mets ceci en liste",
    "mets en liste",
    "sous forme de liste de",
    "sous forme de liste",
    "en liste de",
    "en liste",
    "liste à puces de",
    "liste à puces",
    "liste a puces de",
    "liste a puces",
    "liste ces éléments",
    "liste ces elements",
    "liste ceci",
    "liste cela",
    "liste-les",
    "liste les",
    // ── Hindi (Devanagari) ──────────────────────────────────────────────────
    "लिस्ट बनाओ",
    "लिस्ट बनाएं",
    "लिस्ट बनाएँ",
    "लिस्ट बनाओ इनका",
    "सूची बनाओ",
    "सूची बनाएं",
    "सूची बनाएँ",
    "सूची बनाओ इनका",
    "इसे लिस्ट में बदलो",
    "इसे लिस्ट में बदलें",
    "इसे सूची में बदलो",
    "इसे सूची में बदलें",
    "लिस्ट में बदलो",
    "लिस्ट में बदलें",
    "सूची में बदलो",
    "सूची में बदलें",
    "लिस्ट के रूप में",
    "सूची के रूप में",
    "बुलेटेड लिस्ट",
    "बिंदुवार सूची",
    // ── Hindi (romanized) ───────────────────────────────────────────────────
    "list banao",
    "list banaye",
    "list banayen",
    "soochi banao",
    "soochi banaye",
    "soochi banayen",
    "suchi banao",
    "suchi banaye",
    "suchi banayen",
    "isay list mein badlo",
    "ise list mein badlo",
    "ise list me badlo",
    "isay list mein badlen",
    "ise list mein badlen",
    "ise soochi mein badlo",
    "ise suchi mein badlo",
    "list ke roop mein",
    "soochi ke roop mein",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListExtraction {
    pub items: Vec<String>,
    /// Count of split points that produced an empty fragment and were dropped
    /// (e.g. "buy milk, , eggs" -> one dropped).
    pub dropped_empty: usize,
    /// True when the input was capped at `MAX_LIST_ITEMS` and the tail was
    /// truncated rather than silently lost.
    pub truncated: bool,
}

/// Extract list items from a cleaned transcript.
///
/// Strips a leading list-command phrase ("make a list of", "list these out",
/// "faire une liste de", "लिस्ट बनाओ", ...) so the extracted items are the
/// payload, then splits on language-appropriate connectives and punctuation,
/// trims each fragment, drops empties, dedupes case-insensitively while
/// preserving the first occurrence's casing, and caps at `MAX_LIST_ITEMS`.
///
/// Never returns an empty `items` for a non-empty input: if no split point is
/// found, the whole cleaned text is one item (so "make a list of apples"
/// yields `["apples"]` rather than `[]`).
pub fn extract_list_items(transcript: &Transcript) -> ListExtraction {
    let raw = transcript.cleaned().trim();
    if raw.is_empty() {
        return ListExtraction {
            items: Vec::new(),
            dropped_empty: 0,
            truncated: false,
        };
    }

    // Strip the list-command prefix so "make a list of apples and oranges"
    // parses the payload "apples and oranges", not the whole command sentence.
    let text = strip_command_prefix(raw);
    if text.is_empty() {
        // The user said only the command phrase ("make a list") — fall back
        // to the raw cleaned text so we never return an empty list for a
        // non-empty input.
        return ListExtraction {
            items: vec![truncate_to_bytes(raw, MAX_ITEM_BYTES).to_string()],
            dropped_empty: 0,
            truncated: false,
        };
    }

    let fragments = split_fragments(text, transcript.language());
    let mut items: Vec<String> = Vec::with_capacity(fragments.len().min(MAX_LIST_ITEMS));
    let mut dropped_empty = 0usize;

    for frag in fragments {
        let trimmed = frag.trim();
        if trimmed.is_empty() {
            dropped_empty += 1;
            continue;
        }
        // Strip a leading ordinal ("1.", "first,") so the item text is the
        // payload, not the numbering the speaker said aloud.
        let payload = strip_leading_ordinal(trimmed).trim();
        if payload.is_empty() {
            dropped_empty += 1;
            continue;
        }
        let bounded = truncate_to_bytes(payload, MAX_ITEM_BYTES);
        // Dedupe case-insensitively; keep first occurrence's casing.
        if !items
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(bounded))
        {
            if items.len() >= MAX_LIST_ITEMS {
                return ListExtraction {
                    items,
                    dropped_empty,
                    truncated: true,
                };
            }
            items.push(bounded.to_string());
        }
    }

    // Fallback: no split point found — the whole payload is the item.
    if items.is_empty() {
        let whole = truncate_to_bytes(text, MAX_ITEM_BYTES).to_string();
        items.push(whole);
    }

    ListExtraction {
        items,
        dropped_empty,
        truncated: false,
    }
}

/// Strip a leading list-command phrase from the cleaned transcript.
///
/// Matches case-insensitively and only on a word boundary (the character after
/// the prefix must not be alphanumeric, so "make a list" matches inside
/// "make a list: a, b" and "make a list of a, b" but not "make a listener").
/// Also strips a leading separator (`:`, `-`, `—`, `,`, `.`, whitespace) before
/// and after the prefix, so "make a list." with a trailing period doesn't leave
/// a bare "." as the payload.
///
/// If nothing matches, returns the input unchanged (trimmed).
fn strip_command_prefix(text: &str) -> &str {
    let trimmed = text.trim_start();
    // Strip a leading separator the speaker might have inserted before the
    // command ("... : make a list").
    let trimmed =
        trimmed.trim_start_matches(|c: char| matches!(c, ':' | '-' | '—' | ',' | '.' | ' '));
    if trimmed.is_empty() {
        return "";
    }
    // Longest match wins. `LIST_COMMAND_PREFIXES` is ordered longest-first
    // for the common phrasings; a shorter prefix is only tried if no longer
    // one matches.
    let mut best: Option<usize> = None;
    for prefix in LIST_COMMAND_PREFIXES {
        if let Some(after) = strip_prefix_ci(trimmed, prefix) {
            // Only accept on a word boundary so "make a list" doesn't eat
            // the start of "make a listener".
            let next_ok = after.chars().next().map_or(true, |c| !c.is_alphanumeric());
            if next_ok {
                // Keep the longest match.
                if best.map_or(true, |b| prefix.len() > b) {
                    best = Some(prefix.len());
                }
            }
        }
    }
    match best {
        Some(len) => {
            let rest = &trimmed[len..];
            // Skip the separator between the prefix and the payload. The
            // trailing `.` is included so "make a list." with no payload
            // trims to "" and hits the raw-text fallback instead of leaving
            // a lone "." as the item.
            rest.trim_start_matches(|c: char| matches!(c, ':' | '-' | '—' | ',' | '.' | ' '))
        }
        None => trimmed,
    }
}

/// `strip_prefix` that ignores ASCII case. Returns the suffix after the prefix
/// if `text` starts with `prefix` (case-insensitively), else `None`.
///
/// Non-ASCII prefix text (Devanagari, accented Latin) is compared
/// case-sensitively because `eq_ignore_ascii_case` only folds ASCII. For the
/// command prefixes here that's sufficient: Devanagari has no case, and the
/// accented French variants are explicitly listed both accented and
/// unaccented.
fn strip_prefix_ci<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    if text.len() < prefix.len() {
        return None;
    }
    let head = text.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        text.get(prefix.len()..)
    } else {
        None
    }
}

/// Cumulative-prefix iterator over one list item, for token-streaming
/// emission. Yields `"buy"`, `"buy milk"`, `"buy milk and"`, ... — the UI
/// replaces the row's text with each yield rather than appending.
///
/// The final yielded prefix equals the full item, so the kernel can mark
/// `done: true` on the last yield and not emit a separate completion event
/// for the item.
pub struct ListTokenStream<'a> {
    full: &'a str,
    byte_end: usize,
    done: bool,
}

impl<'a> ListTokenStream<'a> {
    /// Start streaming an item. Caller emits `ListItem { index, text, done }`
    /// for each `next()` yield, setting `done` on the final one.
    pub fn new(item: &'a str) -> Self {
        Self {
            full: item,
            byte_end: 0,
            done: false,
        }
    }

    /// True once the full item has been yielded. The iterator's last item is
    /// always the complete string (never a truncated prefix).
    pub fn is_done(&self) -> bool {
        self.done
    }
}

impl<'a> Iterator for ListTokenStream<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let bytes = self.full.as_bytes();
        // Advance past the next space (or to the end), landing on a char
        // boundary. Whitespace separates tokens; we keep the space *between*
        // tokens in the cumulative prefix so "buy milk" renders correctly.
        let mut end = self.byte_end;
        while end < bytes.len() && bytes[end] != b' ' {
            end += 1;
        }
        if end < bytes.len() {
            // Include the separator space in the prefix, then advance past it.
            end += 1;
        }
        // Defensive: ensure a char boundary (byte scan above only stops at
        // ASCII space, which is a boundary, but be explicit).
        while end < self.full.len() && !self.full.is_char_boundary(end) {
            end += 1;
        }
        self.byte_end = end;
        if end >= self.full.len() {
            self.done = true;
        }
        Some(&self.full[..end])
    }
}

/// Convenience for the kernel: emit all items token-by-token through a
/// callback. `on_token(index, cumulative_text, is_last)` is called for each
/// prefix; `index` is the item's 0-based position.
pub fn stream_list_items<F>(items: &[String], mut on_token: F)
where
    F: FnMut(u32, &str, bool),
{
    for (idx, item) in items.iter().enumerate() {
        let index = idx as u32;
        let mut stream = ListTokenStream::new(item);
        while let Some(prefix) = stream.next() {
            on_token(index, prefix, stream.is_done());
        }
    }
}

/// Language-appropriate split. Returns owned fragments (borrowing would need
/// a lifetime tied to the connectives, not worth it for ≤32 fragments).
fn split_fragments(text: &str, language: TranscriptLanguage) -> Vec<String> {
    // Pass 1: punctuation that always splits (language-independent).
    let out = split_on_punctuation(text);

    // Pass 2: language connectives, applied to each punctuation fragment.
    let connectives: &[&str] = match language {
        TranscriptLanguage::English => &[" and ", " then ", " also ", " plus "],
        TranscriptLanguage::French => &[" et ", " puis ", " ensuite "],
        // Devanagari connectives with spaces; the romanized forms are also
        // matched because ASR output for Hindi is sometimes romanized.
        TranscriptLanguage::Hindi => &[" और ", " फिर ", " तथा ", " aur ", " phir ", " tatha "],
        // Unknown: only the punctuation pass, plus the English connectives as
        // a conservative secondary hint (they're rare in non-English speech
        // and split cleanly when present).
        TranscriptLanguage::Unknown => &[" and ", " then "],
    };

    let mut next = Vec::new();
    for frag in out {
        let mut pieces = vec![frag];
        for conn in connectives {
            let mut split_any = Vec::new();
            for piece in pieces {
                for part in piece.split(conn) {
                    split_any.push(part.to_string());
                }
            }
            pieces = split_any;
        }
        next.extend(pieces);
    }
    next
}

/// Split on commas, semicolons, and the Devanagari danda. Does not split on
/// periods inside numbers ("1,250.50") — a `.` only splits when followed by
/// whitespace or end-of-string, so decimal points survive. Also does not
/// split on a comma that separates digit groups ("1,250.50").
///
/// When the splitter is a `.` that ends a numeric ordinal ("1.", "2."), the
/// trailing digit run is stripped from the previous fragment so the ordinal
/// doesn't leak into the item text.
fn split_on_punctuation(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        let is_splitter = match c {
            ',' => {
                // Comma splits except when it separates digit groups in a
                // number like "1,250.50".
                let prev = i.checked_sub(1).and_then(|j| chars.get(j)).copied();
                let next = chars.get(i + 1).copied();
                let both_digits = matches!(prev, Some(ch) if ch.is_ascii_digit())
                    && matches!(next, Some(ch) if ch.is_ascii_digit());
                !both_digits
            }
            ';' | '।' | '॥' => true,
            '.' => {
                // Period splits only at a boundary, not inside "1,250.50".
                let next = chars.get(i + 1).copied();
                matches!(next, None | Some(' '))
            }
            _ => false,
        };
        if is_splitter {
            // If the splitter is a '.' that terminates a numeric ordinal
            // ("1.", "2."), strip the trailing digit run from `current` so
            // the ordinal doesn't leak into the previous item. If `current`
            // was only the ordinal digits, it becomes empty and is dropped
            // by the caller.
            if c == '.' {
                let trimmed_len = current
                    .trim_end_matches(|ch: char| ch.is_ascii_digit())
                    .len();
                if trimmed_len != current.len() {
                    current.truncate(trimmed_len);
                }
            }
            out.push(std::mem::take(&mut current));
        } else {
            current.push(c);
        }
    }
    out.push(current);
    out
}

/// Strip a leading ordinal: "1.", "1)", "1 ", or "first,"/"first:"/"first.".
/// Numeric ordinals strip on any separator or space; word ordinals strip only
/// when followed by punctuation, so "first aid kit" keeps "first".
///
/// A `.` followed by a digit is a decimal point ("250.50"), not an ordinal
/// terminator, so it is not stripped.
fn strip_leading_ordinal(s: &str) -> &str {
    let s = s.trim_start();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i > 0 && i < bytes.len() && matches!(bytes[i], b'.' | b')' | b' ') {
        // Only treat "123." as an ordinal when the "." is NOT followed by a
        // digit — "250.50" is a decimal, not an ordinal followed by "50".
        let is_decimal_point = bytes[i] == b'.'
            && bytes.get(i + 1).is_some_and(|b| b.is_ascii_digit());
        if !is_decimal_point {
            return s[i + 1..].trim_start();
        }
    }
    for word in ["first", "second", "third", "fourth", "fifth"] {
        if s.len() > word.len()
            && s.is_char_boundary(word.len())
            && s[..word.len()].eq_ignore_ascii_case(word)
            && matches!(s.as_bytes()[word.len()], b',' | b':' | b'.' | b')')
        {
            return s[word.len() + 1..].trim_start();
        }
    }
    s
}

fn truncate_to_bytes(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::{CleanupPolicy, TranscriptLanguage, clean_transcript};

    fn t(raw: &str, lang: TranscriptLanguage) -> Transcript {
        clean_transcript(raw, lang, CleanupPolicy::Conservative).unwrap()
    }

    #[test]
    fn splits_english_on_and_then() {
        let tr = t(
            "buy milk and eggs then call mom",
            TranscriptLanguage::English,
        );
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["buy milk", "eggs", "call mom"]);
        assert!(!ex.truncated);
    }

    #[test]
    fn splits_on_commas() {
        let tr = t("apples, bananas, oranges", TranscriptLanguage::English);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["apples", "bananas", "oranges"]);
    }

    #[test]
    fn preserves_decimal_numbers() {
        let tr = t("pay 1,250.50 and 300", TranscriptLanguage::English);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["pay 1,250.50", "300"]);
    }

    #[test]
    fn strips_numeric_ordinals() {
        let tr = t("1. buy milk 2. call mom", TranscriptLanguage::English);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["buy milk", "call mom"]);
    }

    #[test]
    fn does_not_strip_word_first_in_content() {
        let tr = t("first aid kit, batteries", TranscriptLanguage::English);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["first aid kit", "batteries"]);
    }

    #[test]
    fn hindi_connective_aur() {
        let tr = t("दूध और अंडे फिर दूध", TranscriptLanguage::Hindi);
        let ex = extract_list_items(&tr);
        // "दूध" appears twice; dedupe keeps the first.
        assert_eq!(ex.items, vec!["दूध", "अंडे"]);
    }

    #[test]
    fn dedupes_case_insensitively() {
        let tr = t("Buy Milk, buy milk, EGGS", TranscriptLanguage::English);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["Buy Milk", "EGGS"]);
    }

    #[test]
    fn no_split_yields_single_item() {
        let tr = t("apples", TranscriptLanguage::English);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["apples"]);
    }

    #[test]
    fn unknown_language_splits_on_punctuation_only() {
        let tr = t("apples, bananas, oranges", TranscriptLanguage::Unknown);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["apples", "bananas", "oranges"]);
    }

    #[test]
    fn caps_at_max_items_and_marks_truncated() {
        let raw = (0..MAX_LIST_ITEMS + 5)
            .map(|i| format!("item{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let tr = t(&raw, TranscriptLanguage::English);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items.len(), MAX_LIST_ITEMS);
        assert!(ex.truncated);
    }

    // ── English command-prefix stripping tests ──

    #[test]
    fn strips_make_a_list_prefix() {
        let tr = t(
            "make a list of apples, bananas, oranges",
            TranscriptLanguage::English,
        );
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["apples", "bananas", "oranges"]);
    }

    #[test]
    fn strips_lets_make_a_list_prefix() {
        let tr = t(
            "let's make a list: buy milk, eggs",
            TranscriptLanguage::English,
        );
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["buy milk", "eggs"]);
    }

    #[test]
    fn strips_turn_this_into_a_list_prefix() {
        let tr = t(
            "turn this into a list: pay rent and pay internet",
            TranscriptLanguage::English,
        );
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["pay rent", "pay internet"]);
    }

    #[test]
    fn strips_list_these_out_prefix() {
        let tr = t(
            "list these out: milk, eggs, bread",
            TranscriptLanguage::English,
        );
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["milk", "eggs", "bread"]);
    }

    #[test]
    fn strips_case_insensitively() {
        let tr = t(
            "MAKE A LIST OF APPLES, BANANAS",
            TranscriptLanguage::English,
        );
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["APPLES", "BANANAS"]);
    }

    #[test]
    fn does_not_strip_longer_word_starting_with_prefix() {
        // "make a listener" should not lose "make a list" — the prefix match
        // requires a word boundary after it.
        let tr = t("make a listener, do this", TranscriptLanguage::English);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["make a listener", "do this"]);
    }

    #[test]
    fn command_only_input_falls_back_to_raw() {
        // User said only "make a list" with no payload. We should not return
        // an empty items Vec; fall back to the cleaned text.
        let tr = t("make a list", TranscriptLanguage::English);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["make a list"]);
    }

    // ── Trailing-period edge case ──

    #[test]
    fn command_with_trailing_period_falls_back_to_raw() {
        // "make a list." — the trailing "." must not become the sole item.
        // strip_command_prefix trims the "." after the prefix, leaving empty
        // text, which hits the raw-text fallback.
        let tr = t("make a list.", TranscriptLanguage::English);
        let ex = extract_list_items(&tr);
        assert!(
            ex.items.len() == 1 && ex.items[0].starts_with("make a list"),
            "expected fallback to raw text, got {:?}",
            ex.items
        );
    }

    #[test]
    fn command_with_trailing_period_and_payload() {
        // "make a list. apples, bananas" — the period after the command
        // should not survive into the first item.
        let tr = t("make a list. apples, bananas", TranscriptLanguage::English);
        let ex = extract_list_items(&tr);
        // The period is trimmed by strip_command_prefix before splitting, so
        // "apples" has no leading punctuation.
        assert_eq!(ex.items, vec!["apples", "bananas"]);
    }

    // ── French command-prefix and split tests ──

    #[test]
    fn strips_french_faire_une_liste_prefix() {
        let tr = t(
            "faire une liste de pommes, bananes, oranges",
            TranscriptLanguage::French,
        );
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["pommes", "bananes", "oranges"]);
    }

    #[test]
    fn strips_french_fais_une_liste_prefix() {
        let tr = t("fais une liste: lait, œufs", TranscriptLanguage::French);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["lait", "œufs"]);
    }

    #[test]
    fn splits_french_on_et_puis() {
        let tr = t(
            "acheter du lait et des œufs puis appeler maman",
            TranscriptLanguage::French,
        );
        let ex = extract_list_items(&tr);
        assert_eq!(
            ex.items,
            vec!["acheter du lait", "des œufs", "appeler maman"]
        );
    }

    #[test]
    fn strips_accented_french_prefix() {
        let tr = t(
            "crée une liste de pommes et poires",
            TranscriptLanguage::French,
        );
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["pommes", "poires"]);
    }

    // ── Hindi command-prefix and split tests ──

    #[test]
    fn strips_hindi_list_banao_prefix() {
        let tr = t("लिस्ट बनाओ: दूध, अंडे, रोटी", TranscriptLanguage::Hindi);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["दूध", "अंडे", "रोटी"]);
    }

    #[test]
    fn strips_hindi_soochi_banao_prefix() {
        let tr = t("सूची बनाओ: सेब, केला, संतरा", TranscriptLanguage::Hindi);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["सेब", "केला", "संतरा"]);
    }

    #[test]
    fn strips_hindi_romanized_list_banao_prefix() {
        let tr = t("list banao: doodh, ande", TranscriptLanguage::Hindi);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["doodh", "ande"]);
    }

    #[test]
    fn splits_hindi_on_aur_phir() {
        let tr = t("दूध और अंडे फिर रोटी", TranscriptLanguage::Hindi);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["दूध", "अंडे", "रोटी"]);
    }

    #[test]
    fn hindi_prefix_with_aur_split() {
        // Both the prefix strip and the " और " connective split fire.
        let tr = t("लिस्ट बनाओ: दूध और अंडे", TranscriptLanguage::Hindi);
        let ex = extract_list_items(&tr);
        assert_eq!(ex.items, vec!["दूध", "अंडे"]);
    }

    // ── Token-streaming tests ──

    #[test]
    fn token_stream_yields_cumulative_prefixes() {
        let item = "buy milk and eggs";
        let prefixes: Vec<&str> = ListTokenStream::new(item).collect();
        assert_eq!(
            prefixes,
            vec!["buy ", "buy milk ", "buy milk and ", "buy milk and eggs"]
        );
    }

    #[test]
    fn token_stream_final_prefix_is_full_item() {
        let item = "call mom";
        let mut last = "";
        for p in ListTokenStream::new(item) {
            last = p;
        }
        assert_eq!(last, item);
    }

    #[test]
    fn token_stream_single_token_item() {
        let prefixes: Vec<&str> = ListTokenStream::new("apples").collect();
        assert_eq!(prefixes, vec!["apples"]);
    }

    #[test]
    fn token_stream_is_done_flag() {
        let mut s = ListTokenStream::new("a b");
        let first = s.next().unwrap();
        assert_eq!(first, "a ");
        assert!(!s.is_done());
        let second = s.next().unwrap();
        assert_eq!(second, "a b");
        assert!(s.is_done());
        assert!(s.next().is_none());
    }

    #[test]
    fn token_stream_handles_devanagari() {
        let item = "दूध और अंडे";
        let prefixes: Vec<&str> = ListTokenStream::new(item).collect();
        // Each prefix is a valid char boundary; the cumulative text ends on a
        // full word (space-delimited).
        assert_eq!(prefixes.last().copied(), Some(item));
        for p in &prefixes {
            assert!(item.starts_with(p));
        }
    }

    #[test]
    fn token_stream_handles_french_accents() {
        let item = "crème brûlée aux œufs";
        let prefixes: Vec<&str> = ListTokenStream::new(item).collect();
        // Each prefix ends on a valid UTF-8 boundary (the byte scan stops at
        // ASCII spaces, which are boundaries, and the explicit is_char_boundary
        // walk guards accented bytes).
        assert_eq!(prefixes.last().copied(), Some(item));
        for p in &prefixes {
            assert!(item.starts_with(p));
        }
    }

    #[test]
    fn stream_list_items_emits_index_and_last_flag() {
        let items = vec!["buy milk".to_string(), "call mom".to_string()];
        let mut seen: Vec<(u32, String, bool)> = Vec::new();
        stream_list_items(&items, |idx, text, last| {
            seen.push((idx, text.to_string(), last));
        });
        // Item 0: "buy " (not last), "buy milk" (last).
        // Item 1: "call " (not last), "call mom" (last).
        assert_eq!(
            seen,
            vec![
                (0, "buy ".to_string(), false),
                (0, "buy milk".to_string(), true),
                (1, "call ".to_string(), false),
                (1, "call mom".to_string(), true),
            ]
        );
    }
}
