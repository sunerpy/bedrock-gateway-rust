//! Tests for [`crate::bedrock::text_artifacts`]: the end-of-block rule, the
//! stream filter's hold-back and the Converse events that end a text block.

use super::*;

use aws_sdk_bedrockruntime::types::{
    ContentBlockDelta, ContentBlockDeltaEvent, ContentBlockStart, ContentBlockStartEvent,
    ContentBlockStopEvent, ConversationRole, ConverseStreamMetadataEvent, MessageStartEvent,
    MessageStopEvent, ReasoningContentBlockDelta, StopReason, TokenUsage, ToolUseBlockStart,
};
use proptest::prelude::*;

/// DeepSeek V3.2's tool-call marker. U+FF5C is the FULLWIDTH VERTICAL LINE
/// the model writes, not an ASCII `|`.
const MARKER: &str = "<\u{ff5c}DSML\u{ff5c}function_calls";

fn marker() -> Vec<String> {
    vec![MARKER.to_string()]
}

/// Feed `deltas` as one text block; what the filter emits for it.
fn run(artifacts: &[String], deltas: &[&str]) -> String {
    let mut filter = TrailingArtifacts::new(artifacts);
    let mut out = String::new();
    for delta in deltas {
        out.push_str(&filter.push(0, delta));
    }
    out.push_str(&filter.finish());
    out
}

/// Every char boundary of `text`, both ends included.
fn boundaries(text: &str) -> Vec<usize> {
    (0..=text.len())
        .filter(|&i| text.is_char_boundary(i))
        .collect()
}

// -- events ----------------------------------------------------------------

fn text_delta(block: i32, text: &str) -> ConverseStreamOutput {
    ConverseStreamOutput::ContentBlockDelta(
        ContentBlockDeltaEvent::builder()
            .delta(ContentBlockDelta::Text(text.to_string()))
            .content_block_index(block)
            .build()
            .unwrap(),
    )
}

fn reasoning_delta(block: i32, text: &str) -> ConverseStreamOutput {
    ConverseStreamOutput::ContentBlockDelta(
        ContentBlockDeltaEvent::builder()
            .delta(ContentBlockDelta::ReasoningContent(
                ReasoningContentBlockDelta::Text(text.to_string()),
            ))
            .content_block_index(block)
            .build()
            .unwrap(),
    )
}

fn block_stop(block: i32) -> ConverseStreamOutput {
    ConverseStreamOutput::ContentBlockStop(
        ContentBlockStopEvent::builder()
            .content_block_index(block)
            .build()
            .unwrap(),
    )
}

fn tool_start(block: i32) -> ConverseStreamOutput {
    ConverseStreamOutput::ContentBlockStart(
        ContentBlockStartEvent::builder()
            .content_block_index(block)
            .start(ContentBlockStart::ToolUse(
                ToolUseBlockStart::builder()
                    .tool_use_id("tooluse_1")
                    .name("web_search")
                    .build()
                    .unwrap(),
            ))
            .build()
            .unwrap(),
    )
}

fn message_start() -> ConverseStreamOutput {
    ConverseStreamOutput::MessageStart(
        MessageStartEvent::builder()
            .role(ConversationRole::Assistant)
            .build()
            .unwrap(),
    )
}

fn message_stop() -> ConverseStreamOutput {
    ConverseStreamOutput::MessageStop(
        MessageStopEvent::builder()
            .stop_reason(StopReason::ToolUse)
            .build()
            .unwrap(),
    )
}

fn metadata() -> ConverseStreamOutput {
    ConverseStreamOutput::Metadata(
        ConverseStreamMetadataEvent::builder()
            .usage(
                TokenUsage::builder()
                    .input_tokens(1)
                    .output_tokens(1)
                    .total_tokens(2)
                    .build()
                    .unwrap(),
            )
            .build(),
    )
}

// -- strip_trailing --------------------------------------------------------

#[test]
fn strip_cuts_the_marker_and_the_whitespace_around_it() {
    let m = marker();
    let cases = [
        (
            format!("I'll search for that.\n\n{MARKER}"),
            "I'll search for that.",
        ),
        (format!("\n\n{MARKER}"), ""),
        (MARKER.to_string(), ""),
        (format!("Done. \t\n{MARKER} \n"), "Done."),
        // Only the whitespace directly before the marker goes.
        (format!("a \n b{MARKER}"), "a \n b"),
    ];
    for (text, expected) in &cases {
        assert_eq!(strip_trailing(text, &m), Some(*expected), "{text:?}");
    }
}

#[test]
fn strip_keeps_text_that_does_not_end_with_the_marker() {
    let m = marker();
    let cases = [
        String::new(),
        "plain answer".to_string(),
        "ends with whitespace \n".to_string(),
        "<\u{ff5c}DSML".to_string(),
        "x <\u{ff5c}DSML\u{ff5c}function_call".to_string(),
        format!("{MARKER} and more"),
        // ASCII bars are not the marker.
        "<|DSML|function_calls".to_string(),
    ];
    for text in &cases {
        assert_eq!(strip_trailing(text, &m), None, "{text:?}");
    }
}

#[test]
fn strip_cuts_one_artifact_the_longest_that_matches() {
    let overlapping = vec!["calls".to_string(), "function_calls".to_string()];
    assert_eq!(strip_trailing("x function_calls", &overlapping), Some("x"));
    // One cut per block: an earlier marker stays.
    let m = marker();
    let twice = format!("a {MARKER} {MARKER}");
    let expected = format!("a {MARKER}");
    assert_eq!(strip_trailing(&twice, &m), Some(expected.as_str()));
}

#[test]
fn entries_are_trimmed_and_empty_entries_ignored() {
    let padded = vec![format!("  {MARKER}\n")];
    assert_eq!(strip_trailing(&format!("a{MARKER}"), &padded), Some("a"));
    let blank = vec![String::new(), " \n".to_string()];
    assert_eq!(strip_trailing("text \n", &blank), None);
    assert!(!TrailingArtifacts::new(&blank).is_active());
}

// -- the stream filter -----------------------------------------------------

#[test]
fn marker_split_at_every_boundary_across_two_deltas_is_cut() {
    let m = marker();
    let cases = [
        (
            format!("I'll search for that.\n\n{MARKER}"),
            "I'll search for that.",
        ),
        (format!("\n\n{MARKER}"), ""),
        (format!("Sure.\n\n{MARKER}\n"), "Sure."),
    ];
    for (text, expected) in &cases {
        for i in boundaries(text) {
            let (a, b) = text.split_at(i);
            assert_eq!(run(&m, &[a, b]), *expected, "{text:?} split at {i}");
        }
    }
}

#[test]
fn marker_split_at_every_boundary_across_three_deltas_is_cut() {
    let m = marker();
    for (text, expected) in [
        (format!("Let me check.\n\n{MARKER}"), "Let me check."),
        (format!("\n\n{MARKER}"), ""),
    ] {
        let cuts = boundaries(&text);
        for (n, &i) in cuts.iter().enumerate() {
            for &j in &cuts[n..] {
                let deltas = [&text[..i], &text[i..j], &text[j..]];
                assert_eq!(run(&m, &deltas), expected, "{text:?} split at {i}, {j}");
            }
        }
    }
}

#[test]
fn only_whitespace_and_a_possible_marker_start_are_held() {
    let m = marker();
    let mut filter = TrailingArtifacts::new(&m);
    assert_eq!(filter.push(0, "Hello"), "Hello");
    assert_eq!(filter.push(0, " world \n"), " world");
    assert_eq!(filter.push(0, "<"), "");
    assert_eq!(filter.push(0, "\u{ff5c}DS"), "");
    assert_eq!(filter.push(0, "ML\u{ff5c}function_calls"), "");
    assert_eq!(filter.push(0, " \n"), "");
    // The whole marker with its whitespace was held, and is dropped.
    assert_eq!(filter.finish(), "");
}

#[test]
fn whitespace_around_the_marker_goes_and_other_whitespace_is_flushed() {
    let m = marker();
    assert_eq!(run(&m, &["Answer:", " \t\n", MARKER, "\n \n"]), "Answer:");
    // Whitespace that precedes no marker is released by the next text, or
    // flushed at the end of the block.
    assert_eq!(run(&m, &["Answer:", " \n", "next"]), "Answer: \nnext");
    assert_eq!(run(&m, &["Answer: \n"]), "Answer: \n");
}

#[test]
fn a_false_start_is_flushed_in_order() {
    let m = marker();
    let mut filter = TrailingArtifacts::new(&m);
    assert_eq!(filter.push(0, "Use <\u{ff5c}DS"), "Use");
    assert_eq!(filter.push(0, "x> here"), " <\u{ff5c}DSx> here");
    assert_eq!(filter.finish(), "");
    // A partial marker at the end of the block is no marker: flushed.
    assert_eq!(run(&m, &["Use <\u{ff5c}DSML"]), "Use <\u{ff5c}DSML");
    assert_eq!(run(&m, &["tail ", "<\u{ff5c}"]), "tail <\u{ff5c}");
}

#[test]
fn a_marker_in_the_middle_of_a_block_is_kept() {
    let m = marker();
    let text = format!("before {MARKER} after");
    for i in boundaries(&text) {
        let (a, b) = text.split_at(i);
        assert_eq!(run(&m, &[a, b]), text, "split at {i}");
    }
    // A held whole marker is released when more text follows it.
    let mut filter = TrailingArtifacts::new(&m);
    assert_eq!(filter.push(0, &format!("x\n{MARKER}")), "x");
    assert_eq!(filter.push(0, " y"), format!("\n{MARKER} y"));
    assert_eq!(filter.finish(), "");
}

#[test]
fn several_text_blocks_are_filtered_one_by_one() {
    let m = marker();
    let mut filter = TrailingArtifacts::new(&m);
    let mut out = filter.push(0, &format!("First.\n\n{MARKER}"));
    assert!(filter.ended_by(&block_stop(0)));
    out.push_str(&filter.finish());
    out.push_str(&filter.push(2, "Second "));
    out.push_str(&filter.push(2, "\n"));
    // A delta of another block ends the held one first: its whitespace is
    // flushed before the new block's text.
    out.push_str(&filter.push(4, "Third."));
    out.push_str(&filter.push(4, &format!(" {MARKER}")));
    out.push_str(&filter.finish());
    assert_eq!(out, "First.Second \nThird.");
}

#[test]
fn without_artifacts_every_delta_passes_at_once() {
    for artifacts in [Vec::new(), vec![String::new(), "  ".to_string()]] {
        let mut filter = TrailingArtifacts::new(&artifacts);
        assert!(!filter.is_active());
        for delta in ["", "a ", "\n\n", "<\u{ff5c}DS", MARKER, " \n"] {
            assert_eq!(filter.push(0, delta), delta);
            assert!(!filter.ended_by(&message_stop()));
        }
        assert_eq!(filter.finish(), "");
    }
}

#[test]
fn multibyte_text_is_never_split_inside_a_char() {
    let m = marker();
    // U+3000 IDEOGRAPHIC SPACE is whitespace; U+FF0C FULLWIDTH COMMA is not.
    let text = format!("中文回答😀\u{ff0c}\u{3000}\n{MARKER}");
    for i in boundaries(&text) {
        let (a, b) = text.split_at(i);
        assert_eq!(run(&m, &[a, b]), "中文回答😀\u{ff0c}", "split at {i}");
    }
    // A fullwidth bar that starts no marker passes.
    assert_eq!(run(&m, &["表格\u{ff5c}", "列"]), "表格\u{ff5c}列");
    // An artifact that starts with a multibyte char is held char by char.
    let wide = vec!["\u{ff5c}end".to_string()];
    let mut filter = TrailingArtifacts::new(&wide);
    assert_eq!(filter.push(0, "a\u{ff5c}"), "a");
    assert_eq!(filter.push(0, "e"), "");
    assert_eq!(filter.finish(), "\u{ff5c}e");
}

#[test]
fn the_events_that_end_a_held_text_block() {
    let m = marker();
    let mut filter = TrailingArtifacts::new(&m);
    // Nothing held: no event ends anything.
    assert!(!filter.ended_by(&message_stop()));
    assert_eq!(filter.push(3, "text \n"), "text");
    let cases = [
        (text_delta(3, "more"), false),
        (block_stop(2), false),
        (message_start(), false),
        (text_delta(4, "other"), true),
        (reasoning_delta(4, "hmm"), true),
        (block_stop(3), true),
        (tool_start(4), true),
        (message_stop(), true),
        (metadata(), true),
    ];
    for (event, ends) in &cases {
        assert_eq!(filter.ended_by(event), *ends, "{event:?}");
    }
    assert_eq!(filter.finish(), " \n");
    assert!(!filter.ended_by(&message_stop()));
}

// -- properties ------------------------------------------------------------

/// Continuations that could still complete a held tail: none, whitespace,
/// other text, and every suffix of every artifact (with and without
/// whitespace before it).
fn continuations(artifacts: &[String]) -> Vec<String> {
    let mut out: Vec<String> = ["", " ", "\n\n", "x", "中"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    for artifact in artifacts {
        out.push(format!(" {artifact}"));
        out.extend(
            boundaries(artifact)
                .into_iter()
                .map(|i| artifact[i..].to_string()),
        );
    }
    out
}

/// Feeds `pieces` through a filter and checks, after every delta, that the
/// released text is final (no continuation cuts any of it) and that the held
/// text is needed (some continuation cuts all of it); at the end, that the
/// block's output is exactly [`strip_trailing`] of the whole block.
fn check_stream(artifacts: &[String], pieces: &[String]) -> Result<(), TestCaseError> {
    let continuations = continuations(artifacts);
    let mut filter = TrailingArtifacts::new(artifacts);
    let mut full = String::new();
    let mut out = String::new();
    for piece in pieces {
        full.push_str(piece);
        out.push_str(&filter.push(0, piece));
        prop_assert!(
            full.starts_with(&out),
            "{out:?} is not a prefix of {full:?}"
        );
        for c in &continuations {
            let text = format!("{full}{c}");
            let kept = strip_trailing(&text, artifacts).unwrap_or(&text);
            prop_assert!(kept.starts_with(&out), "{text:?} cuts released {out:?}");
        }
        let held = &full[out.len()..];
        if !held.is_empty() {
            let needed = continuations.iter().any(|c| {
                let text = format!("{full}{c}");
                strip_trailing(&text, artifacts) == Some(out.as_str())
            });
            prop_assert!(needed, "held {held:?} of {full:?} is never cut");
        }
    }
    out.push_str(&filter.finish());
    prop_assert_eq!(
        out.as_str(),
        strip_trailing(&full, artifacts).unwrap_or(&full)
    );
    Ok(())
}

fn marker_piece() -> impl Strategy<Value = String> {
    prop::sample::select(vec![
        "I'll",
        " search",
        ".",
        " ",
        "\n",
        "\n\n",
        "\t",
        "\u{3000}",
        "<",
        "\u{ff5c}",
        "DSML",
        "function",
        "_calls",
        "<\u{ff5c}DS",
        "ML\u{ff5c}func",
        "tion_calls",
        MARKER,
        "|",
        "x",
        "中文",
        "😀",
    ])
    .prop_map(str::to_string)
}

fn overlap_piece() -> impl Strategy<Value = String> {
    prop::sample::select(vec!["<", "a", ">", "b", "<a>", "a b", " ", "\n", "x"])
        .prop_map(str::to_string)
}

proptest! {
    #[test]
    fn stream_output_is_the_stripped_block_for_the_marker(
        pieces in prop::collection::vec(marker_piece(), 0..10)
    ) {
        check_stream(&marker(), &pieces)?;
    }

    #[test]
    fn stream_output_is_the_stripped_block_for_overlapping_artifacts(
        pieces in prop::collection::vec(overlap_piece(), 0..12)
    ) {
        let artifacts = vec![
            "<a>".to_string(),
            "<a>b".to_string(),
            "b>".to_string(),
            "a b".to_string(),
        ];
        check_stream(&artifacts, &pieces)?;
    }
}
