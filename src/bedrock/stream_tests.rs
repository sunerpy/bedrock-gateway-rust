//! Unit and property-based tests for the streaming state machine.
//!
//! Relocated out of `stream.rs` for code organization (see the
//! sidecar-test convention in `AGENTS.md`). The original inline `#[test]`
//! functions are preserved verbatim as FLAT functions here; `use super::*;`
//! resolves to the implementation `stream` module exactly as the inline
//! `mod tests` did before the move. New augmenting unit tests and a
//! property-based `prop_tests` submodule are appended below.
//!
//! Golden streaming parity (Bedrock event stream → OpenAI SSE chunks, driven
//! through the REAL `StreamState::map_event` + `assert_stream_eq`) lives in the
//! offline corpus at `tests/golden/corpus.rs` (`stream_*` cases). The async
//! wrapper [`converse_stream_to_openai`] is intentionally not unit-tested: its
//! `EventReceiver` cannot be constructed outside the SDK crate (its `new` is
//! `pub(crate)`), so the entire parity surface is exercised through the pure
//! `map_event` state machine instead — see the module docs on `stream.rs`.
//!
//! All tests run OFFLINE with no AWS credentials and no `sleep`/wait: the state
//! machine is driven with in-memory SDK events, never timers.

use super::*;
use std::collections::HashMap;

use aws_sdk_bedrockruntime::types::{
    ContentBlockDeltaEvent, ContentBlockStartEvent, ContentBlockStopEvent, ConversationRole,
    MessageStartEvent, MessageStopEvent, ReasoningContentBlockDelta, StopReason, TokenUsage,
    ToolUseBlockDelta, ToolUseBlockStart,
};
use serde_json::json;

use crate::bedrock::capsule::{decode_capsule, CapsuleKeyring, CapsuleRuntime};
use crate::error::AppError;

const MODEL: &str = "anthropic.claude-3-sonnet-20240229-v1:0";
const MID: &str = "chatcmpl-test";
const RID: &str = "req-test";

fn t0() -> Instant {
    Instant::now()
}

// -- builders for SDK events ---------------------------------------------

fn ev_message_start(role: ConversationRole) -> ConverseStreamOutput {
    ConverseStreamOutput::MessageStart(MessageStartEvent::builder().role(role).build().unwrap())
}

fn ev_text(text: &str, block: i32) -> ConverseStreamOutput {
    ConverseStreamOutput::ContentBlockDelta(
        ContentBlockDeltaEvent::builder()
            .delta(ContentBlockDelta::Text(text.to_string()))
            .content_block_index(block)
            .build()
            .unwrap(),
    )
}

fn ev_reasoning_text(text: &str, block: i32) -> ConverseStreamOutput {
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

fn ev_reasoning_signature(sig: &str, block: i32) -> ConverseStreamOutput {
    ConverseStreamOutput::ContentBlockDelta(
        ContentBlockDeltaEvent::builder()
            .delta(ContentBlockDelta::ReasoningContent(
                ReasoningContentBlockDelta::Signature(sig.to_string()),
            ))
            .content_block_index(block)
            .build()
            .unwrap(),
    )
}

fn ev_reasoning_redacted(bytes: &[u8], block: i32) -> ConverseStreamOutput {
    ConverseStreamOutput::ContentBlockDelta(
        ContentBlockDeltaEvent::builder()
            .delta(ContentBlockDelta::ReasoningContent(
                ReasoningContentBlockDelta::RedactedContent(aws_smithy_types::Blob::new(bytes)),
            ))
            .content_block_index(block)
            .build()
            .unwrap(),
    )
}

fn capsule_keyring() -> CapsuleKeyring {
    CapsuleKeyring::new(
        HashMap::from([("current".to_string(), b"stream-test-key".to_vec())]),
        Some("current".to_string()),
    )
}

fn capsule_runtime(encoder_enabled: bool) -> Arc<CapsuleRuntime> {
    Arc::new(CapsuleRuntime {
        keyring: capsule_keyring(),
        encoder_enabled,
    })
}

fn tool_call(chunk: &ChatStreamResponse) -> &ToolCall {
    chunk.choices[0]
        .delta
        .tool_calls
        .as_ref()
        .and_then(|calls| calls.first())
        .expect("tool-call delta")
}

fn ev_tool_start(block: i32, id: &str, name: &str) -> ConverseStreamOutput {
    ConverseStreamOutput::ContentBlockStart(
        ContentBlockStartEvent::builder()
            .start(ContentBlockStart::ToolUse(
                ToolUseBlockStart::builder()
                    .tool_use_id(id)
                    .name(name)
                    .build()
                    .unwrap(),
            ))
            .content_block_index(block)
            .build()
            .unwrap(),
    )
}

fn ev_tool_input(block: i32, input: &str) -> ConverseStreamOutput {
    ConverseStreamOutput::ContentBlockDelta(
        ContentBlockDeltaEvent::builder()
            .delta(ContentBlockDelta::ToolUse(
                ToolUseBlockDelta::builder().input(input).build().unwrap(),
            ))
            .content_block_index(block)
            .build()
            .unwrap(),
    )
}

fn ev_block_stop(block: i32) -> ConverseStreamOutput {
    ConverseStreamOutput::ContentBlockStop(
        ContentBlockStopEvent::builder()
            .content_block_index(block)
            .build()
            .unwrap(),
    )
}

fn ev_message_stop(reason: StopReason) -> ConverseStreamOutput {
    ConverseStreamOutput::MessageStop(
        MessageStopEvent::builder()
            .stop_reason(reason)
            .build()
            .unwrap(),
    )
}

fn ev_metadata(
    input: i32,
    output: i32,
    total: i32,
    cache_read: Option<i32>,
    cache_write: Option<i32>,
) -> ConverseStreamOutput {
    let mut usage = TokenUsage::builder()
        .input_tokens(input)
        .output_tokens(output)
        .total_tokens(total);
    if let Some(r) = cache_read {
        usage = usage.cache_read_input_tokens(r);
    }
    if let Some(w) = cache_write {
        usage = usage.cache_write_input_tokens(w);
    }
    ConverseStreamOutput::Metadata(
        aws_sdk_bedrockruntime::types::ConverseStreamMetadataEvent::builder()
            .usage(usage.build().unwrap())
            .build(),
    )
}

// -- messageStart → role delta -------------------------------------------

#[test]
fn message_start_emits_role_delta() {
    let mut st = StreamState::new();
    let chunk = st
        .map_event(
            &ev_message_start(ConversationRole::Assistant),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("role chunk");
    assert_eq!(chunk.object, "chat.completion.chunk");
    assert_eq!(chunk.id, MID);
    assert_eq!(chunk.model, MODEL);
    assert_eq!(chunk.choices.len(), 1);
    assert_eq!(chunk.choices[0].delta.role.as_deref(), Some("assistant"));
    assert_eq!(chunk.choices[0].delta.content.as_deref(), Some(""));
    assert!(chunk.choices[0].finish_reason.is_none());
    assert!(chunk.usage.is_none());
}

// -- plain text stream ----------------------------------------------------

#[test]
fn text_delta_emits_content() {
    let mut st = StreamState::new();
    let chunk = st
        .map_event(&ev_text("Hello", 0), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("text");
    assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("Hello"));
    assert!(chunk.choices[0].delta.role.is_none());
    // No <think> open, so no closing tag is prepended.
    assert!(!chunk.choices[0]
        .delta
        .content
        .as_deref()
        .unwrap()
        .contains("</think>"));
}

// -- reasoning open/close <think> transitions ----------------------------

#[test]
fn reasoning_opens_think_then_text_closes_it() {
    let mut st = StreamState::new();

    // First reasoning delta opens <think>.
    let c1 = st
        .map_event(
            &ev_reasoning_text("let me think", 0),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("r1");
    assert_eq!(
        c1.choices[0].delta.content.as_deref(),
        Some("<think>let me think")
    );
    assert!(st.think_emitted);

    // Subsequent reasoning delta does NOT re-open.
    let c2 = st
        .map_event(&ev_reasoning_text(" more", 0), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("r2");
    assert_eq!(c2.choices[0].delta.content.as_deref(), Some(" more"));
    assert!(st.think_emitted);

    // Transition to regular text prepends </think>.
    let c3 = st
        .map_event(&ev_text("the answer", 0), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("t");
    assert_eq!(
        c3.choices[0].delta.content.as_deref(),
        Some("</think>the answer")
    );
    assert!(!st.think_emitted);
}

#[test]
fn signature_closes_open_think() {
    let mut st = StreamState::new();
    st.map_event(&ev_reasoning_text("hmm", 0), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("open");
    assert!(st.think_emitted);
    let c = st
        .map_event(
            &ev_reasoning_signature("sig-abc", 0),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("sig closes");
    assert_eq!(c.choices[0].delta.content.as_deref(), Some("</think>"));
    assert!(!st.think_emitted);
}

#[test]
fn signature_without_open_think_is_skipped() {
    let mut st = StreamState::new();
    // No <think> open → signature yields nothing.
    let out = st
        .map_event(
            &ev_reasoning_signature("sig", 0),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps");
    assert!(out.is_none());
    assert!(!st.think_emitted);
}

#[test]
fn message_stop_closes_open_think_first() {
    let mut st = StreamState::new();
    st.map_event(
        &ev_reasoning_text("thinking", 0),
        MODEL,
        MID,
        true,
        RID,
        t0(),
    )
    .expect("event maps")
    .expect("open");
    assert!(st.think_emitted);
    // messageStop while think open closes the tag and retains the terminal reason.
    let c = st
        .map_event(
            &ev_message_stop(StopReason::EndTurn),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("close");
    assert_eq!(c.choices[0].delta.content.as_deref(), Some("</think>"));
    assert_eq!(c.choices[0].finish_reason.as_deref(), Some("stop"));
    assert!(!st.think_emitted);
}

// -- messageStop finish_reason -------------------------------------------

#[test]
fn message_stop_emits_finish_reason() {
    let mut st = StreamState::new();
    let c = st
        .map_event(
            &ev_message_stop(StopReason::EndTurn),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("stop");
    assert_eq!(c.choices[0].finish_reason.as_deref(), Some("stop"));
    // delta is empty.
    assert!(c.choices[0].delta.content.is_none());
    assert!(c.choices[0].delta.role.is_none());
}

#[test]
fn message_stop_tool_use_maps_to_tool_calls() {
    let mut st = StreamState::new();
    let c = st
        .map_event(
            &ev_message_stop(StopReason::ToolUse),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("stop");
    assert_eq!(c.choices[0].finish_reason.as_deref(), Some("tool_calls"));
}

#[test]
fn message_stop_max_tokens_maps_to_length() {
    let mut st = StreamState::new();
    let c = st
        .map_event(
            &ev_message_stop(StopReason::MaxTokens),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("stop");
    assert_eq!(c.choices[0].finish_reason.as_deref(), Some("length"));
}

// -- #8: open tool block at truncation is not dropped --------------------

#[test]
fn tool_block_open_at_stop_is_flushed() {
    let mut st = StreamState::new();
    let mut chunks = Vec::new();
    // contentBlockStart(toolUse) → contentBlockDelta(input) → messageStop
    // (max_tokens) with NO contentBlockStop. Each tool piece is emitted as
    // its own chunk at arrival, so a missing contentBlockStop drops nothing.
    let events = vec![
        ev_tool_start(0, "call-open", "get_weather"),
        ev_tool_input(0, "{\"city\":\"Paris\"}"),
        ev_message_stop(StopReason::MaxTokens),
    ];
    for e in &events {
        if let Some(c) = st
            .map_event(e, MODEL, MID, true, RID, t0())
            .expect("event maps")
        {
            chunks.push(c);
        }
    }

    // The tool-call delta chunk(s) carry the id/name and the accumulated
    // arguments.
    let tool_chunks: Vec<&ChatStreamResponse> = chunks
        .iter()
        .filter(|c| {
            c.choices
                .first()
                .is_some_and(|ch| ch.delta.tool_calls.is_some())
        })
        .collect();
    assert!(
        !tool_chunks.is_empty(),
        "at least one tool-call delta chunk must be emitted"
    );
    let start = tool_chunks[0].choices[0].delta.tool_calls.as_ref().unwrap();
    assert_eq!(start[0].id.as_deref(), Some("call-open"));
    assert_eq!(start[0].function.name.as_deref(), Some("get_weather"));
    let frag = tool_chunks[1].choices[0].delta.tool_calls.as_ref().unwrap();
    assert_eq!(frag[0].function.arguments, "{\"city\":\"Paris\"}");

    // The finish chunk carries finish_reason "length" (max_tokens).
    let finish = chunks
        .iter()
        .find(|c| {
            c.choices
                .first()
                .and_then(|ch| ch.finish_reason.as_deref())
                .is_some()
        })
        .expect("a finish chunk");
    assert_eq!(finish.choices[0].finish_reason.as_deref(), Some("length"));
}

// -- content block stop is inert -----------------------------------------

#[test]
fn content_block_stop_yields_nothing() {
    let mut st = StreamState::new();
    assert!(st
        .map_event(&ev_block_stop(0), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .is_none());
}

// -- tool-call streaming (start + delta) ---------------------------------

#[test]
fn tool_call_start_then_input_fragments() {
    let mut st = StreamState::new();

    // contentBlockStart → initial tool_call delta with id/name, empty args.
    let start = st
        .map_event(
            &ev_tool_start(1, "tool-xyz", "get_weather"),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("start");
    let calls = start.choices[0]
        .delta
        .tool_calls
        .as_ref()
        .expect("tool_calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].index, Some(0)); // first synthesized index is 0
    assert_eq!(calls[0].id.as_deref(), Some("tool-xyz"));
    assert_eq!(calls[0].r#type, "function");
    assert_eq!(calls[0].function.name.as_deref(), Some("get_weather"));
    assert_eq!(calls[0].function.arguments, "");

    // Input fragments carry arguments only. Repeating id/name would make
    // OpenAI-compatible SDKs concatenate them into invalid values.
    let frag = st
        .map_event(&ev_tool_input(1, "{\"city\":"), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("frag1");
    let calls = frag.choices[0].delta.tool_calls.as_ref().expect("tc");
    assert_eq!(calls[0].index, Some(0));
    assert!(calls[0].id.is_none());
    assert!(calls[0].function.name.is_none());
    assert_eq!(calls[0].function.arguments, "{\"city\":");

    let frag2 = st
        .map_event(&ev_tool_input(1, "\"Paris\"}"), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("frag2");
    let calls = frag2.choices[0].delta.tool_calls.as_ref().expect("tc");
    assert_eq!(calls[0].function.arguments, "\"Paris\"}");
}

#[test]
fn tool_call_indices_are_contiguous_across_blocks() {
    let mut st = StreamState::new();
    // Bedrock uses block indices 3 and 5; OpenAI indices must be 0 and 1.
    let a = st
        .map_event(&ev_tool_start(3, "id-a", "fa"), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("a");
    let b = st
        .map_event(&ev_tool_start(5, "id-b", "fb"), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("b");
    assert_eq!(
        a.choices[0].delta.tool_calls.as_ref().unwrap()[0].index,
        Some(0)
    );
    assert_eq!(
        b.choices[0].delta.tool_calls.as_ref().unwrap()[0].index,
        Some(1)
    );

    // A later input fragment on block 3 keeps index 0.
    let frag = st
        .map_event(&ev_tool_input(3, "{}"), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("frag");
    assert_eq!(
        frag.choices[0].delta.tool_calls.as_ref().unwrap()[0].index,
        Some(0)
    );
}

#[test]
fn tool_input_without_prior_start_has_no_id_or_name() {
    let mut st = StreamState::new();
    // No contentBlockStart was seen for this block.
    let frag = st
        .map_event(&ev_tool_input(7, "{\"a\":1}"), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("frag");
    let calls = frag.choices[0].delta.tool_calls.as_ref().expect("tc");
    assert_eq!(calls[0].index, Some(0)); // freshly allocated contiguous index
    assert!(calls[0].id.is_none());
    assert!(calls[0].function.name.is_none());
    assert_eq!(calls[0].function.arguments, "{\"a\":1}");
}

// -- metadata usage chunk: include_usage on/off --------------------------

#[test]
fn metadata_usage_chunk_with_include_usage() {
    let mut st = StreamState::new();
    // Rebuild-from-parts: input=9, cacheRead=4, cacheWrite=7, output=5.
    // prompt = 9+4+7 = 20; total = 20+5 = 25.
    let c = st
        .map_event(
            &ev_metadata(9, 5, 20, Some(4), Some(7)),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("usage chunk");
    // Empty choices for the usage chunk (per OpenAI doc).
    assert!(c.choices.is_empty());
    let usage = c.usage.as_ref().expect("usage present");
    assert_eq!(usage.prompt_tokens, 20);
    assert_eq!(usage.completion_tokens, 5);
    assert_eq!(usage.total_tokens, 25);
    // cached_tokens reflects READ only.
    let details = usage.prompt_tokens_details.as_ref().expect("cache details");
    assert_eq!(details.cached_tokens, 4);
    // cacheWrite never surfaces.
    let json = serde_json::to_string(&c).expect("serialize");
    assert!(!json.to_lowercase().contains("cache_write"));
}

#[test]
fn metadata_usage_chunk_suppressed_without_include_usage() {
    let mut st = StreamState::new();
    let out = st
        .map_event(
            &ev_metadata(9, 5, 20, None, None),
            MODEL,
            MID,
            false,
            RID,
            t0(),
        )
        .expect("event maps");
    assert!(out.is_none(), "no usage chunk when include_usage is false");
}

#[test]
fn metadata_no_cache_omits_prompt_details() {
    let mut st = StreamState::new();
    let c = st
        .map_event(
            &ev_metadata(8, 2, 10, None, None),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("usage");
    let usage = c.usage.as_ref().expect("usage");
    assert!(usage.prompt_tokens_details.is_none());
    // No reasoning seen → no completion details.
    assert!(usage.completion_tokens_details.is_none());
}

#[test]
fn reasoning_tokens_patched_into_usage_chunk() {
    let mut st = StreamState::new();
    // Reasoning deltas accumulate tokens.
    st.map_event(
        &ev_reasoning_text("a long chain of thought reasoning step", 0),
        MODEL,
        MID,
        true,
        RID,
        t0(),
    )
    .expect("event maps");
    st.map_event(
        &ev_reasoning_text(" continuing the analysis carefully", 0),
        MODEL,
        MID,
        true,
        RID,
        t0(),
    )
    .expect("event maps");
    assert!(st.reasoning_tokens > 0);
    let captured = st.reasoning_tokens;

    let c = st
        .map_event(
            &ev_metadata(10, 6, 30, None, None),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("usage");
    let details = c
        .usage
        .as_ref()
        .unwrap()
        .completion_tokens_details
        .as_ref()
        .expect("reasoning patched");
    assert_eq!(details.reasoning_tokens, captured as i32);
    assert_eq!(details.audio_tokens, 0);
}

// -- full sequence: serialized wire shape parity -------------------------

#[test]
fn full_text_sequence_serializes_clean() {
    let mut st = StreamState::new();
    let events = vec![
        ev_message_start(ConversationRole::Assistant),
        ev_text("Hi", 0),
        ev_block_stop(0),
        ev_message_stop(StopReason::EndTurn),
        ev_metadata(8, 2, 10, None, None),
    ];
    let mut chunks = Vec::new();
    for e in &events {
        if let Some(c) = st
            .map_event(e, MODEL, MID, true, RID, t0())
            .expect("event maps")
        {
            chunks.push(c);
        }
    }
    // role, content, finish_reason, usage = 4 chunks (block_stop is inert).
    assert_eq!(chunks.len(), 4);
    assert_eq!(
        chunks[0].choices[0].delta.role.as_deref(),
        Some("assistant")
    );
    assert_eq!(chunks[1].choices[0].delta.content.as_deref(), Some("Hi"));
    assert_eq!(chunks[2].choices[0].finish_reason.as_deref(), Some("stop"));
    assert!(chunks[3].choices.is_empty());
    assert!(chunks[3].usage.is_some());

    // Every chunk is a valid chat.completion.chunk with no reasoning_content leak.
    for c in &chunks {
        let json = serde_json::to_string(c).expect("serialize");
        assert!(json.contains("chat.completion.chunk"));
        assert!(!json.contains("reasoning_content"));
    }
}

#[test]
fn full_reasoning_sequence_think_wrapped() {
    let mut st = StreamState::new();
    let events = vec![
        ev_message_start(ConversationRole::Assistant),
        ev_reasoning_text("step1", 0),
        ev_reasoning_text(" step2", 0),
        ev_text("final answer", 1),
        ev_message_stop(StopReason::EndTurn),
    ];
    let mut content = String::new();
    for e in &events {
        if let Some(c) = st
            .map_event(e, MODEL, MID, true, RID, t0())
            .expect("event maps")
        {
            if let Some(text) = &c.choices.first().and_then(|ch| ch.delta.content.clone()) {
                content.push_str(text);
            }
        }
    }
    // Reasoning is wrapped and closed before final text.
    assert_eq!(content, "<think>step1 step2</think>final answer");
}

// ===========================================================================
// Augmenting unit tests — edge cases in the pure state machine.
// ===========================================================================

#[test]
fn new_and_default_are_equivalent_fresh_state() {
    let a = StreamState::new();
    let b = StreamState::default();
    assert_eq!(a.think_emitted, b.think_emitted);
    assert_eq!(a.next_tool_index, b.next_tool_index);
    assert_eq!(a.reasoning_tokens, b.reasoning_tokens);
    assert!(a.tool_meta.is_empty() && b.tool_meta.is_empty());
}

#[test]
fn redacted_reasoning_delta_yields_nothing_and_leaves_think_closed() {
    let mut st = StreamState::new();
    let ev = ConverseStreamOutput::ContentBlockDelta(
        ContentBlockDeltaEvent::builder()
            .delta(ContentBlockDelta::ReasoningContent(
                ReasoningContentBlockDelta::RedactedContent(aws_smithy_types::Blob::new(
                    b"secret".to_vec(),
                )),
            ))
            .content_block_index(0)
            .build()
            .unwrap(),
    );
    // redactedContent is not rendered; no <think> is opened.
    assert!(st
        .map_event(&ev, MODEL, MID, true, RID, t0())
        .expect("event maps")
        .is_none());
    assert!(!st.think_emitted);
}

#[test]
fn tool_result_content_delta_is_inert() {
    let mut st = StreamState::new();
    // A toolResult delta has no OpenAI mapping in the stream → None.
    let ev = ConverseStreamOutput::ContentBlockDelta(
        ContentBlockDeltaEvent::builder()
            .delta(ContentBlockDelta::ToolResult(Vec::new()))
            .content_block_index(0)
            .build()
            .unwrap(),
    );
    assert!(st
        .map_event(&ev, MODEL, MID, true, RID, t0())
        .expect("event maps")
        .is_none());
}

#[test]
fn empty_reasoning_text_still_opens_think() {
    let mut st = StreamState::new();
    // Empty reasoning text estimates 0 tokens but still opens the <think> tag.
    let c = st
        .map_event(&ev_reasoning_text("", 0), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("opens think");
    assert_eq!(c.choices[0].delta.content.as_deref(), Some("<think>"));
    assert!(st.think_emitted);
    assert_eq!(st.reasoning_tokens, 0);
}

#[test]
fn metadata_cache_write_only_still_emits_prompt_details_with_zero_cached() {
    let mut st = StreamState::new();
    // cacheRead absent, cacheWrite present → cached_tokens is 0 but the
    // prompt_tokens_details block is still emitted (cache_write > 0 branch).
    let c = st
        .map_event(
            &ev_metadata(10, 3, 60, None, Some(50)),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("event maps")
        .expect("usage");
    let usage = c.usage.as_ref().expect("usage");
    // prompt = input(10) + cacheRead(0) + cacheWrite(50) = 60; total = 63.
    assert_eq!(usage.prompt_tokens, 60);
    assert_eq!(usage.total_tokens, 63);
    let details = usage
        .prompt_tokens_details
        .as_ref()
        .expect("details present via cache_write branch");
    assert_eq!(details.cached_tokens, 0);
    // cacheWrite is folded into prompt/total but never a distinct wire field.
    let json = serde_json::to_string(&c).expect("serialize");
    assert!(!json.to_lowercase().contains("cache_write"));
}

#[test]
fn signature_before_any_reasoning_is_inert_then_text_is_plain() {
    let mut st = StreamState::new();
    // Signature with no open <think> → nothing.
    assert!(st
        .map_event(&ev_reasoning_signature("s", 0), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .is_none());
    // A following plain-text delta is emitted verbatim (no stray </think>).
    let c = st
        .map_event(&ev_text("plain", 0), MODEL, MID, true, RID, t0())
        .expect("event maps")
        .expect("text");
    assert_eq!(c.choices[0].delta.content.as_deref(), Some("plain"));
}

#[test]
fn capsule_mode_signed_reasoning_emits_decodable_tool_id_and_think_text() {
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), true);
    let mut visible = String::new();
    for event in [
        ev_reasoning_text("private reasoning", 0),
        ev_reasoning_signature("provider-signature", 0),
        ev_block_stop(0),
    ] {
        if let Some(chunk) = st
            .map_event(&event, MODEL, MID, true, RID, t0())
            .expect("reasoning event maps")
        {
            if let Some(content) = chunk.choices[0].delta.content.as_deref() {
                visible.push_str(content);
            }
        }
    }

    let start = st
        .map_event(
            &ev_tool_start(1, "tool-123", "get_weather"),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("tool start maps")
        .expect("tool start emits");
    let capsule = tool_call(&start).id.as_deref().expect("capsule id");
    let decoded = decode_capsule(capsule, &capsule_keyring()).expect("capsule decodes");

    assert_eq!(visible, "<think>private reasoning</think>");
    assert_eq!(decoded.tool_use_id, "tool-123");
    assert_eq!(
        decoded.reasoning_blocks,
        vec![json!({
            "reasoningText": {
                "text": "private reasoning",
                "signature": "provider-signature"
            }
        })]
    );
}

#[test]
fn capsule_mode_tool_start_finalizes_complete_pending_reasoning() {
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), true);
    for event in [
        ev_reasoning_text("pending reasoning", 0),
        ev_reasoning_signature("pending-signature", 0),
    ] {
        st.map_event(&event, MODEL, MID, true, RID, t0())
            .expect("reasoning event maps");
    }

    let start = st
        .map_event(
            &ev_tool_start(1, "tool-pending", "get_weather"),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("tool start maps")
        .expect("tool start emits");
    let decoded = decode_capsule(
        tool_call(&start).id.as_deref().expect("capsule id"),
        &capsule_keyring(),
    )
    .expect("capsule decodes");

    assert_eq!(decoded.tool_use_id, "tool-pending");
    assert_eq!(
        decoded.reasoning_blocks,
        vec![json!({
            "reasoningText": {
                "text": "pending reasoning",
                "signature": "pending-signature"
            }
        })]
    );
    assert!(st
        .map_event(&ev_block_stop(0), MODEL, MID, true, RID, t0())
        .expect("late reasoning stop is inert")
        .is_none());
}

#[test]
fn capsule_mode_signature_only_normalizes_to_empty_reasoning_text() {
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), true);
    st.map_event(
        &ev_reasoning_signature("signature-only", 0),
        MODEL,
        MID,
        true,
        RID,
        t0(),
    )
    .expect("signature maps");

    let start = st
        .map_event(
            &ev_tool_start(1, "tool-signature-only", "get_weather"),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("tool start maps")
        .expect("tool start emits");
    let decoded = decode_capsule(
        tool_call(&start).id.as_deref().expect("capsule id"),
        &capsule_keyring(),
    )
    .expect("capsule decodes");

    assert_eq!(decoded.tool_use_id, "tool-signature-only");
    assert_eq!(
        decoded.reasoning_blocks,
        vec![json!({
            "reasoningText": {
                "text": "",
                "signature": "signature-only"
            }
        })]
    );
}

#[test]
fn capsule_mode_parallel_tools_share_the_same_reasoning_envelope() {
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), true);
    for event in [
        ev_reasoning_text("shared reasoning", 0),
        ev_reasoning_signature("shared-signature", 0),
        ev_block_stop(0),
    ] {
        st.map_event(&event, MODEL, MID, true, RID, t0())
            .expect("reasoning event maps");
    }

    let first = st
        .map_event(
            &ev_tool_start(1, "tool-a", "first"),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("first tool maps")
        .expect("first tool emits");
    let second = st
        .map_event(
            &ev_tool_start(2, "tool-b", "second"),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("second tool maps")
        .expect("second tool emits");
    let first = decode_capsule(
        tool_call(&first).id.as_deref().expect("first capsule"),
        &capsule_keyring(),
    )
    .expect("first capsule decodes");
    let second = decode_capsule(
        tool_call(&second).id.as_deref().expect("second capsule"),
        &capsule_keyring(),
    )
    .expect("second capsule decodes");

    assert_eq!(first.tool_use_id, "tool-a");
    assert_eq!(second.tool_use_id, "tool-b");
    assert_eq!(first.reasoning_blocks, second.reasoning_blocks);
}

#[test]
fn capsule_mode_redacted_reasoning_is_preserved() {
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), true);
    assert!(st
        .map_event(
            &ev_reasoning_redacted(b"secret", 0),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("redacted event maps")
        .is_none());
    st.map_event(&ev_block_stop(0), MODEL, MID, true, RID, t0())
        .expect("reasoning stop maps");

    let start = st
        .map_event(
            &ev_tool_start(1, "tool-redacted", "inspect"),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("tool start maps")
        .expect("tool start emits");
    let decoded = decode_capsule(
        tool_call(&start).id.as_deref().expect("capsule id"),
        &capsule_keyring(),
    )
    .expect("capsule decodes");

    assert_eq!(
        decoded.reasoning_blocks,
        vec![json!({ "redactedContent": "c2VjcmV0" })]
    );
}

#[test]
fn capsule_mode_rejects_reasoning_after_tool_start() {
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), true);
    st.map_event(
        &ev_tool_start(0, "tool-123", "get_weather"),
        MODEL,
        MID,
        true,
        RID,
        t0(),
    )
    .expect("tool start maps");

    let error = st
        .map_event(
            &ev_reasoning_text("late reasoning", 1),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect_err("interleaving must fail");

    assert!(matches!(error, AppError::Internal(_)));
}

#[test]
fn capsule_mode_rejects_unsigned_reasoning_before_tool_id() {
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), true);
    st.map_event(
        &ev_reasoning_text("unsigned reasoning", 0),
        MODEL,
        MID,
        true,
        RID,
        t0(),
    )
    .expect("reasoning maps");

    let error = st
        .map_event(
            &ev_tool_start(1, "tool-123", "get_weather"),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect_err("missing signature must fail");

    assert!(matches!(error, AppError::Internal(_)));
}

#[test]
fn capsule_mode_tool_without_reasoning_keeps_raw_id() {
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), true);

    let start = st
        .map_event(
            &ev_tool_start(0, "ordinary-tool-id", "get_weather"),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("tool start maps")
        .expect("tool start emits");

    assert_eq!(tool_call(&start).id.as_deref(), Some("ordinary-tool-id"));

    let arguments = st
        .map_event(
            &ev_tool_input(0, r#"{"city":"SF"}"#),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect("tool input maps")
        .expect("tool input emits");
    assert_eq!(tool_call(&arguments).id.as_deref(), None);
    assert_eq!(tool_call(&arguments).function.name.as_deref(), None);
}

#[test]
fn disabled_capsule_runtime_matches_legacy_tool_start() {
    let event = ev_tool_start(3, "tool-legacy", "get_weather");
    let legacy = StreamState::new()
        .map_event(&event, MODEL, MID, true, RID, t0())
        .expect("legacy maps")
        .expect("legacy emits");
    let disabled = StreamState::with_capsule(Some(capsule_runtime(false)), true)
        .map_event(&event, MODEL, MID, true, RID, t0())
        .expect("disabled maps")
        .expect("disabled emits");

    assert_eq!(
        serde_json::to_value(disabled).expect("disabled serializes"),
        serde_json::to_value(legacy).expect("legacy serializes")
    );
}

#[test]
fn capsule_mode_propagates_encoder_oversize_as_internal_error() {
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), true);
    let oversized_reasoning = "x".repeat(65_536);
    for event in [
        ev_reasoning_text(&oversized_reasoning, 0),
        ev_reasoning_signature("signature", 0),
        ev_block_stop(0),
    ] {
        st.map_event(&event, MODEL, MID, true, RID, t0())
            .expect("reasoning event maps");
    }

    let error = st
        .map_event(
            &ev_tool_start(1, "tool-123", "get_weather"),
            MODEL,
            MID,
            true,
            RID,
            t0(),
        )
        .expect_err("oversize capsule must fail");

    assert!(matches!(error, AppError::Internal(_)));
}

// -- unsigned reasoning and the signature requirement ----------------------
//
// Open-weight models stream reasoning text with no signature, and Bedrock
// continues their tool calls without any reasoning replay. Their reasoning
// path does not require signature replay, so with `signed_reasoning_required`
// set to `false` the capsule-mode stream must emit exactly the legacy chunks.

/// Feed `events` through `state` in order and collect the emitted chunks with
/// the wall-clock `created` cleared, so two runs compare equal.
fn drive(
    state: &mut StreamState,
    events: &[ConverseStreamOutput],
) -> Result<Vec<ChatStreamResponse>, AppError> {
    let mut chunks = Vec::new();
    for event in events {
        if let Some(mut chunk) = state.map_event(event, MODEL, MID, true, RID, t0())? {
            chunk.created = 0;
            chunks.push(chunk);
        }
    }
    Ok(chunks)
}

fn as_json(chunks: &[ChatStreamResponse]) -> Value {
    serde_json::to_value(chunks).expect("chunks serialize")
}

fn visible_content(chunks: &[ChatStreamResponse]) -> String {
    chunks
        .iter()
        .filter_map(|chunk| chunk.choices.first()?.delta.content.clone())
        .collect()
}

/// `(index, id)` of every tool-call start delta (the only deltas with an id).
fn tool_starts(chunks: &[ChatStreamResponse]) -> Vec<(Option<i32>, String)> {
    chunks
        .iter()
        .filter_map(|chunk| chunk.choices.first()?.delta.tool_calls.as_ref()?.first())
        .filter_map(|call| Some((call.index, call.id.clone()?)))
        .collect()
}

fn finish_reasons(chunks: &[ChatStreamResponse]) -> Vec<String> {
    chunks
        .iter()
        .filter_map(|chunk| chunk.choices.first()?.finish_reason.clone())
        .collect()
}

fn internal_message(error: AppError) -> String {
    match error {
        AppError::Internal(message) => message,
        other => panic!("expected an internal error, got {other:?}"),
    }
}

/// Unsigned reasoning text on block 0, optionally closed by its own
/// `contentBlockStop`, then one tool block per id, `messageStop(tool_use)`
/// and usage.
fn unsigned_reasoning_then_tools(
    tool_ids: &[&str],
    stop_reasoning_block: bool,
) -> Vec<ConverseStreamOutput> {
    let mut events = vec![
        ev_message_start(ConversationRole::Assistant),
        ev_reasoning_text("look up", 0),
        ev_reasoning_text(" the weather", 0),
    ];
    if stop_reasoning_block {
        events.push(ev_block_stop(0));
    }
    for (block, id) in (1..).zip(tool_ids) {
        events.push(ev_tool_start(block, id, "get_weather"));
        events.push(ev_tool_input(block, r#"{"city":"Paris"}"#));
        events.push(ev_block_stop(block));
    }
    events.push(ev_message_stop(StopReason::ToolUse));
    events.push(ev_metadata(12, 6, 18, None, None));
    events
}

#[test]
fn capsule_mode_streams_unsigned_reasoning_and_tool_call_without_signature_requirement() {
    // With and without the reasoning block's own stop: the tool start is an
    // implicit boundary either way.
    for stop_reasoning_block in [true, false] {
        let events = unsigned_reasoning_then_tools(&["tooluse_raw"], stop_reasoning_block);
        let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), false);

        let chunks = drive(&mut st, &events).expect("unsigned reasoning needs no replay");

        assert_eq!(
            visible_content(&chunks),
            "<think>look up the weather</think>"
        );
        assert_eq!(
            tool_starts(&chunks),
            vec![(Some(0), "tooluse_raw".to_string())]
        );
        assert_eq!(finish_reasons(&chunks), vec!["tool_calls"]);
        let legacy = drive(&mut StreamState::new(), &events).expect("legacy maps");
        assert_eq!(as_json(&chunks), as_json(&legacy));
    }
}

#[test]
fn capsule_mode_streams_unsigned_reasoning_and_parallel_tools_without_signature_requirement() {
    let events = unsigned_reasoning_then_tools(&["tooluse_a", "tooluse_b"], true);
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), false);

    let chunks = drive(&mut st, &events).expect("unsigned reasoning needs no replay");

    assert_eq!(
        tool_starts(&chunks),
        vec![
            (Some(0), "tooluse_a".to_string()),
            (Some(1), "tooluse_b".to_string())
        ]
    );
    assert_eq!(finish_reasons(&chunks), vec!["tool_calls"]);
    let legacy = drive(&mut StreamState::new(), &events).expect("legacy maps");
    assert_eq!(as_json(&chunks), as_json(&legacy));
}

#[test]
fn capsule_mode_streams_unsigned_reasoning_after_tool_call_without_signature_requirement() {
    let events = [
        ev_message_start(ConversationRole::Assistant),
        ev_tool_start(0, "tooluse_first", "lookup"),
        ev_tool_input(0, "{}"),
        ev_block_stop(0),
        ev_reasoning_text("between calls", 1),
        ev_block_stop(1),
        ev_tool_start(2, "tooluse_second", "lookup"),
        ev_tool_input(2, "{}"),
        ev_block_stop(2),
        ev_message_stop(StopReason::ToolUse),
    ];
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), false);

    let chunks = drive(&mut st, &events).expect("unsigned reasoning after a tool call is inline");

    assert_eq!(visible_content(&chunks), "<think>between calls</think>");
    assert_eq!(
        tool_starts(&chunks),
        vec![
            (Some(0), "tooluse_first".to_string()),
            (Some(1), "tooluse_second".to_string())
        ]
    );
    assert_eq!(finish_reasons(&chunks), vec!["tool_calls"]);
    let legacy = drive(&mut StreamState::new(), &events).expect("legacy maps");
    assert_eq!(as_json(&chunks), as_json(&legacy));
}

#[test]
fn capsule_mode_still_seals_signed_reasoning_without_signature_requirement() {
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), false);

    let chunks = drive(
        &mut st,
        &[
            ev_reasoning_text("unsigned", 0),
            ev_block_stop(0),
            ev_reasoning_text("signed", 1),
            ev_reasoning_signature("provider-signature", 1),
            ev_block_stop(1),
            ev_tool_start(2, "tool-signed", "lookup"),
        ],
    )
    .expect("signed reasoning is replayable");

    let start = chunks.last().expect("tool start emits");
    let decoded = decode_capsule(
        tool_call(start).id.as_deref().expect("capsule id"),
        &capsule_keyring(),
    )
    .expect("capsule decodes");
    assert_eq!(decoded.tool_use_id, "tool-signed");
    // Only the signed block is replayable; the unsigned one stays inline.
    assert_eq!(
        decoded.reasoning_blocks,
        vec![json!({
            "reasoningText": { "text": "signed", "signature": "provider-signature" }
        })]
    );
}

#[test]
fn capsule_mode_still_seals_redacted_reasoning_without_signature_requirement() {
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), false);

    let chunks = drive(
        &mut st,
        &[
            ev_reasoning_redacted(b"secret", 0),
            ev_block_stop(0),
            ev_tool_start(1, "tool-redacted", "inspect"),
        ],
    )
    .expect("redacted reasoning is replayable");

    let start = chunks.last().expect("tool start emits");
    let decoded = decode_capsule(
        tool_call(start).id.as_deref().expect("capsule id"),
        &capsule_keyring(),
    )
    .expect("capsule decodes");
    assert_eq!(decoded.tool_use_id, "tool-redacted");
    assert_eq!(
        decoded.reasoning_blocks,
        vec![json!({ "redactedContent": "c2VjcmV0" })]
    );
}

#[test]
fn capsule_mode_rejects_replayable_reasoning_after_tool_start_without_signature_requirement() {
    // A signature follows the text it signs, so that text streams first; the
    // signature then makes the block one only a capsule could carry.
    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), false);
    let error = drive(
        &mut st,
        &[
            ev_tool_start(0, "tool-123", "get_weather"),
            ev_reasoning_text("late reasoning", 1),
            ev_reasoning_signature("signature", 1),
        ],
    )
    .expect_err("signed reasoning after a tool call must fail");
    assert_eq!(
        internal_message(error),
        "interleaved reasoning after tool use is not representable in a brtc_v1 capsule"
    );

    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), false);
    let error = drive(
        &mut st,
        &[
            ev_tool_start(0, "tool-123", "get_weather"),
            ev_reasoning_redacted(b"secret", 1),
        ],
    )
    .expect_err("redacted reasoning after a tool call must fail");
    assert_eq!(
        internal_message(error),
        "interleaved reasoning after tool use is not representable in a brtc_v1 capsule"
    );
}

#[test]
fn capsule_mode_keeps_unsigned_reasoning_errors_with_signature_requirement() {
    for stop_reasoning_block in [true, false] {
        let events = unsigned_reasoning_then_tools(&["tool-a", "tool-b"], stop_reasoning_block);
        let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), true);

        let error = drive(&mut st, &events).expect_err("missing signature must fail");

        assert_eq!(
            internal_message(error),
            "reasoning block was incomplete before the tool call id was emitted"
        );
    }

    let mut st = StreamState::with_capsule(Some(capsule_runtime(true)), true);
    let error = drive(
        &mut st,
        &[
            ev_tool_start(0, "tool-123", "get_weather"),
            ev_reasoning_text("late reasoning", 1),
        ],
    )
    .expect_err("interleaving must fail");
    assert_eq!(
        internal_message(error),
        "interleaved reasoning after tool use is not representable in a brtc_v1 capsule"
    );
}

#[test]
fn disabled_capsule_runtime_ignores_the_signature_requirement() {
    let events = unsigned_reasoning_then_tools(&["tooluse_a", "tooluse_b"], false);
    let legacy = drive(&mut StreamState::new(), &events).expect("legacy maps");

    for signed_reasoning_required in [true, false] {
        let mut st =
            StreamState::with_capsule(Some(capsule_runtime(false)), signed_reasoning_required);
        let chunks = drive(&mut st, &events).expect("the encoder is off");
        assert_eq!(as_json(&chunks), as_json(&legacy));
    }
}

// ===========================================================================
// Trailing text artifacts (DeepSeek V3.2's tool-call marker).
// ===========================================================================

/// DeepSeek V3.2's tool-call marker (U+FF5C FULLWIDTH VERTICAL LINE).
const DSML_MARKER: &str = "<\u{ff5c}DSML\u{ff5c}function_calls";
const DEEPSEEK: &str = "deepseek.v3.2";

fn dsml() -> Vec<String> {
    vec![DSML_MARKER.to_string()]
}

/// Drive `events` the way [`converse_stream_to_openai`] does:
/// `map_event_chunks` per event, then `finish` at the end of the stream.
fn drive_chunks(
    state: &mut StreamState,
    events: &[ConverseStreamOutput],
) -> Result<Vec<ChatStreamResponse>, AppError> {
    let mut chunks = Vec::new();
    for event in events {
        chunks.extend(state.map_event_chunks(event, DEEPSEEK, MID, true, RID, t0())?);
    }
    chunks.extend(state.finish(DEEPSEEK, MID));
    for chunk in &mut chunks {
        chunk.created = 0;
    }
    Ok(chunks)
}

/// A DeepSeek tool-call turn: optional reasoning on block 0, `text` deltas on
/// block 1 (closed by its `contentBlockStop` when `stop_text`), a
/// `web_search` call on block 2, `messageStop(tool_use)` and usage.
fn deepseek_tool_turn(
    reasoning: Option<&str>,
    text: &[&str],
    stop_text: bool,
) -> Vec<ConverseStreamOutput> {
    let mut events = vec![ev_message_start(ConversationRole::Assistant)];
    if let Some(reasoning) = reasoning {
        events.push(ev_reasoning_text(reasoning, 0));
        events.push(ev_block_stop(0));
    }
    events.extend(text.iter().map(|delta| ev_text(delta, 1)));
    if stop_text {
        events.push(ev_block_stop(1));
    }
    events.push(ev_tool_start(2, "tooluse_1", "web_search"));
    events.push(ev_tool_input(2, r#"{"query":"rust"}"#));
    events.push(ev_block_stop(2));
    events.push(ev_message_stop(StopReason::ToolUse));
    events.push(ev_metadata(10, 5, 15, None, None));
    events
}

fn assert_search_call(chunks: &[ChatStreamResponse]) {
    assert_eq!(
        tool_starts(chunks),
        vec![(Some(0), "tooluse_1".to_string())]
    );
    let arguments: String = chunks
        .iter()
        .filter_map(|chunk| chunk.choices.first()?.delta.tool_calls.clone())
        .flatten()
        .map(|call| call.function.arguments)
        .collect();
    assert_eq!(arguments, r#"{"query":"rust"}"#);
    let finish = chunks
        .iter()
        .find_map(|chunk| chunk.choices.first()?.finish_reason.clone());
    assert_eq!(finish.as_deref(), Some("tool_calls"));
    assert!(!serde_json::to_string(chunks).unwrap().contains("DSML"));
}

#[test]
fn deepseek_marker_is_cut_from_streamed_text_before_a_tool_call() {
    let splits: [&[&str]; 3] = [
        &["I'll search for that.\n\n<\u{ff5c}DSML\u{ff5c}function_calls"],
        &[
            "I'll search for that.",
            "\n\n",
            "<\u{ff5c}DSML\u{ff5c}",
            "function_calls",
        ],
        &[
            "I'll search for that.\n\n<",
            "\u{ff5c}DSML\u{ff5c}func",
            "tion_calls\n",
        ],
    ];
    for text in splits {
        for stop_text in [true, false] {
            let mut st = StreamState::new().with_text_artifacts(&dsml());
            let chunks = drive_chunks(&mut st, &deepseek_tool_turn(None, text, stop_text))
                .expect("stream maps");
            assert_eq!(
                visible_content(&chunks),
                "I'll search for that.",
                "{text:?} stop_text={stop_text}"
            );
            assert_search_call(&chunks);
        }
    }
}

#[test]
fn deepseek_marker_only_text_streams_no_content() {
    for stop_text in [true, false] {
        let mut st = StreamState::new().with_text_artifacts(&dsml());
        let events = deepseek_tool_turn(None, &["\n\n", DSML_MARKER], stop_text);
        let chunks = drive_chunks(&mut st, &events).expect("stream maps");
        // Only the role chunk's empty content.
        assert_eq!(visible_content(&chunks), "");
        assert!(chunks
            .iter()
            .filter_map(|chunk| chunk.choices.first()?.delta.content.as_deref())
            .all(str::is_empty));
        assert_search_call(&chunks);

        // With reasoning, the think block closes and no text follows it.
        let mut st = StreamState::new().with_text_artifacts(&dsml());
        let events = deepseek_tool_turn(Some("Need a search."), &["\n\n", DSML_MARKER], stop_text);
        let chunks = drive_chunks(&mut st, &events).expect("stream maps");
        assert_eq!(visible_content(&chunks), "<think>Need a search.</think>");
        assert_search_call(&chunks);
    }
}

#[test]
fn held_text_is_released_in_order_at_each_boundary() {
    // Whitespace that precedes no marker comes out before the tool call,
    // whether the text block's own stop or the tool start ends the block.
    for stop_text in [true, false] {
        let mut st = StreamState::new().with_text_artifacts(&dsml());
        let events = deepseek_tool_turn(None, &["Searching.", "\n\n"], stop_text);
        let chunks = drive_chunks(&mut st, &events).expect("stream maps");
        assert_eq!(visible_content(&chunks), "Searching.\n\n");
        let flushed = chunks
            .iter()
            .position(|chunk| chunk.choices[0].delta.content.as_deref() == Some("\n\n"))
            .expect("held whitespace flushed");
        let tool = chunks
            .iter()
            .position(|chunk| {
                chunk
                    .choices
                    .first()
                    .is_some_and(|choice| choice.delta.tool_calls.is_some())
            })
            .expect("tool call");
        assert!(flushed < tool, "the text comes before the tool call");
        assert_search_call(&chunks);
    }

    // Without messageStop, metadata ends the block: the text comes before the
    // usage chunk.
    let mut st = StreamState::new().with_text_artifacts(&dsml());
    let chunks = drive_chunks(
        &mut st,
        &[ev_text("Partial \n", 0), ev_metadata(1, 1, 2, None, None)],
    )
    .expect("stream maps");
    assert_eq!(visible_content(&chunks), "Partial \n");
    assert!(chunks.last().unwrap().usage.is_some());
    assert!(chunks.last().unwrap().choices.is_empty());

    // The end of the stream flushes what is still held, a partial marker too.
    let mut st = StreamState::new().with_text_artifacts(&dsml());
    let chunks = drive_chunks(&mut st, &[ev_text("Bye <\u{ff5c}DS", 0)]).expect("stream maps");
    assert_eq!(visible_content(&chunks), "Bye <\u{ff5c}DS");
}

#[test]
fn text_artifacts_leave_other_streams_unchanged() {
    // The marker in the middle of a block stays.
    let middle = [
        ev_message_start(ConversationRole::Assistant),
        ev_text("Write <\u{ff5c}DSML\u{ff5c}function", 0),
        ev_text("_calls to call a tool.", 0),
        ev_block_stop(0),
        ev_message_stop(StopReason::EndTurn),
    ];
    let mut st = StreamState::new().with_text_artifacts(&dsml());
    let chunks = drive_chunks(&mut st, &middle).expect("stream maps");
    assert_eq!(
        visible_content(&chunks),
        format!("Write {DSML_MARKER} to call a tool.")
    );

    // A model without artifacts gets exactly the single-chunk mapping, one
    // chunk per event and nothing held: trailing whitespace, empty deltas and
    // the marker itself pass as before.
    let mut events = deepseek_tool_turn(
        Some("hmm"),
        &["", "I'll search.", " \n\n", DSML_MARKER],
        false,
    );
    events.insert(1, ev_text("", 1));
    let legacy = drive(&mut StreamState::new(), &events).expect("legacy maps");
    for artifacts in [Vec::new(), vec![String::new()]] {
        let mut st = StreamState::new().with_text_artifacts(&artifacts);
        let mut chunks = Vec::new();
        for event in &events {
            let mut mapped = st
                .map_event_chunks(event, MODEL, MID, true, RID, t0())
                .expect("event maps");
            assert!(mapped.len() <= 1);
            for chunk in &mut mapped {
                chunk.created = 0;
            }
            chunks.extend(mapped);
        }
        assert!(st.finish(MODEL, MID).is_none());
        assert_eq!(as_json(&chunks), as_json(&legacy));
    }
    assert!(visible_content(&legacy).ends_with(DSML_MARKER));
}

// ===========================================================================
// Property-based tests — universal invariants of the state machine.
//
// These support the coverage goal for `bedrock/stream.rs` (see
// `docs/coverage.md`); they are coverage-supporting properties of the pure
// state machine, not one of the numbered properties (1–4) used elsewhere in
// the test suite. All run offline with in-memory SDK events and no `sleep`.
// ===========================================================================
mod prop_tests {
    use super::*;
    use proptest::prelude::*;

    /// A compact, generatable stand-in for the reasoning/text event alphabet.
    #[derive(Debug, Clone)]
    enum Ev {
        Reasoning(String),
        Text(String),
        Signature,
    }

    /// Text/reasoning payloads drawn from an alphabet that CANNOT contain the
    /// literal `<think>` / `</think>` tags, so the only tags in the emitted
    /// content come from the state machine itself.
    fn safe_text() -> impl Strategy<Value = String> {
        "[a-zA-Z0-9 ]{0,24}"
    }

    fn ev_strategy() -> impl Strategy<Value = Ev> {
        prop_oneof![
            safe_text().prop_map(Ev::Reasoning),
            safe_text().prop_map(Ev::Text),
            Just(Ev::Signature),
        ]
    }

    fn to_output(ev: &Ev) -> ConverseStreamOutput {
        match ev {
            Ev::Reasoning(s) => ev_reasoning_text(s, 0),
            Ev::Text(s) => ev_text(s, 0),
            Ev::Signature => ev_reasoning_signature("sig", 0),
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// Property: `<think>` tags are always balanced.
        ///
        /// For ANY sequence of reasoning/text/signature deltas terminated by a
        /// `messageStop`, the concatenation of every emitted `content` string
        /// contains equal numbers of `<think>` and `</think>` markers, the
        /// closes never run ahead of the opens at any prefix, and the machine
        /// ends with no `<think>` left open.
        #[test]
        fn prop_think_tags_are_balanced(seq in prop::collection::vec(ev_strategy(), 0..24)) {
            let mut st = StreamState::new();
            let mut content = String::new();
            for ev in &seq {
                if let Some(c) = st
                    .map_event(&to_output(ev), MODEL, MID, true, RID, t0())
                    .expect("event maps")
                {
                    if let Some(text) = c.choices.first().and_then(|ch| ch.delta.content.clone()) {
                        content.push_str(&text);
                    }
                }
            }
            // Terminal messageStop closes any still-open <think>.
            if let Some(c) = st
                .map_event(&ev_message_stop(StopReason::EndTurn), MODEL, MID, true, RID, t0())
                .expect("event maps")
            {
                if let Some(text) = c.choices.first().and_then(|ch| ch.delta.content.clone()) {
                    content.push_str(&text);
                }
            }

            let opens = content.matches("<think>").count();
            let closes = content.matches("</think>").count();
            prop_assert_eq!(opens, closes, "unbalanced think tags in {:?}", content);
            prop_assert!(!st.think_emitted, "think left open after messageStop");

            // Prefix well-formedness: at no point does a close precede its open.
            // Scan marker-by-marker, always advancing to the EARLIEST of the
            // next open / next close (note `</think>` also contains `think` but
            // NOT the literal `<think>` substring, so the two never alias).
            let mut depth: i32 = 0;
            let mut rest = content.as_str();
            loop {
                let open_at = rest.find("<think>");
                let close_at = rest.find("</think>");
                let (is_close, pos) = match (open_at, close_at) {
                    (Some(o), Some(c)) if c < o => (true, c),
                    (Some(o), _) => (false, o),
                    (None, Some(c)) => (true, c),
                    (None, None) => break,
                };
                if is_close {
                    depth -= 1;
                    prop_assert!(depth >= 0, "close before open in {:?}", content);
                    rest = &rest[pos + "</think>".len()..];
                } else {
                    depth += 1;
                    rest = &rest[pos + "<think>".len()..];
                }
            }
            prop_assert_eq!(depth, 0);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// Property: plain text passes through verbatim.
        ///
        /// On a FRESH state (no open `<think>`), a single text delta is emitted
        /// unchanged: same content, no role, no tool_calls, no finish_reason.
        #[test]
        fn prop_text_passthrough_on_fresh_state(text in safe_text()) {
            let mut st = StreamState::new();
            let c = st
                .map_event(&ev_text(&text, 0), MODEL, MID, true, RID, t0())
                .expect("event maps")
                .expect("text chunk");
            prop_assert_eq!(c.choices[0].delta.content.as_deref(), Some(text.as_str()));
            prop_assert!(c.choices[0].delta.role.is_none());
            prop_assert!(c.choices[0].delta.tool_calls.is_none());
            prop_assert!(c.choices[0].finish_reason.is_none());
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// Property: synthesized tool indices are a
        /// contiguous 0..n in first-seen order.
        ///
        /// For ANY sequence of `contentBlockStart(toolUse)` events on arbitrary
        /// Bedrock block indices, the OpenAI tool-call `index` assigned to the
        /// k-th DISTINCT block equals k, and a repeated block reuses its index.
        #[test]
        fn prop_tool_indices_contiguous_in_first_seen_order(
            blocks in prop::collection::vec(0i32..12, 1..16)
        ) {
            let mut st = StreamState::new();

            // Expected index = position of first occurrence in the dedup order.
            let mut first_seen: Vec<i32> = Vec::new();
            for &b in &blocks {
                if !first_seen.contains(&b) {
                    first_seen.push(b);
                }
            }

            for (call_no, &block) in blocks.iter().enumerate() {
                let id = format!("id-{call_no}");
                let name = format!("fn-{call_no}");
                let chunk = st
                    .map_event(&ev_tool_start(block, &id, &name), MODEL, MID, true, RID, t0())
                    .expect("event maps")
                    .expect("tool start chunk");
                let got = chunk.choices[0].delta.tool_calls.as_ref().unwrap()[0]
                    .index
                    .unwrap();
                let expected = first_seen.iter().position(|&x| x == block).unwrap() as i32;
                prop_assert_eq!(got, expected);
            }

            // Distinct indices count equals distinct blocks; next index follows.
            prop_assert_eq!(st.next_tool_index, first_seen.len() as i32);
        }
    }
}
