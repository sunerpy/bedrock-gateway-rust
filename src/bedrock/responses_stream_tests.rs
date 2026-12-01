//! Unit tests for the streaming Converse → Responses lifecycle state machine.
//!
//! Relocated out of `responses_stream.rs` into a sibling `#[path]` module for
//! code organization (see the sidecar-test convention in `AGENTS.md`). Behavior is
//! unchanged; `use super::*;` still resolves to the implementation module.

use super::*;
use crate::bedrock::capabilities::ConfigModelCapabilities;
use crate::bedrock::responses_translate::{encode_reasoning_envelope, to_responses_converse_input};
use crate::bedrock::translate::ImageResolver;
use crate::config::ModelCapabilityConfig;
use crate::openai::responses_schema::ResponsesInput;
use aws_sdk_bedrockruntime::types::{
    ContentBlockDeltaEvent, ContentBlockStartEvent, ContentBlockStopEvent, ConversationRole,
    ConverseStreamMetadataEvent, MessageStartEvent, MessageStopEvent, StopReason, TokenUsage,
    ToolUseBlockDelta, ToolUseBlockStart,
};
use base64::Engine as _;
use std::collections::HashMap;

const MODEL: &str = "anthropic.claude-3-sonnet-20240229-v1:0";
const RID: &str = "resp_test";

fn request() -> ResponsesRequest {
    ResponsesRequest {
        model: "incoming".to_string(),
        input: ResponsesInput::Text("hi".to_string()),
        instructions: None,
        tools: None,
        tool_choice: None,
        temperature: None,
        top_p: None,
        max_output_tokens: None,
        stream: Some(true),
        reasoning: None,
        text: None,
        include: None,
        metadata: None,
        parallel_tool_calls: None,
        store: None,
        previous_response_id: None,
        extra: HashMap::new(),
    }
}

fn state() -> ResponsesStreamState {
    ResponsesStreamState::new(
        MODEL.to_string(),
        RID.to_string(),
        request(),
        Arc::from("req-test"),
        Instant::now(),
    )
}

// -- SDK event builders --------------------------------------------------

fn ev_message_start() -> ConverseStreamOutput {
    ConverseStreamOutput::MessageStart(
        MessageStartEvent::builder()
            .role(ConversationRole::Assistant)
            .build()
            .unwrap(),
    )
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

fn ev_reasoning_signature(signature: &str, block: i32) -> ConverseStreamOutput {
    ConverseStreamOutput::ContentBlockDelta(
        ContentBlockDeltaEvent::builder()
            .delta(ContentBlockDelta::ReasoningContent(
                ReasoningContentBlockDelta::Signature(signature.to_string()),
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

fn ev_metadata(input: i32, output: i32, total: i32) -> ConverseStreamOutput {
    let usage = TokenUsage::builder()
        .input_tokens(input)
        .output_tokens(output)
        .total_tokens(total)
        .build()
        .unwrap();
    ConverseStreamOutput::Metadata(ConverseStreamMetadataEvent::builder().usage(usage).build())
}

/// Drive a synthetic event vector through the pure mapper + `finish`,
/// returning the full ordered event sequence (mirrors the async wrapper
/// without a live receiver).
fn drive(events: &[ConverseStreamOutput]) -> Vec<ResponseStreamEvent> {
    let mut st = state();
    let mut all = Vec::new();
    for e in events {
        all.extend(st.map_event(e));
    }
    all.extend(st.finish());
    all
}

fn drive_with_tool(tool: Value, events: &[ConverseStreamOutput]) -> Vec<ResponseStreamEvent> {
    let mut req = request();
    req.tools = Some(vec![serde_json::from_value(tool).expect("tool schema")]);
    let (_, registry) =
        crate::bedrock::responses_translate::build_responses_tools(&req).expect("tool registry");
    let mut st = ResponsesStreamState::new_with_tools(
        MODEL.to_string(),
        RID.to_string(),
        req,
        Arc::from("req-test"),
        Instant::now(),
        registry,
    );
    let mut all = Vec::new();
    for event in events {
        all.extend(st.map_event(event));
    }
    all.extend(st.finish());
    all
}

/// The `type` tag of an event (via serde) — for order assertions.
fn type_of(ev: &ResponseStreamEvent) -> String {
    serde_json::to_value(ev).unwrap()["type"]
        .as_str()
        .unwrap()
        .to_string()
}

fn seq_of(ev: &ResponseStreamEvent) -> u64 {
    serde_json::to_value(ev).unwrap()["sequence_number"]
        .as_u64()
        .unwrap()
}

/// Assert sequence numbers are monotonic from 0 with no gaps.
fn assert_monotonic_from_zero(events: &[ResponseStreamEvent]) {
    for (i, ev) in events.iter().enumerate() {
        assert_eq!(seq_of(ev), i as u64, "sequence_number not monotonic at {i}");
    }
}

/// Assert no Chat-style `[DONE]` sentinel appears in a Responses stream.
fn assert_no_done_no_argdelta(events: &[ResponseStreamEvent]) {
    for ev in events {
        let s = serde_json::to_string(ev).unwrap();
        assert!(!s.contains("[DONE]"), "[DONE] sentinel leaked: {s}");
    }
}

fn signature_only_events() -> Vec<ResponseStreamEvent> {
    drive(&[
        ev_message_start(),
        ev_reasoning_signature("provider-signature", 0),
        ev_block_stop(0),
        ev_message_stop(StopReason::EndTurn),
        ev_metadata(4, 1, 5),
    ])
}

struct TestResolver;

#[async_trait::async_trait]
impl ImageResolver for TestResolver {
    fn supports_image(&self, _model_id: &str) -> bool {
        true
    }

    async fn fetch(&self, _url: &str) -> Result<(Vec<u8>, String), AppError> {
        unreachable!("reasoning continuation does not fetch images")
    }
}

// -- Test 1: text stream → exact event order -----------------------------

#[test]
fn text_stream_emits_exact_event_order() {
    let events = drive(&[
        ev_message_start(),
        ev_text("Hel", 0),
        ev_text("lo", 0),
        ev_block_stop(0),
        ev_message_stop(StopReason::EndTurn),
        ev_metadata(8, 2, 10),
    ]);

    let types: Vec<String> = events.iter().map(type_of).collect();
    assert_eq!(
        types,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ],
        "text stream lifecycle order mismatch"
    );

    // sequence_number monotonic from 0.
    assert_monotonic_from_zero(&events);
    // NO [DONE], NO arg-delta.
    assert_no_done_no_argdelta(&events);

    // The two text deltas carry the streamed fragments.
    match &events[4] {
        ResponseStreamEvent::OutputTextDelta { delta, .. } => assert_eq!(delta, "Hel"),
        other => panic!("expected output_text.delta, got {other:?}"),
    }
    match &events[5] {
        ResponseStreamEvent::OutputTextDelta { delta, .. } => assert_eq!(delta, "lo"),
        other => panic!("expected output_text.delta, got {other:?}"),
    }
    // output_text.done carries the coalesced text.
    match &events[6] {
        ResponseStreamEvent::OutputTextDone { text, .. } => assert_eq!(text, "Hello"),
        other => panic!("expected output_text.done, got {other:?}"),
    }

    // Final completed carries a resp_ id + usage.
    match events.last().expect("completed") {
        ResponseStreamEvent::Completed { response, .. } => {
            assert!(response.id.starts_with("resp_"));
            assert_eq!(response.status, "completed");
            // usage filled from metadata: input=8,out=2,total=10.
            assert_eq!(response.usage.input_tokens, 8);
            assert_eq!(response.usage.output_tokens, 2);
            assert_eq!(response.usage.total_tokens, 10);
            // The message item carries the full text.
            match &response.output[0] {
                ResponseOutputItem::Message { content, .. } => match &content[0] {
                    OutputContentPart::OutputText { text, .. } => assert_eq!(text, "Hello"),
                    other => panic!("expected output_text part, got {other:?}"),
                },
                other => panic!("expected message item, got {other:?}"),
            }
        }
        other => panic!("expected response.completed last, got {other:?}"),
    }
}

/// Regression for OpenCode `/compact`: AWS documents `metadata` as the sixth
/// and final ConverseStream protocol event. The HTTP event-stream transport is
/// allowed to remain open for connection reuse, so completion must not depend
/// on observing a later transport EOF.
#[test]
fn metadata_finishes_response_without_transport_eof() {
    let mut st = state();
    for event in [
        ev_message_start(),
        ev_text("summary", 0),
        ev_block_stop(0),
        ev_message_stop(StopReason::EndTurn),
    ] {
        let emitted = st.map_event(&event);
        assert!(
            emitted
                .iter()
                .all(|item| item.event_type() != "response.completed"),
            "response completed before final metadata"
        );
    }

    let terminal = st.map_event(&ev_metadata(8, 2, 10));
    assert!(
        matches!(terminal.last(), Some(ResponseStreamEvent::Completed { .. })),
        "final metadata must immediately emit response.completed"
    );
    assert!(
        st.finish().is_empty(),
        "metadata completion must finalize the state before transport EOF"
    );
}

// -- Test 2: tool-use stream → arguments delta/done + item done ----------

#[test]
fn tool_use_stream_emits_function_call_item_add_and_done() {
    let events = drive(&[
        ev_message_start(),
        ev_tool_start(0, "call-1", "get_weather"),
        ev_tool_input(0, "{\"city\":"),
        ev_tool_input(0, "\"Paris\"}"),
        ev_block_stop(0),
        ev_message_stop(StopReason::ToolUse),
        ev_metadata(12, 6, 18),
    ]);

    let types: Vec<String> = events.iter().map(type_of).collect();
    assert_eq!(
        types,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ],
        "tool-use lifecycle order mismatch"
    );

    assert_monotonic_from_zero(&events);
    assert_no_done_no_argdelta(&events);

    // output_item.added carries a function_call item with the call_id/name
    // and status "in_progress".
    match &events[2] {
        ResponseStreamEvent::OutputItemAdded { item, .. } => match item {
            ResponseOutputItem::FunctionCall {
                call_id,
                name,
                status,
                ..
            } => {
                assert_eq!(call_id, "call-1");
                assert_eq!(name, "get_weather");
                assert_eq!(status.as_deref(), None);
            }
            other => panic!("expected function_call item, got {other:?}"),
        },
        other => panic!("expected output_item.added, got {other:?}"),
    }

    // output_item.done carries the COMPLETE, JSON-parseable arguments and the
    // status "completed" that @ai-sdk/openai's stream schema REQUIRES.
    match &events[6] {
        ResponseStreamEvent::OutputItemDone { item, .. } => match item {
            ResponseOutputItem::FunctionCall {
                call_id,
                name,
                arguments,
                status,
                ..
            } => {
                assert_eq!(call_id, "call-1");
                assert_eq!(name, "get_weather");
                assert_eq!(status.as_deref(), Some("completed"));
                let parsed: Value =
                    serde_json::from_str(arguments).expect("arguments must be JSON-parseable");
                assert_eq!(parsed, json!({ "city": "Paris" }));
            }
            other => panic!("expected function_call item, got {other:?}"),
        },
        other => panic!("expected output_item.done, got {other:?}"),
    }

    // The serialized output_item.done JSON must literally carry
    // "status":"completed" (ai-sdk validates the wire string, not the enum).
    let done_json = serde_json::to_value(&events[6]).unwrap();
    assert_eq!(done_json["item"]["status"], "completed");

    // The final completed Response carries the function_call output item.
    match events.last().unwrap() {
        ResponseStreamEvent::Completed { response, .. } => match &response.output[0] {
            ResponseOutputItem::FunctionCall {
                call_id, arguments, ..
            } => {
                assert_eq!(call_id, "call-1");
                let parsed: Value = serde_json::from_str(arguments).unwrap();
                assert_eq!(parsed, json!({ "city": "Paris" }));
            }
            other => panic!("expected function_call in final output, got {other:?}"),
        },
        other => panic!("expected completed, got {other:?}"),
    }
}

/// REGRESSION (@ai-sdk/openai streaming tool calls): the streamed
/// `output_item.done` function_call item MUST serialize `"status":"completed"`
/// (ai-sdk's done-chunk schema pins `status: z.literal("completed")`), while
/// the `output_item.added` function_call item MUST NOT carry a `status` field
/// (ai-sdk's added-chunk schema has none). Without the done-side status the
/// chunk degrades to `unknown_chunk` and the tool call is never reconstructed.
#[test]
fn tool_use_stream_done_item_serializes_status_completed() {
    let events = drive(&[
        ev_message_start(),
        ev_tool_start(0, "call-1", "get_weather"),
        ev_tool_input(0, "{\"city\":\"Tokyo\"}"),
        ev_block_stop(0),
        ev_message_stop(StopReason::ToolUse),
        ev_metadata(12, 6, 18),
    ]);

    let added = events
        .iter()
        .find(|e| matches!(e, ResponseStreamEvent::OutputItemAdded { .. }))
        .expect("an output_item.added event");
    let added_item = &serde_json::to_value(added).unwrap()["item"];
    assert_eq!(added_item["type"], "function_call");
    assert!(
        added_item.get("status").is_none(),
        "output_item.added function_call MUST NOT carry status: {added_item}"
    );

    let done = events
        .iter()
        .find(|e| matches!(e, ResponseStreamEvent::OutputItemDone { item, .. } if matches!(item, ResponseOutputItem::FunctionCall { .. })))
        .expect("an output_item.done function_call event");
    let done_item = &serde_json::to_value(done).unwrap()["item"];
    assert_eq!(done_item["type"], "function_call");
    assert_eq!(
        done_item["status"], "completed",
        "output_item.done function_call MUST serialize status:completed: {done_item}"
    );
    // The other fields remain unchanged.
    assert_eq!(done_item["call_id"], "call-1");
    assert_eq!(done_item["name"], "get_weather");
    assert_eq!(done_item["id"], "fc_call-1");
    assert_eq!(done_item["arguments"], "{\"city\":\"Tokyo\"}");

    // The final completed Response's function_call output item is the
    // non-stream assembly and MUST stay status-free (unchanged contract).
    let completed = events.last().unwrap();
    let completed_item = &serde_json::to_value(completed).unwrap()["response"]["output"][0];
    assert_eq!(completed_item["type"], "function_call");
    assert!(
        completed_item.get("status").is_none(),
        "completed function_call output item MUST NOT carry status: {completed_item}"
    );
}

#[test]
fn client_tool_added_events_wait_for_required_payloads() {
    let cases = [
        (
            json!({"type":"local_shell"}),
            "local_shell",
            json!({"action":{"type":"exec","command":["pwd"]}}),
            "local_shell_call",
            "action",
            json!({"type":"exec","command":["pwd"]}),
        ),
        (
            json!({"type":"shell"}),
            "shell",
            json!({"commands":["pwd"],"timeout_ms":1000}),
            "shell_call",
            "action",
            json!({"commands":["pwd"],"timeout_ms":1000}),
        ),
        (
            json!({"type":"apply_patch"}),
            "apply_patch",
            json!({"operation":{"type":"update_file","path":"src/lib.rs","diff":"@@"}}),
            "apply_patch_call",
            "operation",
            json!({"type":"update_file","path":"src/lib.rs","diff":"@@"}),
        ),
    ];

    for (tool, name, input, item_type, payload_key, expected_payload) in cases {
        let encoded = serde_json::to_string(&input).unwrap();
        let events = drive_with_tool(
            tool,
            &[
                ev_message_start(),
                ev_tool_start(0, "call-client", name),
                ev_tool_input(0, &encoded),
                ev_block_stop(0),
                ev_message_stop(StopReason::ToolUse),
                ev_metadata(8, 4, 12),
            ],
        );
        let added = events
            .iter()
            .find(|event| matches!(event, ResponseStreamEvent::OutputItemAdded { .. }))
            .expect("delayed output_item.added");
        let added = serde_json::to_value(added).unwrap();
        assert_eq!(added["item"]["type"], item_type);
        assert_eq!(added["item"][payload_key], expected_payload);
        assert!(added["item"].get("name").is_none());

        let done = events
            .iter()
            .find(|event| matches!(event, ResponseStreamEvent::OutputItemDone { .. }))
            .expect("output_item.done");
        let done = serde_json::to_value(done).unwrap();
        assert_eq!(done["item"]["type"], item_type);
        assert_eq!(done["item"][payload_key], expected_payload);
    }
}

#[test]
fn reasoning_stream_emits_reasoning_item_before_message() {
    let events = drive(&[
        ev_message_start(),
        ev_reasoning_text("let me ", 0),
        ev_reasoning_text("think", 0),
        ev_text("The answer is 4.", 1),
        ev_message_stop(StopReason::EndTurn),
        ev_metadata(10, 5, 15),
    ]);

    let types: Vec<String> = events.iter().map(type_of).collect();
    assert_eq!(
        types,
        vec![
            "response.created",
            "response.in_progress",
            // reasoning item FIRST.
            "response.output_item.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.done",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.output_item.done",
            // then the message item.
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ],
        "reasoning lifecycle order mismatch"
    );

    assert_monotonic_from_zero(&events);
    assert_no_done_no_argdelta(&events);

    // The reasoning item is emitted via reasoning_text.delta — NOT <think>.
    for ev in &events {
        let s = serde_json::to_string(ev).unwrap();
        assert!(!s.contains("<think>"), "<think> leaked into reasoning: {s}");
    }

    // First output_item.added is a reasoning item.
    match &events[2] {
        ResponseStreamEvent::OutputItemAdded { item, .. } => {
            assert!(matches!(item, ResponseOutputItem::Reasoning { .. }));
        }
        other => panic!("expected reasoning output_item.added, got {other:?}"),
    }
    // Reasoning text delta carries the first fragment.
    match &events[4] {
        ResponseStreamEvent::ReasoningTextDelta { delta, .. } => assert_eq!(delta, "let me "),
        other => panic!("expected reasoning_text.delta, got {other:?}"),
    }
    // The paired summary delta carries the SAME fragment.
    match &events[5] {
        ResponseStreamEvent::ReasoningSummaryTextDelta { delta, .. } => {
            assert_eq!(delta, "let me ")
        }
        other => panic!("expected reasoning_summary_text.delta, got {other:?}"),
    }
    // reasoning_text.done carries the coalesced reasoning text.
    match &events[8] {
        ResponseStreamEvent::ReasoningTextDone { text, .. } => assert_eq!(text, "let me think"),
        other => panic!("expected reasoning_text.done, got {other:?}"),
    }

    // The final completed Response has reasoning FIRST, then the message.
    match events.last().unwrap() {
        ResponseStreamEvent::Completed { response, .. } => {
            assert_eq!(response.output.len(), 2);
            assert!(matches!(
                response.output[0],
                ResponseOutputItem::Reasoning { .. }
            ));
            assert!(matches!(
                response.output[1],
                ResponseOutputItem::Message { .. }
            ));
        }
        other => panic!("expected completed, got {other:?}"),
    }
}

#[test]
fn signature_only_reasoning_emits_capsule_without_text_events() {
    let events = signature_only_events();
    let types: Vec<String> = events.iter().map(type_of).collect();
    assert_eq!(
        types,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    assert_monotonic_from_zero(&events);
    assert_no_done_no_argdelta(&events);
    assert!(!events.iter().any(|event| matches!(
        event,
        ResponseStreamEvent::ReasoningTextDelta { .. }
            | ResponseStreamEvent::ReasoningTextDone { .. }
            | ResponseStreamEvent::ReasoningSummaryTextDelta { .. }
            | ResponseStreamEvent::ReasoningSummaryTextDone { .. }
    )));

    let done = events
        .iter()
        .find(|event| matches!(event, ResponseStreamEvent::OutputItemDone { .. }))
        .expect("reasoning output_item.done");
    let done = serde_json::to_value(done).unwrap();
    assert_eq!(done["item"]["type"], "reasoning");
    assert_eq!(done["item"]["summary"][0]["text"], "");
    let encrypted = done["item"]["encrypted_content"]
        .as_str()
        .expect("signature-only item keeps encrypted_content");
    assert!(encrypted.starts_with("bedrock-reasoning-v1:"));

    let completed = serde_json::to_value(events.last().expect("response.completed")).unwrap();
    assert_eq!(completed["response"]["output"][0]["type"], "reasoning");
    assert_eq!(
        completed["response"]["output"][0]["encrypted_content"],
        encrypted
    );
}

#[test]
fn text_and_signature_reasoning_preserves_existing_event_stream() {
    let events = drive(&[
        ev_message_start(),
        ev_reasoning_text("thinking", 0),
        ev_reasoning_signature("provider-signature", 0),
        ev_text("answer", 1),
        ev_message_stop(StopReason::EndTurn),
        ev_metadata(6, 3, 9),
    ]);
    let types: Vec<String> = events.iter().map(type_of).collect();
    assert_eq!(
        types,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.done",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    assert_monotonic_from_zero(&events);

    let expected_encrypted = encode_reasoning_envelope(&[json!({
        "reasoningContent": {
            "reasoningText": { "text": "thinking", "signature": "provider-signature" }
        }
    })])
    .expect("signed reasoning envelope");
    let serialized: Vec<Value> = events
        .iter()
        .map(|event| serde_json::to_value(event).unwrap())
        .collect();
    let reasoning_done = serialized
        .iter()
        .find(|event| {
            event["type"] == "response.output_item.done" && event["item"]["type"] == "reasoning"
        })
        .expect("reasoning output_item.done");
    assert_eq!(reasoning_done["item"]["summary"][0]["text"], "thinking");
    assert_eq!(
        reasoning_done["item"]["encrypted_content"],
        expected_encrypted
    );
}

#[tokio::test]
async fn streaming_reasoning_capsule_round_trips_through_continuation_decoder() {
    let events = signature_only_events();
    let completed = serde_json::to_value(events.last().expect("response.completed")).unwrap();
    let encrypted = completed["response"]["output"][0]["encrypted_content"]
        .as_str()
        .expect("streaming encrypted_content");
    let continuation: ResponsesRequest = serde_json::from_value(json!({
        "model": MODEL,
        "input": [
            { "type": "message", "role": "user", "content": "continue" },
            {
                "type": "reasoning",
                "id": "rs_test",
                "summary": [{ "type": "summary_text", "text": "" }],
                "encrypted_content": encrypted
            }
        ]
    }))
    .expect("continuation request");
    let caps = ConfigModelCapabilities::new(
        ModelCapabilityConfig::load("config/models.toml").expect("load model capabilities"),
    );
    let decoded = to_responses_converse_input(&continuation, MODEL, &TestResolver, &caps)
        .await
        .expect("streaming capsule accepted by continuation decoder");
    let messages = decoded.messages.as_array().expect("messages array");
    assert_eq!(
        messages[1]["content"][0]["reasoningContent"]["reasoningText"],
        json!({ "text": "", "signature": "provider-signature" })
    );
}

#[tokio::test]
async fn streaming_reasoning_capsule_preserves_block_order_and_fragments() {
    let events = drive(&[
        ev_message_start(),
        ev_reasoning_redacted(b"redacted-", 0),
        ev_reasoning_redacted(b"payload", 0),
        ev_block_stop(0),
        ev_reasoning_text("sum", 1),
        ev_reasoning_text("mary", 1),
        ev_reasoning_signature("provider-", 1),
        ev_reasoning_signature("signature", 1),
        ev_block_stop(1),
        ev_text("answer", 2),
        ev_message_stop(StopReason::EndTurn),
        ev_metadata(8, 4, 12),
    ]);
    let completed = serde_json::to_value(events.last().expect("response.completed")).unwrap();
    let encrypted = completed["response"]["output"][0]["encrypted_content"]
        .as_str()
        .expect("streaming encrypted_content");
    let continuation: ResponsesRequest = serde_json::from_value(json!({
        "model": MODEL,
        "input": [
            { "type": "message", "role": "user", "content": "continue" },
            {
                "type": "reasoning",
                "id": "rs_test",
                "summary": [{ "type": "summary_text", "text": "summary" }],
                "encrypted_content": encrypted
            }
        ]
    }))
    .expect("continuation request");
    let caps = ConfigModelCapabilities::new(
        ModelCapabilityConfig::load("config/models.toml").expect("load model capabilities"),
    );
    let decoded = to_responses_converse_input(&continuation, MODEL, &TestResolver, &caps)
        .await
        .expect("streaming capsule accepted by continuation decoder");
    let messages = decoded.messages.as_array().expect("messages array");
    assert_eq!(
        messages[1]["content"],
        json!([
            {
                "reasoningContent": {
                    "redactedContent":
                        base64::engine::general_purpose::STANDARD.encode(b"redacted-payload")
                }
            },
            {
                "reasoningContent": {
                    "reasoningText": {
                        "text": "summary",
                        "signature": "provider-signature"
                    }
                }
            }
        ])
    );
}

#[test]
fn redacted_only_reasoning_suppresses_empty_text_events() {
    let events = drive(&[
        ev_message_start(),
        ev_reasoning_redacted(b"opaque", 0),
        ev_block_stop(0),
        ev_message_stop(StopReason::EndTurn),
        ev_metadata(4, 1, 5),
    ]);
    assert!(!events.iter().any(|event| matches!(
        event,
        ResponseStreamEvent::ReasoningTextDelta { .. }
            | ResponseStreamEvent::ReasoningTextDone { .. }
            | ResponseStreamEvent::ReasoningSummaryTextDelta { .. }
            | ResponseStreamEvent::ReasoningSummaryTextDone { .. }
    )));
    assert_monotonic_from_zero(&events);

    let completed = serde_json::to_value(events.last().expect("response.completed")).unwrap();
    assert!(completed["response"]["output"][0]["encrypted_content"]
        .as_str()
        .is_some_and(|value| value.starts_with("bedrock-reasoning-v1:")));
}

// -- dual reasoning emission: text family + ai-sdk summary family --------

/// A reasoning stream emits BOTH reasoning families so opencode (which keys
/// off `reasoning_text.*`) AND the vercel ai-sdk Responses parser (which
/// keys off `reasoning_summary_text.*`) each render reasoning live. Every
/// `reasoning_text.delta` is paired with a `reasoning_summary_text.delta`
/// carrying the identical fragment, all sharing one `item_id`, with
/// strictly monotonic `sequence_number`s across the combined set.
#[test]
fn reasoning_emits_both_text_and_summary_families() {
    let events = drive(&[
        ev_message_start(),
        ev_reasoning_text("alpha", 0),
        ev_reasoning_text("beta", 0),
        ev_message_stop(StopReason::EndTurn),
        ev_metadata(4, 2, 6),
    ]);

    let mut text_deltas: Vec<String> = Vec::new();
    let mut summary_deltas: Vec<String> = Vec::new();
    let mut reasoning_item_ids: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    let mut saw_summary_part_added = false;
    let mut saw_summary_part_done = false;
    let mut saw_summary_text_done = false;

    for ev in &events {
        match ev {
            ResponseStreamEvent::ReasoningTextDelta { delta, item_id, .. } => {
                text_deltas.push(delta.clone());
                reasoning_item_ids.insert(item_id.clone());
            }
            ResponseStreamEvent::ReasoningSummaryTextDelta {
                delta,
                item_id,
                summary_index,
                ..
            } => {
                summary_deltas.push(delta.clone());
                reasoning_item_ids.insert(item_id.clone());
                assert_eq!(*summary_index, 0, "summary_index must be 0");
            }
            ResponseStreamEvent::ReasoningSummaryPartAdded {
                item_id,
                summary_index,
                ..
            } => {
                saw_summary_part_added = true;
                reasoning_item_ids.insert(item_id.clone());
                assert_eq!(*summary_index, 0);
            }
            ResponseStreamEvent::ReasoningSummaryPartDone {
                item_id,
                summary_index,
                ..
            } => {
                saw_summary_part_done = true;
                reasoning_item_ids.insert(item_id.clone());
                assert_eq!(*summary_index, 0);
            }
            ResponseStreamEvent::ReasoningSummaryTextDone { text, item_id, .. } => {
                saw_summary_text_done = true;
                reasoning_item_ids.insert(item_id.clone());
                assert_eq!(text, "alphabeta");
            }
            _ => {}
        }
    }

    assert_eq!(text_deltas, vec!["alpha", "beta"]);
    assert_eq!(
        summary_deltas, text_deltas,
        "summary deltas must mirror the text deltas exactly"
    );
    assert!(
        saw_summary_part_added,
        "missing reasoning_summary_part.added"
    );
    assert!(saw_summary_part_done, "missing reasoning_summary_part.done");
    assert!(saw_summary_text_done, "missing reasoning_summary_text.done");
    assert_eq!(
        reasoning_item_ids.len(),
        1,
        "both reasoning families must share one item_id, got {reasoning_item_ids:?}"
    );

    assert_monotonic_from_zero(&events);
    assert_no_done_no_argdelta(&events);
}

// -- mid-stream error → response.failed, no completed --------------------

#[test]
fn fail_emits_response_failed_and_is_terminal() {
    let mut st = state();
    st.map_event(&ev_message_start());
    let failed = st.fail(&AppError::Internal("boom".to_string()));
    assert_eq!(failed.len(), 1);
    match &failed[0] {
        ResponseStreamEvent::Failed { response, .. } => {
            assert_eq!(response.status, "failed");
            assert!(response.error.is_some());
        }
        other => panic!("expected response.failed, got {other:?}"),
    }
    // After failure, finish() is a no-op (no spurious completed).
    assert!(st.finish().is_empty());
}

/// A receiver error after `messageStop(ToolUse)` but before clean EOF must not
/// leak an executable tool call. Tool completion is committed only by finish().
#[test]
fn late_stream_failure_after_message_stop_never_emits_tool_done() {
    let mut st = state();
    let mut events = Vec::new();
    for event in [
        ev_message_start(),
        ev_tool_start(0, "call-late", "write"),
        ev_tool_input(0, "{\"path\":\"file\"}"),
        ev_block_stop(0),
        ev_message_stop(StopReason::ToolUse),
    ] {
        events.extend(st.map_event(&event));
    }
    events.extend(st.fail(&AppError::Internal("late receiver error".to_string())));

    assert!(matches!(
        events.last(),
        Some(ResponseStreamEvent::Failed { .. })
    ));
    assert!(!events.iter().any(|event| matches!(
        event,
        ResponseStreamEvent::FunctionCallArgumentsDone { .. }
            | ResponseStreamEvent::OutputItemDone { .. }
    )));
    assert_monotonic_from_zero(&events);
}

/// The error code in a `response.failed` event is mapped by the shared
/// [`crate::error::responses_error`] mapper.
fn failed_error_code(st: &mut ResponsesStreamState, err: &AppError) -> String {
    let events = st.fail(err);
    assert_eq!(events.len(), 1);
    match &events[0] {
        ResponseStreamEvent::Failed { response, .. } => response
            .error
            .as_ref()
            .and_then(|e| e["code"].as_str())
            .expect("response.error.code present")
            .to_string(),
        other => panic!("expected response.failed, got {other:?}"),
    }
}

/// A simulated Bedrock `ThrottlingException` produces a `response.failed`
/// event carrying `rate_limit_exceeded` (MUST DO scenario 1).
#[test]
fn fail_throttling_carries_rate_limit_exceeded() {
    let mut st = state();
    st.map_event(&ev_message_start());
    let err = from_bedrock_sdk_error(&meta("ThrottlingException", "slow down"));
    assert_eq!(failed_error_code(&mut st, &err), "rate_limit_exceeded");
}

/// A simulated `ValidationException` maps to `context_length_exceeded`
/// inside the `response.failed` event (MUST DO scenario 2).
#[test]
fn fail_validation_carries_context_length_exceeded() {
    let mut st = state();
    st.map_event(&ev_message_start());
    let err = from_bedrock_sdk_error(&meta("ValidationException", "too long"));
    assert_eq!(failed_error_code(&mut st, &err), "context_length_exceeded");
}

/// An `AccessDeniedException` (Bedrock denying the gateway's identity) fails
/// the stream with `permission_denied` and Bedrock's reason, ARNs replaced,
/// not with the client-key message.
#[test]
fn fail_access_denied_carries_permission_denied_and_reason() {
    let mut st = state();
    st.map_event(&ev_message_start());
    let err = from_bedrock_sdk_error(&meta(
        "AccessDeniedException",
        "User: arn:aws:sts::123456789012:assumed-role/r/s is not authorized",
    ));
    let events = st.fail(&err);
    let ResponseStreamEvent::Failed { response, .. } = &events[0] else {
        panic!("expected response.failed, got {:?}", events[0]);
    };
    let error = response.error.as_ref().expect("response.error present");
    assert_eq!(error["code"], "permission_denied");
    assert_eq!(
        error["message"],
        "Bedrock denied the gateway access: User: <arn> is not authorized"
    );
}

/// A simulated 5xx / `ServiceUnavailableException` maps to
/// `server_is_overloaded` inside the `response.failed` event (MUST DO
/// scenario 2).
#[test]
fn fail_service_unavailable_carries_server_is_overloaded() {
    let mut st = state();
    st.map_event(&ev_message_start());
    let err = from_bedrock_sdk_error(&meta("ServiceUnavailableException", "down"));
    assert_eq!(failed_error_code(&mut st, &err), "server_is_overloaded");
}

/// MUST DO scenario 4: a mid-stream error emits exactly one
/// `response.failed` event and the stream terminates cleanly (the
/// connection is NOT dropped — `finish()` afterwards is a no-op rather than
/// silently truncating).
#[test]
fn mid_stream_error_emits_failed_not_dropped_stream() {
    let mut st = state();
    st.map_event(&ev_message_start());
    st.map_event(&ev_text("partial", 0));
    let err = from_bedrock_sdk_error(&meta("InternalServerException", "kaboom"));
    let events = st.fail(&err);
    assert_eq!(events.len(), 1, "exactly one response.failed, not a drop");
    assert!(matches!(events[0], ResponseStreamEvent::Failed { .. }));
    assert!(
        st.finish().is_empty(),
        "no spurious completed after failure"
    );
}

/// Build a Bedrock-style [`ErrorMetadata`] for the failure-mapping tests.
fn meta(code: &str, message: &str) -> aws_smithy_types::error::metadata::ErrorMetadata {
    aws_smithy_types::error::metadata::ErrorMetadata::builder()
        .code(code)
        .message(message)
        .build()
}

// -- content-filter stop reason → incomplete status ----------------------

/// A `content_filtered` stop reason maps the terminal Response to
/// `status == "incomplete"` with `incomplete_details.reason ==
/// "content_filter"` (reusing the non-stream mapper). The stream still
/// terminates on `response.completed` — there is NO separate refusal stream
/// event from the Bedrock state machine.
#[test]
fn content_filter_stop_reason_yields_incomplete_event() {
    let events = drive(&[
        ev_message_start(),
        ev_text("partial", 0),
        ev_message_stop(StopReason::ContentFiltered),
        ev_metadata(5, 1, 6),
    ]);

    // Terminates on response.completed (the lifecycle envelope), not a
    // refusal event.
    match events.last().expect("completed") {
        ResponseStreamEvent::Incomplete { response, .. } => {
            assert_eq!(response.status, "incomplete");
            let details = response
                .incomplete_details
                .as_ref()
                .expect("incomplete_details present");
            assert_eq!(details["reason"], "content_filter");
        }
        other => panic!("expected response.incomplete last, got {other:?}"),
    }
    assert_no_done_no_argdelta(&events);
}

// -- refusal stream events are NEVER emitted by the state machine ---------

/// NEGATIVE LOCK: the Bedrock state machine NEVER emits
/// `response.refusal.delta` / `response.refusal.done` events. The refusal
/// stream-event variants exist in the schema for SDK/client compatibility
/// only (a content filter surfaces as an `incomplete` completed Response,
/// not a refusal stream event). This guards against a future change that
/// would start emitting refusal events and break the codex/ai-sdk contract.
#[test]
fn state_machine_never_emits_refusal_stream_events() {
    let cases: Vec<Vec<ConverseStreamOutput>> = vec![
        // text path
        vec![
            ev_message_start(),
            ev_text("hi", 0),
            ev_message_stop(StopReason::EndTurn),
            ev_metadata(1, 1, 2),
        ],
        // content-filtered path
        vec![
            ev_message_start(),
            ev_text("x", 0),
            ev_message_stop(StopReason::ContentFiltered),
            ev_metadata(1, 1, 2),
        ],
        // tool path
        vec![
            ev_message_start(),
            ev_tool_start(0, "c1", "f"),
            ev_tool_input(0, "{}"),
            ev_block_stop(0),
            ev_message_stop(StopReason::ToolUse),
            ev_metadata(1, 1, 2),
        ],
    ];
    for events in cases {
        let driven = drive(&events);
        for ev in &driven {
            let s = serde_json::to_string(ev).unwrap();
            assert!(
                !s.contains("response.refusal"),
                "state machine unexpectedly emitted a refusal event: {s}"
            );
        }
    }
}

// -- T3 regression: typed-stream lifecycle locked for the T5 seam refactor

/// CHARACTERIZATION LOCK (T3): pins TODAY's typed Converse→Responses SSE
/// streaming lifecycle so the later raw-bytes seam refactor (T5) cannot
/// silently regress it. This drives the CURRENT
/// [`ResponsesStreamState`] / [`converse_stream_to_openai_responses`] path
/// (via the same `drive()` harness the async wrapper mirrors) over a
/// representative reasoning+text+tool response and asserts, using the
/// [`ResponseStreamEvent::event_type`] wire tags:
///
/// 1. the exact ordered `event_type()` sequence,
/// 2. the terminal event is `response.completed`, and
/// 3. ZERO `[DONE]` sentinels appear anywhere (the Responses surface, unlike
///    chat, never emits `[DONE]` — AGENTS.md §9).
///
/// If T5 reorders, drops, or appends any lifecycle event — or leaks a
/// `[DONE]` — this test fails, flagging a behavior change for review.
#[test]
fn converse_responses_stream_lifecycle_locked() {
    // A representative response exercising reasoning, then text, then a
    // tool call — the full lifecycle fan-out in one stream.
    let events = drive(&[
        ev_message_start(),
        ev_reasoning_text("thinking", 0),
        ev_text("Answer", 1),
        ev_block_stop(1),
        ev_tool_start(2, "call-1", "get_weather"),
        ev_tool_input(2, "{\"city\":\"Paris\"}"),
        ev_block_stop(2),
        ev_message_stop(StopReason::ToolUse),
        ev_metadata(20, 10, 30),
    ]);

    // (a) The exact ordered wire-type sequence, read straight off
    // ResponseStreamEvent::event_type() (the tag the SSE frame carries).
    let tags: Vec<&str> = events.iter().map(ResponseStreamEvent::event_type).collect();
    assert_eq!(
        tags,
        vec![
            "response.created",
            "response.in_progress",
            // reasoning item lifecycle (structured, NOT <think>).
            "response.output_item.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.done",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.output_item.done",
            // message item lifecycle.
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            // function_call item: add + argument lifecycle + done.
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            // terminal envelope.
            "response.completed",
        ],
        "typed Responses stream lifecycle order changed — T5 seam refactor must preserve this"
    );

    // (b) The terminal event MUST be response.completed.
    assert_eq!(
        events
            .last()
            .map(ResponseStreamEvent::event_type)
            .expect("at least one event"),
        "response.completed",
        "Responses stream MUST terminate on response.completed"
    );
    assert!(
        matches!(events.last(), Some(ResponseStreamEvent::Completed { .. })),
        "terminal event must be the Completed variant"
    );

    // (c) ZERO [DONE] sentinels anywhere — neither in the wire tags nor in
    // any serialized event payload (the Responses surface never emits one).
    assert!(
        !tags.contains(&"[DONE]"),
        "no event_type may be the [DONE] sentinel"
    );
    for ev in &events {
        let s = serde_json::to_string(ev).expect("event serializes");
        assert!(
            !s.contains("[DONE]"),
            "[DONE] sentinel leaked into the Responses stream: {s}"
        );
    }

    // Sanity: the lock guards a single terminal completion, not many.
    let completed = tags.iter().filter(|t| **t == "response.completed").count();
    assert_eq!(completed, 1, "exactly one response.completed expected");
}

// -- truncated tool blocks never become executable ----------------------

/// REGRESSION: Bedrock may emit `contentBlockStop` before the later
/// `messageStop(MaxTokens)`. The block stop must not prematurely create an
/// executable tool call, even when the accumulated JSON happens to be valid.
#[test]
fn tool_block_closed_before_max_tokens_never_emits_done() {
    let events = drive(&[
        ev_message_start(),
        ev_tool_start(0, "call-closed", "write"),
        ev_tool_input(0, "{\"path\":\"large-file\"}"),
        ev_block_stop(0),
        ev_message_stop(StopReason::MaxTokens),
        ev_metadata(12, 32, 44),
    ]);

    let types: Vec<String> = events.iter().map(type_of).collect();
    assert_eq!(
        types,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.incomplete",
        ]
    );
    assert_monotonic_from_zero(&events);
    assert!(!events.iter().any(|event| matches!(
        event,
        ResponseStreamEvent::FunctionCallArgumentsDone { .. }
            | ResponseStreamEvent::OutputItemDone { .. }
    )));
}

/// Malformed tool JSON on a nominal `tool_use` stop is an explicit upstream
/// failure, never normalized to `{}` and marked completed.
#[test]
fn malformed_tool_arguments_fail_without_output_item_done() {
    let events = drive(&[
        ev_message_start(),
        ev_tool_start(0, "call-bad", "write"),
        ev_tool_input(0, "{\"path\":"),
        ev_block_stop(0),
        ev_message_stop(StopReason::ToolUse),
        ev_metadata(12, 6, 18),
    ]);

    assert!(matches!(
        events.last(),
        Some(ResponseStreamEvent::Failed { .. })
    ));
    assert!(!events.iter().any(|event| matches!(
        event,
        ResponseStreamEvent::FunctionCallArgumentsDone { .. }
            | ResponseStreamEvent::OutputItemDone { .. }
    )));
    assert_monotonic_from_zero(&events);
}

/// A tool block that receives input but no `contentBlockStop` before a
/// truncation must never be marked completed or become executable.
#[test]
fn tool_block_open_at_stop_remains_incomplete() {
    let events = drive(&[
        ev_message_start(),
        ev_tool_start(0, "call-open", "get_weather"),
        ev_tool_input(0, "{\"city\":\"Paris\"}"),
        ev_message_stop(StopReason::MaxTokens),
        ev_metadata(12, 6, 18),
    ]);

    let types: Vec<String> = events.iter().map(type_of).collect();
    assert_eq!(
        types,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.incomplete",
        ],
        "truncated tool block must not emit output_item.done"
    );

    assert_monotonic_from_zero(&events);
    assert_no_done_no_argdelta(&events);

    assert!(!events
        .iter()
        .any(|event| matches!(event, ResponseStreamEvent::OutputItemDone { .. })));

    // The completed Response carries the tool call and the incomplete
    // status from the max_tokens truncation.
    match events.last().unwrap() {
        ResponseStreamEvent::Incomplete { response, .. } => {
            assert_eq!(response.status, "incomplete");
            assert_eq!(
                response.incomplete_details.as_ref().expect("details")["reason"],
                "max_output_tokens"
            );
            match &response.output[0] {
                ResponseOutputItem::FunctionCall { call_id, .. } => {
                    assert_eq!(call_id, "call-open");
                }
                other => panic!("expected function_call in final output, got {other:?}"),
            }
        }
        other => panic!("expected incomplete, got {other:?}"),
    }
}

// -- finish() is idempotent ----------------------------------------------

#[test]
fn finish_is_idempotent() {
    let mut st = state();
    st.map_event(&ev_message_start());
    let first = st.finish();
    assert!(!first.is_empty());
    assert!(st.finish().is_empty(), "second finish must be empty");
}

// ---------------------------------------------------------------------------
// Tool-search lane: Anthropic Messages stream events through the adapter
// ---------------------------------------------------------------------------

/// The zuno golden request-2 tools (`tool_search` plus the searched namespace)
/// and the registry the tool-search lane builds for them.
fn tool_search_state() -> ResponsesStreamState {
    let mut value: Value = serde_json::from_str(include_str!(
        "../../tests/golden/fixtures/responses_tool_search/request-2.json"
    ))
    .unwrap();
    value["model"] = json!("global.anthropic.claude-sonnet-5-5");
    let req: ResponsesRequest = serde_json::from_value(value).unwrap();
    let (_, mut registry) =
        crate::bedrock::responses_translate::build_responses_tools_with(&req, true, false).unwrap();
    registry
        .add_searched(&crate::bedrock::responses_translate::collect_searched_tools(&req).unwrap());
    ResponsesStreamState::new_with_tools(
        "global.anthropic.claude-sonnet-5-5".to_string(),
        RID.to_string(),
        req,
        Arc::from("req-test"),
        Instant::now(),
        registry,
    )
}

/// Drive Messages events (JSON) through the adapter and the state machine,
/// the way `invoke_stream_to_openai_responses` does.
fn drive_messages(st: &mut ResponsesStreamState, events: &[Value]) -> Vec<ResponseStreamEvent> {
    let mut adapter = MessagesStreamAdapter::new();
    let mut out = Vec::new();
    for event in events {
        let bytes = serde_json::to_vec(event).unwrap();
        for converse in adapter.map_chunk(&bytes).expect("adapter") {
            out.extend(st.map_event(&converse));
        }
        if st.finalized {
            return out;
        }
    }
    out.extend(st.finish());
    out
}

fn messages_tool_events(name: &str, fragments: &[&str], stop_reason: &str) -> Vec<Value> {
    let mut events = vec![
        json!({ "type": "message_start", "message": { "id": "msg_1", "role": "assistant",
            "usage": { "input_tokens": 12, "cache_read_input_tokens": 900,
                       "cache_creation_input_tokens": 30, "output_tokens": 1 } } }),
        json!({ "type": "ping" }),
        json!({ "type": "content_block_start", "index": 0,
            "content_block": { "type": "tool_use", "id": "toolu_9", "name": name, "input": {} } }),
    ];
    for fragment in fragments {
        events.push(json!({ "type": "content_block_delta", "index": 0,
            "delta": { "type": "input_json_delta", "partial_json": fragment } }));
    }
    events.push(json!({ "type": "content_block_stop", "index": 0 }));
    events.push(
        json!({ "type": "message_delta", "delta": { "stop_reason": stop_reason },
        "usage": { "output_tokens": 21 } }),
    );
    events.push(json!({ "type": "message_stop" }));
    events
}

/// Acceptance 5 (stream): a `tool_search` call surfaces only as
/// `output_item.done` with object arguments, never as a function call.
#[test]
fn messages_stream_tool_search_call_is_done_only() {
    let mut st = tool_search_state();
    let events = drive_messages(
        &mut st,
        &messages_tool_events(
            "tool_search",
            &["{\"query\":", "\"ticket\",\"limit\":5}"],
            "tool_use",
        ),
    );
    let types: Vec<String> = events.iter().map(type_of).collect();
    assert_eq!(
        types,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.done",
            "response.completed",
        ]
    );
    assert_monotonic_from_zero(&events);
    let done = serde_json::to_value(&events[2]).unwrap();
    assert_eq!(
        done["item"],
        json!({
            "type": "tool_search_call", "id": "ts_toolu_9", "call_id": "toolu_9",
            "execution": "client", "status": "completed",
            "arguments": { "query": "ticket", "limit": 5 }
        })
    );
    let completed = serde_json::to_value(&events[3]).unwrap();
    assert_eq!(completed["response"]["status"], "completed");
    assert_eq!(completed["response"]["output"][0], done["item"]);
    // compute_token_usage over the Messages counts.
    let usage = &completed["response"]["usage"];
    assert_eq!(usage["input_tokens"], 942);
    assert_eq!(usage["input_tokens_details"]["cached_tokens"], 900);
    assert_eq!(usage["output_tokens"], 21);
    assert_eq!(usage["total_tokens"], 963);
}

/// Acceptance 5 (stream): a searched tool streams as the usual function call,
/// under its own name and namespace.
#[test]
fn messages_stream_searched_tool_call_carries_namespace() {
    let mut st = tool_search_state();
    let events = drive_messages(
        &mut st,
        &messages_tool_events("mcp__ze_tools_deferred__ticket_search", &["{}"], "tool_use"),
    );
    let types: Vec<String> = events.iter().map(type_of).collect();
    assert_eq!(
        types,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let done = serde_json::to_value(&events[5]).unwrap();
    assert_eq!(done["item"]["type"], "function_call");
    assert_eq!(done["item"]["name"], "ticket_search");
    assert_eq!(done["item"]["namespace"], "mcp__ze_tools_deferred");
    assert_eq!(done["item"]["arguments"], "{}");
}

/// Acceptance 5 (stream): `refusal` after a closed tool_search block maps to
/// Converse's `content_filtered`: no done for the call, response incomplete.
#[test]
fn messages_stream_refusal_never_completes_search_call() {
    let mut st = tool_search_state();
    let events = drive_messages(
        &mut st,
        &messages_tool_events("tool_search", &["{\"query\":\"ticket\"}"], "refusal"),
    );
    let types: Vec<String> = events.iter().map(type_of).collect();
    assert_eq!(
        types,
        vec![
            "response.created",
            "response.in_progress",
            "response.incomplete"
        ]
    );
    let last = serde_json::to_value(events.last().unwrap()).unwrap();
    assert_eq!(last["response"]["status"], "incomplete");
    assert_eq!(
        last["response"]["incomplete_details"],
        json!({ "reason": "content_filter" })
    );
}

/// A `max_tokens` stop leaves the search call incomplete too.
#[test]
fn messages_stream_max_tokens_never_completes_search_call() {
    let mut st = tool_search_state();
    let events = drive_messages(
        &mut st,
        &messages_tool_events("tool_search", &["{\"query\":"], "max_tokens"),
    );
    assert!(!events
        .iter()
        .any(|e| type_of(e) == "response.output_item.done"));
    assert_eq!(type_of(events.last().unwrap()), "response.incomplete");
}

/// Thinking and text stream as the existing reasoning and message items; the
/// signed thinking lands in the replay envelope.
#[test]
fn messages_stream_thinking_and_text_use_existing_items() {
    let mut st = tool_search_state();
    let events = drive_messages(
        &mut st,
        &[
            json!({ "type": "message_start", "message": { "usage": { "input_tokens": 3, "output_tokens": 1 } } }),
            json!({ "type": "content_block_start", "index": 0,
                "content_block": { "type": "thinking", "thinking": "", "signature": "" } }),
            json!({ "type": "content_block_delta", "index": 0,
                "delta": { "type": "thinking_delta", "thinking": "plan" } }),
            json!({ "type": "content_block_delta", "index": 0,
                "delta": { "type": "signature_delta", "signature": "sig-1" } }),
            json!({ "type": "content_block_stop", "index": 0 }),
            json!({ "type": "content_block_start", "index": 1,
                "content_block": { "type": "text", "text": "" } }),
            json!({ "type": "content_block_delta", "index": 1,
                "delta": { "type": "text_delta", "text": "done" } }),
            json!({ "type": "content_block_stop", "index": 1 }),
            json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" },
                "usage": { "output_tokens": 4 } }),
            json!({ "type": "message_stop" }),
        ],
    );
    let completed = serde_json::to_value(events.last().unwrap()).unwrap();
    assert_eq!(completed["type"], "response.completed");
    let output = completed["response"]["output"].as_array().unwrap();
    assert_eq!(output[0]["type"], "reasoning");
    assert!(output[0]["encrypted_content"]
        .as_str()
        .unwrap()
        .starts_with("bedrock-reasoning-v1:"));
    assert_eq!(output[1]["type"], "message");
    assert_eq!(output[1]["content"][0]["text"], "done");
    assert!(events
        .iter()
        .any(|e| type_of(e) == "response.reasoning_text.delta"));
}

/// A Messages `error` event is a stream failure.
#[test]
fn messages_stream_error_event_is_an_error() {
    let mut adapter = MessagesStreamAdapter::new();
    let err = adapter
        .map_chunk(
            br#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        )
        .unwrap_err();
    assert!(matches!(err, AppError::UpstreamBedrock(_)));
    let mut st = tool_search_state();
    let failed = serde_json::to_value(st.fail(&err).remove(0)).unwrap();
    assert_eq!(failed["type"], "response.failed");
    assert_eq!(failed["response"]["error"]["code"], "server_is_overloaded");
}

// ---------------------------------------------------------------------------
// Step mode for the web search loop (plan C2)
// ---------------------------------------------------------------------------

/// One ConverseStream event from the compact JSONL fixture shape of
/// `tests/golden/fixtures/` (`messageStart`, `contentBlockStart.toolUse`,
/// `contentBlockDelta.{text,reasoningText,reasoningSignature,toolUseInput}`,
/// `contentBlockStop`, `messageStop`, `metadata.usage`).
pub(crate) fn fixture_event(line: &Value) -> ConverseStreamOutput {
    let index = |v: &Value| {
        v.get("contentBlockIndex")
            .and_then(Value::as_i64)
            .and_then(|i| i32::try_from(i).ok())
            .unwrap_or(0)
    };
    if line.get("messageStart").is_some() {
        return ev_message_start();
    }
    if let Some(start) = line.get("contentBlockStart") {
        let tool_use = &start["toolUse"];
        return ev_tool_start(
            index(start),
            tool_use["toolUseId"].as_str().unwrap(),
            tool_use["name"].as_str().unwrap(),
        );
    }
    if let Some(delta) = line.get("contentBlockDelta") {
        if let Some(text) = delta.get("text").and_then(Value::as_str) {
            return ev_text(text, index(delta));
        }
        if let Some(text) = delta.get("reasoningText").and_then(Value::as_str) {
            return ev_reasoning_text(text, index(delta));
        }
        if let Some(signature) = delta.get("reasoningSignature").and_then(Value::as_str) {
            return ev_reasoning_signature(signature, index(delta));
        }
        if let Some(input) = delta.get("toolUseInput").and_then(Value::as_str) {
            return ev_tool_input(index(delta), input);
        }
        panic!("unknown contentBlockDelta shape: {delta}");
    }
    if let Some(stop) = line.get("contentBlockStop") {
        return ConverseStreamOutput::ContentBlockStop(
            ContentBlockStopEvent::builder()
                .content_block_index(index(stop))
                .build()
                .unwrap(),
        );
    }
    if let Some(stop) = line.get("messageStop") {
        return ConverseStreamOutput::MessageStop(
            MessageStopEvent::builder()
                .stop_reason(StopReason::from(stop["stopReason"].as_str().unwrap()))
                .build()
                .unwrap(),
        );
    }
    if let Some(metadata) = line.get("metadata") {
        let usage = &metadata["usage"];
        let count = |key: &str| {
            usage
                .get(key)
                .and_then(Value::as_i64)
                .and_then(|v| i32::try_from(v).ok())
        };
        let usage = TokenUsage::builder()
            .input_tokens(count("inputTokens").unwrap_or(0))
            .output_tokens(count("outputTokens").unwrap_or(0))
            .total_tokens(count("totalTokens").unwrap_or(0))
            .set_cache_read_input_tokens(count("cacheReadInputTokens"))
            .set_cache_write_input_tokens(count("cacheWriteInputTokens"))
            .build()
            .unwrap();
        return ConverseStreamOutput::Metadata(
            ConverseStreamMetadataEvent::builder().usage(usage).build(),
        );
    }
    panic!("unrecognized bedrock event line: {line}");
}

fn fixture_events(jsonl: &str) -> Vec<ConverseStreamOutput> {
    jsonl
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| fixture_event(&serde_json::from_str(line).unwrap()))
        .collect()
}

/// `created_at` is the wall clock; everything else must be byte-stable.
fn zero_created_at(value: &mut Value) {
    match value {
        Value::Object(map) => {
            if map.contains_key("created_at") {
                map.insert("created_at".to_string(), json!(0));
            }
            map.values_mut().for_each(zero_created_at);
        }
        Value::Array(items) => items.iter_mut().for_each(zero_created_at),
        _ => {}
    }
}

fn run_events(mut state: ResponsesStreamState, events: &[ConverseStreamOutput]) -> Value {
    let mut out = Vec::new();
    for event in events {
        for ev in state.map_event(event) {
            out.push(serde_json::to_value(&ev).unwrap());
        }
    }
    for ev in state.finish() {
        out.push(serde_json::to_value(&ev).unwrap());
    }
    let mut out = Value::Array(out);
    zero_created_at(&mut out);
    out
}

/// A stream without web search is the stream it was before the loop existed:
/// the events recorded from the previous code (fixture
/// `responses_web_search/undeclared-expected.json`) are reproduced exactly,
/// through `new_with_tools` and through `new_step` with the default options.
#[test]
fn default_step_options_match_new_with_tools() {
    use crate::bedrock::responses_translate::build_responses_tools_with;
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../tests/golden/fixtures/responses_web_search/undeclared-requests.json"
    ))
    .unwrap();
    let expected: Value = serde_json::from_str(include_str!(
        "../../tests/golden/fixtures/responses_web_search/undeclared-expected.json"
    ))
    .unwrap();
    let streams = [
        (
            "stream-1",
            include_str!(
                "../../tests/golden/fixtures/responses_web_search/undeclared-stream-1.jsonl"
            ),
        ),
        (
            "stream-2",
            include_str!(
                "../../tests/golden/fixtures/responses_web_search/undeclared-stream-2.jsonl"
            ),
        ),
    ];
    let mut checked = 0;
    for (key, recorded) in expected["stream_events"].as_object().unwrap() {
        let (case_name, stream_name) = key.split_once('/').unwrap();
        let case = cases.iter().find(|c| c["name"] == case_name).unwrap();
        let req: ResponsesRequest = serde_json::from_value(case["request"].clone()).unwrap();
        let (_, registry) = build_responses_tools_with(&req, false, false).unwrap();
        let jsonl = streams.iter().find(|(n, _)| *n == stream_name).unwrap().1;
        let events = fixture_events(jsonl);
        let model = case["model"].as_str().unwrap().to_string();
        let old = ResponsesStreamState::new_with_tools(
            model.clone(),
            "resp_base".to_string(),
            req.clone(),
            Arc::from("req-base"),
            Instant::now(),
            registry.clone(),
        );
        assert_eq!(&run_events(old, &events), recorded, "{key}: new_with_tools");
        let stepped = ResponsesStreamState::new_step(
            model,
            "resp_base".to_string(),
            req,
            Arc::from("req-base"),
            Instant::now(),
            registry,
            StepOptions::default(),
        );
        assert_eq!(&run_events(stepped, &events), recorded, "{key}: new_step");
        checked += 1;
    }
    assert_eq!(checked, 3);
}

fn web_search_registry() -> ResponsesToolRegistry {
    use crate::bedrock::responses_translate::build_responses_tools_with;
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "tools": [
            { "type": "function", "name": "lookup_ticket", "parameters": { "type": "object" } },
            { "type": "custom", "name": "notes" }
        ]
    }))
    .unwrap();
    build_responses_tools_with(&req, false, true).unwrap().1
}

fn step_state(options: StepOptions) -> ResponsesStreamState {
    ResponsesStreamState::new_step(
        MODEL.to_string(),
        "resp_loop".to_string(),
        request(),
        Arc::from("req-test"),
        Instant::now(),
        web_search_registry(),
        options,
    )
}

fn step_options() -> StepOptions {
    StepOptions {
        ids: Some(StepItemIds::for_step("resp_loop", 2)),
        mark_envelopes: true,
        defer_tool_events: true,
        step_mode: true,
        seq: 40,
        next_output_index: 5,
        started: true,
        citations: None,
    }
}

const STEP_EVENTS: &str = r#"
{"messageStart":{"role":"assistant"}}
{"contentBlockDelta":{"contentBlockIndex":0,"reasoningText":"Need data."}}
{"contentBlockDelta":{"contentBlockIndex":0,"reasoningSignature":"sig-step"}}
{"contentBlockStop":{"contentBlockIndex":0}}
{"contentBlockDelta":{"contentBlockIndex":1,"text":"Checking."}}
{"contentBlockStop":{"contentBlockIndex":1}}
{"contentBlockStart":{"contentBlockIndex":2,"toolUse":{"toolUseId":"toolu_ws","name":"web_search"}}}
{"contentBlockDelta":{"contentBlockIndex":2,"toolUseInput":"{\"query\":"}}
{"contentBlockDelta":{"contentBlockIndex":2,"toolUseInput":"\"aws\"}"}}
{"contentBlockStop":{"contentBlockIndex":2}}
{"contentBlockStart":{"contentBlockIndex":3,"toolUse":{"toolUseId":"toolu_fn","name":"lookup_ticket"}}}
{"contentBlockDelta":{"contentBlockIndex":3,"toolUseInput":"{\"id\":\"T-1\"}"}}
{"contentBlockStop":{"contentBlockIndex":3}}
{"messageStop":{"stopReason":"tool_use"}}
{"metadata":{"usage":{"inputTokens":11,"outputTokens":7,"totalTokens":18}}}
"#;

fn map_all(
    state: &mut ResponsesStreamState,
    events: &[ConverseStreamOutput],
) -> Vec<ResponseStreamEvent> {
    events
        .iter()
        .flat_map(|event| state.map_event(event))
        .collect()
}

#[test]
fn step_mode_metadata_ends_step_without_completed() {
    let mut state = step_state(step_options());
    let events = map_all(&mut state, &fixture_events(STEP_EVENTS));
    assert!(state.step_complete());
    let types: Vec<&str> = events.iter().map(ResponseStreamEvent::event_type).collect();
    assert!(!types.contains(&"response.completed"));
    assert!(
        !types.contains(&"response.created"),
        "started steps do not restart"
    );
    assert!(!types.contains(&"response.in_progress"));
    let first_seq = serde_json::to_value(&events[0]).unwrap()["sequence_number"].clone();
    assert_eq!(first_seq, 40);

    let end = state.take_step();
    assert!(end.events.is_empty(), "messageStop closed every item");
    assert_eq!(end.stop_reason.as_deref(), Some("tool_use"));
    assert_eq!(end.usage.as_ref().unwrap()["outputTokens"], 7);
    assert!(end.tools_valid);
    assert_eq!(
        end.tools
            .iter()
            .map(|t| (t.call_id.as_str(), t.name.as_str()))
            .collect::<Vec<_>>(),
        vec![("toolu_ws", "web_search"), ("toolu_fn", "lookup_ticket")]
    );
    assert_eq!(end.tools[0].input(), json!({ "query": "aws" }));
    assert_eq!(end.seq, 40 + events.len() as u64);
    assert_eq!(
        end.next_output_index, 7,
        "reasoning and message took 5 and 6"
    );
    assert!(end.reasoning_tokens > 0);
    // A later event is inert once the step was taken.
    assert!(state.map_event(&ev_text("late", 9)).is_empty());
}

#[test]
fn defer_tool_events_emits_no_tool_events_while_streaming() {
    let mut state = step_state(step_options());
    let events = map_all(&mut state, &fixture_events(STEP_EVENTS));
    for ev in &events {
        let json = serde_json::to_value(ev).unwrap();
        assert_ne!(json["type"], "response.function_call_arguments.delta");
        if json["type"] == "response.output_item.added" {
            assert!(
                matches!(json["item"]["type"].as_str(), Some("reasoning" | "message")),
                "{json}"
            );
        }
    }
    let end = state.take_step();
    let mut accum = end.tools[1].clone();
    accum.output_index = 9;
    let mut seq = 100;
    let registry = web_search_registry();
    let tool = tool_events(&registry, &accum, true, &mut seq);
    let tool: Vec<Value> = tool
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .collect();
    assert_eq!(seq, 103);
    assert_eq!(tool[0]["type"], "response.output_item.added");
    assert_eq!(tool[0]["output_index"], 9);
    assert_eq!(tool[0]["item"]["arguments"], "{\"id\":\"T-1\"}");
    assert!(tool[0]["item"].get("status").is_none());
    assert_eq!(tool[1]["type"], "response.function_call_arguments.done");
    assert_eq!(tool[1]["name"], "lookup_ticket");
    assert_eq!(tool[2]["type"], "response.output_item.done");
    assert_eq!(tool[2]["item"]["status"], "completed");
    assert_eq!(tool[2]["item"]["id"], "fc_toolu_fn");
}

/// Without deferral the tool events are today's: added at block start with a
/// reserved index (shell-like and search tools excepted).
#[test]
fn web_search_call_is_never_announced_at_block_start() {
    let mut state = ResponsesStreamState::new_with_tools(
        MODEL.to_string(),
        RID.to_string(),
        request(),
        Arc::from("req-test"),
        Instant::now(),
        web_search_registry(),
    );
    let events = map_all(&mut state, &fixture_events(STEP_EVENTS));
    let added: Vec<Value> = events
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .filter(|e| e["type"] == "response.output_item.added")
        .collect();
    assert_eq!(
        added
            .iter()
            .map(|e| e["item"]["type"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["reasoning", "message", "function_call"]
    );
}

#[test]
fn step_ids_override_item_ids() {
    let mut state = step_state(step_options());
    let events = map_all(&mut state, &fixture_events(STEP_EVENTS));
    let ids: Vec<String> = events
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .filter_map(|e| {
            e.get("item_id")
                .or_else(|| e.pointer("/item/id"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .collect();
    assert!(!ids.is_empty());
    assert!(
        ids.iter().all(|id| id == "rs_loop_2" || id == "msg_loop_2"),
        "{ids:?}"
    );
    let _ = state.take_step();
}

#[test]
fn marked_envelopes_in_step_mode() {
    let mut state = step_state(step_options());
    let events = map_all(&mut state, &fixture_events(STEP_EVENTS));
    let _ = state.take_step();
    let reasoning = events
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .find(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "reasoning")
        .unwrap();
    let encrypted = reasoning["item"]["encrypted_content"].as_str().unwrap();
    let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(encrypted.trim_start_matches("bedrock-reasoning-v1:"))
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&payload).unwrap(),
        json!({
            "blocks": [{ "reasoningText": { "text": "Need data.", "signature": "sig-step" } }],
            "version": 1,
            "ws": 1
        })
    );

    let mut plain = step_state(StepOptions {
        mark_envelopes: false,
        ..step_options()
    });
    let events = map_all(&mut plain, &fixture_events(STEP_EVENTS));
    let _ = plain.take_step();
    let reasoning = events
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .find(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "reasoning")
        .unwrap();
    assert_eq!(
        reasoning["item"]["encrypted_content"].as_str(),
        crate::bedrock::responses_translate::encode_reasoning_envelope(&[json!({
            "reasoningContent": { "reasoningText": { "text": "Need data.", "signature": "sig-step" } }
        })])
        .as_deref()
    );
}

#[test]
fn message_close_emits_annotations_when_citations_given() {
    let mut sources = CitationSources::default();
    sources.insert("https://AWS.amazon.com/new/#top", Some("What's New"));
    let mut state = step_state(StepOptions {
        citations: Some(Arc::new(sources)),
        ..step_options()
    });
    let lines = r#"
{"messageStart":{"role":"assistant"}}
{"contentBlockDelta":{"contentBlockIndex":0,"text":"See [AWS news](https://aws.am"}}
{"contentBlockDelta":{"contentBlockIndex":0,"text":"azon.com/new/) and [other](https://example.com/x)."}}
{"contentBlockStop":{"contentBlockIndex":0}}
{"messageStop":{"stopReason":"end_turn"}}
{"metadata":{"usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2}}}
"#;
    let events: Vec<Value> = map_all(&mut state, &fixture_events(lines))
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .collect();
    let _ = state.take_step();
    let types: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    let added = types
        .iter()
        .position(|t| *t == "response.output_text.annotation.added")
        .expect("annotation event");
    let last_delta = types
        .iter()
        .rposition(|t| *t == "response.output_text.delta")
        .unwrap();
    let text_done = types
        .iter()
        .position(|t| *t == "response.output_text.done")
        .unwrap();
    assert!(last_delta < added && added < text_done, "{types:?}");
    assert_eq!(
        types
            .iter()
            .filter(|t| **t == "response.output_text.annotation.added")
            .count(),
        1
    );
    let annotation = json!({
        "type": "url_citation",
        "url": "https://aws.amazon.com/new/",
        "title": "What's New",
        "start_index": 4,
        "end_index": 43
    });
    let event = &events[added];
    assert_eq!(event["item_id"], "msg_loop_2");
    assert_eq!(event["content_index"], 0);
    assert_eq!(event["annotation_index"], 0);
    assert_eq!(event["annotation"], annotation);
    let part_done = events
        .iter()
        .find(|e| e["type"] == "response.content_part.done")
        .unwrap();
    assert_eq!(part_done["part"]["annotations"], json!([annotation]));
    let item_done = events
        .iter()
        .find(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "message")
        .unwrap();
    assert_eq!(
        item_done["item"]["content"][0]["annotations"],
        json!([annotation])
    );

    // Without citations (the default) the message has none and no event.
    let mut plain = step_state(step_options());
    let events: Vec<Value> = map_all(&mut plain, &fixture_events(lines))
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .collect();
    let _ = plain.take_step();
    assert!(events
        .iter()
        .all(|e| e["type"] != "response.output_text.annotation.added"));
}

// -- trailing text artifacts (DeepSeek V3.2's tool-call marker) ------------

/// DeepSeek V3.2's tool-call marker (U+FF5C FULLWIDTH VERTICAL LINE).
const DSML_MARKER: &str = "<\u{ff5c}DSML\u{ff5c}function_calls";

fn dsml() -> Vec<String> {
    vec![DSML_MARKER.to_string()]
}

/// A DeepSeek tool-call turn: optional reasoning on block 0, `text` deltas on
/// block 1 (closed by its `contentBlockStop` when `stop_text`), a
/// `web_search` call on block 2, `messageStop(tool_use)` and usage.
fn deepseek_tool_turn(
    reasoning: Option<&str>,
    text: &[&str],
    stop_text: bool,
) -> Vec<ConverseStreamOutput> {
    let mut events = vec![ev_message_start()];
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
    events.push(ev_metadata(10, 5, 15));
    events
}

fn deepseek_events(events: &[ConverseStreamOutput]) -> Vec<Value> {
    match run_events(state().with_text_artifacts(&dsml()), events) {
        Value::Array(events) => events,
        _ => unreachable!(),
    }
}

/// The concatenated `output_text.delta`s.
fn streamed_text(events: &[Value]) -> String {
    events
        .iter()
        .filter(|e| e["type"] == "response.output_text.delta")
        .map(|e| e["delta"].as_str().unwrap())
        .collect()
}

fn count_type(events: &[Value], kind: &str) -> usize {
    events.iter().filter(|e| e["type"] == kind).count()
}

/// Every place the finished message text appears: `output_text.done`,
/// `content_part.done`, the message `output_item.done` and the message items
/// of `response.completed`.
fn finished_texts(events: &[Value]) -> Vec<String> {
    let text = |v: &Value| v.as_str().unwrap().to_string();
    let mut out = Vec::new();
    for e in events {
        match e["type"].as_str().unwrap() {
            "response.output_text.done" => out.push(text(&e["text"])),
            "response.content_part.done" => out.push(text(&e["part"]["text"])),
            "response.output_item.done" if e["item"]["type"] == "message" => {
                out.push(text(&e["item"]["content"][0]["text"]));
            }
            "response.completed" => {
                for item in e["response"]["output"].as_array().unwrap() {
                    if item["type"] == "message" {
                        out.push(text(&item["content"][0]["text"]));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn completed_types(events: &[Value]) -> Vec<String> {
    let completed = events
        .iter()
        .find(|e| e["type"] == "response.completed")
        .expect("response.completed");
    completed["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["type"].as_str().unwrap().to_string())
        .collect()
}

fn assert_search_call_done(events: &[Value]) {
    let done = events
        .iter()
        .find(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "function_call")
        .expect("function_call done");
    assert_eq!(done["item"]["call_id"], "tooluse_1");
    assert_eq!(done["item"]["name"], "web_search");
    assert_eq!(done["item"]["arguments"], r#"{"query":"rust"}"#);
    assert!(!serde_json::to_string(events).unwrap().contains("DSML"));
}

#[test]
fn deepseek_marker_is_cut_from_the_streamed_message() {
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
            let events = deepseek_events(&deepseek_tool_turn(None, text, stop_text));
            let label = format!("{text:?} stop_text={stop_text}");
            assert_eq!(streamed_text(&events), "I'll search for that.", "{label}");
            // Every done event and the completed response carry exactly the
            // streamed deltas.
            assert_eq!(
                finished_texts(&events),
                vec!["I'll search for that."; 4],
                "{label}"
            );
            assert_eq!(completed_types(&events), vec!["message", "function_call"]);
            assert_search_call_done(&events);
        }
    }
}

#[test]
fn deepseek_marker_only_text_opens_no_message_item() {
    for stop_text in [true, false] {
        for reasoning in [None, Some("Need a search.")] {
            let text = ["\n\n", "<\u{ff5c}DSML", "\u{ff5c}function_calls"];
            let events = deepseek_events(&deepseek_tool_turn(reasoning, &text, stop_text));
            let label = format!("{reasoning:?} stop_text={stop_text}");
            assert_eq!(streamed_text(&events), "", "{label}");
            assert_eq!(
                count_type(&events, "response.content_part.added"),
                0,
                "{label}"
            );
            assert!(
                events.iter().all(|e| e["item"]["type"] != "message"),
                "{label}: no message item"
            );
            assert!(finished_texts(&events).is_empty(), "{label}");
            let expected = match reasoning {
                Some(_) => vec!["reasoning", "function_call"],
                None => vec!["function_call"],
            };
            assert_eq!(completed_types(&events), expected, "{label}");
            assert_search_call_done(&events);
        }
    }
}

#[test]
fn held_text_opens_the_message_item_only_once_released() {
    let mut st = state().with_text_artifacts(&dsml());
    let mut events = Vec::new();
    for event in [ev_message_start(), ev_text("\n\n", 0)] {
        events.extend(st.map_event(&event));
    }
    let events: Vec<Value> = events
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .collect();
    assert!(events.iter().all(|e| e["item"]["type"] != "message"));
    assert_eq!(count_type(&events, "response.output_text.delta"), 0);
    // The next text releases it: the item opens and the delta carries it.
    let released: Vec<Value> = st
        .map_event(&ev_text("Next.", 0))
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .collect();
    assert_eq!(count_type(&released, "response.output_item.added"), 1);
    assert_eq!(streamed_text(&released), "\n\nNext.");
    let _ = st.finish();

    // Whitespace that precedes no marker is streamed before the tool call,
    // whether the text block's stop or the tool start ends the block.
    for stop_text in [true, false] {
        let events = deepseek_events(&deepseek_tool_turn(
            None,
            &["Searching.", "\n\n"],
            stop_text,
        ));
        assert_eq!(streamed_text(&events), "Searching.\n\n");
        assert_eq!(finished_texts(&events), vec!["Searching.\n\n"; 4]);
        let last_delta = events
            .iter()
            .rposition(|e| e["type"] == "response.output_text.delta")
            .unwrap();
        let tool_added = events
            .iter()
            .position(|e| {
                e["type"] == "response.output_item.added" && e["item"]["type"] == "function_call"
            })
            .unwrap();
        assert!(last_delta < tool_added);
    }

    // A stream that ends without messageStop flushes the held tail.
    let events = deepseek_events(&[ev_message_start(), ev_text("Bye <\u{ff5c}DS", 0)]);
    assert_eq!(streamed_text(&events), "Bye <\u{ff5c}DS");
    assert_eq!(finished_texts(&events), vec!["Bye <\u{ff5c}DS"; 4]);
}

#[test]
fn text_artifacts_leave_other_response_streams_unchanged() {
    // The marker in the middle of a block stays.
    let events = deepseek_events(&[
        ev_message_start(),
        ev_text("Write <\u{ff5c}DSML\u{ff5c}function", 0),
        ev_text("_calls to call a tool.", 0),
        ev_block_stop(0),
        ev_message_stop(StopReason::EndTurn),
        ev_metadata(1, 1, 2),
    ]);
    let middle = format!("Write {DSML_MARKER} to call a tool.");
    assert_eq!(streamed_text(&events), middle);

    // Without artifacts the events are exactly those of a plain state.
    let mut turn = deepseek_tool_turn(
        Some("hmm"),
        &["", "I'll search.", " \n\n", DSML_MARKER],
        false,
    );
    turn.insert(1, ev_text("", 1));
    let plain = run_events(state(), &turn);
    for artifacts in [Vec::new(), vec![" ".to_string()]] {
        assert_eq!(
            run_events(state().with_text_artifacts(&artifacts), &turn),
            plain
        );
    }
    assert!(serde_json::to_string(&plain).unwrap().contains(DSML_MARKER));
}

#[test]
fn step_mode_cuts_the_marker_from_each_step_message() {
    let mut st = step_state(step_options()).with_text_artifacts(&dsml());
    let turn = deepseek_tool_turn(
        None,
        &["Checking.\n\n<\u{ff5c}DSML", "\u{ff5c}function_calls"],
        false,
    );
    let mut events: Vec<ResponseStreamEvent> = Vec::new();
    for event in &turn {
        events.extend(st.map_event(event));
    }
    assert!(st.step_complete());
    let end = st.take_step();
    events.extend(end.events);
    let events: Vec<Value> = events
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .collect();
    assert_eq!(streamed_text(&events), "Checking.");
    let done: Vec<&Value> = events
        .iter()
        .filter(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "message")
        .collect();
    assert_eq!(done.len(), 1);
    assert_eq!(done[0]["item"]["id"], "msg_loop_2");
    assert_eq!(done[0]["item"]["content"][0]["text"], "Checking.");
    assert_eq!(end.tools.len(), 1);
    assert_eq!(end.tools[0].name, "web_search");

    // A step whose text is only the marker leaves no message item, even when
    // the stream ends before the text block's stop.
    let mut st = step_state(step_options()).with_text_artifacts(&dsml());
    let mut events = Vec::new();
    for event in [
        ev_message_start(),
        ev_text("\n\n", 1),
        ev_text(DSML_MARKER, 1),
    ] {
        events.extend(st.map_event(&event));
    }
    events.extend(st.take_step().events);
    let events: Vec<Value> = events
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .collect();
    assert!(events.iter().all(|e| e["item"]["type"] != "message"));
}
