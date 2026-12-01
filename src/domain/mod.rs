//! Core domain trait abstractions.
//!
//! This module is the abstraction boundary between the OpenAI protocol surface
//! (`crate::openai`) and the Bedrock provider implementation (`crate::bedrock`).
//! It is the mechanism that keeps the gateway hardcode-free and extensible: the
//! HTTP layer depends only on these traits and the shared domain types, never on
//! any concrete AWS SDK type. Concrete Bedrock implementations live behind these
//! traits and are wired in later tasks.
//!
//! These traits mirror the legacy Python ABCs in
//! `.legacy-python/src/api/models/base.py` (`BaseChatModel`,
//! `BaseEmbeddingsModel`), generalized into the smaller, composable
//! responsibilities the Rust gateway needs: chat, embeddings, model
//! capabilities, region routing, and embedding body codec.
//!
//! DE-HARDCODING CONTRACT: no model IDs, AWS SDK types, or model-specific logic
//! appear here. `Capability`, `BudgetRatios`, `RouteOverride`,
//! `ReasoningPath`, and `ReasoningEffortMap` are re-exported from
//! `crate::config` rather than redefined.

use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use futures::stream::BoxStream;

use crate::error::AppError;
use crate::openai::responses_schema::{ResponseStreamEvent, ResponsesRequest, ResponsesResponse};
use crate::openai::schema::{
    ChatRequest, ChatResponse, ChatStreamResponse, EmbeddingsRequest, EmbeddingsResponse,
};

pub use crate::config::{
    BudgetRatios, Capability, ReasoningEffortMap, ReasoningPath, RouteOverride,
};

/// Which upstream backend serves a model's Responses-API requests.
///
/// Config-driven (never inferred from the model name): a model entry in
/// `config/models.toml` selects `Mantle` by declaring
/// `params.responses_backend = "mantle"`; every other value — and the absence
/// of the field — maps to `Converse`. `Converse` is the conceptual default so
/// every existing model keeps routing through the Bedrock Converse path
/// unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponsesBackend {
    /// The default Bedrock Converse / ConverseStream path.
    Converse,
    /// The Bedrock Mantle (OpenAI-compatible) upstream path.
    Mantle,
}

/// Which upstream backend serves a model's chat-completions requests.
///
/// The chat-surface analogue of [`ResponsesBackend`], kept as a SEPARATE,
/// independent field (never overloaded with `responses_backend`): a model may
/// be chat-only on mantle while remaining Converse on the Responses surface, or
/// vice versa. Config-driven (never inferred from the model name): a model entry
/// in `config/models.toml` selects `Mantle` by declaring
/// `params.chat_backend = "mantle"` selects native Chat passthrough, while
/// `"responses"` selects the Responses-to-Chat protocol adapter. Every other
/// value — and the absence of the field — maps to `Converse`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatBackend {
    /// The default Bedrock Converse / ConverseStream path.
    Converse,
    /// The Bedrock Mantle (OpenAI-compatible) upstream path.
    Mantle,
    /// Adapt the model's existing Responses API provider to Chat Completions.
    Responses,
}

/// Generate a gateway request id of the form `req-{nanos:x}-{counter:x}`.
///
/// Dependency-free (no `uuid`): a Unix-nanos timestamp combined with a
/// process-wide monotonic counter so two requests landing in the same
/// nanosecond still get distinct ids.
#[must_use]
pub fn gen_request_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("req-{nanos:x}-{seq:x}")
}

/// A provider-agnostic, normalized chat request.
///
/// This is the minimal intermediate the protocol layer produces before handing
/// work to a [`ChatProvider`]: the original OpenAI-shaped [`ChatRequest`] plus
/// the resolved foundation model id (after profile/alias resolution). It is
/// deliberately provider-agnostic — the Bedrock translation layer consumes a
/// `NormalizedChatRequest` and turns it into a Bedrock Converse payload, but
/// nothing here references Bedrock or the AWS SDK.
#[derive(Debug, Clone)]
pub struct NormalizedChatRequest {
    /// The original OpenAI-shaped request.
    pub request: ChatRequest,
    /// The resolved foundation model id (post profile/alias resolution).
    pub resolved_model: String,
    /// Gateway-assigned request id (client `x-request-id` or self-generated).
    /// Streaming providers stamp it onto the terminal completion log as an
    /// explicit event field (the JSON formatter drops span fields).
    pub request_id: Arc<str>,
    /// Handler-entry instant, used by streaming providers to compute the
    /// end-to-end `duration_ms` at stream completion.
    pub received_at: Instant,
    /// The verbatim request body bytes as received on the wire.
    ///
    /// Captured before deserialization so a raw-passthrough provider (the Mantle
    /// OpenAI-compatible upstream) can forward the client's exact JSON body
    /// unchanged. The Converse path ignores this field. NEVER logged.
    pub raw_body: bytes::Bytes,
}

/// A boxed, `'static` stream of streaming chat chunks.
///
/// `BoxStream` keeps [`ChatProvider`] object-safe while allowing each
/// implementation to return its own concrete stream type.
pub type ChatStream = BoxStream<'static, Result<ChatStreamResponse, AppError>>;

/// A boxed, `'static` stream of raw SSE body bytes for the chat surface.
///
/// The passthrough analogue of [`ChatStream`]: instead of typed
/// [`ChatStreamResponse`] chunks, each item is a verbatim chunk of the upstream
/// `text/event-stream` body, forwarded to the client unparsed. Used by a
/// raw-passthrough provider (Mantle) whose upstream already speaks the OpenAI
/// chat SSE wire format, where round-tripping through the typed
/// [`ChatStreamResponse`] would drop non-standard fields such as
/// `delta.reasoning` and per-chunk `obfuscation`.
pub type RawChatStream = BoxStream<'static, Result<bytes::Bytes, AppError>>;

/// A chat-completion provider.
///
/// Mirrors `BaseChatModel.chat` / `chat_stream`
/// (`.legacy-python/src/api/models/base.py:35-43`). Object-safe so the server
/// can hold a `Box<dyn ChatProvider>` chosen at runtime.
#[async_trait]
pub trait ChatProvider: Send + Sync {
    /// Handle a non-streaming chat completion request.
    async fn chat(&self, req: &NormalizedChatRequest) -> Result<ChatResponse, AppError>;

    /// Handle a streaming chat completion request, yielding SSE-ready chunks.
    async fn chat_stream(&self, req: &NormalizedChatRequest) -> Result<ChatStream, AppError>;

    /// Offer a raw-bytes SSE passthrough lane for a streaming request.
    ///
    /// Returns `Ok(Some(_))` only for a provider whose upstream already emits
    /// the OpenAI chat SSE wire format verbatim (Mantle): the handler then
    /// forwards those bytes unparsed. `Ok(None)` means the provider does not
    /// offer this lane; `Err(_)` preserves a pre-stream failure before headers
    /// are committed. The default keeps Converse providers on the typed
    /// [`Self::chat_stream`] path.
    async fn chat_raw_stream(
        &self,
        req: &NormalizedChatRequest,
    ) -> Result<Option<RawChatStream>, AppError> {
        let _ = req;
        Ok(None)
    }

    /// Offer a raw-bytes passthrough lane for a non-streaming request.
    ///
    /// Returns `Some` only for a provider whose upstream already emits the
    /// OpenAI `chat.completion` JSON verbatim (Mantle): the handler then forwards
    /// those bytes unparsed, with NO usage re-normalization. The default returns
    /// `None`, so every Converse-based provider keeps using the typed
    /// [`Self::chat`] path with no change.
    async fn chat_raw_nonstream(
        &self,
        req: &NormalizedChatRequest,
    ) -> Option<Result<bytes::Bytes, AppError>> {
        let _ = req;
        None
    }
}

/// The `X-Weniq-Web-Search` request header of a Responses request.
///
/// A client (Weniq's model broker) uses it to turn the gateway-executed web
/// search on or off for one request. It is a header rather than a body field
/// because the mantle lane forwards the body verbatim and the upstream rejects
/// unknown body fields. Only the Bedrock Responses provider reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WebSearchHeader {
    /// The request carries no such header.
    #[default]
    Absent,
    /// `on`: run web search for this request when the gateway can.
    On,
    /// `off`: do not run web search for this request.
    Off,
}

impl WebSearchHeader {
    /// The log form: `absent`, `on` or `off`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Absent => "absent",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

/// What the gateway does with web search for one `/responses` request that
/// sent the `X-Weniq-Web-Search` header, reported back in the response header
/// of the same name so the client can tell "the model chose not to search"
/// from "this gateway cannot search for this model".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebSearchStatus {
    /// The request declares the gateway's web search and its calls can run.
    On,
    /// The request sent `off`: no search runs.
    Off,
    /// The request sent `on`, but this gateway cannot run web search for this
    /// model (no backend, or the model lacks the `web_search` capability). The
    /// request is served without it.
    Unavailable,
    /// The request sent `on` and search could run, but the request continues a
    /// tool loop whose thinking predates the tool; it is served without search
    /// and search starts with the next user message.
    Deferred,
}

impl WebSearchStatus {
    /// The header value: `on`, `off`, `unavailable` or `deferred`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Unavailable => "unavailable",
            Self::Deferred => "deferred",
        }
    }
}

/// A provider-agnostic, normalized Responses-API request.
///
/// The Responses-API analogue of [`NormalizedChatRequest`]: the original
/// OpenAI-shaped [`ResponsesRequest`] plus the resolved foundation model id
/// (after profile/alias resolution). Provider-agnostic by design — it references
/// neither Bedrock nor the AWS SDK; concrete providers consume it and translate
/// to their backend payload.
#[derive(Debug, Clone)]
pub struct NormalizedResponsesRequest {
    /// The original OpenAI-shaped Responses request.
    pub request: ResponsesRequest,
    /// The resolved foundation model id (post profile/alias resolution).
    pub resolved_model: String,
    /// Gateway-assigned request id (client `x-request-id` or self-generated).
    /// Streaming providers stamp it onto the terminal completion log as an
    /// explicit event field (the JSON formatter drops span fields).
    pub request_id: Arc<str>,
    /// Handler-entry instant, used by streaming providers to compute the
    /// end-to-end `duration_ms` at stream completion.
    pub received_at: Instant,
    /// The verbatim request body bytes as received on the wire.
    ///
    /// Captured before deserialization so a raw-passthrough provider (the Mantle
    /// OpenAI-compatible upstream) can forward the client's exact JSON body
    /// unchanged. The Converse path ignores this field. NEVER logged.
    pub raw_body: bytes::Bytes,
    /// The request's `X-Weniq-Web-Search` header. The mantle lane ignores it.
    pub web_search: WebSearchHeader,
}

/// A boxed, `'static` stream of Responses-API streaming events.
///
/// The Responses-API analogue of [`ChatStream`]: `BoxStream` keeps
/// [`ResponsesProvider`] object-safe while letting each implementation return
/// its own concrete stream type.
pub type ResponsesStream = BoxStream<'static, Result<ResponseStreamEvent, AppError>>;

/// A boxed, `'static` stream of raw SSE body bytes for the Responses surface.
///
/// The passthrough analogue of [`ResponsesStream`]: instead of typed lifecycle
/// events, each item is a verbatim chunk of the upstream `text/event-stream`
/// body, forwarded to the client unparsed. Used by a raw-passthrough provider
/// (Mantle) whose upstream already speaks the OpenAI Responses SSE wire format,
/// where round-tripping through the typed [`ResponseStreamEvent`] would be lossy
/// (its `Other` catch-all flattens unknown fields into a `HashMap`).
pub type RawResponsesStream = BoxStream<'static, Result<bytes::Bytes, AppError>>;

/// A Responses-API provider.
///
/// Deliberately a SEPARATE surface from [`ChatProvider`] (not an overload):
/// the Responses API has its own request/response envelope and a typed
/// streaming-event lifecycle. Object-safe so the server can hold an
/// `Arc<dyn ResponsesProvider>` chosen at runtime.
#[async_trait]
pub trait ResponsesProvider: Send + Sync {
    /// Handle a non-streaming Responses-API request.
    async fn respond(
        &self,
        req: &NormalizedResponsesRequest,
    ) -> Result<ResponsesResponse, AppError>;

    /// Handle a streaming Responses-API request, yielding lifecycle events.
    async fn respond_stream(
        &self,
        req: &NormalizedResponsesRequest,
    ) -> Result<ResponsesStream, AppError>;

    /// Offer a raw-bytes SSE passthrough lane for this request.
    ///
    /// Returns `Ok(Some(_))` only for a provider whose upstream already emits
    /// the OpenAI Responses SSE wire format verbatim (Mantle): the handler then
    /// forwards those bytes unparsed. `Ok(None)` means the provider does not
    /// offer this lane; `Err(_)` preserves a pre-stream failure before headers
    /// are committed. The default keeps Converse providers on the typed
    /// [`Self::respond_stream`] path.
    async fn respond_raw_stream(
        &self,
        req: &NormalizedResponsesRequest,
    ) -> Result<Option<RawResponsesStream>, AppError> {
        let _ = req;
        Ok(None)
    }

    /// The web search status to report for `req` in the
    /// `X-Weniq-Web-Search` response header, or `None` to send no such header.
    ///
    /// Only a provider that runs the gateway's own web search answers `Some`,
    /// and only when the request sent the header. The default (`None`) keeps
    /// every other provider's responses unchanged.
    fn web_search_status(&self, req: &NormalizedResponsesRequest) -> Option<WebSearchStatus> {
        let _ = req;
        None
    }
}

/// An embeddings provider.
///
/// Mirrors `BaseEmbeddingsModel.embed`
/// (`.legacy-python/src/api/models/base.py:72-75`).
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Handle an embeddings request.
    async fn embed(&self, req: &EmbeddingsRequest) -> Result<EmbeddingsResponse, AppError>;
}

/// Read-only access to externalized model capability knowledge.
///
/// Implementations resolve queries against the loaded
/// [`crate::config::ModelCapabilityConfig`]; no model-specific logic lives in
/// this trait definition.
pub trait ModelCapabilities: Send + Sync {
    /// Does the resolved model declare the given capability?
    fn has(&self, model: &str, cap: Capability) -> bool;

    /// Resolve an incoming model id or inference profile to its underlying
    /// foundation model id.
    fn resolve_foundation(&self, model_or_profile: &str) -> String;

    /// The configured `[[alias]]` target for a client-facing model name, if
    /// any. Unlike [`Self::resolve_foundation`] this never consults the
    /// profile map, so the result is a callable id (an alias may target a
    /// cross-region profile) that a backend can send upstream unchanged.
    fn alias_target(&self, _model: &str) -> Option<String> {
        None
    }

    /// Budget-token ratios for reasoning effort levels, if configured.
    fn budget_ratios(&self, model: &str) -> Option<BudgetRatios>;

    /// Minimum thinking `budget_tokens` floor for the `budget_tokens` reasoning
    /// path, if configured. `None` means the model declares no explicit floor
    /// and the caller applies its own protocol default.
    fn min_budget_tokens(&self, model: &str) -> Option<u32>;

    /// The `max_tokens` to send when a request names none and the upstream
    /// requires one, if configured (falls back to the `default` entry).
    fn default_max_tokens(&self, _model: &str) -> Option<u32> {
        None
    }

    /// Maximum cacheable tokens for prompt caching, if configured.
    fn max_cache_tokens(&self, model: &str) -> Option<u32>;

    /// Minimum tokens required to enable prompt caching, if configured.
    fn cache_min_tokens(&self, model: &str) -> Option<u32>;

    /// Maximum number of prompt-cache checkpoints this model supports, if
    /// configured. `None` means the model declares no explicit ceiling.
    fn max_cache_checkpoints(&self, model: &str) -> Option<u32>;

    /// Beta headers to attach for this model.
    fn beta_headers(&self, model: &str) -> Vec<String>;

    /// The reasoning/extended-thinking strategy for this model.
    fn reasoning_path(&self, model: &str) -> ReasoningPath;

    /// The string this model takes for each reasoning effort, if configured
    /// (`params.reasoning_effort_map`). `None` sends every effort verbatim.
    fn reasoning_effort_map(&self, _model: &str) -> Option<ReasoningEffortMap> {
        None
    }

    /// Which upstream backend serves this model's Responses-API requests.
    /// Defaults to [`ResponsesBackend::Converse`] for every model that does not
    /// declare `params.responses_backend = "mantle"` in config.
    fn responses_backend(&self, model: &str) -> ResponsesBackend;

    /// Which upstream backend serves this model's chat-completions requests.
    /// Defaults to [`ChatBackend::Converse`] for every model that does not
    /// declare `params.chat_backend = "mantle"` in config.
    fn chat_backend(&self, model: &str) -> ChatBackend;

    /// The region allow-list for this model, if configured. `None` means no
    /// region gate (the model is served everywhere); a non-empty list is the
    /// set of regions in which the model is available.
    fn model_regions(&self, model: &str) -> Option<Vec<String>>;

    /// Literal strings this model leaves at the end of a text block, cut off
    /// by the Converse render paths (`params.trailing_text_artifacts`). Empty
    /// for every model that declares none, which renders unchanged.
    fn trailing_text_artifacts(&self, _model: &str) -> Vec<String> {
        Vec::new()
    }
}

/// Per-model region routing.
///
/// Implementations resolve against the loaded
/// [`crate::config::RegionRoutingConfig`]; `None` means "use the home region
/// and original model id unchanged".
pub trait RegionRouter: Send + Sync {
    /// Resolve a region/model override for the given incoming model id.
    fn route(&self, model: &str) -> Option<RouteOverride>;
}

/// Encode/decode of provider-specific embedding request/response bodies.
///
/// Keeps the wire encoding of an embeddings call (per embedding family) behind a
/// trait so the protocol layer stays free of provider serialization details.
pub trait EmbeddingBodyCodec: Send + Sync {
    /// Encode an OpenAI-shaped embeddings request into a provider request body.
    fn encode(&self, req: &EmbeddingsRequest) -> Result<serde_json::Value, AppError>;

    /// Decode a provider response body into raw embedding vectors.
    fn decode(&self, body: &[u8]) -> Result<Vec<Vec<f32>>, AppError>;
}

#[cfg(test)]
mod tests;
