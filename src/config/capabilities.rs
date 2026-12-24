//! Model-capability configuration schema + TOML loader.
//!
//! This module is the SCHEMA + LOADER for externalized model knowledge. It
//! replaces the Python `MODEL_CAPABILITIES` substring dict (see
//! `.legacy-python/src/api/models/bedrock.py` lines 147-157) and the scattered
//! per-model magic numbers (max_cache_tokens, budget ratios, reasoning paths)
//! with a single declarative `config/models.toml`.
//!
//! IMPORTANT — DE-HARDCODING CONTRACT:
//! This file defines ONLY the schema and a typed loader. It MUST NOT contain
//! any model IDs, capability flag values, or per-model magic numbers. ALL such
//! data lives in `config/models.toml`. Adding a new model is a TOML-only edit
//! and requires NO recompile.
//!
//! The matching / resolution ALGORITHM (substring vs exact, precedence, merge)
//! is intentionally NOT implemented here — that is a separate task. This module
//! exposes only simple typed access to the loaded registry.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A single model capability flag.
///
/// Mirrors the Python flag set documented at
/// `.legacy-python/src/api/models/bedrock.py` lines 141-146. Serialized in TOML
/// as snake_case strings (e.g. `temperature_topp_conflict`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    /// Drop `topP` when `temperature` is also present.
    TemperatureToppConflict,
    /// Append a user continuation prompt instead of an assistant prefill.
    NoAssistantPrefill,
    /// Only supports `thinking.type=adaptive` + summarized display +
    /// `output_config.effort` (rejects legacy `reasoning_config` budget_tokens
    /// with HTTP 400).
    AdaptiveThinking,
    /// Drop BOTH `temperature` and `topP` from `inferenceConfig` — this model
    /// deprecates or rejects all sampling parameters and returns HTTP 400 if
    /// any is sent (Claude Opus 4.7+, Sonnet 5, Haiku 5.5, Fable/Mythos 5, Grok
    /// 4, Kimi K3).
    /// Stronger than [`Capability::TemperatureToppConflict`], which only drops
    /// `topP` and only when `temperature` is also present.
    DropSamplingParams,
    /// Auto-inject the 1M-context beta header.
    #[serde(rename = "context_1m_beta")]
    Context1mBeta,
    /// Retired. Still accepted so an older registry keeps parsing, but read
    /// nowhere: the gateway sends every `response_format` / `text.format` to
    /// Bedrock as `outputConfig.textFormat`, and Bedrock decides per model
    /// whether it takes structured output.
    StructuredOutput,
    /// This model's Converse structured output follows the OpenAI `text.format`
    /// contract (OpenAI GPT models on Bedrock): a `json_schema` request with
    /// `strict: true` is forwarded as
    /// `additionalModelRequestFields.text.format.strict = true`. Only shapes the
    /// request.
    OpenaiTextFormat,
    /// This model supports a 1-hour prompt-cache `cachePoint.ttl`. When set, a
    /// per-request or configured `1h` cache TTL is honored; when a model lacks
    /// this flag, a requested `1h` TTL is silently downgraded to `5m` (which is
    /// always allowed for any caching-capable model). The gate is config-driven
    /// via this flag — never a model-name check in code.
    #[serde(rename = "cache_ttl_1h")]
    CacheTtl1h,
    /// This model takes client-executed tool search on the Responses surface:
    /// a request carrying `{"type":"tool_search","execution":"client"}` or
    /// `tool_search_call` / `tool_search_output` items is sent as an Anthropic
    /// Messages body over `InvokeModel` (searched tools declared with
    /// `defer_loading`, results as `tool_reference` blocks), because Converse
    /// has no field for either. Requests without tool search stay on Converse.
    ToolSearch,
    /// The gateway may run web search for this model on the Responses
    /// surface: on a request with `X-Weniq-Web-Search: on`, and with a
    /// configured `WEB_SEARCH_BACKEND`, it declares a `web_search` tool,
    /// executes the model's calls with the backend (Amazon Bedrock AgentCore
    /// Web Search) and continues the answer. The flag only gates running a
    /// search: a conversation that already declared the tool keeps declaring
    /// it, so its replayed thinking stays valid.
    WebSearch,
    /// This model does not call tools while it thinks. When a request declares
    /// a tool the model may call (Chat: non-empty `tools` with `tool_choice`
    /// other than `none`; Responses: a tool the gateway declares to Bedrock,
    /// with `tool_choice` other than `none`), the gateway sends no reasoning
    /// fields, so the model can call the tool. Requests without such a tool
    /// keep the requested effort.
    NoReasoningWithTools,
    /// This model accepts signed reasoning in a replayed assistant turn: a
    /// `reasoningText` block with its `signature`, and a `redactedContent`
    /// block. The gateway replays those blocks (Responses reasoning envelopes,
    /// Chat reasoning capsules) only to a model with this flag; other Converse
    /// models answer 400 to either field, so a conversation that moves to one
    /// of them from Claude drops the blocks and keeps the rest of the turn.
    SignedReasoningReplay,
    /// Bedrock refuses any forced tool choice for this model (Converse
    /// `toolChoice` `any` or `tool`, Messages `tool_choice` `any` or `tool`):
    /// "tool_choice: type \"tool\" and \"any\" are not supported for this
    /// model". The gateway sends `auto` instead when a request asks for
    /// `required` or a specific tool, so the request succeeds and the model
    /// still sees every declared tool.
    NoForcedToolChoice,
}

/// The strategy used to express reasoning/extended-thinking to Bedrock.
///
/// Mirrors the branches in
/// `.legacy-python/src/api/models/bedrock.py` lines 1168-1189.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningPath {
    /// `additionalModelRequestFields.thinking =
    /// {type: "adaptive", display: "summarized"}` + `output_config.effort`.
    AdaptiveThinking,
    /// `reasoning_config = {type: "enabled", budget_tokens: N}` where `N` is
    /// derived from `budget_ratios` (bedrock.py:1173-1177).
    BudgetTokens,
    /// DeepSeek v3 string form: `reasoning_config = "low"|"medium"|"high"`
    /// (bedrock.py:1178-1185).
    DeepseekString,
    /// OpenAI Responses form used by OpenAI GPT models on Bedrock Converse:
    /// `reasoning = {effort: "<effort>"}`, with the effort passed through
    /// verbatim (the upstream rejects values a model does not support).
    OpenaiEffort,
    /// Reasoning effort is ignored / unsupported (bedrock.py:1186-1189).
    None,
}

impl ReasoningPath {
    #[must_use]
    pub fn requires_signature_replay(self) -> bool {
        match self {
            Self::AdaptiveThinking => true,
            Self::BudgetTokens => true,
            Self::DeepseekString => false,
            // OpenAI reasoning comes back as opaque `redactedContent`; a tool
            // continuation that omits it is accepted upstream, so no capsule
            // round-trip is required.
            Self::OpenaiEffort => false,
            Self::None => false,
        }
    }
}

/// Budget-token ratios per reasoning effort level.
///
/// Defaults documented at `.legacy-python/src/api/models/bedrock.py`
/// lines 1679-1689: low = 30%, medium = 60%, high/xhigh/max = `max_tokens - 1`.
/// The `high` field uses a sentinel of `-1.0` to mean "max_tokens - 1" (the
/// algorithm in the resolution task interprets the sentinel); any non-negative
/// value is treated as a literal ratio.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BudgetRatios {
    /// Ratio of `max_tokens` for `low` effort (Python default 0.3).
    pub low: f32,
    /// Ratio of `max_tokens` for `medium` effort (Python default 0.6).
    pub medium: f32,
    /// Ratio for `high`/`xhigh`/`max` effort. Sentinel `-1.0` means
    /// `max_tokens - 1` (Python default behavior).
    pub high: f32,
}

/// The string a model takes for each OpenAI reasoning effort, written in TOML
/// as an inline table keyed by the effort name, e.g. `{ medium = "high" }`.
///
/// Used on every reasoning path that sends an effort string
/// (`adaptive_thinking`, `deepseek_string`, `openai_effort`); a level the table
/// leaves out is sent verbatim. The `budget_tokens` path sends a number and
/// ignores the table. Unknown keys fail the parse, so a misspelled effort name
/// cannot silently do nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReasoningEffortMap {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub none: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub medium: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xhigh: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<String>,
}

impl ReasoningEffortMap {
    /// The string mapped for the OpenAI effort named `effort` (`none` ..
    /// `max`), or `None` when the table leaves that level out.
    #[must_use]
    pub fn get(&self, effort: &str) -> Option<&str> {
        match effort {
            "none" => self.none.as_deref(),
            "minimal" => self.minimal.as_deref(),
            "low" => self.low.as_deref(),
            "medium" => self.medium.as_deref(),
            "high" => self.high.as_deref(),
            "xhigh" => self.xhigh.as_deref(),
            "max" => self.max.as_deref(),
            _ => None,
        }
    }
}

/// Per-model tunable parameters. All optional; `None` means "not specified for
/// this entry" and the resolution layer falls back to defaults.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelParams {
    /// Maximum cacheable tokens (e.g. Nova = 20000; bedrock.py:454,470).
    pub max_cache_tokens: Option<u32>,
    /// Minimum tokens required to enable prompt caching for this model
    /// (model-specific: 1024 or 4096).
    pub cache_min_tokens: Option<u32>,
    /// Maximum number of cache checkpoints supported (e.g. 4).
    pub max_cache_checkpoints: Option<u32>,
    /// Cache time-to-live, e.g. "5m" or "1h".
    pub cache_ttl: Option<String>,
    /// Beta headers to attach for this model.
    pub beta_headers: Option<Vec<String>>,
    /// Budget-token ratios for reasoning effort levels.
    pub budget_ratios: Option<BudgetRatios>,
    /// Minimum thinking `budget_tokens` floor for the `budget_tokens` reasoning
    /// path. The ratio-scaled budget is clamped UP to this value so a small
    /// `max_tokens` never produces a budget below the provider's hard minimum
    /// (Anthropic rejects `budget_tokens < 1024` with HTTP 400). Defaults to
    /// 1024 via the `default` entry when an entry does not override it.
    pub min_budget_tokens: Option<u32>,
    /// `max_tokens` sent when the request names no `max_output_tokens` and the
    /// upstream API requires one (the Anthropic Messages body on InvokeModel;
    /// Converse may omit it). Falls back to the `default` entry.
    pub default_max_tokens: Option<u32>,
    /// The reasoning strategy for this model.
    pub reasoning_path: Option<ReasoningPath>,
    /// The string this model takes for each reasoning effort, on the paths
    /// that send one. `None` sends every effort verbatim.
    pub reasoning_effort_map: Option<ReasoningEffortMap>,
    /// Which backend serves this model's `/responses` requests. `None` means the
    /// default Bedrock Converse path; a value such as `"mantle"` routes the model
    /// to the bedrock-mantle OpenAI-compatible upstream instead. This is a CONFIG
    /// DATA flag — the resolution layer reads it; no model-name branching in code.
    pub responses_backend: Option<String>,
    /// Which backend serves this model's `/chat/completions` requests. `None`
    /// means the default Bedrock Converse path; `"mantle"` routes to the native
    /// mantle Chat endpoint and `"responses"` adapts the model's configured
    /// Responses provider to Chat Completions. This remains independent from
    /// [`Self::responses_backend`] and contains configuration data only.
    pub chat_backend: Option<String>,
    /// Regions where this model is available. `None` means "no region gate"
    /// (available everywhere); a non-empty list restricts the model to those
    /// regions, enabling startup validation and per-request 400 on a mismatch.
    pub available_regions: Option<Vec<String>>,
    /// Literal strings this model leaves at the end of a text block (a
    /// fragment of its native tool-call markup) that the Converse render
    /// paths cut off, with the whitespace around them. `None` changes
    /// nothing. The rule lives in `crate::bedrock::text_artifacts`.
    pub trailing_text_artifacts: Option<Vec<String>>,
}

/// A single declarative model entry from `config/models.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    /// Model-id substring (or exact id) matched against the lowercased resolved
    /// foundation model id (Python semantics: bedrock.py:140, 170-172).
    #[serde(rename = "match")]
    pub match_pattern: String,

    /// Capability flags enabled for this entry.
    #[serde(default)]
    pub capabilities: Vec<Capability>,

    /// Per-model tunable parameters.
    #[serde(default)]
    pub params: ModelParams,
}

impl ModelEntry {
    /// Convenience: does this entry declare the given capability?
    pub fn has_capability(&self, cap: Capability) -> bool {
        self.capabilities.contains(&cap)
    }
}

/// A single declarative model-id alias from `config/models.toml`.
///
/// Maps a client-facing model name (`from`) to a canonical resolved id (`to`).
/// The resolution layer consults aliases BEFORE the runtime profile map, so an
/// alias works without any seeded inference-profile catalog.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelAlias {
    /// Client-facing model name to rewrite.
    pub from: String,
    /// Canonical resolved foundation/profile id the alias maps to.
    pub to: String,
}

/// The top-level model-capability registry, deserialized from
/// `config/models.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCapabilityConfig {
    /// Global 1M-context beta header value
    /// (Python `CONTEXT_1M_BETA_HEADER`, bedrock.py:159).
    #[serde(default = "default_context_1m_beta_header")]
    pub context_1m_beta_header: String,

    /// The list of model entries (TOML `[[model]]` tables).
    #[serde(default, rename = "model")]
    pub models: Vec<ModelEntry>,

    /// The list of model-id aliases (TOML `[[alias]]` tables). Consulted before
    /// the runtime profile map during foundation resolution.
    #[serde(default, rename = "alias")]
    pub aliases: Vec<ModelAlias>,

    /// Optional registry-level allow-list of model-id substrings (TOML
    /// top-level `allowed_models = [...]`). Applied at catalog-build time to
    /// filter both `GET /models` and `GET /models/{id}`. Overridden by the
    /// `ALLOWED_MODELS` env var when that is set. Empty ⇒ allow all. This is a
    /// registry-level list, NOT a per-model `Capability` flag.
    #[serde(default)]
    pub allowed_models: Vec<String>,
}

/// Default for `context_1m_beta_header` when omitted from TOML.
/// The literal default value is documented in `config/models.toml`; this is the
/// schema-level fallback required by serde.
fn default_context_1m_beta_header() -> String {
    "context-1m-2025-08-07".to_string()
}

impl Default for ModelCapabilityConfig {
    fn default() -> Self {
        Self {
            context_1m_beta_header: default_context_1m_beta_header(),
            models: Vec::new(),
            aliases: Vec::new(),
            allowed_models: Vec::new(),
        }
    }
}

/// The model-capability TOML embedded into the binary at compile time.
///
/// `include_str!` resolves relative to THIS source file (`src/config/`), so
/// `../../config/models.toml` reaches the repo-root `config/models.toml`. This
/// guarantees the single binary ships with a non-empty default registry even
/// when no external `config/` directory is present at runtime — the root cause
/// fix for "binary copied elsewhere silently degrades every capability".
const EMBEDDED_MODELS_TOML: &str = include_str!("../../config/models.toml");

impl ModelCapabilityConfig {
    /// Load and parse a model-capability config from a TOML file path.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read model config file: {}", path.display()))?;
        Self::from_toml_str(&raw)
            .with_context(|| format!("failed to parse model config file: {}", path.display()))
    }

    /// Parse the compile-time-embedded model config.
    ///
    /// The embedded string is the repo's authored `config/models.toml`, so it is
    /// known-valid at build time. A parse failure here means the committed TOML
    /// is malformed — a build/release defect, not a runtime condition — hence the
    /// `expect`. This runs only at startup initialization, never on a request
    /// path.
    pub fn load_embedded() -> Self {
        Self::from_toml_str(EMBEDDED_MODELS_TOML)
            .expect("embedded config/models.toml must be valid")
    }

    /// Load with the external-over-embedded fallback strategy.
    ///
    /// Priority: a valid external file wins; otherwise the compile-time-embedded
    /// default is used. This NEVER degrades to an empty [`Self::default`] (which
    /// would disable every model capability) — that was the prior design flaw.
    ///
    /// - `Some(path)` that exists and parses → external (INFO log, with path).
    /// - `Some(path)` missing → embedded default (DEBUG log).
    /// - `Some(path)` present but invalid → embedded default (WARN log + error).
    /// - `None` → embedded default directly.
    pub fn load_with_fallback(external_path: Option<&Path>) -> Self {
        let Some(path) = external_path else {
            return Self::load_embedded();
        };
        if !path.exists() {
            tracing::debug!(
                path = %path.display(),
                "model-capability config file absent; using embedded default"
            );
            return Self::load_embedded();
        }
        match Self::load(path) {
            Ok(cfg) => {
                tracing::info!(
                    path = %path.display(),
                    "loaded external model-capability config"
                );
                cfg
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    path = %path.display(),
                    "external model-capability config invalid; using embedded default"
                );
                Self::load_embedded()
            }
        }
    }

    /// Parse a model-capability config from a TOML string.
    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let parsed: Self = toml::from_str(raw).context("invalid TOML for model capabilities")?;
        Ok(parsed)
    }

    /// Simple typed access: find the first entry whose `match` pattern equals
    /// the given key exactly. (This is exact-key lookup only — substring
    /// resolution is a separate task.)
    pub fn entry_for_match(&self, match_pattern: &str) -> Option<&ModelEntry> {
        self.models
            .iter()
            .find(|e| e.match_pattern == match_pattern)
    }

    /// The client-facing alias names whose canonical id is served by the mantle
    /// backend.
    ///
    /// For each `[[alias]]`, resolve its `to` (canonical id) against the model
    /// entries: if any entry whose `match` is a substring of the canonical id is
    /// served by a mantle backend on EITHER surface (`responses_backend` OR
    /// `chat_backend` == `"mantle"`), surface the alias `from`. These mantle
    /// models are absent from the Bedrock control-plane catalog, so the `/models`
    /// listing injects these bare alias names. Derived purely from config — no
    /// model-name string literals.
    pub fn mantle_alias_names(&self) -> Vec<String> {
        const MANTLE_BACKEND: &str = "mantle";
        self.aliases
            .iter()
            .filter(|alias| {
                self.models.iter().any(|entry| {
                    alias.to.contains(&entry.match_pattern)
                        && (entry.params.responses_backend.as_deref() == Some(MANTLE_BACKEND)
                            || entry.params.chat_backend.as_deref() == Some(MANTLE_BACKEND))
                })
            })
            .map(|alias| alias.from.clone())
            .collect()
    }
}

#[cfg(test)]
#[path = "capabilities_tests.rs"]
mod tests;
