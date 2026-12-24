use super::*;
use std::collections::HashSet;

/// Path to the project's authored model config, relative to the crate root.
const MODELS_TOML: &str = "config/models.toml";

fn load_project_config() -> ModelCapabilityConfig {
    ModelCapabilityConfig::load(MODELS_TOML).expect("config/models.toml must load and parse")
}

#[test]
fn test_loads_project_models_toml() {
    let cfg = load_project_config();
    assert!(
        !cfg.models.is_empty(),
        "expected at least one [[model]] entry in {}",
        MODELS_TOML
    );
    // Global header is present (either authored or defaulted).
    assert!(!cfg.context_1m_beta_header.is_empty());
}

#[test]
fn test_context_1m_beta_header_value() {
    let cfg = load_project_config();
    assert_eq!(cfg.context_1m_beta_header, "context-1m-2025-08-07");
}

#[test]
fn test_opus_4_8_capabilities() {
    // Opus 4.7+ deprecate all sampling params (drop_sampling_params) on top
    // of the adaptive-thinking + no-prefill flags. The AWS prompt-caching table
    // also lists a 1-hour TTL for `anthropic.claude-opus-4-8`.
    let cfg = load_project_config();
    let entry = cfg
        .entry_for_match("claude-opus-4-8")
        .expect("claude-opus-4-8 entry must exist");
    let caps: HashSet<Capability> = entry.capabilities.iter().copied().collect();
    let expected: HashSet<Capability> = [
        Capability::NoAssistantPrefill,
        Capability::AdaptiveThinking,
        Capability::DropSamplingParams,
        Capability::CacheTtl1h,
        Capability::ToolSearch,
    ]
    .into_iter()
    .collect();
    assert_eq!(caps, expected);
    assert_eq!(entry.params.cache_min_tokens, Some(1024));
}

#[test]
fn test_haiku_5_5_capabilities() {
    // Live 2026-10-10: temperature and top_p are deprecated, assistant prefill
    // is refused, thinking takes only the adaptive form. AWS prompt-caching
    // table: 512 tokens per checkpoint, 5m and 1h TTL.
    let cfg = load_project_config();
    let entry = cfg
        .entry_for_match("claude-haiku-5-5")
        .expect("claude-haiku-5-5 entry must exist");
    let caps: HashSet<Capability> = entry.capabilities.iter().copied().collect();
    let expected: HashSet<Capability> = [
        Capability::NoAssistantPrefill,
        Capability::AdaptiveThinking,
        Capability::DropSamplingParams,
        Capability::CacheTtl1h,
        Capability::ToolSearch,
    ]
    .into_iter()
    .collect();
    assert_eq!(caps, expected);
    assert_eq!(entry.params.cache_min_tokens, Some(512));
    assert_eq!(
        entry.params.reasoning_path,
        Some(ReasoningPath::AdaptiveThinking)
    );
}

#[test]
fn no_registry_entry_declares_the_retired_structured_output_flag() {
    // `structured_output` still parses, so an older registry keeps loading, but
    // it gates nothing: the gateway forwards every response_format and
    // text.format and Bedrock decides per model. Declaring it would suggest
    // otherwise.
    let cfg = load_project_config();
    for entry in &cfg.models {
        assert!(
            !entry.has_capability(Capability::StructuredOutput),
            "{} still declares structured_output",
            entry.match_pattern
        );
    }
}

#[test]
fn test_sonnet_4_5_capabilities() {
    // Parity with Python MODEL_CAPABILITIES (bedrock.py:148):
    // "claude-sonnet-4-5": {"temperature_topp_conflict"}. The 4.5-gen family
    // also declares cache_ttl_1h: 1h prompt-cache retention support.
    let cfg = load_project_config();
    let entry = cfg
        .entry_for_match("claude-sonnet-4-5")
        .expect("claude-sonnet-4-5 entry must exist");
    let caps: HashSet<Capability> = entry.capabilities.iter().copied().collect();
    let expected: HashSet<Capability> = [
        Capability::TemperatureToppConflict,
        Capability::CacheTtl1h,
        Capability::ToolSearch,
    ]
    .into_iter()
    .collect();
    assert_eq!(caps, expected);
}

#[test]
fn web_search_capability_parses() {
    let cfg = ModelCapabilityConfig::from_toml_str(
        "[[model]]\nmatch = \"x.y\"\ncapabilities = [\"web_search\"]\n",
    )
    .expect("config with web_search must parse");
    let entry = cfg.entry_for_match("x.y").unwrap();
    assert!(entry.has_capability(Capability::WebSearch));
    assert!(!entry.has_capability(Capability::ToolSearch));
}

#[test]
fn web_search_flag_is_on_the_verified_entries_only() {
    // Flags are a union over every matching entry. A family pattern carries the
    // flag only where every catalog member passed the live web search survey of
    // 2026-12-01 (Claude, Qwen3, Grok 4, GLM, Kimi K3, DeepSeek V3); elsewhere
    // the flag sits on the passing models alone, so Nova 1, GPT-6 Luna,
    // Magistral, Voxtral, Pixtral, Nemotron Super 3 and Nano 9B, and MiniMax
    // M2 / M2.5 stay off.
    let cfg = load_project_config();
    let mut flagged: Vec<&str> = cfg
        .models
        .iter()
        .filter(|e| e.has_capability(Capability::WebSearch))
        .map(|e| e.match_pattern.as_str())
        .collect();
    flagged.sort_unstable();
    assert_eq!(
        flagged,
        vec![
            "amazon.nova-2-lite",
            "anthropic.claude",
            "claude-opus-5-5",
            "claude-opus-5-6",
            "claude-sonnet-5-5",
            "claude-sonnet-5-6",
            "deepseek.v3",
            "minimax.minimax-m2.1",
            "mistral.devstral-2",
            "mistral.ministral-3",
            "mistral.mistral-large-3",
            "moonshotai.kimi-k3",
            "nvidia.nemotron-nano-12b",
            "nvidia.nemotron-nano-3-30b",
            "openai.gpt-6-astra",
            "openai.gpt-6-sol",
            "openai.gpt-6.1-sol",
            "openai.gpt-6.1-terra",
            "openai.gpt-6.2-astra",
            "openai.gpt-6.2-sol",
            "openai.gpt-6.3-astra",
            "qwen.qwen3",
            "xai.grok-4",
            "zai.glm",
        ]
    );
}

#[test]
fn web_search_only_entries_carry_no_params_and_sit_last() {
    // An entry that exists only to add the web_search flag (no params) must not
    // change any model's params: params come from the FIRST substring match, so
    // it sits after every entry that has params.
    let cfg = load_project_config();
    let flag_only: Vec<usize> = cfg
        .models
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            e.capabilities == vec![Capability::WebSearch] && e.params == ModelParams::default()
        })
        .map(|(i, _)| i)
        .collect();
    assert!(!flag_only.is_empty());
    let last_with_params = cfg
        .models
        .iter()
        .rposition(|e| e.params != ModelParams::default())
        .expect("entries with params exist");
    for i in flag_only {
        assert!(
            i > last_with_params,
            "{} sits before an entry with params",
            cfg.models[i].match_pattern
        );
    }
}

#[test]
fn cache_ttl_1h_capability_parses() {
    let cfg = ModelCapabilityConfig::from_toml_str(
        "[[model]]\nmatch = \"x.y\"\ncapabilities = [\"cache_ttl_1h\"]\n",
    )
    .expect("config with cache_ttl_1h must parse");
    let entry = cfg.entry_for_match("x.y").unwrap();
    assert!(entry.has_capability(Capability::CacheTtl1h));
}

#[test]
fn test_sonnet_4_6_has_context_1m_beta() {
    // bedrock.py:149: {"temperature_topp_conflict", "context_1m_beta"}
    let cfg = load_project_config();
    let entry = cfg
        .entry_for_match("claude-sonnet-4-6")
        .expect("claude-sonnet-4-6 entry must exist");
    assert!(entry.has_capability(Capability::TemperatureToppConflict));
    assert!(entry.has_capability(Capability::Context1mBeta));
}

#[test]
fn test_sonnet_5_capabilities_and_reasoning_path() {
    let cfg = load_project_config();
    let entry = cfg
        .entry_for_match("claude-sonnet-5")
        .expect("claude-sonnet-5 entry must exist");
    let caps: HashSet<Capability> = entry.capabilities.iter().copied().collect();
    // Live: Sonnet 5 rejects assistant prefill and any outputConfig.
    let expected: HashSet<Capability> = [
        Capability::NoAssistantPrefill,
        Capability::AdaptiveThinking,
        Capability::DropSamplingParams,
        Capability::CacheTtl1h,
        Capability::ToolSearch,
    ]
    .into_iter()
    .collect();

    assert_eq!(caps, expected);
    assert_eq!(
        entry.params.reasoning_path,
        Some(ReasoningPath::AdaptiveThinking)
    );
    assert_eq!(entry.params.cache_min_tokens, Some(1024));
}

#[test]
fn test_fable_5_1_capabilities_and_cache_floor() {
    // AWS model card (Claude Fable 5.1): adaptive thinking is always on and
    // cannot be disabled, all sampling params must be unset, prompt caching has
    // a 512-token minimum per checkpoint and supports both 5m and 1h TTL.
    let cfg = load_project_config();
    let entry = cfg
        .entry_for_match("claude-fable-5-1")
        .expect("claude-fable-5-1 entry must exist");
    let caps: HashSet<Capability> = entry.capabilities.iter().copied().collect();
    let expected: HashSet<Capability> = [
        Capability::NoAssistantPrefill,
        Capability::AdaptiveThinking,
        Capability::DropSamplingParams,
        Capability::CacheTtl1h,
        Capability::ToolSearch,
        Capability::NoForcedToolChoice,
    ]
    .into_iter()
    .collect();

    assert_eq!(caps, expected);
    assert_eq!(
        entry.params.reasoning_path,
        Some(ReasoningPath::AdaptiveThinking)
    );
    assert_eq!(entry.params.cache_min_tokens, Some(512));
}

#[test]
fn test_fable_5_1_declared_before_fable_5() {
    // Resolution is FIRST-MATCH SUBSTRING over declaration order, and
    // "claude-fable-5" is a substring of "claude-fable-5-1". Declaring the 5
    // entry first would shadow 5.1 entirely. This locks the ordering contract so
    // a future reshuffle of config/models.toml cannot silently regress it.
    let cfg = load_project_config();
    let position = |pattern: &str| {
        cfg.models
            .iter()
            .position(|e| e.match_pattern == pattern)
            .unwrap_or_else(|| panic!("{pattern} entry must exist"))
    };
    assert!(
        position("claude-fable-5-1") < position("claude-fable-5"),
        "claude-fable-5-1 must be declared before claude-fable-5"
    );
}

#[test]
fn test_mythos_5_1_declared_before_mythos_5() {
    // Same first-match-substring hazard as the Fable pair: "claude-mythos-5" is
    // a substring of "claude-mythos-5-1", so declaring 5 first would hand 5.1
    // the wrong [model.params]. Locks the ordering against a future reshuffle.
    let cfg = load_project_config();
    let position = |pattern: &str| {
        cfg.models
            .iter()
            .position(|e| e.match_pattern == pattern)
            .unwrap_or_else(|| panic!("{pattern} entry must exist"))
    };
    assert!(
        position("claude-mythos-5-1") < position("claude-mythos-5"),
        "claude-mythos-5-1 must be declared before claude-mythos-5"
    );
}

#[test]
fn test_nova_max_cache_tokens() {
    // bedrock.py:454,470: Nova models have a 20,000 token caching limit.
    let cfg = load_project_config();
    let entry = cfg
        .entry_for_match("amazon.nova")
        .expect("amazon.nova entry must exist");
    assert_eq!(entry.params.max_cache_tokens, Some(20_000));
}

#[test]
fn test_default_budget_ratios_present() {
    // bedrock.py:1679-1689: low=0.3, medium=0.6, high=max_tokens-1 (sentinel -1).
    let cfg = load_project_config();
    let entry = cfg
        .entry_for_match("default")
        .expect("default entry must exist for budget_ratios");
    let ratios = entry
        .params
        .budget_ratios
        .expect("default entry must define budget_ratios");
    assert_eq!(ratios.low, 0.3);
    assert_eq!(ratios.medium, 0.6);
    assert_eq!(ratios.high, -1.0);
}

#[test]
fn test_reasoning_path_hints() {
    let cfg = load_project_config();

    // claude + adaptive_thinking → AdaptiveThinking (bedrock.py:1168-1172)
    let opus = cfg.entry_for_match("claude-opus-4-8").unwrap();
    assert_eq!(
        opus.params.reasoning_path,
        Some(ReasoningPath::AdaptiveThinking)
    );

    // claude non-adaptive → BudgetTokens (bedrock.py:1173-1177)
    let sonnet = cfg.entry_for_match("claude-sonnet-4-5").unwrap();
    assert_eq!(
        sonnet.params.reasoning_path,
        Some(ReasoningPath::BudgetTokens)
    );

    // deepseek.v3 → DeepseekString (bedrock.py:1178-1185)
    let deepseek = cfg.entry_for_match("deepseek.v3").unwrap();
    assert_eq!(
        deepseek.params.reasoning_path,
        Some(ReasoningPath::DeepseekString)
    );
}

#[test]
fn reasoning_path_signature_replay_requirements() {
    assert!(ReasoningPath::AdaptiveThinking.requires_signature_replay());
    assert!(ReasoningPath::BudgetTokens.requires_signature_replay());
    assert!(!ReasoningPath::DeepseekString.requires_signature_replay());
    assert!(!ReasoningPath::None.requires_signature_replay());
}

#[test]
fn test_extension_requires_toml_only() {
    // Proves a NEW model can be added by editing TOML alone — no code change,
    // no recompile of the schema. We append a [[model]] table to a copy of
    // the authored config and assert it resolves.
    let base = std::fs::read_to_string(MODELS_TOML).unwrap();
    let extended = format!(
            "{base}\n\n[[model]]\nmatch = \"vendor.future-model-99\"\ncapabilities = [\"adaptive_thinking\", \"context_1m_beta\"]\n\n[model.params]\nmax_cache_tokens = 12345\nreasoning_path = \"adaptive_thinking\"\n"
        );
    let cfg = ModelCapabilityConfig::from_toml_str(&extended).expect("extended config must parse");
    let entry = cfg
        .entry_for_match("vendor.future-model-99")
        .expect("newly added entry must resolve");
    assert!(entry.has_capability(Capability::AdaptiveThinking));
    assert!(entry.has_capability(Capability::Context1mBeta));
    assert_eq!(entry.params.max_cache_tokens, Some(12345));
    assert_eq!(
        entry.params.reasoning_path,
        Some(ReasoningPath::AdaptiveThinking)
    );
}

#[test]
fn test_from_toml_str_minimal() {
    // Schema-level: a minimal entry with only `match` parses (capabilities
    // and params default to empty).
    let cfg = ModelCapabilityConfig::from_toml_str("[[model]]\nmatch = \"x.y\"\n").unwrap();
    let entry = cfg.entry_for_match("x.y").unwrap();
    assert!(entry.capabilities.is_empty());
    assert_eq!(entry.params, ModelParams::default());
    // Header defaults when omitted.
    assert_eq!(cfg.context_1m_beta_header, "context-1m-2025-08-07");
}

#[test]
fn structured_output_capability_parses() {
    let cfg = ModelCapabilityConfig::from_toml_str(
        "[[model]]\nmatch = \"x.y\"\ncapabilities = [\"structured_output\"]\n",
    )
    .expect("config with structured_output must parse");
    let entry = cfg.entry_for_match("x.y").unwrap();
    assert!(entry.has_capability(Capability::StructuredOutput));
}

#[test]
fn test_load_missing_file_errors() {
    let err = ModelCapabilityConfig::load("config/__does_not_exist__.toml");
    assert!(err.is_err());
}

#[test]
fn test_load_embedded_is_non_empty_and_has_claude() {
    let cfg = ModelCapabilityConfig::load_embedded();
    assert!(
        !cfg.models.is_empty(),
        "embedded models.toml must be non-empty"
    );
    assert!(
        cfg.models
            .iter()
            .any(|m| m.match_pattern.contains("claude")),
        "embedded registry must include a Claude entry"
    );
    assert!(
        cfg.entry_for_match("default").is_some(),
        "embedded registry must include the family-fallback default entry"
    );
}

#[test]
fn test_load_with_fallback_none_returns_embedded() {
    let cfg = ModelCapabilityConfig::load_with_fallback(None);
    assert!(!cfg.models.is_empty());
    assert_eq!(cfg, ModelCapabilityConfig::load_embedded());
}

#[test]
fn test_load_with_fallback_missing_path_returns_embedded() {
    let missing = Path::new("config/__does_not_exist__.toml");
    let cfg = ModelCapabilityConfig::load_with_fallback(Some(missing));
    assert!(!cfg.models.is_empty());
}

#[test]
fn test_load_with_fallback_external_file_wins() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!("bgw_models_test_{}.toml", std::process::id()));
    std::fs::write(
        &path,
        "[[model]]\nmatch = \"external.only-model\"\ncapabilities = [\"adaptive_thinking\"]\n",
    )
    .unwrap();
    let cfg = ModelCapabilityConfig::load_with_fallback(Some(&path));
    std::fs::remove_file(&path).ok();
    let entry = cfg
        .entry_for_match("external.only-model")
        .expect("external file content must be loaded");
    assert!(entry.has_capability(Capability::AdaptiveThinking));
}

#[test]
fn test_load_with_fallback_invalid_external_returns_embedded() {
    // External file present but malformed (`match` must be a string) ⇒ the
    // loader logs a WARN and falls back to the embedded default, never to an
    // empty registry that would silently disable every capability.
    let dir = std::env::temp_dir();
    let path = dir.join(format!("bgw_models_invalid_{}.toml", std::process::id()));
    std::fs::write(&path, "[[model]]\nmatch = 123\n").unwrap();
    let cfg = ModelCapabilityConfig::load_with_fallback(Some(&path));
    std::fs::remove_file(&path).ok();
    assert!(
        !cfg.models.is_empty(),
        "must fall back to non-empty embedded"
    );
    assert_eq!(cfg, ModelCapabilityConfig::load_embedded());
}

#[test]
fn test_aliases_and_responses_backend_and_regions_parse() {
    let raw = "[[alias]]\nfrom = \"gpt-5.5\"\nto = \"openai.gpt-5.5\"\n\n[[alias]]\nfrom = \"gpt-5.4\"\nto = \"openai.gpt-5.4\"\n\n[[model]]\nmatch = \"openai.gpt-5.5\"\n[model.params]\nresponses_backend = \"mantle\"\navailable_regions = [\"us-east-2\"]\n";
    let cfg = ModelCapabilityConfig::from_toml_str(raw).expect("config with aliases must parse");

    assert_eq!(cfg.aliases.len(), 2);
    assert_eq!(cfg.aliases[0].from, "gpt-5.5");
    assert_eq!(cfg.aliases[0].to, "openai.gpt-5.5");
    assert_eq!(cfg.aliases[1].from, "gpt-5.4");
    assert_eq!(cfg.aliases[1].to, "openai.gpt-5.4");

    let entry = cfg
        .entry_for_match("openai.gpt-5.5")
        .expect("gpt-5.5 model entry must resolve");
    assert_eq!(entry.params.responses_backend.as_deref(), Some("mantle"));
    assert_eq!(
        entry.params.available_regions.as_deref(),
        Some(["us-east-2".to_string()].as_slice())
    );
}

#[test]
fn test_mantle_alias_names_derived_from_config() {
    // Two gpt aliases whose `to` resolves to mantle model entries → both
    // bare alias names are surfaced. A non-mantle alias is NOT surfaced.
    let raw = "[[alias]]\nfrom = \"gpt-5.5\"\nto = \"openai.gpt-5.5\"\n\n[[alias]]\nfrom = \"gpt-5.4\"\nto = \"openai.gpt-5.4\"\n\n[[alias]]\nfrom = \"sonnet\"\nto = \"anthropic.claude-sonnet-4-5\"\n\n[[model]]\nmatch = \"openai.gpt-5.5\"\n[model.params]\nresponses_backend = \"mantle\"\n\n[[model]]\nmatch = \"openai.gpt-5.4\"\n[model.params]\nresponses_backend = \"mantle\"\n\n[[model]]\nmatch = \"anthropic.claude-sonnet-4-5\"\n";
    let cfg = ModelCapabilityConfig::from_toml_str(raw).expect("config must parse");

    let names: HashSet<String> = cfg.mantle_alias_names().into_iter().collect();
    let expected: HashSet<String> = ["gpt-5.4".to_string(), "gpt-5.5".to_string()]
        .into_iter()
        .collect();
    assert_eq!(names, expected);
}

#[test]
fn mantle_alias_names_includes_chat_only_model() {
    // A chat-only mantle model (chat_backend, NO responses_backend) surfaces its
    // bare alias name.
    let raw = "[[alias]]\nfrom = \"gpt-oss-120b\"\nto = \"openai.gpt-oss-120b\"\n\n[[model]]\nmatch = \"openai.gpt-oss-120b\"\n[model.params]\nchat_backend = \"mantle\"\n";
    let cfg = ModelCapabilityConfig::from_toml_str(raw).expect("config must parse");
    let names: HashSet<String> = cfg.mantle_alias_names().into_iter().collect();
    assert!(names.contains("gpt-oss-120b"));
}

#[test]
fn mantle_alias_names_still_includes_responses_models() {
    // Regression: a responses-backend mantle model is still surfaced.
    let raw = "[[alias]]\nfrom = \"gpt-5.5\"\nto = \"openai.gpt-5.5\"\n\n[[model]]\nmatch = \"openai.gpt-5.5\"\n[model.params]\nresponses_backend = \"mantle\"\n";
    let cfg = ModelCapabilityConfig::from_toml_str(raw).expect("config must parse");
    let names: HashSet<String> = cfg.mantle_alias_names().into_iter().collect();
    assert!(names.contains("gpt-5.5"));
}

#[test]
fn test_mantle_alias_names_empty_without_mantle_entries() {
    // Aliases that do not resolve to any mantle-backed entry surface nothing.
    let raw = "[[alias]]\nfrom = \"sonnet\"\nto = \"anthropic.claude-sonnet-4-5\"\n\n[[model]]\nmatch = \"anthropic.claude-sonnet-4-5\"\n";
    let cfg = ModelCapabilityConfig::from_toml_str(raw).expect("config must parse");
    assert!(cfg.mantle_alias_names().is_empty());
}

#[test]
fn test_gpt_5_6_trio_aliases_and_region_gate() {
    let cfg = load_project_config();
    for (alias, canonical, regions) in [
        (
            "gpt-5.6-sol",
            "openai.gpt-5.6-sol",
            &["us-east-1", "us-east-2"][..],
        ),
        (
            "gpt-5.6-terra",
            "openai.gpt-5.6-terra",
            &["us-east-1", "us-east-2", "us-west-2"][..],
        ),
        (
            "gpt-5.6-luna",
            "openai.gpt-5.6-luna",
            &["us-east-1", "us-east-2", "us-west-2"][..],
        ),
    ] {
        let resolved = cfg
            .aliases
            .iter()
            .find(|a| a.from == alias)
            .map(|a| a.to.as_str())
            .unwrap_or_else(|| panic!("{alias} alias must exist"));
        assert_eq!(resolved, canonical);
        let entry = cfg
            .entry_for_match(canonical)
            .unwrap_or_else(|| panic!("{canonical} model entry must resolve"));
        assert_eq!(entry.params.responses_backend.as_deref(), Some("mantle"));
        let available = entry
            .params
            .available_regions
            .as_deref()
            .expect("available_regions must be set");
        let got: HashSet<&str> = available.iter().map(String::as_str).collect();
        let want: HashSet<&str> = regions.iter().copied().collect();
        assert_eq!(got, want);
        assert!(
            !got.contains("eu-west-1"),
            "region gate must reject an unlisted region"
        );
    }
}

#[test]
fn claude_5_5_entries_are_declared_before_their_5_parents() {
    // Params come from the FIRST substring match, and `claude-sonnet-5` /
    // `claude-opus-5` are substrings of the 5.5 ids.
    let cfg = load_project_config();
    let pos = |m: &str| {
        cfg.models
            .iter()
            .position(|e| e.match_pattern == m)
            .unwrap_or_else(|| panic!("{m} entry must exist"))
    };
    assert!(pos("claude-sonnet-5-5") < pos("claude-sonnet-5"));
    assert!(pos("claude-opus-5-5") < pos("claude-opus-5"));

    for m in ["claude-sonnet-5-5", "claude-opus-5-5"] {
        let entry = cfg.entry_for_match(m).unwrap();
        let caps: HashSet<Capability> = entry.capabilities.iter().copied().collect();
        let expected: HashSet<Capability> = [
            Capability::NoAssistantPrefill,
            Capability::AdaptiveThinking,
            Capability::DropSamplingParams,
            Capability::CacheTtl1h,
            Capability::ToolSearch,
            Capability::NoForcedToolChoice,
            Capability::WebSearch,
        ]
        .into_iter()
        .collect();
        assert_eq!(caps, expected, "{m}");
        assert_eq!(entry.params.cache_min_tokens, Some(512), "{m}");
        assert_eq!(
            entry.params.reasoning_path,
            Some(ReasoningPath::AdaptiveThinking),
            "{m}"
        );
    }
}

#[test]
fn claude_catch_all_grants_only_family_wide_flags() {
    // Flags are a union over every matching entry, so anything on the
    // catch-all reaches every Claude id, including ones AWS rejects a flag
    // for. The flags it carries must hold for all of them: signed and redacted
    // thinking is Claude's own format, and every Claude id in the us-east-2
    // catalog ran the gateway's web search loop (live 2026-12-01).
    let cfg = load_project_config();
    let entry = cfg.entry_for_match("anthropic.claude").unwrap();
    assert_eq!(
        entry.capabilities,
        vec![Capability::SignedReasoningReplay, Capability::WebSearch]
    );
    assert_eq!(entry.params.cache_min_tokens, Some(4096));
}

#[test]
fn signed_reasoning_replay_is_on_the_claude_catch_all_and_the_gpt_6_family_entry() {
    let cfg = load_project_config();
    let flagged: Vec<&str> = cfg
        .models
        .iter()
        .filter(|e| e.has_capability(Capability::SignedReasoningReplay))
        .map(|e| e.match_pattern.as_str())
        .collect();
    assert_eq!(flagged, vec!["anthropic.claude", "openai.gpt-6"]);

    // The family entry has no params and follows every specific GPT-6 entry
    // with params: params come from the FIRST substring match, so those keep
    // theirs. Flag-only GPT-6.2 entries (no params) may sit anywhere after it.
    let family = cfg.entry_for_match("openai.gpt-6").unwrap();
    assert_eq!(family.capabilities, vec![Capability::SignedReasoningReplay]);
    assert_eq!(family.params, ModelParams::default());
    let family_at = cfg
        .models
        .iter()
        .position(|e| e.match_pattern == "openai.gpt-6")
        .unwrap();
    let specific: Vec<(usize, &str)> = cfg
        .models
        .iter()
        .enumerate()
        .filter(|(at, e)| {
            *at != family_at
                && e.match_pattern.starts_with("openai.gpt-6")
                && e.params != ModelParams::default()
        })
        .map(|(at, e)| (at, e.match_pattern.as_str()))
        .collect();
    assert_eq!(specific.len(), 8, "{specific:?}");
    for (at, pattern) in specific {
        assert!(at < family_at, "{pattern} must precede openai.gpt-6");
    }
}

#[test]
fn gpt_6_family_entries_and_aliases() {
    let cfg = load_project_config();
    for (alias, canonical) in [
        ("gpt-6.1-sol", "openai.gpt-6.1-sol"),
        ("gpt-6-sol", "openai.gpt-6-sol"),
        ("gpt-6-luna", "openai.gpt-6-luna"),
        ("gpt-6-astra", "openai.gpt-6-astra"),
        ("gpt-6.3-astra", "openai.gpt-6.3-astra"),
        ("gpt-6.2-sol", "openai.gpt-6.2-sol"),
        ("gpt-6.2-astra", "openai.gpt-6.2-astra"),
    ] {
        let entry = cfg
            .entry_for_match(canonical)
            .unwrap_or_else(|| panic!("{canonical} entry must exist"));
        let caps: HashSet<Capability> = entry.capabilities.iter().copied().collect();
        let mut expected: HashSet<Capability> =
            [Capability::DropSamplingParams, Capability::OpenaiTextFormat]
                .into_iter()
                .collect();
        // Luna kept searching without answering in the 2026-12-01 survey.
        if canonical != "openai.gpt-6-luna" {
            expected.insert(Capability::WebSearch);
        }
        assert_eq!(caps, expected, "{canonical}");
        assert_eq!(
            entry.params.reasoning_path,
            Some(ReasoningPath::OpenaiEffort),
            "{canonical}"
        );
        // Converse on both surfaces: not on mantle in us-east-2.
        assert_eq!(entry.params.responses_backend, None, "{canonical}");
        assert_eq!(entry.params.chat_backend, None, "{canonical}");
        assert_eq!(entry.params.cache_min_tokens, None, "{canonical}");

        let target = cfg
            .aliases
            .iter()
            .find(|a| a.from == alias)
            .unwrap_or_else(|| panic!("{alias} alias must exist"));
        assert_eq!(target.to, format!("global.{canonical}"));
    }
    // Converse aliases are not mantle aliases.
    let mantle: HashSet<String> = cfg.mantle_alias_names().into_iter().collect();
    assert!(!mantle.contains("gpt-6.1-sol"));
}

#[test]
fn openai_text_format_and_openai_effort_parse() {
    let cfg = ModelCapabilityConfig::from_toml_str(
        "[[model]]\nmatch = \"x.y\"\ncapabilities = [\"openai_text_format\"]\n[model.params]\nreasoning_path = \"openai_effort\"\n",
    )
    .expect("config must parse");
    let entry = cfg.entry_for_match("x.y").unwrap();
    assert!(entry.has_capability(Capability::OpenaiTextFormat));
    assert_eq!(
        entry.params.reasoning_path,
        Some(ReasoningPath::OpenaiEffort)
    );
}

#[test]
fn tool_search_flag_matches_the_claude_compatibility_list() {
    // Claude tool-search page, Model compatibility (2026-11-13): Sonnet/Haiku/
    // Opus 4.5 and later, Fable/Mythos 5 and 5.1. Mythos Preview, the family
    // catch-all and every non-Claude entry stay on Converse.
    let cfg = load_project_config();
    let mut flagged: Vec<&str> = cfg
        .models
        .iter()
        .filter(|e| e.has_capability(Capability::ToolSearch))
        .map(|e| e.match_pattern.as_str())
        .collect();
    flagged.sort_unstable();
    assert_eq!(
        flagged,
        vec![
            "claude-fable-5",
            "claude-fable-5-1",
            "claude-fable-5-2",
            "claude-haiku-4-5",
            "claude-haiku-5-5",
            "claude-mythos-5",
            "claude-mythos-5-1",
            "claude-opus-4-5",
            "claude-opus-4-6",
            "claude-opus-4-7",
            "claude-opus-4-8",
            "claude-opus-5",
            "claude-opus-5-5",
            "claude-opus-5-6",
            "claude-sonnet-4-5",
            "claude-sonnet-4-6",
            "claude-sonnet-5",
            "claude-sonnet-5-5",
            "claude-sonnet-5-6",
        ]
    );
    let default = cfg.entry_for_match("default").expect("default entry");
    assert_eq!(default.params.default_max_tokens, Some(32000));
}

#[test]
fn claude_fable_5_2_and_gpt_6_1_terra_entries() {
    // Live 2026-11-13 (us-east-2). Fable 5.2 must precede `claude-fable-5`,
    // whose params would otherwise win by first substring match.
    let cfg = load_project_config();
    let pos = |m: &str| {
        cfg.models
            .iter()
            .position(|e| e.match_pattern == m)
            .unwrap_or_else(|| panic!("{m} entry must exist"))
    };
    assert!(pos("claude-fable-5-2") < pos("claude-fable-5"));
    let fable = cfg.entry_for_match("claude-fable-5-2").unwrap();
    let caps: HashSet<Capability> = fable.capabilities.iter().copied().collect();
    let expected: HashSet<Capability> = [
        Capability::NoAssistantPrefill,
        Capability::AdaptiveThinking,
        Capability::DropSamplingParams,
        Capability::CacheTtl1h,
        Capability::ToolSearch,
        Capability::NoForcedToolChoice,
    ]
    .into_iter()
    .collect();
    assert_eq!(caps, expected);
    assert_eq!(fable.params.cache_min_tokens, Some(512));
    assert_eq!(
        fable.params.reasoning_path,
        Some(ReasoningPath::AdaptiveThinking)
    );

    let terra = cfg.entry_for_match("openai.gpt-6.1-terra").unwrap();
    let caps: HashSet<Capability> = terra.capabilities.iter().copied().collect();
    let expected: HashSet<Capability> = [
        Capability::DropSamplingParams,
        Capability::OpenaiTextFormat,
        Capability::WebSearch,
    ]
    .into_iter()
    .collect();
    assert_eq!(caps, expected);
    assert_eq!(
        terra.params.reasoning_path,
        Some(ReasoningPath::OpenaiEffort)
    );
    assert!(cfg
        .aliases
        .iter()
        .any(|a| a.from == "gpt-6.1-terra" && a.to == "global.openai.gpt-6.1-terra"));
}

#[test]
fn claude_5_6_entries_are_declared_before_their_5_parents() {
    // Live 2026-12-24 (us-east-2): Opus 5.6 and Sonnet 5.6 behave like 5.5.
    // Params come from the FIRST substring match, and `claude-opus-5` /
    // `claude-sonnet-5` are substrings of the 5.6 ids, so the 5.6 entries
    // must come first. `claude-*-5-5` is not a substring of a 5.6 id.
    let cfg = load_project_config();
    let pos = |m: &str| {
        cfg.models
            .iter()
            .position(|e| e.match_pattern == m)
            .unwrap_or_else(|| panic!("{m} entry must exist"))
    };
    assert!(pos("claude-opus-5-6") < pos("claude-opus-5"));
    assert!(pos("claude-sonnet-5-6") < pos("claude-sonnet-5"));
    assert!(!"anthropic.claude-opus-5-6".contains("claude-opus-5-5"));

    for m in ["claude-opus-5-6", "claude-sonnet-5-6"] {
        let entry = cfg.entry_for_match(m).unwrap();
        let caps: HashSet<Capability> = entry.capabilities.iter().copied().collect();
        let expected: HashSet<Capability> = [
            Capability::NoAssistantPrefill,
            Capability::AdaptiveThinking,
            Capability::DropSamplingParams,
            Capability::CacheTtl1h,
            Capability::ToolSearch,
            Capability::NoForcedToolChoice,
            Capability::WebSearch,
        ]
        .into_iter()
        .collect();
        assert_eq!(caps, expected, "{m}");
        assert_eq!(entry.params.cache_min_tokens, Some(512), "{m}");
        assert_eq!(
            entry.params.reasoning_path,
            Some(ReasoningPath::AdaptiveThinking),
            "{m}"
        );
    }
}

#[test]
fn no_forced_tool_choice_capability_parses() {
    let cfg = ModelCapabilityConfig::from_toml_str(
        "[[model]]\nmatch = \"x.y\"\ncapabilities = [\"no_forced_tool_choice\"]\n",
    )
    .expect("config with no_forced_tool_choice must parse");
    let entry = cfg.entry_for_match("x.y").unwrap();
    assert!(entry.has_capability(Capability::NoForcedToolChoice));
}

#[test]
fn no_forced_tool_choice_sits_on_the_models_bedrock_refuses_it_for() {
    // Live 2026-12-24 (Converse, toolChoice any and tool, no thinking): these
    // answer 400 "tool_choice: type \"tool\" and \"any\" are not supported for
    // this model". Opus / Sonnet 5, Haiku 5.5, Fable 5, the 4.x models, GPT-6.x
    // and the open-weight models answered 200, so the family entries stay off.
    let cfg = load_project_config();
    let mut flagged: Vec<&str> = cfg
        .models
        .iter()
        .filter(|e| e.has_capability(Capability::NoForcedToolChoice))
        .map(|e| e.match_pattern.as_str())
        .collect();
    flagged.sort_unstable();
    assert_eq!(
        flagged,
        vec![
            "claude-fable-5-1",
            "claude-fable-5-2",
            "claude-opus-5-5",
            "claude-opus-5-6",
            "claude-sonnet-5-5",
            "claude-sonnet-5-6",
        ]
    );
}

#[test]
fn reasoning_effort_map_parses_from_an_inline_table() {
    let cfg = ModelCapabilityConfig::from_toml_str(
        "[[model]]\nmatch = \"x.y\"\ncapabilities = [\"no_reasoning_with_tools\"]\n[model.params]\nreasoning_path = \"deepseek_string\"\nreasoning_effort_map = { medium = \"high\", minimal = \"none\" }\n",
    )
    .expect("config must parse");
    let entry = cfg.entry_for_match("x.y").unwrap();
    assert!(entry.has_capability(Capability::NoReasoningWithTools));
    let map = entry
        .params
        .reasoning_effort_map
        .as_ref()
        .expect("reasoning_effort_map parsed");
    assert_eq!(map.get("medium"), Some("high"));
    assert_eq!(map.get("minimal"), Some("none"));
    // A level the table leaves out has no mapping (it is sent verbatim).
    assert_eq!(map.get("high"), None);
    assert_eq!(map.get("not-an-effort"), None);
}

#[test]
fn reasoning_effort_map_rejects_an_unknown_effort_name() {
    let parsed = ModelCapabilityConfig::from_toml_str(
        "[[model]]\nmatch = \"x.y\"\n[model.params]\nreasoning_effort_map = { mediun = \"high\" }\n",
    );
    assert!(
        parsed.is_err(),
        "a misspelled effort name must fail the parse"
    );
}

/// Live 2026-12-01 (us-east-2 Converse) on GLM-5 / 4.7 / 4.7-Flash and
/// DeepSeek V3.1 / V3.2: only `reasoning_config: "high"` turns thinking on,
/// `none` / `low` / `medium` leave it off, and `minimal` / `xhigh` / `max` are
/// 400s, so every effort that asks for reasoning is sent as `high`.
#[test]
fn deepseek_and_glm_entries_send_high_for_every_reasoning_effort() {
    let cfg = load_project_config();
    let pos = |m: &str| {
        cfg.models
            .iter()
            .position(|e| e.match_pattern == m)
            .unwrap_or_else(|| panic!("{m} entry must exist"))
    };
    // First substring match supplies params: V3.1 takes `deepseek.v3`'s and
    // only adds a flag; GLM-5.3 must not take `zai.glm`'s.
    assert!(pos("deepseek.v3") < pos("deepseek.v3-v1"));
    assert!(pos("zai.glm-5.3") < pos("zai.glm"));

    let high = || Some("high".to_string());
    let expected = ReasoningEffortMap {
        none: Some("none".to_string()),
        minimal: Some("none".to_string()),
        low: high(),
        medium: high(),
        high: high(),
        xhigh: high(),
        max: high(),
    };
    for m in ["deepseek.v3", "zai.glm"] {
        let entry = cfg.entry_for_match(m).unwrap();
        assert_eq!(
            entry.params.reasoning_path,
            Some(ReasoningPath::DeepseekString),
            "{m}"
        );
        assert_eq!(
            entry.params.reasoning_effort_map.as_ref(),
            Some(&expected),
            "{m}"
        );
    }

    let v3_1 = cfg.entry_for_match("deepseek.v3-v1").unwrap();
    assert_eq!(v3_1.capabilities, vec![Capability::NoReasoningWithTools]);
    assert_eq!(v3_1.params, ModelParams::default());

    let glm_5_3 = cfg.entry_for_match("zai.glm-5.3").unwrap();
    assert_eq!(glm_5_3.params.reasoning_path, Some(ReasoningPath::None));
    assert!(glm_5_3.params.reasoning_effort_map.is_none());
}

#[test]
fn no_reasoning_with_tools_is_on_deepseek_v3_1_only() {
    let cfg = load_project_config();
    let flagged: Vec<&str> = cfg
        .models
        .iter()
        .filter(|e| e.has_capability(Capability::NoReasoningWithTools))
        .map(|e| e.match_pattern.as_str())
        .collect();
    assert_eq!(flagged, vec!["deepseek.v3-v1"]);
}

/// DeepSeek V3.2's native tool-call marker; U+FF5C is the FULLWIDTH VERTICAL
/// LINE the model writes, not an ASCII `|`.
const DSML_MARKER: &str = "<\u{ff5c}DSML\u{ff5c}function_calls";

#[test]
fn trailing_text_artifacts_parse_as_a_list_of_strings() {
    let cfg = ModelCapabilityConfig::from_toml_str(
        "[[model]]\nmatch = \"x.y\"\n[model.params]\ntrailing_text_artifacts = [\"<a>\", \"<b c>\"]\n",
    )
    .expect("config must parse");
    let entry = cfg.entry_for_match("x.y").unwrap();
    assert_eq!(
        entry.params.trailing_text_artifacts,
        Some(vec!["<a>".to_string(), "<b c>".to_string()])
    );
    let bare = ModelCapabilityConfig::from_toml_str("[[model]]\nmatch = \"x.y\"\n")
        .expect("config must parse");
    assert!(bare.models[0].params.trailing_text_artifacts.is_none());
}

/// Live 2026-12-01 (us-east-2, also a direct Converse call): DeepSeek V3.2
/// ends the text block before a toolUse block with this marker.
#[test]
fn deepseek_v3_entry_lists_its_tool_call_marker_and_nothing_else_does() {
    let cfg = load_project_config();
    let entry = cfg.entry_for_match("deepseek.v3").unwrap();
    assert_eq!(
        entry.params.trailing_text_artifacts,
        Some(vec![DSML_MARKER.to_string()])
    );
    let declared: Vec<&str> = cfg
        .models
        .iter()
        .filter(|e| e.params.trailing_text_artifacts.is_some())
        .map(|e| e.match_pattern.as_str())
        .collect();
    assert_eq!(declared, vec!["deepseek.v3"]);
}
