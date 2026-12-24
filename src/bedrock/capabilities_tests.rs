//! Unit tests for [`crate::bedrock::capabilities`], relocated out of the source
//! module for code organization (see the sidecar-test convention in `AGENTS.md`).
//!
//! The source file declares this via a `#[path]` mod tests, so the
//! top-level `use super::*;` resolves to the implementation module.

use super::*;

/// Path to the project's authored model config, relative to the crate root.
const MODELS_TOML: &str = "config/models.toml";

fn caps() -> ConfigModelCapabilities {
    let config =
        ModelCapabilityConfig::load(MODELS_TOML).expect("config/models.toml must load and parse");
    ConfigModelCapabilities::new(config)
}

// A realistic full Bedrock model id embedding the opus-4-8 substring. The
// substring is the only thing the algorithm keys on; the surrounding id is
// arbitrary test input, not model knowledge encoded in production code.
const FULL_OPUS_4_8: &str = "global.anthropic.claude-opus-4-8-20251101-v1:0";
const FULL_OPUS_5: &str = "us.anthropic.claude-opus-5";
const FULL_FABLE_5_1: &str = "global.anthropic.claude-fable-5-1";
const FULL_SONNET_4_5: &str = "us.anthropic.claude-sonnet-4-5-20250101-v1:0";
const FULL_NOVA: &str = "us.amazon.nova-pro-v1:0";
const FULL_DEEPSEEK_V3: &str = "us.deepseek.v3-v1:0";

#[test]
fn opus_4_8_has_adaptive_thinking() {
    // Parity with Python MODEL_CAPABILITIES (bedrock.py:154):
    // "claude-opus-4-8": {"no_assistant_prefill", "adaptive_thinking"}
    let c = caps();
    assert!(c.has(FULL_OPUS_4_8, Capability::AdaptiveThinking));
    assert!(c.has(FULL_OPUS_4_8, Capability::NoAssistantPrefill));
    // opus-4-8 does NOT have temperature_topp_conflict.
    assert!(!c.has(FULL_OPUS_4_8, Capability::TemperatureToppConflict));
}

#[test]
fn opus_5_has_adaptive_thinking_and_required_capabilities() {
    let c = caps();
    assert_eq!(
        c.reasoning_path(FULL_OPUS_5),
        ReasoningPath::AdaptiveThinking
    );
    assert!(c.has(FULL_OPUS_5, Capability::DropSamplingParams));
    assert!(c.has(FULL_OPUS_5, Capability::NoAssistantPrefill));
}

#[test]
fn fable_5_1_has_adaptive_thinking_and_required_capabilities() {
    // AWS model card (Claude Fable 5.1): adaptive thinking always on, sampling
    // params must be unset (temperature 1.0 / top_p 0.99 only), and prompt
    // caching with a 512-token floor plus 5m + 1h TTL support. The 1M context is
    // native, so NO `context_1m_beta` opt-in header is injected (same as Fable 5).
    let c = caps();
    assert_eq!(
        c.reasoning_path(FULL_FABLE_5_1),
        ReasoningPath::AdaptiveThinking
    );
    assert!(c.has(FULL_FABLE_5_1, Capability::AdaptiveThinking));
    assert!(c.has(FULL_FABLE_5_1, Capability::DropSamplingParams));
    assert!(c.has(FULL_FABLE_5_1, Capability::NoAssistantPrefill));
    assert!(c.has(FULL_FABLE_5_1, Capability::CacheTtl1h));
    assert!(!c.has(FULL_FABLE_5_1, Capability::Context1mBeta));
    assert_eq!(c.cache_min_tokens(FULL_FABLE_5_1), Some(512));
}

#[test]
fn fable_5_1_wins_over_fable_5_substring_entry() {
    // `claude-fable-5` is a SUBSTRING of `claude-fable-5-1`, and PARAMS come from
    // the first substring match over config order. The 5.1 entry must therefore be
    // declared BEFORE the 5 entry, otherwise 5.1 silently inherits Fable 5's
    // `cache_min_tokens` and `reasoning_path`. Capability flags are unaffected by
    // order — `has()` unions every matching entry — so this ordering contract
    // protects [model.params] only.
    let c = caps();
    for id in [
        "anthropic.claude-fable-5-1",
        "us.anthropic.claude-fable-5-1",
        "global.anthropic.claude-fable-5-1",
    ] {
        let matched = c
            .matching_entry(&normalize_for_match(id))
            .expect("fable 5.1 must match an entry")
            .match_pattern
            .clone();
        assert_eq!(matched, "claude-fable-5-1", "{id} matched {matched}");
    }
    // Fable 5 resolves independently, and the AWS prompt-caching table gives it
    // the same 512-token floor and 1h TTL support as 5.1 — so a shadowing
    // regression can no longer be caught by the floor value, only by the pattern
    // assertion above.
    assert_eq!(
        c.cache_min_tokens("global.anthropic.claude-fable-5"),
        Some(512)
    );
    assert!(c.has("global.anthropic.claude-fable-5", Capability::CacheTtl1h));
    assert!(!c.has("global.anthropic.claude-fable-5", Capability::Context1mBeta));
}

#[test]
fn fable_5_1_honors_one_hour_cache_ttl() {
    // The AWS model card lists both 5 minute and 1 hour TTL support, so a
    // requested 1h must NOT be downgraded for Fable 5.1.
    use crate::bedrock::cache::resolve_cache_ttl;
    let c = caps();
    let resolved = resolve_cache_ttl(Some("1h"), "5m", FULL_FABLE_5_1, &c);
    assert_eq!(resolved.effective, "1h");
    assert!(!resolved.downgraded);
}

#[test]
fn sonnet_4_5_conflict_not_adaptive() {
    // Parity with Python MODEL_CAPABILITIES (bedrock.py:148):
    // "claude-sonnet-4-5": {"temperature_topp_conflict"}
    let c = caps();
    assert!(c.has(FULL_SONNET_4_5, Capability::TemperatureToppConflict));
    assert!(!c.has(FULL_SONNET_4_5, Capability::AdaptiveThinking));
    assert!(!c.has(FULL_SONNET_4_5, Capability::NoAssistantPrefill));
}

#[test]
fn sonnet_4_6_has_context_1m_beta() {
    // bedrock.py:149: {"temperature_topp_conflict", "context_1m_beta"}
    let c = caps();
    let id = "anthropic.claude-sonnet-4-6-20250601-v1:0";
    assert!(c.has(id, Capability::TemperatureToppConflict));
    assert!(c.has(id, Capability::Context1mBeta));
}

#[test]
fn full_capability_table_parity() {
    // Exhaustive parity with the Python MODEL_CAPABILITIES table
    // (bedrock.py:147-157). Each tuple is (substring, expected flag set).
    // The substrings here are TEST INPUT mirroring the Python keys; they
    // exercise the algorithm against the config DATA.
    use Capability::*;
    let c = caps();
    let table: &[(&str, &[Capability])] = &[
        ("claude-sonnet-4-5", &[TemperatureToppConflict]),
        (
            "claude-sonnet-4-6",
            &[TemperatureToppConflict, Context1mBeta],
        ),
        ("claude-haiku-4-5", &[TemperatureToppConflict]),
        ("claude-opus-4-5", &[TemperatureToppConflict]),
        (
            "claude-opus-4-6",
            &[Context1mBeta, NoAssistantPrefill, AdaptiveThinking],
        ),
        (
            "claude-opus-4-7",
            &[NoAssistantPrefill, AdaptiveThinking, DropSamplingParams],
        ),
        (
            "claude-opus-4-8",
            &[NoAssistantPrefill, AdaptiveThinking, DropSamplingParams],
        ),
        (
            "claude-opus-5",
            &[NoAssistantPrefill, AdaptiveThinking, DropSamplingParams],
        ),
        ("claude-mythos-5", &[AdaptiveThinking, DropSamplingParams]),
        (
            "claude-fable-5",
            &[NoAssistantPrefill, AdaptiveThinking, DropSamplingParams],
        ),
        (
            "claude-fable-5-1",
            &[NoAssistantPrefill, AdaptiveThinking, DropSamplingParams],
        ),
    ];
    let all = [
        TemperatureToppConflict,
        NoAssistantPrefill,
        AdaptiveThinking,
        DropSamplingParams,
        Context1mBeta,
    ];
    for (substr, expected) in table {
        // Wrap the substring in a realistic-looking id to prove substring
        // matching against arbitrary surrounding text.
        let full = format!("global.anthropic.{substr}-20250101-v1:0");
        for cap in all {
            let want = expected.contains(&cap);
            let got = c.has(&full, cap);
            assert_eq!(
                got, want,
                "capability {cap:?} for {full}: expected {want}, got {got}"
            );
        }
    }
}

#[test]
fn unknown_model_has_no_capabilities() {
    let c = caps();
    let id = "some.unknown.model-v1:0";
    assert!(!c.has(id, Capability::AdaptiveThinking));
    assert!(!c.has(id, Capability::TemperatureToppConflict));
    assert!(!c.has(id, Capability::Context1mBeta));
    assert!(!c.has(id, Capability::NoAssistantPrefill));
}

#[test]
fn resolve_foundation_passthrough_when_unknown() {
    // bedrock.py:415-417: unknown ids pass through unchanged.
    let c = caps();
    let id = "anthropic.claude-opus-4-8-20251101-v1:0";
    assert_eq!(c.resolve_foundation(id), id);
}

#[test]
fn alias_resolves_foundation_without_seeded_profile_map() {
    let raw = "[[alias]]\nfrom = \"gpt-5.5\"\nto = \"openai.gpt-5.5\"\n\n[[alias]]\nfrom = \"gpt-5.4\"\nto = \"openai.gpt-5.4\"\n";
    let config = ModelCapabilityConfig::from_toml_str(raw).expect("alias config must parse");
    let c = ConfigModelCapabilities::new(config);

    assert_eq!(c.resolve_foundation("gpt-5.5"), "openai.gpt-5.5");
    assert_eq!(c.resolve_foundation("gpt-5.4"), "openai.gpt-5.4");
    assert_eq!(c.resolve_foundation("not-aliased"), "not-aliased");
}

#[test]
fn alias_wins_over_profile_map() {
    let raw = "[[alias]]\nfrom = \"gpt-5.5\"\nto = \"openai.gpt-5.5\"\n";
    let config = ModelCapabilityConfig::from_toml_str(raw).expect("alias config must parse");
    let mut profiles = HashMap::new();
    profiles.insert("gpt-5.5".to_string(), "profile.wrong-target".to_string());
    let c = ConfigModelCapabilities::with_profiles(config, profiles);

    assert_eq!(c.resolve_foundation("gpt-5.5"), "openai.gpt-5.5");
}

#[test]
fn profile_map_resolves_to_foundation_and_drives_lookup() {
    // Seed a profile id → foundation id mapping; capability lookup must use
    // the resolved foundation id (bedrock.py:415-417, 1130-1131).
    let config = ModelCapabilityConfig::load(MODELS_TOML).unwrap();
    let mut profiles = HashMap::new();
    profiles.insert("some.profile.id".to_string(), FULL_OPUS_4_8.to_string());
    let c = ConfigModelCapabilities::with_profiles(config, profiles);

    // resolve_foundation maps the profile to the underlying model.
    assert_eq!(c.resolve_foundation("some.profile.id"), FULL_OPUS_4_8);

    // Capability lookup on the PROFILE id resolves through to opus-4-8.
    assert!(c.has("some.profile.id", Capability::AdaptiveThinking));
    assert!(c.has("some.profile.id", Capability::NoAssistantPrefill));
    assert!(!c.has("some.profile.id", Capability::TemperatureToppConflict));

    // reasoning_path also follows the resolved foundation model.
    assert_eq!(
        c.reasoning_path("some.profile.id"),
        ReasoningPath::AdaptiveThinking
    );
}

#[test]
fn budget_ratios_returns_configured_defaults() {
    // bedrock.py:1679-1689: low=0.3, medium=0.6, high=max_tokens-1 (sentinel
    // -1). No model entry overrides budget_ratios, so the `default` entry
    // supplies them for every model.
    let c = caps();
    let ratios = c
        .budget_ratios(FULL_SONNET_4_5)
        .expect("budget ratios must resolve from the default entry");
    assert_eq!(ratios.low, 0.3);
    assert_eq!(ratios.medium, 0.6);
    assert_eq!(ratios.high, -1.0);

    // Even an unknown model falls back to the config defaults.
    let unknown = c
        .budget_ratios("vendor.totally-unknown-v1:0")
        .expect("unknown model still gets default budget ratios");
    assert_eq!(unknown.low, 0.3);
}

#[test]
fn max_cache_tokens_nova_ceiling_from_config() {
    // bedrock.py:454,470: Nova models have a 20,000-token caching limit.
    let c = caps();
    assert_eq!(c.max_cache_tokens(FULL_NOVA), Some(20_000));
    // Claude has no configured ceiling.
    assert_eq!(c.max_cache_tokens(FULL_OPUS_4_8), None);
    // Unknown model: None.
    assert_eq!(c.max_cache_tokens("vendor.unknown-v1:0"), None);
}

#[test]
fn reasoning_path_parity_from_config() {
    let c = caps();
    // claude + adaptive_thinking → AdaptiveThinking (bedrock.py:1168-1172).
    assert_eq!(
        c.reasoning_path(FULL_OPUS_4_8),
        ReasoningPath::AdaptiveThinking
    );
    // claude non-adaptive → BudgetTokens (bedrock.py:1173-1177).
    assert_eq!(
        c.reasoning_path(FULL_SONNET_4_5),
        ReasoningPath::BudgetTokens
    );
    // deepseek.v3 → DeepseekString (bedrock.py:1178-1185).
    assert_eq!(
        c.reasoning_path(FULL_DEEPSEEK_V3),
        ReasoningPath::DeepseekString
    );
    // Unknown → None.
    assert_eq!(c.reasoning_path("vendor.unknown-v1:0"), ReasoningPath::None);
}

#[test]
fn cache_min_tokens_and_beta_headers_from_config() {
    // Claude Opus 4.8 configures a 1,024 cache_min_tokens floor in config, per
    // the AWS prompt-caching table row for `anthropic.claude-opus-4-8`.
    let c = caps();
    assert_eq!(c.cache_min_tokens(FULL_OPUS_4_8), Some(1024));
    assert!(c.beta_headers(FULL_OPUS_4_8).is_empty());
}

#[test]
fn max_cache_checkpoints_set_returns_value_unset_returns_none() {
    let raw = "[[model]]\nmatch = \"vendor.capped\"\n[model.params]\nmax_cache_checkpoints = 3\n\n[[model]]\nmatch = \"vendor.uncapped\"\n";
    let config = ModelCapabilityConfig::from_toml_str(raw).expect("inline config must parse");
    let c = ConfigModelCapabilities::new(config);

    assert_eq!(
        c.max_cache_checkpoints("global.vendor.capped-v1:0"),
        Some(3)
    );
    assert_eq!(c.max_cache_checkpoints("global.vendor.uncapped-v1:0"), None);
    assert_eq!(c.max_cache_checkpoints("vendor.unknown-v1:0"), None);
}

#[test]
fn min_budget_tokens_default_and_override_from_config() {
    // The `default` entry supplies the 1024 protocol floor for any model
    // that does not override it (parity with build_reasoning_config's
    // fallback). A per-entry override wins over the default.
    let c = caps();
    assert_eq!(c.min_budget_tokens(FULL_SONNET_4_5), Some(1024));
    assert_eq!(
        c.min_budget_tokens("vendor.totally-unknown-v1:0"),
        Some(1024)
    );

    let raw = "[[model]]\nmatch = \"default\"\n[model.params]\nmin_budget_tokens = 1024\n\n[[model]]\nmatch = \"vendor.bigfloor\"\n[model.params]\nmin_budget_tokens = 4096\n";
    let config = ModelCapabilityConfig::from_toml_str(raw).expect("inline config must parse");
    let c2 = ConfigModelCapabilities::new(config);
    assert_eq!(
        c2.min_budget_tokens("global.vendor.bigfloor-v1:0"),
        Some(4096)
    );
    // A model with no override falls back to the default entry.
    assert_eq!(c2.min_budget_tokens("global.vendor.other-v1:0"), Some(1024));
}

#[test]
fn usable_via_dyn_trait_object() {
    // Object-safety: the resolver works behind the domain trait object.
    let c = caps();
    let dynamic: &dyn ModelCapabilities = &c;
    assert!(dynamic.has(FULL_OPUS_4_8, Capability::AdaptiveThinking));
}

#[test]
fn normalize_for_match_strips_geo_prefix_and_lowercases() {
    let bare = "anthropic.claude-opus-4-8-20251101-v1:0";
    // The complete enumerated GEO_PREFIXES set all strip to the same bare
    // form (the leading geo prefix is removed; the vendor segment stays).
    for prefix in ["us.", "eu.", "apac.", "global.", "jp.", "au.", "ca."] {
        let prefixed = format!("{prefix}{bare}");
        assert_eq!(normalize_for_match(&prefixed), bare);
        // Uppercased input is lowercased and still stripped.
        assert_eq!(normalize_for_match(&prefixed.to_uppercase()), bare);
    }
    // A bare id has no geo prefix: lowercased, otherwise unchanged.
    assert_eq!(normalize_for_match(bare), bare);
    assert_eq!(
        normalize_for_match("ANTHROPIC.CLAUDE-X"),
        "anthropic.claude-x"
    );
}

#[test]
fn normalize_for_match_covers_full_real_prefix_set_to_same_foundation() {
    // 34-region live scan (2026-06-20): global/us/eu/apac/jp/au/ca — the
    // complete enumerated set — all normalize a cross-region claude profile
    // down to the identical bare foundation id.
    let bare = "anthropic.claude-sonnet-4-5-20250101-v1:0";
    for prefix in ["global.", "us.", "eu.", "apac.", "jp.", "au.", "ca."] {
        assert_eq!(
            normalize_for_match(&format!("{prefix}{bare}")),
            bare,
            "{prefix} must normalize to the bare foundation id"
        );
    }
}

#[test]
fn normalize_for_match_never_strips_bare_provider_segment() {
    // Bare vendor forms must pass through unchanged — the leading segment
    // is a provider vendor, not a GEO_PREFIXES entry, so nothing is stripped.
    assert_eq!(
        normalize_for_match("amazon.nova-pro-v1:0"),
        "amazon.nova-pro-v1:0"
    );
    assert_eq!(normalize_for_match("deepseek.v3-v1:0"), "deepseek.v3-v1:0");
    assert_eq!(
        normalize_for_match("anthropic.claude-x"),
        "anthropic.claude-x"
    );
    assert_eq!(normalize_for_match("cohere.embed-v3"), "cohere.embed-v3");
}

#[test]
fn normalize_for_match_leaves_unlisted_prefix_intact() {
    // A prefix NOT in the enumerated GEO_PREFIXES set is left intact
    // (lowercased only). The set is a closed enumeration: any future AWS geo
    // prefix must be added to GEO_PREFIXES to be normalized.
    assert_eq!(
        normalize_for_match("xx.anthropic.claude-future-v1:0"),
        "xx.anthropic.claude-future-v1:0"
    );
    assert_eq!(normalize_for_match("foo.bar.baz"), "foo.bar.baz");
}

#[test]
fn matching_entry_identical_across_all_cross_region_forms() {
    let c = caps();
    let bare = "anthropic.claude-opus-4-8-20251101-v1:0";
    let baseline = c
        .matching_entry(bare)
        .expect("bare claude-opus-4-8 must match an entry")
        .match_pattern
        .clone();
    for prefix in ["us.", "eu.", "apac.", "global.", "jp.", "au.", "ca."] {
        let prefixed = format!("{prefix}{bare}");
        let got = c
            .matching_entry(&prefixed)
            .expect("cross-region form must match the same entry")
            .match_pattern
            .clone();
        assert_eq!(got, baseline, "form {prefixed} matched a different entry");
    }
}

#[test]
fn opus_5_matching_entry_identical_across_cross_region_forms() {
    let c = caps();
    let bare = "anthropic.claude-opus-5";
    let baseline = c
        .matching_entry(bare)
        .expect("bare claude-opus-5 must match an entry")
        .match_pattern
        .clone();
    assert_eq!(baseline, "claude-opus-5");
    for prefix in ["us.", "global."] {
        let prefixed = format!("{prefix}{bare}");
        let got = c
            .matching_entry(&prefixed)
            .expect("cross-region form must match the same entry")
            .match_pattern
            .clone();
        assert_eq!(got, baseline, "form {prefixed} matched a different entry");
        assert_ne!(
            c.reasoning_path(&prefixed),
            ReasoningPath::None,
            "form {prefixed} must not fall through to the Claude family catch-all"
        );
    }
}

#[test]
fn resolve_foundation_unchanged_by_normalization() {
    // Regression lock: C2 normalizes ONLY the match path. resolve_foundation
    // still passes unknown ids through verbatim (geo prefix preserved).
    let c = caps();
    let cross_region = "us.anthropic.claude-opus-4-8-20251101-v1:0";
    assert_eq!(c.resolve_foundation(cross_region), cross_region);
    assert_eq!(c.resolve_foundation(FULL_NOVA), FULL_NOVA);
}

#[test]
fn cache_min_tokens_per_claude_version_floors() {
    // C3 regression lock: every per-version cache_min_tokens floor equals its
    // row in the AWS prompt-caching table ("Minimum number of tokens per cache
    // checkpoint"). A floor set ABOVE the official value is a SILENT defect:
    // prefixes between the official minimum and the configured one skip
    // cachePoint injection entirely while the request still returns 200, so the
    // caching win is lost with no error to notice.
    let c = caps();
    let floor = |substr: &str| {
        let full = format!("global.anthropic.{substr}-20250101-v1:0");
        c.cache_min_tokens(&full)
    };
    // 512-token floors.
    assert_eq!(floor("claude-opus-5"), Some(512));
    assert_eq!(floor("claude-fable-5"), Some(512));
    assert_eq!(floor("claude-fable-5-1"), Some(512));
    assert_eq!(floor("claude-mythos-5"), Some(512));
    assert_eq!(floor("claude-mythos-5-1"), Some(512));
    assert_eq!(floor("claude-opus-5-6"), Some(512));
    assert_eq!(floor("claude-sonnet-5-6"), Some(512));
    // 1,024-token floors.
    assert_eq!(floor("claude-sonnet-4-5"), Some(1024));
    assert_eq!(floor("claude-sonnet-4-6"), Some(1024));
    assert_eq!(floor("claude-sonnet-5"), Some(1024));
    assert_eq!(floor("claude-opus-4-8"), Some(1024));
    // 4,096-token floors.
    assert_eq!(floor("claude-opus-4-5"), Some(4096));
    assert_eq!(floor("claude-haiku-4-5"), Some(4096));
    assert_eq!(floor("claude-opus-4-6"), Some(4096));
    assert_eq!(floor("claude-opus-4-7"), Some(4096));
    assert_eq!(floor("claude-mythos-preview"), Some(4096));
}

#[test]
fn unlisted_claude_id_hits_family_catch_all() {
    // C3 family catch-all: an unlisted anthropic.claude-* id falls through
    // to the `anthropic.claude` family entry, gaining caching support with
    // the conservative 4096 floor. supports_caching is the production gate.
    // The ids here must not embed any declared `claude-*` substring — a
    // future-Sonnet id like `claude-sonnet-5-0-future` legitimately resolves to
    // the real `claude-sonnet-5` entry (1,024) instead of the catch-all.
    use crate::bedrock::cache::supports_caching;
    let c = caps();
    for id in [
        "anthropic.claude-zephyr-9-20260101-v1:0",
        "anthropic.claude-future-99-v1:0",
    ] {
        assert!(
            supports_caching(id, &c),
            "{id} should support caching via family catch-all"
        );
        assert_eq!(c.cache_min_tokens(id), Some(4096), "{id} family floor");
    }
}

#[test]
fn non_claude_models_get_no_family_false_positive() {
    // C3: the family catch-all must NOT widen caching to non-Claude models.
    use crate::bedrock::cache::supports_caching;
    let c = caps();
    for id in ["zai.glm-5", "deepseek.v3", "qwen.qwen3-235b-a22b-2507-v1:0"] {
        assert!(
            !supports_caching(id, &c),
            "{id} must NOT support caching (no family false-positive)"
        );
        assert_eq!(c.cache_min_tokens(id), None, "{id} must have no floor");
    }
}

#[test]
fn cross_region_unlisted_claude_hits_family_catch_all() {
    // C3 + C2: every cross-region form of an unlisted Claude id normalizes
    // to `anthropic.claude-…` and hits the family entry.
    use crate::bedrock::cache::supports_caching;
    let c = caps();
    let bare = "anthropic.claude-future-99-v1:0";
    for prefix in ["us.", "eu.", "apac.", "global."] {
        let prefixed = format!("{prefix}{bare}");
        assert!(
            supports_caching(&prefixed, &c),
            "{prefixed} should hit the family catch-all"
        );
        assert_eq!(
            c.cache_min_tokens(&prefixed),
            Some(4096),
            "{prefixed} family floor"
        );
    }
}

#[test]
fn responses_backend_mantle_via_canonical_and_alias() {
    use crate::domain::ResponsesBackend;
    let c = caps();
    // Canonical id and the bare alias both route to Mantle. The alias path
    // transitively re-tests T1's resolve_foundation("gpt-5.5") resolution.
    assert_eq!(
        c.responses_backend("openai.gpt-5.5"),
        ResponsesBackend::Mantle
    );
    assert_eq!(c.responses_backend("gpt-5.5"), ResponsesBackend::Mantle);
    assert_eq!(
        c.responses_backend("openai.gpt-5.4"),
        ResponsesBackend::Mantle
    );
    assert_eq!(c.responses_backend("gpt-5.4"), ResponsesBackend::Mantle);
}

#[test]
fn responses_backend_converse_for_non_mantle_and_unknown() {
    use crate::domain::ResponsesBackend;
    let c = caps();
    assert_eq!(
        c.responses_backend(FULL_SONNET_4_5),
        ResponsesBackend::Converse
    );
    assert_eq!(c.responses_backend(FULL_NOVA), ResponsesBackend::Converse);
    assert_eq!(
        c.responses_backend("vendor.totally-unknown-v1:0"),
        ResponsesBackend::Converse
    );
}

#[test]
fn chat_backend_mantle_for_configured_model() {
    use crate::domain::ChatBackend;
    let raw = "[[alias]]\nfrom = \"gpt-oss-120b\"\nto = \"openai.gpt-oss-120b\"\n\n[[model]]\nmatch = \"openai.gpt-oss-120b\"\n[model.params]\nchat_backend = \"mantle\"\n";
    let cfg = ModelCapabilityConfig::from_toml_str(raw).expect("parse");
    let c = ConfigModelCapabilities::new(cfg);
    assert_eq!(c.chat_backend("gpt-oss-120b"), ChatBackend::Mantle);
    assert_eq!(c.chat_backend("openai.gpt-oss-120b"), ChatBackend::Mantle);
}

#[test]
fn chat_backend_responses_for_configured_model_and_alias() {
    use crate::domain::ChatBackend;
    let c = caps();
    assert_eq!(c.chat_backend("gpt-5.4"), ChatBackend::Responses);
    assert_eq!(c.chat_backend("openai.gpt-5.4"), ChatBackend::Responses);
    assert_eq!(c.chat_backend("gpt-5.5"), ChatBackend::Responses);
    assert_eq!(c.chat_backend("gpt-5.6-sol"), ChatBackend::Responses);
    assert_eq!(c.chat_backend("gpt-5.6-terra"), ChatBackend::Responses);
    assert_eq!(c.chat_backend("gpt-5.6-luna"), ChatBackend::Responses);
}

#[test]
fn chat_backend_converse_default() {
    use crate::domain::ChatBackend;
    let c = caps();
    assert_eq!(c.chat_backend(FULL_SONNET_4_5), ChatBackend::Converse);
    assert_eq!(
        c.chat_backend("vendor.totally-unknown-v1:0"),
        ChatBackend::Converse
    );
}

#[test]
fn chat_backend_independent_of_responses_backend() {
    use crate::domain::{ChatBackend, ResponsesBackend};
    let raw = "[[alias]]\nfrom = \"gpt-oss-120b\"\nto = \"openai.gpt-oss-120b\"\n\n[[model]]\nmatch = \"openai.gpt-oss-120b\"\n[model.params]\nchat_backend = \"mantle\"\n";
    let cfg = ModelCapabilityConfig::from_toml_str(raw).expect("parse");
    let c = ConfigModelCapabilities::new(cfg);
    assert_eq!(c.chat_backend("gpt-oss-120b"), ChatBackend::Mantle);
    assert_eq!(
        c.responses_backend("gpt-oss-120b"),
        ResponsesBackend::Converse
    );
}

#[test]
fn model_regions_from_config_via_canonical_and_alias() {
    let c = caps();
    // gpt-5.5 is gated to a single region; the alias resolves first.
    assert_eq!(
        c.model_regions("gpt-5.5"),
        Some(vec!["us-east-2".to_string()])
    );
    // gpt-5.4 allows two regions, including us-west-2.
    let regions = c
        .model_regions("gpt-5.4")
        .expect("gpt-5.4 must declare a region allow-list");
    assert!(regions.contains(&"us-west-2".to_string()));
    // A model with no region gate, and an unknown model, both return None.
    assert_eq!(c.model_regions(FULL_SONNET_4_5), None);
    assert_eq!(c.model_regions("vendor.totally-unknown-v1:0"), None);
}

#[test]
fn gpt_oss_from_real_config_chat_mantle_and_regions() {
    use crate::domain::{ChatBackend, ResponsesBackend};
    let c = caps();
    assert_eq!(c.chat_backend("gpt-oss-120b"), ChatBackend::Mantle);
    assert_eq!(c.chat_backend("gpt-oss-20b"), ChatBackend::Mantle);
    assert_eq!(
        c.responses_backend("gpt-oss-120b"),
        ResponsesBackend::Converse
    );
    let regions = c
        .model_regions("gpt-oss-120b")
        .expect("gpt-oss-120b must declare a region allow-list");
    assert!(regions.contains(&"us-east-1".to_string()));
    assert!(regions.contains(&"us-east-2".to_string()));
    assert!(regions.contains(&"us-west-2".to_string()));
}

const FULL_SONNET_5_5: &str = "global.anthropic.claude-sonnet-5-5";
const FULL_OPUS_5_5: &str = "us.anthropic.claude-opus-5-5";

#[test]
fn claude_5_5_entries_win_params_over_their_5_parents() {
    // AWS prompt-caching table: both 5.5 models take a 512-token floor, while
    // Sonnet 5 keeps 1,024. The 5.5 entries must be matched first.
    let c = caps();
    assert_eq!(c.cache_min_tokens(FULL_SONNET_5_5), Some(512));
    assert_eq!(c.cache_min_tokens(FULL_OPUS_5_5), Some(512));
    assert_eq!(
        c.cache_min_tokens("global.anthropic.claude-sonnet-5"),
        Some(1024)
    );
    for model in [FULL_SONNET_5_5, FULL_OPUS_5_5] {
        assert_eq!(c.reasoning_path(model), ReasoningPath::AdaptiveThinking);
        assert!(c.has(model, Capability::AdaptiveThinking), "{model}");
        assert!(c.has(model, Capability::DropSamplingParams), "{model}");
        assert!(c.has(model, Capability::NoAssistantPrefill), "{model}");
        assert!(c.has(model, Capability::CacheTtl1h), "{model}");
        assert!(!c.has(model, Capability::Context1mBeta), "{model}");
    }
}

#[test]
fn claude_5_6_entries_win_params_over_their_5_parents() {
    // Sonnet 5 keeps its 1,024 floor; Sonnet 5.6 and Opus 5.6 take 512, so
    // their own entries must be matched before `claude-sonnet-5` /
    // `claude-opus-5`.
    let c = caps();
    for model in [
        "global.anthropic.claude-sonnet-5-6",
        "us.anthropic.claude-sonnet-5-6",
        "global.anthropic.claude-opus-5-6",
        "us.anthropic.claude-opus-5-6",
    ] {
        assert_eq!(c.cache_min_tokens(model), Some(512), "{model}");
        assert_eq!(c.reasoning_path(model), ReasoningPath::AdaptiveThinking);
        assert!(c.has(model, Capability::AdaptiveThinking), "{model}");
        assert!(c.has(model, Capability::DropSamplingParams), "{model}");
        assert!(c.has(model, Capability::NoAssistantPrefill), "{model}");
        assert!(c.has(model, Capability::CacheTtl1h), "{model}");
        assert!(c.has(model, Capability::ToolSearch), "{model}");
        assert!(c.has(model, Capability::SignedReasoningReplay), "{model}");
        assert!(!c.has(model, Capability::Context1mBeta), "{model}");
    }
}

#[test]
fn no_forced_tool_choice_reaches_only_the_refusing_claude_ids() {
    let c = caps();
    for model in [
        "global.anthropic.claude-opus-5-6",
        "us.anthropic.claude-sonnet-5-6",
        FULL_SONNET_5_5,
        FULL_OPUS_5_5,
        "claude-sonnet-5-5",
        FULL_FABLE_5_1,
        "global.anthropic.claude-fable-5-2",
    ] {
        assert!(c.has(model, Capability::NoForcedToolChoice), "{model}");
    }
    for model in [
        FULL_OPUS_5,
        "global.anthropic.claude-sonnet-5",
        "global.anthropic.claude-haiku-5-5",
        "global.anthropic.claude-fable-5",
        FULL_OPUS_4_8,
        FULL_SONNET_4_5,
        "global.openai.gpt-6.3-astra",
        "zai.glm-5",
    ] {
        assert!(!c.has(model, Capability::NoForcedToolChoice), "{model}");
    }
}

#[test]
fn web_search_reaches_every_claude_id_through_the_catch_all() {
    // The flag sits on the `anthropic.claude` catch-all, so every Claude id
    // gets it through the union over matching entries, listed or not, while
    // an id outside the Claude family does not.
    let c = caps();
    for model in [
        FULL_SONNET_5_5,
        FULL_OPUS_5_5,
        "claude-sonnet-5-5",
        "claude-sonnet-5-6",
        "claude-opus-5-6",
        FULL_OPUS_5,
        "global.anthropic.claude-sonnet-5",
        "us.anthropic.claude-haiku-5-5",
        FULL_FABLE_5_1,
        "global.anthropic.claude-sonnet-9-unlisted",
    ] {
        assert!(c.has(model, Capability::WebSearch), "{model}");
    }
    assert!(!c.has("acme.unlisted-model-v1:0", Capability::WebSearch));
}

#[test]
fn haiku_5_5_resolves_adaptive_thinking_and_the_512_token_floor() {
    // Live 2026-10-10 on `global.anthropic.claude-haiku-5-5`: temperature and
    // top_p are "deprecated for this model", assistant prefill is refused,
    // `thinking.type.enabled` is refused while adaptive thinking takes every
    // effort from low to max. AWS prompt-caching table: 512 tokens per
    // checkpoint with 5m and 1h TTL. It must not fall to the `anthropic.claude`
    // catch-all, whose 4,096 floor would skip most cache points.
    let c = caps();
    for model in [
        "global.anthropic.claude-haiku-5-5",
        "us.anthropic.claude-haiku-5-5",
        "anthropic.claude-haiku-5-5",
    ] {
        assert_eq!(
            c.reasoning_path(model),
            ReasoningPath::AdaptiveThinking,
            "{model}"
        );
        assert!(c.has(model, Capability::AdaptiveThinking), "{model}");
        assert!(c.has(model, Capability::DropSamplingParams), "{model}");
        assert!(c.has(model, Capability::NoAssistantPrefill), "{model}");
        assert!(c.has(model, Capability::CacheTtl1h), "{model}");
        assert!(
            !c.has(model, Capability::TemperatureToppConflict),
            "{model}"
        );
        assert_eq!(c.cache_min_tokens(model), Some(512), "{model}");
    }
    // Haiku 4.5 keeps its own entry.
    assert_eq!(
        c.reasoning_path("global.anthropic.claude-haiku-4-5-20251001-v1:0"),
        ReasoningPath::BudgetTokens
    );
}

#[test]
fn grok_4_and_kimi_k3_drop_sampling_params() {
    // Live 2026-10-10: these models answer "This model doesn't support the
    // temperature field" (and the topP field) on Converse, so both are dropped.
    // Kimi K2.5 accepts them and keeps the defaults.
    let c = caps();
    for model in [
        "us.xai.grok-4.7",
        "us.xai.grok-4.6",
        "us.moonshotai.kimi-k3",
    ] {
        assert!(c.has(model, Capability::DropSamplingParams), "{model}");
        assert_eq!(c.cache_min_tokens(model), None, "{model}");
    }
    assert!(!c.has("moonshotai.kimi-k2.5", Capability::DropSamplingParams));
}

#[test]
fn gpt_6_aliases_target_global_profiles_and_resolve_converse_capabilities() {
    let c = caps();
    for (alias, profile) in [
        ("gpt-6.1-sol", "global.openai.gpt-6.1-sol"),
        ("gpt-6-sol", "global.openai.gpt-6-sol"),
        ("gpt-6-luna", "global.openai.gpt-6-luna"),
        ("gpt-6-astra", "global.openai.gpt-6-astra"),
        ("gpt-6.3-astra", "global.openai.gpt-6.3-astra"),
        ("gpt-6.2-sol", "global.openai.gpt-6.2-sol"),
        ("gpt-6.2-astra", "global.openai.gpt-6.2-astra"),
    ] {
        assert_eq!(c.alias_target(alias).as_deref(), Some(profile));
        for model in [alias, profile, &profile.replacen("global.", "us.", 1)] {
            assert_eq!(
                c.reasoning_path(model),
                ReasoningPath::OpenaiEffort,
                "{model}"
            );
            assert!(c.has(model, Capability::DropSamplingParams), "{model}");
            assert!(c.has(model, Capability::OpenaiTextFormat), "{model}");
            assert!(!c.has(model, Capability::NoAssistantPrefill), "{model}");
            assert_eq!(c.cache_min_tokens(model), None, "{model}");
            assert_eq!(
                c.responses_backend(model),
                ResponsesBackend::Converse,
                "{model}"
            );
            assert_eq!(c.chat_backend(model), ChatBackend::Converse, "{model}");
        }
    }
    // GPT-6.1 Sol must not inherit GPT-6 Sol's entry or vice versa.
    assert!(!"openai.gpt-6.1-sol".contains("openai.gpt-6-sol"));
}

#[test]
fn signed_reasoning_replay_reaches_claude_and_gpt_6_only() {
    // Live 2026-12-01 (Converse, `zai.glm-5` and `deepseek.v3.2`): a replayed
    // `reasoningText.signature` or `redactedContent` is a 400 there. Claude and
    // GPT-6 on Converse return those blocks and get them back.
    let c = caps();
    for model in [
        "global.anthropic.claude-sonnet-5-5",
        "us.anthropic.claude-opus-4-6-v1",
        // An unlisted Claude id gets it from the family catch-all.
        "anthropic.claude-3-haiku-20240307-v1:0",
        "global.openai.gpt-6.1-sol",
        "global.openai.gpt-6-astra",
        "gpt-6.1-sol",
    ] {
        assert!(c.has(model, Capability::SignedReasoningReplay), "{model}");
    }
    for model in [
        "zai.glm-5",
        "deepseek.v3.2",
        "qwen.qwen3-32b-v1:0",
        "us.amazon.nova-pro-v1:0",
        "moonshotai.kimi-k2.5",
    ] {
        assert!(!c.has(model, Capability::SignedReasoningReplay), "{model}");
    }
}

#[test]
fn alias_target_never_consults_the_profile_map() {
    let c = ConfigModelCapabilities::with_profiles(
        ModelCapabilityConfig::default(),
        [("us.vendor.model".to_string(), "vendor.model".to_string())]
            .into_iter()
            .collect(),
    );
    assert_eq!(c.resolve_foundation("us.vendor.model"), "vendor.model");
    assert_eq!(c.alias_target("us.vendor.model"), None);
}

#[test]
fn replace_profiles_swaps_the_map_for_every_clone() {
    let c = ConfigModelCapabilities::new(ModelCapabilityConfig::default());
    let shared = c.clone();
    assert_eq!(
        c.resolve_foundation("global.vendor.new"),
        "global.vendor.new"
    );

    shared.replace_profiles(
        [("global.vendor.new".to_string(), "vendor.new".to_string())]
            .into_iter()
            .collect(),
    );

    assert_eq!(c.resolve_foundation("global.vendor.new"), "vendor.new");
    shared.replace_profiles(HashMap::new());
    assert_eq!(
        c.resolve_foundation("global.vendor.new"),
        "global.vendor.new"
    );
}

/// The effort map GLM and DeepSeek resolve to: thinking is a switch that only
/// `"high"` turns on (live 2026-12-01).
const STRING_SWITCH_EFFORTS: [(&str, &str); 7] = [
    ("none", "none"),
    ("minimal", "none"),
    ("low", "high"),
    ("medium", "high"),
    ("high", "high"),
    ("xhigh", "high"),
    ("max", "high"),
];

#[test]
fn glm_and_deepseek_resolve_the_string_path_and_effort_map() {
    let c = caps();
    for id in [
        "zai.glm-5",
        "us.zai.glm-5",
        "zai.glm-4.7",
        "zai.glm-4.7-flash",
        "deepseek.v3.2",
        "deepseek.v3-v1:0",
        FULL_DEEPSEEK_V3,
    ] {
        assert_eq!(c.reasoning_path(id), ReasoningPath::DeepseekString, "{id}");
        let map = c
            .reasoning_effort_map(id)
            .unwrap_or_else(|| panic!("{id} must resolve an effort map"));
        for (effort, wire) in STRING_SWITCH_EFFORTS {
            assert_eq!(map.get(effort), Some(wire), "{id} {effort}");
        }
    }
}

#[test]
fn glm_5_3_resolves_no_reasoning_and_no_effort_map() {
    // Its own entry precedes `zai.glm`, which would otherwise match it.
    let c = caps();
    for id in ["global.zai.glm-5.3", "us.zai.glm-5.3", "zai.glm-5.3"] {
        assert_eq!(c.reasoning_path(id), ReasoningPath::None, "{id}");
        assert!(c.reasoning_effort_map(id).is_none(), "{id}");
    }
}

#[test]
fn no_reasoning_with_tools_reaches_deepseek_v3_1_only() {
    let c = caps();
    assert!(c.has(FULL_DEEPSEEK_V3, Capability::NoReasoningWithTools));
    assert!(c.has("deepseek.v3-v1:0", Capability::NoReasoningWithTools));
    for id in [
        "deepseek.v3.2",
        "us.deepseek.v3.2",
        "zai.glm-5",
        FULL_OPUS_5,
    ] {
        assert!(!c.has(id, Capability::NoReasoningWithTools), "{id}");
    }
}

#[test]
fn models_without_a_configured_map_resolve_none() {
    let c = caps();
    for id in [
        "some.unknown.model-v1:0",
        FULL_OPUS_4_8,
        FULL_SONNET_4_5,
        "global.openai.gpt-6.1-sol",
    ] {
        assert!(c.reasoning_effort_map(id).is_none(), "{id}");
    }
}

/// DeepSeek V3.2's native tool-call marker (U+FF5C FULLWIDTH VERTICAL LINE).
const DSML_MARKER: &str = "<\u{ff5c}DSML\u{ff5c}function_calls";

#[test]
fn trailing_text_artifacts_come_from_the_first_matching_entry() {
    let c = caps();
    // Every DeepSeek V3 id takes the `deepseek.v3` entry's params, V3.1 too:
    // its own entry only adds a flag.
    for id in [
        "deepseek.v3.2",
        "us.deepseek.v3.2",
        "deepseek.v3-v1:0",
        FULL_DEEPSEEK_V3,
    ] {
        assert_eq!(
            c.trailing_text_artifacts(id),
            vec![DSML_MARKER.to_string()],
            "{id}"
        );
    }
    for id in [
        FULL_OPUS_5,
        FULL_SONNET_4_5,
        FULL_NOVA,
        "zai.glm-5",
        "global.openai.gpt-6.1-sol",
        "some.unknown.model-v1:0",
    ] {
        assert!(c.trailing_text_artifacts(id).is_empty(), "{id}");
    }
}

/// Web search runs on the catalog ids that passed the live survey of
/// 2026-12-01 (us-east-2, the gateway's own loop with AgentCore Web Search, or
/// direct Converse with the gateway's tool for Claude and GPT-6), in both their
/// bare and cross-region forms, and stays off the ones that never searched,
/// searched without answering, or cannot run tools on ConverseStream.
#[test]
fn web_search_capability_matches_the_live_survey() {
    let caps = ConfigModelCapabilities::new(
        crate::config::ModelCapabilityConfig::load("config/models.toml")
            .expect("config/models.toml loads"),
    );
    for id in [
        // Claude
        "global.anthropic.claude-sonnet-5-5",
        "global.anthropic.claude-opus-5-5",
        "global.anthropic.claude-sonnet-5",
        "us.anthropic.claude-opus-5",
        "global.anthropic.claude-haiku-5-5",
        "global.anthropic.claude-fable-5",
        "us.anthropic.claude-fable-5-1",
        "global.anthropic.claude-fable-5-2",
        "global.anthropic.claude-opus-4-8",
        "us.anthropic.claude-opus-4-7",
        "global.anthropic.claude-opus-4-6-v1",
        "global.anthropic.claude-opus-4-5-20251101-v1:0",
        "global.anthropic.claude-sonnet-4-6",
        "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "global.anthropic.claude-haiku-4-5-20251001-v1:0",
        "global.anthropic.claude-opus-5-6",
        "us.anthropic.claude-opus-5-6",
        "global.anthropic.claude-sonnet-5-6",
        "us.anthropic.claude-sonnet-5-6",
        // GPT-6 on Converse
        "global.openai.gpt-6-sol",
        "us.openai.gpt-6-astra",
        "global.openai.gpt-6.1-sol",
        "global.openai.gpt-6.1-terra",
        "global.openai.gpt-6.2-sol",
        "us.openai.gpt-6.2-astra",
        "global.openai.gpt-6.3-astra",
        "us.openai.gpt-6.3-astra",
        "gpt-6.3-astra",
        // Nova 2 Lite
        "global.amazon.nova-2-lite-v1:0",
        "us.amazon.nova-2-lite-v1:0",
        // Qwen3
        "qwen.qwen3-235b-a22b-2507-v1:0",
        "qwen.qwen3-32b-v1:0",
        "qwen.qwen3-coder-30b-a3b-v1:0",
        "qwen.qwen3-coder-480b-a35b-v1:0",
        "qwen.qwen3-next-80b-a3b",
        "qwen.qwen3-vl-235b-a22b",
        // Mistral
        "mistral.mistral-large-3-675b-instruct",
        "mistral.devstral-2-123b",
        "mistral.ministral-3-3b-instruct",
        "mistral.ministral-3-8b-instruct",
        "mistral.ministral-3-14b-instruct",
        // Grok, Nemotron, MiniMax
        "global.xai.grok-4.6",
        "us.xai.grok-4.7",
        "nvidia.nemotron-nano-3-30b",
        "nvidia.nemotron-nano-12b-v2",
        "minimax.minimax-m2.1",
        // GLM, Kimi K3, DeepSeek V3
        "zai.glm-5",
        "zai.glm-4.7",
        "zai.glm-4.7-flash",
        "global.moonshotai.kimi-k3",
        "us.moonshotai.kimi-k3.1",
        "deepseek.v3.2",
        "deepseek.v3-v1:0",
    ] {
        assert!(caps.has(id, Capability::WebSearch), "{id} should search");
    }
    for id in [
        // never called the tool
        "google.gemma-3-4b-it",
        "google.gemma-3-12b-it",
        "google.gemma-3-27b-it",
        "mistral.magistral-small-2509",
        "moonshot.kimi-k2-thinking",
        // searched, but the answer carries a visible <thinking> block (Nova 1)
        // or the next turn is nonsense (Voxtral)
        "us.amazon.nova-micro-v1:0",
        "amazon.nova-lite-v1:0",
        "us.amazon.nova-pro-v1:0",
        "mistral.voxtral-mini-3b-2507",
        "mistral.voxtral-small-24b-2507",
        // searched without a reliable answer
        "moonshotai.kimi-k2.5",
        "minimax.minimax-m2",
        "minimax.minimax-m2.5",
        "global.openai.gpt-6-luna",
        "nvidia.nemotron-super-3-120b",
        "nvidia.nemotron-nano-9b-v2",
        // no tool use on ConverseStream, or no tool use at all
        "us.deepseek.r1-v1:0",
        "us.meta.llama3-3-70b-instruct-v1:0",
        "us.meta.llama4-maverick-17b-instruct-v1:0",
        "us.mistral.pixtral-large-2502-v1:0",
        "us.writer.palmyra-x4-v1:0",
        "us.writer.palmyra-x5-v1:0",
        "writer.palmyra-vision-7b",
        "global.twelvelabs.pegasus-1-5-v1:0",
        // mantle-backed (Bedrock's own web search, not the gateway's)
        "openai.gpt-5.5",
        "openai.gpt-oss-120b-1:0",
    ] {
        assert!(
            !caps.has(id, Capability::WebSearch),
            "{id} should not search"
        );
    }
}
