# AGENTS.md

OpenAI-compatible HTTP gateway for AWS Bedrock. Rust, `axum + tokio + aws-sdk-bedrockruntime`. Crate `bedrock-gateway-rust`, binary `bedrock-gateway`, image `sunerpy/bedrock-gateway-rust`.

`README.md` already documents endpoints, env vars, quick start, and deployment. This file holds only what an agent would otherwise get wrong.

## Verification gate

Run `make check` before any push. It runs, in order:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features --locked -- -D warnings
cargo clippy --all-targets --locked -- -D warnings
cargo test --all-features --locked
```

`--all-features` is the only thing that compiles the `otel` feature; the second clippy compiles the default features, which is what the released binaries and images are built with, including the `cfg(not(feature = "otel"))` arms. `cargo fmt --all` fixes formatting.

- CI (`.github/workflows/ci.yml`) runs `make check` on Linux, `cargo test --locked` on Windows (the release ships an `x86_64-pc-windows-msvc` binary), and `cargo audit`. `CI Success` passes only when all three succeed; it is the one check the `main` ruleset requires. `coverage` is informational and never blocks.
- `make hooks` once per clone points `core.hooksPath` at `.githooks/`, enabling a pre-push hook that runs `make check`. It gates `git push` only — `git commit` stays free for WIP. Passing pre-push implies passing CI's Linux job. `core.hooksPath` is local config and is never inherited by a fresh clone.
- Toolchain is pinned in `rust-toolchain.toml` (1.98.0). The workflows name the same version for `dtolnay/rust-toolchain`; change all of them together. Do not add a `rustup override`.
- Every action in `.github/workflows/` is pinned to a full commit SHA with its tag in a comment; Dependabot (`.github/dependabot.yml`) proposes updates weekly.
- `make fmt` also runs `oxfmt` over TOML when installed, so it can produce unrelated `config/*.toml` diffs. Use `cargo fmt --all` when you only mean Rust.
- `cargo audit` reads `.cargo/audit.toml`, which carries four ignores with a written non-exploitability argument each (legacy `rustls 0.21` / `h2 0.3` pulled transitively by the AWS SDK). Do not delete them to make a red build green. After any `aws-config` / `aws-sdk-*` bump, re-run `cargo tree -i rustls-webpki` and `cargo tree -i h2@0.3.27` and drop an ignore only once its root is gone.
- Release profile sets `panic = "abort"`, but that applies to release only; the test profile still unwinds, so `catch_unwind` in `tests/golden` works.

## Releases

Everything lands on `main` through a squash-merged pull request whose title is a Conventional Commit; nothing is pushed to `main` directly. release-please (`.github/workflows/release.yml`) keeps a release PR open; merging it creates the tag `vX.Y.Z` and a **draft** Release, and the same run verifies the tagged commit, builds and runs the five binaries, attaches them with `SHA256SUMS` and an attestation, writes the git-cliff notes, pushes the image to Docker Hub and ECR Public, publishes the crate, and only then makes the Release public. The two publish jobs run in the `release` environment, which deploys from `main` only. A failure leaves a draft; rebuild it with `gh workflow run release.yml -f tag_name=<tag>`. The release PR is opened by `GITHUB_TOKEN`, so its CI run waits for approval (`gh api -X POST repos/sunerpy/bedrock-gateway-rust/actions/runs/<id>/approve`) before `CI Success` can pass.

- Releases up to 0.18.0 are tagged `bedrock-gateway-rust-vX.Y.Z`; `v0.18.0` also exists as a plain tag on that release's commit so that release-please finds its previous release. Do not delete it.
- `scripts/install.sh` and `scripts/install.ps1` install a release (0.18.0 or later, the first with `SHA256SUMS`) and accept both tag forms.
- `.github/scaffold.json` records the github-project-scaffold `rust` profile; `check-rendered-repo.sh --strict .` passes with the files in its `drift_allow`.

## Where things live

```
src/
  domain/mod.rs      provider-agnostic traits, no AWS types
  openai/            wire schemas: schema.rs (chat), responses_schema.rs, completions_schema.rs
  config/            settings.rs, capabilities.rs, regions.rs, embeddings.rs
  bedrock/           Converse path + mantle_* (raw upstream) + responses_* (second surface)
  server/            auth.rs, state.rs (build_app_state), composite*.rs, routers/mod.rs
config/              models.toml, regions.toml, embeddings.toml, app.toml — all model knowledge
```

Config resolution: an external config file that exists and parses wins over the compile-time embedded default. A missing or unparseable external file falls back to the embedded default — it never degrades to empty config. The Docker image embeds `config/`, so a config-only change needs an image rebuild to reach a container.

Two composite dispatchers pick a backend per request, so a model can be mantle on one surface and Converse on the other:

- `server/composite.rs` — `caps.responses_backend(model)` → `MantleResponsesProvider` or `BedrockResponsesProvider`.
- `server/composite_chat.rs` — `caps.chat_backend(model)` → Converse, native mantle chat, or `ResponsesChatProvider`.

`chat_backend` and `responses_backend` are independent fields and must never cross-contaminate.

Inside `BedrockResponsesProvider`, a request with client-executed tool search (`tool_search` tool or `tool_search_call` / `tool_search_output` items) on a model with the `tool_search` capability skips Converse and goes to InvokeModel. `bedrock/anthropic_messages.rs` converts the same Converse-shaped assembly into a Messages body and maps Messages output back into Converse shapes for the existing mappers and stream state machine, so a new Converse block kind needs a Messages mapping there too. The searched tools are recomputed from history on every request and must stay byte-identical once referenced (prompt cache and preserved-thinking prefix checks). `DISABLE_TOOL_SEARCH=true` turns the lane off.

`BedrockResponsesProvider` also runs web search itself for models with the `web_search` capability (every Claude, Qwen3, Grok 4, GLM, Kimi K3, DeepSeek V3.x, GPT-6 except Luna, Nova 2 Lite, and the passing Mistral, Nemotron and MiniMax models; the flag-only entries at the end of `config/models.toml` list who stays off) (`bedrock/responses_web_search.rs`, plan C2). A request *declares* it when its `X-Weniq-Web-Search` header is `on`, `WEB_SEARCH_BACKEND=agentcore` built a backend and the model has the `web_search` capability (unless the request continues a tool loop whose gateway thinking has no mark: search then starts with the next user message), or when its history already carries the gateway's web search marks; every other request takes the single-call path unchanged. A declared request gets the frozen synthetic `web_search` tool after the client tools and loops on Converse or the tool-search lane: each search step's `toolUse`/`toolResult` blocks travel in a version-2 reasoning envelope (the carrier), every reasoning envelope it emits carries `"ws": 1`, and the loop builds each continuation from its own output items through the replay translation, so the client's next request rebuilds the same prefix. The tool's name, description and schema are frozen (`web_search.rs`); changing them breaks every conversation that declared them. Declaration never depends on the backend switch or the capability, only execution does. A request that sent the header gets it back on the response with the outcome (`on`, `off`, `unavailable` or `deferred`, from `ResponsesProvider::web_search_status`), so a client can show that search did not run.

## Hard rules

**Zero hardcoding.** All model knowledge lives in `config/*.toml`; `.rs` holds only the matching algorithm. Protocol constants (`data: `, `[DONE]`, `chat.completion`, `chatcmpl-`, `finish_reason` values) are fine. Model IDs, name-derived capability flags, context-window magic numbers, and any `if model.contains("...")` are not. If you reach for one, add a capability flag to `config/models.toml` and read it via `ModelCapabilities::has(Capability::...)`.

The single documented exception is `skip_tool_choice_for` in `src/bedrock/provider.rs` (inspects `meta.llama3-1-`). It is annotated in-code and flagged for replacement. Do not add another without the same in-code justification.

**No invented top-level fields.** Bedrock-only features are surfaced through OpenAI's `extra_body` mechanism, parsed via `#[serde(flatten)] extra: HashMap<String, Value>` on `ChatRequest`. Never add a Bedrock concept as a new top-level field on `ChatRequest` / `ChatResponse`.

**One token formula.** `compute_token_usage(input, output, cacheRead, cacheWrite)` in `src/bedrock/tokens.rs` is the only place it lives: `prompt_tokens = input + cacheRead + cacheWrite`, `total_tokens = prompt_tokens + output`, `cached_tokens = cacheRead` only. `cacheWriteInputTokens` folds into `prompt_tokens` and is never a separate wire field. All four render paths (`response.rs`, `stream.rs`, `responses_response.rs`, `responses_stream.rs`) call it — do not re-derive.

**Three reasoning render paths, never unified.**

| Surface | Render |
| --- | --- |
| `/chat/completions` (Converse) | inline `<think>...</think>` inside `content`; `reasoning_content` is `#[serde(skip_serializing)]` and never hits the wire |
| `/responses` | structured `reasoning` item in the `output` array, not wrapped in `<think>` |
| `/chat/completions` (mantle, gpt-oss) | raw passthrough: upstream `delta.reasoning` + per-chunk `obfuscation` survive verbatim, never rewritten to `<think>`, never dropped |

Touching one means verifying the other two are unchanged.

**Raw-lane contract.** Raw lanes return `Result<Option<...>, AppError>`: `Ok(Some(stream))` selects passthrough, `Ok(None)` means unsupported, `Err(e)` preserves the first pre-stream failure and must not trigger a second typed request. The one asymmetry: the raw **chat** lane appends `data: [DONE]\n\n` at the tail (mantle omits it, OpenAI chat clients expect it); the raw **responses** lane does not, and terminates on `response.completed`.

**Responses surface is stateless.** `store` and `previous_response_id` are accepted and ignored. Unknown tool types deserialize into `ResponsesTool`'s `#[serde(other)] Unknown` and hosted server tools with no Bedrock equivalent are silently dropped, never 400 — codex bundles them unconditionally, and a 400 would kill the whole session including the caller's real function tools. The one exception is web search on a request that declares it (`X-Weniq-Web-Search`, see above): the body's hosted `web_search` is still dropped, and the gateway declares and runs its own synthetic tool. A request header, not a body field, because mantle forwards the body verbatim and the "no invented top-level fields" rule is about the body.

**Cache placement.** Auto-injection is default-ON (`enable_prompt_caching`). Order is tools → system → messages, sharing a budget of `max_cache_checkpoints` total points. A model supports caching iff its `config/models.toml` entry has `cache_min_tokens` — config gate, no name inspection. Cache hits need byte-stable prefixes: changing any segment before a `cachePoint` invalidates every later point in that request.

**Logging.** `info` = access log plus business metadata (model, streaming flag, `finish_reason`, token counts). `debug` adds resolved model and target region. At no level are bodies, message content, prompt/completion text, raw token values, or the bearer token ever logged. Use structured `tracing` fields; never `Debug`-print a whole request or response struct. Handler failures: `error!` for 5xx, `warn!` for 4xx, split by `AppError::is_server_error()`.

## Adding a model

Config only, no `src/` edits. Append to `config/models.toml`:

```toml
[[model]]
match = "provider.model-id"                 # prefix or exact
capabilities = ["TemperatureToppConflict"]  # zero or more Capability variants
[model.params]
max_tokens = 8192
context_window = 200000
# cache_min_tokens = 1024        # presence enables prompt caching
# reasoning_path = "BudgetTokens"
# reasoning_effort_map = { medium = "high" }  # effort name → string the model takes; unlisted levels verbatim
# trailing_text_artifacts = ["<marker>"]  # literal strings cut from the end of a text block (Converse render paths)
# responses_backend = "mantle"   # /responses via mantle upstream
# chat_backend = "mantle"        # /chat/completions via mantle upstream (raw)
# chat_backend = "responses"     # /chat/completions via the Responses adapter
# available_regions = ["us-east-2"]  # absent = everywhere; non-empty = per-request 400 elsewhere
```

`[[alias]]` entries must sit **above the first `[[model]]`** — a TOML positional constraint, not a style preference. Cross-region routing goes in `config/regions.toml`; embedding models in `config/embeddings.toml` with a `family`.

Mantle upstream URLs come from `MANTLE_BASE_URL_TEMPLATE` (default `.../openai/v1`, responses) and `MANTLE_CHAT_BASE_URL_TEMPLATE` (default `.../v1`, **no** `/openai` prefix — the routes genuinely differ). `{region}` is substituted with `AWS_REGION` at call time.

Startup degrades rather than fails: a mantle-backed model with no `bedrock_api_key` (`AWS_BEARER_TOKEN_BEDROCK` / `BEDROCK_API_KEY`), or `DISABLE_MANTLE=true`, disables only those models with a WARN. Region mismatches WARN at boot and 400 per request. The gateway still starts and every other model keeps working.

## Tests

Unit tests are sidecar files, not inline modules: `foo.rs` ends with `#[cfg(test)] #[path = "foo_tests.rs"] mod tests;` and the tests live in `foo_tests.rs`. There are 37 such files. Follow the pattern; do not add an inline `mod tests`.

Golden record/replay lives in `tests/golden/`, fixtures under `fixtures/<group>/<case>/` (`translation`, `response`, `streaming`, `responses_*`, `embeddings`). Helpers in `harness.rs`: `assert_semantic_eq`, `assert_semantic_eq_with`, `assert_stream_eq`. Assertions are semantic, not byte-equal, so field ordering can drift. Add a fixture alongside any new translation path. Runs offline in CI with no AWS credentials.

Live integration tests are `#[ignore]`d and env-gated (`src/bedrock/cache_tests.rs`, `src/bedrock/models_tests.rs`, and for web search `src/bedrock/agentcore_search_tests.rs` and `src/bedrock/responses_web_search_tests.rs`):

```bash
BEDROCK_INTEGRATION=1 AWS_PROFILE=<your-profile> cargo test -- --ignored   # needs real Bedrock access in us-east-2
```

The web search tests pin us-east-2 for Bedrock and AgentCore in code, but `AppSettings::load()` and the SDK read a bare `AWS_REGION`, so unset it (and stray key variables) when running them: `env -u AWS_REGION -u AWS_DEFAULT_REGION -u AWS_ACCESS_KEY_ID -u AWS_SECRET_ACCESS_KEY -u AWS_SESSION_TOKEN -u AWS_BEARER_TOKEN_BEDROCK -u BEDROCK_API_KEY BEDROCK_INTEGRATION=1 AWS_PROFILE=<profile> cargo test --lib web_search -- --ignored`. The Bedrock clients send a bearer token from `AWS_BEARER_TOKEN_BEDROCK` instead of signing with the profile; a token meant for another endpoint makes every Bedrock call fail with `Authorization header requires 'Credential' parameter`, so unset it unless it is a Bedrock API key of the profile's account. AgentCore takes SigV4 only, so the profile needs IAM credentials either way.

Coverage is tracked but never blocking: `make coverage`, `make coverage-html`, `make coverage-lcov`. Target 95%; see `docs/coverage.md`.

Transient Bedrock 503/500 in CI: retry. Before re-running a task that may already have committed, check `git status` and `git log` first.

## Conventions

- **Commits:** Conventional Commits with an English, imperative subject and no scope — `feat: add Nova embedding support`, `fix: map streaming finish_reason`.
- **Three unrelated auth directions.** Client → gateway is `API_KEY` / `API_KEY_SECRET_ARN` / `API_KEY_PARAM_NAME`, resolved SSM → Secrets Manager → env, enforced in `server/auth.rs` (`AppSettings::api_key`). Gateway → Bedrock is `AWS_BEARER_TOKEN_BEDROCK` / `BEDROCK_API_KEY` with SigV4 fallback, injected in `bedrock::client::build_aws_config` (`AppSettings::bedrock_api_key`). Gateway → AgentCore Web Search (`WEB_SEARCH_BACKEND=agentcore`) is always SigV4 from the default credential chain (task role, execution role, IRSA, profile), signed in `bedrock::agentcore_search`; the Bedrock API key never reaches it. Never conflate them.
- **Env vars:** both `APP_`-prefixed and bare Python-parity names are accepted; bare names win. Allow-list is `apply_bare_env_overrides` in `src/config/settings.rs`.
- **Lambda:** never set `AWS_REGION` in the Lambda environment — reserved variable, cfn-lint `E3663`. The runtime injects it.
- **Docs layout:** root holds only `README.md` and `AGENTS.md`. Community files (CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, PR template) live in `.github/`; README_CN stays in `docs/readme/`; deployment guides go under `docs/deploy/`. Do not add `.md` files to the root.
- **axum stays.** actix-web was evaluated and rejected (SSE path is axum-native, `FromRequestParts`/`IntoResponse` encode the 401-vs-405 error contract, graceful shutdown is built in; the service is IO-bound). Closed decision — reopen only with a benchmark showing axum as the bottleneck.

## Deeper reference

- `docs/caching-and-reasoning.md` — per-model `cache_min_tokens`, reasoning budget ratios, cross-region inference profiles, config precedence.
- `docs/openai-protocol-compatibility.md` — streaming contract per surface, tool handling audit, required regression matrix.
- `docs/gpt-responses-chat-adapter.md` — Responses→Chat adapter, stateless reasoning + tool replay, stream ordering.
- `docs/chat-reasoning-tool-replay-incident.md` — `rsc_v1` / `CHAT_REASONING_CAPSULE_*` keyring incident history.
- `docs/deploy/` — docker, ecs, lambda, migration guides. `docs/coverage.md` — coverage policy.
