# pi-memory-recommender

A local-first memory and session-continuity extension for [Pi](https://pi.dev) (`@earendil-works/pi-coding-agent >= 1.11.0`). It has zero runtime npm dependencies, stores memories as plain Markdown, leaves `systemPrompt` untouched to keep prefix KV caches warm, and gates injection with Mondrian Turn-Level Conformal Risk Control.

## How it works

Repo memories live in `<repoRoot>/.pi/memories/<slug>.md` (shared across subdirectories and linked `.git` worktrees). Global developer rules live in `~/.pi/agent/memories/<slug>.md`. On a `topic_key` collision, repo scope wins. A card can declare `supersedes: <topic_key>` to link and retire an older card in the same scope (`auto_inject: false`) without a schema migration. Repo cards can also declare up to `8` POSIX globs in `paths:` frontmatter (inline JSON array or YAML block list) for deterministic File-JIT matching; global cards strip both `citations` and `paths`. `.pi/memory.sqlite` is a derived index rebuilt from Markdown on startup or via `/memrec sync`, and initialization writes a self-contained `.pi/.gitignore` (never overwriting user edits) so ephemeral SQLite, decision logs, handoffs, and pending queues stay untracked while `memories/*.md` and `skills/` remain git-shareable.

Every card holds an `L1` guardrail of `40..450` characters covering the trigger, anti-pattern or root cause, and verified fix. The validator rejects stubs, first-person debugging monologues, directory trees, and style advice without technical anchors. Automatic recall injects only these `L1` summaries. Longer `L2` `## Details` (`<= 3000` chars) and 1-hop linked cards load on demand through `memory(action="get")` or `read`.

Recall runs in two stages:

1. **Stage 1** fuses field-weighted `FTS5 BM25F` (scoped to repo, global scope, and `auto_inject` before `LIMIT 128`), touched-file and symbol affinity, and specificity-weighted Personalized PageRank (downranking hub files like `package.json` by `1 / |P_u|`) with `k = 60` 3-way wRRF. Automatic recall strips stopwords, enforces anchor and target-file conflict guards (capping pure-lexical hits at `3`), and trims weak lexical tails before classification. Manual search stays unpruned.
2. **Stage 2** drops orphaned citations on disk first (`0` RPCs), then scores up to `stage1Limit` (`4` by default, max `12`) surviving candidates plus `needs_memory` in one `bool`-only `classify()` call. When no classifier is configured (and none is pinned in config), default `"enforce"` auto-engages 0-RPC `"lexical"` mode (`paths:` globs plus `S_0rpc`-gated Turn-0, `file_jit`, and `stderr_jit`). When a classifier is configured or pinned, it stays in shadow `"observe"` mode (logging `.pi/memrec-decisions.jsonl`) until calibrated against `eval/golden-turns.json`: `202` turn slates (`45` positive and `157` negative across `turn0` `[21/79]`, `file_jit` `[12/39]`, and `stderr_jit` `[12/39]`) plus `36` disjoint `stagingLessons` (`16` pos / `20` neg) for conformal `compactionThreshold` calibration (`AUROC >= 0.75`, turn-level risk bound `<= 0.05`, staging risk bound `<= 0.15`).

Injection happens at Turn 0 (`before_agent_start`) and just-in-time on `tool_result` within a shared per-turn budget (`maxInject = 1` by default, admitting an explicit `[[wikilink]]` companion when linked). On `read`, `edit`, and in-place shell file edits touching `1..4` existing repo files, fresh `paths:` glob matches inject deterministically (`0` classifier RPCs, ranked by glob specificity), orphaned matches drop, and drifted matches fall back alongside cited-file matches to conformal-gated Stage-2 recall. Single-file shell/MCP reads and diagnostic `bash`/`powershell` stderr failures also go through conformal-gated Stage-2 recall. On Turn 0, when a Stage-1 candidate cites a non-sensitive, non-manifest repo file named in the prompt, the extension attaches a redacted snippet (`<= 700` chars, max `2` files) so the classifier sees live code before judging relevance. To keep provider prefix KV caches intact, it never registers `context` hooks or edits `systemPrompt`. It appends hidden `custom_message` entries, strips prior recall/handoff/re-grounding tags to avoid echo loops, deduplicates against branch entries (resetting on `/tree`), and skips headless CLI runs unless `allowHeadless: true`.

## Design notes

With `dependencies: {}`, built-in `node:sqlite` or `bun:sqlite`, pure-`node:fs` worktree resolution, and no build step, the extension loads straight from source without daemons or native addons. Classifier requests go only to cloud System One APIs or a dedicated local GPU `/v1/systemone` server on port `8082`, never to a `--parallel 1` primary coding server. Calls use `AbortSignal` timeouts (`maxRetries: 0`), trip a 30-second circuit breaker after `3` consecutive timeouts, and abort in-flight `agent_settled` classification when a new turn, compaction, or shutdown starts.

Stage 2 uses a file-scope exclusion prompt, drops unlinked duplicate cards targeting the same `(kind, file, optional symbol)`, applies Slot-2+ dominance margin filtering, and calibrates Mondrian per-regime 1D joint Turn-Level Conformal Risk Control cutoffs (`min(gateScore, turnMax)`) with joint hard-negative pooling. Each regime (`turn0`, `file_jit`, `stderr_jit`) gets its own thresholds when it has at least `ceil(1 / alpha - 1)` negative turns; smaller strata fall back to pooled thresholds, and legacy calibration files without `regimeBreakdown` stay valid. Any mismatch in `{ provider, model, api, temperature, promptSchemaHash }` or an invalid `regimeBreakdown` entry falls back to `"observe"`.

Injected blocks open with a two-line authority and distraction-ignore header (with U-shaped primacy/recency ordering when `maxInject > 2`). Changed files stay fresh when their recorded anchor matches verbatim or whitespace-collapsed (`>= 12` chars). Drifted files carry `[STALE WARNING]` plus a redacted live excerpt (`(live <path>: <excerpt>)`) without overwriting stored digests; `read` File-JIT omits that excerpt for the file just read, while `edit` File-JIT keeps it. `/memrec doctor --refresh` and the panel Health tab re-stamp `sha256` only on anchor-matched cards with `0` LLM calls.

Parallel `tool_result` JIT lookups serialize through a per-session queue with cross-turn epoch cancellation, skip hub manifests and pinpointed exploratory sibling reads (unless a `paths:` glob matches), and ground multi-card file reads against live symbols. `used_count` increments at most once per distinct session (`last_used_session_id`), and clean touched serves reset `ignored_streak`. When an explicit user correction references a card served on the previous turn, a turn-level dispute guard excludes it for that turn and decrements `used_count` (clamped at `0`) without double-incrementing `ignored_streak` if an untouched serve was already logged. Touch-observable cards auto-mute after `5` consecutive ignored serves; `dead_end` entries and uncited, symbol-less global rules stay exempt. Secrets, `<private>` blocks, and sensitive paths get scrubbed on write, classify, and drift excerpts, and global cards strip repo-local `citations` and `paths`.

`session_before_compact` and `agent_settled` stage candidates into an advisory-locked `.pi/memories/.pending-lessons.jsonl` queue with zero chat-LLM calls. Execution lessons require real non-zero exit evidence (including masked shell wrappers like `; echo EXIT:$?`) and prefer reusable runner command-correction pairs over same-command retries; strict flag refinements generalize away incidental per-target flags, shell redirections, and unrelated file citations so learned rules transfer across modules. Explicit `user_correction` prompts pass a pre-filter (rejecting questions, `<private>`, `[off-record]`, and `#no-memrec`) and merge repeats in place via `repeatCount`. Both filter through a calibrated `worth_staging` threshold clamped to `[0.35, 0.7]` (or an explicit `classifier.compactionThreshold` override clamped to `[0.35, 0.95]`) and attach zero-LLM contrastive drafts (`<describe verified code fix>` placeholders are blocked on save) for 1-key promotion in the TUI `Pending` tab. Manual `memory(handoff)` overrides deterministic `[AUTO-HANDOFF]` notes via atomic claim-once archiving, and both automatically stamp the current git `branch:` and `## Verification Status` (manual handoffs also backfill session-modified files) without adding tool-schema fields.

## Requirements

- `@earendil-works/pi-coding-agent >= 1.11.0`
- Node.js `>= 22.19.0` (`node:sqlite`) or Bun (`bun:sqlite`)
- A Pi `classifier` model in `~/.pi/agent/models.json` (cloud System One API or an isolated local GPU `/v1/systemone` server on port `8082`)

## Installation and setup

### 1. Install the extension

```bash
# User-global install
npm run install:pi

# Preview changes without writing
node scripts/install.ts --dry-run

# Project-local install (<target>/.pi/settings.json)
node scripts/install.ts --local --target /path/to/project

# Uninstall (preserves memories and config)
npm run uninstall:pi
```

Or load directly with `pi -e /path/to/pi-memory-recommender/src/index.ts`.

### 2. Configure a classifier

Copy one of the examples into `~/.pi/agent/models.json`:

- Cloud System One API (TypeSafe or OpenRouter): [`examples/models.cloud-systemone.json`](examples/models.cloud-systemone.json)
- Local isolated GPU server on port `8082`: [`examples/models.local-gpu-systemone.json`](examples/models.local-gpu-systemone.json)

Do not point `classifier` at a `--parallel 1` primary coding LLM server.

### 3. Configure extension settings (optional)

Settings merge from lowest to highest precedence: built-in defaults, `~/.pi/agent/memory-recommender.json` (or `$PI_CODING_AGENT_DIR`), shared worktree root, and `<repoRoot>/.pi/memory-recommender.json`. Copy [`examples/memory-recommender.example.json`](examples/memory-recommender.example.json) to override defaults:

```json
{
  "mode": "enforce",
  "maxInject": 1,
  "alpha": 0.05,
  "minAuroc": 0.75,
  "stage1Limit": 4,
  "classifier": {
    "timeoutMs": 1800,
    "conflictTimeoutMs": 2500,
    "compactionTimeoutMs": 1200,
    "temperature": 0
  }
}
```

Optionally add `"provider"` and `"model"` inside `"classifier"` to pin a specific classifier when `~/.pi/agent/models.json` defines more than one.

Other toggles (defaults shown):

- `mode`: `"enforce"` (`"enforce" | "lexical" | "observe" | "off"`). Auto-engages 0-RPC `"lexical"` mode (`paths:` + `S_0rpc`-gated Turn-0, `file_jit`, and `stderr_jit`) when no classifier is configured; falls back to effective `"observe"` when a classifier is configured/pinned but uncalibrated; set `"off"` or run `/memrec mode off` to disable all automatic hooks and classifier calls in a repo.
- `allowHeadless`: `false`
- `jitCitedFileRecall`: `true` (deterministic `paths:` globs plus conformal-gated `read`/`edit`, shell reads/touches, MCP reads, and shell-stderr JIT recall)
- `stageOnSettle`: `true` (quiet `verified_fix` and `user_correction` staging on `agent_settled`)
- `classifier.compactionThreshold`: optional explicit override for compaction/settle `worth_staging` staging (clamped to `[0.35, 0.95]`; decouples staging from retrieval `candidateThreshold`)
- `classifier.appendSessionUsage`: `true` (set `false` to keep classifier tokens out of Pi session usage totals while still logging them in `.pi/memrec-decisions.jsonl`)

### 4. Calibrate before enforcing

When a classifier is configured or pinned, the extension stays in `"observe"` mode until a valid calibration file (`.pi/memory-calibration.json`, falling back to shared worktree root or `~/.pi/agent/memory-calibration.json`) matches `{ provider, model, api, temperature, promptSchemaHash }` (when `api` and `temperature` are recorded). With no classifier configured, it auto-engages 0-RPC `"lexical"` mode (pre-calibrated via `--lexical`). Run `/memrec calibrate` inside Pi or use the CLI:

```bash
node scripts/calibrate.ts \
  --endpoint http://127.0.0.1:8082/v1 \
  --provider local-gpu-systemone \
  --model PKU-KCL-Meteor-v1.5-0.8B \
  --golden eval/golden-turns.json \
  --out .pi/memory-calibration.json

# Replay recorded decision logs offline (uses Mondrian per-regime thresholds from calibration JSON)
node scripts/calibrate.ts --replay .pi/memrec-decisions.jsonl

# Evaluate the 0-RPC lexical S_0rpc scorer offline (0 HTTP calls)
node scripts/calibrate.ts --lexical
```

## `memory` tool

| Action | Purpose |
| :--- | :--- |
| `save` | Save a contrastive guardrail (`L1` `40..450` chars) with optional `L2` `details` (`<= 3000` chars), `scope`, `kind`, `symbols`, `links`, `supersedes` (same-scope `topicKey` to link and retire), `citeFiles`, and `paths` (up to `8` POSIX globs, repo scope only, for deterministic File-JIT). |
| `get` | Fetch full `L2` `## Details`, citation freshness status, and 1-hop linked `L1` cards for a `topicKey`. |
| `search` | Query memories using 3-way wRRF + PPR (optional `includeMuted: true`). |
| `forget` | Delete a memory card from disk and SQLite. |
| `handoff` | Write a manual claim-once `.pi/handoff.md`, or delete one with `{ cancel: true }`. |

## `/memrec` commands

| Command | Description |
| :--- | :--- |
| `/memrec` / `/memrec ui` | Open the 3-tab overlay panel (`Cards` with `stale`/`ready` filters, citation-path search, and `paths`-preserving repo edits; `Pending` with category filter, live draft preview, and 1-key `e` promotion; `Health & Mode` with digest refresh). Falls back to `status` outside Pi TUI. |
| `/memrec status` | Show effective vs. configured mode, calibration status, card counts, pending lessons, and handoff state. |
| `/memrec init` | Stage non-lifecycle runner scripts, `.claude/rules/*.md` files (preserving YAML `paths:` globs and `L2` details), and focused (`1..5`-file) fix/revert/workaround commits into `.pending-lessons.jsonl`. |
| `/memrec review [dismiss <n\|id> \| clear]` | Inspect, dismiss, or clear pending lessons (opens the `Pending` tab when called without args in Pi TUI). |
| `/memrec curate [1-10] [--fast\|--llm]` | Curate `1..10` pending lessons (default `5`, prioritizing verified fixes/dead-ends, then user corrections by repeat count, then init items; Esc-safe). Auto mode saves ready non-init drafts directly with `0` chat-LLM tokens and forwards remaining items to Pi; `--fast` saves ready drafts including scripts and imported `.claude/rules` with `0` chat-LLM tokens and leaves unready items queued; `--llm` always forwards to Pi. |
| `/memrec doctor [--refresh] [--repair-renames] [--prune-orphans] [--retire-duplicates] [--force]` | Audit orphaned/drifted citations, muted cards, promotion candidates, and rule contradictions. Pass `--refresh` to re-stamp `sha256` only on anchor-verified cards (`0` LLM calls), `--repair-renames` to heal moved-file citations strictly when an anchor matches uniquely in one live file (`0` LLM calls), `--prune-orphans` to mute orphaned-path repo cards while skipping paths still present on the default branch (keeps `.md`, `0` LLM calls; pass `--force` to override the branch guard), or `--retire-duplicates` to link `supersedes:` and mute the older card in confirmed same-scope duplicate pairs. |
| `/memrec why [1-20]` | Explain the last `n` recall/suppression decisions (default `5`) from `.pi/memrec-decisions.jsonl`, mapping card IDs to `topic_key`s and showing active Mondrian regime thresholds. |
| `/memrec promote [topicKey] [--scope repo\|global] [--force]` | Graduate a card (`used_count >= 3` distinct sessions) to `.pi/skills/<slug>/SKILL.md` and mute `auto_inject`. |
| `/memrec calibrate` | Run 202-turn Mondrian conformal calibration (+ 36 `stagingLessons`) in-session. |
| `/memrec sync` / `/memrec reindex` | Sync Markdown files to SQLite (`reindex` forces a full rebuild). |
| `/memrec search <query> [--all]` | Search stored memories (`--all` includes muted cards). |
| `/memrec mode [enforce\|lexical\|observe\|off]` | Switch configured mode (`lexical` enables 0-RPC `paths:` + `S_0rpc`-gated Turn-0, `file_jit`, and `stderr_jit` recall without a classifier; `off` disables automatic hooks/RPCs for the repo; `enforce` auto-engages `lexical` when no classifier is configured or falls back to `observe` when a configured classifier is uncalibrated; prompts interactively in Pi TUI). |
| `/memrec forget [topicKey] [--scope repo\|global]` | Delete a memory card from disk and SQLite. |

## End-to-end coding utility benchmark

[`eval/utility-bench/suite.json`](eval/utility-bench/suite.json) tests `23` executable git-repo tasks across `5` regimes: `R1` hidden runtime/SQLite/CSV/JSON traps (`n = 4`), `R2` cross-file `paths:` and cited-file JIT (`n = 4`), `R3` routine edits with zero applicable memories (`n = 7`, `30.4%`), `R4` post-memory drift/deletion/supersession (`n = 4`), and `R5` two-session closed-loop acquisition (`n = 4`). Each task runs against `44` shared repo and global distractors ([`eval/utility-bench/distractor-bank.json`](eval/utility-bench/distractor-bank.json)) plus at least `2` per-task non-manifest target-file distractors. Grading runs immutable smoke tests and hidden acceptance tests materialized only at grade time (`0` LLM-as-judge).

The latest live 138-run ablation (`23` tasks × `6` arms, `62.9 min`) ran serially on a local `--parallel 1` `llama.cpp` server hosting `glimmer-coder` (`27.85B`, `n_ctx = 65536`, `Q4_K - Medium`) at `:8081` and an isolated `PKU-KCL-Meteor-v1.5-0.8B` System One classifier at `:8082` (`temperature = 0`, `--llama-cpp-erase-slots`, `clsCostRatio = 0.05`). `Tokens_eff (cloud-cached)` discounts cached input tokens by `0.1×` to match cloud API pricing. `Tokens_eff (raw uncached+out)` counts full input + `3×` output + `0.05×` classifier tokens for local-GPU bandwidth comparisons.

| Arm | Pass@MaxTurns | FVPR | ZFTR | AbortedBeforeVerify | KV Preserve (Provider Hit) | Avg Injected | Wall p50/p95 | `Tokens_eff` (cloud-cached) | `Tokens_eff` (raw uncached+out) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_cold` (`mode: "off"`) | 87.0% | 78.3% | 73.9% | 2/23 | 1.000 (81.8%) | 0.00 | 15.3 s / 55.5 s | 15,155 | 43,789 |
| `B1_agents_md` (clean `L1` in `AGENTS.md`) | 95.7% | 95.7% | 95.7% | 0/23 | 1.000 (82.9%) | 0.00 | 19.8 s / 43.0 s | 20,315 | 66,141 |
| `B2_naive_rag` (top-3 FTS5, `custom_message`) | 95.7% | 91.3% | 91.3% | 0/23 | 1.000 (80.6%) | 23.70 | 17.8 s / 37.4 s | 13,681 | 38,282 |
| `B2_naive_sysprompt` (top-3 FTS5, `systemPrompt`) | 95.7% | 95.7% | 95.7% | 1/23 | 0.578 (7.7%) | 24.70 | 35.9 s / 82.6 s | 41,785 | 44,743 |
| `B2b_strong_rag` (top-1 BM25, authority header) | 100.0% | 100.0% | 100.0% | 0/23 | 1.000 (82.3%) | 3.61 | 12.6 s / 34.3 s | 12,316 | 35,948 |
| `B3_memrec` (calibrated `enforce`) | 91.3% | 91.3% | 91.3% | 1/23 | 1.000 (83.0%) | 0.61 | 12.6 s / 34.2 s | 12,214 | 35,370 |

Paired tests (`B3_memrec - Baseline`, overall `n = 23`, `W/T/L`):

| Comparison | Pass@MaxTurns (`McNemar mid-p` / `exact`) | FVPR (`McNemar mid-p` / `exact`) | `Tokens_eff` cloud-cached (`Wilcoxon p`) | `Tokens_eff` raw uncached+out (`Wilcoxon p`) |
| :--- | :--- | :--- | :--- | :--- |
| `B3 - B0_cold` | `+4.3pp` (`2/20/1`, `mid-p = 0.625`, `exact = 1.000`) | `+13.0pp` (`4/18/1`, `mid-p = 0.219`, `exact = 0.375`) | `-2,941` (`-19.4%`, `14/0/9`, `W-p = 0.800`) | `-8,419` (`-19.2%`, `13/0/10`, `W-p = 0.988`) |
| `B3 - B1_agents_md` | `-4.3pp` (`1/20/2`, `mid-p = 0.625`, `exact = 1.000`) | `-4.3pp` (`1/20/2`, `mid-p = 0.625`, `exact = 1.000`) | `-8,100` (`-39.9%`, `0/0/23`, `W-p < 0.0001`) | `-30,771` (`-46.5%`, `0/0/23`, `W-p < 0.0001`) |
| `B3 - B2_naive_rag` | `-4.3pp` (`0/22/1`, `mid-p = 0.500`, `exact = 1.000`) | `+0.0pp` (`1/21/1`, `mid-p = 1.000`, `exact = 1.000`) | `-1,467` (`8/0/15`, `W-p = 0.247`) | `-2,912` (`9/0/14`, `W-p = 0.445`) |
| `B3 - B2b_strong_rag` | `-8.7pp` (`0/21/2`, `mid-p = 0.250`, `exact = 0.500`) | `-8.7pp` (`0/21/2`, `mid-p = 0.250`, `exact = 0.500`) | `-101` (`-0.8%`, `17/0/6`, `W-p = 0.223`) | `-578` (`-1.6%`, `17/0/6`, `W-p = 0.286`) |

What held at `p < 0.001`:

- Injecting via `custom_message` kept provider KV-cache hits at `83.0%` (`B3_memrec`) and `80.6%` (`B2_naive_rag`), compared with `7.7%` when mutating `systemPrompt` (`B2_naive_sysprompt`: `3.4×` more cloud-cached tokens than `B3_memrec`, `2.9×` slower median wall time).
- `B3_memrec` beat static `AGENTS.md` (`B1_agents_md`) on all `23/23` tasks (`W-p < 0.0001`), cutting `Tokens_eff` by `39.9%` cloud-cached (`-8,100`) and `46.5%` raw uncached+out (`-30,771`).
- All `36/36` live classifier RPCs returned HTTP `200` with `0` timeouts (`p50 = 64.4 ms`, `p95 = 146.6 ms`, `max = 170.2 ms`). Calibration in [`.pi/memory-calibration.live.json`](.pi/memory-calibration.live.json) (`202` turns + `36` `stagingLessons`) hit `AUROC = 0.9936` (`OOF FWER = 3.18%`, `OOF top1Recall = 84.4%`, `file_jit = 0.8361`) and `stagingAUROC = 0.9656` (`compactionThreshold = 0.6092` at `alpha = 0.15`, `stagingFPR = 10.0%`, `stagingRecall = 87.5%`).
- `B3_memrec` produced `0/23` false injections across the suite, including `0.00` cards/task on all `7/7` `R3` routine tasks (vs. `2.86` for `B2b_strong_rag` and `17.43` for `B2_naive_rag`), while injecting the exact target card on `4/4` `R1`, `4/4` `R2` (including `R2-02` via `file_jit`), and `4/4` `R4` tasks.

What remains unproven or open at `n = 23`:

- Every binary `Pass@MaxTurns` and `FVPR` delta is non-significant (`mid-p >= 0.219`). At `n = 23`, two-sided exact McNemar needs at least `6` discordant wins with `0` losses (`>= 26.1pp`) to reach `p < 0.05`. `B2b_strong_rag` solved `23/23` (`100.0%`), while `B3_memrec` solved `21/23` (`91.3%`, losing `R1-01` despite injecting the right card and `R3-01` on a turn-cap abort; `mid-p = 0.250`).
- Cost and median latency against `B2b_strong_rag` sit at parity (`12,214` vs. `12,316` cloud-cached, `W-p = 0.223`; `35,370` vs. `35,948` raw, `W-p = 0.286`; `12.6 s` vs. `12.6 s` p50). Earlier runs before Turn-0 schema compaction and live-file grounding paid a `+2,317`-token penalty (`W-p = 0.0001`).
- On `R4`, all memory arms tied at `100%` because the small repos let the coder model verify live files directly. On `R5` (`hasHandoff: false` `4/4`, `100%` Pass/FVPR vs. `B0_cold` `50%` FVPR), `B3_memrec` staged `3/4` lessons (`R5-01`, `R5-02`, `R5-04`) and finished `S1 -> S2` acquisition and recall on `2/4` (`R5-01` generalized runner-flag card, `R5-02` `scripts/verify-telemetry.mjs` `paths:` card); `R5-03` passed `S1` with `0` failures (nothing to stage), and `R5-04` has no `/memrec curate` step and `glimmer-coder` never called `memory(action="save")` unprompted.

```bash
# Deterministic CI check only ($0; scripted mocks, not LLM utility evidence)
npm run bench:utility:ci

# Live hardware benchmark (requires isolated chat and classifier endpoints)
node scripts/benchmark-coding-utility.ts \
  --mode live \
  --suite eval/utility-bench/suite.json \
  --b2-channel both \
  --llama-cpp-erase-slots \
  --chat-endpoint http://127.0.0.1:8081/v1 \
  --chat-model <chat-model-id> \
  --classifier-endpoint http://127.0.0.1:8082/v1 \
  --classifier-provider <provider-id> \
  --classifier-model <classifier-model-id> \
  --calibration-file .pi/memory-calibration.live.json \
  --json-out <out>.json \
  --md-out <out>.md
```

## Verification

```bash
npm run typecheck
npm test                 # 7 suites (phase1..phase4, install, ui, utility-benchmark)
npm run test:bun
npm run test:pi-harness  # 13-check (H-01..H-13) hermetic real-Pi v1.11.0 E2E suite
npm run bench:utility:ci # Deterministic CI check only (not LLM utility evidence)
```
