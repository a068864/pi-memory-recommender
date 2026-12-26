# pi-memory-recommender

A local-first memory and session-continuity extension for [Pi](https://pi.dev) (`@earendil-works/pi-coding-agent >= 1.11.0`). It has zero runtime npm dependencies, stores memories as plain Markdown, leaves `systemPrompt` untouched to preserve prefix KV caches, and gates injection with Mondrian Turn-Level Conformal Risk Control.

## How it works

Repo memories live in `<repoRoot>/.pi/memories/<slug>.md` (shared across subdirectories and linked `.git` worktrees), and global developer rules live in `~/.pi/agent/memories/<slug>.md`. On a `topic_key` collision, repo scope wins. A card can declare `supersedes: <topic_key>` to link and retire an older card in the same scope (`auto_inject: false`) with no schema migration. Repo cards can also declare up to `8` POSIX globs in `paths:` frontmatter (inline JSON array or YAML block list) for deterministic File-JIT matching; global cards strip both `citations` and `paths`. `.pi/memory.sqlite` is a derived index rebuilt from Markdown on startup or via `/memrec sync`.

Every card stores a compact `L1` guardrail of `40..450` characters covering the trigger, anti-pattern or root cause, and verified fix. The validator rejects stubs, first-person debugging monologues, directory trees, and style advice without technical anchors. Automatic recall injects only these `L1` summaries. Longer `L2` `## Details` (`<= 3000` chars) and 1-hop linked cards load on demand through `memory(action="get")` or `read`.

Recall runs in two stages:

1. **Stage 1** fuses field-weighted `FTS5 BM25F` (scoped to the repo, global scope, and `auto_inject` before `LIMIT 128`), touched-file and symbol affinity, and specificity-weighted Personalized PageRank (downranking hub files like `package.json` by `1 / |P_u|`) with `k = 60` 3-way wRRF. Automatic recall strips stopwords, enforces anchor and target-file conflict guards (capping pure-lexical hits at `3`), and trims weak lexical tails before classification while leaving manual search unpruned.
2. **Stage 2** drops orphaned citations on disk first (`0` RPCs), then scores up to `stage1Limit` (`4` by default, max `12`) surviving candidates plus `needs_memory` in one `bool`-only `classify()` call. New installs stay in shadow `"observe"` mode (logging `.pi/memrec-decisions.jsonl`) until calibrated against `eval/golden-turns.json` (`188` turn slates: `31` positive and `157` negative across `turn0` `[21/79]`, `file_jit` `[5/39]`, and `stderr_jit` `[5/39]`; `AUROC >= 0.75`, turn-level risk bound `<= 0.05`).

Injection happens at Turn 0 (`before_agent_start`) and just-in-time on `tool_result` within a shared per-turn budget (`maxInject = 1` by default, admitting an explicit `[[wikilink]]` companion when linked). On `read`, `edit`, and in-place shell file-mutation commands touching `1..4` existing repo files, fresh `paths:` glob matches inject deterministically (`0` classifier RPCs, ranked by glob specificity), orphaned matches are dropped, and drifted matches fall back alongside cited-file matches to conformal-gated Stage-2 recall. Single-file shell/MCP reads and diagnostic `bash`/`powershell` stderr failures also go through conformal-gated Stage-2 recall. To preserve provider prefix KV caches, the extension never registers `context` hooks or edits `systemPrompt`. It appends hidden `custom_message` entries, strips prior recall/handoff/re-grounding tags to avoid echo loops, deduplicates against branch entries (resetting on `/tree`), and skips headless CLI runs unless `allowHeadless: true`.

## Design notes

With `dependencies: {}`, built-in `node:sqlite` or `bun:sqlite`, pure-`node:fs` worktree resolution, and no build step, the extension loads straight from source with no daemons or native addons. Classifier requests go only to cloud System One APIs or a dedicated local GPU `/v1/systemone` server on port `8082`, never a `--parallel 1` primary coding server. Calls use `AbortSignal` timeouts (`maxRetries: 0`), trip a 30-second circuit breaker after `3` consecutive timeouts, and abort in-flight `agent_settled` classification if a new turn, compaction, or shutdown begins.

Stage 2 uses a file-scope exclusion prompt, drops unlinked duplicate cards that target the same `(kind, file, optional symbol)`, applies Slot-2+ dominance margin filtering, and calibrates Mondrian per-regime 1D joint Turn-Level Conformal Risk Control cutoffs (`min(gateScore, turnMax)`) with joint hard-negative pooling. Each regime (`turn0`, `file_jit`, `stderr_jit`) gets its own thresholds when it has at least `ceil(1 / alpha - 1)` negative turns; smaller strata fall back to pooled thresholds, and legacy calibration files without `regimeBreakdown` remain valid. Any mismatch in `{ provider, model, api, temperature, promptSchemaHash }` or an invalid `regimeBreakdown` entry falls back to shadow `"observe"` mode.

Injected blocks open with a two-line authority and distraction-ignore header (with U-shaped primacy/recency ordering when `maxInject > 2`). Changed files stay fresh when their recorded anchor matches verbatim or whitespace-collapsed (`>= 12` chars). Drifted files carry `[STALE WARNING]` plus a redacted live code excerpt (`(live <path>: <excerpt>)`) without overwriting stored digests; `read` File-JIT omits that excerpt for the file just read, while `edit` File-JIT keeps it. `/memrec doctor --refresh` and the panel Health tab re-stamp `sha256` only on anchor-matched cards with `0` LLM calls.

Parallel `tool_result` JIT lookups serialize through a per-session queue with cross-turn epoch cancellation, skip hub manifests and pinpointed exploratory sibling reads (unless a `paths:` glob matches), and ground multi-card file reads against live symbols. `used_count` increments at most once per distinct session (`last_used_session_id`), and clean touched serves reset `ignored_streak`. When an explicit user correction references a card served on the previous turn, a turn-level dispute guard excludes it from that turn and decrements `used_count` (clamped at `0`) without double-incrementing `ignored_streak` if an untouched serve was already recorded. Touch-observable cards auto-mute after `5` consecutive ignored serves; `dead_end` entries and uncited, symbol-less global rules stay exempt. Secrets, `<private>` blocks, and sensitive paths are scrubbed on write, classify, and drift excerpts, and global cards strip repo-local `citations` and `paths`.

`session_before_compact` and `agent_settled` stage candidates into an advisory-locked `.pi/memories/.pending-lessons.jsonl` queue with zero chat-LLM calls. Execution lessons require real non-zero exit evidence (including masked shell wrappers like `; echo EXIT:$?`) and prefer reusable runner command-correction pairs over same-command retries. Explicit `user_correction` prompts pass a pre-filter (rejecting questions, `<private>`, `[off-record]`, and `#no-memrec`) and merge repeats in place via `repeatCount`. Both filter through a calibrated `worth_staging` threshold clamped to `[0.35, 0.7]` (or an explicit `classifier.compactionThreshold` override clamped to `[0.35, 0.95]`) and attach zero-LLM contrastive drafts (`<describe verified code fix>` placeholders are blocked on save) for 1-key promotion in the TUI `Pending` tab. Manual `memory(handoff)` overrides deterministic `[AUTO-HANDOFF]` notes via atomic claim-once archiving.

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

Never point `classifier` at a `--parallel 1` primary coding LLM server.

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
    "provider": "typesafe",
    "model": "jev-latest",
    "timeoutMs": 2000,
    "conflictTimeoutMs": 2500,
    "compactionTimeoutMs": 1200,
    "temperature": 0
  }
}
```

Other toggles (defaults shown):

- `mode`: `"enforce"` (`"enforce" | "observe" | "off"`). Falls back to effective `"observe"` until calibrated; set `"off"` or run `/memrec mode off` to disable all automatic hooks and classifier calls in a repo.
- `allowHeadless`: `false`
- `jitCitedFileRecall`: `true` (deterministic `paths:` globs plus conformal-gated `read`/`edit`, shell reads/touches, MCP reads, and shell-stderr JIT recall)
- `stageOnSettle`: `true` (quiet `verified_fix` and `user_correction` staging on `agent_settled`)
- `classifier.compactionThreshold`: optional explicit override for compaction/settle `worth_staging` staging (clamped to `[0.35, 0.95]`; decouples staging from retrieval `candidateThreshold`)
- `classifier.appendSessionUsage`: `true` (set `false` to keep classifier tokens out of Pi session usage totals while still logging them in `.pi/memrec-decisions.jsonl`)

### 4. Calibrate before enforcing

The extension stays in `"observe"` mode until a valid calibration file (`.pi/memory-calibration.json`, falling back to shared worktree root or `~/.pi/agent/memory-calibration.json`) matches `{ provider, model, api, temperature, promptSchemaHash }` (when `api` and `temperature` are recorded). Run `/memrec calibrate` inside Pi or use the CLI:

```bash
node scripts/calibrate.ts \
  --endpoint http://127.0.0.1:8082/v1 \
  --provider local-gpu-systemone \
  --model PKU-KCL-Meteor-v1.5-0.8B \
  --golden eval/golden-turns.json \
  --out .pi/memory-calibration.json

# Replay recorded decision logs offline (uses Mondrian per-regime thresholds from calibration JSON)
node scripts/calibrate.ts --replay .pi/memrec-decisions.jsonl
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
| `/memrec` / `/memrec ui` | Open the interactive 3-tab overlay panel (`Cards` with `stale`/`ready` filters, citation-path search, and `paths`-preserving repo edits; `Pending` with category filter, live draft preview, and 1-key `e` promotion; and `Health & Mode` with digest refresh). Falls back to `status` outside Pi TUI. |
| `/memrec status` | Show effective vs. configured mode, calibration status, card counts, pending lessons, and handoff state. |
| `/memrec init` | Stage non-lifecycle runner scripts and focused (`1..5`-file) fix/revert/workaround commits into `.pending-lessons.jsonl`. |
| `/memrec review [dismiss <n\|id> \| clear]` | Inspect, dismiss, or clear pending lessons (opens the `Pending` tab when called without args in Pi TUI). |
| `/memrec curate [1-10] [--fast\|--llm]` | Curate up to `1..10` pending lessons (default `5`, prioritizing verified fixes/dead-ends, then user corrections by repeat count, then init items; Esc-safe). Auto mode saves ready non-init drafts directly with `0` chat-LLM tokens and forwards remaining items to Pi; `--fast` saves ready drafts including scripts with `0` chat-LLM tokens and leaves unready/uninspected items queued; `--llm` always forwards to Pi. |
| `/memrec doctor [--refresh]` | Audit orphaned/drifted citations, muted cards, promotion candidates, and rule contradictions, or pass `--refresh` to re-stamp `sha256` only on anchor-verified cards with `0` LLM calls (opens `Health & Mode` tab in Pi TUI). |
| `/memrec promote [topicKey] [--scope repo\|global] [--force]` | Graduate a card (`used_count >= 3` distinct sessions) to `.pi/skills/<slug>/SKILL.md` and mute `auto_inject`. |
| `/memrec calibrate` | Run 188-turn Mondrian conformal calibration in-session. |
| `/memrec sync` / `/memrec reindex` | Sync Markdown files to SQLite (`reindex` forces a full rebuild). |
| `/memrec search <query> [--all]` | Search stored memories (`--all` includes muted cards). |
| `/memrec mode [enforce\|observe\|off]` | Switch configured mode (`off` disables all automatic hooks/RPCs for the repo; `enforce` falls back to `observe` if uncalibrated; prompts interactively in Pi TUI). |
| `/memrec forget [topicKey] [--scope repo\|global]` | Delete a memory card from disk and SQLite. |

## End-to-end coding utility benchmark

[`eval/utility-bench/suite.json`](eval/utility-bench/suite.json) evaluates downstream coding utility across `12` executable git-repo tasks spanning `5` regimes (`R1` hidden runtime/SQLite traps, `R2` cross-file `paths:` & cited-file JIT, `R3` routine hub-file edits [`33.3%`], `R4` post-memory drift/deletion/supersession, and `R5` two-session closed-loop acquisition) with `44` shared repo + global distractor cards (`eval/utility-bench/distractor-bank.json`). All grading is deterministic via immutable smoke tests and hidden acceptance tests materialized only at grading time (`0` LLM-as-judge).

Live 60-run hardware ablation (`12` tasks × `5` arms, local `--parallel 1` `llama.cpp` `glimmer-coder` `27.8B IQ3_S` on `:8081` + isolated `PKU-KCL-Meteor-v1.5-0.8B` System One classifier on `:8082`, `temperature = 0`, `--llama-cpp-erase-slots`, `clsCostRatio = 0.05`):

| Arm | Pass@MaxTurns | FVPR | AbortedBeforeVerify | KV Preserve (`llama.cpp` hit) | Avg Injected | Avg Wall | `Tokens_eff` (1:1) | `Tokens_eff` (billing `0.05`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_cold` (`mode: "off"`) | 75.0% | 66.7% | 2/12 | 1.000 (81.1%) | 0.00 | 37.1 s | 17,588 | 17,588 |
| `B1_agents_md` (all cards in `AGENTS.md`) | 100.0% | 83.3% | 1/12 | 1.000 (81.8%) | 0.00 | 56.6 s | 22,620 | 22,620 |
| `B2_naive_rag` (top-3 FTS5, `custom_message`) | 100.0% | 91.7% | 0/12 | 1.000 (80.6%) | 20.58 | 38.8 s | 12,413 | 12,413 |
| `B2_naive_sysprompt` (top-3 FTS5, `systemPrompt`) | 100.0% | 91.7% | 0/12 | 0.644 (13.9%) | 21.67 | 53.6 s | 32,293 | 32,293 |
| **`B3_memrec`** (calibrated `enforce`) | **100.0%** | **100.0%** | **0/12** | **1.000 (82.3%)** | **0.67** | **35.0 s** | **16,997** | **12,653** |

- **`B3_memrec - B0_cold`:** `FVPR +33.3pp` (`95% CI [+8.3pp, +58.3pp]`, `4/8/0`), `Pass +25.0pp`, `-28.1%` billing tokens (`-4,935`), and faster wall time (`35.0 s` vs. `37.1 s`).
- **`B3_memrec - B1_agents_md`:** `-44.1%` billing tokens (`-9,967 [-12,568, -7,959]`, `0/0/12`) and `-24.9%` `1:1` compute tokens (`-5,623 [-8,577, -2,786]`), while matching `B2_naive_rag` on billing cost (`+1.9%`) at `30×` lower prompt noise (`0.67` vs. `20.58` cards/task).
- **KV-cache & curation caveats:** Mutating `systemPrompt` (`B2_naive_sysprompt`) dropped `llama.cpp` KV-cache hits from `80.6%` to `13.9%` (`+160%` effective tokens). In `R5` closed-loop acquisition, running automated chat-LLM `/memrec curate` added `+4,654` billing tokens in Session 1 (`N_breakeven = 36` reuse sessions when Session 2 is solvable cold; interactive TUI 1-key `Pending` promotion avoids that chat turn).

```bash
# Deterministic CI regression sweep ($0, all arms & regimes)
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
  --classifier-model <classifier-model-id>
```

## Verification

```bash
npm run typecheck
npm test                 # 7 suites (phase1..phase4, install, ui, utility-benchmark)
npm run test:bun
npm run test:pi-harness  # 13-check (H-01..H-13) hermetic real-Pi v1.11.0 E2E harness
npm run bench:utility:ci # Deterministic end-to-end utility benchmark CI check
```
