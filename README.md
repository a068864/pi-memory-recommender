# pi-memory-recommender

A local-first memory and session-continuity extension for [Pi](https://pi.dev) (`@earendil-works/pi-coding-agent >= 1.11.0`). Zero runtime npm dependencies, plain Markdown storage, prefix KV-cache safe, and gated with Turn-Level Conformal Risk Control.

## How it works

Repo memories live in `<repoRoot>/.pi/memories/<slug>.md` (shared across subdirectories and linked `.git` worktrees), and global developer rules live in `~/.pi/agent/memories/<slug>.md`. On a `topic_key` collision, repo scope wins. A card can declare `supersedes: <topic_key>` to link and retire an older card in the same scope (`auto_inject: false`) with zero schema migrations. `.pi/memory.sqlite` is a derived index rebuilt from Markdown on startup or via `/memrec sync`.

Every card stores a compact `L1` guardrail of `40..450` characters covering the trigger, anti-pattern or root cause, and verified fix. The validator rejects stubs, first-person debugging monologues, directory trees, and style advice without technical anchors. Automatic recall injects only these `L1` summaries. Longer `L2` `## Details` (`<= 3000` chars) and 1-hop linked cards load on demand through `memory(action="get")` or `read`.

Recall runs in two stages:

1. **Stage 1** fuses field-weighted `FTS5 BM25F`, touched-file and symbol affinity, and specificity-weighted Personalized PageRank (downranking hub files like `package.json` by `1 / |P_u|`) with `k = 60` 3-way wRRF. Automatic recall strips stopwords, enforces anchor and target-file conflict guards (capping pure-lexical hits at `3`), and trims weak lexical tails before classification while leaving manual search unpruned.
2. **Stage 2** drops orphaned citations on disk first (`0` RPCs), then scores up to `stage1Limit` (`6` by default, max `12`) surviving candidates plus `needs_memory` in one `bool`-only `classify()` call. New installs stay in shadow `"observe"` mode (logging `.pi/memrec-decisions.jsonl`) until calibrated against `eval/golden-turns.json` (`120` turn slates: `25` positive, `95` negative; `AUROC >= 0.75`, turn-level risk bound `<= 0.05`).

Injection happens at Turn 0 (`before_agent_start`) and just-in-time on `tool_result` (conformal-gated `read`/`edit`, single-file shell/MCP reads, and diagnostic `bash`/`powershell` stderr failures) within a shared per-turn budget (`maxInject = 1` by default, admitting an explicit `[[wikilink]]` companion when linked). To preserve provider prefix KV caches, the extension never registers `context` hooks or edits `systemPrompt`. It appends hidden `custom_message` entries, strips prior recall/handoff/re-grounding tags to avoid echo loops, deduplicates against branch entries (resetting on `/tree`), and skips headless CLI runs unless `allowHeadless: true`.

## Design notes

- **No daemons or native addons.** With `dependencies: {}`, built-in `node:sqlite` or `bun:sqlite`, pure-`node:fs` worktree resolution, and no build step, the extension loads straight from source.
- **Isolated classifiers.** Requests go only to cloud System One APIs or a dedicated local GPU `/v1/systemone` server on port `8082`, never a `--parallel 1` primary coding server. Calls use strict `AbortSignal` timeouts (`maxRetries: 0`), trip a 30-second circuit breaker after `3` consecutive timeouts, and abort in-flight `agent_settled` classification if a new turn, compaction, or shutdown begins.
- **Calibrated enforcement.** Stage 2 uses a v2 file-scope exclusion prompt, drops unlinked duplicate cards that target the same `(kind, file, optional symbol)`, applies Slot-2+ dominance margin filtering, and enforces a 1D joint Turn-Level Conformal Risk Control cutoff (`min(gateScore, turnMax)`) with joint hard-negative pooling. Any mismatch in `{ provider, model, api, temperature, promptSchemaHash }` falls back to shadow `"observe"` mode.
- **Live code wins.** Injected blocks open with a two-line authority and distraction-ignore header (and use U-shaped primacy/recency ordering when `maxInject > 2`). Changed files stay fresh when their recorded anchor matches verbatim or whitespace-collapsed (`>= 12` chars). Drifted files carry `[STALE WARNING]` plus a redacted live code excerpt (`(live <path>: <excerpt>)`) without overwriting stored digests. `/memrec doctor --refresh` and the panel Health tab re-stamp `sha256` strictly on anchor-matched cards with `0` LLM calls.
- **JIT safety and hygiene.** Parallel `tool_result` JIT lookups serialize through a per-session queue with cross-turn epoch cancellation, skip hub manifests and pinpointed exploratory sibling reads, and ground multi-card file reads against live symbols. Clean runs increment `used_count` and reset `ignored_streak` on touched serves. When an explicit user correction references a card served on the previous turn, a turn-level dispute guard excludes it from that turn and records one ignored serve without premature muting. Touch-observable cards auto-mute after `5` consecutive ignored serves; `dead_end` entries and uncited, symbol-less global rules stay exempt. Secrets, `<private>` blocks, and sensitive paths are scrubbed on write, classify, and drift excerpts, and global cards strip repo-local citations.
- **Verified staging and handoffs.** `session_before_compact` and `agent_settled` stage candidates into an advisory-locked `.pi/memories/.pending-lessons.jsonl` queue with zero chat-LLM calls. Execution lessons require real non-zero exit evidence (including masked shell wrappers like `; echo EXIT:$?`) and prefer reusable runner command-correction pairs over same-command retries. Explicit `user_correction` prompts pass a fast pre-filter (rejecting questions, `<private>`, `[off-record]`, and `#no-memrec`) and merge repeats in place via `repeatCount`. Both filter through a calibrated `worth_staging` threshold clamped to `[0.35, 0.7]` and attach zero-LLM contrastive drafts (`<describe verified code fix>` placeholders are blocked on save) for 1-key promotion in the TUI `Pending` tab. Manual `memory(handoff)` overrides deterministic `[AUTO-HANDOFF]` notes via atomic claim-once archiving.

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
  "stage1Limit": 6,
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
- `jitCitedFileRecall`: `true` (conformal-gated `read`/`edit`, single-file shell/MCP reads, and shell-stderr JIT recall)
- `stageOnSettle`: `true` (quiet `verified_fix` and `user_correction` staging on `agent_settled`)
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

# Replay recorded decision logs offline
node scripts/calibrate.ts --replay .pi/memrec-decisions.jsonl
```

## `memory` tool

| Action | Purpose |
| :--- | :--- |
| `save` | Save a contrastive guardrail (`L1` `40..450` chars) with optional `L2` `details` (`<= 3000` chars), `scope`, `kind`, `symbols`, `links`, `supersedes` (same-scope `topicKey` to link and retire), and `citeFiles`. |
| `get` | Fetch full `L2` `## Details`, citation freshness status, and 1-hop linked `L1` cards for a `topicKey`. |
| `search` | Query memories using 3-way wRRF + PPR (optional `includeMuted: true`). |
| `forget` | Delete a memory card from disk and SQLite. |
| `handoff` | Write a manual claim-once `.pi/handoff.md`, or delete one with `{ cancel: true }`. |

## `/memrec` commands

| Command | Description |
| :--- | :--- |
| `/memrec` / `/memrec ui` | Open the interactive 3-tab overlay panel (`Cards` with `stale`/`ready` filters and citation-path search, `Pending` with category filter, live draft preview, and 1-key `e` promotion, and `Health & Mode` with digest refresh; falls back to `status` outside Pi TUI). |
| `/memrec status` | Show effective vs. configured mode, calibration status, card counts, pending lessons, and handoff state. |
| `/memrec init` | Stage non-lifecycle runner scripts and focused (`1..5`-file) fix/revert/workaround commits into `.pending-lessons.jsonl`. |
| `/memrec review [dismiss <n\|id> \| clear]` | Inspect, dismiss, or clear pending lessons (opens the `Pending` tab when called without args in Pi TUI). |
| `/memrec curate [1-10]` | Curate up to `1..10` pending lessons with Pi (default `5`, prioritizing verified fixes/dead-ends, then user corrections by repeat count, then init items; Esc-safe). |
| `/memrec doctor [--refresh]` | Audit orphaned/drifted citations, muted cards, promotion candidates, and rule contradictions, or pass `--refresh` to re-stamp `sha256` strictly on anchor-verified cards with `0` LLM calls (opens `Health & Mode` tab in Pi TUI). |
| `/memrec promote [topicKey] [--scope repo\|global] [--force]` | Graduate a card (`used_count >= 3`) to `.pi/skills/<slug>/SKILL.md` and mute `auto_inject`. |
| `/memrec calibrate` | Run 120-turn conformal calibration in-session. |
| `/memrec sync` / `/memrec reindex` | Sync Markdown files to SQLite (`reindex` forces a full rebuild). |
| `/memrec search <query> [--all]` | Search stored memories (`--all` includes muted cards). |
| `/memrec mode [enforce\|observe\|off]` | Switch configured mode (`off` disables all automatic hooks/RPCs for the repo; `enforce` falls back to `observe` if uncalibrated; prompts interactively in Pi TUI). |
| `/memrec forget [topicKey] [--scope repo\|global]` | Delete a memory card from disk and SQLite. |

## Verification

```bash
npm run typecheck
npm test                 # 81 tests across 6 suites (phase1..phase4, install, ui)
npm run test:bun
npm run test:pi-harness  # 13-check (H-01..H-13) hermetic real-Pi v1.11.0 E2E harness
```
