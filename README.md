# pi-memory-recommender

A local-first memory and session-continuity extension for [Pi](https://pi.dev) (`@earendil-works/pi-coding-agent >= 1.11.0`). Zero runtime npm dependencies, plain Markdown storage, prefix KV-cache safe, and gated with Turn-Level Conformal Risk Control.

## How it works

- **Dual-scope Markdown store:** Repo memories live in `<repoRoot>/.pi/memories/<slug>.md` (shared across subdirectories and linked `.git` worktrees); global memories live in `~/.pi/agent/memories/<slug>.md`. On a `topic_key` collision, repo scope wins. `.pi/memory.sqlite` is a derived index rebuilt from Markdown on startup or via `/memrec sync`.
- **Retrieval & gating:** Stage 1 combines `FTS5 BM25F`, touched-file/symbol affinity, and specificity-weighted Personalized PageRank (downranking hub files like `package.json`), pruning stopwords, weak lexical tails, and cross-file conflicts before classification (`stage1Limit = 6` by default, max `12`). Pre-Stage-2 citation checks drop orphaned cards before spending an RPC. Stage 2 scores surviving candidates plus `needs_memory` in one `bool` `classify()` call. New installs run in shadow `"observe"` mode (`.pi/memrec-decisions.jsonl`) until calibrated against `eval/golden-turns.json` (`AUROC >= 0.75`, turn-level risk bound `<= 0.05`).
- **Safe injection, JIT recall & hygiene:** Injects at Turn 0 (`before_agent_start`) and just-in-time on `tool_result` (conformal-gated cited `read`/`edit` with live snippet grounding and diagnostic `bash`/`powershell` stderr failures) within a shared per-turn budget (`maxInject = 1` by default, admitting an explicit `[[wikilink]]` companion when linked), without touching `systemPrompt` or registering `context` hooks. Skips headless CLI runs by default (`allowHeadless: false`). Checks cited files on disk before injecting (suppresses orphaned files, flags drifted anchors with `[STALE WARNING]` plus a redacted live code excerpt), scrubs secrets and `<private>` blocks, increments `used_count` on touched serves, and mutes touch-observable cards after 5 consecutive ignored serves.
- **Session continuity & TUI:** `memory(action="handoff")` writes a claim-once `.pi/handoff.md` baton; `session_shutdown` writes a fallback `[AUTO-HANDOFF]` after active editing/debugging sessions. `session_before_compact` and `agent_settled` preserve failed commands (including masked shell exit wrappers like `; echo EXIT:$?`) and stage lessons into `.pi/memories/.pending-lessons.jsonl` only after a real non-zero exit (`FAIL -> edit -> PASS` or verified dead-end), with zero chat-LLM calls. In Pi TUI mode, an always-on footer badge, custom `memory` tool renderers, and a 3-tab `/memrec` overlay (`Cards`, `Pending`, `Health & Mode`) handle triage and editing.

## Philosophy and design choices

Stale or irrelevant memories waste context and steer the agent away from the current code. This extension restricts what gets stored, retrieved, and injected.

Markdown files are the source of truth: project rules live in `<repoRoot>/.pi/memories/` and developer invariants live in `~/.pi/agent/memories/`, with repo scope overriding global scope when a `topic_key` collides. `.pi/memory.sqlite` is a derived index rebuilt from disk. With `dependencies: {}`, built-in `node:sqlite` or `bun:sqlite`, pure-`node:fs` worktree resolution, and no build step, the extension runs without a background daemon or native addon rebuilds.

Memory cards must be compact `40..450`-character guardrails (trigger, anti-pattern or root cause, verified fix). The validator rejects stubs, first-person debugging monologues, directory trees, and anchorless style advice. Automatic injection pushes only these short `L1` summaries (`maxInject = 1` by default to limit dilution, plus an explicit `[[wikilink]]` companion when linked); longer `L2` `## Details` and 1-hop linked cards load on demand through `memory(action="get")` or `read`.

Classifier requests go only to isolated endpoints (cloud System One APIs or a dedicated local GPU `/v1/systemone` server on port `8082`), never a `--parallel 1` primary coding server, and fail open on strict `AbortSignal` timeouts (`maxRetries: 0`). To preserve provider prefix KV caches, the extension never registers `context` hooks or modifies `systemPrompt`. Recall appends hidden `custom_message` entries, strips prior recall, handoff, and re-grounding tags to avoid echo loops, deduplicates against branch entries (resetting on `/tree`), and skips headless CLI runs unless `allowHeadless: true`.

Stage 1 combines field-weighted `FTS5 BM25F`, touched-file and symbol affinity, and specificity-weighted Personalized PageRank (downweighting high-degree hub files like `package.json` by `1 / |P_u|`) via `k = 60` 3-way wRRF. Automatic recall filters stopwords, enforces trigger-first anchor and explicit target-file conflict guards (capping pure-lexical hits at `3`), and trims weak lexical tails before classification while leaving manual search unpruned. Stage 2 scores up to `stage1Limit` (`6` by default, max `12`) live candidates plus `needs_memory` in one `bool`-only call (v2 file-scope exclusion prompt), drops unlinked duplicate cards that target the same `(kind, file, optional symbol)`, applies Slot-2+ dominance margin filtering, and gates enforcement with a 1D joint Turn-Level Conformal Risk Control cutoff (`min(gateScore, turnMax)`) with joint hard-negative pooling calibrated on `120` golden turn slates (`25` positive including `5` `premise_awareness`, `95` negative; risk bound `<= 0.05`, `AUROC >= 0.75`). Any mismatch in `{ provider, model, api, temperature, promptSchemaHash }` falls back to shadow `"observe"` mode.

Live repository code takes precedence over historical notes. Injected blocks open with a two-line authority and distraction-ignore header (using U-shaped primacy/recency ordering when `maxInject > 2`). Before calling the classifier or injecting, the extension verifies cited files synchronously: it drops orphaned files before Stage 2 (`0` RPCs) and marks changed files with `[STALE WARNING]` plus a redacted live code excerpt (`(live <path>: <excerpt>)`) without overwriting unreviewed digests. Parallel `tool_result` JIT lookups serialize through a per-session queue with cross-turn epoch cancellation, skip hub manifests and pinpointed exploratory sibling reads, and ground multi-card file reads against live symbols. Touched serves increment `used_count` and reset `ignored_streak`; `5` ignored serves auto-mute touch-observable cards, while `dead_end` entries and uncited, symbol-less global rules stay exempt from automatic muting. The extension scrubs secrets, `<private>` blocks, and sensitive paths on write, classify, and drift excerpts, and strips repo-local citations from global cards so they stay portable.

Background lesson staging (`session_before_compact`, plus post-turn `agent_settled` staging for `verified_fix` runs) requires real non-zero command exit evidence (including masked shell exit wrappers such as `; echo EXIT:$?`) with zero chat-LLM calls, prefers reusable runner command-correction pairs over same-command retries, and filters candidates through a calibrated `worth_staging` threshold clamped to `[0.35, 0.7]`. Manual `memory(handoff)` entries take priority over deterministic `[AUTO-HANDOFF]` notes via atomic claim-once archiving. `/memrec init` keeps only focused `1..5`-file fix commits and non-lifecycle runner scripts, and `/memrec promote` graduates cards with `used_count >= 3` into native Pi skills.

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

Settings merge from lowest to highest precedence: built-in defaults → `~/.pi/agent/memory-recommender.json` (or `$PI_CODING_AGENT_DIR`) → shared worktree root → `<repoRoot>/.pi/memory-recommender.json`. Copy [`examples/memory-recommender.example.json`](examples/memory-recommender.example.json) to override defaults:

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

Additional toggles (defaults shown): `mode: "enforce"` (`"enforce" | "observe" | "off"` — falls back to effective `"observe"` until calibrated; set `"off"` or run `/memrec mode off` to disable all automatic hooks and classifier calls in a small repo), `allowHeadless: false`, `jitCitedFileRecall: true` (conformal-gated `read`/`edit` and shell-stderr JIT recall), `stageOnSettle: true` (quiet `verified_fix` staging on `agent_settled`), and `classifier.appendSessionUsage: true` (set `false` to keep classifier tokens out of Pi session usage totals while still logging them in `.pi/memrec-decisions.jsonl`).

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
| `save` | Save a contrastive guardrail (`L1` `40..450` chars) with optional `L2` `details` (`<= 3000` chars), `scope`, `kind`, `symbols`, `links`, and `citeFiles`. |
| `get` | Fetch full `L2` `## Details`, citation freshness status, and 1-hop linked `L1` cards for a `topicKey`. |
| `search` | Query memories using 3-way wRRF + PPR (optional `includeMuted: true`). |
| `forget` | Delete a memory card from disk and SQLite. |
| `handoff` | Write a manual claim-once `.pi/handoff.md`, or delete one with `{ cancel: true }`. |

## `/memrec` commands

| Command | Description |
| :--- | :--- |
| `/memrec` / `/memrec ui` | Open the interactive 3-tab overlay panel (`Cards`, `Pending`, `Health & Mode`; falls back to `status` outside Pi TUI). |
| `/memrec status` | Show effective vs. configured mode, calibration status, card counts, pending lessons, and handoff state. |
| `/memrec init` | Stage custom runner scripts and focused (`1..5`-file) fix/revert/workaround commits into `.pending-lessons.jsonl`. |
| `/memrec review [dismiss <n\|id> \| clear]` | Inspect, dismiss, or clear pending lessons (opens the `Pending` tab when called without args in Pi TUI). |
| `/memrec curate [1-10]` | Curate up to `1..10` pending lessons with Pi (default `5`, prioritizing verified fixes and dead-ends; Esc-safe). |
| `/memrec doctor` | Audit orphaned/drifted citations, muted cards, promotion candidates, and rule contradictions (opens `Health & Mode` tab in Pi TUI). |
| `/memrec promote [topicKey] [--scope repo\|global] [--force]` | Graduate a card (`used_count >= 3`) to `.pi/skills/<slug>/SKILL.md` and mute `auto_inject`. |
| `/memrec calibrate` | Run 120-turn conformal calibration in-session. |
| `/memrec sync` / `/memrec reindex` | Sync Markdown files to SQLite (`reindex` forces a full rebuild). |
| `/memrec search <query> [--all]` | Search stored memories (`--all` includes muted cards). |
| `/memrec mode [enforce\|observe\|off]` | Switch configured mode (`off` disables all automatic hooks/RPCs for the repo; `enforce` falls back to `observe` if uncalibrated; prompts interactively in Pi TUI). |
| `/memrec forget [topicKey] [--scope repo\|global]` | Delete a memory card from disk and SQLite. |

## Verification

```bash
npm run typecheck
npm test
npm run test:bun
npm run test:pi-harness
```
