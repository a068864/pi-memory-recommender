# pi-memory-recommender

A local-first memory and session-continuity extension for [Pi](https://pi.dev) (`@earendil-works/pi-coding-agent >= 1.11.0`). Zero runtime npm dependencies, plain Markdown storage, prefix KV-cache safe, and gated with Turn-Level Conformal Risk Control.

## How it works

- **Dual-scope Markdown store:** Repo memories live in `<repoRoot>/.pi/memories/<slug>.md` (shared across subdirectories and linked `.git` worktrees); global memories live in `~/.pi/agent/memories/<slug>.md`. On a `topic_key` collision, repo scope wins. `.pi/memory.sqlite` is a derived index rebuilt from Markdown on startup or via `/memory sync`.
- **Retrieval & gating:** Stage 1 combines `FTS5 BM25F`, touched-file/symbol affinity, and specificity-weighted Personalized PageRank (downranking hub files like `package.json`). Stage 2 scores up to `12` candidates plus `needs_memory` in one `bool` `classify()` call. New installs run in shadow `"observe"` mode (`.pi/memrec-decisions.jsonl`) until calibrated against `eval/golden-turns.json` (`AUROC >= 0.75`, turn-level risk bound `<= 0.05`).
- **Safe injection & hygiene:** Injects via append-only `before_agent_start` messages (`maxInject = 2`) without touching `systemPrompt` or registering `context` hooks. Skips headless CLI runs by default (`allowHeadless: false`). Checks cited files on disk before injecting (suppresses orphaned files, flags drifted anchors with `[STALE WARNING]`), scrubs secrets and `<private>` blocks, increments `used_count` on touched serves, and mutes cards after 5 consecutive ignored serves.
- **Session continuity:** `memory(action="handoff")` writes a claim-once `.pi/handoff.md` baton; `session_shutdown` writes a fallback `[AUTO-HANDOFF]` after active editing/debugging sessions. `session_before_compact` preserves failed commands across `/compact` and stages lessons into `.pi/memories/.pending-lessons.jsonl` only after a real non-zero exit (`FAIL -> edit -> PASS` or verified dead-end), with zero chat-LLM calls.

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

Copy [`examples/memory-recommender.example.json`](examples/memory-recommender.example.json) to `.pi/memory-recommender.json` (project) or `~/.pi/agent/memory-recommender.json` (global):

```json
{
  "mode": "auto",
  "maxInject": 2,
  "alpha": 0.05,
  "minAuroc": 0.75,
  "stage1Limit": 12,
  "classifier": {
    "provider": "typesafe",
    "model": "jev-latest",
    "timeoutMs": 800,
    "conflictTimeoutMs": 1200,
    "compactionTimeoutMs": 600,
    "temperature": 0
  }
}
```

### 4. Calibrate before enforcing

The extension stays in `"observe"` mode until a valid `.pi/memory-calibration.json` matches `{ provider, model, promptSchemaHash }`. Run `/memory calibrate` inside Pi or use the CLI:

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

## `/memory` commands

| Command | Description |
| :--- | :--- |
| `/memory` / `/memory ui` | Open the interactive Memory Manager panel. |
| `/memory status` | Show effective mode, calibration status, card counts, pending lessons, and handoff state. |
| `/memory init` | Stage runner scripts and focused fix/revert/workaround commits into `.pending-lessons.jsonl`. |
| `/memory review [dismiss <n\|id> \| clear]` | Inspect, dismiss, or clear pending lessons. |
| `/memory doctor` | Audit orphaned/drifted citations, muted cards, promotion candidates, and rule contradictions. |
| `/memory promote <topicKey> [--force]` | Graduate a card (`used_count >= 3`) to `.pi/skills/<slug>/SKILL.md` and mute `auto_inject`. |
| `/memory calibrate` | Run calibration in-session. |
| `/memory sync` / `/memory reindex` | Sync Markdown files to SQLite (`reindex` forces a full rebuild). |
| `/memory search <query> [--all]` | Search stored memories. |
| `/memory mode <auto\|observe\|enforce>` | Switch configured mode (guarded by calibration lock). |
| `/memory forget <topicKey> [--scope repo\|global]` | Delete a memory card. |

## Verification

```bash
npm run typecheck
npm test
npm run test:bun
npm run test:pi-harness
```
