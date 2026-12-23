# pi-memory-recommender

A local-first, human-auditable memory and session-continuity extension for [Pi](https://pi.dev) (`@earendil-works/pi-coding-agent >= 1.11.0`) with **zero runtime npm dependencies**, **prefix KV-cache preservation**, **4-way hybrid retrieval with hub-suppressed HippoRAG PPR**, and **mathematically calibrated Turn-Level Conformal Risk Control**.

## Features

- **Dual-Scope Contrastive Markdown Store**:
  - **Repo scope** (`<repoRoot>/.pi/memories/<slug>.md`): project constraints, bug root causes, and execution-verified dead-ends shared across subdirectories and linked `.git` worktrees (`0` subprocesses).
  - **Global scope** (`~/.pi/agent/memories/<slug>.md`, or `$PI_CODING_AGENT_DIR/memories/`): machine, shell, and hardware invariants that follow you across repositories (`repo` overrides `global` on colliding `topic_key`s).
  - `.pi/memory.sqlite` is a derived index (`node:sqlite` on Node `>= 22.19.0`, `bun:sqlite` on Bun) rebuilt deterministically from Markdown on startup or `/memory sync`.
- **Stage-1 4-Way Hybrid wRRF + CSR HippoRAG PPR**:
  - Fuses field-weighted `FTS5 BM25F`, optional contextual-header `Float32` cosine embeddings (`>= 0.35`), direct touched-file affinity, and specificity-weighted Compressed Sparse Row Personalized PageRank over `(Cards <-> WikiLinks + Symbols + Cited Files)` to recall coupled memories while suppressing high-degree hub files (`package.json`, etc.).
- **Stage-2 Single-Pass `bool` Gate & Turn-Level Conformal Risk Control**:
  - Scores up to `12` Stage-1 `L1` candidates plus `needs_memory` in a single `ctx.modelRegistry.classify()` call (`type: "bool"` only).
  - Defaults to shadow `"observe"` logging (`.pi/memrec-decisions.jsonl`) until calibrated over `eval/golden-turns.json` (`AUROC >= 0.75`, finite-sample turn-level false-injection risk bound `<= 0.05`) and locked to `{ provider, model, promptSchemaHash }`.
- **Prefix KV-Cache Safety & Astute RAG Framing**:
  - Never mutates `systemPrompt` and never registers `context` hooks. Injects strictly via `before_agent_start` as a hidden append-only `custom_message` (`customType: "memory-recall"`, `display: false`), capped at `maxInject = 2` with a live-code authority & distraction-ignore header.
  - Skips headless CLI runs (`-p` / `--mode json`) by default (`allowHeadless: false`).
- **JIT Working-Tree Citation Guard, Reinforcement & Auto-Mute**:
  - Verifies cited files (`{ path, sha256, anchor }`) before injection: orphaned files are suppressed 100%, and drifted anchors are prefixed `[STALE WARNING - CITED FILE CHANGED; VERIFY LIVE CODE]` without overwriting stored digests.
  - Touching a cited file/symbol increments `used_count` and resets `ignored_streak = 0`; `5` consecutive ignored serves flip `auto_inject = 0`.
  - Strips `<private>...</private>` blocks, sensitive paths (`.env*`, `*.pem`, `*auth.json*`), and secrets before every write, embed, or classify call.
- **Claim-Once Session Handoffs & Execution-Verified Compaction Guard**:
  - `memory(action="handoff")` writes a claim-once baton (`.pi/handoff.md` -> `.pi/handoff.consumed.md`); `session_shutdown` writes a fallback `[AUTO-HANDOFF]` after active editing/debugging sessions without ever overwriting a `manual` handoff.
  - `session_before_compact` preserves failed commands across `/compact` and stages lessons into `.pi/memories/.pending-lessons.jsonl` **only** after real non-zero command execution (`FAIL -> edit -> PASS` or verified dead-end, `0` chat-LLM calls).

## Requirements

- `@earendil-works/pi-coding-agent` `>= 1.11.0`
- Node.js `>= 22.19.0` (uses built-in `node:sqlite`) or Bun (`bun:sqlite`)
- A Pi `classifier` model configured in `~/.pi/agent/models.json` (cloud System One API or isolated local GPU `llama-server` on port `8082`)

## Installation & Setup

### 1. Install into the Pi agent harness

Run the zero-dependency cross-platform installer (registers the local package in `~/.pi/agent/settings.json`, creates `~/.pi/agent/memories/`, seeds `memory-recommender.json` only if missing, and removes any redundant symlink/junction in `~/.pi/agent/extensions/pi-memory-recommender`):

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

Or run directly with Pi's `-e` flag:

```bash
pi -e /path/to/pi-memory-recommender/src/index.ts
```

Because `dependencies` is `{}`, Pi loads `./src/index.ts` directly via `jiti` with no build step or native addons.

### 2. Configure a Classifier (Isolated from Primary Coding GPU)

Copy one of the provider examples into `~/.pi/agent/models.json`:

- **Cloud System One API**: [`examples/models.cloud-systemone.json`](examples/models.cloud-systemone.json) (TypeSafe or OpenRouter)
- **Local isolated GPU (`llama-server` on port `8082`)**: [`examples/models.local-gpu-systemone.json`](examples/models.local-gpu-systemone.json)

Run local decision models on an isolated GPU server port (`8082`, e.g., `Kev-4B-Q4_K_M.gguf`) or use a cloud System One API — never point `classifier` at a `--parallel 1` primary coding LLM server. CPU-only decision models are unsupported:

| Model (tested on Ryzen 5 9600X / RX 9070 XT) | Backend / API | AUROC | p50 Latency | Gate |
| :--- | :--- | :---: | :---: | :---: |
| **`Kev-4B-Q4_K_M`** (`-c 16384 -b 4096 -ub 2048 -np 4`) | Local GPU (`ROCm0`, `/v1/systemone`, `5,881 MiB` VRAM) | **`0.9906`** | **`1,493 ms`** *(13-q)* | **PASS** (`riskBound=0.0500`, `FWER=0.0000`, `recall=0.6364`) |
| `Qwen3-4B-Instruct-2507-Q4_K_M` (`temp=5`) | CPU-only (`llama-cpp-classify`, `0 MiB` VRAM) | `1.0000` *(10-slate)* | `~15–18 s` *(5–6-q)* | Rejected (too slow for interactive gating) |
| `Qwen3-1.7B-Q4_K_M` (`temp=5`) | CPU-only (`llama-cpp-classify`, `0 MiB` VRAM) | `0.7273` *(10-slate)* | `~9.8 s` | FAIL (`< 0.75`) |
| `gemma-3-1b-it` / `Llama-3.2-1B-Instruct` | CPU-only (`llama-cpp-classify`, `0 MiB` VRAM) | `0.38–0.39` *(10-slate)* | `4.8–9.2 s` | FAIL (`< 0.75`) |
| `Laya-Q8_0` / `Julia-1-Q8_0` | CPU-only (`/v1/systemone`, `0 MiB` VRAM) | `0.31–0.32` | `1.5–46.3 s` | FAIL (`< 0.75`, encoder horizon >512 tok) |

*(Single-slot `Kev-4B-Q4_K_M` at `-c 8192 -b 2048 -ub 512 -np 1` uses `3,998 MiB` VRAM and also passes at `AUROC = 0.9902` with `p50 = 3,606 ms` for 13-question slates.)*

### 3. Configure Extension Settings (Optional)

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
  },
  "embeddings": {
    "enabled": false,
    "endpoint": "http://127.0.0.1:8083/v1/embeddings",
    "model": "nomic-embed-text-v1.5",
    "timeoutMs": 150,
    "minCosine": 0.35
  }
}
```

### 4. Calibrate Before Enforcing

The extension starts in `"observe"` shadow mode until a valid `.pi/memory-calibration.json` exists for the active `{ provider, model, promptSchemaHash }`. Calibrate via CLI or inside a Pi session (`/memory calibrate`):

```bash
node scripts/calibrate.ts \
  --endpoint http://127.0.0.1:8082/v1 \
  --provider local-gpu-systemone \
  --model kev4b-decision \
  --golden eval/golden-turns.json \
  --out .pi/memory-calibration.json
```

Replay recorded shadow/enforce decision logs offline:

```bash
node scripts/calibrate.ts --replay .pi/memrec-decisions.jsonl
```

## `memory` Tool Reference

The extension registers a validated `memory` tool with five actions:

| Action | Purpose |
| :--- | :--- |
| `save` | Save a contrastive guardrail (`L1` `40..450` chars: `When <trigger>: avoid <pitfall> -> instead <verified fix>`) with optional `L2` `details` (`<= 3000` chars), `scope` (`repo` \| `global`), `kind` (`constraint` \| `root_cause` \| `dead_end`), `symbols`, `links`, and `citeFiles`. |
| `get` | Fetch full `L2` `## Details`, live citation freshness status, and 1-hop linked `L1` cards for a `topicKey`, incrementing `used_count`. |
| `search` | Query effective memories using the 4-way wRRF + PPR retriever (optionally `includeMuted: true`). |
| `forget` | Delete a memory card from disk and SQLite by `topicKey` (optional `scope`). |
| `handoff` | Write a manual claim-once `.pi/handoff.md` (`{ goal, currentState, nextSteps, failedApproaches? }`), or delete one with `{ cancel: true }`. |

## `/memory` Slash Commands

| Command | Description |
| :--- | :--- |
| `/memory status` | Show effective mode, calibration health, card counts, pending lessons, and handoff state. |
| `/memory init` | Stage custom runner scripts (`package.json`, `Makefile`, `justfile`, root scripts) and specificity-filtered (`1..5` files) fix/revert/workaround commits into `.pending-lessons.jsonl`. |
| `/memory review [dismiss <n\|id> \| clear]` | Inspect, dismiss, or clear staged pending lessons. |
| `/memory doctor` | Audit orphaned/drifted citations, muted cards, graduation candidates, and pairwise rule contradictions in one batched `classify()` call. |
| `/memory promote <topicKey> [--force]` | Graduate a proven memory (`used_count >= 3`) to a native Pi Skill at `.pi/skills/<slug>/SKILL.md` and mute `auto_inject`. |
| `/memory calibrate` | Run 50-turn Turn-Level Conformal Risk Control calibration in-session. |
| `/memory sync` / `/memory reindex [--all]` | Sync Markdown files to SQLite (`reindex` forces rebuild and backfills embeddings). |
| `/memory search <query> [--all]` | Search stored memories from the command line. |
| `/memory mode <auto\|observe\|enforce>` | Switch configured mode (still guarded by calibration lock). |
| `/memory forget <topicKey> [--scope repo\|global]` | Delete a memory card. |

## Repository Layout

```text
pi-memory-recommender/
  src/
    db.ts                    # Dual-runtime SQLite adapter, repo_id/worktree resolution, redactor, .md sync, BM25F, CSR PPR, 4-way wRRF
    verify.ts                # <1.5 ms node:fs JIT citation capture & drift/orphan verification
    scorer.ts                # Tier-0 skip, single-pass bool classify(), Turn-Level CRC + promptSchemaHash, conflict & compaction classifiers
    handoff-compaction.ts    # Claim-once manual/auto handoff baton & execution-verified compaction guard
    lifecycle-tools.ts       # `memory` tool + `/memory` commands (init, review, doctor, promote, calibrate, sync, reindex, status, search, mode, forget)
    index.ts                 # Pi ExtensionAPI entry point, lifecycle hooks & Astute RAG framing
  scripts/
    calibrate.ts             # Turn-Level Conformal Risk Control CLI & JSONL trace replay
    verify-pi-harness-e2e.ts # Hermetic real-Pi v1.11.0 13-check E2E harness (H-01..H-13)
  eval/
    golden-turns.json        # 50 multi-candidate turn slates (11 positive + 39 negative)
  examples/                  # Sample models.json & memory-recommender.json configs
  test/                      # Phase 1–4 unit & 32-scenario E2E suites
  AGENTS.md                  # Architecture & engineering invariants (INV-1..INV-9)
```

## Development & Verification

```bash
# Type-check (strict + erasableSyntaxOnly)
npm run typecheck

# Run Phase 1–4 unit & evaluation suites (Node or Bun)
npm test
npm run test:bun

# Run Phase 5 hermetic real-Pi v1.11.0 SDK + CLI E2E harness (H-01..H-13, 0 external network calls)
npm run test:pi-harness

# Optional: run Phase 5 harness against a live local :8082 or cloud System One classifier
npm run test:pi-harness -- --live-classifier --classifier-endpoint http://127.0.0.1:8082/v1 --classifier-provider local-gpu-systemone --classifier-model kev4b-decision --classifier-api typesafe-system-one
```
