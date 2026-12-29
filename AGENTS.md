# MEMREC-RULES.md: Architecture & Engineering Rules for Pi v1.11.0 Memory Recommender

There is no artificial LOC cap; optimize for **operational simplicity, zero external daemons, zero native addon breakage, and mathematically calibrated recall precision** across modular TypeScript files.

## 1. System Architecture Overview

Pi natively loads static repository instructions via `AGENTS.md` and procedural skills via `.pi/skills/*/SKILL.md`. This extension adds a local-first, human-auditable memory and continuity layer grounded in peer-reviewed retrieval, conformal inference, and software-engineering literature:

1. **Dual-Scope Contrastive Markdown Store + Field-Weighted `BM25F` & CSR Graph Index**:
   - **Repo Scope (`<repoRoot>/.pi/memories/<slug>.md`)**: Project constraints, causal bug root causes, and execution-verified dead-ends shared across subdirectories and linked `.git` worktrees (supports up to `8` POSIX `paths:` globs for deterministic 0-RPC File-JIT and `supersedes:` retirement).
   - **Global Developer Scope (`~/.pi/agent/memories/<slug>.md`)**: Cross-project machine, hardware, shell, and workflow invariants that follow the developer into new repositories (`repo` scope overrides `global` scope on `topic_key` collisions; repo-local `citations` and `paths` are stripped on global cards).
   - Cards follow a **contrastive preventative guardrail schema** (`When <trigger/precondition>: avoid <anti-pattern/root cause> -> instead <verified constraint/fix>`; `ReasoningBank`, ICLR 2026; `ExpeL`, AAAI 2024) with an `L1` summary (`40..450` chars) and an optional `L2` `## Details` appendix (`<= 3,000` chars) loaded on demand via `memory(get)` or Pi's `read` tool.
   - `.pi/memory.sqlite` is a synchronous derived index (`WAL` + field-weighted `FTS5 BM25F` + `memory_links` edges) rebuildable 100% from disk.
2. **Stage-1 Hub-Suppressed 3-Way Hybrid RRF -> Stage-2 Turn-Level Conformal Decision Gate**:
   - Stage 1 fuses **field-weighted `FTS5 BM25F`** (`Robertson et al., CIKM 2004`), **direct touched-file and symbol affinity**, and **specificity-weighted Compressed Sparse Row Personalized PageRank (`CSR PPR`)** over `(Cards <-> WikiLinks + Symbols + Cited Files)` (`Gutierrez et al., HippoRAG, NeurIPS 2024 & ICML 2025`, suppressing high-degree hub files/symbols via $s_u = |P_u|^{-1}$ and degree normalization at `< 0.3 ms`) via Weighted Reciprocal Rank Fusion (`k = 60`; `Bruch et al., ACM TOIS 2023`).
   - Stage 2 scores all `<= 12` Stage-1 `L1` candidates plus `needs_memory` in **one** `bool`-only `ctx.modelRegistry.classify()` call calibrated via **Mondrian per-regime Turn-Level Conformal Risk Control (`CRC` / Max-Null FWER)** (`Bates et al., Annals of Statistics 2023`; `Angelopoulos et al., ICLR 2024`) over `eval/golden-turns.json` (`202` multi-candidate turn slates: `45` positive + `157` negative across `turn0` `[21/79]`, `file_jit` `[12/39]`, and `stderr_jit` `[12/39]`, plus `36` disjoint `stagingLessons` `[16 pos / 20 neg]`), guaranteeing finite-sample risk bounds while locking `{ provider, model, api, temperature, promptSchemaHash }` against configuration shift (`arXiv:2608.01460`).
3. **JIT Working-Tree Citation Check + Source-Authority & Primacy/Recency Framing**:
   - File-backed memories record `{ path, sha256, anchor }` checked via `node:fs` (`< 1.5 ms`) before injection (`orphaned_path` suppressed; `drifted_anchor` prefixed `[STALE WARNING - CITED FILE CHANGED; VERIFY LIVE CODE]` without auto-overwriting unreviewed digests).
   - Default push injection caps at `maxInject = 1` (`ReasoningBank`, ICLR 2026 top-`k` dilution finding), places top-ranked cards at primacy/recency outer edges (`Liu et al., TACL 2024`), and prepends an explicit source-authority & distraction-ignore rule (`Wang et al., Astute RAG, ACL 2025`; `Shi et al., ICML 2023`).
4. **Execution-Verified Compaction Guard & Claim-Once Session Handoffs**:
   - Manual `memory(action='handoff')` writes a claim-once baton (`.pi/handoff.md`), while `session_shutdown` writes a deterministic fallback `[AUTO-HANDOFF]` whenever an active editing/debugging session exits without a manual handoff.
   - `session_before_compact` and `agent_settled` preserve failed commands/touched files across `/compact` and stage classifier-gated lessons (`verified_fix`, `verified_dead_end`, and explicit `user_correction`) into advisory-locked `.pi/memories/.pending-lessons.jsonl` (`Voyager`, TMLR 2024; `Reflexion`, NeurIPS 2023: execution lessons require non-zero command exit evidence; opt-out prompts with `[off-record]` or `#no-memrec` are excluded).
5. **Specificity-Filtered Bootstrap (`/memrec init`), Contradiction Doctor (`/memrec doctor`) & Skill Graduation (`/memrec promote`)**:
   - `/memrec init` mines non-discoverable runner scripts, `.claude/rules/*.md` imports, and specificity-filtered (`1..5` source files, non-trivial message) `git log` `fix`/`revert`/`workaround` commits (`RepoMem`, ICLR 2026 sparse-history guard; zero directory overviews).
   - `/memrec doctor` audits drifted/orphaned citations, muted cards, unanchored/unused cards, and pairwise rule contradictions (`arXiv:2611.27112`) in one batched `classify()` call (with 0-RPC `--refresh`, `--repair-renames`, `--prune-orphans`, and `--retire-duplicates`).
   - `/memrec promote <topicKey>` graduates proven memories (`used_count >= 3` distinct sessions) into native `.pi/skills/<slug>/SKILL.md` files.

## 2. Nine Non-Negotiable Engineering Invariants

| ID | Invariant | Enforced Rule |
| :--- | :--- | :--- |
| `INV-1` | Zero-Addon Dual-Runtime Hygiene | `package.json` `dependencies` must be `{}`. Put `@earendil-works/pi-coding-agent`, `@earendil-works/pi-ai`, and `typebox` in `peerDependencies` (`"*"`) and `devDependencies` (with `typescript` and `@types/node`). Use explicit `.ts` relative imports (`import { x } from "./db.ts"`) and `erasableSyntaxOnly: true` (no `enum`, `namespace`, or parameter properties). Auto-select `bun:sqlite` under Bun and `node:sqlite` (`DatabaseSync`) under Node >= 22.19.0. |
| `INV-2` | Main-Model VRAM & Slot Isolation | Route classifier requests only to isolated endpoints (cloud System One APIs or a dedicated local GPU `/v1/systemone` server on port `8082`), never to a `--parallel 1` primary coding server. Never call `streamSimple` or `complete` on the main chat model inside background or compaction hooks. Enforce configurable classifier `AbortSignal` timeouts and fail open (`0` thrown errors). |
| `INV-3` | Prefix KV-Cache, Authority Header & Edge Order | Never register `context` or `context_with_system` hooks, and never mutate `systemPrompt` or `forceSystemPrompt`. Inject via `before_agent_start` (`event.messageType === "user"`, `customType: "memory-recall"`, `display: false`) and `tool_result` JIT (`paths:` 0-RPC globs + conformal `file_jit`/`stderr_jit`, `customType: "memrec-jit-recall"`), supporting `mode: "enforce" \| "lexical" \| "observe" \| "off"`. Cap default push at `maxInject = 1` (using U-shaped `[c1, c3, ..., c2]` primacy/recency edge ordering if configured `> 2`), prepend the 2-line live-code authority & distraction-ignore directive, strip `<recalled_memories>` / `<session_handoff>` / `<post_compaction_regrounding>` from `recentContext`, and rebuild `activeInjectedIds` from `ctx.sessionManager.buildContextEntries()`. |
| `INV-4` | Dual-Scope Markdown Canonical Mirror | Canonical cards live in `<repoRoot>/.pi/memories/<slug>.md` (`scope = 'repo'`) and `~/.pi/agent/memories/<slug>.md` (`scope = 'global'`), indexed under `UNIQUE(scope_id, topic_key)` where `repo` overrides `global` on matching `topic_key`. Sync `.md` `mtime`s on `session_start` and `/memrec sync` so hand-edited/added/deleted `.md` files rebuild SQLite + CSR graph arrays deterministically. |
| `INV-5` | Field-Weighted `BM25F`, Hub-Suppressed PPR & 3-Way wRRF | Resolve `repo_id` (`repo_<slug>__<hash8>`) in pure `node:fs` across subdirectories and linked `.git` worktrees (`0` subprocesses). Rank FTS5 with field weights `bm25(memories_fts, 3.0, 2.5, 1.0)`, combine with direct touched-file/glob/symbol affinity, and replace naive unweighted 1-hop expansion with CSR Personalized PageRank ($\alpha = 0.5$, `10` iters, specificity $s_u = |P_u|^{-1}$, passage seed `0.05`) fused via `k = 60` wRRF. |
| `INV-6` | Contrastive Guardrail Schema & L1/L2 Split | Require `L1` `content` (`40..450` chars) to state an actionable constraint/trigger + causal mechanism/anti-pattern + verified fix, with optional `L2` `## Details` (`<= 3,000` chars). Reject `< 40`-char stubs, raw first-person failure monologues, directory-tree overviews, and generic style platitudes. Push `L1` only; disclose `L2` + 1-hop neighbors on demand via `memory(get)` or `read`. |
| `INV-7` | Single-Pass `bool` Gate & Mondrian Turn-Level Conformal Risk Control | Score all `<= 12` Stage-1 `L1` candidates plus `needs_memory` in **1** `ctx.modelRegistry.classify()` call (`type: "bool"` only, literal `` `candidates.c<N>` `` paths). Calibrate on multi-candidate turn slates (`eval/golden-turns.json`: `202` turns across `turn0`, `file_jit`, `stderr_jit` + `36` `stagingLessons`) using finite-sample turn-max conformal cutoffs $\hat{p}(\hat{\lambda}) = (1 + \#\{M_i \ge \hat{\lambda}\}) / (n_{\text{neg\_turns}} + 1) \le 0.05$ and `AUROC >= 0.75`. Bind `{ provider, model, api, temperature, promptSchemaHash }`; revert to `"observe"` shadow logging on any mismatch. |
| `INV-8` | JIT Citation Check, Support Reinforcement & Auto-Mute | Scrub `<private>` blocks, sensitive paths (`.env*`, `*.pem`, `*auth.json*`), and secrets (`[REDACTED]`) before every write, read (`L2` `details`), or classify call. Verify `citations_json` (`[{ path, sha256, anchor }]`) in `< 1.5 ms` (`orphaned_path` suppressed; `drifted_anchor` tagged `[STALE WARNING - CITED FILE CHANGED; VERIFY LIVE CODE]` without auto-refreshing digest). Increment `used_count` at most once per distinct session (`last_used_session_id`), reset `ignored_streak = 0` on touched serves, decrement `used_count` (and clear `last_used_session_id`) on user disputes, and mute `auto_inject = 0` at `ignored_streak >= 5` (`dead_end` and uncited/symbol-less global rules exempt). |
| `INV-9` | Claim-Once Handoff & Execution-Verified Compaction Guard | Manual `memory(handoff)` takes precedence over `session_shutdown` `[AUTO-HANDOFF]` in `<repoRoot>/.pi/handoff.md` (renamed to `.pi/handoff.consumed.md` on claim). In `session_before_compact` and `agent_settled`, stage `.pending-lessons.jsonl` **only** for execution-verified `FAIL -> edit -> PASS`, flag-refined command corrections, verified non-zero `dead_end` sequences, or opt-in explicit `user_correction` prompts (`0` unverified mid-debug guesses, `0` main-LLM calls, `[off-record]`/`#no-memrec` excluded). |

## 3. Verified Pi v1.11.0 Type Contracts

- **`ModelType`**: `"chat" | "image" | "classifier"`. Extension settings live in `.pi/memory-recommender.json` or `~/.pi/agent/memory-recommender.json`.
- **`ctx.sessionManager.buildContextEntries()`**: Returns `SessionEntry[]` (`{ type: "message", id, parentId, message: AgentMessage }` and `{ type: "custom_message", id, parentId, customType, content, display, details }`).
- **`agent_end` vs `agent_settled`**: `agent_end` carries `{ messages: AgentMessage[] }`; `agent_settled` carries `{ aborted: boolean }` only.
- **`ToolResultMessage` & `BashToolDetails`**: `BashToolDetails` has **NO `exitCode` property** in Pi v1.11.0. Detect failed agent commands via `msg.role === "toolResult" && (msg.toolName === "bash" || msg.toolName === "powershell") && msg.isError === true` (and `/Command exited with code (\d+)/` in text), plus `!cmd` `BashExecutionMessage` (`msg.role === "bashExecution"`).
- **`session_before_compact`**: `event.preparation.messagesToSummarize` and `turnPrefixMessages` are `AgentMessage[]`; `event.branchEntries` is `SessionEntry[]`.
- **`pi.appendUsage(record)`**: Takes `{ kind, provider, model, usage, note? }`; guard with `if (res.usage)`.

## 4. Modular Directory Contract

```text
pi-memory-recommender/
  package.json
  tsconfig.json
  AGENTS.md
  eval/
    golden-turns.json           # 202 multi-candidate turn slates (45 pos + 157 neg across turn0/file_jit/stderr_jit) + 36 stagingLessons
    utility-bench/
      suite.json                # 23 executable coding utility benchmark tasks (R1..R5)
      distractor-bank.json      # 44 shared repo/global distractor cards
  src/
    db.ts                       # SQLite adapter, repo_id, dual-scope .md sync, field-weighted BM25F, CSR HippoRAG PPR, 3-Way wRRF, path globs
    verify.ts                   # <1.5 ms node:fs JIT citation capture, freshness check, secret & sensitive-path redaction
    scorer.ts                   # Tier-0 skip, single-pass bool classify(), Mondrian CRC + promptSchemaHash, conflict/lesson classifiers
    handoff-compaction.ts       # Claim-once manual/auto handoff baton & execution-verified compaction/settle staging
    lifecycle-tools.ts          # `memory` tool (save/get/search/forget/handoff) + /memrec init, curate, doctor, why, promote
    ui.ts                       # Pi TUI footer badge, tool renderers & 3-tab /memrec overlay panel
    index.ts                    # Pi ExtensionAPI lifecycle wiring, Astute-RAG authority framing, Turn-0 & tool_result JIT hooks
  examples/
    models.cloud-systemone.json
    models.local-gpu-systemone.json
    memory-recommender.example.json
  scripts/
    calibrate.ts                # Live-endpoint Mondrian Turn-Level Conformal Risk Control + AUROC CLI & JSONL replay
    install.ts                  # Cross-platform user-global and project-local Pi installer
    verify-pi-harness-e2e.ts    # 13-check (H-01..H-13) hermetic real-Pi v1.11.0 E2E suite
    benchmark-coding-utility.ts # 23-task x 6-arm coding utility benchmark runner
    bench/                      # naive-rag-extension.ts, provisioner.ts, stats.ts, types.ts, wire-proxy.ts
  test/
    phase1-db.test.ts
    phase2-scorer.test.ts
    phase3-extension.test.ts
    phase4-e2e-eval.test.ts
    install.test.ts
    ui.test.ts
    utility-benchmark.test.ts
```
