# MEMREC-RULES.md: Architecture & Engineering Rules for Pi v1.11.0 Memory Recommender

There is no artificial LOC cap; optimize for **operational simplicity, zero external daemons, zero native addon breakage, and mathematically calibrated recall precision** across modular TypeScript files.

## 1. System Architecture Overview

Pi natively loads static repository instructions via `AGENTS.md` and procedural skills via `.pi/skills/*/SKILL.md`. This extension adds a local-first, human-auditable memory and continuity layer grounded in peer-reviewed retrieval, conformal inference, and software-engineering literature:

1. **Dual-Scope Contrastive Markdown Store + Contextual `BM25F` & Vector Index**:
   - **Repo Scope (`<repoRoot>/.pi/memories/<slug>.md`)**: Project constraints, causal bug root causes, and execution-verified dead-ends shared across subdirectories and linked `.git` worktrees.
   - **Global Developer Scope (`~/.pi/agent/memories/<slug>.md`)**: Cross-project machine, hardware, shell, and workflow invariants that follow the developer into new repositories (`repo` scope overrides `global` scope on `topic_key` collisions).
   - Cards follow a **contrastive preventative guardrail schema** (`When <trigger/precondition>: avoid <anti-pattern/root cause> -> instead <verified constraint/fix>`; `ReasoningBank`, ICLR 2026; `ExpeL`, AAAI 2024) with an `L1` summary (`40..450` chars) and an optional `L2` `## Details` appendix (`<= 3,000` chars) loaded on demand via `memory(get)` or Pi's `read` tool.
   - `.pi/memory.sqlite` is a synchronous derived index (`WAL` + field-weighted `FTS5 BM25F` + deterministic contextual-header `Float32Array` `BLOB` vectors + `memory_links` edges) rebuildable 100% from disk.
2. **Stage-1 Hub-Suppressed 4-Way Hybrid RRF -> Stage-2 Turn-Level Conformal Decision Gate**:
   - Stage 1 fuses **field-weighted `FTS5 BM25F`** (`Robertson et al., CIKM 2004`), **contextual-header `Float32` cosine (`>= 0.35`)** (`Anthropic Contextual Retrieval, 2024`), **direct touched-file affinity**, and **specificity-weighted Compressed Sparse Row Personalized PageRank (`CSR PPR`)** over `(Cards <-> WikiLinks + Symbols + Cited Files)` (`Gutierrez et al., HippoRAG, NeurIPS 2024 & ICML 2025`, suppressing high-degree hub files/symbols via $s_u = |P_u|^{-1}$ and degree normalization at `< 0.3 ms`) via Weighted Reciprocal Rank Fusion (`k = 60`; `Bruch et al., ACM TOIS 2023`).
   - Stage 2 scores all `<= 12` Stage-1 `L1` candidates plus `needs_memory` in **one** `bool`-only `ctx.modelRegistry.classify()` call calibrated via **finite-sample Turn-Level Conformal Risk Control (`CRC` / Max-Null FWER)** (`Bates et al., Annals of Statistics 2023`; `Angelopoulos et al., ICLR 2024`) over `eval/golden-turns.json` (`11` positive + `39` negative multi-candidate turn slates, guaranteeing expected per-turn false-injection risk `<= 0.05` across all 12 candidates while locking `promptSchemaHash` against configuration shift, `arXiv:2608.01460`).
3. **JIT Working-Tree Citation Check + Source-Authority & Primacy/Recency Framing**:
   - File-backed memories record `{ path, sha256, anchor }` checked via `node:fs` (`< 1.5 ms`) before injection (`orphaned_path` suppressed; `drifted_anchor` prefixed `[STALE WARNING - CITED FILE CHANGED; VERIFY LIVE CODE]` without auto-overwriting unreviewed digests).
   - Default push injection caps at `maxInject = 2` (`ReasoningBank`, ICLR 2026 top-`k` dilution finding), places top-ranked cards at primacy/recency outer edges (`Liu et al., TACL 2024`), and prepends an explicit source-authority & distraction-ignore rule (`Wang et al., Astute RAG, ACL 2025`; `Shi et al., ICML 2023`).
4. **Execution-Verified Compaction Guard & Claim-Once Session Handoffs**:
   - Manual `memory(action='handoff')` writes a claim-once baton (`.pi/handoff.md`), while `session_shutdown` writes a deterministic fallback `[AUTO-HANDOFF]` whenever an active editing/debugging session exits without a manual handoff.
   - `session_before_compact` preserves failed commands/touched files across `/compact` and stages classifier-gated lessons into `.pi/memories/.pending-lessons.jsonl` **strictly when execution-verified** (`Voyager`, TMLR 2024; `Reflexion`, NeurIPS 2023: actual non-zero command exit followed by passing re-run or abandoned dead-end proof).
5. **Specificity-Filtered Bootstrap (`/memory init`), Contradiction Doctor (`/memory doctor`) & Skill Graduation (`/memory promote`)**:
   - `/memory init` mines non-discoverable runner scripts and specificity-filtered (`1..5` source files, non-trivial message) `git log` `fix`/`revert`/`workaround` commits (`RepoMem`, ICLR 2026 sparse-history guard; zero directory overviews).
   - `/memory doctor` audits drifted citations, zero-utility dead weight, and pairwise rule contradictions (`arXiv:2611.27112`) in one batched `classify()` call.
   - `/memory promote <topicKey>` graduates proven memories (`used_count >= 3`) into native `.pi/skills/<slug>/SKILL.md` files.

## 2. Nine Non-Negotiable Engineering Invariants

| ID | Invariant | Enforced Rule |
| :--- | :--- | :--- |
| `INV-1` | Zero-Addon Dual-Runtime Hygiene | `package.json` `dependencies` must be `{}`. Put `@earendil-works/pi-coding-agent`, `@earendil-works/pi-ai`, and `typebox` in `peerDependencies` (`"*"`) and `devDependencies` (with `typescript` and `@types/node`). Use explicit `.ts` relative imports (`import { x } from "./db.ts"`) and `erasableSyntaxOnly: true` (no `enum`, `namespace`, or parameter properties). Auto-select `bun:sqlite` under Bun and `node:sqlite` (`DatabaseSync`) under Node >= 22.19.0. |
| `INV-2` | Main-Model VRAM & Slot Isolation | Route classifier and optional `/v1/embeddings` requests only to isolated endpoints (cloud System One APIs or a dedicated local GPU `llama-server` on port `8082`/`8083`), never to a `--parallel 1` primary coding server. Never call `streamSimple` or `complete` on the main chat model inside background or compaction hooks. Enforce `150 ms` embedding and configurable classifier `AbortSignal` timeouts and fail open (`0` thrown errors). |
| `INV-3` | Prefix KV-Cache, Authority Header & Edge Order | Never register `context` or `context_with_system` hooks, and never mutate `systemPrompt` or `forceSystemPrompt`. Inject solely via `before_agent_start` (`event.messageType === "user"`, `customType: "memory-recall"`, `display: false`). Cap default push at `maxInject = 2` (using U-shaped `[c1, c3, ..., c2]` primacy/recency edge ordering if configured `> 2`), prepend the 2-line live-code authority & distraction-ignore directive, strip `<recalled_memories>` / `<session_handoff>` from `recentContext`, and rebuild `activeInjectedIds` from `ctx.sessionManager.buildContextEntries()`. |
| `INV-4` | Dual-Scope Markdown Canonical Mirror | Canonical cards live in `<repoRoot>/.pi/memories/<slug>.md` (`scope = 'repo'`) and `~/.pi/agent/memories/<slug>.md` (`scope = 'global'`), indexed under `UNIQUE(scope_id, topic_key)` where `repo` overrides `global` on matching `topic_key`. Sync `.md` `mtime`s on `session_start` and `/memory sync` so hand-edited/added/deleted `.md` files rebuild SQLite + CSR graph arrays deterministically. |
| `INV-5` | Contextual `BM25F`, Hub-Suppressed PPR & 4-Way wRRF | Resolve `repo_id` (`repo_<slug>__<hash8>`) in pure `node:fs` across subdirectories and linked `.git` worktrees (`0` subprocesses). Prepend deterministic `[scope:kind] topic_key | title | files | symbols` headers before embedding, rank FTS5 with field weights `bm25(memories_fts, 3.0, 2.5, 1.0)`, and replace naive unweighted 1-hop expansion with CSR Personalized PageRank ($\alpha = 0.5$, `10` iters, specificity $s_u = |P_u|^{-1}$, passage seed `0.05`) fused via `k = 60` wRRF. |
| `INV-6` | Contrastive Guardrail Schema & L1/L2 Split | Require `L1` `content` (`40..450` chars) to state an actionable constraint/trigger + causal mechanism/anti-pattern + verified fix, with optional `L2` `## Details` (`<= 3,000` chars). Reject `< 40`-char stubs, raw first-person failure monologues, directory-tree overviews, and generic style platitudes. Push `L1` only; disclose `L2` + 1-hop neighbors on demand via `memory(get)` or `read`. |
| `INV-7` | Single-Pass `bool` Gate & Turn-Level Conformal Risk Control | Score all `<= 12` Stage-1 `L1` candidates plus `needs_memory` in **1** `ctx.modelRegistry.classify()` call (`type: "bool"` only, literal `` `candidates.c<N>` `` paths). Calibrate on multi-candidate turn slates (`eval/golden-turns.json`, $n_{\text{neg\_turns}} = 39 \ge 19$) using finite-sample turn-max conformal cutoff $\hat{p}(\hat{\lambda}) = (1 + \#\{M_i \ge \hat{\lambda}\}) / (n_{\text{neg\_turns}} + 1) \le 0.05$ and `AUROC >= 0.75`. Bind `{ provider, model, promptSchemaHash }`; revert to `"observe"` shadow logging on any mismatch. |
| `INV-8` | JIT Citation Check, Support Reinforcement & Auto-Mute | Scrub `<private>` blocks, sensitive paths (`.env*`, `*.pem`, `*auth.json*`), and secrets (`[REDACTED]`) before every write, embed, or classify call. Verify `citations_json` (`[{ path, sha256, anchor }]`) in `< 1.5 ms` (`orphaned_path` suppressed; `drifted_anchor` tagged `[STALE WARNING - CITED FILE CHANGED; VERIFY LIVE CODE]` without auto-refreshing digest). Increment `used_count` and reset `ignored_streak = 0` on touched serves; mute `auto_inject = 0` at `ignored_streak >= 5`. |
| `INV-9` | Claim-Once Handoff & Execution-Verified Compaction Guard | Manual `memory(handoff)` takes precedence over `session_shutdown` `[AUTO-HANDOFF]` in `<repoRoot>/.pi/handoff.md` (renamed to `.pi/handoff.consumed.md` on claim). In `session_before_compact`, stage `.pending-lessons.jsonl` **only** for execution-verified `FAIL -> edit -> PASS` or verified non-zero `dead_end` sequences (`0` unverified mid-debug guesses, `0` main-LLM calls). |

## 3. Verified Pi v1.11.0 Type Contracts

- **`ModelType`**: `"chat" | "image" | "classifier"`. Optional `/v1/embeddings` config lives in `.pi/memory-recommender.json` or `~/.pi/agent/memory-recommender.json`.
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
    golden-turns.json           # 50 multi-candidate turn slates (11 pos + 39 neg) for Turn-Level Conformal Risk Control
  src/
    db.ts                       # Phase 1: SQLite adapter, repo_id, redactor, dual-scope .md sync, contextual BM25F, CSR HippoRAG PPR, 4-Way wRRF
    verify.ts                   # Phase 1: <1.5 ms node:fs JIT citation capture & freshness check
    scorer.ts                   # Phase 2: Tier-0 skip, single-pass bool classify(), Turn-Level CRC + promptSchemaHash, conflict/lesson classifiers
    handoff-compaction.ts       # Phase 3: Claim-once manual/auto handoff baton & execution-verified session_before_compact staging
    lifecycle-tools.ts          # Phase 4: `memory` tool (save/get/search/forget/handoff) + specificity-gated /memory init, doctor, promote
    index.ts                    # Phase 3 & 4: Pi ExtensionAPI lifecycle wiring, Astute-RAG authority framing & /memory command dispatcher
  examples/
    models.cloud-systemone.json
    models.local-gpu-systemone.json
    memory-recommender.example.json
  scripts/
    calibrate.ts                # Live-endpoint Turn-Level Conformal Risk Control (alpha<=0.05) + AUROC CLI & JSONL replay
  test/
    phase1-db.test.ts
    phase2-scorer.test.ts
    phase3-extension.test.ts
    phase4-e2e-eval.test.ts
```

<!-- OPENWIKI:START -->

## OpenWiki

This repository has a generated `openwiki/` evidence index. It is optional just-in-time context, not required startup reading.

- Do not enumerate, preload, or search wikis at task start. Use retrieval when the user asks for it, when unfamiliar architecture or dependency behavior materially affects the task, or when source inspection leaves an important uncertainty. Stop once the question is grounded.
- When those conditions apply and OpenWiki retrieval tools are available, use `openwiki_search` for just-in-time context and `openwiki_read` for the relevant complete sections. If search returns `workspace_required`, ask which listed workspace to use and retry with its ID.
- Use `openwiki_list_workspaces` or `openwiki_list_wikis` when workspace membership itself needs to be discovered.
- If the retrieval tools are unavailable, read `openwiki/quickstart.md` and follow its links to the relevant pages.
- Treat source code and tests as authoritative. A brief's unknowns and review items are verification gaps, not automatic requirements.
- Prefer the narrowest quiet validation that proves the changed behavior. Preserve complete failure output.

Use the repository's documented maintenance process to refresh generated pages after source changes. Check its configuration and completed runs before relying on automatic updates. Do not hand-edit generated OpenWiki pages unless explicitly asked; prefer updating source code/docs and letting OpenWiki regenerate.

<!-- OPENWIKI:END -->
