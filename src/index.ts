import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type {
  ClassifierApi,
  ClassifierModel,
  JsonObject,
  ToolCall,
} from "@earendil-works/pi-ai";
import type {
  BeforeAgentStartEvent,
  BeforeAgentStartEventResult,
  ExtensionAPI,
  ExtensionContext,
  ExtensionFactory,
  SessionEntry,
  ToolResultEvent,
  ToolResultEventResult,
} from "@earendil-works/pi-coding-agent";
import {
  AUTO_MUTE_IGNORED_STREAK,
  DEFAULT_EMBED_TIMEOUT_MS,
  DEFAULT_MIN_COSINE,
  DEFAULT_PPR_ALPHA,
  DEFAULT_PPR_ITERS,
  DEFAULT_RRF_K,
  countEffectiveMemories,
  fetchEmbeddingVector,
  getDefaultGlobalMemoriesDir,
  openSqlite,
  recallCandidates,
  recallCitedFileCandidates,
  recordServeOutcome,
  resolveCanonicalRepo,
  syncMarkdownDirsToSqlite,
  writeFileAtomicSync,
  type MemoryKind,
  type RecallCandidate,
  type SqliteDatabase,
} from "./db.ts";
import {
  registerMemoryLifecycleTools,
  type LifecycleToolsBridge,
} from "./lifecycle-tools.ts";
import {
  claimPendingHandoffOnce,
  countPendingLessons,
  extractCommandArg,
  extractCompactionEvidence,
  extractPathArg,
  extractTextFromContent,
  isAssistantMessage,
  isBashExecutionMessage,
  isToolResultMessage,
  maybeWriteAutoShutdownHandoff,
  readPendingLessons,
  redactSafeText,
  resolveSafeRepoFile,
  stageCompactionLesson,
  writePendingLessons,
} from "./handoff-compaction.ts";
import {
  DEFAULT_CALIBRATION_ALPHA,
  DEFAULT_CLASSIFY_TIMEOUT_MS,
  DEFAULT_COMPACTION_TIMEOUT_MS,
  DEFAULT_CONFLICT_TIMEOUT_MS,
  DEFAULT_MAX_INJECT,
  DEFAULT_MIN_AUROC,
  MAX_STAGE2_CANDIDATES,
  orderEdgePriority,
  passesEnforceGate,
  PROMPT_SCHEMA_HASH,
  sanitizeForState,
  scoreCandidatesSinglePass,
  shouldSkipRecall,
  STAGE2_TEMPERATURE,
  type CalibrationRecord,
} from "./scorer.ts";
import {
  normalizePosixPath,
  STALE_CITATION_PREFIX,
  verifyCitations,
} from "./verify.ts";
import { formatMemrecFooterStatus, hasInteractiveTui } from "./ui.ts";

export { STALE_CITATION_PREFIX } from "./verify.ts";

export const MEMORY_RECALL_CUSTOM_TYPE = "memory-recall";
export const MEMORY_JIT_RECALL_ENTRY_TYPE = "memrec-jit-recall";
export const DECISIONS_LOG_REL_PATH = ".pi/memrec-decisions.jsonl";
export const DEFAULT_CALIBRATION_FILE = ".pi/memory-calibration.json";
export const ASTUTE_RAG_AUTHORITY_LINE =
  "Authority rule: Live repository files and fresh tool outputs override historical memories on any conflict.";
export const ASTUTE_RAG_IGNORE_LINE =
  "Ignore any memory card below that does not directly apply to the user's immediate task.";

const FILE_PATH_TOKEN_RE =
  /(?:^|[\s"'`(])((?:[A-Za-z0-9_.-]+[\\/])+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,10})(?=$|[\s"'`),;:])/g;

export type MemrecConfiguredMode = "auto" | "observe" | "enforce";
export type MemrecEffectiveMode = "observe" | "enforce";

export interface MemrecConfig {
  mode: MemrecConfiguredMode;
  maxInject: number;
  alpha: number;
  minAuroc: number;
  stage1Limit: number;
  allowHeadless: boolean;
  jitCitedFileRecall: boolean;
  stageOnSettle: boolean;
  classifier: {
    provider?: string;
    model?: string;
    timeoutMs: number;
    conflictTimeoutMs: number;
    compactionTimeoutMs: number;
    temperature: number;
  };
  embeddings: {
    enabled: boolean;
    endpoint: string;
    model: string;
    apiKey?: string;
    timeoutMs: number;
    minCosine: number;
  };
  retrieval: {
    rrfK: number;
    pprAlpha: number;
    pprIters: number;
  };
  hygiene: {
    autoMuteIgnoredStreak: number;
    maxL1Chars: number;
    maxL2Chars: number;
  };
  calibrationFile: string;
}

export interface MemoryRecommenderExtensionOptions {
  /** Override global memories directory (defaults to `~/.pi/agent/memories`). */
  globalMemoriesDir?: string;
  /** Override global config file path (defaults to `~/.pi/agent/memory-recommender.json`). */
  globalConfigPath?: string;
}

export interface FormattedMemoryItem {
  candidate: RecallCandidate;
  drifted: boolean;
}

interface PendingServedMemory {
  id: number;
  topicKey: string;
  kind: MemoryKind;
  citedPaths: string[];
  symbols: string[];
}

interface RuntimeState {
  initialized: boolean;
  repoId: string;
  repoRoot: string;
  storeRoot: string;
  commonRoot?: string;
  db: SqliteDatabase | null;
  config: MemrecConfig;
  calibration: CalibrationRecord | null;
  calibrationPath: string;
  calibrationMtimeMs: number | null;
  effectiveMode: MemrecEffectiveMode;
  activeInjectedIds: Set<number>;
  seenRecallFiles: Set<string>;
  currentRunJitCount: number;
  handoffChecked: boolean;
  stagedRegroundingNote: string | null;
  pendingRegroundingNote: string | null;
  pendingServedMemories: PendingServedMemory[];
  pendingCurateIds: Set<string>;
  pendingCuratePrompt: string | null;
  currentRunTouchedFiles: Set<string>;
  currentRunTextChunks: string[];
  currentRunTopicKeysAccessed: Set<string>;
  currentRunMessages: AgentMessage[];
  currentRunSettleArmed: boolean;
  currentRunMemorySaved: boolean;
  sessionModifiedFiles: Set<string>;
  hadEdits: boolean;
  hasUnresolvedError: boolean;
  lastFailedCommand: string | undefined;
  lastUserGoal: string;
  lastRecalledCount: number;
}

function defaultMemrecConfig(): MemrecConfig {
  return {
    mode: "auto",
    maxInject: DEFAULT_MAX_INJECT,
    alpha: DEFAULT_CALIBRATION_ALPHA,
    minAuroc: DEFAULT_MIN_AUROC,
    stage1Limit: MAX_STAGE2_CANDIDATES,
    allowHeadless: false,
    jitCitedFileRecall: true,
    stageOnSettle: true,
    classifier: {
      timeoutMs: DEFAULT_CLASSIFY_TIMEOUT_MS,
      conflictTimeoutMs: DEFAULT_CONFLICT_TIMEOUT_MS,
      compactionTimeoutMs: DEFAULT_COMPACTION_TIMEOUT_MS,
      temperature: STAGE2_TEMPERATURE,
    },
    embeddings: {
      enabled: false,
      endpoint: "http://127.0.0.1:8083/v1/embeddings",
      model: "nomic-embed-text-v1.5",
      timeoutMs: DEFAULT_EMBED_TIMEOUT_MS,
      minCosine: DEFAULT_MIN_COSINE,
    },
    retrieval: {
      rrfK: DEFAULT_RRF_K,
      pprAlpha: DEFAULT_PPR_ALPHA,
      pprIters: DEFAULT_PPR_ITERS,
    },
    hygiene: {
      autoMuteIgnoredStreak: AUTO_MUTE_IGNORED_STREAK,
      maxL1Chars: 450,
      maxL2Chars: 3000,
    },
    calibrationFile: DEFAULT_CALIBRATION_FILE,
  };
}

function readJsonFileSafe(filePath: string): Record<string, unknown> | null {
  try {
    if (!fs.existsSync(filePath)) return null;
    const parsed = JSON.parse(fs.readFileSync(filePath, "utf8")) as unknown;
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
    return null;
  } catch {
    return null;
  }
}

function finiteNumber(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function applyConfigLayer(base: MemrecConfig, layer: Record<string, unknown> | null): void {
  if (!layer) return;

  if (
    layer.mode === "auto" ||
    layer.mode === "observe" ||
    layer.mode === "enforce"
  ) {
    base.mode = layer.mode;
  }
  base.maxInject = Math.max(
    0,
    Math.min(MAX_STAGE2_CANDIDATES, Math.floor(finiteNumber(layer.maxInject, base.maxInject))),
  );
  base.alpha = finiteNumber(layer.alpha, base.alpha);
  base.minAuroc = finiteNumber(layer.minAuroc, base.minAuroc);
  base.stage1Limit = Math.max(
    1,
    Math.min(MAX_STAGE2_CANDIDATES, Math.floor(finiteNumber(layer.stage1Limit, base.stage1Limit))),
  );
  if (typeof layer.allowHeadless === "boolean") {
    base.allowHeadless = layer.allowHeadless;
  }
  if (typeof layer.jitCitedFileRecall === "boolean") {
    base.jitCitedFileRecall = layer.jitCitedFileRecall;
  }
  if (typeof layer.stageOnSettle === "boolean") {
    base.stageOnSettle = layer.stageOnSettle;
  }
  if (typeof layer.calibrationFile === "string" && layer.calibrationFile.trim().length > 0) {
    base.calibrationFile = layer.calibrationFile.trim();
  }

  const cls = asRecord(layer.classifier);
  if (cls) {
    if (typeof cls.provider === "string" && cls.provider.trim().length > 0) {
      base.classifier.provider = cls.provider.trim();
    }
    if (typeof cls.model === "string" && cls.model.trim().length > 0) {
      base.classifier.model = cls.model.trim();
    }
    base.classifier.timeoutMs = finiteNumber(cls.timeoutMs, base.classifier.timeoutMs);
    base.classifier.conflictTimeoutMs = finiteNumber(
      cls.conflictTimeoutMs,
      base.classifier.conflictTimeoutMs,
    );
    base.classifier.compactionTimeoutMs = finiteNumber(
      cls.compactionTimeoutMs,
      base.classifier.compactionTimeoutMs,
    );
    base.classifier.temperature = finiteNumber(cls.temperature, base.classifier.temperature);
  }

  const emb = asRecord(layer.embeddings);
  if (emb) {
    if (typeof emb.enabled === "boolean") {
      base.embeddings.enabled = emb.enabled;
    }
    if (typeof emb.endpoint === "string" && emb.endpoint.trim().length > 0) {
      base.embeddings.endpoint = emb.endpoint.trim();
    }
    if (typeof emb.model === "string" && emb.model.trim().length > 0) {
      base.embeddings.model = emb.model.trim();
    }
    if (typeof emb.apiKey === "string" && emb.apiKey.trim().length > 0) {
      base.embeddings.apiKey = emb.apiKey.trim();
    }
    base.embeddings.timeoutMs = finiteNumber(emb.timeoutMs, base.embeddings.timeoutMs);
    base.embeddings.minCosine = finiteNumber(emb.minCosine, base.embeddings.minCosine);
  }

  const ret = asRecord(layer.retrieval);
  if (ret) {
    base.retrieval.rrfK = finiteNumber(ret.rrfK, base.retrieval.rrfK);
    base.retrieval.pprAlpha = finiteNumber(ret.pprAlpha, base.retrieval.pprAlpha);
    base.retrieval.pprIters = finiteNumber(ret.pprIters, base.retrieval.pprIters);
  }

  const hyg = asRecord(layer.hygiene);
  if (hyg) {
    base.hygiene.autoMuteIgnoredStreak = finiteNumber(
      hyg.autoMuteIgnoredStreak,
      base.hygiene.autoMuteIgnoredStreak,
    );
    base.hygiene.maxL1Chars = finiteNumber(hyg.maxL1Chars, base.hygiene.maxL1Chars);
    base.hygiene.maxL2Chars = finiteNumber(hyg.maxL2Chars, base.hygiene.maxL2Chars);
  }
}

export function loadMemrecConfig(
  repoRoot: string,
  globalConfigPath?: string,
  commonRoot?: string,
): MemrecConfig {
  const cfg = defaultMemrecConfig();
  const defaultAgentDir =
    process.env.PI_CODING_AGENT_DIR?.trim() ||
    path.join(os.homedir(), ".pi", "agent");
  const globalPath =
    globalConfigPath ??
    path.join(defaultAgentDir, "memory-recommender.json");
  const projectPath = path.join(repoRoot, ".pi", "memory-recommender.json");

  applyConfigLayer(cfg, readJsonFileSafe(globalPath));
  if (commonRoot && path.resolve(commonRoot) !== path.resolve(repoRoot)) {
    applyConfigLayer(
      cfg,
      readJsonFileSafe(path.join(commonRoot, ".pi", "memory-recommender.json")),
    );
  }
  applyConfigLayer(cfg, readJsonFileSafe(projectPath));
  return cfg;
}

export function resolveCalibrationFilePath(
  repoRoot: string,
  config: MemrecConfig,
  commonRoot?: string,
  globalConfigPath?: string,
): string {
  if (path.isAbsolute(config.calibrationFile)) {
    return config.calibrationFile;
  }
  const primary = path.join(repoRoot, config.calibrationFile);
  if (fs.existsSync(primary)) {
    return primary;
  }
  if (commonRoot) {
    const shared = path.join(commonRoot, config.calibrationFile);
    if (fs.existsSync(shared)) {
      return shared;
    }
  }
  const globalAgentDir = globalConfigPath
    ? path.dirname(globalConfigPath)
    : process.env.PI_CODING_AGENT_DIR?.trim() ||
      path.join(os.homedir(), ".pi", "agent");
  const globalFallback = path.join(
    globalAgentDir,
    path.basename(config.calibrationFile),
  );
  if (fs.existsSync(globalFallback)) {
    return globalFallback;
  }
  return primary;
}

function resolveClassifierModel(
  ctx: ExtensionContext,
  config: MemrecConfig,
): ClassifierModel<ClassifierApi> | null {
  const registry = ctx.modelRegistry;
  if (!registry) return null;

  const wantProvider = config.classifier.provider;
  const wantModel = config.classifier.model;

  if (wantProvider && wantModel && typeof registry.findOfType === "function") {
    const exact = registry.findOfType("classifier", wantProvider, wantModel);
    if (exact) return exact;
  }

  if (typeof registry.getModelsOfType === "function") {
    const models = wantProvider
      ? registry.getModelsOfType("classifier", wantProvider)
      : registry.getModelsOfType("classifier");
    if (models && models.length > 0) {
      if (wantModel) {
        return models.find((m) => m.id === wantModel) ?? null;
      }
      return models[0] ?? null;
    }
  }

  return null;
}

export function loadAndValidateCalibration(params: {
  repoRoot: string;
  commonRoot?: string;
  config: MemrecConfig;
  model: ClassifierModel<ClassifierApi> | null;
  globalConfigPath?: string;
}): {
  calibrationPath: string;
  mtimeMs: number | null;
  calibration: CalibrationRecord | null;
  effectiveMode: MemrecEffectiveMode;
} {
  const calibrationPath = resolveCalibrationFilePath(
    params.repoRoot,
    params.config,
    params.commonRoot,
    params.globalConfigPath,
  );
  let mtimeMs: number | null = null;
  let calibration: CalibrationRecord | null = null;

  try {
    const stat = fs.statSync(calibrationPath);
    mtimeMs = stat.mtimeMs;
    const raw = JSON.parse(fs.readFileSync(calibrationPath, "utf8")) as unknown;
    if (raw && typeof raw === "object" && !Array.isArray(raw)) {
      calibration = raw as CalibrationRecord;
    }
  } catch {
    mtimeMs = null;
    calibration = null;
  }

  if (params.config.mode === "observe") {
    return {
      calibrationPath,
      mtimeMs,
      calibration,
      effectiveMode: "observe",
    };
  }

  if (!params.model || !calibration) {
    return {
      calibrationPath,
      mtimeMs,
      calibration,
      effectiveMode: "observe",
    };
  }

  const gateOk =
    passesEnforceGate(
      calibration,
      params.model.provider,
      params.model.id,
      PROMPT_SCHEMA_HASH,
      params.config.minAuroc,
    ) && calibration.conformalTurnRiskBound <= params.config.alpha + 1e-12;

  return {
    calibrationPath,
    mtimeMs,
    calibration,
    effectiveMode: gateOk ? "enforce" : "observe",
  };
}

function collectMemoryIds(raw: unknown, out: Set<number>): void {
  if (!Array.isArray(raw)) return;
  for (const rawId of raw) {
    if (typeof rawId === "number" && Number.isInteger(rawId) && rawId > 0) {
      out.add(rawId);
    }
  }
}

function getPostCompactionBranchEntries(
  branchEntries: readonly SessionEntry[],
): readonly SessionEntry[] {
  let compactionIdx = -1;
  let firstKeptEntryId: string | undefined;
  for (let i = 0; i < branchEntries.length; i += 1) {
    const entry = branchEntries[i]!;
    if (entry.type === "compaction") {
      compactionIdx = i;
      firstKeptEntryId = entry.firstKeptEntryId;
    }
  }
  if (compactionIdx < 0) return branchEntries;
  const active: SessionEntry[] = [];
  let foundFirstKept = false;
  for (let i = 0; i < compactionIdx; i += 1) {
    const entry = branchEntries[i]!;
    if (entry.id === firstKeptEntryId) {
      foundFirstKept = true;
    }
    if (foundFirstKept) active.push(entry);
  }
  for (let i = compactionIdx + 1; i < branchEntries.length; i += 1) {
    active.push(branchEntries[i]!);
  }
  return active;
}

/**
 * Rebuilds the active-branch set of already-injected memory IDs from
 * `ctx.sessionManager.buildContextEntries()` and `memrec-jit-recall` custom
 * entries on `ctx.sessionManager.getBranch()` when available (`INV-3`).
 */
export function rebuildActiveInjectedIds(
  entries: readonly SessionEntry[],
  branchEntries?: readonly SessionEntry[],
): Set<number> {
  const ids = new Set<number>();
  for (const entry of entries) {
    if (
      entry.type === "custom_message" &&
      entry.customType === MEMORY_RECALL_CUSTOM_TYPE
    ) {
      const details = entry.details as { memoryIds?: unknown } | undefined;
      collectMemoryIds(details?.memoryIds, ids);
    } else if (
      entry.type === "custom" &&
      entry.customType === MEMORY_JIT_RECALL_ENTRY_TYPE
    ) {
      const data = entry.data as { memoryIds?: unknown } | undefined;
      collectMemoryIds(data?.memoryIds, ids);
    }
  }
  if (branchEntries && branchEntries.length > 0) {
    for (const entry of getPostCompactionBranchEntries(branchEntries)) {
      if (
        entry.type === "custom" &&
        entry.customType === MEMORY_JIT_RECALL_ENTRY_TYPE
      ) {
        const data = entry.data as { memoryIds?: unknown } | undefined;
        collectMemoryIds(data?.memoryIds, ids);
      }
    }
  }
  return ids;
}

function extractRecentContextAndFiles(
  entries: readonly SessionEntry[],
  repoRoot: string,
  cwd: string,
  prompt: string,
  sessionModifiedFiles: ReadonlySet<string>,
): { recentContext: string; activeFiles: string[]; promptFiles: string[] } {
  const recentTurns: string[] = [];
  const fileSet = new Set<string>();
  const promptFileSet = new Set<string>();

  for (const file of sessionModifiedFiles) {
    const safe = resolveSafeRepoFile(repoRoot, cwd, file);
    if (safe) fileSet.add(safe);
  }

  for (const match of prompt.matchAll(FILE_PATH_TOKEN_RE)) {
    const candidatePath = match[1];
    if (!candidatePath) continue;
    const safe = resolveSafeRepoFile(repoRoot, cwd, candidatePath);
    if (safe) {
      fileSet.add(safe);
      promptFileSet.add(safe);
    }
  }

  const start = Math.max(0, entries.length - 12);
  for (let i = start; i < entries.length; i += 1) {
    const entry = entries[i]!;
    // Never echo injected memory-recall / handoff custom messages back into recentContext (INV-3)
    if (entry.type === "custom_message") {
      if (entry.customType === MEMORY_RECALL_CUSTOM_TYPE) {
        continue;
      }
      const text = sanitizeForState(extractTextFromContent(entry.content), 300);
      if (text) recentTurns.push(text);
      continue;
    }

    if (entry.type !== "message") continue;
    const msg = entry.message;

    if (msg.role === "user") {
      const text = sanitizeForState(extractTextFromContent(msg.content), 300);
      if (text) recentTurns.push(`User: ${text}`);
      continue;
    }

    if (isAssistantMessage(msg) && Array.isArray(msg.content)) {
      const textParts: string[] = [];
      for (const block of msg.content) {
        if (block.type === "text" && block.text) {
          textParts.push(block.text);
        } else if (block.type === "toolCall") {
          const p = extractPathArg(block.arguments);
          if (p) {
            const safe = resolveSafeRepoFile(repoRoot, cwd, p);
            if (safe) fileSet.add(safe);
          }
        }
      }
      const joined = sanitizeForState(textParts.join(" "), 300);
      if (joined) recentTurns.push(`Assistant: ${joined}`);
    }
  }

  const recentContext = sanitizeForState(recentTurns.slice(-6).join("\n"), 1200);
  const activeFiles = [...fileSet].slice(0, 16);
  return { recentContext, activeFiles, promptFiles: [...promptFileSet] };
}

/**
 * Formats verified L1 memory cards into `<recalled_memories origin="pi-memrec">`
 * with the mandatory 2-line `Astute RAG` + `GSM-IC` live-code authority &
 * distraction-ignore header. Never emits L2 `## Details`.
 */
export function formatRecalledMemoriesBlock(
  items: readonly FormattedMemoryItem[],
  origin: "pi-memrec" | "pi-memrec-jit" = "pi-memrec",
): string {
  if (items.length === 0) return "";
  const lines: string[] = [
    `<recalled_memories origin="${origin}">`,
    ASTUTE_RAG_AUTHORITY_LINE,
    ASTUTE_RAG_IGNORE_LINE,
  ];

  for (const { candidate, drifted } of items) {
    // Strip any accidental ## Details section defensively; push L1 only (INV-6).
    const l1Raw = candidate.content.split(/^##\s+Details\b/im)[0] ?? candidate.content;
    const l1Safe = redactSafeText(l1Raw, 0)
      .replace(/\s+/g, " ")
      .replace(/<\/recalled_memories\s*>/gi, "<\\/recalled_memories>")
      .trim();
    const prefix = drifted ? `${STALE_CITATION_PREFIX} ` : "";
    const detailsPart =
      candidate.has_details === 1 && Boolean(candidate.md_rel_display)
        ? ` (details: ${candidate.md_rel_display})`
        : "";
    const linksPart =
      candidate.links.length > 0
        ? ` [links: ${candidate.links.join(", ")}]`
        : "";

    lines.push(
      `- ${prefix}[${candidate.scope}:${candidate.kind}] ${candidate.topic_key} — ${l1Safe}${detailsPart}${linksPart}`,
    );
  }

  lines.push("</recalled_memories>");
  return lines.join("\n");
}

function appendDecisionTrace(repoRoot: string, record: Record<string, unknown>): void {
  try {
    const filePath = path.join(repoRoot, DECISIONS_LOG_REL_PATH);
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    fs.appendFileSync(filePath, `${JSON.stringify(record)}\n`, "utf8");
  } catch {
    // fail-open: never block agent execution on trace logging failure
  }
}

function promptShaPrefix(prompt: string): string {
  return crypto.createHash("sha256").update(prompt).digest("hex").slice(0, 12);
}

function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function wasServedMemoryTouched(
  served: PendingServedMemory,
  touchedFiles: ReadonlySet<string>,
  runText: string,
  accessedTopicKeys: ReadonlySet<string>,
): boolean {
  if (accessedTopicKeys.has(served.topicKey)) {
    return true;
  }

  for (const citedPath of served.citedPaths) {
    const norm = normalizePosixPath(citedPath);
    if (!norm) continue;
    if (touchedFiles.has(norm) || runText.includes(norm)) {
      return true;
    }
  }

  for (const sym of served.symbols) {
    const trimmed = sym.trim();
    if (trimmed.length < 3) continue;
    const re = new RegExp(`(?<![A-Za-z0-9_])${escapeRegExp(trimmed)}(?![A-Za-z0-9_])`);
    if (re.test(runText)) {
      return true;
    }
  }

  if (served.topicKey.length >= 3 && runText.includes(served.topicKey)) {
    return true;
  }

  return false;
}

function createInitialState(): RuntimeState {
  return {
    initialized: false,
    repoId: "",
    repoRoot: "",
    storeRoot: "",
    commonRoot: undefined,
    db: null,
    config: defaultMemrecConfig(),
    calibration: null,
    calibrationPath: "",
    calibrationMtimeMs: null,
    effectiveMode: "observe",
    activeInjectedIds: new Set<number>(),
    seenRecallFiles: new Set<string>(),
    currentRunJitCount: 0,
    handoffChecked: false,
    stagedRegroundingNote: null,
    pendingRegroundingNote: null,
    pendingServedMemories: [],
    pendingCurateIds: new Set<string>(),
    pendingCuratePrompt: null,
    currentRunTouchedFiles: new Set<string>(),
    currentRunTextChunks: [],
    currentRunTopicKeysAccessed: new Set<string>(),
    currentRunMessages: [],
    currentRunSettleArmed: false,
    currentRunMemorySaved: false,
    sessionModifiedFiles: new Set<string>(),
    hadEdits: false,
    hasUnresolvedError: false,
    lastFailedCommand: undefined,
    lastUserGoal: "",
    lastRecalledCount: 0,
  };
}

/**
 * Registers Phase 3 Pi lifecycle hooks (`session_start`, `session_tree`,
 * `session_before_compact`, `session_compact`, `session_shutdown`,
 * `before_agent_start`, `agent_end`, `agent_settled`).
 *
 * Strictly obeys `INV-2` (no chat-LLM calls, isolated classifier/embeddings),
 * `INV-3` (never registers `context`/`context_with_system`, never mutates
 * `systemPrompt`), `INV-7` (configuration-shift lock + Turn-Level CRC gate),
 * `INV-8` (JIT citation freshness + support reset + auto-mute), and `INV-9`
 * (claim-once handoffs + execution-verified compaction guard).
 */
export function registerMemoryRecommenderExtension(
  pi: ExtensionAPI,
  options: MemoryRecommenderExtensionOptions = {},
): void {
  const state = createInitialState();

  const closeDbSafe = (): void => {
    if (state.db) {
      try {
        state.db.close();
      } catch {
        // ignore close errors
      }
      state.db = null;
    }
  };

  const refreshCalibrationIfChanged = (ctx: ExtensionContext, force = false): void => {
    const model = resolveClassifierModel(ctx, state.config);
    const calPath = resolveCalibrationFilePath(
      state.repoRoot,
      state.config,
      state.commonRoot,
      options.globalConfigPath,
    );
    let currentMtime: number | null = null;
    try {
      currentMtime = fs.statSync(calPath).mtimeMs;
    } catch {
      currentMtime = null;
    }

    if (
      !force &&
      state.effectiveMode === "enforce" &&
      state.calibrationPath === calPath &&
      state.calibrationMtimeMs === currentMtime
    ) {
      return;
    }

    const loaded = loadAndValidateCalibration({
      repoRoot: state.repoRoot,
      commonRoot: state.commonRoot,
      config: state.config,
      model,
      globalConfigPath: options.globalConfigPath,
    });
    state.calibrationPath = loaded.calibrationPath;
    state.calibrationMtimeMs = loaded.mtimeMs;
    state.calibration = loaded.calibration;
    state.effectiveMode = loaded.effectiveMode;
  };

  const initializeForContext = (ctx: ExtensionContext, resetSessionFlags: boolean): boolean => {
    if (!ctx.isProjectTrusted()) {
      if (ctx.hasUI) {
        ctx.ui?.setStatus?.("memrec", undefined);
      }
      closeDbSafe();
      state.initialized = false;
      return false;
    }

    const { repoId, repoRoot, commonRoot } = resolveCanonicalRepo(ctx.cwd);
    const hasLocalStore =
      fs.existsSync(path.join(repoRoot, ".pi", "memories")) ||
      fs.existsSync(path.join(repoRoot, ".pi", "memory.sqlite"));
    const hasSharedStore =
      Boolean(commonRoot) &&
      (fs.existsSync(path.join(commonRoot!, ".pi", "memories")) ||
        fs.existsSync(path.join(commonRoot!, ".pi", "memory.sqlite")));
    const storeRoot = !hasLocalStore && hasSharedStore ? commonRoot! : repoRoot;
    const sameRepo =
      state.initialized &&
      state.repoRoot === repoRoot &&
      state.storeRoot === storeRoot &&
      state.db !== null;

    if (!sameRepo) {
      closeDbSafe();
      state.repoId = repoId;
      state.repoRoot = repoRoot;
      state.storeRoot = storeRoot;
      state.commonRoot = commonRoot;
      state.config = loadMemrecConfig(repoRoot, options.globalConfigPath, commonRoot);
      const dbPath = path.join(storeRoot, ".pi", "memory.sqlite");
      state.db = openSqlite(dbPath);
      syncMarkdownDirsToSqlite(state.db, {
        repoId,
        repoRoot: storeRoot,
        globalDir: options.globalMemoriesDir ?? getDefaultGlobalMemoriesDir(),
      });
      state.initialized = true;
    } else if (resetSessionFlags && state.db) {
      state.config = loadMemrecConfig(repoRoot, options.globalConfigPath, commonRoot);
      syncMarkdownDirsToSqlite(state.db, {
        repoId,
        repoRoot: storeRoot,
        globalDir: options.globalMemoriesDir ?? getDefaultGlobalMemoriesDir(),
      });
    }

    if (resetSessionFlags) {
      state.handoffChecked = false;
      state.stagedRegroundingNote = null;
      state.pendingRegroundingNote = null;
      state.pendingServedMemories = [];
      state.seenRecallFiles.clear();
      state.currentRunJitCount = 0;
      state.pendingCurateIds.clear();
      state.pendingCuratePrompt = null;
      state.currentRunTouchedFiles.clear();
      state.currentRunTextChunks = [];
      state.currentRunTopicKeysAccessed.clear();
      state.currentRunMessages = [];
      state.currentRunSettleArmed = false;
      state.currentRunMemorySaved = false;
      state.sessionModifiedFiles.clear();
      state.hadEdits = false;
      state.hasUnresolvedError = false;
      state.lastFailedCommand = undefined;
      state.lastUserGoal = "";
      state.lastRecalledCount = 0;
      state.activeInjectedIds = rebuildActiveInjectedIds(
        ctx.sessionManager?.buildContextEntries?.() ?? [],
        ctx.sessionManager?.getBranch?.(),
      );
    }

    refreshCalibrationIfChanged(ctx, true);
    return true;
  };

  const updatePendingLessonsStatus = (ctx: ExtensionContext): void => {
    if (!ctx.hasUI || !state.storeRoot) return;
    const pendingCount = countPendingLessons(state.storeRoot);
    const interactiveTui = hasInteractiveTui(ctx);
    const cardCount =
      interactiveTui && state.db
        ? countEffectiveMemories(state.db, state.repoId)
        : 0;
    const label = formatMemrecFooterStatus({
      effectiveMode: state.effectiveMode,
      cardCount,
      pendingCount,
      lastRecalledCount: state.lastRecalledCount,
      theme: ctx.ui?.theme,
      interactiveTui,
    });
    ctx.ui?.setStatus?.("memrec", label);
  };

  const lifecycleBridge: LifecycleToolsBridge = {
    ensureInitialized: (ctx) => initializeForContext(ctx, false),
    getSnapshot: () => ({
      repoId: state.repoId,
      repoRoot: state.repoRoot,
      storeRoot: state.storeRoot,
      db: state.db,
      config: state.config,
      calibration: state.calibration,
      effectiveMode: state.effectiveMode,
      activeInjectedIds: state.activeInjectedIds,
      sessionModifiedFiles: state.sessionModifiedFiles,
      currentRunTopicKeysAccessed: state.currentRunTopicKeysAccessed,
    }),
    getGlobalMemoriesDir: () =>
      options.globalMemoriesDir ?? getDefaultGlobalMemoriesDir(),
    resolveClassifierModel: (ctx) => resolveClassifierModel(ctx, state.config),
    refreshCalibration: (ctx, force = false) =>
      refreshCalibrationIfChanged(ctx, force),
    setMode: (ctx, mode) => {
      state.config.mode = mode;
      try {
        const cfgPath = path.join(state.repoRoot, ".pi", "memory-recommender.json");
        const existing = readJsonFileSafe(cfgPath) ?? {};
        existing.mode = mode;
        writeFileAtomicSync(cfgPath, `${JSON.stringify(existing, null, 2)}\n`);
      } catch {
        // fail-open on config write error
      }
      refreshCalibrationIfChanged(ctx, true);
      let reason: string | undefined;
      if (mode !== "observe" && state.effectiveMode === "observe") {
        if (!state.calibration) {
          reason = "missing calibration file";
        } else if (state.calibration.promptSchemaHash !== PROMPT_SCHEMA_HASH) {
          reason = "promptSchemaHash mismatch";
        } else {
          reason = "calibration gate or classifier model check failed";
        }
      }
      return { effectiveMode: state.effectiveMode, reason };
    },
    updatePendingLessonsStatus,
    markCuratingLessons: (ids, prompt) => {
      state.pendingCurateIds.clear();
      for (const id of ids) {
        const trimmed = id.trim();
        if (trimmed) state.pendingCurateIds.add(trimmed);
      }
      state.pendingCuratePrompt = prompt ?? null;
    },
  };

  registerMemoryLifecycleTools(pi, lifecycleBridge);

  pi.on("session_start", (_event, ctx) => {
    try {
      const ok = initializeForContext(ctx, true);
      if (!ok) return;

      const pendingCount = countPendingLessons(state.storeRoot);
      if (ctx.hasUI) {
        updatePendingLessonsStatus(ctx);
        if (pendingCount > 0) {
          const label = `memrec: ${pendingCount} pending lesson${pendingCount === 1 ? "" : "s"}`;
          ctx.ui?.notify?.(
            `${label} awaiting review — run /memory to triage`,
            "info",
          );
        }
      }
    } catch {
      // fail-open
    }
  });

  pi.on("session_tree", (_event, ctx) => {
    try {
      if (!ctx.isProjectTrusted()) return;
      state.activeInjectedIds = rebuildActiveInjectedIds(
        ctx.sessionManager?.buildContextEntries?.() ?? [],
        ctx.sessionManager?.getBranch?.(),
      );
      state.seenRecallFiles.clear();
      state.currentRunJitCount = 0;
      state.pendingServedMemories = [];
      state.pendingCurateIds.clear();
      state.pendingCuratePrompt = null;
      state.currentRunTouchedFiles.clear();
      state.currentRunTextChunks = [];
      state.currentRunTopicKeysAccessed.clear();
      state.currentRunMessages = [];
      state.currentRunSettleArmed = false;
      state.currentRunMemorySaved = false;
    } catch {
      // fail-open
    }
  });

  pi.on("session_before_compact", async (event, ctx) => {
    try {
      if (!ctx.isProjectTrusted()) return;
      if (!initializeForContext(ctx, false)) return;

      const slice: AgentMessage[] = [
        ...(event.preparation?.turnPrefixMessages ?? []),
        ...(event.preparation?.messagesToSummarize ?? []),
      ];

      const evidence = extractCompactionEvidence(slice, ctx.cwd);
      state.stagedRegroundingNote = evidence.regroundingNote;

      if (evidence.lessonCandidate) {
        const classifierModel = resolveClassifierModel(ctx, state.config);
        if (classifierModel && ctx.modelRegistry) {
          await stageCompactionLesson({
            repoRoot: state.storeRoot,
            candidate: evidence.lessonCandidate,
            classifier: ctx.modelRegistry,
            model: classifierModel,
            timeoutMs: state.config.classifier.compactionTimeoutMs,
            parentSignal: event.signal,
            temperature: state.config.classifier.temperature,
            sessionId: ctx.sessionManager?.getSessionId?.(),
            onUsage: (usage) => {
              pi.appendUsage({
                kind: "memrec-compaction-classify",
                provider: classifierModel.provider,
                model: classifierModel.id,
                usage,
                note: evidence.lessonCandidate?.evidenceKind,
              });
            },
          });
        }
      }
    } catch {
      // fail-open: never throw and never return { cancel: true }
    }
  });

  pi.on("session_compact", (_event, ctx) => {
    try {
      if (!ctx.isProjectTrusted()) return;
      state.activeInjectedIds = rebuildActiveInjectedIds(
        ctx.sessionManager?.buildContextEntries?.() ?? [],
        ctx.sessionManager?.getBranch?.(),
      );
      state.seenRecallFiles.clear();
      if (state.stagedRegroundingNote) {
        state.pendingRegroundingNote = state.stagedRegroundingNote;
        state.stagedRegroundingNote = null;
      }
    } catch {
      // fail-open
    }
  });

  pi.on("before_agent_start", async (event: BeforeAgentStartEvent, ctx: ExtensionContext): Promise<BeforeAgentStartEventResult | undefined> => {
    try {
      state.currentRunSettleArmed = false;
      state.currentRunMemorySaved = false;
      state.currentRunMessages = [];

      if (event.messageType !== "user") {
        return undefined;
      }
      if (!ctx.isProjectTrusted()) {
        return undefined;
      }
      if (!initializeForContext(ctx, false) || !state.db) {
        return undefined;
      }
      if (
        (ctx.mode === "print" || ctx.mode === "json") &&
        !state.config.allowHeadless
      ) {
        return undefined;
      }

      // Refresh calibration if file changed on disk (or model became available)
      refreshCalibrationIfChanged(ctx, false);

      if (state.pendingCurateIds.size > 0 && state.pendingCuratePrompt !== null) {
        if (event.prompt.trim() === state.pendingCuratePrompt.trim()) {
          state.pendingCuratePrompt = null;
          state.pendingServedMemories = [];
          state.seenRecallFiles.clear();
          state.currentRunJitCount = 0;
          state.currentRunTouchedFiles.clear();
          state.currentRunTextChunks = [];
          state.currentRunTopicKeysAccessed.clear();
          state.currentRunMessages = [];
          state.currentRunSettleArmed = false;
          state.currentRunMemorySaved = false;
          return undefined;
        }
        // Unrelated user prompt started (e.g. prior sendUserMessage failed preflight):
        // disarm stale curate IDs so settling this turn never deletes uncurated lessons.
        state.pendingCurateIds.clear();
        state.pendingCuratePrompt = null;
      }

      const redactedPrompt = redactSafeText(event.prompt, 0);
      if (
        redactedPrompt &&
        (!state.lastUserGoal || !shouldSkipRecall(redactedPrompt))
      ) {
        state.lastUserGoal = redactedPrompt.slice(0, 400);
      }

      // Reset per-run tracking accumulators for the upcoming agent run
      state.pendingServedMemories = [];
      state.seenRecallFiles.clear();
      state.currentRunJitCount = 0;
      state.lastRecalledCount = 0;
      state.currentRunTouchedFiles.clear();
      state.currentRunTextChunks = [];
      state.currentRunTopicKeysAccessed.clear();
      state.currentRunSettleArmed = true;
      state.currentRunMemorySaved = false;
      state.currentRunMessages = [
        { role: "user", content: event.prompt, timestamp: Date.now() } as unknown as AgentMessage,
      ];

      // Merge any active-branch injected IDs from SessionManager
      const contextEntries = ctx.sessionManager?.buildContextEntries?.() ?? [];
      const branchEntries = ctx.sessionManager?.getBranch?.();
      for (const id of rebuildActiveInjectedIds(contextEntries, branchEntries)) {
        state.activeInjectedIds.add(id);
      }

      // 1. Claim one-shot handoff (first user turn) + consume post-compaction re-grounding note
      let handoffBlock: string | null = null;
      if (!state.handoffChecked) {
        state.handoffChecked = true;
        handoffBlock = claimPendingHandoffOnce(state.repoRoot);
      }

      const regroundingNote = state.pendingRegroundingNote;
      state.pendingRegroundingNote = null;

      // 2. Stage-0 skip -> optional embeddings -> Stage-1 wRRF + PPR -> Stage-2 bool classify -> JIT citations
      const { recentContext, activeFiles, promptFiles } = extractRecentContextAndFiles(
        contextEntries,
        state.repoRoot,
        ctx.cwd,
        event.prompt,
        state.sessionModifiedFiles,
      );

      let recalledBlock = "";
      const injectedIds: number[] = [];
      const suppressedOrphanedIds: number[] = [];
      const driftedIds: number[] = [];
      let skippedTier0 = false;
      let stage1Count = 0;
      let stage1TopicKeys: string[] = [];
      let gateScore = 0;
      let gatePassed = false;
      let scoresByTopicKey: Record<string, number> = {};
      let wouldInjectIds: number[] = [];
      let latencyMs = 0;
      let timedOut = false;
      let traceError: string | undefined;

      if (shouldSkipRecall(event.prompt, activeFiles)) {
        skippedTier0 = true;
      } else {
        let queryVector: Float32Array | null = null;
        if (
          state.config.embeddings.enabled &&
          state.config.embeddings.endpoint &&
          state.config.embeddings.model
        ) {
          try {
            queryVector = await fetchEmbeddingVector(redactedPrompt, {
              endpoint: state.config.embeddings.endpoint,
              model: state.config.embeddings.model,
              apiKey: state.config.embeddings.apiKey,
              timeoutMs: state.config.embeddings.timeoutMs,
            });
          } catch {
            queryVector = null;
          }
        }

        const stage1Candidates = recallCandidates(state.db, {
          repoId: state.repoId,
          repoRoot: state.repoRoot,
          prompt: redactedPrompt,
          queryVector,
          embedModel: queryVector ? state.config.embeddings.model : null,
          minCosine: state.config.embeddings.minCosine,
          rrfK: state.config.retrieval.rrfK,
          pprAlpha: state.config.retrieval.pprAlpha,
          pprIters: state.config.retrieval.pprIters,
          activeFiles,
          excludeIds: state.activeInjectedIds,
          limit: state.config.stage1Limit,
        });

        stage1Count = stage1Candidates.length;
        stage1TopicKeys = stage1Candidates.map((c) => c.topic_key);

        const classifierModel = resolveClassifierModel(ctx, state.config);
        if (stage1Candidates.length === 0) {
          for (const file of promptFiles) {
            state.seenRecallFiles.add(file);
          }
        } else if (classifierModel && ctx.modelRegistry) {
          const observeOnly = state.effectiveMode !== "enforce";
          const gateThreshold = state.calibration?.gateThreshold ?? 0.5;
          const candidateThreshold = state.calibration?.candidateThreshold ?? 0.5;

          const scoreRes = await scoreCandidatesSinglePass({
            classifier: ctx.modelRegistry,
            model: classifierModel,
            prompt: event.prompt,
            recentContext,
            activeFiles,
            candidates: stage1Candidates,
            gateThreshold,
            candidateThreshold,
            maxInject: state.config.maxInject,
            maxCandidates: state.config.stage1Limit,
            timeoutMs: state.config.classifier.timeoutMs,
            parentSignal: ctx.signal,
            temperature: state.config.classifier.temperature,
            sessionId: ctx.sessionManager?.getSessionId?.(),
            observeOnly,
          });

          if (scoreRes.ok) {
            for (const file of promptFiles) {
              state.seenRecallFiles.add(file);
            }
          }

          if (scoreRes.usage) {
            pi.appendUsage({
              kind: "memrec-classify",
              provider: classifierModel.provider,
              model: classifierModel.id,
              usage: scoreRes.usage,
              note: observeOnly ? "observe" : "enforce",
            });
          }

          gateScore = scoreRes.gateScore;
          gatePassed = scoreRes.gatePassed;
          scoresByTopicKey = scoreRes.scoresByTopicKey;
          wouldInjectIds = scoreRes.wouldSelect.map((s) => s.candidate.id);
          latencyMs = scoreRes.latencyMs;
          timedOut = scoreRes.timedOut;
          traceError = scoreRes.errorMessage;

          if (!observeOnly && scoreRes.ok && scoreRes.gatePassed && state.config.maxInject > 0) {
            const passedDesc = scoreRes.scored
              .filter((item) => item.passedThreshold)
              .sort((a, b) => {
                if (b.probability !== a.probability) {
                  return b.probability - a.probability;
                }
                return a.index - b.index;
              });

            const verifiedDesc: FormattedMemoryItem[] = [];
            for (const item of passedDesc) {
              const verification = verifyCitations(
                state.repoRoot,
                item.candidate.citations,
              );
              if (verification.status === "orphaned_path") {
                suppressedOrphanedIds.push(item.candidate.id);
                continue;
              }
              const drifted = verification.status === "drifted_anchor";
              if (drifted) {
                driftedIds.push(item.candidate.id);
              }
              verifiedDesc.push({ candidate: item.candidate, drifted });
              if (verifiedDesc.length >= state.config.maxInject) {
                break;
              }
            }

            if (verifiedDesc.length > 0) {
              const edgeOrdered = orderEdgePriority(verifiedDesc);
              recalledBlock = formatRecalledMemoriesBlock(edgeOrdered);

              for (const entry of edgeOrdered) {
                const c = entry.candidate;
                injectedIds.push(c.id);
                state.activeInjectedIds.add(c.id);
                state.pendingServedMemories.push({
                  id: c.id,
                  topicKey: c.topic_key,
                  kind: c.kind,
                  citedPaths: c.citations.map((cit) => cit.path),
                  symbols: [...c.symbols],
                });
              }
            }
          }
        }
      }

      // 3. Append decision trace JSONL
      appendDecisionTrace(state.repoRoot, {
        timestamp: new Date().toISOString(),
        mode: state.effectiveMode,
        promptHash: promptShaPrefix(event.prompt),
        skippedTier0,
        stage1Count,
        stage1TopicKeys,
        gateScore,
        gatePassed,
        scoresByTopicKey,
        wouldInjectIds,
        injectedIds,
        suppressedOrphanedIds,
        driftedIds,
        hasHandoff: handoffBlock !== null,
        hasRegrounding: regroundingNote !== null,
        latencyMs,
        ...(timedOut ? { timedOut: true } : {}),
        ...(traceError ? { error: traceError } : {}),
      });

      state.lastRecalledCount = injectedIds.length;
      if (hasInteractiveTui(ctx)) {
        updatePendingLessonsStatus(ctx);
      }

      // 4. Return hidden custom_message (never mutate systemPrompt)
      const sections = [handoffBlock, regroundingNote, recalledBlock].filter(
        (s): s is string => typeof s === "string" && s.length > 0,
      );
      if (sections.length === 0) {
        return undefined;
      }

      return {
        message: {
          customType: MEMORY_RECALL_CUSTOM_TYPE,
          display: false,
          details: {
            memoryIds: injectedIds,
            hasHandoff: handoffBlock !== null,
            hasRegrounding: regroundingNote !== null,
          },
          content: sections.join("\n\n"),
        },
      };
    } catch {
      // fail-open: never block agent run
      return undefined;
    }
  });

  pi.on("tool_result", (event: ToolResultEvent, ctx: ExtensionContext): ToolResultEventResult | undefined => {
    try {
      if (
        event.toolName === "memory" &&
        !event.isError &&
        ctx.isProjectTrusted() &&
        state.initialized &&
        asRecord(event.input)?.action === "save" &&
        asRecord(event.details)?.ok !== false
      ) {
        state.currentRunMemorySaved = true;
        return undefined;
      }
      if ((event.toolName !== "read" && event.toolName !== "edit") || event.isError) {
        return undefined;
      }
      if (!ctx.isProjectTrusted() || !state.initialized || state.db === null) {
        return undefined;
      }

      const rawPath = extractPathArg(asRecord(event.input) as JsonObject | undefined);
      if (!rawPath) {
        return undefined;
      }
      const safePath = resolveSafeRepoFile(state.repoRoot, ctx.cwd, rawPath);
      if (!safePath) {
        return undefined;
      }
      // Record touch even when JIT recall is skipped/capped so nested executeTool calls count on agent_settled.
      state.currentRunTouchedFiles.add(safePath);

      if (!state.config.jitCitedFileRecall || state.config.maxInject <= 0) {
        return undefined;
      }
      if (state.effectiveMode !== "enforce") {
        return undefined;
      }
      if (state.currentRunJitCount >= state.config.maxInject) {
        return undefined;
      }
      if (
        (ctx.mode === "print" || ctx.mode === "json") &&
        !state.config.allowHeadless
      ) {
        return undefined;
      }
      if (state.seenRecallFiles.has(safePath)) {
        return undefined;
      }
      state.seenRecallFiles.add(safePath);

      const matching = recallCitedFileCandidates(
        state.db,
        state.repoId,
        safePath,
        state.activeInjectedIds,
      );
      if (matching.length === 0) {
        return undefined;
      }

      const remainingBudget = state.config.maxInject - state.currentRunJitCount;
      const verifiedItems: FormattedMemoryItem[] = [];
      const suppressedOrphanedIds: number[] = [];
      const driftedIds: number[] = [];

      for (const candidate of matching) {
        const verification = verifyCitations(state.repoRoot, candidate.citations);
        if (verification.status === "orphaned_path") {
          suppressedOrphanedIds.push(candidate.id);
          continue;
        }
        const drifted = verification.status === "drifted_anchor";
        if (drifted) {
          driftedIds.push(candidate.id);
        }
        verifiedItems.push({ candidate, drifted });
        if (verifiedItems.length >= remainingBudget) {
          break;
        }
      }

      if (verifiedItems.length === 0) {
        return undefined;
      }

      const jitBlock = formatRecalledMemoriesBlock(verifiedItems, "pi-memrec-jit");
      const injectedIds: number[] = [];
      for (const entry of verifiedItems) {
        const c = entry.candidate;
        injectedIds.push(c.id);
        state.activeInjectedIds.add(c.id);
        state.pendingServedMemories.push({
          id: c.id,
          topicKey: c.topic_key,
          kind: c.kind,
          citedPaths: c.citations.map((cit) => cit.path),
          symbols: [...c.symbols],
        });
      }
      state.currentRunJitCount += verifiedItems.length;
      state.lastRecalledCount += verifiedItems.length;
      if (hasInteractiveTui(ctx)) {
        updatePendingLessonsStatus(ctx);
      }

      appendDecisionTrace(state.repoRoot, {
        timestamp: new Date().toISOString(),
        mode: state.effectiveMode,
        trigger: "tool_result",
        toolName: event.toolName,
        file: safePath,
        injectedIds,
        ...(suppressedOrphanedIds.length > 0 ? { suppressedOrphanedIds } : {}),
        ...(driftedIds.length > 0 ? { driftedIds } : {}),
      });

      pi.appendEntry?.(MEMORY_JIT_RECALL_ENTRY_TYPE, { memoryIds: injectedIds });

      return {
        content: [
          ...(Array.isArray(event.content) ? event.content : []),
          { type: "text", text: `\n\n${jitBlock}` },
        ],
      };
    } catch {
      // fail-open: never disrupt tool results
      return undefined;
    }
  });

  pi.on("agent_end", (event, ctx) => {
    try {
      if (!ctx.isProjectTrusted() || !state.initialized) return;

      if (state.currentRunSettleArmed) {
        state.currentRunMessages.push(...event.messages);
      }

      const callById = new Map<string, ToolCall>();
      for (const msg of event.messages) {
        if (isAssistantMessage(msg) && Array.isArray(msg.content)) {
          for (const block of msg.content) {
            if (block.type === "toolCall") {
              callById.set(block.id, block);
            }
          }
        }
      }

      for (const msg of event.messages) {
        if (isAssistantMessage(msg) && Array.isArray(msg.content)) {
          for (const block of msg.content) {
            if (block.type === "text" && block.text) {
              state.currentRunTextChunks.push(block.text);
            } else if (block.type === "toolCall") {
              const p = extractPathArg(block.arguments);
              if (p) {
                const safe = resolveSafeRepoFile(state.repoRoot, ctx.cwd, p);
                if (safe) {
                  state.currentRunTouchedFiles.add(safe);
                }
              }
              const cmd = extractCommandArg(block.arguments);
              if (cmd) {
                state.currentRunTextChunks.push(cmd);
              }
              if (
                block.name === "memory" &&
                typeof block.arguments?.topicKey === "string"
              ) {
                state.currentRunTopicKeysAccessed.add(block.arguments.topicKey);
              }
            }
          }
          continue;
        }

        if (isToolResultMessage(msg)) {
          const call = callById.get(msg.toolCallId);
          const toolName = msg.toolName || call?.name || "";

          if ((toolName === "edit" || toolName === "write") && !msg.isError) {
            const p = extractPathArg(call?.arguments);
            if (p) {
              const safe = resolveSafeRepoFile(state.repoRoot, ctx.cwd, p);
              if (safe) {
                state.sessionModifiedFiles.add(safe);
                state.currentRunTouchedFiles.add(safe);
                state.hadEdits = true;
              }
            }
            continue;
          }

          if (toolName === "bash" || toolName === "powershell") {
            const cmd = extractCommandArg(call?.arguments) ?? toolName;
            if (msg.isError === true) {
              state.hasUnresolvedError = true;
              state.lastFailedCommand = redactSafeText(cmd, 300);
            } else {
              state.hasUnresolvedError = false;
            }
          }
          continue;
        }

        if (isBashExecutionMessage(msg)) {
          if (msg.excludeFromContext === true) continue;
          if (msg.command) {
            state.currentRunTextChunks.push(msg.command);
          }
          if (typeof msg.exitCode === "number" && msg.exitCode !== 0) {
            state.hasUnresolvedError = true;
            state.lastFailedCommand = redactSafeText(msg.command, 300);
          } else if (msg.exitCode === 0 && !msg.cancelled) {
            state.hasUnresolvedError = false;
          }
        }
      }
    } catch {
      // fail-open
    }
  });

  pi.on("agent_settled", async (event, ctx) => {
    const clearRunState = (): void => {
      state.pendingServedMemories = [];
      state.currentRunTouchedFiles.clear();
      state.currentRunTextChunks = [];
      state.currentRunTopicKeysAccessed.clear();
      state.pendingCurateIds.clear();
      state.pendingCuratePrompt = null;
      state.currentRunMessages = [];
      state.currentRunSettleArmed = false;
      state.currentRunMemorySaved = false;
    };

    try {
      if (!ctx.isProjectTrusted() || !state.initialized) {
        clearRunState();
        return;
      }

      // Synchronously snapshot and clear all per-run state before any await.
      const servedSnap = state.pendingServedMemories;
      const touchedFilesSnap = new Set(state.currentRunTouchedFiles);
      const textChunksSnap = state.currentRunTextChunks;
      const topicKeysSnap = new Set(state.currentRunTopicKeysAccessed);
      const curateIdsSnap = new Set(state.pendingCurateIds);
      const runMessagesSnap = state.currentRunMessages;
      const settleArmedSnap = state.currentRunSettleArmed;
      const memorySavedSnap = state.currentRunMemorySaved;
      const storeRootSnap = state.storeRoot;
      const configSnap = state.config;
      clearRunState();

      if (!event.aborted && state.db && servedSnap.length > 0) {
        const runText = textChunksSnap.join("\n");
        for (const served of servedSnap) {
          const touched = wasServedMemoryTouched(
            served,
            touchedFilesSnap,
            runText,
            topicKeysSnap,
          );
          const touchObservable =
            (served.citedPaths.length > 0 || served.symbols.length > 0) &&
            served.kind !== "dead_end";
          if (touched) {
            recordServeOutcome(state.db, {
              id: served.id,
              touched: true,
              autoMuteStreak: configSnap.hygiene.autoMuteIgnoredStreak,
            });
          } else if (touchObservable) {
            recordServeOutcome(state.db, {
              id: served.id,
              touched: false,
              autoMuteStreak: configSnap.hygiene.autoMuteIgnoredStreak,
            });
          }
        }
      }

      if (curateIdsSnap.size > 0 && !event.aborted && storeRootSnap) {
        const pending = readPendingLessons(storeRootSnap);
        const remaining = pending.filter(
          (item) => !curateIdsSnap.has(item.id.trim()),
        );
        if (remaining.length !== pending.length) {
          writePendingLessons(storeRootSnap, remaining);
        }
        if (state.initialized && state.storeRoot === storeRootSnap) {
          updatePendingLessonsStatus(ctx);
        }
      }

      if (
        !event.aborted &&
        settleArmedSnap &&
        curateIdsSnap.size === 0 &&
        !memorySavedSnap &&
        configSnap.stageOnSettle === true &&
        storeRootSnap &&
        ((ctx.mode !== "print" && ctx.mode !== "json") || configSnap.allowHeadless) &&
        runMessagesSnap.length > 0
      ) {
        const evidence = extractCompactionEvidence(runMessagesSnap, ctx.cwd);
        if (
          !evidence.memorySaveCalled &&
          evidence.lessonCandidate &&
          evidence.lessonCandidate.evidenceKind === "verified_fix"
        ) {
          const classifierModel = resolveClassifierModel(ctx, configSnap);
          if (classifierModel && ctx.modelRegistry) {
            const stageRes = await stageCompactionLesson({
              repoRoot: storeRootSnap,
              candidate: evidence.lessonCandidate,
              classifier: ctx.modelRegistry,
              model: classifierModel,
              timeoutMs: configSnap.classifier.compactionTimeoutMs,
              parentSignal: ctx.signal,
              temperature: configSnap.classifier.temperature,
              sessionId: ctx.sessionManager?.getSessionId?.(),
              onUsage: (usage) => {
                pi.appendUsage({
                  kind: "memrec-settle-classify",
                  provider: classifierModel.provider,
                  model: classifierModel.id,
                  usage,
                  note: "verified_fix",
                });
              },
            });
            if (
              stageRes.staged &&
              state.initialized &&
              state.storeRoot === storeRootSnap
            ) {
              updatePendingLessonsStatus(ctx);
            }
          }
        }
      }
    } catch {
      clearRunState();
    }
  });

  pi.on("session_shutdown", (event, ctx) => {
    try {
      if (
        ctx.isProjectTrusted() &&
        state.initialized &&
        (event.reason === "quit" || event.reason === "new")
      ) {
        maybeWriteAutoShutdownHandoff(state.repoRoot, {
          hadEditsOrUnresolvedError: state.hadEdits || state.hasUnresolvedError,
          lastUserGoal: state.lastUserGoal,
          modifiedFiles: [...state.sessionModifiedFiles],
          lastFailedCommand: state.lastFailedCommand,
        });
      }
    } catch {
      // fail-open
    } finally {
      closeDbSafe();
      state.initialized = false;
      state.pendingCurateIds.clear();
      state.pendingCuratePrompt = null;
      state.currentRunMessages = [];
      state.currentRunSettleArmed = false;
      state.currentRunMemorySaved = false;
    }
  });
}

export function createMemoryRecommenderExtension(
  options: MemoryRecommenderExtensionOptions = {},
): ExtensionFactory {
  return (pi: ExtensionAPI): void => {
    registerMemoryRecommenderExtension(pi, options);
  };
}

export default function memoryRecommenderExtension(pi: ExtensionAPI): void {
  registerMemoryRecommenderExtension(pi);
}
