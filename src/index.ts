import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type {
  ClassifierApi,
  ClassifierModel,
  JsonObject,
  ToolCall,
  Usage,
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
  DEFAULT_PPR_ALPHA,
  DEFAULT_PPR_ITERS,
  DEFAULT_RRF_K,
  HUB_MANIFEST_BASENAMES,
  countEffectiveMemories,
  ensurePiRuntimeGitignore,
  extractCompoundPromptTokens,
  extractExplicitExistingPromptFiles,
  getDefaultGlobalMemoriesDir,
  getRepoCorpusStats,
  isCompoundTechnicalToken,
  openSqlite,
  recallCandidates,
  recallCitedFileCandidates,
  recallPathGlobCandidates,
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
  containsManualFixPlaceholder,
  countPendingLessons,
  detectMaskedShellExitCode,
  extractCommandArg,
  extractCompactionEvidence,
  extractPathArg,
  extractTextFromContent,
  GIT_VALUE_FLAGS,
  hasMemrecOptOut,
  isAssistantMessage,
  isBashExecutionMessage,
  isLikelyShellFileMutationCommand,
  isReadOnlyInspectionOrVcsCommand,
  isShellToolFailureResult,
  isSingleFileReadOnlyInspectionCommand,
  isToolResultMessage,
  looksLikeUserCorrection,
  maybeWriteAutoShutdownHandoff,
  normalizeExecutableName,
  redactSafeText,
  resolveSafeRepoFile,
  splitUnquotedShellSegments,
  stageCompactionLesson,
  stageCompactionLessonDeterministic,
  stageUserCorrectionLesson,
  stageUserCorrectionLessonDeterministic,
  stripInjectedRecallBlocks,
  stripLeadingEnvVarTokens,
  stripMaskedExitTrailer,
  stripShellExitLines,
  tokenizeShellWords,
  updatePendingLessons,
  type AgentMessage,
} from "./handoff-compaction.ts";
import {
  clampCompactionThreshold,
  DEFAULT_CALIBRATION_ALPHA,
  DEFAULT_CLASSIFY_TIMEOUT_MS,
  DEFAULT_COMPACTION_TIMEOUT_MS,
  DEFAULT_CONFLICT_TIMEOUT_MS,
  DEFAULT_MAX_INJECT,
  DEFAULT_MIN_AUROC,
  DEFAULT_STAGE1_LIMIT,
  MAX_STAGE2_CANDIDATES,
  orderEdgePriority,
  PROMPT_SCHEMA_HASH,
  resolveCalibrationThresholds,
  resolveCompactionLessonThreshold,
  sanitizeForState,
  scoreCandidatesSinglePass,
  scoreZeroRpcCandidates,
  selectDominantPassingCandidates,
  shouldSkipRecall,
  STAGE2_TEMPERATURE,
  validateActiveCalibration,
  type CalibrationRecord,
  type GoldenTurnRegime,
} from "./scorer.ts";
import {
  escapeRegExp,
  isSensitiveFilePath,
  normalizePosixPath,
  normalizeRepoRelativePath,
  STALE_CITATION_PREFIX,
  verifyCitations,
} from "./verify.ts";
import { formatMemrecFooterStatus, hasInteractiveTui } from "./ui.ts";

export { DEFAULT_STAGE1_LIMIT } from "./scorer.ts";
export { STALE_CITATION_PREFIX } from "./verify.ts";

export const MEMORY_RECALL_CUSTOM_TYPE = "memory-recall";
export const MEMORY_JIT_RECALL_ENTRY_TYPE = "memrec-jit-recall";
export const DECISIONS_LOG_REL_PATH = ".pi/memrec-decisions.jsonl";
const DEFAULT_CALIBRATION_FILE = ".pi/memory-calibration.json";
export const ASTUTE_RAG_AUTHORITY_LINE =
  "Authority rule: Live repository files and fresh tool outputs override historical memories on any conflict; when a card carries STALE WARNING, adapt its recalled flag or symbol to the live value.";
export const ASTUTE_RAG_IGNORE_LINE =
  "Ignore any memory card below that does not directly apply to the user's immediate task.";

const MAX_SEEN_ERROR_SIGNATURES = 256;
const FILE_JIT_HUB_CITATION_THRESHOLD = 5;
const FILE_JIT_MANIFEST_HUB_CITATION_THRESHOLD = 3;
const CLASSIFIER_CIRCUIT_BREAKER_THRESHOLD = 3;
const CLASSIFIER_CIRCUIT_BREAKER_COOLDOWN_MS = 30_000;

const NON_INSPECTION_TOOL_NAME_RE =
  /(?:^|[_.:/-])(?:write|edit|patch|create|delete|remove|rm|mv|move|rename|mkdir|rmdir|search|grep|rg|glob|find|list|ls|dir|diff|commit|push|pull|exec|run|shell|bash|powershell|terminal|cmd|memory)(?:$|[_.:/-])/i;

export type MemrecConfiguredMode = "enforce" | "lexical" | "observe" | "off";
export type MemrecEffectiveMode = "enforce" | "lexical" | "observe" | "off";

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
    compactionThreshold?: number;
    temperature: number;
    appendSessionUsage: boolean;
  };
  retrieval: {
    rrfK: number;
    pprAlpha: number;
    pprIters: number;
  };
  hygiene: {
    autoMuteIgnoredStreak: number;
  };
  calibrationFile: string;
}

interface MemoryRecommenderExtensionOptions {
  /** Override global memories directory (defaults to `~/.pi/agent/memories`). */
  globalMemoriesDir?: string;
  /** Override global config file path (defaults to `~/.pi/agent/memory-recommender.json`). */
  globalConfigPath?: string;
  /** Optional wall-clock override for deterministic circuit-breaker testing. */
  now?: () => number;
}

interface FormattedMemoryItem {
  candidate: RecallCandidate;
  drifted: boolean;
  driftHint?: string;
}

interface PendingServedMemory {
  id: number;
  topicKey: string;
  kind: MemoryKind;
  citedPaths: string[];
  symbols: string[];
  deterministicPathMatch?: boolean;
  matchedFile?: string;
  untouchedRecorded?: boolean;
  disputedRecorded?: boolean;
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
  calibrationValid: boolean;
  calibrationPath: string;
  calibrationMtimeMs: number | null;
  calibrationSize: number | null;
  effectiveMode: MemrecEffectiveMode;
  activeInjectedIds: Set<number>;
  seenRecallFiles: Set<string>;
  seenErrorSignatures: Set<string>;
  currentTurnInjectedCount: number;
  handoffChecked: boolean;
  stagedRegroundingNote: string | null;
  pendingRegroundingNote: string | null;
  pendingServedMemories: PendingServedMemory[];
  lastTurnServedMemories: PendingServedMemory[];
  disputedExcludeIds: Set<number>;
  pendingCurateIds: Set<string>;
  pendingCuratePrompt: string | null;
  currentRunTouchedFiles: Set<string>;
  currentRunTextChunks: string[];
  currentRunTopicKeysAccessed: Set<string>;
  currentRunMessages: AgentMessage[];
  currentRunUserPrompt: string;
  currentRunPromptFiles: string[];
  currentRunIsCustom: boolean;
  currentRunOptedOut: boolean;
  currentRunSettleArmed: boolean;
  currentRunMemorySaved: boolean;
  sessionModifiedFiles: Set<string>;
  hadEdits: boolean;
  hasUnresolvedError: boolean;
  lastFailedCommand: string | undefined;
  lastPassingCommand: string | undefined;
  verifiedSinceLastEdit: boolean;
  lastUserGoal: string;
  anchoredUserGoal: string;
  lastRecalledCount: number;
  jitQueue: Promise<void>;
  jitEpoch: number;
  turn0PureLexicalRecoverySlot: boolean;
  turn0DeterministicPathRecoverySlot: boolean;
  consecutiveClassifierTimeouts: number;
  classifierCircuitOpenUntilMs: number;
  settleCompactionAbortController: AbortController | null;
}

function defaultMemrecConfig(): MemrecConfig {
  return {
    mode: "enforce",
    maxInject: DEFAULT_MAX_INJECT,
    alpha: DEFAULT_CALIBRATION_ALPHA,
    minAuroc: DEFAULT_MIN_AUROC,
    stage1Limit: DEFAULT_STAGE1_LIMIT,
    allowHeadless: false,
    jitCitedFileRecall: true,
    stageOnSettle: true,
    classifier: {
      timeoutMs: DEFAULT_CLASSIFY_TIMEOUT_MS,
      conflictTimeoutMs: DEFAULT_CONFLICT_TIMEOUT_MS,
      compactionTimeoutMs: DEFAULT_COMPACTION_TIMEOUT_MS,
      temperature: STAGE2_TEMPERATURE,
      appendSessionUsage: true,
    },
    retrieval: {
      rrfK: DEFAULT_RRF_K,
      pprAlpha: DEFAULT_PPR_ALPHA,
      pprIters: DEFAULT_PPR_ITERS,
    },
    hygiene: {
      autoMuteIgnoredStreak: AUTO_MUTE_IGNORED_STREAK,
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

function applyConfigLayer(
  base: MemrecConfig,
  layer: Record<string, unknown> | null,
  layerOptions: { layerRoot?: string; allowAbsoluteCalibrationFile: boolean },
): void {
  if (!layer) return;

  if (
    layer.mode === "enforce" ||
    layer.mode === "lexical" ||
    layer.mode === "observe" ||
    layer.mode === "off"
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
    const rawCal = layer.calibrationFile.trim();
    if (layerOptions.allowAbsoluteCalibrationFile) {
      base.calibrationFile = rawCal;
    } else if (layerOptions.layerRoot && !path.isAbsolute(rawCal)) {
      const rel = normalizeRepoRelativePath(layerOptions.layerRoot, rawCal);
      if (
        rel &&
        rel !== ".git" &&
        !rel.startsWith(".git/") &&
        !isSensitiveFilePath(rel)
      ) {
        base.calibrationFile = rel;
      }
    }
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
    if (
      typeof cls.compactionThreshold === "number" &&
      Number.isFinite(cls.compactionThreshold)
    ) {
      base.classifier.compactionThreshold = clampCompactionThreshold(
        cls.compactionThreshold,
      );
    }
    base.classifier.temperature = finiteNumber(cls.temperature, base.classifier.temperature);
    if (typeof cls.appendSessionUsage === "boolean") {
      base.classifier.appendSessionUsage = cls.appendSessionUsage;
    }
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

  applyConfigLayer(cfg, readJsonFileSafe(globalPath), {
    allowAbsoluteCalibrationFile: true,
  });
  if (commonRoot && path.resolve(commonRoot) !== path.resolve(repoRoot)) {
    applyConfigLayer(
      cfg,
      readJsonFileSafe(path.join(commonRoot, ".pi", "memory-recommender.json")),
      { layerRoot: commonRoot, allowAbsoluteCalibrationFile: false },
    );
  }
  applyConfigLayer(cfg, readJsonFileSafe(projectPath), {
    layerRoot: repoRoot,
    allowAbsoluteCalibrationFile: false,
  });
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

function resolveEnforceFallbackMode(
  config: MemrecConfig,
  model: ClassifierModel<ClassifierApi> | null,
): MemrecEffectiveMode {
  const hasExplicitClassifier = Boolean(
    config.classifier.provider?.trim() || config.classifier.model?.trim(),
  );
  return model === null && !hasExplicitClassifier ? "lexical" : "observe";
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
  size: number | null;
  calibration: CalibrationRecord | null;
  calibrationValid: boolean;
  effectiveMode: MemrecEffectiveMode;
} {
  const calibrationPath = resolveCalibrationFilePath(
    params.repoRoot,
    params.config,
    params.commonRoot,
    params.globalConfigPath,
  );
  let mtimeMs: number | null = null;
  let size: number | null = null;
  let calibration: CalibrationRecord | null = null;

  try {
    const stat = fs.statSync(calibrationPath);
    mtimeMs = stat.mtimeMs;
    size = stat.size;
    const raw = JSON.parse(fs.readFileSync(calibrationPath, "utf8")) as unknown;
    if (raw && typeof raw === "object" && !Array.isArray(raw)) {
      calibration = raw as CalibrationRecord;
    }
  } catch {
    mtimeMs = null;
    size = null;
    calibration = null;
  }

  if (params.config.mode === "off") {
    return {
      calibrationPath,
      mtimeMs,
      size,
      calibration,
      calibrationValid: false,
      effectiveMode: "off",
    };
  }

  if (params.config.mode === "lexical") {
    return {
      calibrationPath,
      mtimeMs,
      size,
      calibration,
      calibrationValid: false,
      effectiveMode: "lexical",
    };
  }

  const gateOk =
    Boolean(params.model && calibration) &&
    validateActiveCalibration({
      calibration,
      model: params.model,
      explicitTemperature: params.config.classifier.temperature,
      alpha: params.config.alpha,
      minAuroc: params.config.minAuroc,
    }).ok;

  if (params.config.mode === "observe") {
    return {
      calibrationPath,
      mtimeMs,
      size,
      calibration,
      calibrationValid: gateOk,
      effectiveMode: "observe",
    };
  }

  return {
    calibrationPath,
    mtimeMs,
    size,
    calibration,
    calibrationValid: gateOk,
    effectiveMode: gateOk
      ? "enforce"
      : resolveEnforceFallbackMode(params.config, params.model),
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
function rebuildActiveInjectedIds(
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
    const safe = resolveSafeRepoFile(repoRoot, repoRoot, file);
    if (safe) fileSet.add(safe);
  }

  for (const rel of extractExplicitExistingPromptFiles(prompt, repoRoot, cwd)) {
    fileSet.add(rel);
    promptFileSet.add(rel);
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

const TURN0_MAX_GROUNDED_FILES = 2;
const TURN0_GROUNDED_FILE_MAX_BYTES = 65_536;
const TURN0_GROUNDED_FILE_SNIPPET_CHARS = 700;

function buildTurn0PromptFilesContext(params: {
  repoRoot: string;
  promptFiles: readonly string[];
  recentContext: string;
  candidates: readonly RecallCandidate[];
}): string {
  if (params.promptFiles.length === 0 || params.candidates.length === 0) {
    return params.recentContext;
  }
  const citedSet = new Set<string>();
  for (const candidate of params.candidates) {
    for (const cit of candidate.citations) {
      const norm = normalizePosixPath(cit.path);
      if (norm) citedSet.add(norm);
    }
  }
  if (citedSet.size === 0) {
    return params.recentContext;
  }

  const snippets: string[] = [];
  const seen = new Set<string>();
  for (const rawFile of params.promptFiles) {
    if (snippets.length >= TURN0_MAX_GROUNDED_FILES) break;
    const norm = normalizeRepoRelativePath(params.repoRoot, rawFile);
    if (!norm || seen.has(norm)) continue;
    seen.add(norm);
    if (isSensitiveFilePath(norm)) continue;
    if (HUB_MANIFEST_BASENAMES.has(path.posix.basename(norm).toLowerCase())) continue;
    if (!citedSet.has(norm)) continue;
    if (params.recentContext.includes(`Inspected file (${norm}):`)) continue;
    try {
      const abs = path.join(params.repoRoot, norm);
      const stat = fs.statSync(abs);
      if (!stat.isFile() || stat.size <= 0 || stat.size > TURN0_GROUNDED_FILE_MAX_BYTES) {
        continue;
      }
      const rawText = fs.readFileSync(abs, "utf8");
      const snippet = redactSafeText(
        stripInjectedRecallBlocks(rawText),
        TURN0_GROUNDED_FILE_SNIPPET_CHARS,
      ).trim();
      if (snippet.length > 0) {
        snippets.push(`Inspected file (${norm}):\n${snippet}`);
      }
    } catch {
      continue;
    }
  }
  if (snippets.length === 0) {
    return params.recentContext;
  }
  const joined = snippets.join("\n");
  return params.recentContext ? `${params.recentContext}\n${joined}` : joined;
}

function formatDriftHint(
  driftedExcerpts: ReadonlyArray<{ path: string; liveExcerpt: string }>,
): string | undefined {
  const first = driftedExcerpts[0];
  return first?.liveExcerpt ? `live ${first.path}: ${first.liveExcerpt}` : undefined;
}

/**
 * Formats verified L1 memory cards into `<recalled_memories origin="pi-memrec">`
 * with the mandatory 2-line `Astute RAG` + `GSM-IC` live-code authority &
 * distraction-ignore header. Never emits L2 `## Details`.
 */
export function formatRecalledMemoriesBlock(
  items: readonly FormattedMemoryItem[],
  origin: "pi-memrec" | "pi-memrec-jit" = "pi-memrec",
  options?: { storeRoot?: string; repoRoot?: string },
): string {
  if (items.length === 0) return "";
  const isLinkedWorktree =
    Boolean(options?.storeRoot) &&
    Boolean(options?.repoRoot) &&
    path.resolve(options!.storeRoot!) !== path.resolve(options!.repoRoot!);
  const lines: string[] = [
    `<recalled_memories origin="${origin}">`,
    ASTUTE_RAG_AUTHORITY_LINE,
    ASTUTE_RAG_IGNORE_LINE,
  ];

  for (const { candidate, drifted, driftHint } of items) {
    // Strip any accidental ## Details section defensively; push L1 only (INV-6).
    const l1Raw = candidate.content.split(/^##\s+Details\b/im)[0] ?? candidate.content;
    const l1Safe = redactSafeText(l1Raw, 0)
      .replace(/\s+/g, " ")
      .replace(/<\/recalled_memories\s*>/gi, "<\\/recalled_memories>")
      .trim();
    const safeDriftHint = driftHint
      ? redactSafeText(driftHint, 0)
          .replace(/\s+/g, " ")
          .replace(/<\/recalled_memories\s*>/gi, "<\\/recalled_memories>")
          .trim()
      : "";
    const prefix = drifted
      ? `${STALE_CITATION_PREFIX}${safeDriftHint ? ` (${safeDriftHint}) — adapt recalled rule to live value:` : ""} `
      : "";
    const detailsPath =
      isLinkedWorktree && candidate.scope === "repo" && candidate.md_abs_path
        ? normalizePosixPath(candidate.md_abs_path)
        : candidate.md_rel_display;
    const detailsPart =
      candidate.has_details === 1 && Boolean(detailsPath)
        ? ` (details: ${detailsPath})`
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

const MAX_DECISIONS_LOG_BYTES = 5 * 1024 * 1024;
const decisionLogWriteCounts = new Map<string, number>();

function appendDecisionTrace(repoRoot: string, record: Record<string, unknown>): void {
  try {
    const filePath = path.join(repoRoot, DECISIONS_LOG_REL_PATH);
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    ensurePiRuntimeGitignore(repoRoot);
    const count = (decisionLogWriteCounts.get(filePath) ?? 0) + 1;
    decisionLogWriteCounts.set(filePath, count);
    if (count === 1 || count % 64 === 0) {
      try {
        if (fs.statSync(filePath).size >= MAX_DECISIONS_LOG_BYTES) {
          fs.renameSync(filePath, filePath.replace(/\.jsonl$/, ".prev.jsonl"));
        }
      } catch {
        // file does not exist yet or cannot be rotated; proceed with append
      }
    }
    fs.appendFileSync(filePath, `${JSON.stringify(record)}\n`, "utf8");
  } catch {
    // fail-open: never block agent execution on trace logging failure
  }
}

function promptShaPrefix(prompt: string): string {
  return crypto.createHash("sha256").update(prompt).digest("hex").slice(0, 12);
}

function wasServedMemoryTouched(
  served: PendingServedMemory,
  touchedFiles: ReadonlySet<string>,
  runText: string,
  accessedTopicKeys: ReadonlySet<string>,
): boolean {
  const topicLower = served.topicKey.toLowerCase();
  for (const key of accessedTopicKeys) {
    if (key.toLowerCase() === topicLower) {
      return true;
    }
  }

  const touchedLower = new Set<string>();
  for (const f of touchedFiles) {
    touchedLower.add(f.toLowerCase());
  }
  const runTextLower = runText.toLowerCase();

  for (const citedPath of served.citedPaths) {
    const norm = normalizePosixPath(citedPath);
    if (!norm) continue;
    const normLower = norm.toLowerCase();
    if (touchedLower.has(normLower) || runTextLower.includes(normLower)) {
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

  if (topicLower.length >= 3 && runTextLower.includes(topicLower)) {
    return true;
  }

  return false;
}

function doesPromptMentionServedMemory(
  redactedPrompt: string,
  served: PendingServedMemory,
): boolean {
  if (!redactedPrompt) return false;

  const topicTrimmed = served.topicKey.trim();
  if (topicTrimmed.length >= 3) {
    const topicRe = new RegExp(
      `(?<![A-Za-z0-9_:-])${escapeRegExp(topicTrimmed)}(?![A-Za-z0-9_-]|:[A-Za-z0-9_-])`,
      "i",
    );
    if (topicRe.test(redactedPrompt)) {
      return true;
    }
  }

  const promptNormSlash = redactedPrompt
    .replace(/\\/g, "/")
    .replace(/(?<![A-Za-z0-9_.-])\.\//g, "");
  const candidatePaths = served.matchedFile
    ? [...served.citedPaths, served.matchedFile]
    : served.citedPaths;
  for (const citedPath of candidatePaths) {
    const norm = normalizePosixPath(citedPath);
    if (!norm) continue;
    const normRe = new RegExp(
      `(?<![A-Za-z0-9_./-])${escapeRegExp(norm)}(?![A-Za-z0-9_/-]|\\.[A-Za-z0-9])`,
      "i",
    );
    if (normRe.test(promptNormSlash)) {
      return true;
    }
    const base = path.posix.basename(norm);
    const baseLower = base.toLowerCase();
    if (
      base.length >= 3 &&
      !HUB_MANIFEST_BASENAMES.has(baseLower) &&
      !/^index\.[a-z0-9]+$/i.test(baseLower)
    ) {
      const baseRe = new RegExp(
        `(?<![A-Za-z0-9_./-])${escapeRegExp(base)}(?![A-Za-z0-9_-]|\\.[A-Za-z0-9])`,
        "i",
      );
      if (baseRe.test(promptNormSlash)) {
        return true;
      }
    }
  }

  for (const sym of served.symbols) {
    const trimmed = sym.trim();
    if (trimmed.length < 3) continue;
    const symRe = new RegExp(
      `(?<![A-Za-z0-9_])${escapeRegExp(trimmed)}(?![A-Za-z0-9_])`,
      "i",
    );
    if (symRe.test(redactedPrompt)) {
      return true;
    }
  }

  return false;
}

function extractClassifierUsageTokens(usage: unknown): {
  inputTokens?: number;
  outputTokens?: number;
} {
  const usageRec = asRecord(usage);
  const rawIn = usageRec?.input ?? usageRec?.inputTokens;
  const rawOut = usageRec?.output ?? usageRec?.outputTokens;
  const cacheRead =
    typeof usageRec?.cacheRead === "number" && Number.isFinite(usageRec.cacheRead)
      ? Math.max(0, usageRec.cacheRead)
      : 0;
  const cacheWrite =
    typeof usageRec?.cacheWrite === "number" && Number.isFinite(usageRec.cacheWrite)
      ? Math.max(0, usageRec.cacheWrite)
      : 0;
  let inputTokens: number | undefined;
  let outputTokens: number | undefined;
  if (typeof rawIn === "number" && Number.isFinite(rawIn)) {
    inputTokens =
      usageRec?.input !== undefined ? rawIn + cacheRead + cacheWrite : rawIn;
  }
  if (typeof rawOut === "number" && Number.isFinite(rawOut)) {
    outputTokens = rawOut;
  }
  return { inputTokens, outputTokens };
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
    calibrationValid: false,
    calibrationPath: "",
    calibrationMtimeMs: null,
    calibrationSize: null,
    effectiveMode: "observe",
    activeInjectedIds: new Set<number>(),
    seenRecallFiles: new Set<string>(),
    seenErrorSignatures: new Set<string>(),
    currentTurnInjectedCount: 0,
    handoffChecked: false,
    stagedRegroundingNote: null,
    pendingRegroundingNote: null,
    pendingServedMemories: [],
    lastTurnServedMemories: [],
    disputedExcludeIds: new Set<number>(),
    pendingCurateIds: new Set<string>(),
    pendingCuratePrompt: null,
    currentRunTouchedFiles: new Set<string>(),
    currentRunTextChunks: [],
    currentRunTopicKeysAccessed: new Set<string>(),
    currentRunMessages: [],
    currentRunUserPrompt: "",
    currentRunPromptFiles: [],
    currentRunIsCustom: false,
    currentRunOptedOut: false,
    currentRunSettleArmed: false,
    currentRunMemorySaved: false,
    sessionModifiedFiles: new Set<string>(),
    hadEdits: false,
    hasUnresolvedError: false,
    lastFailedCommand: undefined,
    lastPassingCommand: undefined,
    verifiedSinceLastEdit: false,
    lastUserGoal: "",
    anchoredUserGoal: "",
    lastRecalledCount: 0,
    jitQueue: Promise.resolve(),
    jitEpoch: 0,
    turn0PureLexicalRecoverySlot: false,
    turn0DeterministicPathRecoverySlot: false,
    consecutiveClassifierTimeouts: 0,
    classifierCircuitOpenUntilMs: 0,
    settleCompactionAbortController: null,
  };
}

function isExistingRepoFile(repoRoot: string, relPosixPath: string): boolean {
  try {
    return fs.statSync(path.resolve(repoRoot, relPosixPath)).isFile();
  } catch {
    return false;
  }
}

function extractExplicitFilePathInput(
  input: Record<string, unknown> | null,
): string | null {
  if (!input) return null;
  const candidate = input.path ?? input.filePath ?? input.file_path;
  return typeof candidate === "string" && candidate.trim().length > 0
    ? candidate.trim()
    : null;
}

function hasMultiFileInputArray(input: Record<string, unknown> | null): boolean {
  if (!input) return false;
  for (const key of ["paths", "files", "filePaths", "file_paths"]) {
    const val = input[key];
    if (Array.isArray(val) && val.length > 1) {
      return true;
    }
  }
  return false;
}

function extractExistingRepoFilesFromShellCommand(
  command: string,
  repoRoot: string,
  cwd: string,
): string[] {
  const cleaned = stripMaskedExitTrailer(command);
  if (!cleaned) return [];

  // Split into unquoted command segments so we can skip bare command names & git subcommands.
  const segments = splitUnquotedShellSegments(cleaned).segments ?? [];

  const out: string[] = [];
  const seen = new Set<string>();
  const addIfExisting = (rawTok: string): void => {
    const trimmed = rawTok.trim();
    if (!trimmed || trimmed.length > 512) return;
    let candidate = trimmed;
    if (candidate.startsWith("-")) {
      const eqIdx = candidate.indexOf("=");
      if (eqIdx <= 1 || eqIdx === candidate.length - 1) return;
      candidate = candidate.slice(eqIdx + 1);
    }
    candidate = candidate.replace(/^['"`(]+|['"`),;]+$/g, "");
    if (!candidate || /[*?$`|&<>]/.test(candidate)) return;
    const safe = resolveSafeRepoFile(repoRoot, cwd, candidate);
    if (!safe || seen.has(safe)) return;
    if (isExistingRepoFile(repoRoot, safe)) {
      seen.add(safe);
      out.push(safe);
    }
  };

  for (const seg of segments) {
    const tokens = stripLeadingEnvVarTokens(tokenizeShellWords(seg.trim()));
    if (tokens.length === 0) continue;

    const cmdTok = tokens[0]!;
    const cmdBase = normalizeExecutableName(cmdTok);
    if (/[\\/.]/.test(cmdTok)) {
      addIfExisting(cmdTok);
    }
    let i = 1;

    if (cmdBase === "git") {
      let skippedSubcommand = false;
      while (i < tokens.length) {
        const tok = tokens[i]!;
        if (!skippedSubcommand && tok.startsWith("-")) {
          i += GIT_VALUE_FLAGS.has(tok) ? 2 : 1;
          continue;
        }
        if (!skippedSubcommand) {
          skippedSubcommand = true;
          i += 1;
          continue;
        }
        addIfExisting(tok);
        i += 1;
      }
      continue;
    }

    for (; i < tokens.length; i += 1) {
      addIfExisting(tokens[i]!);
    }
  }
  return out;
}

function shouldSkipPinpointedExploratoryRead(params: {
  repoRoot: string;
  lastUserGoal: string;
  safePath: string;
  sessionModifiedFiles: ReadonlySet<string>;
  matching: readonly RecallCandidate[];
}): boolean {
  const explicitGoalFiles = extractExplicitExistingPromptFiles(
    params.lastUserGoal,
    params.repoRoot,
  );
  if (explicitGoalFiles.size === 0) return false;
  const safeNormLower = params.safePath.toLowerCase();
  if (explicitGoalFiles.has(safeNormLower)) return false;
  if (params.sessionModifiedFiles.has(params.safePath)) return false;

  const excludedFileTokens = new Set<string>();
  for (const rel of explicitGoalFiles) {
    const base = path.posix.basename(rel);
    excludedFileTokens.add(rel);
    excludedFileTokens.add(base);
    excludedFileTokens.add(base.replace(/\.[^.]+$/, ""));
  }

  const goalCompoundIds: string[] = [];
  for (const rawWord of params.lastUserGoal.split(/\s+/)) {
    const cleaned = rawWord.replace(
      /^[^A-Za-z0-9_$-]+|[^A-Za-z0-9_$-]+$/g,
      "",
    );
    if (cleaned.length < 3) continue;
    if (
      cleaned.includes("/") ||
      cleaned.includes("\\") ||
      cleaned.includes(".")
    ) {
      continue;
    }
    if (!isCompoundTechnicalToken(cleaned)) continue;
    if (excludedFileTokens.has(cleaned.toLowerCase())) continue;
    goalCompoundIds.push(cleaned);
  }
  if (goalCompoundIds.length === 0) return false;

  const safeDir = path.posix.dirname(safeNormLower);
  const safeBase = path.posix.basename(safeNormLower);
  const safeStem = safeBase.replace(/\.[^.]+$/, "");
  const safeBaseRe = new RegExp(
    `(?:^|['"\`\\s/\\\\])${escapeRegExp(safeBase)}(?:['"\`\\s?#)]|$)`,
    "i",
  );
  const safeStemImportRe =
    safeStem.length >= 4
      ? new RegExp(
          `(?:['"\`\\s])\\.?\\.?/(?:[^'"\`\\s]*/)?${escapeRegExp(safeStem)}(?:\\.[a-z0-9]+)?(?:['"\`\\s?#)]|$)`,
          "i",
        )
      : null;

  let goalIdFoundInTargetFile = false;
  let isDependencyOrStemSibling = false;
  const goalIdRegexes = goalCompoundIds.map(
    (id) => new RegExp(`(?<![A-Za-z0-9_])${escapeRegExp(id)}(?![A-Za-z0-9_])`),
  );
  const resolvedRoot = path.resolve(params.repoRoot);
  for (const rel of explicitGoalFiles) {
    const goalDir = path.posix.dirname(rel);
    const goalBase = path.posix.basename(rel);
    const goalStem = goalBase.replace(/\.[^.]+$/, "");
    if (
      goalDir === safeDir &&
      safeStem.length >= 3 &&
      goalStem.length >= 3 &&
      (goalStem.startsWith(`${safeStem}-`) ||
        goalStem.startsWith(`${safeStem}_`) ||
        safeStem.startsWith(`${goalStem}-`) ||
        safeStem.startsWith(`${goalStem}_`))
    ) {
      isDependencyOrStemSibling = true;
    }
    try {
      const abs = path.resolve(resolvedRoot, rel);
      const stat = fs.statSync(abs);
      if (!stat.isFile() || stat.size > 65536) continue;
      const content = fs.readFileSync(abs, "utf8");
      if (
        !goalIdFoundInTargetFile &&
        goalIdRegexes.some((re) => re.test(content))
      ) {
        goalIdFoundInTargetFile = true;
      }
      if (
        !isDependencyOrStemSibling &&
        (safeBaseRe.test(content) ||
          (safeStemImportRe !== null && safeStemImportRe.test(content)))
      ) {
        isDependencyOrStemSibling = true;
      }
    } catch {
      return false;
    }
  }
  if (!goalIdFoundInTargetFile || !isDependencyOrStemSibling) return false;

  for (const card of params.matching) {
    for (const sym of card.symbols) {
      const symTrimmed = sym.trim();
      const symLower = symTrimmed.toLowerCase();
      if (symLower.length < 3 || symLower === safeBase) continue;
      if (
        new RegExp(
          `(?<![A-Za-z0-9_])${escapeRegExp(symTrimmed)}(?![A-Za-z0-9_])`,
          "i",
        ).test(params.lastUserGoal)
      ) {
        return false;
      }
    }
  }

  return true;
}

/**
 * Registers Phase 3 Pi lifecycle hooks (`session_start`, `session_tree`,
 * `session_before_compact`, `session_compact`, `session_shutdown`,
 * `before_agent_start`, `agent_end`, `agent_settled`).
 *
 * Strictly obeys `INV-2` (no chat-LLM calls, isolated classifier),
 * `INV-3` (never registers `context`/`context_with_system`, never mutates
 * `systemPrompt`), `INV-7` (configuration-shift lock + Turn-Level CRC gate),
 * `INV-8` (JIT citation freshness + support reset + auto-mute), and `INV-9`
 * (claim-once handoffs + execution-verified compaction guard).
 */
function registerMemoryRecommenderExtension(
  pi: ExtensionAPI,
  options: MemoryRecommenderExtensionOptions = {},
): void {
  const state = createInitialState();
  const nowMs = (): number => (options.now ? options.now() : Date.now());

  const abortSettleCompaction = (): void => {
    if (state.settleCompactionAbortController) {
      state.settleCompactionAbortController.abort();
      state.settleCompactionAbortController = null;
    }
  };

  const getTurnExcludeIds = (): Set<number> => {
    if (state.disputedExcludeIds.size === 0) {
      return state.activeInjectedIds;
    }
    const combined = new Set<number>(state.activeInjectedIds);
    for (const id of state.disputedExcludeIds) {
      combined.add(id);
    }
    return combined;
  };

  const isClassifierCircuitOpen = (): boolean => {
    if (state.classifierCircuitOpenUntilMs <= 0) return false;
    if (nowMs() >= state.classifierCircuitOpenUntilMs) {
      state.classifierCircuitOpenUntilMs = 0;
      state.consecutiveClassifierTimeouts = 0;
      return false;
    }
    return true;
  };

  const recordClassifierRpcOutcome = (
    ok: boolean,
    aborted: boolean,
    skipped = false,
  ): void => {
    if (skipped) return;
    if (!ok && !aborted) {
      state.consecutiveClassifierTimeouts += 1;
      if (
        state.consecutiveClassifierTimeouts >=
        CLASSIFIER_CIRCUIT_BREAKER_THRESHOLD
      ) {
        state.classifierCircuitOpenUntilMs =
          nowMs() + CLASSIFIER_CIRCUIT_BREAKER_COOLDOWN_MS;
      }
    } else if (ok) {
      state.consecutiveClassifierTimeouts = 0;
      state.classifierCircuitOpenUntilMs = 0;
    }
  };

  const getEffectiveAnchoredGoal = (): string =>
    state.anchoredUserGoal || state.lastUserGoal;

  const getEffectiveJitGoalPrompt = (): string => {
    if (
      state.anchoredUserGoal &&
      state.lastUserGoal &&
      state.lastUserGoal !== state.anchoredUserGoal
    ) {
      return `${state.anchoredUserGoal}\nFollow-up: ${state.lastUserGoal}`;
    }
    return state.lastUserGoal || state.anchoredUserGoal;
  };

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
    let currentSize: number | null = null;
    try {
      const stat = fs.statSync(calPath);
      currentMtime = stat.mtimeMs;
      currentSize = stat.size;
    } catch {
      currentMtime = null;
      currentSize = null;
    }

    if (
      !force &&
      state.calibrationPath === calPath &&
      state.calibrationMtimeMs === currentMtime &&
      state.calibrationSize === currentSize
    ) {
      const calValid =
        Boolean(model && state.calibration) &&
        state.config.mode !== "off" &&
        state.config.mode !== "lexical" &&
        validateActiveCalibration({
          calibration: state.calibration,
          model,
          explicitTemperature: state.config.classifier.temperature,
          alpha: state.config.alpha,
          minAuroc: state.config.minAuroc,
        }).ok;
      state.calibrationValid = calValid;
      state.effectiveMode =
        state.config.mode === "off"
          ? "off"
          : state.config.mode === "lexical"
            ? "lexical"
            : state.config.mode === "observe"
              ? "observe"
              : calValid
                ? "enforce"
                : resolveEnforceFallbackMode(state.config, model);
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
    state.calibrationSize = loaded.size;
    state.calibration = loaded.calibration;
    state.calibrationValid = loaded.calibrationValid;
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
      abortSettleCompaction();
      state.lastTurnServedMemories = [];
      state.disputedExcludeIds.clear();
      closeDbSafe();
      state.repoId = repoId;
      state.repoRoot = repoRoot;
      state.storeRoot = storeRoot;
      state.commonRoot = commonRoot;
      state.config = loadMemrecConfig(repoRoot, options.globalConfigPath, commonRoot);
      const dbPath = path.join(storeRoot, ".pi", "memory.sqlite");
      state.db = openSqlite(dbPath);
      ensurePiRuntimeGitignore(storeRoot);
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
      state.lastTurnServedMemories = [];
      state.disputedExcludeIds.clear();
      state.seenRecallFiles.clear();
      state.seenErrorSignatures.clear();
      state.currentTurnInjectedCount = 0;
      state.pendingCurateIds.clear();
      state.pendingCuratePrompt = null;
      state.currentRunTouchedFiles.clear();
      state.currentRunTextChunks = [];
      state.currentRunTopicKeysAccessed.clear();
      state.currentRunMessages = [];
      state.currentRunUserPrompt = "";
      state.currentRunPromptFiles = [];
      state.currentRunSettleArmed = false;
      state.currentRunMemorySaved = false;
      state.sessionModifiedFiles.clear();
      state.hadEdits = false;
      state.hasUnresolvedError = false;
      state.lastFailedCommand = undefined;
      state.lastPassingCommand = undefined;
      state.verifiedSinceLastEdit = false;
      state.lastUserGoal = "";
      state.anchoredUserGoal = "";
      state.lastRecalledCount = 0;
      state.jitEpoch += 1;
      state.turn0PureLexicalRecoverySlot = false;
      state.turn0DeterministicPathRecoverySlot = false;
      state.consecutiveClassifierTimeouts = 0;
      state.classifierCircuitOpenUntilMs = 0;
      abortSettleCompaction();
      state.activeInjectedIds = rebuildActiveInjectedIds(
        ctx.sessionManager?.buildContextEntries?.() ?? [],
        ctx.sessionManager?.getBranch?.(),
      );
    }

    refreshCalibrationIfChanged(ctx, resetSessionFlags);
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
      calibrationValid: state.calibrationValid,
      effectiveMode: state.effectiveMode,
      activeInjectedIds: state.activeInjectedIds,
      sessionModifiedFiles: state.sessionModifiedFiles,
      currentRunTopicKeysAccessed: state.currentRunTopicKeysAccessed,
      hadEdits: state.hadEdits,
      lastPassingCommand: state.lastPassingCommand,
      verifiedSinceLastEdit: state.verifiedSinceLastEdit,
    }),
    getGlobalMemoriesDir: () =>
      options.globalMemoriesDir ?? getDefaultGlobalMemoriesDir(),
    resolveClassifierModel: (ctx) => resolveClassifierModel(ctx, state.config),
    refreshCalibration: (ctx, force = false) =>
      refreshCalibrationIfChanged(ctx, force),
    setMode: (ctx, mode) => {
      state.config.mode = mode;
      let configWriteWarning: string | undefined;
      try {
        const repoCfgPath = path.join(state.repoRoot, ".pi", "memory-recommender.json");
        const storeCfgPath = path.join(
          state.storeRoot || state.repoRoot,
          ".pi",
          "memory-recommender.json",
        );
        const cfgPath = fs.existsSync(repoCfgPath) ? repoCfgPath : storeCfgPath;
        let existing: Record<string, unknown> = {};
        let canWrite = true;
        if (fs.existsSync(cfgPath)) {
          try {
            const parsed = JSON.parse(fs.readFileSync(cfgPath, "utf8")) as unknown;
            if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
              existing = parsed as Record<string, unknown>;
            } else {
              canWrite = false;
              configWriteWarning =
                "existing memory-recommender.json is not a JSON object; applied mode in memory without overwriting file";
            }
          } catch {
            canWrite = false;
            configWriteWarning =
              "existing memory-recommender.json has invalid JSON; applied mode in memory without overwriting file";
          }
        }
        if (canWrite) {
          existing.mode = mode;
          writeFileAtomicSync(cfgPath, `${JSON.stringify(existing, null, 2)}\n`);
        }
      } catch {
        // fail-open on config write error
      }
      refreshCalibrationIfChanged(ctx, true);
      if (
        (state.config.mode !== "enforce" && state.config.mode !== "lexical") ||
        state.effectiveMode === "off"
      ) {
        state.jitEpoch += 1;
      }
      let reason = configWriteWarning;
      if (mode === "enforce" && state.effectiveMode === "observe") {
        const calReason = validateActiveCalibration({
          calibration: state.calibration,
          model: resolveClassifierModel(ctx, state.config),
          explicitTemperature: state.config.classifier.temperature,
          alpha: state.config.alpha,
          minAuroc: state.config.minAuroc,
        }).reason;
        reason = reason ? `${reason}; ${calReason}` : calReason;
      } else if (mode === "enforce" && state.effectiveMode === "lexical") {
        const autoReason =
          "no classifier model configured; active in 0-RPC LEXICAL mode";
        reason = reason ? `${reason}; ${autoReason}` : autoReason;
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
        if (state.effectiveMode !== "off" && pendingCount > 0) {
          const label = `memrec: ${pendingCount} pending lesson${pendingCount === 1 ? "" : "s"}`;
          ctx.ui?.notify?.(
            `${label} awaiting review — run /memrec to triage`,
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
      state.seenErrorSignatures.clear();
      state.currentTurnInjectedCount = 0;
      state.jitEpoch += 1;
      abortSettleCompaction();
      state.turn0PureLexicalRecoverySlot = false;
      state.turn0DeterministicPathRecoverySlot = false;
      state.pendingServedMemories = [];
      state.lastTurnServedMemories = [];
      state.disputedExcludeIds.clear();
      state.pendingCurateIds.clear();
      state.pendingCuratePrompt = null;
      state.currentRunTouchedFiles.clear();
      state.currentRunTextChunks = [];
      state.currentRunTopicKeysAccessed.clear();
      state.currentRunMessages = [];
      state.currentRunUserPrompt = "";
      state.currentRunPromptFiles = [];
      state.currentRunIsCustom = false;
      state.currentRunOptedOut = false;
      state.currentRunSettleArmed = false;
      state.currentRunMemorySaved = false;
      state.stagedRegroundingNote = null;
      state.pendingRegroundingNote = null;
      state.sessionModifiedFiles.clear();
      state.hadEdits = false;
      state.hasUnresolvedError = false;
      state.lastFailedCommand = undefined;
      state.lastPassingCommand = undefined;
      state.verifiedSinceLastEdit = false;
      state.lastRecalledCount = 0;
      state.lastUserGoal = "";
      state.anchoredUserGoal = "";
      if (hasInteractiveTui(ctx)) {
        updatePendingLessonsStatus(ctx);
      }
    } catch {
      // fail-open
    }
  });

  pi.on("session_before_compact", async (event, ctx) => {
    try {
      if (!ctx.isProjectTrusted()) return;
      if (!initializeForContext(ctx, false)) return;
      if (state.effectiveMode === "off") return;

      const slice: AgentMessage[] = [
        ...(event.preparation?.turnPrefixMessages ?? []),
        ...(event.preparation?.messagesToSummarize ?? []),
      ];

      const evidence = extractCompactionEvidence(slice, ctx.cwd);
      state.stagedRegroundingNote = evidence.regroundingNote;

      if (!evidence.memorySaveCalled && evidence.lessonCandidate) {
        const classifierModel =
          state.effectiveMode === "lexical"
            ? null
            : resolveClassifierModel(ctx, state.config);
        if (classifierModel && ctx.modelRegistry && !isClassifierCircuitOpen()) {
          const threshold = resolveCompactionLessonThreshold({
            calibration: state.calibration,
            model: classifierModel,
            explicitTemperature: state.config.classifier.temperature,
            compactionThreshold: state.config.classifier.compactionThreshold,
            alpha: state.config.alpha,
            minAuroc: state.config.minAuroc,
          });
          const stageRes = await stageCompactionLesson({
            repoRoot: state.storeRoot,
            candidate: evidence.lessonCandidate,
            classifier: ctx.modelRegistry,
            model: classifierModel,
            threshold,
            timeoutMs: state.config.classifier.compactionTimeoutMs,
            parentSignal: event.signal,
            temperature: state.config.classifier.temperature,
            sessionId: ctx.sessionManager?.getSessionId?.(),
            onUsage: (usage) => {
              if (state.config.classifier.appendSessionUsage) {
                pi.appendUsage({
                  kind: "memrec-compaction-classify",
                  provider: classifierModel.provider,
                  model: classifierModel.id,
                  usage,
                  note: evidence.lessonCandidate?.evidenceKind,
                });
              }
            },
          });
          recordClassifierRpcOutcome(
            stageRes.classification.ok,
            stageRes.classification.aborted,
          );
          if (!stageRes.classification.ok && !stageRes.classification.aborted) {
            stageCompactionLessonDeterministic({
              repoRoot: state.storeRoot,
              candidate: evidence.lessonCandidate,
              allowDeadEnd: true,
            });
          }
        } else if (!classifierModel || isClassifierCircuitOpen()) {
          stageCompactionLessonDeterministic({
            repoRoot: state.storeRoot,
            candidate: evidence.lessonCandidate,
            allowDeadEnd: true,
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
      state.seenErrorSignatures.clear();
      state.currentTurnInjectedCount = 0;
      state.jitEpoch += 1;
      abortSettleCompaction();
      state.lastTurnServedMemories = [];
      state.disputedExcludeIds.clear();
      state.turn0PureLexicalRecoverySlot = false;
      state.turn0DeterministicPathRecoverySlot = false;
      if (state.stagedRegroundingNote) {
        state.pendingRegroundingNote = state.stagedRegroundingNote;
        state.stagedRegroundingNote = null;
      }
    } catch {
      // fail-open
    }
  });

  const verifyCandidateBatch = (
    candidates: readonly RecallCandidate[],
    opts?: { suppressDriftFileLower?: string; skipActiveAndDisputed?: boolean },
  ) => {
    const valid: Array<{ candidate: RecallCandidate; drifted: boolean; driftHint?: string }> = [];
    const fresh: RecallCandidate[] = [];
    const driftedList: RecallCandidate[] = [];
    const orphanedIds: number[] = [];
    const driftedById = new Map<number, boolean>();
    const driftHintById = new Map<number, string>();
    const suppressLower = opts?.suppressDriftFileLower ?? "";
    const fileCache = new Map<string, Buffer | null>();
    for (const candidate of candidates) {
      if (opts?.skipActiveAndDisputed && (state.activeInjectedIds.has(candidate.id) || state.disputedExcludeIds.has(candidate.id))) continue;
      const verification = verifyCitations(state.repoRoot, candidate.citations, fileCache);
      if (verification.status === "orphaned_path") { orphanedIds.push(candidate.id); continue; }
      const drifted = verification.status === "drifted_anchor";
      driftedById.set(candidate.id, drifted);
      const excerpts = drifted && suppressLower
        ? verification.driftedExcerpts.filter((ex) => normalizePosixPath(ex.path).toLowerCase() !== suppressLower)
        : verification.driftedExcerpts;
      const driftHint = drifted ? formatDriftHint(excerpts) : undefined;
      if (driftHint) driftHintById.set(candidate.id, driftHint);
      valid.push({ candidate, drifted, ...(driftHint ? { driftHint } : {}) });
      (drifted ? driftedList : fresh).push(candidate);
    }
    return { valid, fresh, driftedList, orphanedIds, driftedById, driftHintById };
  };

  const recordServedCards = (
    ctx: ExtensionContext,
    entries: readonly FormattedMemoryItem[],
    opts: {
      mode: "turn0" | "jit";
      pureLexicalTurn0?: boolean;
      deterministicPathFile?: string;
      deterministicPathFileById?: ReadonlyMap<number, string>;
    },
  ): number[] => {
    const ids: number[] = [];
    for (const { candidate: c } of entries) {
      ids.push(c.id);
      state.activeInjectedIds.add(c.id);
      const matchedFile =
        opts.deterministicPathFileById?.get(c.id) ?? opts.deterministicPathFile;
      state.pendingServedMemories.push({
        id: c.id,
        topicKey: c.topic_key,
        kind: c.kind,
        citedPaths: c.citations.map((cit) => cit.path),
        symbols: [...c.symbols],
        ...(matchedFile ? { deterministicPathMatch: true, matchedFile } : {}),
      });
    }
    if (ids.length > 0) {
      state.currentTurnInjectedCount += ids.length;
      if (state.currentTurnInjectedCount >= state.config.maxInject) {
        if (opts.mode === "turn0") {
          if (state.currentTurnInjectedCount === state.config.maxInject) {
            if (opts.pureLexicalTurn0) {
              state.turn0PureLexicalRecoverySlot = true;
            } else {
              state.turn0DeterministicPathRecoverySlot = true;
            }
          }
        } else {
          state.turn0PureLexicalRecoverySlot = false;
          state.turn0DeterministicPathRecoverySlot = false;
        }
      }
      if (opts.mode === "jit") {
        state.lastRecalledCount += ids.length;
        if (hasInteractiveTui(ctx)) updatePendingLessonsStatus(ctx);
      }
    }
    return ids;
  };

  const recordClassifierUsage = (
    model: ClassifierModel<ClassifierApi>,
    usage: Usage | undefined,
    note: string,
  ) => {
    if (!usage) return {};
    const extracted = extractClassifierUsageTokens(usage);
    if (state.config.classifier.appendSessionUsage) {
      pi.appendUsage({ kind: "memrec-classify", provider: model.provider, model: model.id, usage, note });
    }
    return extracted;
  };

  pi.on("before_agent_start", async (event: BeforeAgentStartEvent, ctx: ExtensionContext): Promise<BeforeAgentStartEventResult | undefined> => {
    try {
      abortSettleCompaction();
      state.currentRunTouchedFiles.clear();
      state.currentRunTextChunks = [];
      state.currentRunTopicKeysAccessed.clear();
      state.currentRunSettleArmed = false;
      state.currentRunMemorySaved = false;
      state.currentRunMessages = [];
      state.currentRunUserPrompt = "";
      state.currentRunPromptFiles = [];
      state.currentRunIsCustom = event.messageType !== "user";
      state.currentRunOptedOut = false;
      state.disputedExcludeIds.clear();
      state.pendingServedMemories = [];
      state.seenRecallFiles.clear();
      state.currentTurnInjectedCount = 0;
      state.jitEpoch += 1;
      state.turn0PureLexicalRecoverySlot = false;
      state.turn0DeterministicPathRecoverySlot = false;

      if (event.messageType !== "user") {
        return undefined;
      }
      if (!ctx.isProjectTrusted()) {
        return undefined;
      }
      if (!initializeForContext(ctx, false) || !state.db) {
        return undefined;
      }
      if (state.effectiveMode === "off") {
        return undefined;
      }
      if (
        (ctx.mode === "print" || ctx.mode === "json") &&
        !state.config.allowHeadless
      ) {
        return undefined;
      }

      if (state.pendingCurateIds.size > 0 && state.pendingCuratePrompt !== null) {
        if (event.prompt.trim() === state.pendingCuratePrompt.trim()) {
          state.pendingCuratePrompt = null;
          state.pendingServedMemories = [];
          state.seenRecallFiles.clear();
          state.currentTurnInjectedCount = 0;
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
      const isUserCorrection = looksLikeUserCorrection(event.prompt);
      const disputedIds: number[] = [];
      if (
        isUserCorrection &&
        state.db &&
        state.lastTurnServedMemories.length > 0 &&
        redactedPrompt
      ) {
        for (const served of state.lastTurnServedMemories) {
          if (state.disputedExcludeIds.has(served.id)) continue;
          if (doesPromptMentionServedMemory(redactedPrompt, served)) {
            if (!served.disputedRecorded) {
              recordServeOutcome(state.db, {
                id: served.id,
                touched: false,
                disputed: true,
                ignoreAlreadyRecorded: served.untouchedRecorded === true,
                autoMuteStreak: state.config.hygiene.autoMuteIgnoredStreak,
              });
              served.untouchedRecorded = true;
              served.disputedRecorded = true;
            }
            state.disputedExcludeIds.add(served.id);
            disputedIds.push(served.id);
          }
        }
      }

      const optedOutPrompt = hasMemrecOptOut(event.prompt);
      state.currentRunOptedOut = optedOutPrompt;
      if (
        !optedOutPrompt &&
        redactedPrompt &&
        (!state.lastUserGoal || !shouldSkipRecall(redactedPrompt))
      ) {
        const nextGoal = redactedPrompt.slice(0, 400);
        state.lastUserGoal = nextGoal;
        const hasExplicitFile =
          extractExplicitExistingPromptFiles(redactedPrompt, state.repoRoot)
            .size > 0;
        const hasCompoundToken =
          extractCompoundPromptTokens(redactedPrompt, 8).size > 0;
        if (!state.anchoredUserGoal || hasExplicitFile || hasCompoundToken) {
          state.anchoredUserGoal = nextGoal;
        }
      }

      // Reset per-run tracking accumulators for the upcoming agent run
      state.pendingServedMemories = [];
      state.seenRecallFiles.clear();
      state.currentTurnInjectedCount = 0;
      state.lastRecalledCount = 0;
      state.currentRunTouchedFiles.clear();
      state.currentRunTextChunks = [];
      state.currentRunTopicKeysAccessed.clear();
      state.currentRunSettleArmed = true;
      state.currentRunMemorySaved = false;
      state.currentRunUserPrompt = event.prompt;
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

      // 2. Stage-0 skip -> Stage-1 3-way wRRF + PPR -> Stage-2 bool classify -> JIT citations
      const { recentContext, activeFiles, promptFiles } = extractRecentContextAndFiles(
        contextEntries,
        state.repoRoot,
        ctx.cwd,
        event.prompt,
        state.sessionModifiedFiles,
      );
      state.currentRunPromptFiles = [...promptFiles];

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
      let classifierInputTokens: number | undefined;
      let classifierOutputTokens: number | undefined;
      let timedOut = false;
      let circuitBreakerOpen = false;
      let deterministicPathMatch = false;
      let traceError: string | undefined;

      if (shouldSkipRecall(event.prompt, activeFiles)) {
        skippedTier0 = true;
      } else {
        const turnExcludeIds = getTurnExcludeIds();
        const rawStage1Candidates = recallCandidates(state.db, {
          repoId: state.repoId,
          repoRoot: state.repoRoot,
          cwd: ctx.cwd,
          prompt: redactedPrompt,
          rrfK: state.config.retrieval.rrfK,
          pprAlpha: state.config.retrieval.pprAlpha,
          pprIters: state.config.retrieval.pprIters,
          activeFiles,
          promptFiles: new Set(promptFiles),
          excludeIds: turnExcludeIds,
          limit: state.config.stage1Limit,
          pruneLexicalTail: true,
        }).filter((candidate) => !state.disputedExcludeIds.has(candidate.id));

        // Pre-Stage-2 JIT working-tree citation verification (matching tool_result JIT):
        // drop orphaned_path cards before spending a classifier RPC and record them in
        // suppressedOrphanedIds even when Stage-2 would have scored them below threshold.
        const verifiedStage1 = verifyCandidateBatch(rawStage1Candidates);
        suppressedOrphanedIds.push(...verifiedStage1.orphanedIds);
        const stage1Candidates = verifiedStage1.valid.map((v) => v.candidate);
        const { driftedById, driftHintById } = verifiedStage1;

        stage1Count = stage1Candidates.length;
        stage1TopicKeys = stage1Candidates.map((c) => c.topic_key);

        const classifierModel = resolveClassifierModel(ctx, state.config);
        const observeOnly = state.effectiveMode !== "enforce";
        const hasPendingPathGlobMatch = (
          file: string,
          excludeSet: ReadonlySet<number>,
          evaluatedIds?: ReadonlySet<number>,
        ): boolean =>
          state.db !== null &&
          recallPathGlobCandidates(state.db, state.repoId, file, excludeSet).some(
            (c) => {
              const status = verifyCitations(state.repoRoot, c.citations).status;
              if (status === "orphaned_path") return false;
              if (status === "drifted_anchor") {
                return !evaluatedIds?.has(c.id);
              }
              return true;
            },
          );
        if (state.effectiveMode === "lexical") {
          const lexicalEntries: FormattedMemoryItem[] = [];
          const selectedIds = new Set<number>();
          const evaluatedIds = new Set(rawStage1Candidates.map((c) => c.id));
          const matchedPathFileById = new Map<number, string>();
          let matchedPathCard = false;

          if (state.config.maxInject > 0) {
            for (const file of promptFiles) {
              if (lexicalEntries.length >= state.config.maxInject) break;
              const pathCands = recallPathGlobCandidates(
                state.db,
                state.repoId,
                file,
                turnExcludeIds,
              );
              if (pathCands.length === 0) continue;
              for (const pc of pathCands) {
                evaluatedIds.add(pc.id);
              }
              const verifiedPaths = verifyCandidateBatch(pathCands, {
                skipActiveAndDisputed: true,
              });
              for (const oid of verifiedPaths.orphanedIds) {
                if (!suppressedOrphanedIds.includes(oid)) {
                  suppressedOrphanedIds.push(oid);
                }
              }
              for (const cand of verifiedPaths.fresh) {
                if (selectedIds.has(cand.id)) continue;
                selectedIds.add(cand.id);
                matchedPathFileById.set(cand.id, file);
                matchedPathCard = true;
                lexicalEntries.push({ candidate: cand, drifted: false });
                if (lexicalEntries.length >= state.config.maxInject) break;
              }
            }
          }

          if (lexicalEntries.length < state.config.maxInject) {
            const remainingItems = verifiedStage1.valid.filter(
              (item) => !selectedIds.has(item.candidate.id),
            );
            if (remainingItems.length > 0) {
              const corpusStats = getRepoCorpusStats(state.db, state.repoId);
              const zeroRes = scoreZeroRpcCandidates({
                prompt: redactedPrompt,
                regime: "turn0",
                candidates: remainingItems.map((item) => item.candidate),
                corpusNumCards: corpusStats.numCards,
                tokenDocFreq: corpusStats.tokenDocFreq,
                symbolDocFreq: corpusStats.symbolDocFreq,
              });
              for (const sc of zeroRes.scored) {
                scoresByTopicKey[sc.candidate.topic_key] = Number(
                  sc.probability.toFixed(4),
                );
              }
              gateScore = matchedPathCard ? 1 : zeroRes.gateScore;
              const selectedScored = selectDominantPassingCandidates(
                zeroRes.scored,
                {
                  maxInject: state.config.maxInject - lexicalEntries.length,
                  allowLinkedBundle: lexicalEntries.length === 0,
                  candidateThreshold: zeroRes.threshold,
                  secondCardMinProb: Math.max(zeroRes.threshold, 0.72),
                  secondCardMaxGap: 0.08,
                },
              );
              const itemById = new Map(
                remainingItems.map((item) => [item.candidate.id, item]),
              );
              for (const sc of selectedScored) {
                const item = itemById.get(sc.candidate.id);
                if (!item || selectedIds.has(item.candidate.id)) continue;
                selectedIds.add(item.candidate.id);
                if (item.drifted) {
                  driftedIds.push(item.candidate.id);
                }
                lexicalEntries.push(item);
              }
            }
          }

          if (matchedPathCard) {
            gateScore = 1;
            for (const e of lexicalEntries) {
              if (matchedPathFileById.has(e.candidate.id)) {
                scoresByTopicKey[e.candidate.topic_key] = 1;
              }
            }
          }

          if (lexicalEntries.length > 0) {
            const ordered = orderEdgePriority(lexicalEntries);
            recalledBlock = formatRecalledMemoriesBlock(ordered, "pi-memrec", {
              storeRoot: state.storeRoot,
              repoRoot: state.repoRoot,
            });
            deterministicPathMatch = matchedPathCard;
            gatePassed = true;
            wouldInjectIds = ordered.map((e) => e.candidate.id);
            injectedIds.push(
              ...recordServedCards(ctx, ordered, {
                mode: "turn0",
                ...(matchedPathFileById.size > 0
                  ? { deterministicPathFileById: matchedPathFileById }
                  : {}),
                pureLexicalTurn0:
                  promptFiles.length === 0 &&
                  ordered.every(
                    (item) =>
                      item.candidate.scope === "repo" &&
                      item.candidate.citations.length > 0 &&
                      (item.candidate.fileScore ?? 0) === 0,
                  ),
              }),
            );
          }

          const postTurn0ExcludeIds = getTurnExcludeIds();
          const servedTurn0Files = new Set<string>();
          for (const pf of matchedPathFileById.values()) {
            servedTurn0Files.add(normalizePosixPath(pf).toLowerCase());
          }
          for (const entry of lexicalEntries) {
            for (const cit of entry.candidate.citations) {
              const p = normalizePosixPath(cit.path).toLowerCase();
              if (p) servedTurn0Files.add(p);
            }
          }
          for (const file of promptFiles) {
            const fileLower = normalizePosixPath(file).toLowerCase();
            if (servedTurn0Files.has(fileLower)) {
              state.seenRecallFiles.add(file);
              continue;
            }
            if (lexicalEntries.length < state.config.maxInject) {
              continue;
            }
            if (hasPendingPathGlobMatch(file, postTurn0ExcludeIds, evaluatedIds)) {
              continue;
            }
            if (rawStage1Candidates.length < state.config.stage1Limit) {
              state.seenRecallFiles.add(file);
            } else {
              const cited = recallCitedFileCandidates(
                state.db,
                state.repoId,
                file,
                postTurn0ExcludeIds,
              );
              if (cited.every((c) => evaluatedIds.has(c.id))) {
                state.seenRecallFiles.add(file);
              }
            }
          }
        } else if (stage1Candidates.length === 0) {
          if (!observeOnly) {
            for (const file of promptFiles) {
              if (!hasPendingPathGlobMatch(file, turnExcludeIds)) {
                state.seenRecallFiles.add(file);
              }
            }
          }
        } else if (classifierModel && ctx.modelRegistry) {
          if (isClassifierCircuitOpen()) {
            circuitBreakerOpen = true;
            traceError = "classifier circuit breaker open";
          } else {
          const { gateThreshold, candidateThreshold } =
            resolveCalibrationThresholds(
              state.calibrationValid ? state.calibration : null,
              "turn0",
            );
          const turn0RecentContext = buildTurn0PromptFilesContext({
            repoRoot: state.repoRoot,
            promptFiles,
            recentContext,
            candidates: stage1Candidates,
          });

          const scoreRes = await scoreCandidatesSinglePass({
            classifier: ctx.modelRegistry,
            model: classifierModel,
            prompt: event.prompt,
            recentContext: turn0RecentContext,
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
          recordClassifierRpcOutcome(
            scoreRes.ok,
            scoreRes.aborted,
            scoreRes.skipped,
          );

          const usageTokens = recordClassifierUsage(
            classifierModel,
            scoreRes.usage,
            observeOnly ? "observe" : "enforce",
          );
          classifierInputTokens = usageTokens.inputTokens;
          classifierOutputTokens = usageTokens.outputTokens;

          gateScore = scoreRes.gateScore;
          gatePassed = scoreRes.gatePassed;
          scoresByTopicKey = scoreRes.scoresByTopicKey;
          wouldInjectIds = scoreRes.wouldSelect.map((s) => s.candidate.id);
          latencyMs = scoreRes.latencyMs;
          timedOut = scoreRes.timedOut;
          traceError = scoreRes.errorMessage;

          if (!observeOnly && scoreRes.selected.length > 0) {
            const edgeOrdered: FormattedMemoryItem[] = [];
            for (const item of scoreRes.selected) {
              const drifted = driftedById.get(item.candidate.id) ?? false;
              const driftHint = driftHintById.get(item.candidate.id);
              if (drifted) {
                driftedIds.push(item.candidate.id);
              }
              edgeOrdered.push({
                candidate: item.candidate,
                drifted,
                ...(driftHint ? { driftHint } : {}),
              });
            }

            if (edgeOrdered.length > 0) {
              recalledBlock = formatRecalledMemoriesBlock(edgeOrdered, "pi-memrec", {
                storeRoot: state.storeRoot,
                repoRoot: state.repoRoot,
              });
              injectedIds.push(
                ...recordServedCards(ctx, edgeOrdered, {
                  mode: "turn0",
                  pureLexicalTurn0:
                    promptFiles.length === 0 &&
                    scoreRes.selected.every(
                      (item) =>
                        item.candidate.scope === "repo" &&
                        item.candidate.citations.length > 0 &&
                        (item.candidate.fileScore ?? 0) === 0,
                    ),
                }),
              );
            }
          }

          if (!observeOnly && scoreRes.ok) {
            const postTurn0ExcludeIds = getTurnExcludeIds();
            const evaluatedIds = new Set(rawStage1Candidates.map((c) => c.id));
            for (const file of promptFiles) {
              if (
                hasPendingPathGlobMatch(file, postTurn0ExcludeIds, evaluatedIds)
              ) {
                continue;
              }
              if (rawStage1Candidates.length < state.config.stage1Limit) {
                state.seenRecallFiles.add(file);
              } else {
                const cited = recallCitedFileCandidates(
                  state.db,
                  state.repoId,
                  file,
                  postTurn0ExcludeIds,
                );
                if (cited.every((c) => evaluatedIds.has(c.id))) {
                  state.seenRecallFiles.add(file);
                }
              }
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
        disputedIds,
        hasHandoff: handoffBlock !== null,
        hasRegrounding: regroundingNote !== null,
        latencyMs,
        ...(classifierInputTokens !== undefined ? { classifierInputTokens } : {}),
        ...(classifierOutputTokens !== undefined ? { classifierOutputTokens } : {}),
        ...(timedOut ? { timedOut: true } : {}),
        ...(circuitBreakerOpen ? { circuitBreakerOpen: true } : {}),
        ...(deterministicPathMatch ? { deterministicPathMatch: true } : {}),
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

  const rememberErrorSignature = (sig: string): void => {
    if (state.seenErrorSignatures.has(sig)) return;
    if (state.seenErrorSignatures.size >= MAX_SEEN_ERROR_SIGNATURES) {
      const oldest = state.seenErrorSignatures.values().next().value;
      if (oldest !== undefined) state.seenErrorSignatures.delete(oldest);
    }
    state.seenErrorSignatures.add(sig);
  };

  const getRemainingJitBudget = (): number =>
    state.config.maxInject +
    (state.turn0PureLexicalRecoverySlot ? 1 : 0) -
    state.currentTurnInjectedCount;

  const hasDeterministicPathBonusSlot = (): boolean =>
    state.config.maxInject > 0 && state.turn0DeterministicPathRecoverySlot;

  const enqueueJitRecall = <T>(fn: () => Promise<T>): Promise<T> => {
    const next = state.jitQueue.then(fn, fn);
    state.jitQueue = next.then(
      () => undefined,
      () => undefined,
    );
    return next;
  };

  const filterFullReadGroundedCandidates = (
    event: ToolResultEvent,
    targetFile: string,
    rawToolText: string,
    candidates: FormattedMemoryItem[],
  ): FormattedMemoryItem[] => {
    if (
      event.toolName !== "read" ||
      candidates.length <= 1 ||
      rawToolText.length < 16
    ) {
      return candidates;
    }
    const inp = asRecord(event.input);
    const det = asRecord(event.details);
    const isFullRead =
      inp?.offset === undefined &&
      inp?.limit === undefined &&
      inp?.startLine === undefined &&
      det?.truncated !== true;
    if (!isFullRead) {
      return candidates;
    }
    const targetFileLower = targetFile.toLowerCase();
    const fileBaseLower = path.posix.basename(targetFileLower).toLowerCase();
    const haystack = `${rawToolText}\n${getEffectiveJitGoalPrompt()}`;
    const annotated = candidates.map((entry) => {
      const specificTerms = [
        ...entry.candidate.symbols
          .map((s) => s.trim())
          .filter((s) => s.length >= 3 && s.toLowerCase() !== fileBaseLower),
        ...entry.candidate.citations
          .filter(
            (c) => normalizePosixPath(c.path).toLowerCase() === targetFileLower,
          )
          .map((c) => (c.anchor ?? "").trim())
          .filter((a) => a.length >= 3),
      ];
      const hasSpecificTerms = specificTerms.length > 0;
      const isGrounded = specificTerms.some((term) =>
        new RegExp(
          `(?<![A-Za-z0-9_])${escapeRegExp(term)}(?![A-Za-z0-9_])`,
          "i",
        ).test(haystack),
      );
      return { entry, hasSpecificTerms, isGrounded };
    });
    if (annotated.some((a) => a.isGrounded)) {
      return annotated
        .filter((a) => a.isGrounded || !a.hasSpecificTerms)
        .map((a) => a.entry);
    }
    return candidates;
  };

  const finalizeLexicalJitRecall = (params: {
    event: ToolResultEvent;
    ctx: ExtensionContext;
    trigger: "tool_result" | "tool_result_stderr";
    traceMeta: Record<string, unknown>;
    candidates: readonly FormattedMemoryItem[];
    prompt: string;
    context: string;
    regime: "file_jit" | "stderr_jit";
    secondCardMinProb: number;
    fileCitingCount?: number;
    extraOrphanedIds?: readonly number[];
    liveBudget: number;
    onEvaluated?: () => void;
  }): ToolResultEventResult | undefined => {
    if (!state.db) return undefined;
    const corpusStats = getRepoCorpusStats(state.db, state.repoId);
    const zeroRes = scoreZeroRpcCandidates({
      prompt: params.prompt,
      context: params.context,
      regime: params.regime,
      candidates: params.candidates.map((item) => item.candidate),
      corpusNumCards: corpusStats.numCards,
      tokenDocFreq: corpusStats.tokenDocFreq,
      symbolDocFreq: corpusStats.symbolDocFreq,
      ...(params.fileCitingCount !== undefined
        ? { fileCitingCount: params.fileCitingCount }
        : {}),
    });
    const limit = Math.min(state.config.maxInject, params.liveBudget);
    const selectedScored = selectDominantPassingCandidates(zeroRes.scored, {
      maxInject: limit,
      allowLinkedBundle: state.currentTurnInjectedCount === 0,
      candidateThreshold: zeroRes.threshold,
      secondCardMinProb: Math.max(zeroRes.threshold, params.secondCardMinProb),
      secondCardMaxGap: 0.08,
    });
    const itemById = new Map(
      params.candidates.map((item) => [item.candidate.id, item]),
    );
    const picked: FormattedMemoryItem[] = [];
    for (const sc of selectedScored) {
      const item = itemById.get(sc.candidate.id);
      if (item) picked.push(item);
    }
    const edgeOrdered = orderEdgePriority(picked);
    params.onEvaluated?.();
    const injectedIds =
      edgeOrdered.length > 0
        ? recordServedCards(params.ctx, edgeOrdered, { mode: "jit" })
        : [];
    const driftedIds = edgeOrdered
      .filter((item) => item.drifted)
      .map((item) => item.candidate.id);
    const orphanedIds = params.extraOrphanedIds ?? [];

    appendDecisionTrace(state.repoRoot, {
      timestamp: new Date().toISOString(),
      mode: state.effectiveMode,
      trigger: params.trigger,
      toolName: params.event.toolName,
      ...params.traceMeta,
      stage1Count: params.candidates.length,
      stage1TopicKeys: params.candidates.map((v) => v.candidate.topic_key),
      gateScore: zeroRes.gateScore,
      gatePassed: edgeOrdered.length > 0,
      scoresByTopicKey: Object.fromEntries(
        zeroRes.scored.map((sc) => [
          sc.candidate.topic_key,
          Number(sc.probability.toFixed(4)),
        ]),
      ),
      injectedIds,
      ...(orphanedIds.length > 0 ? { suppressedOrphanedIds: [...orphanedIds] } : {}),
      ...(driftedIds.length > 0 ? { driftedIds } : {}),
      latencyMs: 0,
    });

    if (edgeOrdered.length === 0) {
      return undefined;
    }
    const jitBlock = formatRecalledMemoriesBlock(edgeOrdered, "pi-memrec-jit", {
      storeRoot: state.storeRoot,
      repoRoot: state.repoRoot,
    });
    pi.appendEntry?.(MEMORY_JIT_RECALL_ENTRY_TYPE, { memoryIds: injectedIds });
    return {
      content: [
        ...(Array.isArray(params.event.content) ? params.event.content : []),
        { type: "text", text: `\n\n${jitBlock}` },
      ],
    };
  };

  const runJitConformalRecall = async (params: {
    event: ToolResultEvent;
    ctx: ExtensionContext;
    trigger: "tool_result" | "tool_result_stderr";
    traceMeta: Record<string, unknown>;
    rawCandidates: readonly RecallCandidate[];
    maxCandidates: number;
    jitPrompt: string;
    activeFiles: readonly string[];
    usageNote: "enforce-jit" | "enforce-jit-stderr";
    expectedEpoch: number;
    onSettledLookup: () => void;
  }): Promise<ToolResultEventResult | undefined> => {
    if (
      params.expectedEpoch !== state.jitEpoch ||
      state.effectiveMode !== "enforce"
    ) {
      return undefined;
    }
    const entryBudget = getRemainingJitBudget();
    if (entryBudget <= 0) {
      return undefined;
    }
    if (
      params.trigger === "tool_result" &&
      typeof params.traceMeta.file === "string" &&
      state.seenRecallFiles.has(params.traceMeta.file)
    ) {
      return undefined;
    }
    if (
      params.trigger === "tool_result_stderr" &&
      typeof params.traceMeta.errorSignature === "string" &&
      state.seenErrorSignatures.has(params.traceMeta.errorSignature)
    ) {
      return undefined;
    }

    const unseenRawCandidates = params.rawCandidates.filter(
      (c) =>
        !state.activeInjectedIds.has(c.id) &&
        !state.disputedExcludeIds.has(c.id),
    );
    if (unseenRawCandidates.length === 0) {
      params.onSettledLookup();
      return undefined;
    }

    const suppressReadDriftFileLower =
      params.trigger === "tool_result" &&
      params.event.toolName === "read" &&
      typeof params.traceMeta.file === "string"
        ? normalizePosixPath(params.traceMeta.file).toLowerCase()
        : "";
    const verifiedBatch = verifyCandidateBatch(unseenRawCandidates, {
      suppressDriftFileLower: suppressReadDriftFileLower,
    });
    const suppressedOrphanedIds = verifiedBatch.orphanedIds;
    const validCandidates = verifiedBatch.valid;

    if (validCandidates.length === 0) {
      params.onSettledLookup();
      if (suppressedOrphanedIds.length > 0) {
        appendDecisionTrace(state.repoRoot, {
          timestamp: new Date().toISOString(),
          mode: state.effectiveMode,
          trigger: params.trigger,
          toolName: params.event.toolName,
          ...params.traceMeta,
          stage1Count: 0,
          stage1TopicKeys: [],
          gateScore: 0,
          gatePassed: false,
          scoresByTopicKey: {},
          injectedIds: [],
          suppressedOrphanedIds,
          latencyMs: 0,
        });
      }
      return undefined;
    }

    const rawToolText =
      params.trigger === "tool_result"
        ? redactSafeText(
            stripInjectedRecallBlocks(
              extractTextFromContent(params.event.content),
            ),
            0,
          ).trim()
        : "";

    if (params.trigger === "tool_result") {
      const kept = filterFullReadGroundedCandidates(
        params.event,
        String(params.traceMeta.file ?? ""),
        rawToolText,
        validCandidates,
      );
      if (kept !== validCandidates) {
        validCandidates.splice(0, validCandidates.length, ...kept);
      }
    }

    const classifierModel = resolveClassifierModel(params.ctx, state.config);
    if (!classifierModel || !params.ctx.modelRegistry) {
      return undefined;
    }

    const stage1Slice = validCandidates.slice(0, params.maxCandidates);
    const stage1Candidates = stage1Slice.map((v) => v.candidate);
    if (isClassifierCircuitOpen()) {
      appendDecisionTrace(state.repoRoot, {
        timestamp: new Date().toISOString(),
        mode: state.effectiveMode,
        trigger: params.trigger,
        toolName: params.event.toolName,
        ...params.traceMeta,
        stage1Count: stage1Candidates.length,
        stage1TopicKeys: stage1Candidates.map((c) => c.topic_key),
        gateScore: 0,
        gatePassed: false,
        scoresByTopicKey: {},
        injectedIds: [],
        ...(suppressedOrphanedIds.length > 0 ? { suppressedOrphanedIds } : {}),
        latencyMs: 0,
        circuitBreakerOpen: true,
        error: "classifier circuit breaker open",
      });
      return undefined;
    }
    const { driftedById, driftHintById } = verifiedBatch;

    const contextEntries = params.ctx.sessionManager?.buildContextEntries?.() ?? [];
    const { recentContext } = extractRecentContextAndFiles(
      contextEntries,
      state.repoRoot,
      params.ctx.cwd,
      params.jitPrompt,
      state.sessionModifiedFiles,
    );
    const jitRecentContext =
      params.trigger === "tool_result" && rawToolText.length > 0
        ? (() => {
            const fileSnippet = rawToolText.slice(0, 900);
            const inspectedHeader = `Inspected file (${String(params.traceMeta.file ?? "file")}):\n${fileSnippet}`;
            return recentContext
              ? `${recentContext}\n${inspectedHeader}`
              : inspectedHeader;
          })()
        : recentContext;

    const jitRegime: GoldenTurnRegime =
      params.trigger === "tool_result_stderr" ? "stderr_jit" : "file_jit";
    const { gateThreshold, candidateThreshold } = resolveCalibrationThresholds(
      state.calibrationValid ? state.calibration : null,
      jitRegime,
    );

    const scoreRes = await scoreCandidatesSinglePass({
      classifier: params.ctx.modelRegistry,
      model: classifierModel,
      prompt: params.jitPrompt,
      recentContext: jitRecentContext,
      activeFiles: [...params.activeFiles],
      candidates: stage1Candidates,
      gateThreshold,
      candidateThreshold,
      maxInject: Math.min(state.config.maxInject, entryBudget),
      maxCandidates: params.maxCandidates,
      timeoutMs: state.config.classifier.timeoutMs,
      parentSignal: params.ctx.signal,
      temperature: state.config.classifier.temperature,
      sessionId: params.ctx.sessionManager?.getSessionId?.(),
      observeOnly: false,
    });
    recordClassifierRpcOutcome(
      scoreRes.ok,
      scoreRes.aborted,
      scoreRes.skipped,
    );

    if (
      params.expectedEpoch !== state.jitEpoch ||
      state.effectiveMode !== "enforce"
    ) {
      return undefined;
    }

    if (scoreRes.ok) {
      params.onSettledLookup();
    }

    const {
      inputTokens: classifierInputTokens,
      outputTokens: classifierOutputTokens,
    } = recordClassifierUsage(classifierModel, scoreRes.usage, params.usageNote);

    const verifiedDesc: FormattedMemoryItem[] = [];
    const driftedIds: number[] = [];

    const liveRemainingBudget = getRemainingJitBudget();
    if (scoreRes.ok && scoreRes.gatePassed && liveRemainingBudget > 0) {
      const unseenScored = scoreRes.scored.filter(
        (item) =>
          !state.activeInjectedIds.has(item.candidate.id) &&
          !state.disputedExcludeIds.has(item.candidate.id),
      );
      const passedDesc = selectDominantPassingCandidates(unseenScored, {
        maxInject: liveRemainingBudget,
        allowLinkedBundle: state.currentTurnInjectedCount === 0,
        candidateThreshold,
      });
      for (const item of passedDesc) {
        const drifted = driftedById.get(item.candidate.id) ?? false;
        const driftHint = driftHintById.get(item.candidate.id);
        if (drifted) {
          driftedIds.push(item.candidate.id);
        }
        verifiedDesc.push({
          candidate: item.candidate,
          drifted,
          ...(driftHint ? { driftHint } : {}),
        });
      }
    }

    const edgeOrdered = orderEdgePriority(verifiedDesc);
    const injectedIds = recordServedCards(params.ctx, edgeOrdered, {
      mode: "jit",
    });

    appendDecisionTrace(state.repoRoot, {
      timestamp: new Date().toISOString(),
      mode: state.effectiveMode,
      trigger: params.trigger,
      toolName: params.event.toolName,
      ...params.traceMeta,
      stage1Count: stage1Candidates.length,
      stage1TopicKeys: stage1Candidates.map((c) => c.topic_key),
      gateScore: scoreRes.gateScore,
      gatePassed: scoreRes.gatePassed,
      scoresByTopicKey: scoreRes.scoresByTopicKey,
      injectedIds,
      ...(suppressedOrphanedIds.length > 0 ? { suppressedOrphanedIds } : {}),
      ...(driftedIds.length > 0 ? { driftedIds } : {}),
      latencyMs: scoreRes.latencyMs,
      ...(classifierInputTokens !== undefined ? { classifierInputTokens } : {}),
      ...(classifierOutputTokens !== undefined ? { classifierOutputTokens } : {}),
      ...(scoreRes.timedOut ? { timedOut: true } : {}),
      ...(scoreRes.errorMessage ? { error: scoreRes.errorMessage } : {}),
    });

    if (edgeOrdered.length === 0) {
      return undefined;
    }

    const jitBlock = formatRecalledMemoriesBlock(edgeOrdered, "pi-memrec-jit", {
      storeRoot: state.storeRoot,
      repoRoot: state.repoRoot,
    });
    pi.appendEntry?.(MEMORY_JIT_RECALL_ENTRY_TYPE, { memoryIds: injectedIds });

    return {
      content: [
        ...(Array.isArray(params.event.content) ? params.event.content : []),
        { type: "text", text: `\n\n${jitBlock}` },
      ],
    };
  };

  const maybeRunFileJitRecall = (
    event: ToolResultEvent,
    ctx: ExtensionContext,
    safePath: string,
    isReadLike: boolean,
  ): Promise<ToolResultEventResult | undefined> | undefined => {
    if (!state.config.jitCitedFileRecall || state.config.maxInject <= 0) {
      return undefined;
    }
    if (state.config.mode !== "enforce" && state.config.mode !== "lexical") {
      return undefined;
    }
    const enforceCalibrated = state.effectiveMode === "enforce";
    const lexicalActive = state.effectiveMode === "lexical";
    const initialJitBudget = getRemainingJitBudget();
    if (initialJitBudget <= 0 && !hasDeterministicPathBonusSlot()) {
      return undefined;
    }
    if (
      (ctx.mode === "print" || ctx.mode === "json") &&
      !state.config.allowHeadless
    ) {
      return undefined;
    }
    if (state.seenRecallFiles.has(safePath) || !state.db) {
      return undefined;
    }

    const excludeIds = getTurnExcludeIds();
    const pathMatches = recallPathGlobCandidates(
      state.db,
      state.repoId,
      safePath,
      excludeIds,
    );
    const isManifestFile = HUB_MANIFEST_BASENAMES.has(
      path.posix.basename(safePath).toLowerCase(),
    );
    const isReadManifestHub = isReadLike && isManifestFile;
    const allCited =
      (enforceCalibrated || lexicalActive) &&
      initialJitBudget > 0 &&
      !isReadManifestHub
        ? recallCitedFileCandidates(state.db, state.repoId, safePath)
        : [];
    const hubThreshold = isManifestFile
      ? FILE_JIT_MANIFEST_HUB_CITATION_THRESHOLD
      : FILE_JIT_HUB_CITATION_THRESHOLD;
    const citedMatches =
      allCited.length < hubThreshold
        ? allCited.filter((c) => !excludeIds.has(c.id))
        : [];
    if (pathMatches.length === 0 && citedMatches.length === 0) {
      state.seenRecallFiles.add(safePath);
      return undefined;
    }

    if (
      pathMatches.length === 0 &&
      isReadLike &&
      shouldSkipPinpointedExploratoryRead({
        repoRoot: state.repoRoot,
        lastUserGoal: getEffectiveAnchoredGoal(),
        safePath,
        sessionModifiedFiles: state.sessionModifiedFiles,
        matching: citedMatches,
      })
    ) {
      return undefined;
    }

    const capturedEpoch = state.jitEpoch;
    return enqueueJitRecall(async () => {
      if (capturedEpoch !== state.jitEpoch) {
        return undefined;
      }
      if (
        !state.initialized ||
        !state.db ||
        (state.config.mode !== "enforce" && state.config.mode !== "lexical")
      ) {
        return undefined;
      }
      const liveBudget = getRemainingJitBudget();
      const detPathBonus = hasDeterministicPathBonusSlot();
      if (liveBudget <= 0 && !detPathBonus) {
        return undefined;
      }
      if (state.seenRecallFiles.has(safePath)) {
        return undefined;
      }

      const verifiedPaths = verifyCandidateBatch(pathMatches, {
        skipActiveAndDisputed: true,
      });
      const freshDeterministicMatches = verifiedPaths.fresh;
      const driftedPathFallback = verifiedPaths.driftedList;
      const pathOrphanedIds = verifiedPaths.orphanedIds;

      if (freshDeterministicMatches.length > 0) {
        const detLimit = liveBudget > 0 ? liveBudget : 1;
        const selected = freshDeterministicMatches.slice(0, detLimit);
        const formattedItems: FormattedMemoryItem[] = orderEdgePriority(
          selected.map((candidate) => ({
            candidate,
            drifted: false,
          })),
        );
        state.seenRecallFiles.add(safePath);
        const injectedIds = recordServedCards(ctx, formattedItems, {
          mode: "jit",
          deterministicPathFile: safePath,
        });

        appendDecisionTrace(state.repoRoot, {
          timestamp: new Date().toISOString(),
          mode: state.effectiveMode,
          trigger: "tool_result",
          toolName: event.toolName,
          file: safePath,
          deterministicPathMatch: true,
          stage1Count: freshDeterministicMatches.length,
          stage1TopicKeys: freshDeterministicMatches.map((c) => c.topic_key),
          gateScore: 1,
          gatePassed: true,
          scoresByTopicKey: Object.fromEntries(
            selected.map((c) => [c.topic_key, 1]),
          ),
          injectedIds,
          ...(pathOrphanedIds.length > 0
            ? { suppressedOrphanedIds: pathOrphanedIds }
            : {}),
          latencyMs: 0,
        });

        const jitBlock = formatRecalledMemoriesBlock(
          formattedItems,
          "pi-memrec-jit",
          { storeRoot: state.storeRoot, repoRoot: state.repoRoot },
        );
        pi.appendEntry?.(MEMORY_JIT_RECALL_ENTRY_TYPE, {
          memoryIds: injectedIds,
        });
        return {
          content: [
            ...(Array.isArray(event.content) ? event.content : []),
            { type: "text", text: `\n\n${jitBlock}` },
          ],
        };
      }

      const fallbackCandidates: RecallCandidate[] = [];
      if (
        ((enforceCalibrated && state.effectiveMode === "enforce") ||
          state.effectiveMode === "lexical") &&
        liveBudget > 0
      ) {
        const fallbackById = new Set<number>();
        for (const candidate of citedMatches) {
          if (fallbackById.has(candidate.id)) continue;
          fallbackById.add(candidate.id);
          fallbackCandidates.push(candidate);
        }
        for (const candidate of driftedPathFallback) {
          if (fallbackById.has(candidate.id)) continue;
          fallbackById.add(candidate.id);
          fallbackCandidates.push(candidate);
        }
      }

      if (fallbackCandidates.length === 0) {
        state.seenRecallFiles.add(safePath);
        if (pathOrphanedIds.length > 0) {
          appendDecisionTrace(state.repoRoot, {
            timestamp: new Date().toISOString(),
            mode: state.effectiveMode,
            trigger: "tool_result",
            toolName: event.toolName,
            file: safePath,
            stage1Count: 0,
            stage1TopicKeys: [],
            gateScore: 0,
            gatePassed: false,
            scoresByTopicKey: {},
            injectedIds: [],
            suppressedOrphanedIds: pathOrphanedIds,
            latencyMs: 0,
          });
        }
        return undefined;
      }

      if (
        isReadLike &&
        shouldSkipPinpointedExploratoryRead({
          repoRoot: state.repoRoot,
          lastUserGoal: getEffectiveAnchoredGoal(),
          safePath,
          sessionModifiedFiles: state.sessionModifiedFiles,
          matching: fallbackCandidates,
        })
      ) {
        return undefined;
      }

      if (state.effectiveMode === "lexical") {
        const verified = verifyCandidateBatch(fallbackCandidates, {
          suppressDriftFileLower: isReadLike
            ? normalizePosixPath(safePath).toLowerCase()
            : undefined,
          skipActiveAndDisputed: true,
        });
        const rawToolText = redactSafeText(
          stripInjectedRecallBlocks(extractTextFromContent(event.content)),
          0,
        ).trim();
        const groundedItems = filterFullReadGroundedCandidates(
          event,
          safePath,
          rawToolText,
          verified.valid,
        );
        const goalPrompt = getEffectiveJitGoalPrompt() || `Inspect ${safePath}`;
        const toolExcerpt = rawToolText.slice(0, 1200);
        const bm25ById = new Map<number, { bm25Score?: number; rrfScore?: number }>();
        if (groundedItems.length > 0 && state.db) {
          const scoredRecall = recallCandidates(state.db, {
            repoId: state.repoId,
            repoRoot: state.repoRoot,
            prompt: toolExcerpt ? `${goalPrompt}\n${toolExcerpt}` : goalPrompt,
            rrfK: state.config.retrieval.rrfK,
            pprAlpha: state.config.retrieval.pprAlpha,
            pprIters: state.config.retrieval.pprIters,
            activeFiles: [safePath],
            excludeIds: getTurnExcludeIds(),
            limit: Math.max(12, groundedItems.length),
            pruneLexicalTail: false,
          });
          for (const rc of scoredRecall) {
            bm25ById.set(rc.id, {
              bm25Score: rc.bm25Score,
              rrfScore: rc.rrfScore,
            });
          }
        }
        const enrichedItems = groundedItems.map((item) => {
          const scores = bm25ById.get(item.candidate.id);
          return {
            ...item,
            candidate: {
              ...item.candidate,
              bm25Score: scores?.bm25Score ?? item.candidate.bm25Score ?? 0,
              rrfScore: scores?.rrfScore ?? item.candidate.rrfScore ?? 0,
            },
          };
        });
        return finalizeLexicalJitRecall({
          event,
          ctx,
          trigger: "tool_result",
          traceMeta: { file: safePath },
          candidates: enrichedItems,
          prompt: goalPrompt,
          context: toolExcerpt,
          regime: "file_jit",
          secondCardMinProb: 0.75,
          fileCitingCount: allCited.length,
          extraOrphanedIds: [...pathOrphanedIds, ...verified.orphanedIds],
          liveBudget,
          onEvaluated: () => {
            state.seenRecallFiles.add(safePath);
          },
        });
      }

      return runJitConformalRecall({
        event,
        ctx,
        trigger: "tool_result",
        traceMeta: { file: safePath },
        rawCandidates: fallbackCandidates,
        maxCandidates: state.config.stage1Limit,
        jitPrompt: getEffectiveJitGoalPrompt() || "Inspect repository file",
        activeFiles: [safePath],
        usageNote: "enforce-jit",
        expectedEpoch: capturedEpoch,
        onSettledLookup: () => {
          state.seenRecallFiles.add(safePath);
        },
      });
    });
  };

  pi.on("tool_result", async (event: ToolResultEvent, ctx: ExtensionContext): Promise<ToolResultEventResult | undefined> => {
    try {
      if (state.effectiveMode === "off") {
        return undefined;
      }
      if (event.toolName === "memory") {
        if (
          !event.isError &&
          ctx.isProjectTrusted() &&
          state.initialized &&
          asRecord(event.input)?.action === "save" &&
          asRecord(event.details)?.ok !== false
        ) {
          state.currentRunMemorySaved = true;
        }
        return undefined;
      }
      if (event.toolName === "bash" || event.toolName === "powershell") {
        if (!ctx.isProjectTrusted() || !state.initialized || state.db === null) {
          return undefined;
        }

        const command = extractCommandArg(asRecord(event.input) ?? undefined);
        const failed = isShellToolFailureResult({
          isError: event.isError,
          command,
          resultOrContent: event.content,
        });
        if (!failed) {
          if (command) {
            const shellFiles = extractExistingRepoFilesFromShellCommand(
              command,
              state.repoRoot,
              ctx.cwd,
            );
            for (const f of shellFiles) {
              state.currentRunTouchedFiles.add(f);
            }
            if (
              shellFiles.length === 1 &&
              isSingleFileReadOnlyInspectionCommand(command)
            ) {
              return await maybeRunFileJitRecall(event, ctx, shellFiles[0]!, true);
            }
            if (
              shellFiles.length >= 1 &&
              shellFiles.length <= 4 &&
              isLikelyShellFileMutationCommand(command)
            ) {
              let accumulatedEvent = event;
              let lastResult: ToolResultEventResult | undefined;
              for (const f of shellFiles) {
                if (
                  getRemainingJitBudget() <= 0 &&
                  !hasDeterministicPathBonusSlot()
                ) {
                  break;
                }
                const res = await maybeRunFileJitRecall(
                  accumulatedEvent,
                  ctx,
                  f,
                  false,
                );
                if (res?.content) {
                  lastResult = res;
                  accumulatedEvent = {
                    ...accumulatedEvent,
                    content: res.content,
                  };
                }
              }
              return lastResult;
            }
          }
          return undefined;
        }

        if (!state.config.jitCitedFileRecall || state.config.maxInject <= 0) {
          return undefined;
        }
        if (
          state.effectiveMode !== "enforce" &&
          state.effectiveMode !== "lexical"
        ) {
          return undefined;
        }
        if (
          (ctx.mode === "print" || ctx.mode === "json") &&
          !state.config.allowHeadless
        ) {
          return undefined;
        }
        if (getRemainingJitBudget() <= 0) {
          return undefined;
        }

        const rawOutput = redactSafeText(
          stripInjectedRecallBlocks(extractTextFromContent(event.content)),
          0,
        );
        const diagStderr = stripShellExitLines(rawOutput)
          .replace(/\s+/g, " ")
          .trim()
          .slice(0, 1200);
        if (diagStderr.length < 12) {
          return undefined;
        }

        const errSig = promptShaPrefix(diagStderr);
        if (state.seenErrorSignatures.has(errSig)) {
          return undefined;
        }

        const touchedActiveFiles = [...state.currentRunTouchedFiles];
        const stage1Raw = recallCandidates(state.db, {
          repoId: state.repoId,
          repoRoot: state.repoRoot,
          prompt: diagStderr,
          rrfK: state.config.retrieval.rrfK,
          pprAlpha: state.config.retrieval.pprAlpha,
          pprIters: state.config.retrieval.pprIters,
          activeFiles: touchedActiveFiles,
          excludeIds: getTurnExcludeIds(),
          limit: 4,
          pruneLexicalTail: true,
        });
        if (stage1Raw.length === 0) {
          rememberErrorSignature(errSig);
          return undefined;
        }

        const goalPrompt = getEffectiveJitGoalPrompt();
        const stderrPrompt = goalPrompt
          ? `${goalPrompt}\nCommand failed: ${diagStderr}`
          : `Command failed: ${diagStderr}`;

        const capturedEpoch = state.jitEpoch;
        if (state.effectiveMode === "lexical") {
          return await enqueueJitRecall(async () => {
            if (
              capturedEpoch !== state.jitEpoch ||
              !state.initialized ||
              !state.db ||
              state.effectiveMode !== "lexical"
            ) {
              return undefined;
            }
            const liveBudget = getRemainingJitBudget();
            if (liveBudget <= 0 || state.seenErrorSignatures.has(errSig)) {
              return undefined;
            }
            const unseen = stage1Raw.filter(
              (c) =>
                !state.activeInjectedIds.has(c.id) &&
                !state.disputedExcludeIds.has(c.id),
            );
            rememberErrorSignature(errSig);
            if (unseen.length === 0) {
              return undefined;
            }
            const verified = verifyCandidateBatch(unseen, {
              skipActiveAndDisputed: true,
            });
            if (verified.valid.length === 0) {
              if (verified.orphanedIds.length > 0) {
                appendDecisionTrace(state.repoRoot, {
                  timestamp: new Date().toISOString(),
                  mode: state.effectiveMode,
                  trigger: "tool_result_stderr",
                  toolName: event.toolName,
                  errorSignature: errSig,
                  stage1Count: 0,
                  stage1TopicKeys: [],
                  gateScore: 0,
                  gatePassed: false,
                  scoresByTopicKey: {},
                  injectedIds: [],
                  suppressedOrphanedIds: verified.orphanedIds,
                  latencyMs: 0,
                });
              }
              return undefined;
            }
            const stderrCtx = command ? `${command}\n${diagStderr}` : diagStderr;
            return finalizeLexicalJitRecall({
              event,
              ctx,
              trigger: "tool_result_stderr",
              traceMeta: { errorSignature: errSig },
              candidates: verified.valid,
              prompt: goalPrompt || command || "",
              context: stderrCtx,
              regime: "stderr_jit",
              secondCardMinProb: 0.8,
              extraOrphanedIds: verified.orphanedIds,
              liveBudget,
            });
          });
        }
        return await enqueueJitRecall(() =>
          runJitConformalRecall({
            event,
            ctx,
            trigger: "tool_result_stderr",
            traceMeta: { errorSignature: errSig },
            rawCandidates: stage1Raw,
            maxCandidates: 4,
            jitPrompt: stderrPrompt,
            activeFiles: touchedActiveFiles,
            usageNote: "enforce-jit-stderr",
            expectedEpoch: capturedEpoch,
            onSettledLookup: () => rememberErrorSignature(errSig),
          }),
        );
      }

      if (event.isError) {
        return undefined;
      }
      if (!ctx.isProjectTrusted() || !state.initialized || state.db === null) {
        return undefined;
      }

      const inputRec = asRecord(event.input);
      if (event.toolName === "read" || event.toolName === "edit") {
        const rawPath = extractPathArg(inputRec as JsonObject | undefined);
        if (!rawPath) {
          return undefined;
        }
        const safePath = resolveSafeRepoFile(state.repoRoot, ctx.cwd, rawPath);
        if (!safePath) {
          return undefined;
        }
        // Record touch even when JIT recall is skipped/capped so nested executeTool calls count on agent_settled.
        state.currentRunTouchedFiles.add(safePath);
        return await maybeRunFileJitRecall(
          event,
          ctx,
          safePath,
          event.toolName === "read",
        );
      }

      // Generic MCP / non-read/edit tool: track explicit repo-existing file touches (0 RPCs)
      // and route single-file read-only file-inspection tools through File-JIT.
      const rawMcpPath = extractExplicitFilePathInput(inputRec);
      if (!rawMcpPath) {
        return undefined;
      }
      const safeMcpPath = resolveSafeRepoFile(
        state.repoRoot,
        ctx.cwd,
        rawMcpPath,
      );
      if (!safeMcpPath || !isExistingRepoFile(state.repoRoot, safeMcpPath)) {
        return undefined;
      }
      state.currentRunTouchedFiles.add(safeMcpPath);

      if (
        !NON_INSPECTION_TOOL_NAME_RE.test(event.toolName) &&
        !hasMultiFileInputArray(inputRec)
      ) {
        return await maybeRunFileJitRecall(event, ctx, safeMcpPath, true);
      }
      return undefined;
    } catch {
      // fail-open: never disrupt tool results
      return undefined;
    }
  });

  pi.on("agent_end", (event, ctx) => {
    try {
      if (!ctx.isProjectTrusted() || !state.initialized || state.effectiveMode === "off") return;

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

          if (
            toolName === "memory" &&
            !msg.isError &&
            call?.arguments?.action === "save" &&
            asRecord(msg.details)?.ok !== false &&
            !/^Rejected memory save:/i.test(extractTextFromContent(msg.content).trim())
          ) {
            state.currentRunMemorySaved = true;
            continue;
          }

          if ((toolName === "edit" || toolName === "write") && !msg.isError) {
            const p = extractPathArg(call?.arguments);
            if (p) {
              const safe = resolveSafeRepoFile(state.repoRoot, ctx.cwd, p);
              if (safe) {
                state.sessionModifiedFiles.add(safe);
                state.currentRunTouchedFiles.add(safe);
                state.hadEdits = true;
                state.verifiedSinceLastEdit = false;
              }
            }
            continue;
          }

          if (toolName === "bash" || toolName === "powershell") {
            const rawCmd = extractCommandArg(call?.arguments) ?? toolName;
            const cleanedCmd = stripMaskedExitTrailer(rawCmd);
            const text = extractTextFromContent(msg.content);
            const isFailed =
              msg.isError === true ||
              detectMaskedShellExitCode(rawCmd, text) !== null;
            if (isFailed) {
              state.hasUnresolvedError = true;
              state.verifiedSinceLastEdit = false;
              state.lastFailedCommand = redactSafeText(cleanedCmd, 300);
            } else {
              for (const f of extractExistingRepoFilesFromShellCommand(
                rawCmd,
                state.repoRoot,
                ctx.cwd,
              )) {
                state.currentRunTouchedFiles.add(f);
              }
              if (isLikelyShellFileMutationCommand(cleanedCmd)) {
                state.hadEdits = true;
                state.verifiedSinceLastEdit = false;
              } else if (!isReadOnlyInspectionOrVcsCommand(cleanedCmd)) {
                state.hasUnresolvedError = false;
                state.lastPassingCommand = redactSafeText(cleanedCmd, 200);
                state.verifiedSinceLastEdit = true;
              }
            }
          }
          continue;
        }

        if (isBashExecutionMessage(msg)) {
          if (msg.excludeFromContext === true) continue;
          if (msg.command) {
            state.currentRunTextChunks.push(msg.command);
          }
          const cleanedCmd = stripMaskedExitTrailer(msg.command);
          if (typeof msg.exitCode === "number" && msg.exitCode !== 0) {
            state.hasUnresolvedError = true;
            state.verifiedSinceLastEdit = false;
            state.lastFailedCommand = redactSafeText(cleanedCmd, 300);
          } else if (msg.exitCode === 0 && !msg.cancelled) {
            if (isLikelyShellFileMutationCommand(cleanedCmd)) {
              state.hadEdits = true;
              state.verifiedSinceLastEdit = false;
            } else if (!isReadOnlyInspectionOrVcsCommand(cleanedCmd)) {
              state.hasUnresolvedError = false;
              state.lastPassingCommand = redactSafeText(cleanedCmd, 200);
              state.verifiedSinceLastEdit = true;
            }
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
      state.disputedExcludeIds.clear();
      state.currentRunTouchedFiles.clear();
      state.currentRunTextChunks = [];
      state.currentRunTopicKeysAccessed.clear();
      state.pendingCurateIds.clear();
      state.pendingCuratePrompt = null;
      state.currentRunMessages = [];
      state.currentRunUserPrompt = "";
      state.currentRunPromptFiles = [];
      state.currentRunIsCustom = false;
      state.currentRunOptedOut = false;
      state.currentRunSettleArmed = false;
      state.currentRunMemorySaved = false;
    };

    try {
      if (!ctx.isProjectTrusted() || !state.initialized || state.effectiveMode === "off") {
        state.lastTurnServedMemories = [];
        clearRunState();
        return;
      }

      // Synchronously snapshot and clear all per-run state before any await.
      const servedSnap = state.pendingServedMemories.map((item) => ({ ...item }));
      const currentRunIsCustomSnap = state.currentRunIsCustom;
      const optedOutSnap = state.currentRunOptedOut;
      if (!currentRunIsCustomSnap) {
        state.lastTurnServedMemories = servedSnap;
      }
      const touchedFilesSnap = new Set(state.currentRunTouchedFiles);
      const textChunksSnap = state.currentRunTextChunks;
      const topicKeysSnap = new Set(state.currentRunTopicKeysAccessed);
      // Extension-triggered custom runs must not drain lessons queued for a pending /memrec curate turn.
      const curateIdsSnap = currentRunIsCustomSnap
        ? new Set<string>()
        : new Set(state.pendingCurateIds);
      const savedCurateIds = currentRunIsCustomSnap ? new Set(state.pendingCurateIds) : null;
      const savedCuratePrompt = currentRunIsCustomSnap ? state.pendingCuratePrompt : null;
      const runMessagesSnap = state.currentRunMessages;
      const runUserPromptSnap = state.currentRunUserPrompt;
      const runPromptFilesSnap = [...state.currentRunPromptFiles];
      const settleArmedSnap = state.currentRunSettleArmed;
      const memorySavedSnap = state.currentRunMemorySaved;
      const hasUnresolvedErrorSnap = state.hasUnresolvedError;
      const effectiveModeSnap = state.effectiveMode;
      const repoRootSnap = state.repoRoot;
      const storeRootSnap = state.storeRoot;
      const configSnap = state.config;
      const calibrationSnap = state.calibration;
      clearRunState();
      if (savedCurateIds) {
        for (const id of savedCurateIds) state.pendingCurateIds.add(id);
        state.pendingCuratePrompt = savedCuratePrompt;
      }

      const sessionId = ctx.sessionManager?.getSessionId?.();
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
            (served.citedPaths.length > 0 ||
              served.symbols.length > 0 ||
              served.deterministicPathMatch === true) &&
            served.kind !== "dead_end";
          if (touched) {
            if (!hasUnresolvedErrorSnap) {
              recordServeOutcome(state.db, {
                id: served.id,
                touched: true,
                sessionId,
                autoMuteStreak: configSnap.hygiene.autoMuteIgnoredStreak,
              });
            }
          } else if (touchObservable) {
            const hasMissingCitedPathInLinkedWorktree =
              Boolean(storeRootSnap) &&
              Boolean(repoRootSnap) &&
              path.resolve(storeRootSnap) !== path.resolve(repoRootSnap) &&
              served.citedPaths.some((citedPath) => {
                const rel = normalizeRepoRelativePath(repoRootSnap, citedPath);
                return !rel || !fs.existsSync(path.join(repoRootSnap, rel));
              });
            if (!hasMissingCitedPathInLinkedWorktree) {
              recordServeOutcome(state.db, {
                id: served.id,
                touched: false,
                autoMuteStreak: configSnap.hygiene.autoMuteIgnoredStreak,
              });
              served.untouchedRecorded = true;
            }
          }
        }
      }

      if (curateIdsSnap.size > 0 && !event.aborted && storeRootSnap) {
        updatePendingLessons(storeRootSnap, (pending) => {
          const remaining = pending.filter(
            (item) => !curateIdsSnap.has(item.id.trim()),
          );
          return remaining.length === pending.length ? null : remaining;
        });
        if (state.initialized && state.storeRoot === storeRootSnap) {
          updatePendingLessonsStatus(ctx);
        }
      }

      if (
        !event.aborted &&
        settleArmedSnap &&
        !optedOutSnap &&
        curateIdsSnap.size === 0 &&
        !memorySavedSnap &&
        configSnap.stageOnSettle === true &&
        storeRootSnap &&
        ((ctx.mode !== "print" && ctx.mode !== "json") || configSnap.allowHeadless) &&
        runMessagesSnap.length > 0
      ) {
        const evidence = extractCompactionEvidence(runMessagesSnap, ctx.cwd);
        let settleStageLogged = false;
        const logSettleStage = (entry: {
          evidenceKind?: string | null;
          hasCandidate?: boolean;
          worthStagingProb: number | null;
          threshold: number | null;
          staged: boolean;
          duplicate: boolean;
        }): void => {
          if (settleStageLogged) return;
          settleStageLogged = true;
          appendDecisionTrace(repoRootSnap, {
            timestamp: new Date().toISOString(),
            mode: effectiveModeSnap,
            trigger: "settle_stage",
            evidenceKind:
              entry.evidenceKind !== undefined
                ? entry.evidenceKind
                : (evidence.lessonCandidate?.evidenceKind ?? null),
            hasCandidate:
              entry.hasCandidate !== undefined
                ? entry.hasCandidate
                : Boolean(evidence.lessonCandidate),
            worthStagingProb: entry.worthStagingProb,
            threshold: entry.threshold,
            staged: entry.staged,
            duplicate: entry.duplicate,
          });
        };
        const hasVerifiedFix =
          Boolean(evidence.lessonCandidate) &&
          evidence.lessonCandidate!.evidenceKind === "verified_fix";
        const hasUserCorrection =
          Boolean(runUserPromptSnap) &&
          looksLikeUserCorrection(runUserPromptSnap);
        if (!evidence.memorySaveCalled && (hasVerifiedFix || hasUserCorrection)) {
          const classifierModel =
            effectiveModeSnap === "lexical"
              ? null
              : resolveClassifierModel(ctx, configSnap);
          let newlyStagedTotalCount = 0;
          let newlyStagedReadyCount = 0;
          const recordStagedDraft = (
            rec: { content?: string } | undefined,
          ): void => {
            newlyStagedTotalCount += 1;
            if (
              typeof rec?.content === "string" &&
              rec.content.trim().length > 0 &&
              !containsManualFixPlaceholder(rec.content)
            ) {
              newlyStagedReadyCount += 1;
            }
          };

          if (classifierModel && ctx.modelRegistry && !isClassifierCircuitOpen()) {
            const threshold = resolveCompactionLessonThreshold({
              calibration: calibrationSnap,
              model: classifierModel,
              explicitTemperature: configSnap.classifier.temperature,
              compactionThreshold: configSnap.classifier.compactionThreshold,
              alpha: configSnap.alpha,
              minAuroc: configSnap.minAuroc,
            });
            const settleController = new AbortController();
            abortSettleCompaction();
            state.settleCompactionAbortController = settleController;
            const settleSignal = ctx.signal
              ? AbortSignal.any([ctx.signal, settleController.signal])
              : settleController.signal;
            try {
              if (hasVerifiedFix && !settleSignal.aborted) {
                const stageRes = await stageCompactionLesson({
                  repoRoot: storeRootSnap,
                  candidate: evidence.lessonCandidate!,
                  classifier: ctx.modelRegistry,
                  model: classifierModel,
                  threshold,
                  timeoutMs: configSnap.classifier.compactionTimeoutMs,
                  parentSignal: settleSignal,
                  temperature: configSnap.classifier.temperature,
                  sessionId: ctx.sessionManager?.getSessionId?.(),
                  onUsage: (usage) => {
                    if (configSnap.classifier.appendSessionUsage) {
                      pi.appendUsage({
                        kind: "memrec-settle-classify",
                        provider: classifierModel.provider,
                        model: classifierModel.id,
                        usage,
                        note: "verified_fix",
                      });
                    }
                  },
                });
                recordClassifierRpcOutcome(
                  stageRes.classification.ok,
                  stageRes.classification.aborted,
                );
                if (
                  !stageRes.classification.ok &&
                  !stageRes.classification.aborted
                ) {
                  const detRes = stageCompactionLessonDeterministic({
                    repoRoot: storeRootSnap,
                    candidate: evidence.lessonCandidate!,
                    allowDeadEnd: false,
                  });
                  logSettleStage({
                    worthStagingProb: null,
                    threshold: null,
                    staged: detRes.staged,
                    duplicate: detRes.duplicate,
                  });
                  if (detRes.staged) {
                    recordStagedDraft(detRes.record);
                  }
                } else {
                  logSettleStage({
                    worthStagingProb: stageRes.classification.ok
                      ? stageRes.classification.probability
                      : null,
                    threshold,
                    staged: stageRes.staged,
                    duplicate: stageRes.duplicate,
                  });
                  if (stageRes.staged) {
                    recordStagedDraft(stageRes.record);
                  }
                }
              }

              if (
                hasUserCorrection &&
                !settleSignal.aborted &&
                !isClassifierCircuitOpen()
              ) {
                const correctionFiles = Array.from(
                  new Set([...touchedFilesSnap, ...runPromptFilesSnap]),
                );
                const corrRes = await stageUserCorrectionLesson({
                  repoRoot: storeRootSnap,
                  rawPrompt: runUserPromptSnap,
                  touchedFiles: correctionFiles,
                  classifier: ctx.modelRegistry,
                  model: classifierModel,
                  threshold,
                  timeoutMs: configSnap.classifier.compactionTimeoutMs,
                  parentSignal: settleSignal,
                  temperature: configSnap.classifier.temperature,
                  sessionId: ctx.sessionManager?.getSessionId?.(),
                  onUsage: (usage) => {
                    if (configSnap.classifier.appendSessionUsage) {
                      pi.appendUsage({
                        kind: "memrec-settle-classify",
                        provider: classifierModel.provider,
                        model: classifierModel.id,
                        usage,
                        note: "user_correction",
                      });
                    }
                  },
                });
                if (corrRes.classification) {
                  recordClassifierRpcOutcome(
                    corrRes.classification.ok,
                    corrRes.classification.aborted,
                  );
                  if (
                    !corrRes.classification.ok &&
                    !corrRes.classification.aborted
                  ) {
                    const detCorr = stageUserCorrectionLessonDeterministic({
                      repoRoot: storeRootSnap,
                      rawPrompt: runUserPromptSnap,
                      touchedFiles: correctionFiles,
                    });
                    logSettleStage({
                      evidenceKind: "user_correction",
                      hasCandidate: true,
                      worthStagingProb: null,
                      threshold: null,
                      staged: detCorr.staged,
                      duplicate: detCorr.merged,
                    });
                    if (detCorr.staged && !detCorr.merged) {
                      recordStagedDraft(detCorr.record);
                    }
                  } else {
                    logSettleStage({
                      evidenceKind: "user_correction",
                      hasCandidate: true,
                      worthStagingProb: corrRes.classification.ok
                        ? corrRes.classification.probability
                        : null,
                      threshold,
                      staged: corrRes.staged,
                      duplicate: corrRes.merged,
                    });
                    if (corrRes.staged && !corrRes.merged) {
                      recordStagedDraft(corrRes.record);
                    }
                  }
                } else if (corrRes.staged && !corrRes.merged) {
                  recordStagedDraft(corrRes.record);
                }
              }
            } finally {
              if (state.settleCompactionAbortController === settleController) {
                state.settleCompactionAbortController = null;
              }
            }
          } else if (!classifierModel || isClassifierCircuitOpen()) {
            if (hasVerifiedFix) {
              const stageRes = stageCompactionLessonDeterministic({
                repoRoot: storeRootSnap,
                candidate: evidence.lessonCandidate!,
                allowDeadEnd: false,
              });
              logSettleStage({
                worthStagingProb: null,
                threshold: null,
                staged: stageRes.staged,
                duplicate: stageRes.duplicate,
              });
              if (stageRes.staged) {
                recordStagedDraft(stageRes.record);
              }
            }
            if (hasUserCorrection) {
              const correctionFiles = Array.from(
                new Set([...touchedFilesSnap, ...runPromptFilesSnap]),
              );
              const corrRes = stageUserCorrectionLessonDeterministic({
                repoRoot: storeRootSnap,
                rawPrompt: runUserPromptSnap,
                touchedFiles: correctionFiles,
              });
              logSettleStage({
                evidenceKind: "user_correction",
                hasCandidate: true,
                worthStagingProb: null,
                threshold: null,
                staged: corrRes.staged,
                duplicate: corrRes.merged,
              });
              if (corrRes.staged && !corrRes.merged) {
                recordStagedDraft(corrRes.record);
              }
            }
          }

          if (
            newlyStagedTotalCount > 0 &&
            state.initialized &&
            state.storeRoot === storeRootSnap
          ) {
            updatePendingLessonsStatus(ctx);
            if (hasInteractiveTui(ctx)) {
              const toast =
                newlyStagedReadyCount > 0
                  ? `memrec: staged ${newlyStagedReadyCount} ready lesson${newlyStagedReadyCount === 1 ? "" : "s"} — run /memrec curate --fast (0 tokens) or /memrec to save`
                  : `memrec: staged ${newlyStagedTotalCount} pending lesson${newlyStagedTotalCount === 1 ? "" : "s"} — run /memrec to review`;
              ctx.ui?.notify?.(toast, "info");
            }
          }
        }
        if (
          !settleStageLogged &&
          (evidence.failedCommands.length > 0 || Boolean(evidence.lessonCandidate))
        ) {
          logSettleStage({
            worthStagingProb: null,
            threshold: null,
            staged: false,
            duplicate: false,
          });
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
        state.effectiveMode !== "off" &&
        (event.reason === "quit" || event.reason === "new")
      ) {
        maybeWriteAutoShutdownHandoff(state.repoRoot, {
          hadEditsOrUnresolvedError: state.hadEdits || state.hasUnresolvedError,
          lastUserGoal: state.lastUserGoal,
          modifiedFiles: [...state.sessionModifiedFiles],
          lastFailedCommand: state.lastFailedCommand,
          lastPassingCommand: state.lastPassingCommand,
          verifiedSinceLastEdit: state.hadEdits
            ? state.verifiedSinceLastEdit
            : undefined,
        });
      }
    } catch {
      // fail-open
    } finally {
      abortSettleCompaction();
      closeDbSafe();
      state.initialized = false;
      state.lastTurnServedMemories = [];
      state.disputedExcludeIds.clear();
      state.pendingCurateIds.clear();
      state.pendingCuratePrompt = null;
      state.currentRunMessages = [];
      state.currentRunUserPrompt = "";
      state.currentRunPromptFiles = [];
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
