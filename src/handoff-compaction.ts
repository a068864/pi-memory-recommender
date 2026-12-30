import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { SessionMessageEntry } from "@earendil-works/pi-coding-agent";
export type AgentMessage = SessionMessageEntry["message"];
import type {
  AssistantMessage,
  ClassifierApi,
  ClassifierModel,
  JsonObject,
  ToolCall,
  ToolResultMessage,
  Usage,
} from "@earendil-works/pi-ai";
type BashExecutionLike = Extract<AgentMessage, { role: "bashExecution" }>;
import {
  ensurePiRuntimeGitignore,
  HUB_MANIFEST_BASENAMES,
  normalizePathGlobs,
  readGitBranchName,
  redactSecretsAndPrivate,
  renameSyncWithWin32Retry,
  resolveCanonicalRepo,
  sleepSyncMs,
  writeFileAtomicSync,
} from "./db.ts";
import {
  classifyCompactionLesson,
  DEFAULT_COMPACTION_THRESHOLD,
  DEFAULT_COMPACTION_TIMEOUT_MS,
  sanitizeForState,
  shouldSkipRecall,
  type ClassifierClient,
  type ClassifyCompactionLessonResult,
} from "./scorer.ts";
import {
  captureCitations,
  escapeRegExp,
  isSensitiveFilePath,
  normalizePosixPath,
  normalizeRepoRelativePath,
  PRIVATE_BLOCK_OR_UNCLOSED_RE,
  scrubSensitiveInlinePaths,
  type MemoryCitation,
} from "./verify.ts";

export function hasMemrecOptOut(raw: string): boolean {
  return /\[off-record\]|#no-memrec/i.test(raw);
}

export const HANDOFF_REL_PATH = ".pi/handoff.md";
export const CONSUMED_HANDOFF_REL_PATH = ".pi/handoff.consumed.md";
export const PENDING_LESSONS_REL_PATH = ".pi/memories/.pending-lessons.jsonl";
export const MANUAL_FIX_PLACEHOLDER = "<describe verified code fix>";
const DEFAULT_HANDOFF_MAX_AGE_MS = 72 * 3600_000;
const MAX_REGROUNDING_NOTE_CHARS = 600;
const MAX_REGROUNDING_FAILED_COMMANDS = 3;
const MAX_EDIT_EXCERPT_CHARS = 500;

const COMMAND_EXIT_CODE_RE = /Command exited with code (-?\d+)/i;
const MASKED_EXIT_TRAILER_RE =
  /\s*(?:;|\|\|)\s*(?:echo|printf|write-output)\b[^\r\n;|&]*(?:\$\?|\$\{\?\}|\$LASTEXITCODE)[^\r\n;|&]*(?:\s+2>&1)?\s*$/i;
const LABELED_INLINE_MASKED_EXIT_RE =
  /\s*(?:;|\|\|)\s*(?:echo|printf|write-output)\s+['"]?(EXIT(?:_CODE|_STATUS)?|EXIT\s+CODE|EXIT\s+STATUS|STATUS|RC|CODE)\s*[:=]\s*(?:\$\?|\$\{\?\}|\$LASTEXITCODE)['"]?(?:\s+2>&1)?(?=\s*(?:;|\r?\n))/i;
const BARE_MASKED_EXIT_TRAILER_RE =
  /\s*(?:;|\|\|)\s*(?:echo|write-output)\s+['"]?(?:\$\?|\$\{\?\}|\$LASTEXITCODE)['"]?(?:\s+2>&1)?\s*$/i;
const MASKED_EXIT_LINE_RE =
  /^[\[\(\s-]*(?:EXIT(?:_CODE|_STATUS)?|EXIT\s+CODE|EXIT\s+STATUS|STATUS|RC|CODE)\s*[:=]\s*(-?\d{1,10}|false|true)[\]\)\s-]*$/i;
const BARE_EXIT_LINE_RE = /^(-?\d{1,10}|false|true)\s*$/i;

function parseNonZeroMaskedStatus(rawToken: string): number | null {
  const lower = rawToken.toLowerCase();
  if (lower === "false") return 1;
  if (lower === "true") return null;
  const code = Number.parseInt(rawToken, 10);
  return Number.isFinite(code) && code !== 0 ? code : null;
}

interface ManualHandoffInput {
  goal: string;
  currentState: string;
  failedApproaches?: string;
  nextSteps: string;
  branch?: string;
  modifiedFiles?: readonly string[];
  lastPassingCommand?: string;
  verifiedSinceLastEdit?: boolean;
}

interface AutoShutdownRunSummary {
  hadEditsOrUnresolvedError: boolean;
  lastUserGoal: string;
  modifiedFiles: readonly string[];
  lastFailedCommand?: string;
  lastPassingCommand?: string;
  verifiedSinceLastEdit?: boolean;
  branch?: string;
}

interface AutoShutdownHandoffResult {
  written: boolean;
  reason: "written" | "manual_preserved" | "clean_session";
  path?: string;
}

interface FailedCommandEvidence {
  command: string;
  exitCode: number | null;
  firstErrorLine: string;
  errorExcerpt: string;
  sequenceIndex: number;
}

interface PassingCommandEvidence {
  command: string;
  sequenceIndex: number;
}

type CompactionEvidenceKind = "verified_fix" | "verified_dead_end";

type PendingLessonEvidenceKind =
  | CompactionEvidenceKind
  | "init_git_commit"
  | "init_runner_script"
  | "init_claude_rule"
  | "user_correction";

interface PendingLessonDraft {
  id: string;
  evidenceKind: CompactionEvidenceKind;
  touchedFiles: string[];
  failedCommand: string;
  exitCode: number | null;
  errorExcerpt: string;
  passingCommand: string | null;
  userGoal: string;
  editedBeforeFail?: boolean;
  editExcerpt?: string;
}

export interface PendingLessonRecord {
  id: string;
  timestamp: string;
  evidenceKind: PendingLessonEvidenceKind;
  touchedFiles: string[];
  failedCommand: string;
  errorExcerpt: string;
  passingCommand: string | null;
  userGoal: string;
  editExcerpt?: string;
  topicKey?: string;
  title?: string;
  content?: string;
  details?: string;
  paths?: string[];
  source?: "compaction" | "init";
  repeatCount?: number;
}

interface SynthesizedPendingCardDraft {
  topicKey: string;
  kind: "constraint" | "root_cause" | "dead_end";
  title: string;
  content: string;
  details?: string;
  needsManualFixDetail: boolean;
  symbols?: string[];
  omitTouchedFileCitations?: boolean;
}

interface CompactionEvidenceResult {
  modifiedFiles: string[];
  failedCommands: FailedCommandEvidence[];
  passingCommands: PassingCommandEvidence[];
  memorySaveCalled: boolean;
  userGoal: string;
  regroundingNote: string | null;
  lessonCandidate: PendingLessonDraft | null;
}

interface StageCompactionLessonParams {
  repoRoot: string;
  candidate: PendingLessonDraft;
  classifier: ClassifierClient;
  model: ClassifierModel<ClassifierApi>;
  threshold?: number;
  timeoutMs?: number;
  parentSignal?: AbortSignal;
  temperature?: number;
  sessionId?: string;
  now?: Date;
  onUsage?: (usage: Usage) => void;
}

interface StageCompactionLessonResult {
  staged: boolean;
  duplicate: boolean;
  record?: PendingLessonRecord;
  classification: ClassifyCompactionLessonResult;
}

interface StageUserCorrectionLessonParams {
  repoRoot: string;
  rawPrompt: string;
  touchedFiles?: readonly string[];
  classifier: ClassifierClient;
  model: ClassifierModel<ClassifierApi>;
  threshold?: number;
  timeoutMs?: number;
  parentSignal?: AbortSignal;
  temperature?: number;
  sessionId?: string;
  now?: Date;
  onUsage?: (usage: Usage) => void;
}

interface StageUserCorrectionLessonResult {
  staged: boolean;
  merged: boolean;
  record?: PendingLessonRecord;
  classification?: ClassifyCompactionLessonResult;
}

const USER_CORRECTION_SYNTAX_RE =
  /\b(?:no[,.]?\s+(?:don't|do not|stop|never|use|run|pass)|stop\s+(?:using|running|calling|editing|modifying)|never\s+(?:use|run|touch|edit|modify|pass)|always\s+(?:use|run|pass|include)|instead\s+of\s+\S+.*?\buse\b|remember(?:\s+that)?:\s+\S+)/i;

const PURE_QUESTION_LEAD_RE =
  /^(?:(?:wait|hey|so|and|but|also|quick\s+question)[,:\s]+)?(?:should|could|would|can\s+(?:you|we|i|this|it)|do\s+(?:you|we|i|they)|does|did|is|are|was|were|have\s+(?:you|we|i|they)|has|had|will\s+(?:you|we|i|they|it|this)|why|what|how|who|which|when\s+(?:should|do|does|did|is|are|can|will|would))\b/i;

/**
 * Fast (`< 0.05 ms`) pure deterministic pre-filter detecting explicit user
 * corrections or standing rules while rejecting private/opt-out prompts,
 * out-of-range lengths, and pure questions without an imperative override.
 */
export function looksLikeUserCorrection(rawPrompt: string): boolean {
  if (typeof rawPrompt !== "string") return false;
  const lower = rawPrompt.toLowerCase();
  if (
    lower.includes("<private") ||
    lower.includes("[off-record]") ||
    lower.includes("#no-memrec")
  ) {
    return false;
  }
  const trimmed = rawPrompt.trim();
  if (trimmed.length < 20 || trimmed.length > 1200) return false;
  if (!USER_CORRECTION_SYNTAX_RE.test(trimmed)) return false;

  const rawParts = trimmed.split(/(?<=[.!?])\s+|\r?\n+/);
  const sentences: string[] = [];
  for (const rawPart of rawParts) {
    const part = rawPart.trim();
    if (!part) continue;
    const prev = sentences[sentences.length - 1];
    if (prev && /^(?:no|.*\b(?:e\.g|i\.e))\.$/i.test(prev)) {
      sentences[sentences.length - 1] = `${prev} ${part}`;
    } else {
      sentences.push(part);
    }
  }
  for (const sentence of sentences) {
    if (!sentence.endsWith("?")) {
      if (
        !PURE_QUESTION_LEAD_RE.test(sentence) &&
        USER_CORRECTION_SYNTAX_RE.test(sentence)
      ) {
        return true;
      }
      continue;
    }
    if (/;|(?:\s+(?:—|–|--)\s+)/.test(sentence)) {
      const clauses = sentence.split(/;|(?:\s+(?:—|–|--)\s+)/).slice(0, -1);
      for (const rawClause of clauses) {
        const clause = rawClause.trim();
        if (
          clause &&
          !PURE_QUESTION_LEAD_RE.test(clause) &&
          USER_CORRECTION_SYNTAX_RE.test(clause)
        ) {
          return true;
        }
      }
    }
  }
  return false;
}

function getHandoffPath(repoRoot: string): string {
  return path.join(repoRoot, ".pi", "handoff.md");
}

function getConsumedHandoffPath(repoRoot: string): string {
  return path.join(repoRoot, ".pi", "handoff.consumed.md");
}

export function getPendingLessonsPath(repoRoot: string): string {
  return path.join(repoRoot, ".pi", "memories", ".pending-lessons.jsonl");
}

/**
 * Strips closed or unclosed `<private>` blocks, delegates secret scrubbing to
 * `redactSecretsAndPrivate`, scrubs sensitive file paths (`*auth.json*`, etc.),
 * trims, and optionally truncates to `maxChars` (`0` = no limit).
 */
export function redactSafeText(text: string, maxChars = 2000): string {
  if (!text) return "";
  const withoutPrivate = text.replace(PRIVATE_BLOCK_OR_UNCLOSED_RE, "");
  const cleaned = scrubSensitiveInlinePaths(
    redactSecretsAndPrivate(withoutPrivate),
  ).trim();
  if (maxChars > 0 && cleaned.length > maxChars) {
    if (maxChars <= 3) return cleaned.slice(0, maxChars);
    return `${cleaned.slice(0, maxChars - 3).trimEnd()}...`;
  }
  return cleaned;
}

/**
 * Resolves a tool-reported file path relative to `cwd` first (falling back to
 * `repoRoot` if the file only exists there) into a non-sensitive repo-relative
 * POSIX path.
 */
export function resolveSafeRepoFile(
  repoRoot: string,
  cwd: string,
  rawPath: string,
): string | null {
  const trimmed = rawPath.trim();
  if (!trimmed || trimmed === "." || /^[A-Za-z]:(?![\\/])/.test(trimmed) || isSensitiveFilePath(trimmed)) {
    return null;
  }

  let normalized: string | null = null;
  if (path.isAbsolute(trimmed)) {
    normalized = normalizeRepoRelativePath(repoRoot, trimmed);
  } else {
    const resolvedRoot = path.resolve(repoRoot);
    const resolvedCwd = path.resolve(cwd);
    if (resolvedCwd !== resolvedRoot) {
      const cwdCandidate = path.resolve(resolvedCwd, trimmed);
      const rootCandidate = path.resolve(resolvedRoot, trimmed);
      if (fs.existsSync(cwdCandidate)) {
        normalized = normalizeRepoRelativePath(repoRoot, cwdCandidate);
      } else if (fs.existsSync(rootCandidate)) {
        normalized = normalizeRepoRelativePath(repoRoot, rootCandidate);
      } else {
        const cwdRelToRoot = normalizeRepoRelativePath(repoRoot, resolvedCwd);
        const normTrimmed = normalizePosixPath(trimmed);
        if (
          cwdRelToRoot &&
          normTrimmed.toLowerCase().startsWith(`${cwdRelToRoot.toLowerCase()}/`)
        ) {
          normalized = normalizeRepoRelativePath(repoRoot, rootCandidate);
        } else {
          normalized =
            normalizeRepoRelativePath(repoRoot, cwdCandidate) ??
            normalizeRepoRelativePath(repoRoot, rootCandidate);
        }
      }
    } else {
      normalized = normalizeRepoRelativePath(repoRoot, trimmed);
    }
  }

  if (!normalized || isSensitiveFilePath(normalized)) return null;
  return normalized;
}

function sanitizeSafeRepoFiles(
  repoRoot: string,
  files: readonly string[] | undefined,
  maxItems = 24,
  cwd = repoRoot,
): string[] {
  if (!files || files.length === 0) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of files) {
    if (!raw || typeof raw !== "string") continue;
    const normalized = resolveSafeRepoFile(repoRoot, cwd, raw);
    if (!normalized) continue;
    if (seen.has(normalized)) continue;
    seen.add(normalized);
    out.push(normalized);
    if (out.length >= maxItems) break;
  }
  return out;
}

function yamlScalar(value: string): string {
  const singleLine = value.replace(/[\r\n]+/g, " ").trim();
  if (/^[A-Za-z0-9_.:/-]+$/.test(singleLine)) {
    return singleLine;
  }
  return JSON.stringify(singleLine);
}

function parseHandoffSource(markdown: string): "manual" | "auto" | null {
  const normalized = markdown.replace(/\r\n/g, "\n");
  if (!normalized.startsWith("---\n")) return null;
  const endIdx = normalized.indexOf("\n---", 4);
  if (endIdx < 0) return null;
  const header = normalized.slice(4, endIdx);
  const match = header.match(/^\s*source\s*:\s*["']?([a-zA-Z0-9_-]+)["']?\s*$/m);
  if (!match) return null;
  const src = match[1]?.toLowerCase();
  if (src === "manual") return "manual";
  if (src === "auto") return "auto";
  return null;
}

/**
 * Atomically writes `<repoRoot>/.pi/handoff.md` with `source: manual`
 * frontmatter after redacting secrets, `<private>` blocks, and sensitive paths.
 */
function appendVerificationStatusLines(
  lines: string[],
  opts: {
    lastPassingCommand?: string;
    verifiedSinceLastEdit?: boolean;
  },
): void {
  const lastPassingCommand = opts.lastPassingCommand
    ? redactSafeText(opts.lastPassingCommand, 200)
    : "";
  if (opts.verifiedSinceLastEdit === false) {
    lines.push(
      "",
      "## Verification Status",
      lastPassingCommand
        ? `Unverified edits since last passing check — run \`${lastPassingCommand}\` before concluding.`
        : "Unverified edits — run tests/verification before concluding.",
    );
  } else if (opts.verifiedSinceLastEdit === true && lastPassingCommand) {
    lines.push(
      "",
      "## Verification Status",
      `Last verified passing: \`${lastPassingCommand}\` (no edits since).`,
    );
  }
}

export function writeManualHandoff(
  repoRoot: string,
  input: ManualHandoffInput,
  nowMs = Date.now(),
): string {
  const handoffPath = getHandoffPath(repoRoot);
  const createdAt = new Date(nowMs).toISOString();
  const goal = redactSafeText(input.goal, 1200);
  const currentState = redactSafeText(input.currentState, 2000);
  const failedApproaches = input.failedApproaches
    ? redactSafeText(input.failedApproaches, 1500)
    : "";
  const nextSteps = redactSafeText(input.nextSteps, 1500);
  const rawBranch = input.branch ?? readGitBranchName(repoRoot);
  const branch = rawBranch ? redactSafeText(rawBranch, 120) : "";
  const modifiedFiles = sanitizeSafeRepoFiles(repoRoot, input.modifiedFiles, 32);

  const lines: string[] = [
    "---",
    "source: manual",
    `created_at: ${yamlScalar(createdAt)}`,
  ];
  if (branch) {
    lines.push(`branch: ${yamlScalar(branch)}`);
  }
  lines.push("---", "# Session Handoff", "", "## Goal", goal || "(not specified)", "");
  lines.push("## Current State", currentState || "(not specified)", "");
  if (failedApproaches) {
    lines.push("## Failed Approaches", failedApproaches, "");
  }
  lines.push("## Next Steps", nextSteps || "(not specified)");
  if (modifiedFiles.length > 0) {
    lines.push("", "## Modified Files");
    for (const file of modifiedFiles) {
      lines.push(`- ${file}`);
    }
  }
  appendVerificationStatusLines(lines, {
    lastPassingCommand: input.lastPassingCommand,
    verifiedSinceLastEdit: input.verifiedSinceLastEdit,
  });
  lines.push("");

  ensurePiRuntimeGitignore(repoRoot);
  writeFileAtomicSync(handoffPath, lines.join("\n"));
  return handoffPath;
}

/**
 * Removes `<repoRoot>/.pi/handoff.md` if present.
 */
export function cancelHandoff(repoRoot: string): boolean {
  const handoffPath = getHandoffPath(repoRoot);
  if (!fs.existsSync(handoffPath)) {
    return false;
  }
  fs.rmSync(handoffPath, { force: true });
  return true;
}

/**
 * Deterministic `session_shutdown` fallback handoff writer (`0` LLM calls).
 * Never overwrites an existing fresh `source: manual` handoff (`< 72h` old).
 */
export function maybeWriteAutoShutdownHandoff(
  repoRoot: string,
  runSummary: AutoShutdownRunSummary,
  nowMs = Date.now(),
  maxAgeMs = DEFAULT_HANDOFF_MAX_AGE_MS,
): AutoShutdownHandoffResult {
  const handoffPath = getHandoffPath(repoRoot);

  if (fs.existsSync(handoffPath)) {
    try {
      const stat = fs.statSync(handoffPath);
      const existingText = fs.readFileSync(handoffPath, "utf8");
      const source = parseHandoffSource(existingText);
      const ageMs = nowMs - stat.mtimeMs;
      if (source === "manual" && ageMs <= maxAgeMs) {
        return {
          written: false,
          reason: "manual_preserved",
          path: handoffPath,
        };
      }
    } catch {
      // If unreadable, fall through to dirty-check
    }
  }

  if (!runSummary.hadEditsOrUnresolvedError) {
    return { written: false, reason: "clean_session" };
  }

  const createdAt = new Date(nowMs).toISOString();
  const lastUserGoal = redactSafeText(runSummary.lastUserGoal, 600);
  const modifiedFiles = sanitizeSafeRepoFiles(repoRoot, runSummary.modifiedFiles, 24);
  const lastFailedCommand = runSummary.lastFailedCommand
    ? redactSafeText(runSummary.lastFailedCommand, 400)
    : "";
  const rawBranch = runSummary.branch ?? readGitBranchName(repoRoot);
  const branch = rawBranch ? redactSafeText(rawBranch, 120) : "";

  const lines: string[] = [
    "---",
    "source: auto",
    `created_at: ${yamlScalar(createdAt)}`,
  ];
  if (branch) {
    lines.push(`branch: ${yamlScalar(branch)}`);
  }
  lines.push("---", "[AUTO-HANDOFF]", "");
  lines.push("## Last User Goal", lastUserGoal || "(unspecified)", "");
  if (modifiedFiles.length > 0) {
    lines.push("## Modified Files");
    for (const file of modifiedFiles) {
      lines.push(`- ${file}`);
    }
  }
  if (lastFailedCommand) {
    if (modifiedFiles.length > 0) lines.push("");
    lines.push("## Last Failed Command", `\`${lastFailedCommand}\``);
  }
  appendVerificationStatusLines(lines, {
    lastPassingCommand: runSummary.lastPassingCommand,
    verifiedSinceLastEdit: runSummary.verifiedSinceLastEdit,
  });
  lines.push("");

  ensurePiRuntimeGitignore(repoRoot);
  writeFileAtomicSync(handoffPath, lines.join("\n"));
  return {
    written: true,
    reason: "written",
    path: handoffPath,
  };
}

/**
 * Claims `<repoRoot>/.pi/handoff.md` atomically once by renaming it to
 * `<repoRoot>/.pi/handoff.consumed.md`. Returns `<session_handoff>` XML if
 * fresh (`<= maxAgeMs`), or `null` (still archiving stale handoffs).
 */
export function claimPendingHandoffOnce(
  repoRoot: string,
  nowMs = Date.now(),
  maxAgeMs = DEFAULT_HANDOFF_MAX_AGE_MS,
): string | null {
  const handoffPath = getHandoffPath(repoRoot);
  const consumedPath = getConsumedHandoffPath(repoRoot);
  const claimTmpPath = path.join(
    path.dirname(handoffPath),
    `.handoff.claim.${process.pid}.${crypto.randomBytes(6).toString("hex")}.tmp`,
  );

  // Atomically claim to a unique private path first so concurrent losers get
  // ENOENT and never touch the winner's file or `.handoff.consumed.md`.
  try {
    renameSyncWithWin32Retry(handoffPath, claimTmpPath);
  } catch {
    return null;
  }

  let isFresh = false;
  let raw = "";
  try {
    const stat = fs.statSync(claimTmpPath);
    isFresh = nowMs - stat.mtimeMs <= maxAgeMs;
    if (isFresh) {
      raw = fs.readFileSync(claimTmpPath, "utf8");
    }
  } catch {
    isFresh = false;
  } finally {
    try {
      fs.renameSync(claimTmpPath, consumedPath);
    } catch {
      try {
        fs.rmSync(consumedPath, { force: true });
        fs.renameSync(claimTmpPath, consumedPath);
      } catch {
        try {
          fs.rmSync(claimTmpPath, { force: true });
        } catch {
          // ignore cleanup failure
        }
      }
    }
  }

  if (!isFresh) {
    return null;
  }

  const redacted = redactSafeText(raw, 0)
    .replace(/<\/session_handoff\s*>/gi, "<\\/session_handoff>");
  if (!redacted) {
    return null;
  }
  return `<session_handoff origin="pi-memrec">\n${redacted}\n</session_handoff>`;
}

export function extractTextFromContent(content: unknown): string {
  if (typeof content === "string") {
    return content;
  }
  if (!Array.isArray(content)) {
    return "";
  }
  const parts: string[] = [];
  for (const item of content) {
    if (
      item &&
      typeof item === "object" &&
      (item as { type?: unknown }).type === "text" &&
      typeof (item as { text?: unknown }).text === "string"
    ) {
      parts.push((item as { text: string }).text);
    }
  }
  return parts.join("\n");
}

function parseExitCodeFromToolText(text: string): number | null {
  const match = text.match(COMMAND_EXIT_CODE_RE);
  if (!match || !match[1]) return null;
  const parsed = Number.parseInt(match[1], 10);
  return Number.isFinite(parsed) ? parsed : null;
}

/**
 * Strips a trailing exit-status echo/printf wrapper such as `; echo EXIT:$?`
 * or `; echo "EXIT:$LASTEXITCODE"` so commands remain clean for deduplication,
 * handoff summaries, and promoted guardrail cards.
 */
export function stripMaskedExitTrailer(command: string): string {
  const trimmed = command.trim();
  if (MASKED_EXIT_TRAILER_RE.test(trimmed)) {
    const stripped = trimmed.replace(MASKED_EXIT_TRAILER_RE, "").trim();
    return stripped.length > 0 ? stripped : trimmed;
  }
  const inlineMatch = trimmed.match(LABELED_INLINE_MASKED_EXIT_RE);
  if (inlineMatch && typeof inlineMatch.index === "number" && inlineMatch.index > 0) {
    const before = trimmed.slice(0, inlineMatch.index).trim();
    const linesBefore = before
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    const candidate = linesBefore[linesBefore.length - 1] ?? before;
    if (candidate.length > 0) return candidate;
  }
  return trimmed;
}

export function stripInjectedRecallBlocks(text: string): string {
  if (!text || !text.includes("<")) return text;
  return text.replace(
    /<(recalled_memories|session_handoff|post_compaction_regrounding)\b[^>]*>[\s\S]*?(?:<\/\1\s*>|$)/gi,
    "",
  );
}

/**
 * Detects a non-zero exit code masked by an explicit trailing or inline
 * labeled status-echo wrapper (e.g. `node test/run-suite.mjs; echo EXIT:$?`
 * or `node test/run-suite.mjs; echo exit:$?; ls -R` printing `exit:2` while
 * the trailing shell command returns exit code 0).
 */
export function detectMaskedShellExitCode(
  command: string,
  outputText: string,
): number | null {
  const trimmedCmd = command.trim();
  if (!trimmedCmd) return null;
  const hasTrailing = MASKED_EXIT_TRAILER_RE.test(trimmedCmd);
  const inlineMatch = hasTrailing
    ? null
    : trimmedCmd.match(LABELED_INLINE_MASKED_EXIT_RE);
  if (!hasTrailing && !inlineMatch) {
    return null;
  }
  const cleanedOutput = stripInjectedRecallBlocks(outputText);
  const lines = cleanedOutput
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
  if (lines.length === 0) return null;

  if (hasTrailing) {
    const lastLine = lines[lines.length - 1]!;
    const labeledMatch = lastLine.match(MASKED_EXIT_LINE_RE);
    if (labeledMatch?.[1]) {
      return parseNonZeroMaskedStatus(labeledMatch[1]);
    }
    if (BARE_MASKED_EXIT_TRAILER_RE.test(trimmedCmd)) {
      const bareMatch = lastLine.match(BARE_EXIT_LINE_RE);
      if (bareMatch?.[1]) {
        return parseNonZeroMaskedStatus(bareMatch[1]);
      }
    }
    return null;
  }

  const echoedLabel = inlineMatch?.[1]?.trim();
  if (!echoedLabel) return null;
  const labelPattern = escapeRegExp(echoedLabel).replace(/\s+/g, "\\s+");
  const exactLabelLineRe = new RegExp(
    `^[\\[\\(\\s-]*${labelPattern}\\s*[:=]\\s*(-?\\d{1,10}|false|true)[\\]\\)\\s-]*$`,
    "i",
  );
  for (const line of lines) {
    const labeledMatch = line.match(exactLabelLineRe);
    if (labeledMatch?.[1]) {
      const code = parseNonZeroMaskedStatus(labeledMatch[1]);
      if (code !== null) {
        return code;
      }
    }
  }
  return null;
}

export function stripShellExitLines(text: string): string {
  if (!text) return "";
  return text
    .replace(/\r\n/g, "\n")
    .split("\n")
    .filter((line) => {
      const trimmed = line.trim();
      if (!trimmed) return false;
      return !COMMAND_EXIT_CODE_RE.test(trimmed) && !MASKED_EXIT_LINE_RE.test(trimmed);
    })
    .join("\n");
}

export function isShellToolFailureResult(params: {
  isError: boolean;
  command?: string | null;
  resultOrContent?: unknown;
}): boolean {
  if (params.isError) return true;
  if (!params.command) return false;
  const raw =
    params.resultOrContent &&
    typeof params.resultOrContent === "object" &&
    "content" in (params.resultOrContent as Record<string, unknown>)
      ? (params.resultOrContent as { content?: unknown }).content
      : params.resultOrContent;
  const text = extractTextFromContent(raw);
  return detectMaskedShellExitCode(params.command, text) !== null;
}

function extractFirstErrorLine(rawOutput: string): string {
  const lines = stripInjectedRecallBlocks(rawOutput)
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  if (lines.length === 0) return "(no error output)";

  const substantive = lines.filter(
    (line) =>
      !COMMAND_EXIT_CODE_RE.test(line) && !MASKED_EXIT_LINE_RE.test(line),
  );
  const pool = substantive.length > 0 ? substantive : lines;

  const prioritized =
    pool.find((line) =>
      /\b(?:error|err|fail(?:ed|ure)?|exception|fatal|panic|cannot|not found|denied|invalid|assert|traceback|enoent)\b/i.test(
        line,
      ),
    ) ?? pool[0]!;

  return redactSafeText(prioritized, 140);
}

function extractErrorExcerpt(rawOutput: string, maxChars = 700): string {
  const cleaned = redactSafeText(
    stripInjectedRecallBlocks(rawOutput).replace(/\r\n/g, "\n"),
    maxChars,
  );
  return cleaned || "(no error output)";
}

export function extractPathArg(args: JsonObject | undefined): string | null {
  if (!args || typeof args !== "object") return null;
  const candidate = args.path ?? args.filePath ?? args.file_path ?? args.target;
  return typeof candidate === "string" && candidate.trim().length > 0
    ? candidate.trim()
    : null;
}

export function extractCommandArg(
  args: Record<string, unknown> | undefined,
): string | null {
  if (!args || typeof args !== "object") return null;
  const candidate = args.command ?? args.cmd;
  return typeof candidate === "string" && candidate.trim().length > 0
    ? candidate.trim()
    : null;
}

const READ_ONLY_GIT_SUBCOMMANDS: ReadonlySet<string> = new Set([
  "status",
  "diff",
  "log",
  "show",
  "branch",
  "rev-parse",
]);

export const GIT_VALUE_FLAGS: ReadonlySet<string> = new Set([
  "-c",
  "-C",
  "--git-dir",
  "--work-tree",
  "--namespace",
  "--super-prefix",
  "--config-env",
]);

const GIT_BRANCH_MUTATION_FLAG_RE =
  /^-(?:[dDmMcC])$|^--(?:delete|move|copy|edit-description|set-upstream-to|unset-upstream)$/;

const READ_ONLY_SINGLE_COMMANDS: ReadonlySet<string> = new Set([
  "ls",
  "dir",
  "pwd",
  "cat",
  "head",
  "tail",
  "bat",
  "rg",
  "grep",
  "which",
  "where",
  "echo",
  "true",
  "get-content",
  "get-childitem",
  "select-string",
]);

const SEARCH_OR_COMPARE_COMMANDS: ReadonlySet<string> = new Set([
  "rg",
  "grep",
  "diff",
  "test",
  "[",
  "select-string",
]);

const COMMAND_USAGE_ERROR_RE =
  /\b(?:unrecognized|unknown|invalid|illegal|unexpected)\s+(?:option|flag|argument|parameter)|missing\s+(?:operand|argument|pattern)|\busage:|\bcommand not found\b|\bis not recognized as\b|cannot be found that matches parameter|syntax error/i;

const PACKAGE_MANAGER_BINARIES: ReadonlySet<string> = new Set([
  "npm",
  "pnpm",
  "yarn",
  "bun",
]);

const PM_BUILTIN_SCRIPT_SHORTHANDS: ReadonlySet<string> = new Set([
  "test",
  "start",
  "stop",
  "restart",
]);

const YARN_NON_SCRIPT_SUBCOMMANDS: ReadonlySet<string> = new Set([
  "install",
  "add",
  "remove",
  "up",
  "upgrade",
  "dlx",
  "exec",
  "init",
  "create",
  "set",
  "config",
  "cache",
  "info",
  "why",
  "link",
  "unlink",
  "login",
  "logout",
  "pack",
  "publish",
  "version",
  "workspace",
  "workspaces",
]);

const WINDOWS_PATH_PREFIX_RE = /(?:^|=)(?:[A-Za-z]:\\|\\\\)/;
const RAW_UNC_QUOTE_START_RE = /^\\\\[^\\/\s"]+\\(?!\\)/;

export function tokenizeShellWords(cmd: string): string[] {
  const tokens: string[] = [];
  let current = "";
  let quote: "'" | '"' | null = null;
  let hasToken = false;

  for (let i = 0; i < cmd.length; i += 1) {
    const ch = cmd[i]!;
    if (quote === "'") {
      if (ch === "'") {
        quote = null;
      } else {
        current += ch;
      }
      continue;
    }
    if (quote === '"') {
      if (ch === '"') {
        quote = null;
      } else if (
        ch === "\\" &&
        i + 1 < cmd.length &&
        (cmd[i + 1] === '"' || cmd[i + 1] === "\\")
      ) {
        if (cmd[i + 1] === '"' && WINDOWS_PATH_PREFIX_RE.test(current)) {
          current += "\\";
        } else if (
          cmd[i + 1] === "\\" &&
          (current.length === 0 || current.endsWith("=")) &&
          RAW_UNC_QUOTE_START_RE.test(cmd.slice(i))
        ) {
          current += "\\\\";
          i += 1;
        } else {
          current += cmd[i + 1]!;
          i += 1;
        }
      } else {
        current += ch;
      }
      continue;
    }
    if (/\s/.test(ch)) {
      if (hasToken) {
        tokens.push(current);
        current = "";
        hasToken = false;
      }
      continue;
    }
    if (ch === "'" || ch === '"') {
      quote = ch;
      hasToken = true;
      continue;
    }
    current += ch;
    hasToken = true;
  }
  if (hasToken) {
    tokens.push(current);
  }
  return tokens;
}

export function stripLeadingEnvVarTokens(tokens: readonly string[]): string[] {
  let start = 0;
  while (
    start < tokens.length &&
    /^[A-Za-z_][A-Za-z0-9_]*=/.test(tokens[start]!)
  ) {
    start += 1;
  }
  return tokens.slice(start);
}

function stripBenignStderrRedirects(cmd: string): string {
  return cmd
    .replace(/(?:^|\s)2>\s*(?:\/dev\/null|\$null|&1)(?=\s|$|[|;&])/gi, " ")
    .trim();
}

export function normalizeExecutableName(tok: string): string {
  return (tok.replaceAll("\\", "/").split("/").at(-1) ?? "")
    .toLowerCase()
    .replace(/\.exe$/, "");
}

function isReadOnlySedTokens(tokens: readonly string[]): boolean {
  let hasQuiet = false;
  for (let i = 1; i < tokens.length; i += 1) {
    const tok = tokens[i]!;
    if (tok === "--") break;
    if (!tok.startsWith("-")) continue;
    if (
      tok === "-i" ||
      tok.startsWith("-i") ||
      tok === "--in-place" ||
      tok.startsWith("--in-place=")
    ) {
      return false;
    }
    if (
      tok === "-n" ||
      tok === "--quiet" ||
      tok === "--silent" ||
      /^-[A-Za-z]*n[A-Za-z]*$/.test(tok)
    ) {
      hasQuiet = true;
    }
  }
  return hasQuiet;
}

export function splitUnquotedShellSegments(
  cmd: string,
  options: { strictReadOnly?: boolean; detectOutputRedirect?: boolean } = {},
): { segments: string[] | null; hasOutputRedirect: boolean } {
  const { strictReadOnly = false, detectOutputRedirect = false } = options;
  const fail = { segments: null, hasOutputRedirect: false };
  const segments: string[] = [];
  let segStart = 0;
  let quote: "'" | '"' | null = null;
  let quoteOpenIdx = 0;

  const pushSeg = (end: number): boolean => {
    const seg = strictReadOnly ? cmd.slice(segStart, end).trim() : cmd.slice(segStart, end);
    if (strictReadOnly && !seg) return false;
    segments.push(seg);
    return true;
  };

  for (let i = 0; i < cmd.length; i += 1) {
    const ch = cmd[i]!;
    if (quote === "'") {
      if (ch === "'") quote = null;
      continue;
    }
    if (quote === '"') {
      if (ch === "\\" && i + 1 < cmd.length) {
        const nextCh = cmd[i + 1]!;
        if (nextCh === '"') {
          const quotedPrefix = cmd.slice(quoteOpenIdx, i);
          if (WINDOWS_PATH_PREFIX_RE.test(quotedPrefix)) {
            // Trailing Windows path separator before closing quote (e.g. "C:\repo\src\")
            continue;
          }
          i += 1;
          continue;
        }
        if (
          nextCh === "\\" &&
          RAW_UNC_QUOTE_START_RE.test(cmd.slice(i)) &&
          i === quoteOpenIdx
        ) {
          i += 1;
          continue;
        }
        i += 1;
        continue;
      }
      if (strictReadOnly && (ch === "`" || (ch === "$" && cmd[i + 1] === "("))) return fail;
      if (ch === '"') quote = null;
      continue;
    }
    if (ch === "\\" && i + 1 < cmd.length) {
      const nextCh = cmd[i + 1]!;
      const isShellDelim =
        nextCh === ";" ||
        nextCh === "|" ||
        nextCh === "&" ||
        nextCh === ">" ||
        nextCh === "<" ||
        nextCh === "\r" ||
        nextCh === "\n";
      const followsPathChar = i > segStart && /[A-Za-z0-9_./~-]/.test(cmd[i - 1]!);
      if (!(isShellDelim && followsPathChar)) {
        i += 1;
        continue;
      }
    }
    if (ch === "'" || ch === '"') {
      quote = ch;
      quoteOpenIdx = i + 1;
      continue;
    }
    if (
      strictReadOnly &&
      (ch === "\n" || ch === "\r" || ch === ">" || ch === "<" || ch === "`" || (ch === "$" && cmd[i + 1] === "("))
    ) {
      return fail;
    }
    if (detectOutputRedirect && ch === ">") {
      if (/^(?:&(?:[0-9]|-)|>?\s*(?:\/dev\/null|\$null|NUL))(?=$|\s|[|;&])/i.test(cmd.slice(i + 1))) {
        continue;
      }
      return { segments, hasOutputRedirect: true };
    }
    const next = cmd[i + 1];
    if (ch === ";" || ch === "\n" || ch === "\r" || (ch === "|" && next !== "|")) {
      if (!pushSeg(i)) return fail;
      segStart = i + 1;
    } else if ((ch === "&" && next === "&") || (ch === "|" && next === "|")) {
      if (!pushSeg(i)) return fail;
      i += 1;
      segStart = i + 1;
    } else if (strictReadOnly && ch === "&") {
      return fail;
    }
  }

  if ((strictReadOnly && quote !== null) || !pushSeg(cmd.length)) return fail;
  return { segments, hasOutputRedirect: false };
}

function isSingleReadOnlySegment(segment: string): boolean {
  const tokens = stripLeadingEnvVarTokens(tokenizeShellWords(segment));
  if (tokens.length === 0) return false;

  const exe = normalizeExecutableName(tokens[0]!);
  if (exe === "git") {
    let idx = 1;
    while (idx < tokens.length) {
      const tok = tokens[idx]!;
      if (!tok.startsWith("-")) break;
      if (GIT_VALUE_FLAGS.has(tok)) {
        idx += 2;
      } else {
        idx += 1;
      }
    }
    const sub = tokens[idx]?.toLowerCase();
    if (!sub || !READ_ONLY_GIT_SUBCOMMANDS.has(sub)) return false;
    if (sub === "branch") {
      for (let j = idx + 1; j < tokens.length; j += 1) {
        if (GIT_BRANCH_MUTATION_FLAG_RE.test(tokens[j]!)) return false;
      }
    }
    return true;
  }

  if (exe === "find") {
    for (let i = 1; i < tokens.length; i += 1) {
      const tok = tokens[i]!.toLowerCase();
      if (
        tok === "-delete" ||
        tok === "-exec" ||
        tok === "-execdir" ||
        tok === "-ok" ||
        tok === "-okdir"
      ) {
        return false;
      }
    }
    return true;
  }

  if (exe === "sed") {
    return tokens.length >= 2 && isReadOnlySedTokens(tokens);
  }

  return READ_ONLY_SINGLE_COMMANDS.has(exe);
}

/**
 * Deterministic check for read-only shell inspection or VCS status/diff/log
 * commands (including pipes/chains of read-only segments and `sed -n`).
 */
export function isReadOnlyInspectionOrVcsCommand(cmd: string): boolean {
  const cleaned = stripBenignStderrRedirects(stripMaskedExitTrailer(cmd));
  if (!cleaned) return false;
  const segments = splitUnquotedShellSegments(cleaned, {
    strictReadOnly: true,
  }).segments;
  if (!segments || segments.length === 0) return false;
  return segments.every((seg) => isSingleReadOnlySegment(seg));
}

const SINGLE_FILE_INSPECTION_COMMANDS: ReadonlySet<string> = new Set([
  "cat",
  "head",
  "tail",
  "bat",
  "get-content",
]);

/**
 * Returns true for single-segment read-only shell file inspection commands
 * (`cat`, `head`, `tail`, `sed -n`, `bat`, `Get-Content`). Never matches
 * multi-file search/diff commands (`rg`, `grep`, `git diff`, etc.).
 */
export function isSingleFileReadOnlyInspectionCommand(cmd: string): boolean {
  const cleaned = stripBenignStderrRedirects(stripMaskedExitTrailer(cmd));
  if (
    !cleaned ||
    splitUnquotedShellSegments(cleaned, { strictReadOnly: true }).segments
      ?.length !== 1
  ) {
    return false;
  }
  const tokens = stripLeadingEnvVarTokens(tokenizeShellWords(cleaned));
  if (tokens.length < 2) return false;

  const exe = normalizeExecutableName(tokens[0]!);
  if (SINGLE_FILE_INSPECTION_COMMANDS.has(exe)) {
    return true;
  }
  if (exe === "sed") {
    return isReadOnlySedTokens(tokens);
  }
  return false;
}

const SHELL_FILE_MUTATION_COMMANDS: ReadonlySet<string> = new Set([
  "tee",
  "cp",
  "mv",
  "rm",
  "touch",
  "truncate",
  "dd",
  "patch",
  "install",
  "set-content",
  "add-content",
  "out-file",
  "copy-item",
  "move-item",
  "remove-item",
  "clear-content",
]);

const GIT_FILE_MUTATION_SUBCOMMANDS: ReadonlySet<string> = new Set([
  "apply",
  "checkout",
  "restore",
  "mv",
  "rm",
]);

/**
 * Positive check for shell commands that likely mutate repository files on disk
 * (redirections, in-place editors, writers, formatters with `--write`/`--fix`,
 * and file-mutating `git` subcommands). Build/test/typecheck runners like
 * `tsc -p tsconfig.json` or `node --test` return false.
 */
export function isLikelyShellFileMutationCommand(cmd: string): boolean {
  const cleaned = stripBenignStderrRedirects(stripMaskedExitTrailer(cmd));
  if (!cleaned) return false;

  const { segments, hasOutputRedirect } = splitUnquotedShellSegments(cleaned, {
    detectOutputRedirect: true,
  });
  if (hasOutputRedirect) return true;

  for (const seg of segments ?? []) {
    const tokens = stripLeadingEnvVarTokens(tokenizeShellWords(seg));
    if (tokens.length === 0) continue;
    let cmdIdx = 0;
    let exe = normalizeExecutableName(tokens[0]!);
    if ((exe === "npx" || exe === "bunx") && tokens.length > 1) {
      cmdIdx = 1;
      while (cmdIdx < tokens.length && tokens[cmdIdx]!.startsWith("-")) {
        cmdIdx += 1;
      }
      if (cmdIdx >= tokens.length) continue;
      exe = normalizeExecutableName(tokens[cmdIdx]!);
    }
    const args = tokens.slice(cmdIdx + 1);
    if (SHELL_FILE_MUTATION_COMMANDS.has(exe)) {
      return true;
    }
    if (exe === "sed") {
      for (let i = 0; i < args.length; i += 1) {
        const tok = args[i]!;
        if (tok === "--") break;
        if (
          tok === "-e" ||
          tok === "-f" ||
          tok === "--expression" ||
          tok === "--file"
        ) {
          i += 1;
          continue;
        }
        if (!tok.startsWith("-")) continue;
        if (
          tok.startsWith("-i") ||
          tok === "--in-place" ||
          tok.startsWith("--in-place=") ||
          /^-[A-Za-z]*i[A-Za-z]*$/.test(tok)
        ) {
          return true;
        }
      }
      continue;
    }
    if (exe === "perl" || exe === "ruby") {
      for (let i = 0; i < args.length; i += 1) {
        const tok = args[i]!;
        if (tok === "--") break;
        if (tok === "-e" || tok === "-E" || tok === "-f") {
          i += 1;
          continue;
        }
        if (!tok.startsWith("-")) continue;
        if (/^-[A-Za-z]*i/.test(tok)) {
          return true;
        }
      }
      continue;
    }
    if (exe === "awk" || exe === "gawk") {
      for (let i = 0; i < args.length; i += 1) {
        const tok = args[i]!;
        if (tok === "-iinplace") return true;
        if (tok === "-i" && args[i + 1] === "inplace") return true;
      }
      continue;
    }
    if (
      (exe === "prettier" || exe === "biome") &&
      args.some((t) => t === "-w" || t === "--write")
    ) {
      return true;
    }
    if (exe === "eslint" && args.includes("--fix")) {
      return true;
    }
    if (exe === "gofmt" && args.includes("-w")) {
      return true;
    }
    if (exe === "git") {
      let idx = 0;
      while (idx < args.length) {
        const tok = args[idx]!;
        if (!tok.startsWith("-")) break;
        idx += GIT_VALUE_FLAGS.has(tok) ? 2 : 1;
      }
      const sub = args[idx]?.toLowerCase();
      if (sub && GIT_FILE_MUTATION_SUBCOMMANDS.has(sub)) {
        return true;
      }
    }
  }
  return false;
}

function extractPackageManagerScript(
  cmd: string,
): { pm: string; script: string } | null {
  const firstSegment = stripMaskedExitTrailer(cmd)
    .split(/\s*(?:&&|\|\||;|\|)\s*/)[0]
    ?.trim();
  if (!firstSegment) return null;
  const tokens = stripLeadingEnvVarTokens(tokenizeShellWords(firstSegment));
  if (tokens.length < 2) return null;

  const pm = normalizeExecutableName(tokens[0]!);
  if (!PACKAGE_MANAGER_BINARIES.has(pm)) return null;

  const nonFlagArgs: string[] = [];
  for (let i = 1; i < tokens.length; i += 1) {
    const tok = tokens[i]!;
    if (tok === "--") break;
    if (tok.startsWith("-")) continue;
    nonFlagArgs.push(tok.toLowerCase());
  }
  if (nonFlagArgs.length === 0) return null;

  const firstArg = nonFlagArgs[0]!;
  if (firstArg === "run" || firstArg === "run-script") {
    return nonFlagArgs[1] ? { pm, script: nonFlagArgs[1]! } : null;
  }
  if (PM_BUILTIN_SCRIPT_SHORTHANDS.has(firstArg)) {
    return { pm, script: firstArg };
  }
  if (pm === "yarn" && !YARN_NON_SCRIPT_SUBCOMMANDS.has(firstArg)) {
    return { pm, script: firstArg };
  }
  return null;
}

function isBenignExitOneSearchOrCompareFailure(
  fail: FailedCommandEvidence,
): boolean {
  if (fail.exitCode !== 1) return false;
  const cleaned = stripBenignStderrRedirects(stripMaskedExitTrailer(fail.command));
  if (
    !cleaned ||
    splitUnquotedShellSegments(cleaned, { strictReadOnly: true }).segments
      ?.length !== 1
  ) {
    return false;
  }
  const tokens = stripLeadingEnvVarTokens(tokenizeShellWords(cleaned));
  if (tokens.length === 0) return false;

  const exe = normalizeExecutableName(tokens[0]!);
  if (!SEARCH_OR_COMPARE_COMMANDS.has(exe)) return false;

  if (
    COMMAND_USAGE_ERROR_RE.test(fail.errorExcerpt) ||
    COMMAND_USAGE_ERROR_RE.test(fail.firstErrorLine)
  ) {
    return false;
  }
  return true;
}

function isShellToolName(name: string): boolean {
  return name === "bash" || name === "powershell";
}

function isFileMutationToolName(name: string): boolean {
  return name === "edit" || name === "write";
}

function trimSharedEdgeLines(
  oldText: string,
  newText: string,
): { oldDiff: string; newDiff: string } {
  const oldLines = oldText.replace(PRIVATE_BLOCK_OR_UNCLOSED_RE, "").split(/\r?\n/);
  const newLines = newText.replace(PRIVATE_BLOCK_OR_UNCLOSED_RE, "").split(/\r?\n/);
  while (
    oldLines.length > 0 &&
    newLines.length > 0 &&
    oldLines[0] === newLines[0]
  ) {
    oldLines.shift();
    newLines.shift();
  }
  while (
    oldLines.length > 0 &&
    newLines.length > 0 &&
    oldLines[oldLines.length - 1] === newLines[newLines.length - 1]
  ) {
    oldLines.pop();
    newLines.pop();
  }
  return {
    oldDiff: oldLines
      .map((l) => l.trim())
      .filter((l) => l.length > 0)
      .join("; "),
    newDiff: newLines
      .map((l) => l.trim())
      .filter((l) => l.length > 0)
      .join("; "),
  };
}

function summarizeEditToolCall(
  file: string,
  toolName: string,
  args: JsonObject | undefined,
): string {
  if (!args || typeof args !== "object") return "";
  if (toolName === "edit") {
    const pairs: Array<{ oldText: string; newText: string }> = [];
    if (Array.isArray(args.edits)) {
      for (const item of args.edits) {
        if (item && typeof item === "object" && !Array.isArray(item)) {
          const rec = item as Record<string, unknown>;
          const oldText = typeof rec.oldText === "string" ? rec.oldText : "";
          const newText = typeof rec.newText === "string" ? rec.newText : "";
          if (oldText || newText) {
            pairs.push({ oldText, newText });
          }
        }
        if (pairs.length >= 2) break;
      }
    }
    if (
      pairs.length === 0 &&
      (typeof args.oldText === "string" || typeof args.newText === "string")
    ) {
      const oldText = typeof args.oldText === "string" ? args.oldText : "";
      const newText = typeof args.newText === "string" ? args.newText : "";
      if (oldText || newText) {
        pairs.push({ oldText, newText });
      }
    }
    const chunks: string[] = [];
    for (const pair of pairs) {
      const { oldDiff, newDiff } = trimSharedEdgeLines(pair.oldText, pair.newText);
      const oldPart = collapseDraftLine(oldDiff, 160);
      const newPart = collapseDraftLine(newDiff, 160);
      if (oldPart && newPart) {
        chunks.push(`-${oldPart} / +${newPart}`);
      } else if (newPart) {
        chunks.push(`+${newPart}`);
      } else if (oldPart) {
        chunks.push(`-${oldPart}`);
      }
    }
    return chunks.length > 0 ? `${file}: ${chunks.join(" ; ")}` : "";
  }
  if (toolName === "write" && typeof args.content === "string") {
    const added = collapseDraftLine(args.content, 180);
    return added ? `${file}: +${added}` : "";
  }
  return "";
}

function stripShellRedirectionTokens(tokens: readonly string[]): string[] {
  return tokens.filter((t) => !/^(?:\d*>[>&]\d*|\d*>>?\S*|<\S*)$/.test(t));
}

function isStrictFlagRefinement(failedCmd: string, passedCmd: string): boolean {
  const failSeg = splitUnquotedShellSegments(failedCmd).segments?.[0]?.trim() ?? "";
  const passSeg = splitUnquotedShellSegments(passedCmd).segments?.[0]?.trim() ?? "";
  if (!failSeg || !passSeg) return false;
  const failTokens = stripShellRedirectionTokens(
    stripLeadingEnvVarTokens(tokenizeShellWords(failSeg)),
  );
  const passTokens = stripShellRedirectionTokens(
    stripLeadingEnvVarTokens(tokenizeShellWords(passSeg)),
  );
  if (failTokens.length === 0 || passTokens.length === 0) return false;
  const passNonFlags = new Set(passTokens.filter((t) => !t.startsWith("-")));
  for (const token of failTokens) {
    if (!token.startsWith("-") && !passNonFlags.has(token)) {
      return false;
    }
  }
  const failFlags = new Set(
    failTokens.filter((t) => t.startsWith("-") && t !== "--"),
  );
  const passFlags = new Set(
    passTokens.filter((t) => t.startsWith("-") && t !== "--"),
  );
  for (const flag of failFlags) {
    if (!passFlags.has(flag)) {
      return false;
    }
  }
  return passFlags.size > failFlags.size;
}

function extractStrictFlagRefinementDetails(
  failedCmd: string,
  passedCmd: string,
): {
  runnerCmd: string;
  addedFlags: string[];
  needsDashDash: boolean;
  symbols: string[];
} | null {
  if (!isStrictFlagRefinement(failedCmd, passedCmd)) {
    return null;
  }
  const failSeg = splitUnquotedShellSegments(failedCmd).segments?.[0]?.trim() ?? "";
  const passSeg = splitUnquotedShellSegments(passedCmd).segments?.[0]?.trim() ?? "";
  if (!failSeg || !passSeg) return null;
  const failTokens = stripShellRedirectionTokens(
    stripLeadingEnvVarTokens(tokenizeShellWords(failSeg)),
  );
  const passTokens = stripShellRedirectionTokens(
    stripLeadingEnvVarTokens(tokenizeShellWords(passSeg)),
  );
  const nonFlagTokens = failTokens.filter((t) => !t.startsWith("-"));
  const runnerCmd = nonFlagTokens.join(" ").trim();
  if (!runnerCmd) return null;
  const failFlags = new Set(
    failTokens.filter((t) => t.startsWith("-") && t !== "--"),
  );
  const addedFlags: string[] = [];
  const seenFlags = new Set<string>();
  for (const token of passTokens) {
    if (
      token.startsWith("-") &&
      token !== "--" &&
      !failFlags.has(token) &&
      !seenFlags.has(token)
    ) {
      seenFlags.add(token);
      addedFlags.push(token);
    }
  }
  if (addedFlags.length === 0) return null;
  const needsDashDash =
    passTokens.includes("--") || /^(?:npm|pnpm|bun)\s+run\b/i.test(runnerCmd);

  const symbols: string[] = [];
  const pushSymbol = (raw: string | undefined): void => {
    if (!raw || symbols.length >= 4) return;
    const cleaned = raw.trim();
    if (cleaned.length >= 3 && !symbols.includes(cleaned)) {
      symbols.push(cleaned);
    }
  };
  const exe = (nonFlagTokens[0] ?? "").toLowerCase();
  if (
    (exe === "npm" || exe === "pnpm" || exe === "yarn" || exe === "bun") &&
    (nonFlagTokens[1] ?? "").toLowerCase() === "run" &&
    nonFlagTokens[2]
  ) {
    pushSymbol(nonFlagTokens[2]);
  }
  for (const token of nonFlagTokens) {
    if (/[\\/]/.test(token) || /\.(?:mjs|cjs|js|ts|py|sh)$/i.test(token)) {
      pushSymbol(path.posix.basename(token.replaceAll("\\", "/"), path.posix.extname(token)));
    }
  }
  for (const flag of addedFlags) {
    const bare = flag.replace(/^-+/, "").split("=")[0] ?? "";
    pushSymbol(bare);
  }

  return { runnerCmd, addedFlags, needsDashDash, symbols };
}

export function isBashExecutionMessage(msg: AgentMessage): msg is BashExecutionLike {
  return (
    typeof msg === "object" &&
    msg !== null &&
    (msg as { role?: unknown }).role === "bashExecution"
  );
}

export function isAssistantMessage(msg: AgentMessage): msg is AssistantMessage {
  return (
    typeof msg === "object" &&
    msg !== null &&
    (msg as { role?: unknown }).role === "assistant"
  );
}

export function isToolResultMessage(msg: AgentMessage): msg is ToolResultMessage {
  return (
    typeof msg === "object" &&
    msg !== null &&
    (msg as { role?: unknown }).role === "toolResult"
  );
}

function buildRegroundingNote(
  modifiedFiles: readonly string[],
  failedCommands: readonly FailedCommandEvidence[],
  verification?: {
    lastPassingCommand?: string;
    verifiedSinceLastEdit?: boolean;
  },
): string | null {
  if (modifiedFiles.length === 0 && failedCommands.length === 0) {
    return null;
  }

  const header = '<post_compaction_regrounding origin="pi-memrec">';
  const footer = "</post_compaction_regrounding>";
  const bodyLines: string[] = [];

  if (modifiedFiles.length > 0) {
    const shownFiles = modifiedFiles.slice(0, 8);
    const suffix =
      modifiedFiles.length > shownFiles.length
        ? ` (+${modifiedFiles.length - shownFiles.length} more)`
        : "";
    bodyLines.push(`Modified files: ${shownFiles.join(", ")}${suffix}`);
  }

  if (failedCommands.length > 0) {
    bodyLines.push("Failed commands (do not repeat unchanged):");
    // Keep up to 3 most recent distinct failed commands
    const uniqueRecent: FailedCommandEvidence[] = [];
    const seenCmd = new Set<string>();
    for (let i = failedCommands.length - 1; i >= 0; i -= 1) {
      const item = failedCommands[i]!;
      const key = `${item.command}\0${item.firstErrorLine}`;
      if (seenCmd.has(key)) continue;
      seenCmd.add(key);
      uniqueRecent.push(item);
      if (uniqueRecent.length >= MAX_REGROUNDING_FAILED_COMMANDS) break;
    }
    uniqueRecent.reverse();

    for (const item of uniqueRecent) {
      const cmdShort = redactSafeText(item.command, 90);
      const exitPart =
        item.exitCode !== null ? ` (exit ${item.exitCode})` : "";
      const errShort = redactSafeText(item.firstErrorLine, 95);
      bodyLines.push(`- \`${cmdShort}\`${exitPart}: ${errShort}`);
    }
  }

  if (verification?.verifiedSinceLastEdit === false) {
    const passShort = verification.lastPassingCommand
      ? redactSafeText(verification.lastPassingCommand, 90)
      : "";
    bodyLines.push(
      passShort
        ? `Verification: unverified edits (last pass: \`${passShort}\`)`
        : "Verification: unverified edits",
    );
  } else if (
    verification?.verifiedSinceLastEdit === true &&
    verification.lastPassingCommand
  ) {
    const passShort = redactSafeText(verification.lastPassingCommand, 90);
    bodyLines.push(`Verification: passed \`${passShort}\``);
  }

  const safeBody = bodyLines
    .join("\n")
    .replace(
      /<\/post_compaction_regrounding\s*>/gi,
      "<\\/post_compaction_regrounding>",
    );

  const full = `${header}\n${safeBody}\n${footer}`;
  if (full.length <= MAX_REGROUNDING_NOTE_CHARS) {
    return full;
  }

  const maxBodyChars =
    MAX_REGROUNDING_NOTE_CHARS - header.length - footer.length - 6;
  const trimmedBody = safeBody
    .slice(0, Math.max(1, maxBodyChars))
    .trimEnd();
  return `${header}\n${trimmedBody}...\n${footer}`;
}

function computePendingLessonId(input: {
  evidenceKind: CompactionEvidenceKind;
  failedCommand: string;
  errorExcerpt: string;
  touchedFiles: readonly string[];
}): string {
  const hash = crypto.createHash("sha256");
  hash.update(
    [
      input.evidenceKind,
      input.failedCommand.trim(),
      input.errorExcerpt.slice(0, 200).trim(),
      ...input.touchedFiles,
    ].join("\0"),
  );
  return hash.digest("hex").slice(0, 16);
}

function isRejectedMemorySaveResult(msg: ToolResultMessage): boolean {
  const det = msg.details;
  if (
    det &&
    typeof det === "object" &&
    !Array.isArray(det) &&
    (det as Record<string, unknown>).ok === false
  ) {
    return true;
  }
  return /^Rejected memory save:/i.test(
    extractTextFromContent(msg.content).trim(),
  );
}

/**
 * Pure, synchronous extractor for `session_before_compact` (`INV-9`).
 * Enforces the Hard Execution-Verification Gate (`Voyager` / `Reflexion`):
 * never stages lessons without a real non-zero command execution
 * (`ToolResultMessage.isError === true` on `bash`/`powershell` or
 * `BashExecutionMessage.exitCode !== 0`), and never reads `details.exitCode`.
 */
export function extractCompactionEvidence(
  messages: readonly AgentMessage[],
  cwd: string,
): CompactionEvidenceResult {
  const { repoRoot } = resolveCanonicalRepo(cwd);

  interface TrackedCall {
    name: string;
    arguments: JsonObject;
    callSeq: number;
    hasResult: boolean;
    resultIsError: boolean;
  }

  const callById = new Map<string, TrackedCall>();
  const modifiedFileSet = new Set<string>();
  const modifiedFiles: string[] = [];
  const failedCommands: FailedCommandEvidence[] = [];
  const passingCommands: PassingCommandEvidence[] = [];
  const editEvents: Array<{ file: string; sequenceIndex: number; snippet: string }> = [];
  let memorySaveCalled = false;
  let userGoal = "";
  let lastUserOptedOut = false;

  const recordModifiedFile = (
    rawPath: string,
    sequenceIndex: number,
    toolName?: string,
    args?: JsonObject,
  ): void => {
    const normalized = resolveSafeRepoFile(repoRoot, cwd, rawPath);
    if (!normalized) return;
    const snippet = toolName ? summarizeEditToolCall(normalized, toolName, args) : "";
    editEvents.push({ file: normalized, sequenceIndex, snippet });
    if (!modifiedFileSet.has(normalized)) {
      modifiedFileSet.add(normalized);
      modifiedFiles.push(normalized);
    }
  };

  // First pass: register all toolCall ids and inspect result error flags.
  for (let i = 0; i < messages.length; i += 1) {
    const msg = messages[i]!;
    if (isAssistantMessage(msg) && Array.isArray(msg.content)) {
      for (const block of msg.content) {
        if (
          block &&
          typeof block === "object" &&
          block.type === "toolCall"
        ) {
          const tc = block as ToolCall;
          callById.set(tc.id, {
            name: tc.name,
            arguments: tc.arguments ?? {},
            callSeq: i,
            hasResult: false,
            resultIsError: false,
          });
        }
      }
    } else if (isToolResultMessage(msg)) {
      const tracked = callById.get(msg.toolCallId);
      if (tracked) {
        const toolName = msg.toolName || tracked.name || "";
        tracked.hasResult = true;
        tracked.resultIsError =
          msg.isError === true ||
          (toolName === "memory" && isRejectedMemorySaveResult(msg));
      }
    }
  }

  // Second pass: walk messages chronologically to collect verified evidence.
  for (let i = 0; i < messages.length; i += 1) {
    const msg = messages[i]!;

    if (msg.role === "user") {
      const rawText = extractTextFromContent(msg.content);
      const optedOut = hasMemrecOptOut(rawText);
      lastUserOptedOut = optedOut;
      if (!optedOut) {
        const text = sanitizeForState(rawText, 400);
        if (text && (!userGoal || !shouldSkipRecall(rawText))) {
          userGoal = text;
        }
      }
      continue;
    }

    if (isAssistantMessage(msg) && Array.isArray(msg.content)) {
      for (const block of msg.content) {
        if (block && typeof block === "object" && block.type === "toolCall") {
          const tc = block as ToolCall;
          const tracked = callById.get(tc.id);
          if (
            tc.name === "memory" &&
            tc.arguments?.action === "save" &&
            !tracked?.resultIsError
          ) {
            memorySaveCalled = true;
          }
          // If an edit/write call has no toolResult in the truncated slice
          // and did not error, record its position from the call itself.
          if (
            isFileMutationToolName(tc.name) &&
            tracked &&
            !tracked.hasResult
          ) {
            const p = extractPathArg(tc.arguments);
            if (p) {
              recordModifiedFile(p, i, tc.name, tc.arguments);
            }
          }
        }
      }
      continue;
    }

    if (isToolResultMessage(msg)) {
      const tracked = callById.get(msg.toolCallId);
      const toolName = msg.toolName || tracked?.name || "";

      if (isFileMutationToolName(toolName)) {
        if (!msg.isError) {
          const p = extractPathArg(tracked?.arguments);
          if (p) {
            recordModifiedFile(p, i, toolName, tracked?.arguments);
          }
        }
        continue;
      }

      if (
        toolName === "memory" &&
        !msg.isError &&
        !isRejectedMemorySaveResult(msg) &&
        tracked?.arguments?.action === "save"
      ) {
        memorySaveCalled = true;
        continue;
      }

      if (isShellToolName(toolName)) {
        const rawCmd = extractCommandArg(tracked?.arguments) ?? toolName;
        const safeCmd = redactSafeText(stripMaskedExitTrailer(rawCmd), 300);
        const text = extractTextFromContent(msg.content);
        const maskedExitCode =
          msg.isError === true
            ? null
            : detectMaskedShellExitCode(rawCmd, text);

        if (msg.isError === true || maskedExitCode !== null) {
          // Pi v1.11.0 contract: NEVER read details.exitCode; parse from text.
          const exitCode =
            msg.isError === true
              ? parseExitCodeFromToolText(text)
              : maskedExitCode;
          failedCommands.push({
            command: safeCmd,
            exitCode,
            firstErrorLine: extractFirstErrorLine(text),
            errorExcerpt: extractErrorExcerpt(text),
            sequenceIndex: i,
          });
        } else {
          passingCommands.push({
            command: safeCmd,
            sequenceIndex: i,
          });
        }
      }
      continue;
    }

    if (isBashExecutionMessage(msg)) {
      if (msg.excludeFromContext === true) {
        continue;
      }
      const safeCmd = redactSafeText(
        stripMaskedExitTrailer(msg.command || "!bash"),
        300,
      );
      if (typeof msg.exitCode === "number" && msg.exitCode !== 0) {
        failedCommands.push({
          command: safeCmd,
          exitCode: msg.exitCode,
          firstErrorLine: extractFirstErrorLine(msg.output ?? ""),
          errorExcerpt: extractErrorExcerpt(msg.output ?? ""),
          sequenceIndex: i,
        });
      } else if (msg.exitCode === 0 && !msg.cancelled) {
        passingCommands.push({
          command: safeCmd,
          sequenceIndex: i,
        });
      }
    }
  }

  let lastMutationSeq =
    editEvents.length > 0 ? editEvents[editEvents.length - 1]!.sequenceIndex : -1;
  for (const pass of passingCommands) {
    if (
      isLikelyShellFileMutationCommand(pass.command) &&
      pass.sequenceIndex > lastMutationSeq
    ) {
      lastMutationSeq = pass.sequenceIndex;
    }
  }
  let lastVerifyPass: PassingCommandEvidence | undefined;
  for (let pIdx = passingCommands.length - 1; pIdx >= 0; pIdx -= 1) {
    const pass = passingCommands[pIdx]!;
    if (
      !isReadOnlyInspectionOrVcsCommand(pass.command) &&
      !isLikelyShellFileMutationCommand(pass.command)
    ) {
      lastVerifyPass = pass;
      break;
    }
  }
  const regroundingNote = buildRegroundingNote(modifiedFiles, failedCommands, {
    lastPassingCommand: lastVerifyPass?.command,
    verifiedSinceLastEdit:
      lastMutationSeq >= 0
        ? lastVerifyPass !== undefined &&
          lastVerifyPass.sequenceIndex > lastMutationSeq
        : undefined,
  });

  // Hard Execution-Verification Gate (Voyager / Reflexion):
  // Reject any slice lacking a real non-zero command execution or explicitly opted out.
  if (failedCommands.length === 0 || lastUserOptedOut) {
    return {
      modifiedFiles,
      failedCommands,
      passingCommands,
      memorySaveCalled,
      userGoal,
      regroundingNote,
      lessonCandidate: null,
    };
  }

  // Search for verified_fix: FAIL command -> non-sensitive edit/write -> subsequent PASS command.
  // When a session contains both a command-correction failure (e.g. missing required runner flag
  // `node test/run-suite.mjs` -> `node test/run-suite.mjs --epoch=v2-strict`) and a later
  // same-command TDD assertion failure, prefer the reusable command-correction pair.
  const extractRunnerSignature = (cmd: string): string | null => {
    const firstSegment =
      splitUnquotedShellSegments(cmd).segments?.[0]?.trim() ?? "";
    if (!firstSegment) return null;
    const tokens = stripLeadingEnvVarTokens(tokenizeShellWords(firstSegment));
    if (tokens.length === 0) return null;
    const exe = normalizeExecutableName(tokens[0]!);
    if (!exe) return null;
    const nonFlagArgs = tokens.slice(1).filter((t) => !t.startsWith("-"));
    if (nonFlagArgs.length === 0) return exe;
    const firstArg = nonFlagArgs[0]!.toLowerCase();
    if (
      (firstArg === "run" || firstArg === "exec" || firstArg === "dlx") &&
      nonFlagArgs.length > 1
    ) {
      return `${exe} ${firstArg} ${nonFlagArgs[1]!.toLowerCase()}`;
    }
    return `${exe} ${firstArg}`;
  };

  let verifiedFixPair: {
    fail: FailedCommandEvidence;
    pass: PassingCommandEvidence;
    betweenFiles: string[];
    isCommandCorrection: boolean;
    editedBeforeFail: boolean;
    editExcerpt?: string;
    omitFallbackModifiedFiles?: boolean;
  } | null = null;

  for (let fIdx = failedCommands.length - 1; fIdx >= 0; fIdx -= 1) {
    const fail = failedCommands[fIdx]!;
    const editsAfterFail = editEvents.filter(
      (edit) => edit.sequenceIndex > fail.sequenceIndex,
    );
    const firstEditSeq =
      editsAfterFail.length > 0
        ? editsAfterFail[0]!.sequenceIndex
        : Number.POSITIVE_INFINITY;
    const failSigPreEdit = extractRunnerSignature(fail.command);
    if (failSigPreEdit !== null) {
      const flagRefinedPass = passingCommands.find(
        (pass) =>
          pass.sequenceIndex > fail.sequenceIndex &&
          pass.sequenceIndex < firstEditSeq &&
          !isReadOnlyInspectionOrVcsCommand(pass.command) &&
          pass.command !== fail.command &&
          extractRunnerSignature(pass.command) === failSigPreEdit &&
          isStrictFlagRefinement(fail.command, pass.command),
      );
      if (
        flagRefinedPass &&
        (!verifiedFixPair ||
          (verifiedFixPair.isCommandCorrection &&
            verifiedFixPair.pass.sequenceIndex === flagRefinedPass.sequenceIndex))
      ) {
        const editedBeforeFail = editEvents.some(
          (edit) => edit.sequenceIndex < fail.sequenceIndex,
        );
        verifiedFixPair = {
          fail,
          pass: flagRefinedPass,
          betweenFiles: editsAfterFail.length === 0 ? [...modifiedFiles] : [],
          isCommandCorrection: true,
          editedBeforeFail,
          omitFallbackModifiedFiles: editsAfterFail.length > 0,
        };
        if (editsAfterFail.length > 0) {
          continue;
        }
      }
    }
    if (editsAfterFail.length === 0) {
      continue;
    }

    const passesAfterEdit = passingCommands.filter(
      (pass) => pass.sequenceIndex > firstEditSeq,
    );
    if (passesAfterEdit.length === 0) continue;

    const exactMatchPass = passesAfterEdit.find(
      (pass) => pass.command === fail.command,
    );
    const failSig = exactMatchPass ? null : extractRunnerSignature(fail.command);
    const refinedRunnerPass =
      failSig !== null
        ? passesAfterEdit.find(
            (pass) =>
              pass.command !== fail.command &&
              extractRunnerSignature(pass.command) === failSig,
          )
        : undefined;
    let fallbackPass: PassingCommandEvidence | undefined;
    if (!exactMatchPass && !refinedRunnerPass) {
      const failPmScript = extractPackageManagerScript(fail.command);
      for (let pIdx = passesAfterEdit.length - 1; pIdx >= 0; pIdx -= 1) {
        const pass = passesAfterEdit[pIdx]!;
        if (isReadOnlyInspectionOrVcsCommand(pass.command)) {
          continue;
        }
        if (failPmScript) {
          const passPmScript = extractPackageManagerScript(pass.command);
          if (
            passPmScript &&
            passPmScript.pm === failPmScript.pm &&
            passPmScript.script !== failPmScript.script
          ) {
            continue;
          }
        }
        fallbackPass = pass;
        break;
      }
    }
    const matchingPass = exactMatchPass ?? refinedRunnerPass ?? fallbackPass;
    if (!matchingPass) continue;

    const betweenFilesSet = new Set<string>();
    const snippetSet = new Set<string>();
    for (const edit of editsAfterFail) {
      if (edit.sequenceIndex < matchingPass.sequenceIndex) {
        betweenFilesSet.add(edit.file);
        if (edit.snippet) {
          snippetSet.add(edit.snippet);
        }
      }
    }
    if (betweenFilesSet.size > 0) {
      const editedBeforeFail = [...betweenFilesSet].every((file) =>
        editEvents.some(
          (edit) => edit.file === file && edit.sequenceIndex < fail.sequenceIndex,
        ),
      );
      const rawEditExcerpt = [...snippetSet].join(" | ");
      const editExcerpt = rawEditExcerpt
        ? redactSafeText(rawEditExcerpt, MAX_EDIT_EXCERPT_CHARS)
        : undefined;
      const candidatePair = {
        fail,
        pass: matchingPass,
        betweenFiles: [...betweenFilesSet],
        isCommandCorrection: refinedRunnerPass !== undefined,
        editedBeforeFail,
        ...(editExcerpt ? { editExcerpt } : {}),
      };
      if (candidatePair.isCommandCorrection) {
        verifiedFixPair = candidatePair;
        break;
      }
      if (!verifiedFixPair) {
        verifiedFixPair = candidatePair;
      }
    }
  }

  let lessonCandidate: PendingLessonDraft | null = null;

  if (verifiedFixPair) {
    const touchedFiles =
      verifiedFixPair.betweenFiles.length > 0 ||
      verifiedFixPair.omitFallbackModifiedFiles
        ? verifiedFixPair.betweenFiles
        : [...modifiedFiles];
    const id = computePendingLessonId({
      evidenceKind: "verified_fix",
      failedCommand: verifiedFixPair.fail.command,
      errorExcerpt: verifiedFixPair.fail.errorExcerpt,
      touchedFiles,
    });
    lessonCandidate = {
      id,
      evidenceKind: "verified_fix",
      touchedFiles,
      failedCommand: verifiedFixPair.fail.command,
      exitCode: verifiedFixPair.fail.exitCode,
      errorExcerpt: verifiedFixPair.fail.errorExcerpt,
      passingCommand: verifiedFixPair.pass.command,
      userGoal,
      editedBeforeFail: verifiedFixPair.editedBeforeFail,
      ...(verifiedFixPair.editExcerpt
        ? { editExcerpt: verifiedFixPair.editExcerpt }
        : {}),
    };
  } else if (!memorySaveCalled) {
    let latestDeadEndFail: FailedCommandEvidence | null = null;
    for (let fIdx = failedCommands.length - 1; fIdx >= 0; fIdx -= 1) {
      const candidateFail = failedCommands[fIdx]!;
      if (!isBenignExitOneSearchOrCompareFailure(candidateFail)) {
        latestDeadEndFail = candidateFail;
        break;
      }
    }
    if (latestDeadEndFail) {
      const touchedFiles = [...modifiedFiles];
      const id = computePendingLessonId({
        evidenceKind: "verified_dead_end",
        failedCommand: latestDeadEndFail.command,
        errorExcerpt: latestDeadEndFail.errorExcerpt,
        touchedFiles,
      });
      lessonCandidate = {
        id,
        evidenceKind: "verified_dead_end",
        touchedFiles,
        failedCommand: latestDeadEndFail.command,
        exitCode: latestDeadEndFail.exitCode,
        errorExcerpt: latestDeadEndFail.errorExcerpt,
        passingCommand: null,
        userGoal,
      };
    }
  }

  return {
    modifiedFiles,
    failedCommands,
    passingCommands,
    memorySaveCalled,
    userGoal,
    regroundingNote,
    lessonCandidate,
  };
}

/**
 * Reads all parsed JSONL records from `<repoRoot>/.pi/memories/.pending-lessons.jsonl`.
 */
export function readPendingLessons(repoRoot: string): PendingLessonRecord[] {
  const filePath = getPendingLessonsPath(repoRoot);
  if (!fs.existsSync(filePath)) return [];
  try {
    const raw = fs.readFileSync(filePath, "utf8");
    const out: PendingLessonRecord[] = [];
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const parsed = JSON.parse(trimmed) as Partial<PendingLessonRecord>;
        if (
          parsed &&
          typeof parsed.id === "string" &&
          typeof parsed.evidenceKind === "string"
        ) {
          out.push(parsed as PendingLessonRecord);
        }
      } catch {
        // skip malformed line
      }
    }
    return out;
  } catch {
    return [];
  }
}

/**
 * Returns the number of unreviewed pending lessons queued in `.pending-lessons.jsonl`.
 */
export function countPendingLessons(repoRoot: string): number {
  return readPendingLessons(repoRoot).length;
}

const PENDING_LESSONS_LOCK_STALE_MS = 5000;
const PENDING_LESSONS_LOCK_TIMEOUT_MS = 750;
const PENDING_LESSONS_LOCK_RETRY_CODES = new Set([
  "EEXIST",
  "EPERM",
  "EACCES",
  "EBUSY",
]);

function withPendingLessonsLock<T>(repoRoot: string, fn: () => T): T {
  const filePath = getPendingLessonsPath(repoRoot);
  const dir = path.dirname(filePath);
  const lockPath = path.join(dir, ".pending-lessons.lock");
  const ownerToken = `${process.pid}:${Date.now()}:${Math.random().toString(36).slice(2, 8)}`;
  let acquired = false;

  try {
    fs.mkdirSync(dir, { recursive: true });
    const deadline = Date.now() + PENDING_LESSONS_LOCK_TIMEOUT_MS;
    while (true) {
      let fd: number | null = null;
      try {
        fd = fs.openSync(lockPath, "wx");
      } catch (err) {
        const code = (err as NodeJS.ErrnoException)?.code;
        if (
          typeof code !== "string" ||
          !PENDING_LESSONS_LOCK_RETRY_CODES.has(code)
        ) {
          break;
        }
        try {
          const stat = fs.statSync(lockPath);
          if (Date.now() - stat.mtimeMs > PENDING_LESSONS_LOCK_STALE_MS) {
            const staleTmpPath = path.join(
              dir,
              `.pending-lessons.lock.stale.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}`,
            );
            try {
              fs.renameSync(lockPath, staleTmpPath);
              let restoredLiveLock = false;
              try {
                const movedStat = fs.statSync(staleTmpPath);
                if (Date.now() - movedStat.mtimeMs <= PENDING_LESSONS_LOCK_STALE_MS) {
                  try {
                    fs.linkSync(staleTmpPath, lockPath);
                    restoredLiveLock = true;
                  } catch {
                    // another contender already placed a fresh lock
                  }
                }
              } catch {
                // ignore stat error on stale tmp
              }
              try {
                fs.unlinkSync(staleTmpPath);
              } catch {
                // ignore stale tmp unlink error
              }
              if (restoredLiveLock) {
                if (Date.now() >= deadline) break;
                sleepSyncMs(5);
              }
              continue;
            } catch (staleErr) {
              const staleCode = (staleErr as NodeJS.ErrnoException)?.code;
              if (
                staleCode !== "ENOENT" &&
                staleCode !== "EPERM" &&
                staleCode !== "EACCES" &&
                staleCode !== "EBUSY"
              ) {
                break;
              }
            }
          }
        } catch (statErr) {
          const statCode = (statErr as NodeJS.ErrnoException)?.code;
          if (statCode === "ENOENT") {
            if (Date.now() >= deadline) break;
            continue;
          }
        }
        if (Date.now() >= deadline) break;
        sleepSyncMs(5);
        continue;
      }

      try {
        fs.writeFileSync(fd, ownerToken, "utf8");
        acquired = true;
      } finally {
        try {
          fs.closeSync(fd);
        } catch {
          // ignore close error
        }
        if (!acquired) {
          try {
            fs.unlinkSync(lockPath);
          } catch {
            // ignore unlink error
          }
        }
      }
      break;
    }
  } catch {
    // fail-open if lock directory/file cannot be opened
  }

  try {
    return fn();
  } finally {
    if (acquired) {
      try {
        if (fs.readFileSync(lockPath, "utf8") === ownerToken) {
          fs.unlinkSync(lockPath);
        }
      } catch {
        // ignore read/unlink error
      }
    }
  }
}

function writePendingLessonsUnlocked(
  repoRoot: string,
  records: readonly PendingLessonRecord[],
): void {
  const filePath = getPendingLessonsPath(repoRoot);
  if (records.length === 0) {
    try {
      if (fs.existsSync(filePath)) {
        fs.unlinkSync(filePath);
      }
    } catch {
      // ignore unlink error
    }
    return;
  }
  const payload = `${records.map((r) => JSON.stringify(r)).join("\n")}\n`;
  writeFileAtomicSync(filePath, payload);
}

/**
 * Appends a single deduplicated record to `<repoRoot>/.pi/memories/.pending-lessons.jsonl`.
 */
export function appendPendingLessonDeduplicated(
  repoRoot: string,
  record: PendingLessonRecord,
): { appended: boolean; duplicate: boolean } {
  return withPendingLessonsLock(repoRoot, () => {
    const existing = readPendingLessons(repoRoot);
    if (existing.some((item) => item.id === record.id)) {
      return { appended: false, duplicate: true };
    }
    writePendingLessonsUnlocked(repoRoot, [...existing, record]);
    return { appended: true, duplicate: false };
  });
}

function collapseDraftLine(text: string, maxChars: number): string {
  const safe = redactSafeText(text, maxChars * 2)
    .replace(/\r?\n+/g, " ")
    .replace(/##\s*Details\b/gi, "Details")
    .replace(/\s+/g, " ")
    .trim();
  if (safe.length <= maxChars) return safe;
  if (maxChars <= 3) return safe.slice(0, maxChars);
  return `${safe.slice(0, maxChars - 3).trimEnd()}...`;
}

function firstNonEmptyLine(text: string): string {
  for (const raw of text.split(/\r?\n/)) {
    const trimmed = raw.trim();
    if (trimmed.length > 0) return trimmed;
  }
  return "";
}

function extractRuleSummaryLine(details: string): string {
  const parts: string[] = [];
  let totalLen = 0;
  for (const raw of details.split(/\r?\n/)) {
    const trimmed = raw.trim();
    if (
      !trimmed ||
      /^#{1,6}\s+/.test(trimmed) ||
      /^---+$/.test(trimmed) ||
      /^<!--.*-->$/.test(trimmed)
    ) {
      continue;
    }
    const cleaned = trimmed.replace(/^(?:[-*+]\s+|\d+[.)]\s+)/, "").trim();
    if (!cleaned) continue;
    parts.push(cleaned);
    totalLen += cleaned.length + (parts.length > 1 ? 1 : 0);
    if (parts.length >= 2 || totalLen >= 120) break;
  }
  if (parts.length > 0) {
    return collapseDraftLine(parts.join(" "), 220);
  }
  return collapseDraftLine(firstNonEmptyLine(details).replace(/^#{1,6}\s+/, ""), 220);
}

function slugifyTopicPart(text: string, fallback: string, maxLen = 36): string {
  const cleaned = text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  const chosen = cleaned || fallback;
  return chosen.slice(0, maxLen).replace(/-+$/g, "") || fallback;
}

function deriveDraftTopicKey(
  record: PendingLessonRecord,
  kind: "constraint" | "root_cause" | "dead_end",
): string {
  const existing = (record.topicKey ?? "")
    .replace(/[\r\n\[\]]/g, "")
    .trim();
  if (existing.length > 0) return existing;

  const prefix =
    record.evidenceKind === "init_runner_script"
      ? "runner"
      : record.evidenceKind === "init_claude_rule"
        ? "rule"
        : record.evidenceKind === "init_git_commit"
          ? "git"
          : record.evidenceKind === "user_correction"
            ? "workflow"
            : kind === "dead_end"
              ? "dead-end"
              : "fix";

  const firstFile = (record.touchedFiles ?? []).find(
    (f) => typeof f === "string" && f.trim().length > 0 && !isSensitiveFilePath(f),
  );
  const fileStem = firstFile
    ? slugifyTopicPart(path.basename(firstFile, path.extname(firstFile)), "", 16)
    : "";
  const isCmdCorrection =
    record.evidenceKind === "verified_fix" &&
    typeof record.passingCommand === "string" &&
    record.passingCommand.trim().length > 0 &&
    record.passingCommand.trim() !== (record.failedCommand ?? "").trim();
  const detailBasis =
    (isCmdCorrection ? record.passingCommand : "") ||
    record.title ||
    record.userGoal ||
    record.errorExcerpt ||
    record.failedCommand ||
    record.content ||
    record.id;
  const detailSlug = slugifyTopicPart(detailBasis ?? "", "", 26);
  const combined =
    fileStem && detailSlug && !detailSlug.startsWith(fileStem)
      ? `${fileStem}-${detailSlug}`
      : detailSlug || fileStem;
  const slug = slugifyTopicPart(
    combined,
    slugifyTopicPart(record.id, "lesson", 24),
    42,
  );
  return `${prefix}:${slug}`;
}

function truncatePreservingBackticks(text: string, maxLen: number): string {
  const clean = text.trim();
  if (clean.length <= maxLen) return clean;
  if (maxLen <= 3) return clean.slice(0, maxLen);
  const hadOddBackticks = (clean.match(/`/g) ?? []).length % 2 === 1;
  let cut = clean.slice(0, maxLen - 3).trimEnd();
  if (!hadOddBackticks && (cut.match(/`/g) ?? []).length % 2 === 1) {
    // Reserve 1 char for closing backtick so inline code spans stay balanced
    cut = clean.slice(0, Math.max(1, maxLen - 4)).trimEnd();
    return `${cut}...` + "`";
  }
  return `${cut}...`;
}

function assembleBoundedContrastive(params: {
  when: string;
  avoid: string;
  instead: string;
}): string {
  const maxTotal = 450;
  const minTotal = 40;
  // Frame: "When " + when + ": avoid " + avoid + " -> instead " + instead (25 chars)
  const budget = maxTotal - 25;
  let when = params.when.replace(/\s+/g, " ").trim() || "working in this repository";
  let avoid = params.avoid.replace(/\s+/g, " ").trim() || "repeating the failing pattern";
  let instead = params.instead.replace(/\s+/g, " ").trim() || "apply the verified fix.";
  const preserveInstead = containsManualFixPlaceholder(instead);

  if (when.length + avoid.length + instead.length > budget) {
    const minWhen = 12;
    const minAvoid = 16;
    const minInstead = preserveInstead ? instead.length : 16;

    // 1. Shrink avoid first down to minAvoid
    const maxAvoid = Math.max(minAvoid, budget - when.length - instead.length);
    if (avoid.length > maxAvoid) {
      avoid = truncatePreservingBackticks(avoid, maxAvoid);
    }

    // 2. Shrink when next down to minWhen
    if (when.length + avoid.length + instead.length > budget) {
      const maxWhen = Math.max(minWhen, budget - avoid.length - instead.length);
      if (when.length > maxWhen) {
        when = truncatePreservingBackticks(when, maxWhen);
      }
    }

    // 3. Shrink instead last (never if it contains MANUAL_FIX_PLACEHOLDER)
    if (!preserveInstead && when.length + avoid.length + instead.length > budget) {
      const maxInstead = Math.max(minInstead, budget - when.length - avoid.length);
      if (instead.length > maxInstead) {
        const hasPeriod = instead.endsWith(".");
        const bodyMax = hasPeriod ? Math.max(4, maxInstead - 1) : maxInstead;
        instead = `${truncatePreservingBackticks(instead.replace(/\.$/, ""), bodyMax)}${hasPeriod ? "." : ""}`;
      }
    }

    // 4. If placeholder left zero slack, clamp avoid then when to exact remaining budget
    if (when.length + avoid.length + instead.length > budget) {
      const rem = Math.max(2, budget - instead.length);
      const whenCap = Math.max(1, Math.min(when.length, Math.floor(rem / 2)));
      const avoidCap = Math.max(1, rem - whenCap);
      when = truncatePreservingBackticks(when, whenCap);
      avoid = truncatePreservingBackticks(avoid, avoidCap);
    }
  }

  let out = `When ${when}: avoid ${avoid} -> instead ${instead}`;
  if (out.length < minTotal) {
    const pad = " in this repository";
    avoid = `${avoid}${pad}`;
    out = `When ${when}: avoid ${avoid} -> instead ${instead}`;
  }
  return out;
}

export function containsManualFixPlaceholder(text: string): boolean {
  return /<\s*describe\s+verified\s+code\s+fix\s*>/i.test(text);
}

/**
 * Returns default repo-relative `paths:` globs for newly curated single/dual-file
 * repo cards so future reads/edits hit deterministic 0-RPC File-JIT. Skips
 * generalized runner-flag refinements, runner scripts, dead-ends, sensitive
 * paths, hub manifests, and broad multi-file (>2) sets.
 */
export function deriveDefaultPathsForPendingLesson(
  record: Pick<PendingLessonRecord, "evidenceKind" | "paths">,
  citePaths: readonly string[],
  omitTouchedFileCitations = false,
): string[] {
  if (Array.isArray(record.paths) && record.paths.length > 0) {
    return normalizePathGlobs(record.paths);
  }
  if (
    omitTouchedFileCitations ||
    record.evidenceKind === "init_runner_script" ||
    record.evidenceKind === "verified_dead_end" ||
    citePaths.length === 0
  ) {
    return [];
  }
  const seen = new Set<string>();
  const filtered: string[] = [];
  for (const raw of citePaths) {
    if (typeof raw !== "string") continue;
    const norm = normalizePosixPath(raw.trim()).replace(/^\.\//, "");
    if (!norm || norm.startsWith("..") || path.posix.isAbsolute(norm)) continue;
    if (isSensitiveFilePath(norm)) continue;
    const baseLower = path.posix.basename(norm).toLowerCase();
    if (HUB_MANIFEST_BASENAMES.has(baseLower)) continue;
    const key = norm.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    filtered.push(norm);
  }
  return filtered.length >= 1 && filtered.length <= 2 ? filtered : [];
}

export function resolvePendingLessonCitationsAndPaths(
  repoRoot: string,
  item: Pick<
    PendingLessonRecord,
    "evidenceKind" | "paths" | "touchedFiles" | "passingCommand" | "failedCommand"
  >,
  omitTouchedFileCitations = false,
): { citations: MemoryCitation[]; paths: string[] } {
  const rawFiles = Array.isArray(item.touchedFiles) ? item.touchedFiles : [];
  const citePaths = omitTouchedFileCitations
    ? rawFiles.filter(
        (f) =>
          (typeof item.passingCommand === "string" &&
            item.passingCommand.includes(f)) ||
          (typeof item.failedCommand === "string" &&
            item.failedCommand.includes(f)),
      )
    : rawFiles;
  const citations = captureCitations(repoRoot, citePaths);
  const paths = deriveDefaultPathsForPendingLesson(
    item,
    citePaths,
    omitTouchedFileCitations,
  );
  return { citations, paths };
}

const DETERMINISTIC_STRUCTURED_ERROR_RE =
  /\b(?:ERR_[A-Z0-9_]+|SQLITE_[A-Z0-9_]+|PostgresError|PGError|deadlock|40P01|OOM|ENOMEM|SIGSEGV|segfault|ENOSPC|ECONNREFUSED|EADDRINUSE|ETIMEDOUT|foreign_keys|busy_timeout|invalid byte sequence|checksum|HMAC|frame|protocol|EOF|deserializ|corrupt|schema|migration|undefined symbol|__rawmemchr|musl|abi|dlopen|unknown field|round-trip contract)\b/i;

const DETERMINISTIC_RUNTIME_API_DIFF_RE =
  /\b(?:PRAGMA|writeUInt|readUInt|Buffer\.|rawBody|HMAC|crypto|createHmac|keepUnknown|stripBom|\\uFEFF|BOM|advisory|lock|mutex|semaphore|transaction|BEGIN|COMMIT|ROLLBACK|isolation|search_path|encode|decode|serialize|deserialize|NDJSON|gRPC|charset|utf-?8|timeout|signal|AbortController|fsync|atomic)\b/i;

const DETERMINISTIC_BARE_ASSERTION_RE =
  /\b(?:AssertionError|Expected\b[\s\S]{0,60}\b(?:to equal|to be|===|!==)|expect\()/i;

interface CompactEditPair {
  file: string;
  removed: string;
  added: string;
}

/**
 * Parses compact `summarizeEditToolCall` strings (`file: -old / +new ; ... | file2: ...`).
 * Splits intra-file hunks only on ` ; ` followed by `+`/`-` so trailing semicolons in JS
 * statements (`-const ok = true; / +const ok = true;`) never break hunk boundaries.
 */
function parseCompactEditExcerpt(raw: string | undefined): {
  pairs: CompactEditPair[];
  isNoop: boolean;
} {
  const text = typeof raw === "string" ? raw.trim() : "";
  if (!text) return { pairs: [], isNoop: false };
  const segments = text.split(/\s+\|\s+/).filter(Boolean);
  const pairs: CompactEditPair[] = [];
  for (const seg of segments) {
    const colon = seg.indexOf(": ");
    const file = colon > 0 ? seg.slice(0, colon).trim() : "";
    const body = colon > 0 ? seg.slice(colon + 2).trim() : seg;
    for (const chunk of body.split(/\s+;\s+(?=[+-])/).filter(Boolean)) {
      const m = chunk.match(/^-([\s\S]+?)\s+\/\s+\+([\s\S]+)$/);
      if (m) {
        pairs.push({ file, removed: m[1]!.trim(), added: m[2]!.trim() });
      } else if (chunk.startsWith("+")) {
        pairs.push({ file, removed: "", added: chunk.slice(1).trim() });
      } else if (chunk.startsWith("-")) {
        pairs.push({ file, removed: chunk.slice(1).trim(), added: "" });
      }
    }
  }
  const isNoop =
    pairs.length > 0 &&
    pairs.every(
      (p) =>
        p.removed.replace(/\s+/g, " ") === p.added.replace(/\s+/g, " "),
    );
  return { pairs, isNoop };
}

/**
 * Deterministic 0-RPC specificity gate for `verified_fix` compaction/settle lessons.
 * Explicitly separates command/flag refinements from same-command code edits (which
 * may now synthesize compact non-placeholder drafts) and filters no-op / bare assertion tweaks.
 */
export function isDeterministicVerifiedFixWorthStaging(
  candidate: Pick<
    PendingLessonDraft,
    | "evidenceKind"
    | "failedCommand"
    | "passingCommand"
    | "errorExcerpt"
    | "editExcerpt"
    | "editedBeforeFail"
  >,
): boolean {
  if (candidate.evidenceKind !== "verified_fix") return false;
  const failedCmd = candidate.failedCommand.trim();
  const passedCmd =
    typeof candidate.passingCommand === "string"
      ? candidate.passingCommand.trim()
      : "";
  const isCommandCorrection = passedCmd.length > 0 && passedCmd !== failedCmd;
  if (isCommandCorrection) return true;

  const editExcerpt =
    typeof candidate.editExcerpt === "string" ? candidate.editExcerpt.trim() : "";
  if (!editExcerpt || candidate.editedBeforeFail === true) return false;
  const parsed = parseCompactEditExcerpt(editExcerpt);
  if (parsed.isNoop) return false;

  const errorExcerpt = candidate.errorExcerpt ?? "";
  const hasStructuredErr = DETERMINISTIC_STRUCTURED_ERROR_RE.test(errorExcerpt);
  const hasRuntimeApiDiff = DETERMINISTIC_RUNTIME_API_DIFF_RE.test(editExcerpt);
  const isBareAssertion =
    DETERMINISTIC_BARE_ASSERTION_RE.test(errorExcerpt) &&
    !hasStructuredErr &&
    !hasRuntimeApiDiff;
  return !isBareAssertion && (hasStructuredErr || hasRuntimeApiDiff);
}

/**
 * Deterministically synthesizes a contrastive L1 memory card draft from a
 * staged `PendingLessonRecord` with zero LLM calls.
 */
export function synthesizePendingCardDraft(
  record: PendingLessonRecord,
): SynthesizedPendingCardDraft {
  const safeFiles = (record.touchedFiles ?? [])
    .filter(
      (f): f is string =>
        typeof f === "string" && f.trim().length > 0 && !isSensitiveFilePath(f),
    )
    .map((f) => collapseDraftLine(f, 80))
    .filter(Boolean);
  const filesClause =
    safeFiles.length > 0 ? ` (${safeFiles.slice(0, 2).join(", ")})` : "";

  const failedCmd = collapseDraftLine(record.failedCommand ?? "", 100);
  const passedCmd = collapseDraftLine(record.passingCommand ?? "", 100);
  const excerptLine = collapseDraftLine(
    firstNonEmptyLine(record.errorExcerpt ?? ""),
    160,
  );
  const goalLine = collapseDraftLine(record.userGoal ?? "", 140);
  const existingTitle = collapseDraftLine(record.title ?? "", 96);
  const existingContrastive = (() => {
    if (record.evidenceKind === "user_correction" || typeof record.content !== "string") {
      return "";
    }
    const candidate = collapseDraftLine(record.content, 450);
    if (
      candidate.length >= 40 &&
      candidate.length <= 450 &&
      /^when\b/i.test(candidate) &&
      /(?:->|→)\s*instead\b/i.test(candidate) &&
      !containsManualFixPlaceholder(candidate)
    ) {
      return candidate;
    }
    return "";
  })();

  // 1. Command/flag correction (verified_fix with distinct passingCommand)
  if (
    record.evidenceKind === "verified_fix" &&
    passedCmd.length > 0 &&
    passedCmd !== failedCmd
  ) {
    const kind = "constraint" as const;
    const refinement = extractStrictFlagRefinementDetails(failedCmd, passedCmd);
    if (refinement) {
      const flagsStr = refinement.addedFlags.join(" ");
      const exampleCmd = refinement.needsDashDash
        ? `${refinement.runnerCmd} -- ${flagsStr}`
        : `${refinement.runnerCmd} ${flagsStr}`;
      const existingKey = (record.topicKey ?? "")
        .replace(/[\r\n\[\]]/g, "")
        .trim();
      const topicKey =
        existingKey.length > 0
          ? existingKey
          : `fix:${slugifyTopicPart(`${refinement.runnerCmd}-${refinement.addedFlags.join("-")}`, "runner-flags", 42)}`;
      const title =
        existingTitle ||
        collapseDraftLine(`Pass ${flagsStr} when running ${refinement.runnerCmd}`, 96);
      const content =
        existingContrastive ||
        assembleBoundedContrastive({
          when: `running \`${refinement.runnerCmd}\``,
          avoid: excerptLine || `omitting required flags (${flagsStr})`,
          instead: `pass \`${flagsStr}\` (e.g. \`${exampleCmd}\`).`,
        });
      return {
        topicKey,
        kind,
        title,
        content,
        needsManualFixDetail: false,
        symbols: refinement.symbols,
        omitTouchedFileCitations: !safeFiles.some((f) => content.includes(f)),
      };
    }
    const topicKey = deriveDraftTopicKey(record, kind);
    const triggerCmd = failedCmd || "failing command";
    const title =
      existingTitle ||
      collapseDraftLine(`Run ${passedCmd} instead of ${triggerCmd}`, 96);
    const content =
      existingContrastive ||
      assembleBoundedContrastive({
        when: `running \`${triggerCmd}\`${filesClause}`,
        avoid: excerptLine || "the failing command flags or invocation",
        instead: `run \`${passedCmd}\`.`,
      });
    return {
      topicKey,
      kind,
      title,
      content,
      needsManualFixDetail: false,
    };
  }

  // 2. Same-command code edit (verified_fix where passingCommand === failedCommand or absent)
  if (record.evidenceKind === "verified_fix") {
    const kind = "root_cause" as const;
    const topicKey = deriveDraftTopicKey(record, kind);
    const title =
      existingTitle ||
      collapseDraftLine(
        goalLine || `Fix ${failedCmd || safeFiles[0] || "verified"} failure`,
        96,
      );
    if (existingContrastive) {
      return {
        topicKey,
        kind,
        title,
        content: existingContrastive,
        needsManualFixDetail: false,
      };
    }
    const trigger = failedCmd
      ? `running \`${failedCmd}\`${filesClause}`
      : safeFiles.length > 0
        ? `editing ${safeFiles.slice(0, 2).join(", ")}`
        : "reproducing this failure";
    const parsedEdit = parseCompactEditExcerpt(record.editExcerpt);
    if (
      !parsedEdit.isNoop &&
      parsedEdit.pairs.length >= 1 &&
      parsedEdit.pairs.length <= 2 &&
      parsedEdit.pairs.some((p) => p.added.length > 0)
    ) {
      const removedJoined = parsedEdit.pairs
        .map((p) => p.removed)
        .filter(Boolean)
        .join(" ; ");
      const addedJoined = parsedEdit.pairs
        .map((p) => p.added)
        .filter(Boolean)
        .join(" ; ");
      const avoid = removedJoined
        ? `\`${collapseDraftLine(removedJoined, 90)}\`${excerptLine ? ` (${collapseDraftLine(excerptLine, 80)})` : ""}`
        : excerptLine || goalLine || "repeating the failing code path";
      const content = assembleBoundedContrastive({
        when: trigger,
        avoid,
        instead: `use \`${collapseDraftLine(addedJoined, 140)}\`.`,
      });
      return {
        topicKey,
        kind,
        title,
        content,
        needsManualFixDetail: false,
      };
    }
    const content = assembleBoundedContrastive({
      when: trigger,
      avoid: excerptLine || goalLine || "repeating the failing code path",
      instead: MANUAL_FIX_PLACEHOLDER,
    });
    return {
      topicKey,
      kind,
      title,
      content,
      needsManualFixDetail: true,
    };
  }

  // 3. Verified dead-end experiment
  if (record.evidenceKind === "verified_dead_end") {
    const kind = "dead_end" as const;
    const topicKey = deriveDraftTopicKey(record, kind);
    const title =
      existingTitle ||
      collapseDraftLine(
        `Avoid dead-end: ${failedCmd || goalLine || "failed approach"}`,
        96,
      );
    const trigger = goalLine
      ? `working on "${collapseDraftLine(goalLine, 80)}"${filesClause}`
      : `working in ${safeFiles.slice(0, 2).join(", ") || "this repository"}`;
    const avoid = failedCmd
      ? `running \`${failedCmd}\`${excerptLine ? ` (${collapseDraftLine(excerptLine, 110)})` : ""}`
      : excerptLine || "repeating the failed command path";
    const instead = passedCmd
      ? `run \`${passedCmd}\`.`
      : "choose an alternate verified approach without repeating this dead end.";
    const content =
      existingContrastive ||
      assembleBoundedContrastive({
        when: trigger,
        avoid,
        instead,
      });
    return {
      topicKey,
      kind,
      title,
      content,
      needsManualFixDetail: false,
    };
  }

  // 4. User correction
  if (record.evidenceKind === "user_correction") {
    const kind = "constraint" as const;
    const topicKey = deriveDraftTopicKey(record, kind);
    const directive = collapseDraftLine(
      record.content || record.userGoal || "",
      320,
    );
    const title =
      existingTitle ||
      collapseDraftLine(directive || "Follow user workflow constraint", 96);

    if (
      /^when\b/i.test(directive) &&
      /(?:->|→)\s*instead\b/i.test(directive) &&
      directive.length >= 40 &&
      directive.length <= 450
    ) {
      return {
        topicKey,
        kind,
        title,
        content: directive,
        needsManualFixDetail: false,
      };
    }

    const scopeLabel =
      safeFiles.length > 0
        ? safeFiles.slice(0, 2).join(", ")
        : "this repository";
    const splitMatch = directive.match(
      /^(?:no[,!.]?\s+)?(?:please\s+)?(?:stop\s+(?:using|running|calling|doing)|don'?t\s+(?:use|run|call|touch|edit)|never\s+(?:use|run|call|touch|edit))\s+(.+?)\s*(?:[;,.]\s*|\s+)(?:always|instead|just|prefer)\s+(.+)$/i,
    );
    let content: string;
    if (splitMatch && splitMatch[1] && splitMatch[2]) {
      content = assembleBoundedContrastive({
        when: `working in ${scopeLabel}`,
        avoid: collapseDraftLine(splitMatch[1], 140),
        instead: `${collapseDraftLine(splitMatch[2].replace(/\.+$/, ""), 160)}.`,
      });
    } else {
      content = assembleBoundedContrastive({
        when: `working in ${scopeLabel}`,
        avoid: "violating this explicit developer workflow directive",
        instead: `follow: ${collapseDraftLine(directive.replace(/\.+$/, ""), 220)}.`,
      });
    }
    return {
      topicKey,
      kind,
      title,
      content,
      needsManualFixDetail: false,
    };
  }

  // 5. Init runner script
  if (record.evidenceKind === "init_runner_script") {
    const kind = "constraint" as const;
    const topicKey = deriveDraftTopicKey(record, kind);
    const runner = passedCmd || "the repository runner script";
    const title =
      existingTitle || collapseDraftLine(`Use ${runner} runner script`, 96);
    const detail = excerptLine || goalLine || "custom project script";
    const content =
      existingContrastive ||
      assembleBoundedContrastive({
        when: `running project tasks${filesClause}`,
        avoid: `guessing ad-hoc commands (${collapseDraftLine(detail, 150)})`,
        instead: `run \`${runner}\`.`,
      });
    return {
      topicKey,
      kind,
      title,
      content,
      needsManualFixDetail: false,
    };
  }

  // 5b. Init .claude/rules/*.md import
  if (record.evidenceKind === "init_claude_rule") {
    const kind = "constraint" as const;
    const topicKey = deriveDraftTopicKey(record, kind);
    const title = existingTitle || collapseDraftLine(goalLine || excerptLine || "Imported rule", 96);
    const globs = Array.isArray(record.paths) ? normalizePathGlobs(record.paths) : [];
    const triggerScope =
      globs.length > 0
        ? `working in ${globs.slice(0, 3).join(", ")}`
        : `working on ${collapseDraftLine(title, 80)}`;
    const summaryLine = record.details
      ? extractRuleSummaryLine(record.details)
      : collapseDraftLine(firstNonEmptyLine(record.userGoal ?? record.errorExcerpt ?? ""), 220);
    const content =
      existingContrastive ||
      assembleBoundedContrastive({
        when: triggerScope,
        avoid: `violating the rule in ${excerptLine || ".claude/rules"}`,
        instead: summaryLine || "follow the imported rule details.",
      });
    return {
      topicKey,
      kind,
      title,
      content,
      ...(record.details ? { details: record.details } : {}),
      needsManualFixDetail: false,
      omitTouchedFileCitations: true,
    };
  }

  // 6. Init git commit
  const kind = "root_cause" as const;
  const topicKey = deriveDraftTopicKey(record, kind);
  const subject = goalLine || excerptLine || "prior regression fix";
  const title = existingTitle || collapseDraftLine(subject, 96);
  const commitRef = record.topicKey?.startsWith("git:")
    ? record.topicKey
    : record.id.replace(/^init-/, "");
  const scopeFiles =
    safeFiles.length > 0 ? safeFiles.slice(0, 3).join(", ") : "these repository files";
  const content =
    existingContrastive ||
    assembleBoundedContrastive({
      when: `modifying ${scopeFiles}`,
      avoid: `reintroducing the issue fixed in ${commitRef} ("${collapseDraftLine(subject, 140)}")`,
      instead: "preserve the fix invariant verified in that commit.",
    });
  return {
    topicKey,
    kind,
    title,
    content,
    needsManualFixDetail: false,
  };
}

function buildPendingCompactionRecord(
  candidate: PendingLessonDraft,
  now?: Date,
): { record: PendingLessonRecord; needsManualFixDetail: boolean } {
  const safeEditExcerpt =
    typeof candidate.editExcerpt === "string"
      ? redactSafeText(candidate.editExcerpt, MAX_EDIT_EXCERPT_CHARS)
      : "";
  const baseRecord: PendingLessonRecord = {
    id: candidate.id,
    timestamp: (now ?? new Date()).toISOString(),
    evidenceKind: candidate.evidenceKind,
    touchedFiles: [...candidate.touchedFiles],
    failedCommand: candidate.failedCommand,
    errorExcerpt: candidate.errorExcerpt,
    passingCommand: candidate.passingCommand,
    userGoal: candidate.userGoal,
    ...(safeEditExcerpt ? { editExcerpt: safeEditExcerpt } : {}),
  };
  const draft = synthesizePendingCardDraft(baseRecord);
  const isSameCommandCodeEdit =
    candidate.evidenceKind === "verified_fix" &&
    !(
      typeof candidate.passingCommand === "string" &&
      candidate.passingCommand.trim().length > 0 &&
      candidate.passingCommand.trim() !== candidate.failedCommand.trim()
    );
  return {
    record: {
      ...baseRecord,
      topicKey: draft.topicKey,
      title: draft.title,
      ...(draft.needsManualFixDetail || isSameCommandCodeEdit
        ? {}
        : { content: draft.content }),
    },
    needsManualFixDetail: draft.needsManualFixDetail,
  };
}

function persistStagedCompactionRecord(
  repoRoot: string,
  record: PendingLessonRecord,
): { staged: boolean; duplicate: boolean; record?: PendingLessonRecord } {
  const writeRes = appendPendingLessonDeduplicated(repoRoot, record);
  return {
    staged: writeRes.appended,
    duplicate: writeRes.duplicate,
    record: writeRes.appended ? record : undefined,
  };
}

/**
 * Deterministic 0-RPC fallback staging when no classifier model is configured.
 * Admits strict runner/flag/command corrections (`!needsManualFixDetail`) and
 * non-self-introduced edited fixes (with `editExcerpt` and `!editedBeforeFail`),
 * plus `verified_dead_end` only when `allowDeadEnd` is true (`session_before_compact`).
 */
export function stageCompactionLessonDeterministic(params: {
  repoRoot: string;
  candidate: PendingLessonDraft;
  allowDeadEnd?: boolean;
  now?: Date;
}): { staged: boolean; duplicate: boolean; record?: PendingLessonRecord } {
  const { candidate } = params;
  if (candidate.evidenceKind === "verified_fix") {
    if (!isDeterministicVerifiedFixWorthStaging(candidate)) {
      return { staged: false, duplicate: false };
    }
    const built = buildPendingCompactionRecord(candidate, params.now);
    return persistStagedCompactionRecord(params.repoRoot, built.record);
  }
  if (candidate.evidenceKind === "verified_dead_end" && params.allowDeadEnd === true) {
    const built = buildPendingCompactionRecord(candidate, params.now);
    return persistStagedCompactionRecord(params.repoRoot, built.record);
  }
  return { staged: false, duplicate: false };
}

/**
 * Classifies an execution-verified compaction lesson candidate via
 * `classifyCompactionLesson` (`300 ms` timeout, `0` chat-LLM calls) and, when
 * `worthStaging` passes, appends one deduplicated verbatim JSON record to
 * `<repoRoot>/.pi/memories/.pending-lessons.jsonl`.
 */
export async function stageCompactionLesson(
  params: StageCompactionLessonParams,
): Promise<StageCompactionLessonResult> {
  const { candidate } = params;
  const safeEditExcerpt =
    typeof candidate.editExcerpt === "string"
      ? redactSafeText(candidate.editExcerpt, MAX_EDIT_EXCERPT_CHARS)
      : "";
  const goalShort = candidate.userGoal
    ? collapseDraftLine(candidate.userGoal, 200)
    : "";
  const failCmdShort = collapseDraftLine(candidate.failedCommand, 140);
  const shownFiles = candidate.touchedFiles.slice(0, 4);
  const filesSuffix =
    candidate.touchedFiles.length > shownFiles.length
      ? ` (+${candidate.touchedFiles.length - shownFiles.length} more)`
      : "";
  const passCmdShort = candidate.passingCommand
    ? collapseDraftLine(candidate.passingCommand, 140)
    : "";
  const summaryParts = [
    `Evidence: ${candidate.evidenceKind}.`,
    goalShort ? `Goal: ${goalShort}.` : "",
    `Failed command: ${failCmdShort}.`,
    shownFiles.length > 0
      ? `Modified files: ${shownFiles.join(", ")}${filesSuffix}.`
      : "",
    safeEditExcerpt ? `Edit diff: ${safeEditExcerpt}.` : "",
    passCmdShort ? `Passing command after edits: ${passCmdShort}.` : "",
  ].filter((part) => part.length > 0);

  const classification = await classifyCompactionLesson({
    classifier: params.classifier,
    model: params.model,
    lesson: {
      evidenceType:
        candidate.evidenceKind === "verified_fix"
          ? "fail_edit_pass"
          : "verified_dead_end",
      summary: summaryParts.join(" "),
      failedCommand: candidate.failedCommand,
      exitCode: candidate.exitCode,
      errorExcerpt: candidate.errorExcerpt,
      passedCommand: candidate.passingCommand ?? undefined,
      touchedFiles: candidate.touchedFiles,
      editedBeforeFail: candidate.editedBeforeFail,
    },
    threshold: params.threshold ?? DEFAULT_COMPACTION_THRESHOLD,
    timeoutMs: params.timeoutMs ?? DEFAULT_COMPACTION_TIMEOUT_MS,
    parentSignal: params.parentSignal,
    temperature: params.temperature,
    sessionId: params.sessionId,
  });

  if (classification.usage && params.onUsage) {
    params.onUsage(classification.usage);
  }

  if (!classification.ok || !classification.worthStaging) {
    return {
      staged: false,
      duplicate: false,
      classification,
    };
  }

  const writeRes = persistStagedCompactionRecord(
    params.repoRoot,
    buildPendingCompactionRecord(candidate, params.now).record,
  );
  return {
    ...writeRes,
    classification,
  };
}

function normalizeUserCorrectionTokens(text: string): string {
  return (text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []).join(" ");
}

function computeUserCorrectionLessonId(normalizedTokens: string): string {
  const digest = crypto
    .createHash("sha256")
    .update(`user_correction\n${normalizedTokens}`)
    .digest("hex")
    .slice(0, 12);
  return `user-correction-${digest}`;
}

function persistUserCorrectionLesson(
  repoRoot: string,
  safeText: string,
  touchedFiles: readonly string[],
  now?: Date,
): { staged: boolean; merged: boolean; record?: PendingLessonRecord } {
  const normalizedTarget = normalizeUserCorrectionTokens(safeText);
  if (!normalizedTarget) {
    return { staged: false, merged: false };
  }
  const safeTouchedFiles = sanitizeSafeRepoFiles(repoRoot, touchedFiles, 16);
  const targetId = computeUserCorrectionLessonId(normalizedTarget);
  const timestamp = (now ?? new Date()).toISOString();

  const writeOutcome = withPendingLessonsLock(repoRoot, () => {
    const existing = readPendingLessons(repoRoot);
    const matchIdx = existing.findIndex((item) => {
      if (item.evidenceKind !== "user_correction") return false;
      if (item.id === targetId) return true;
      const basis =
        typeof item.content === "string" && item.content.trim().length > 0
          ? item.content
          : item.userGoal;
      return (
        typeof basis === "string" &&
        computeUserCorrectionLessonId(normalizeUserCorrectionTokens(basis)) ===
          targetId
      );
    });

    if (matchIdx >= 0) {
      const prev = existing[matchIdx]!;
      const prevRepeat =
        typeof prev.repeatCount === "number" &&
        Number.isFinite(prev.repeatCount) &&
        prev.repeatCount >= 1
          ? Math.floor(prev.repeatCount)
          : 1;
      const mergedFiles = Array.from(
        new Set([...prev.touchedFiles, ...safeTouchedFiles]),
      ).slice(0, 16);
      const updated: PendingLessonRecord = {
        ...prev,
        timestamp,
        repeatCount: prevRepeat + 1,
        touchedFiles: mergedFiles,
      };
      const next = [...existing];
      next[matchIdx] = updated;
      writePendingLessonsUnlocked(repoRoot, next);
      return { merged: true, record: updated };
    }

    const baseRecord: PendingLessonRecord = {
      id: targetId,
      timestamp,
      evidenceKind: "user_correction",
      touchedFiles: safeTouchedFiles,
      failedCommand: "",
      errorExcerpt: "",
      passingCommand: null,
      userGoal: redactSafeText(safeText, 400),
      content: safeText,
      source: "compaction",
      repeatCount: 1,
    };
    const draft = synthesizePendingCardDraft(baseRecord);
    const record: PendingLessonRecord = {
      ...baseRecord,
      topicKey: draft.topicKey,
      title: draft.title,
    };
    writePendingLessonsUnlocked(repoRoot, [...existing, record]);
    return { merged: false, record };
  });

  return {
    staged: true,
    merged: writeOutcome.merged,
    record: writeOutcome.record,
  };
}

/**
 * Deterministic 0-RPC staging for explicit user corrections when no classifier
 * model is configured. Respects `looksLikeUserCorrection`, `[off-record]`,
 * `#no-memrec`, and redaction before merging repeat directives in place.
 */
export function stageUserCorrectionLessonDeterministic(params: {
  repoRoot: string;
  rawPrompt: string;
  touchedFiles: readonly string[];
  now?: Date;
}): { staged: boolean; merged: boolean; record?: PendingLessonRecord } {
  if (typeof params.rawPrompt !== "string") {
    return { staged: false, merged: false };
  }
  if (hasMemrecOptOut(params.rawPrompt)) {
    return { staged: false, merged: false };
  }
  if (!looksLikeUserCorrection(params.rawPrompt)) {
    return { staged: false, merged: false };
  }
  const safeText = redactSafeText(params.rawPrompt, 1200);
  if (!safeText) {
    return { staged: false, merged: false };
  }
  return persistUserCorrectionLesson(
    params.repoRoot,
    safeText,
    params.touchedFiles,
    params.now,
  );
}

/**
 * Gates an explicit user correction via `classifyCompactionLesson` and stages
 * it into `<repoRoot>/.pi/memories/.pending-lessons.jsonl`, merging repeat
 * directives in place by incrementing `repeatCount` and refreshing `timestamp`.
 */
export async function stageUserCorrectionLesson(
  params: StageUserCorrectionLessonParams,
): Promise<StageUserCorrectionLessonResult> {
  if (typeof params.rawPrompt !== "string") {
    return { staged: false, merged: false };
  }
  if (hasMemrecOptOut(params.rawPrompt)) {
    return { staged: false, merged: false };
  }
  const safeText = redactSafeText(params.rawPrompt, 1200);
  if (!safeText) {
    return { staged: false, merged: false };
  }

  const safeTouchedFiles = sanitizeSafeRepoFiles(
    params.repoRoot,
    params.touchedFiles,
    16,
  );

  const classification = await classifyCompactionLesson({
    classifier: params.classifier,
    model: params.model,
    lesson: {
      evidenceType: "user_correction",
      summary: safeText,
      touchedFiles: safeTouchedFiles,
    },
    threshold: params.threshold ?? DEFAULT_COMPACTION_THRESHOLD,
    timeoutMs: params.timeoutMs ?? DEFAULT_COMPACTION_TIMEOUT_MS,
    parentSignal: params.parentSignal,
    temperature: params.temperature,
    sessionId: params.sessionId,
  });

  if (params.parentSignal?.aborted) {
    return {
      staged: false,
      merged: false,
      classification,
    };
  }

  if (classification.usage && params.onUsage) {
    params.onUsage(classification.usage);
  }

  if (!classification.ok || !classification.worthStaging) {
    return {
      staged: false,
      merged: false,
      classification,
    };
  }

  const writeOutcome = persistUserCorrectionLesson(
    params.repoRoot,
    safeText,
    safeTouchedFiles,
    params.now,
  );
  return {
    ...writeOutcome,
    classification,
  };
}

/**
 * Overwrites (or deletes when empty) `<repoRoot>/.pi/memories/.pending-lessons.jsonl`.
 */
export function writePendingLessons(
  repoRoot: string,
  records: readonly PendingLessonRecord[],
): void {
  withPendingLessonsLock(repoRoot, () => {
    writePendingLessonsUnlocked(repoRoot, records);
  });
}

/**
 * Atomically reads, transforms, and writes `.pending-lessons.jsonl` under the
 * advisory lockfile. Skips writing when `transform` returns `null`.
 */
export function updatePendingLessons(
  repoRoot: string,
  transform: (records: PendingLessonRecord[]) => PendingLessonRecord[] | null,
): number {
  return withPendingLessonsLock(repoRoot, () => {
    const existing = readPendingLessons(repoRoot);
    const next = transform(existing);
    if (next === null) return 0;
    writePendingLessonsUnlocked(repoRoot, next);
    return existing.length - next.length;
  });
}

const GENERIC_RUNNER_CMD_RE =
  /^(?:pytest|cargo\s+test|go\s+test|vitest|jest|mocha|bun\s+test|node\s+--test)\b/i;

const CORRECTION_FRAMING_STOPWORDS = new Set([
  "stop",
  "using",
  "running",
  "calling",
  "editing",
  "modifying",
  "never",
  "touch",
  "edit",
  "modify",
  "pass",
  "always",
  "include",
  "remember",
  "dont",
]);

const DISTINCTIVE_TOKEN_STOPWORDS = new Set([
  "when",
  "with",
  "from",
  "that",
  "this",
  "instead",
  "avoid",
  "commit",
  "files",
  "script",
  "custom",
  "runner",
  "package",
  "json",
  "during",
  "before",
  "after",
  "while",
  "without",
  "within",
  "under",
  "into",
  "over",
  "between",
  "through",
  "across",
]);

function extractDistinctiveTokens(text: string): string[] {
  const seen = new Set<string>();
  const matches = text.toLowerCase().match(/[a-z0-9_-]{4,}/g) ?? [];
  for (const tok of matches) {
    if (DISTINCTIVE_TOKEN_STOPWORDS.has(tok)) {
      continue;
    }
    seen.add(tok);
  }
  return [...seen];
}

/**
 * Removes pending lessons matching a newly saved memory precisely so saving
 * one card (e.g. citing `package.json`) never wipes sibling staged lessons.
 */
export function removeMatchingPendingLessons(
  repoRoot: string,
  matcher: {
    topicKey: string;
    title?: string;
    citedPaths?: readonly string[];
    content?: string;
    details?: string;
  },
): number {
  return updatePendingLessons(repoRoot, (existing) => {
    if (existing.length === 0) return null;

    const topicLower = matcher.topicKey.trim().toLowerCase();
    const citedNonManifest = new Set(
      (matcher.citedPaths ?? [])
        .map((p) => p.replace(/\\/g, "/").toLowerCase())
        .filter((p) => {
          const base = path.posix.basename(p);
          return !HUB_MANIFEST_BASENAMES.has(base);
        }),
    );
    const combinedText = `${matcher.title ?? ""} ${matcher.content ?? ""} ${matcher.details ?? ""}`.toLowerCase();

    const remaining: PendingLessonRecord[] = [];
    let removed = 0;

    for (const item of existing) {
      const idLower = item.id.trim().toLowerCase();
      const itemTopicLower = (item.topicKey ?? "").trim().toLowerCase();
      const matchesKey =
        topicLower.length > 0 &&
        (idLower === topicLower || (itemTopicLower.length > 0 && itemTopicLower === topicLower));

      let matched = matchesKey;

      if (!matched && item.evidenceKind === "init_runner_script") {
        const passCmd = (item.passingCommand ?? "").trim().toLowerCase();
        if (passCmd.length >= 6 && combinedText.includes(passCmd)) {
          matched = true;
        }
      } else if (!matched && item.evidenceKind === "user_correction") {
        const corrTokens = extractDistinctiveTokens(
          `${item.content ?? ""} ${item.userGoal}`,
        ).filter((t) => !CORRECTION_FRAMING_STOPWORDS.has(t));
        const hasFileOverlap =
          citedNonManifest.size > 0 &&
          item.touchedFiles.some((f) =>
            citedNonManifest.has(f.replace(/\\/g, "/").toLowerCase()),
          );
        if (hasFileOverlap) {
          if (corrTokens.length === 0 || corrTokens.some((t) => combinedText.includes(t))) {
            matched = true;
          }
        } else if (corrTokens.length >= 2) {
          const overlapCount = corrTokens.filter((t) => combinedText.includes(t)).length;
          if (
            overlapCount >= Math.min(3, corrTokens.length) ||
            (overlapCount >= 2 && overlapCount / corrTokens.length >= 0.6)
          ) {
            matched = true;
          }
        }
      } else if (!matched) {
        const failedCmd = item.failedCommand.trim().toLowerCase();
        const itemNonManifestFiles = item.touchedFiles
          .map((f) => f.replace(/\\/g, "/").toLowerCase())
          .filter((p) => !HUB_MANIFEST_BASENAMES.has(path.posix.basename(p)));
        const hasDisjointFiles =
          citedNonManifest.size > 0 &&
          itemNonManifestFiles.length > 0 &&
          !itemNonManifestFiles.some((f) => citedNonManifest.has(f));
        const isGenericRunnerCmd =
          extractPackageManagerScript(failedCmd) !== null ||
          GENERIC_RUNNER_CMD_RE.test(failedCmd);
        const matchesCmd =
          !hasDisjointFiles &&
          failedCmd.length >= 6 &&
          combinedText.includes(failedCmd) &&
          (!isGenericRunnerCmd ||
            extractDistinctiveTokens(`${item.userGoal} ${item.errorExcerpt}`).some(
              (t) => combinedText.includes(t),
            ));
        if (matchesCmd) {
          matched = true;
        } else if (citedNonManifest.size > 0) {
          const hasFileOverlap = item.touchedFiles.some((f) => {
            const norm = f.replace(/\\/g, "/").toLowerCase();
            return citedNonManifest.has(norm);
          });
          if (hasFileOverlap) {
            if (item.evidenceKind === "init_git_commit") {
              const goalTokens = extractDistinctiveTokens(item.userGoal);
              const overlapCount = goalTokens.filter((t) => combinedText.includes(t)).length;
              if (overlapCount >= 2) matched = true;
            } else if (
              item.evidenceKind === "verified_fix" ||
              item.evidenceKind === "verified_dead_end" ||
              item.topicKey === undefined
            ) {
              if (!item.userGoal && !item.errorExcerpt) {
                matched = true;
              } else {
                const tokens = extractDistinctiveTokens(`${item.userGoal} ${item.errorExcerpt}`);
                if (tokens.some((t) => combinedText.includes(t))) {
                  matched = true;
                }
              }
            }
          }
        }
      }

      if (matched) {
        removed += 1;
      } else {
        remaining.push(item);
      }
    }

    return removed > 0 ? remaining : null;
  });
}
