import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  StringEnum,
  type ClassifierApi,
  type ClassifierModel,
} from "@earendil-works/pi-ai";
import {
  truncateHead,
  type AgentToolResult,
  type ExtensionAPI,
  type ExtensionCommandContext,
  type ExtensionContext,
  type ExtensionToolContext,
} from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import {
  forgetMemory,
  HUB_MANIFEST_BASENAMES,
  listEffectiveMemories,
  normalizePathGlobs,
  parseMemoryMarkdown,
  readDefaultGitBranchRef,
  readGitBranchName,
  readMemoryDetails,
  recallCandidates,
  recordServeOutcome,
  saveMemory,
  serializeMemoryMarkdown,
  setMemoryAutoInject,
  syncMarkdownDirsToSqlite,
  tokenizeCodeAndText,
  validateMemoryContent,
  writeFileAtomicSync,
  type MemoryKind,
  type MemoryScope,
  type SavedMemoryRecord,
  type SqliteDatabase,
} from "./db.ts";
import type { MemoryCitation } from "./verify.ts";
import {
  appendPendingLessonDeduplicated,
  cancelHandoff,
  containsManualFixPlaceholder,
  countPendingLessons,
  HANDOFF_REL_PATH,
  readPendingLessons,
  redactSafeText,
  removeMatchingPendingLessons,
  resolvePendingLessonCitationsAndPaths,
  synthesizePendingCardDraft,
  updatePendingLessons,
  writeManualHandoff,
  writePendingLessons,
  type PendingLessonRecord,
} from "./handoff-compaction.ts";
import {
  classifyPairwiseConflicts,
  DEFAULT_ZERO_RPC_THRESHOLDS,
  evaluateGoldenTurnsForCalibration,
  MAX_CONFLICT_PAIRS,
  parseGoldenStagingLessonsJson,
  parseGoldenTurnsJson,
  PROMPT_SCHEMA_HASH,
  resolveCalibrationThresholds,
  validateActiveCalibration,
  type CalibrationRecord,
  type ConflictPairInput,
  type ConflictPairResult,
  type GoldenStagingLessonSpec,
  type GoldenTurnRegime,
  type GoldenTurnSpec,
} from "./scorer.ts";
import {
  anchorMatchesLiveText,
  captureCitations,
  isSensitiveFilePath,
  normalizePosixPath,
  normalizeRepoRelativePath,
  STALE_CITATION_PREFIX,
  verifyCitations,
} from "./verify.ts";
import {
  DECISIONS_LOG_REL_PATH,
  type MemrecConfig,
  type MemrecConfiguredMode,
  type MemrecEffectiveMode,
} from "./index.ts";
import {
  hasInteractiveTui,
  renderMemoryToolCall,
  renderMemoryToolResult,
  runMemoryPanelSession,
  type MemoryPanelTab,
} from "./ui.ts";

export const MEMORY_TOOL_PROMPT_GUIDELINES: string[] = [
  "memory(action='save'): after verifying a non-obvious repo format/flag rule or dead_end not in AGENTS.md (skip local bugs): When <trigger>: avoid <pitfall> -> instead <fix>.",
  "memory(action='get'): load L2 (details: ...) or [links: ...].",
  "memory(action='search'): before changing opaque build/runtime invariants.",
  "memory(action='handoff'): pause multi-session work or cancel=true.",
];

const MEMORY_ACTION_SCHEMA = StringEnum([
  "save",
  "get",
  "search",
  "forget",
  "handoff",
] as const);

const MEMORY_SCOPE_SCHEMA = StringEnum(["repo", "global"] as const);
const MEMORY_KIND_SCHEMA = StringEnum([
  "constraint",
  "root_cause",
  "dead_end",
] as const);

export const MEMORY_TOOL_PARAMETERS = Type.Object({
  action: MEMORY_ACTION_SCHEMA,
  scope: Type.Optional(MEMORY_SCOPE_SCHEMA),
  topicKey: Type.Optional(Type.String()),
  kind: Type.Optional(MEMORY_KIND_SCHEMA),
  title: Type.Optional(Type.String()),
  content: Type.Optional(Type.String({ description: "40-450 chars" })),
  details: Type.Optional(Type.String()),
  symbols: Type.Optional(Type.Array(Type.String())),
  links: Type.Optional(Type.Array(Type.String())),
  supersedes: Type.Optional(Type.String()),
  citeFiles: Type.Optional(
    Type.Array(
      Type.Object({
        path: Type.String(),
        anchor: Type.Optional(Type.String()),
      }),
    ),
  ),
  paths: Type.Optional(Type.Array(Type.String())),
  handoff: Type.Optional(
    Type.Object({
      cancel: Type.Optional(Type.Boolean()),
      goal: Type.Optional(Type.String()),
      currentState: Type.Optional(Type.String()),
      failedApproaches: Type.Optional(Type.String()),
      nextSteps: Type.Optional(Type.String()),
    }),
  ),
  query: Type.Optional(Type.String()),
  includeMuted: Type.Optional(Type.Boolean()),
});

export interface MemoryToolParams {
  action: "save" | "get" | "search" | "forget" | "handoff";
  scope?: MemoryScope;
  topicKey?: string;
  kind?: MemoryKind;
  title?: string;
  content?: string;
  details?: string;
  symbols?: string[];
  links?: string[];
  supersedes?: string;
  citeFiles?: Array<{ path: string; anchor?: string }>;
  paths?: string[];
  handoff?: {
    cancel?: boolean;
    goal?: string;
    currentState?: string;
    failedApproaches?: string;
    nextSteps?: string;
  };
  query?: string;
  includeMuted?: boolean;
}

export interface LifecycleRuntimeSnapshot {
  repoId: string;
  repoRoot: string;
  storeRoot?: string;
  db: SqliteDatabase | null;
  config: MemrecConfig;
  calibration: CalibrationRecord | null;
  calibrationValid?: boolean;
  effectiveMode: MemrecEffectiveMode;
  activeInjectedIds: Set<number>;
  sessionModifiedFiles: Set<string>;
  currentRunTopicKeysAccessed: Set<string>;
  hadEdits?: boolean;
  lastPassingCommand?: string;
  verifiedSinceLastEdit?: boolean;
}

export interface LifecycleToolsBridge {
  ensureInitialized(ctx: ExtensionContext): boolean;
  getSnapshot(): LifecycleRuntimeSnapshot;
  getGlobalMemoriesDir(): string;
  resolveClassifierModel(ctx: ExtensionContext): ClassifierModel<ClassifierApi> | null;
  refreshCalibration(ctx: ExtensionContext, force?: boolean): void;
  setMode(
    ctx: ExtensionContext,
    mode: MemrecConfiguredMode,
  ): { effectiveMode: MemrecEffectiveMode; reason?: string };
  updatePendingLessonsStatus(ctx: ExtensionContext): void;
  markCuratingLessons(ids: readonly string[], prompt?: string): void;
}

const TRIVIAL_SUBJECT_RE =
  /^(?:wip|(?:fix|chore|style)(?:\([^)]*\))?:?\s+(?:lint|linting|typo|typos|format|formatting|prettier|eslint|style|whitespace|ci|types?)(?:\s+(?:errors?|issues?|warnings?|checks?|sweep|only))?)$/i;
const NPM_LIFECYCLE_HOOKS = new Set([
  "prepare",
  "prepublish",
  "prepublishonly",
  "prepack",
  "postpack",
  "publish",
  "postpublish",
  "preinstall",
  "install",
  "postinstall",
  "preuninstall",
  "uninstall",
  "postuninstall",
  "preversion",
  "version",
  "postversion",
]);
const LOCKFILE_BASENAMES = new Set([
  "package-lock.json",
  "bun.lock",
  "bun.lockb",
  "pnpm-lock.yaml",
  "yarn.lock",
  "cargo.lock",
  "poetry.lock",
  "pipfile.lock",
  "gemfile.lock",
  "composer.lock",
  "go.sum",
]);

const DOCTOR_MIN_JACCARD = 0.35;
const DOCTOR_MAX_SPECIFIC_DEGREE = 5;
const DOCTOR_SHARED_TARGET_MIN_JACCARD = 0.1;
const SKILL_PROMOTE_MIN_USED_COUNT = 3;

const MODULE_DIR = path.dirname(fileURLToPath(import.meta.url));

function textResult(
  text: string,
  details?: Record<string, unknown>,
): AgentToolResult<Record<string, unknown>> {
  const truncated = truncateHead(text);
  const finalText = truncated.truncated
    ? `${truncated.content}\n[truncated to ${truncated.outputLines}/${truncated.totalLines} lines]`
    : truncated.content;
  return {
    content: [{ type: "text", text: finalText }],
    details: details ?? {},
  };
}

/**
 * Converts a `topic_key` into an Agent Skills compliant directory/name slug:
 * lowercase `a-z`, `0-9`, single hyphens only, `1..64` chars.
 */
export function topicKeyToSkillSlug(topicKey: string): string {
  const slug = topicKey
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/-{2,}/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64)
    .replace(/-+$/g, "");
  return slug || "memory-skill";
}

function isIgnoredLockOrSnapshotFile(filePath: string): boolean {
  const norm = normalizePosixPath(filePath);
  if (!norm) return true;
  const base = path.posix.basename(norm).toLowerCase();
  if (LOCKFILE_BASENAMES.has(base)) return true;
  if (base.endsWith(".snap")) return true;
  return false;
}

function normalizeGitNumstatPath(rawPath: string): string {
  let cleaned = rawPath.trim();
  // Handle git brace renames like `src/{old.ts => new.ts}`
  const braceRename = cleaned.match(/^(.*)\{[^{}]*=>\s*([^{}]*)\}(.*)$/);
  if (braceRename) {
    cleaned = `${braceRename[1]}${braceRename[2].trim()}${braceRename[3]}`;
  } else if (cleaned.includes(" => ")) {
    const parts = cleaned.split(" => ");
    cleaned = parts[parts.length - 1]!.trim();
  }
  return normalizePosixPath(cleaned.replace(/^"|"$/g, ""));
}

/**
 * Deterministically extracts custom non-default build/test runner scripts from
 * `package.json`, `Makefile`/`justfile`, and root `.ps1`/`.sh` launchers.
 * Produces zero directory-tree overviews.
 */
export function extractRunnerScripts(repoRoot: string): PendingLessonRecord[] {
  const nowIso = new Date().toISOString();
  const out: PendingLessonRecord[] = [];
  const seenIds = new Set<string>();

  const pushRecord = (record: PendingLessonRecord): void => {
    if (seenIds.has(record.id)) return;
    seenIds.add(record.id);
    const draft = synthesizePendingCardDraft(record);
    out.push({
      ...record,
      topicKey: record.topicKey || draft.topicKey,
      title: record.title || draft.title,
      content: record.content || draft.content,
    });
  };

  // 1. package.json scripts
  const pkgPath = path.join(repoRoot, "package.json");
  if (fs.existsSync(pkgPath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(pkgPath, "utf8")) as {
        scripts?: Record<string, unknown>;
      };
      if (parsed && parsed.scripts && typeof parsed.scripts === "object") {
        for (const [name, rawCmd] of Object.entries(parsed.scripts)) {
          if (typeof rawCmd !== "string") continue;
          const cmd = redactSafeText(rawCmd.trim(), 240);
          if (!cmd) continue;
          if (/no test specified/i.test(cmd)) continue;
          const safeName = redactSafeText(name.trim(), 64);
          if (!safeName) continue;
          if (NPM_LIFECYCLE_HOOKS.has(safeName.toLowerCase())) continue;
          const hash = crypto
            .createHash("sha256")
            .update(`pkg:${safeName}:${cmd}`)
            .digest("hex")
            .slice(0, 10);
          pushRecord({
            id: `init-runner-pkg-${hash}`,
            timestamp: nowIso,
            evidenceKind: "init_runner_script",
            touchedFiles: ["package.json"],
            failedCommand: "",
            errorExcerpt: `package.json script "${safeName}": ${cmd}`,
            passingCommand: `npm run ${safeName}`,
            userGoal: `Custom package.json runner script "${safeName}": ${cmd}`,
            topicKey: `runner:${safeName.toLowerCase().replace(/[^a-z0-9:_-]+/g, "-")}`,
            title: `Use npm run ${safeName} runner script`,
            source: "init",
          });
        }
      }
    } catch {
      // ignore malformed package.json
    }
  }

  let rootEntries: fs.Dirent[] = [];
  try {
    rootEntries = fs
      .readdirSync(repoRoot, { withFileTypes: true })
      .sort((a, b) => a.name.localeCompare(b.name));
  } catch {
    rootEntries = [];
  }

  // 2. Makefile / justfile targets (match real directory entries so case-insensitive FS never double-stages)
  const buildFileRunners = new Map<string, "make" | "just">([
    ["makefile", "make"],
    ["gnumakefile", "make"],
    ["justfile", "just"],
  ]);
  for (const entry of rootEntries) {
    if (!entry.isFile()) continue;
    const runner = buildFileRunners.get(entry.name.toLowerCase());
    if (!runner) continue;
    const abs = path.join(repoRoot, entry.name);
    try {
      const text = fs.readFileSync(abs, "utf8");
      const targets: string[] = [];
      for (const line of text.split(/\r?\n/)) {
        const m =
          runner === "make"
            ? line.match(/^([A-Za-z0-9][A-Za-z0-9_.-]*)\s*:(?!=)/)
            : line.match(/^([A-Za-z0-9][A-Za-z0-9_-]*)(?:\s+[^:]*)?:/);
        if (!m) continue;
        const target = m[1]!;
        if (target.startsWith(".")) continue;
        if (!targets.includes(target)) targets.push(target);
      }
      if (targets.length > 0) {
        const subset = targets.slice(0, 12);
        const hash = crypto
          .createHash("sha256")
          .update(`${entry.name}:${subset.join(",")}`)
          .digest("hex")
          .slice(0, 10);
        pushRecord({
          id: `init-runner-${runner}-${hash}`,
          timestamp: nowIso,
          evidenceKind: "init_runner_script",
          touchedFiles: [entry.name],
          failedCommand: "",
          errorExcerpt: `${entry.name} targets: ${subset.join(", ")}`,
          passingCommand: `${runner} ${subset[0]}`,
          userGoal: `Custom ${entry.name} targets (${subset.join(", ")})`,
          topicKey: `runner:${runner}-targets`,
          title: `Use ${entry.name} targets for repository workflows`,
          source: "init",
        });
      }
    } catch {
      // ignore read errors
    }
  }

  // 3. Root .ps1 / .sh launchers
  for (const entry of rootEntries) {
    if (!entry.isFile()) continue;
    if (!/\.(ps1|sh)$/i.test(entry.name)) continue;
    if (isSensitiveFilePath(entry.name)) continue;
    const hash = crypto
      .createHash("sha256")
      .update(`launcher:${entry.name}`)
      .digest("hex")
      .slice(0, 10);
    pushRecord({
      id: `init-runner-script-${hash}`,
      timestamp: nowIso,
      evidenceKind: "init_runner_script",
      touchedFiles: [entry.name],
      failedCommand: "",
      errorExcerpt: `Root launcher script: ${entry.name}`,
      passingCommand: `./${entry.name}`,
      userGoal: `Root launcher script ${entry.name}`,
      topicKey: `runner:${entry.name.toLowerCase().replace(/[^a-z0-9_-]+/g, "-")}`,
      title: `Use root launcher ${entry.name}`,
      source: "init",
    });
  }

  return out;
}

interface ParsedGitInitResult {
  accepted: PendingLessonRecord[];
  rejectedTrivial: number;
  rejectedBulk: number;
}

/**
 * Parses `git log --format=%H%x09%s --numstat` output and enforces the three
 * `RepoMem` (ICLR 2026) anti-noise specificity filters:
 *   1. Reject trivial subjects (`< 24` chars or matching trivial lint/typo/wip regex)
 *   2. Reject noisy bulk sweeps touching `0` or `> 5` non-lockfile source files
 *   3. Stage surviving focused commits (`1..5` source files + causal subject)
 */
export function parseAndFilterGitInitLog(stdout: string): ParsedGitInitResult {
  const commits: Array<{ hash: string; subject: string; files: string[] }> = [];
  let current: { hash: string; subject: string; files: string[] } | null = null;

  for (const rawLine of stdout.split(/\r?\n/)) {
    const noCr = rawLine.replace(/\r$/, "");
    if (!noCr.trim()) continue;

    const headerMatch = noCr.match(/^([0-9a-f]{40,64})\t([^\t]*)$/i);
    if (headerMatch) {
      current = {
        hash: headerMatch[1]!,
        subject: headerMatch[2]!.trim(),
        files: [],
      };
      commits.push(current);
      continue;
    }

    if (!current) continue;
    const numstatMatch = noCr.match(/^(\d+|-)\t(\d+|-)\t(.+)$/);
    if (numstatMatch) {
      const normalized = normalizeGitNumstatPath(numstatMatch[3]!);
      if (
        normalized &&
        !isIgnoredLockOrSnapshotFile(normalized) &&
        !isSensitiveFilePath(normalized) &&
        !current.files.includes(normalized)
      ) {
        current.files.push(normalized);
      }
    }
  }

  const accepted: PendingLessonRecord[] = [];
  let rejectedTrivial = 0;
  let rejectedBulk = 0;
  const nowIso = new Date().toISOString();

  for (const commit of commits) {
    const safeSubject = redactSafeText(commit.subject, 240).trim();
    if (safeSubject.length < 24 || TRIVIAL_SUBJECT_RE.test(safeSubject)) {
      rejectedTrivial += 1;
      continue;
    }

    if (commit.files.length === 0 || commit.files.length > 5) {
      rejectedBulk += 1;
      continue;
    }

    const shortHash = commit.hash.slice(0, 12);
    const baseCommitRecord: PendingLessonRecord = {
      id: `init-git-${shortHash}`,
      timestamp: nowIso,
      evidenceKind: "init_git_commit",
      touchedFiles: commit.files,
      failedCommand: "",
      errorExcerpt: `Commit ${shortHash} (${commit.files.length} files): ${safeSubject}`,
      passingCommand: null,
      userGoal: safeSubject,
      topicKey: `git:${shortHash}`,
      title: safeSubject.slice(0, 100),
      source: "init",
    };
    const commitDraft = synthesizePendingCardDraft(baseCommitRecord);
    accepted.push({
      ...baseCommitRecord,
      content: commitDraft.content,
    });
  }

  return { accepted, rejectedTrivial, rejectedBulk };
}

const CLAUDE_RULES_MAX_DEPTH = 4;
const CLAUDE_RULES_MAX_FILES = 32;
const CLAUDE_RULES_MAX_BYTES = 32 * 1024;
const RENAME_SCAN_MAX_FILES = 2000;
const RENAME_SCAN_MAX_BYTES = 512 * 1024;
const RENAME_SCAN_SKIP_DIRS = new Set([
  ".git",
  "node_modules",
  ".pi",
  "dist",
  "build",
  "coverage",
  ".next",
  ".turbo",
  "target",
  "vendor",
]);

function parseClaudeRuleFrontmatter(raw: string): {
  paths: string[];
  title: string;
  body: string;
} {
  const normalized = raw.replace(/^\uFEFF/, "").replace(/\r\n/g, "\n");
  const match = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (!match) {
    return { paths: [], title: "", body: normalized };
  }
  const fmLines = match[1]!.split("\n");
  const body = match[2] ?? "";
  let title = "";
  const rawPaths: string[] = [];

  const stripYamlQuotes = (v: string): string => {
    const t = v.trim();
    if (
      (t.startsWith('"') && t.endsWith('"')) ||
      (t.startsWith("'") && t.endsWith("'"))
    ) {
      return t.slice(1, -1).trim();
    }
    return t;
  };

  const stripInlineYamlComment = (s: string): string => {
    let quote: '"' | "'" | null = null;
    for (let i = 0; i < s.length; i += 1) {
      const ch = s[i]!;
      if (quote) {
        if (ch === "\\" && quote === '"') {
          i += 1;
        } else if (ch === quote) {
          quote = null;
        }
        continue;
      }
      if (ch === '"' || ch === "'") {
        quote = ch;
        continue;
      }
      if (ch === "#" && (i === 0 || /\s/.test(s[i - 1]!))) {
        return s.slice(0, i).trim();
      }
    }
    return s.trim();
  };

  const splitTopLevelCommas = (s: string): string[] => {
    const parts: string[] = [];
    let quote: '"' | "'" | null = null;
    let braceDepth = 0;
    let start = 0;
    for (let i = 0; i < s.length; i += 1) {
      const ch = s[i]!;
      if (quote) {
        if (ch === "\\" && quote === '"') {
          i += 1;
        } else if (ch === quote) {
          quote = null;
        }
        continue;
      }
      if (ch === '"' || ch === "'") {
        quote = ch;
      } else if (ch === "{") {
        braceDepth += 1;
      } else if (ch === "}" && braceDepth > 0) {
        braceDepth -= 1;
      } else if (ch === "," && braceDepth === 0) {
        parts.push(s.slice(start, i));
        start = i + 1;
      }
    }
    parts.push(s.slice(start));
    return parts;
  };

  for (let i = 0; i < fmLines.length; i += 1) {
    const line = fmLines[i]!;
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const kv = trimmed.match(/^([A-Za-z_][A-Za-z0-9_-]*):\s*(.*)$/);
    if (!kv) continue;
    const key = kv[1]!.toLowerCase();
    const rest = stripInlineYamlComment(kv[2]!);
    if (key === "title" || key === "description") {
      if (!title && rest) title = stripYamlQuotes(rest);
      continue;
    }
    if (key === "paths" || key === "globs") {
      if (rest.startsWith("[") && rest.endsWith("]")) {
        const inner = rest.slice(1, -1).trim();
        if (inner) {
          for (const part of splitTopLevelCommas(inner)) {
            const val = stripYamlQuotes(part);
            if (val) rawPaths.push(val);
          }
        }
      } else if (rest.length > 0) {
        for (const part of splitTopLevelCommas(rest)) {
          const val = stripYamlQuotes(part);
          if (val) rawPaths.push(val);
        }
      } else {
        while (i + 1 < fmLines.length) {
          const nextLine = fmLines[i + 1]!;
          const itemMatch = nextLine.match(/^\s*-\s+(.+)$/);
          if (!itemMatch) break;
          i += 1;
          const val = stripYamlQuotes(stripInlineYamlComment(itemMatch[1]!));
          if (val) rawPaths.push(val);
        }
      }
    }
  }

  return { paths: normalizePathGlobs(rawPaths), title, body };
}

/**
 * Scans `<repoRoot>/.claude/rules/*.md` and stages each non-trivial rule into
 * `PendingLessonRecord` items preserving YAML `paths:` globs and `L2` details.
 */
export function extractClaudeRules(repoRoot: string): PendingLessonRecord[] {
  const rulesRoot = path.join(repoRoot, ".claude", "rules");
  if (!fs.existsSync(rulesRoot)) return [];
  let realRepoRoot: string;
  try {
    realRepoRoot = fs.realpathSync(repoRoot);
  } catch {
    return [];
  }

  const out: PendingLessonRecord[] = [];
  const nowIso = new Date().toISOString();

  const walk = (dir: string, depth: number): void => {
    if (depth > CLAUDE_RULES_MAX_DEPTH || out.length >= CLAUDE_RULES_MAX_FILES) return;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      if (out.length >= CLAUDE_RULES_MAX_FILES) return;
      const absPath = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(absPath, depth + 1);
        continue;
      }
      if (!entry.isFile() || !entry.name.toLowerCase().endsWith(".md")) continue;
      let stat: fs.Stats;
      try {
        stat = fs.statSync(absPath);
        if (!stat.isFile() || stat.size > CLAUDE_RULES_MAX_BYTES) continue;
        const realAbs = fs.realpathSync(absPath);
        const realRel = normalizeRepoRelativePath(realRepoRoot, realAbs);
        if (!realRel || isSensitiveFilePath(realRel)) continue;
      } catch {
        continue;
      }
      const relFromRules = normalizePosixPath(path.relative(rulesRoot, absPath));
      if (!relFromRules) continue;
      let rawText: string;
      try {
        rawText = fs.readFileSync(absPath, "utf8");
      } catch {
        continue;
      }
      const parsed = parseClaudeRuleFrontmatter(rawText);
      const safeBody = redactSafeText(parsed.body, 3000);
      if (safeBody.length < 20) continue;

      const headingMatch = safeBody.match(/^#\s+(.+)$/m);
      const stem = relFromRules.replace(/\.md$/i, "");
      const title = redactSafeText(
        parsed.title ||
          headingMatch?.[1]?.trim() ||
          stem.replace(/[/_-]+/g, " ").trim(),
        96,
      );
      const slug = stem
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-+|-+$/g, "")
        .slice(0, 48)
        .replace(/-+$/g, "");
      const topicKey = `rule:${slug || "imported"}`;
      const hash = crypto
        .createHash("sha256")
        .update(relFromRules.toLowerCase())
        .digest("hex")
        .slice(0, 12);

      const singleLineBody = safeBody.replace(/\s+/g, " ").trim();
      const bodyIsValidContrastive =
        singleLineBody.length >= 40 &&
        singleLineBody.length <= 450 &&
        /^when\b/i.test(singleLineBody) &&
        /(?:->|→)\s*instead\b/i.test(singleLineBody) &&
        validateMemoryContent(singleLineBody).ok;

      const baseRecord: PendingLessonRecord = {
        id: `init-claude-rule-${hash}`,
        timestamp: nowIso,
        evidenceKind: "init_claude_rule",
        touchedFiles: [],
        failedCommand: "",
        errorExcerpt: `.claude/rules/${relFromRules}`,
        passingCommand: null,
        userGoal: title,
        topicKey,
        title,
        ...(parsed.paths.length > 0 ? { paths: parsed.paths } : {}),
        ...(bodyIsValidContrastive
          ? { content: singleLineBody }
          : { details: safeBody }),
        source: "init",
      };
      const draft = synthesizePendingCardDraft(baseRecord);
      out.push({
        ...baseRecord,
        content: baseRecord.content ?? draft.content,
      });
    }
  };

  walk(rulesRoot, 0);
  return out;
}

interface MemoryInitResult {
  stagedRunners: number;
  stagedCommits: number;
  stagedClaudeRules: number;
  duplicatesSkipped: number;
  rejectedTrivial: number;
  rejectedBulk: number;
  gitScanned: boolean;
  stagedRecords: PendingLessonRecord[];
}

/**
 * Runs specificity-filtered `/memory init` (RepoMem sparse-history guard) and
 * stages surviving custom runner scripts and focused fix/revert/workaround
 * commits into `.pi/memories/.pending-lessons.jsonl`.
 */
export async function runMemoryInit(
  pi: ExtensionAPI,
  repoRoot: string,
  storeRoot: string = repoRoot,
): Promise<MemoryInitResult> {
  const runnerRecords = extractRunnerScripts(repoRoot);
  const claudeRuleRecords = extractClaudeRules(repoRoot);
  let gitScanned = false;
  let gitParsed: ParsedGitInitResult = {
    accepted: [],
    rejectedTrivial: 0,
    rejectedBulk: 0,
  };

  if (fs.existsSync(path.join(repoRoot, ".git"))) {
    gitScanned = true;
    try {
      const execRes = await pi.exec(
        "git",
        [
          "-c",
          "core.quotepath=false",
          "log",
          "-n",
          "100",
          "--no-merges",
          "--basic-regexp",
          "--grep=fix\\|revert\\|workaround\\|oom\\|deadlock\\|hang",
          "-i",
          "--format=%H%x09%s",
          "--numstat",
        ],
        { cwd: repoRoot, timeout: 3000 },
      );
      if (execRes.code === 0 && execRes.stdout) {
        gitParsed = parseAndFilterGitInitLog(execRes.stdout);
      }
    } catch {
      // fail-open when git is unavailable or repo has no commits yet
    }
  }

  let stagedRunners = 0;
  let stagedCommits = 0;
  let stagedClaudeRules = 0;
  let duplicatesSkipped = 0;
  const stagedRecords: PendingLessonRecord[] = [];

  for (const rec of runnerRecords) {
    const res = appendPendingLessonDeduplicated(storeRoot, rec);
    if (res.appended) {
      stagedRunners += 1;
      stagedRecords.push(rec);
    } else if (res.duplicate) {
      duplicatesSkipped += 1;
    }
  }

  for (const rec of claudeRuleRecords) {
    const res = appendPendingLessonDeduplicated(storeRoot, rec);
    if (res.appended) {
      stagedClaudeRules += 1;
      stagedRecords.push(rec);
    } else if (res.duplicate) {
      duplicatesSkipped += 1;
    }
  }

  for (const rec of gitParsed.accepted) {
    const res = appendPendingLessonDeduplicated(storeRoot, rec);
    if (res.appended) {
      stagedCommits += 1;
      stagedRecords.push(rec);
    } else if (res.duplicate) {
      duplicatesSkipped += 1;
    }
  }

  return {
    stagedRunners,
    stagedCommits,
    stagedClaudeRules,
    duplicatesSkipped,
    rejectedTrivial: gitParsed.rejectedTrivial,
    rejectedBulk: gitParsed.rejectedBulk,
    gitScanned,
    stagedRecords,
  };
}

function tokenSetForDoctor(card: SavedMemoryRecord): Set<string> {
  const combined = `${card.topic_key} ${card.title} ${card.content} ${card.symbols.join(" ")}`;
  const tokenized = tokenizeCodeAndText(combined);
  const out = new Set<string>();
  for (const tok of tokenized.split(/\s+/)) {
    if (tok.length >= 2) out.add(tok);
  }
  return out;
}

function jaccardSimilarity(a: ReadonlySet<string>, b: ReadonlySet<string>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let intersection = 0;
  const [small, large] = a.size <= b.size ? [a, b] : [b, a];
  for (const tok of small) {
    if (large.has(tok)) intersection += 1;
  }
  const union = a.size + b.size - intersection;
  return union > 0 ? intersection / union : 0;
}

function hasSetOverlap(a: ReadonlySet<string>, b: ReadonlySet<string>): boolean {
  if (a.size === 0 || b.size === 0) return false;
  const [small, large] = a.size <= b.size ? [a, b] : [b, a];
  for (const item of small) {
    if (large.has(item)) return true;
  }
  return false;
}

/**
 * Selects high-similarity candidate pairs (`token Jaccard >= 0.35`, or shared
 * non-hub cited file/symbol with `degree <= 5` and `Jaccard >= 0.10`) for
 * `/memory doctor` single-pass conflict auditing.
 */
export function findDoctorConflictCandidates(
  cards: readonly SavedMemoryRecord[],
  maxPairs: number = MAX_CONFLICT_PAIRS,
): ConflictPairInput[] {
  const active = cards.filter((c) => c.auto_inject === 1);
  if (active.length < 2) return [];

  const fileFreq = new Map<string, number>();
  const symFreq = new Map<string, number>();
  for (const card of active) {
    const seenFiles = new Set<string>();
    for (const cite of card.citations) {
      const k = cite.path.trim().toLowerCase();
      if (k && !seenFiles.has(k)) {
        seenFiles.add(k);
        fileFreq.set(k, (fileFreq.get(k) ?? 0) + 1);
      }
    }
    const seenSyms = new Set<string>();
    for (const sym of card.symbols) {
      const k = sym.trim().toLowerCase();
      if (k && !seenSyms.has(k)) {
        seenSyms.add(k);
        symFreq.set(k, (symFreq.get(k) ?? 0) + 1);
      }
    }
  }

  const specificKeys = active.map((card) => {
    const keys = new Set<string>();
    for (const cite of card.citations) {
      const k = cite.path.trim().toLowerCase();
      if (k && (fileFreq.get(k) ?? 0) <= DOCTOR_MAX_SPECIFIC_DEGREE) {
        keys.add(`f:${k}`);
      }
    }
    for (const sym of card.symbols) {
      const k = sym.trim().toLowerCase();
      if (k && (symFreq.get(k) ?? 0) <= DOCTOR_MAX_SPECIFIC_DEGREE) {
        keys.add(`s:${k}`);
      }
    }
    return keys;
  });

  const tokenSets = active.map((c) => tokenSetForDoctor(c));
  const scored: Array<{ pair: ConflictPairInput; sim: number }> = [];

  for (let i = 0; i < active.length; i += 1) {
    const a = active[i]!;
    for (let j = i + 1; j < active.length; j += 1) {
      const b = active[j]!;
      const jac = jaccardSimilarity(tokenSets[i]!, tokenSets[j]!);
      const sharesSpecific = hasSetOverlap(specificKeys[i]!, specificKeys[j]!);
      if (
        jac >= DOCTOR_MIN_JACCARD ||
        (sharesSpecific && jac >= DOCTOR_SHARED_TARGET_MIN_JACCARD)
      ) {
        scored.push({
          sim: sharesSpecific ? Math.max(jac, DOCTOR_MIN_JACCARD) + 0.05 : jac,
          pair: {
            id: `${a.topic_key}::${b.topic_key}`,
            a: {
              topic_key: a.topic_key,
              scope: a.scope,
              kind: a.kind,
              title: a.title,
              content: a.content,
            },
            b: {
              topic_key: b.topic_key,
              scope: b.scope,
              kind: b.kind,
              title: b.title,
              content: b.content,
            },
          },
        });
      }
    }
  }

  scored.sort((x, y) => y.sim - x.sim);
  return scored.slice(0, maxPairs).map((item) => item.pair);
}

function resolveEditedCitations(
  repoRoot: string,
  scope: MemoryScope,
  citations: ReadonlyArray<MemoryCitation>,
): MemoryCitation[] {
  if (scope !== "repo" || citations.length === 0) return [];
  const out: MemoryCitation[] = [];
  for (const cit of citations) {
    const rawAnchor = cit.anchor?.trim();
    const captured = captureCitations(repoRoot, [
      { path: cit.path, ...(rawAnchor ? { anchor: rawAnchor } : {}) },
    ]);
    if (captured.length > 0) {
      const fresh = captured[0]!;
      if (rawAnchor && rawAnchor.length > 0 && fresh.anchor === undefined) {
        if (cit.sha256.trim().length > 0) {
          out.push({
            path: fresh.path,
            sha256: cit.sha256,
            anchor: rawAnchor.slice(0, 120),
          });
          continue;
        }
      }
      out.push(fresh);
    } else if (cit.sha256.trim().length > 0 && !isSensitiveFilePath(cit.path)) {
      out.push({
        ...cit,
        path: normalizeRepoRelativePath(repoRoot, cit.path) ?? normalizePosixPath(cit.path),
      });
    }
  }
  return out;
}

interface RefreshAnchorVerifiedDigestsResult {
  refreshedCards: Array<{ topicKey: string; paths: string[] }>;
  skippedDrifted: number;
  skippedOrphaned: number;
  skippedNoAnchor: number;
}

/**
 * Deterministically re-stamps `sha256` on `.md` cards (and syncs SQLite)
 * strictly for repo cards whose file digest changed while every cited path
 * still exists and every citation has a non-empty anchor matching live disk
 * (exact or whitespace-normalized). Zero LLM calls; drifted/orphaned/anchorless
 * cards are left untouched.
 */
function refreshAnchorVerifiedDigests(params: {
  db: SqliteDatabase;
  repoId: string;
  repoRoot: string;
  storeRoot?: string;
  globalDir: string;
}): RefreshAnchorVerifiedDigestsResult {
  const storeRoot = params.storeRoot ?? params.repoRoot;
  const resolvedRoot = path.resolve(params.repoRoot);
  const cards = listEffectiveMemories(params.db, params.repoId, {
    includeMuted: true,
  });

  const refreshedCards: Array<{ topicKey: string; paths: string[] }> = [];
  let skippedDrifted = 0;
  let skippedOrphaned = 0;
  let skippedNoAnchor = 0;

  for (const card of cards) {
    if (card.scope !== "repo" || card.citations.length === 0) continue;
    const check = verifyCitations(params.repoRoot, card.citations);
    if (check.status === "orphaned_path") {
      skippedOrphaned += 1;
      continue;
    }
    if (check.status === "drifted_anchor") {
      skippedDrifted += 1;
      continue;
    }
    if (
      check.status !== "verified_fresh" ||
      check.details.length !== card.citations.length
    ) {
      continue;
    }

    const changedIndices: number[] = [];
    for (let i = 0; i < check.details.length; i += 1) {
      const d = check.details[i]!;
      if (d.actualSha256 && d.actualSha256 !== d.expectedSha256) {
        changedIndices.push(i);
      }
    }
    if (changedIndices.length === 0) continue;

    // Require every citation on the card to have a non-empty live-matching anchor
    let missingAnchor = false;
    let anchorMismatch = false;
    for (let i = 0; i < card.citations.length; i += 1) {
      const cit = card.citations[i]!;
      const detail = check.details[i]!;
      const anchor = cit.anchor?.trim() ?? "";
      if (anchor.length === 0) {
        missingAnchor = true;
        break;
      }
      if (detail.actualSha256 !== detail.expectedSha256) {
        if (detail.anchorMatched !== true) {
          anchorMismatch = true;
          break;
        }
      } else {
        const relPath = normalizeRepoRelativePath(resolvedRoot, cit.path);
        if (!relPath) {
          anchorMismatch = true;
          break;
        }
        try {
          const text = fs.readFileSync(path.join(resolvedRoot, relPath), "utf8");
          if (!anchorMatchesLiveText(text, anchor)) {
            anchorMismatch = true;
            break;
          }
        } catch {
          anchorMismatch = true;
          break;
        }
      }
    }

    if (missingAnchor) {
      skippedNoAnchor += 1;
      continue;
    }
    if (anchorMismatch) {
      skippedDrifted += 1;
      continue;
    }

    if (!fs.existsSync(card.md_abs_path)) continue;
    try {
      const rawMd = fs.readFileSync(card.md_abs_path, "utf8");
      const parsed = parseMemoryMarkdown(rawMd, {
        scope: card.scope,
        fallbackTopicKey: card.topic_key,
      });
      const updatedByPath = new Map<string, string>();
      for (const idx of changedIndices) {
        const d = check.details[idx]!;
        if (d.actualSha256) {
          updatedByPath.set(normalizePosixPath(d.path), d.actualSha256);
        }
      }
      const updatedPaths: string[] = [];
      parsed.citations = parsed.citations.map((cit) => {
        const norm =
          normalizeRepoRelativePath(resolvedRoot, cit.path) ??
          normalizePosixPath(cit.path);
        const nextSha = updatedByPath.get(norm);
        if (nextSha && nextSha !== cit.sha256) {
          updatedPaths.push(norm);
          return { ...cit, sha256: nextSha };
        }
        return cit;
      });
      if (updatedPaths.length > 0) {
        writeFileAtomicSync(card.md_abs_path, serializeMemoryMarkdown(parsed));
        refreshedCards.push({ topicKey: card.topic_key, paths: updatedPaths });
      }
    } catch {
      // leave malformed/unreadable card untouched
    }
  }

  if (refreshedCards.length > 0) {
    syncMarkdownDirsToSqlite(params.db, {
      repoId: params.repoId,
      repoRoot: storeRoot,
      globalDir: params.globalDir,
      force: true,
    });
  }

  return {
    refreshedCards,
    skippedDrifted,
    skippedOrphaned,
    skippedNoAnchor,
  };
}

const DAY_MS = 86_400_000;
const STALE_UNUSED_AGE_DAYS = 60;
const STALE_UNUSED_AGE_MS = STALE_UNUSED_AGE_DAYS * DAY_MS;

export interface MemoryDoctorReport {
  syncedUpserted: number;
  syncedDeleted: number;
  syncErrors: Array<{ file: string; reason: string }>;
  totalCards: number;
  activeCards: number;
  refreshedCards?: Array<{ topicKey: string; paths: string[] }>;
  repairedRenames?: Array<{ topicKey: string; renames: Array<{ from: string; to: string }> }>;
  prunedOrphans?: Array<{ topicKey: string; missingPaths: string[] }>;
  skippedOrphansOnDefaultBranch?: Array<{ topicKey: string; missingPaths: string[] }>;
  defaultBranchName?: string;
  retiredDuplicates?: Array<{
    kept: string;
    retired: string;
    scope: MemoryScope;
  }>;
  orphanedCards: Array<{ topicKey: string; missingPaths: string[] }>;
  driftedCards: Array<{ topicKey: string; driftedPaths: string[] }>;
  candidateConflictPairs: number;
  contradictions: ConflictPairResult[];
  duplicates: ConflictPairResult[];
  conflictCheckSkippedReason?: string;
  calibrationHealthy: boolean;
  calibrationStatus: string;
  mutedCards: Array<{ topicKey: string; ignoredStreak: number }>;
  graduationCandidates: Array<{ topicKey: string; usedCount: number }>;
  unanchoredRepoCards: Array<{ topicKey: string; kind: MemoryKind }>;
  staleUnusedCards: Array<{ topicKey: string; scope: MemoryScope; ageDays: number }>;
  pendingLessonsCount: number;
}

export async function findMissingPathsOnDefaultBranch(params: {
  pi?: ExtensionAPI;
  repoRoot: string;
  missingPaths: readonly string[];
}): Promise<{ defaultBranch?: string; presentPaths: Set<string> }> {
  const presentPaths = new Set<string>();
  const currentBranch = readGitBranchName(params.repoRoot);
  const defaultRef = readDefaultGitBranchRef(params.repoRoot);
  if (!currentBranch || !defaultRef || defaultRef.startsWith("-")) return { presentPaths };
  const bareDefault = defaultRef.replace(/^origin\//i, "");
  if (currentBranch.toLowerCase() === bareDefault.toLowerCase()) {
    return { defaultBranch: defaultRef, presentPaths };
  }
  const uniqueMissing = Array.from(
    new Set(
      params.missingPaths
        .map((p) => normalizePosixPath(p))
        .filter((p) => p.length > 0 && !p.startsWith("..") && !path.posix.isAbsolute(p)),
    ),
  );
  if (uniqueMissing.length === 0 || !params.pi?.exec) {
    return { defaultBranch: defaultRef, presentPaths };
  }
  try {
    const res = await params.pi.exec(
      "git",
      ["-c", "core.quotepath=false", "ls-tree", "-r", "--name-only", defaultRef, "--", ...uniqueMissing],
      { cwd: params.repoRoot, timeout: 2000 },
    );
    if (res.code === 0 && res.stdout) {
      for (const rawLine of res.stdout.split(/\r?\n/)) {
        const norm = normalizePosixPath(rawLine);
        if (norm) presentPaths.add(norm.toLowerCase());
      }
    }
  } catch {
    // fail-open when git is unavailable
  }
  return { defaultBranch: defaultRef, presentPaths };
}

function collectLiveRepoFilesForRename(
  repoRoot: string,
  gitListStdout?: string,
): string[] {
  const resolvedRoot = path.resolve(repoRoot);
  let realRoot: string;
  try {
    realRoot = fs.realpathSync(resolvedRoot);
  } catch {
    return [];
  }
  const seen = new Set<string>();
  const files: string[] = [];
  const tryAddRel = (rawRel: string): void => {
    if (files.length >= RENAME_SCAN_MAX_FILES) return;
    const rel = normalizePosixPath(rawRel);
    if (!rel || rel.startsWith("..") || path.posix.isAbsolute(rel) || isSensitiveFilePath(rel)) {
      return;
    }
    const key = rel.toLowerCase();
    if (seen.has(key)) return;
    try {
      const abs = path.join(resolvedRoot, rel);
      const stat = fs.statSync(abs);
      if (!stat.isFile() || stat.size > RENAME_SCAN_MAX_BYTES) return;
      const realAbs = fs.realpathSync(abs);
      const safeRel = normalizeRepoRelativePath(realRoot, realAbs);
      if (!safeRel || isSensitiveFilePath(safeRel)) return;
      seen.add(key);
      files.push(rel);
    } catch {
      // skip unreadable or missing file
    }
  };

  if (gitListStdout && gitListStdout.trim().length > 0) {
    for (const line of gitListStdout.split(/\r?\n/)) {
      if (files.length >= RENAME_SCAN_MAX_FILES) break;
      const trimmed = line.trim();
      if (trimmed) tryAddRel(trimmed);
    }
    return files;
  }

  const walk = (dir: string): void => {
    if (files.length >= RENAME_SCAN_MAX_FILES) return;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      if (files.length >= RENAME_SCAN_MAX_FILES) return;
      if (entry.isDirectory()) {
        if (RENAME_SCAN_SKIP_DIRS.has(entry.name)) continue;
        walk(path.join(dir, entry.name));
      } else if (entry.isFile()) {
        tryAddRel(path.relative(resolvedRoot, path.join(dir, entry.name)));
      }
    }
  };
  walk(resolvedRoot);
  return files;
}

/**
 * Heals orphaned repo citations strictly when a card's recorded anchor matches
 * verbatim in exactly one live non-sensitive repo file (0 LLM calls). Also
 * updates matching exact-file `paths:` entries (never glob patterns).
 */
export async function repairRenamedCitations(params: {
  db: SqliteDatabase;
  repoId: string;
  repoRoot: string;
  storeRoot?: string;
  globalDir: string;
  pi?: ExtensionAPI;
}): Promise<{
  repairedCards: Array<{ topicKey: string; renames: Array<{ from: string; to: string }> }>;
  skippedNoAnchor: number;
  skippedAmbiguous: number;
  skippedUnresolved: number;
}> {
  const storeRoot = params.storeRoot ?? params.repoRoot;
  const activeRepoCards = listEffectiveMemories(params.db, params.repoId, {
    includeMuted: false,
  }).filter((c) => c.scope === "repo" && c.citations.length > 0);
  const BARREL_BASENAME_RE = /^(?:index\.[^.]+|__init__\.py|mod\.rs)$/i;
  const orphanedEntries = activeRepoCards
    .map((card) => ({ card, check: verifyCitations(params.repoRoot, card.citations) }))
    .filter((e) => e.check.missingPaths.length > 0);
  if (orphanedEntries.length === 0) {
    return {
      repairedCards: [],
      skippedNoAnchor: 0,
      skippedAmbiguous: 0,
      skippedUnresolved: 0,
    };
  }

  let gitStdout: string | undefined;
  if (params.pi?.exec && fs.existsSync(path.join(params.repoRoot, ".git"))) {
    try {
      const res = await params.pi.exec(
        "git",
        ["-c", "core.quotepath=false", "ls-files", "-co", "--exclude-standard"],
        {
          cwd: params.repoRoot,
          timeout: 2000,
        },
      );
      if (res.code === 0 && res.stdout.trim().length > 0) {
        gitStdout = res.stdout;
      }
    } catch {
      // fall back to bounded fs walk
    }
  }
  const liveFiles = collectLiveRepoFilesForRename(params.repoRoot, gitStdout);
  const fileCache = new Map<string, { text: string; sha256: string } | null>();
  const readLive = (relPath: string): { text: string; sha256: string } | null => {
    if (fileCache.has(relPath)) return fileCache.get(relPath) ?? null;
    try {
      const buf = fs.readFileSync(path.join(params.repoRoot, relPath));
      if (buf.length > RENAME_SCAN_MAX_BYTES) {
        fileCache.set(relPath, null);
        return null;
      }
      const entry = {
        text: buf.toString("utf8"),
        sha256: crypto.createHash("sha256").update(buf).digest("hex"),
      };
      fileCache.set(relPath, entry);
      return entry;
    } catch {
      fileCache.set(relPath, null);
      return null;
    }
  };
  const findMatches = (candidates: readonly string[], anchor: string): string[] => {
    const hits: string[] = [];
    for (const rel of candidates) {
      const live = readLive(rel);
      if (live && anchorMatchesLiveText(live.text, anchor)) {
        hits.push(rel);
        if (hits.length >= 2) break;
      }
    }
    return hits;
  };

  const repairedCards: Array<{ topicKey: string; renames: Array<{ from: string; to: string }> }> = [];
  let skippedNoAnchor = 0;
  let skippedAmbiguous = 0;
  let skippedUnresolved = 0;

  for (const { card, check } of orphanedEntries) {
    if (!fs.existsSync(card.md_abs_path)) continue;
    const missingSet = new Set(check.missingPaths.map((p) => normalizePosixPath(p).toLowerCase()));
    const renames: Array<{ from: string; to: string }> = [];
    const exactPathMap = new Map<string, string>();
    const updatedCitations: MemoryCitation[] = [];

    for (const cit of card.citations) {
      const normFrom = normalizePosixPath(cit.path);
      if (!missingSet.has(normFrom.toLowerCase())) {
        updatedCitations.push(cit);
        continue;
      }
      const anchor = cit.anchor?.trim() ?? "";
      if (!anchor) {
        skippedNoAnchor += 1;
        updatedCitations.push(cit);
        continue;
      }
      const fromBase = path.posix.basename(normFrom).toLowerCase();
      const allowSameBaseTieBreak =
        !BARREL_BASENAME_RE.test(fromBase) &&
        !HUB_MANIFEST_BASENAMES.has(fromBase);
      const sameBase = allowSameBaseTieBreak
        ? liveFiles.filter((f) => path.posix.basename(f).toLowerCase() === fromBase)
        : [];
      let hits = sameBase.length > 0 ? findMatches(sameBase, anchor) : [];
      if (hits.length !== 1) {
        hits = findMatches(liveFiles, anchor);
      }
      if (hits.length === 1) {
        const targetRel = hits[0]!;
        const live = readLive(targetRel)!;
        renames.push({ from: normFrom, to: targetRel });
        exactPathMap.set(normFrom.toLowerCase(), targetRel);
        updatedCitations.push({ path: targetRel, sha256: live.sha256, anchor });
      } else if (hits.length >= 2) {
        skippedAmbiguous += 1;
        updatedCitations.push(cit);
      } else {
        skippedUnresolved += 1;
        updatedCitations.push(cit);
      }
    }

    if (renames.length === 0) continue;
    try {
      const rawMd = fs.readFileSync(card.md_abs_path, "utf8");
      const parsed = parseMemoryMarkdown(rawMd, {
        scope: card.scope,
        fallbackTopicKey: card.topic_key,
      });
      const dedupedCitations: MemoryCitation[] = [];
      const seenCitIdx = new Map<string, number>();
      for (const cit of updatedCitations) {
        const key = normalizePosixPath(cit.path).toLowerCase();
        const existingIdx = seenCitIdx.get(key);
        if (existingIdx === undefined) {
          seenCitIdx.set(key, dedupedCitations.length);
          dedupedCitations.push(cit);
        } else {
          const prev = dedupedCitations[existingIdx]!;
          if (!prev.anchor?.trim() && cit.anchor?.trim()) {
            dedupedCitations[existingIdx] = cit;
          }
        }
      }
      parsed.citations = dedupedCitations;
      if (parsed.paths && parsed.paths.length > 0) {
        parsed.paths = normalizePathGlobs(
          parsed.paths.map((g) => {
            if (/[*?[\]{}]/.test(g)) return g;
            const norm = normalizePosixPath(g).toLowerCase();
            return exactPathMap.get(norm) ?? g;
          }),
        );
      }
      writeFileAtomicSync(card.md_abs_path, serializeMemoryMarkdown(parsed));
      repairedCards.push({ topicKey: card.topic_key, renames });
    } catch {
      // leave unreadable card untouched
    }
  }

  if (repairedCards.length > 0) {
    syncMarkdownDirsToSqlite(params.db, {
      repoId: params.repoId,
      repoRoot: storeRoot,
      globalDir: params.globalDir,
      force: true,
    });
  }

  return { repairedCards, skippedNoAnchor, skippedAmbiguous, skippedUnresolved };
}

/**
 * Mutes (`auto_inject: false` in SQLite and canonical `.md`) active repo cards
 * whose cited files no longer exist on disk. Never deletes `.md` files.
 */
export function pruneOrphanedCards(params: {
  db: SqliteDatabase;
  repoId: string;
  repoRoot: string;
  storeRoot?: string;
  globalDir?: string;
  protectedPaths?: ReadonlySet<string>;
}): {
  prunedCards: Array<{ topicKey: string; missingPaths: string[] }>;
  skippedOnDefaultBranch: Array<{ topicKey: string; missingPaths: string[] }>;
} {
  const cards = listEffectiveMemories(params.db, params.repoId, {
    includeMuted: false,
  });
  const prunedCards: Array<{ topicKey: string; missingPaths: string[] }> = [];
  const skippedOnDefaultBranch: Array<{ topicKey: string; missingPaths: string[] }> = [];
  for (const card of cards) {
    if (card.scope !== "repo" || card.citations.length === 0) continue;
    const check = verifyCitations(params.repoRoot, card.citations);
    if (check.status !== "orphaned_path") continue;
    if (
      params.protectedPaths &&
      params.protectedPaths.size > 0 &&
      check.missingPaths.some((p) =>
        params.protectedPaths!.has(normalizePosixPath(p).toLowerCase()),
      )
    ) {
      skippedOnDefaultBranch.push({
        topicKey: card.topic_key,
        missingPaths: check.missingPaths,
      });
      continue;
    }
    setMemoryAutoInject(params.db, {
      repoId: params.repoId,
      id: card.id,
      autoInject: false,
    });
    prunedCards.push({
      topicKey: card.topic_key,
      missingPaths: check.missingPaths,
    });
  }
  return { prunedCards, skippedOnDefaultBranch };
}

async function pruneOrphanedCardsWithBranchGuard(params: {
  pi?: ExtensionAPI;
  db: SqliteDatabase;
  repoId: string;
  repoRoot: string;
  storeRoot?: string;
  globalDir?: string;
  force?: boolean;
}): Promise<{
  prunedCards: Array<{ topicKey: string; missingPaths: string[] }>;
  skippedOnDefaultBranch: Array<{ topicKey: string; missingPaths: string[] }>;
  defaultBranch?: string;
}> {
  let protectedPaths: ReadonlySet<string> | undefined;
  let defaultBranch: string | undefined;
  if (!params.force) {
    const missingAll: string[] = [];
    for (const card of listEffectiveMemories(params.db, params.repoId, { includeMuted: false })) {
      if (card.scope !== "repo" || card.citations.length === 0) continue;
      const check = verifyCitations(params.repoRoot, card.citations);
      if (check.status === "orphaned_path") {
        missingAll.push(...check.missingPaths);
      }
    }
    if (missingAll.length > 0) {
      const branchCheck = await findMissingPathsOnDefaultBranch({
        pi: params.pi,
        repoRoot: params.repoRoot,
        missingPaths: missingAll,
      });
      defaultBranch = branchCheck.defaultBranch;
      protectedPaths = branchCheck.presentPaths;
    }
  }
  const pruneRes = pruneOrphanedCards({
    db: params.db,
    repoId: params.repoId,
    repoRoot: params.repoRoot,
    storeRoot: params.storeRoot,
    globalDir: params.globalDir,
    protectedPaths,
  });
  return { ...pruneRes, defaultBranch };
}

/**
 * Retires the lower-utility card in each confirmed same-scope duplicate pair
 * by recording `supersedes: <retired>` on the keeper's `.md` file and muting
 * `auto_inject: false` on the retired card. Skips cross-scope pairs safely.
 */
export function retireDuplicatePairs(params: {
  db: SqliteDatabase;
  repoId: string;
  repoRoot: string;
  storeRoot?: string;
  globalDir?: string;
  duplicates: readonly ConflictPairResult[];
}): {
  retiredPairs: Array<{ kept: string; retired: string; scope: MemoryScope }>;
  skippedCrossScope: number;
} {
  const activeCards = listEffectiveMemories(params.db, params.repoId, {
    includeMuted: false,
  });
  const cardByScopeAndKey = new Map<string, SavedMemoryRecord>();
  for (const card of activeCards) {
    cardByScopeAndKey.set(`${card.scope}:${card.topic_key}`, card);
  }

  const retiredIds = new Set<number>();
  const retiredPairs: Array<{
    kept: string;
    retired: string;
    scope: MemoryScope;
  }> = [];
  let skippedCrossScope = 0;

  for (const dup of params.duplicates) {
    if (dup.pair.a.scope !== dup.pair.b.scope) {
      skippedCrossScope += 1;
      continue;
    }
    const cardA = cardByScopeAndKey.get(
      `${dup.pair.a.scope}:${dup.pair.a.topic_key}`,
    );
    const cardB = cardByScopeAndKey.get(
      `${dup.pair.b.scope}:${dup.pair.b.topic_key}`,
    );
    if (!cardA || !cardB) continue;
    if (cardA.id === cardB.id) continue;
    if (retiredIds.has(cardA.id) || retiredIds.has(cardB.id)) continue;

    // Pick keeper: higher used_count -> newer updated_at -> lexicographically larger topic_key
    let keeper = cardA;
    let retired = cardB;
    if (
      cardB.used_count > cardA.used_count ||
      (cardB.used_count === cardA.used_count &&
        cardB.updated_at > cardA.updated_at) ||
      (cardB.used_count === cardA.used_count &&
        cardB.updated_at === cardA.updated_at &&
        cardB.topic_key.localeCompare(cardA.topic_key) > 0)
    ) {
      keeper = cardB;
      retired = cardA;
    }

    if (!fs.existsSync(keeper.md_abs_path)) continue;
    try {
      const rawKeeper = fs.readFileSync(keeper.md_abs_path, "utf8");
      const parsedKeeper = parseMemoryMarkdown(rawKeeper, {
        scope: keeper.scope,
        fallbackTopicKey: keeper.topic_key,
      });
      saveMemory(params.db, {
        repoId: params.repoId,
        repoRoot: params.storeRoot ?? params.repoRoot,
        globalDir: params.globalDir,
        scope: keeper.scope,
        topicKey: parsedKeeper.topic_key,
        kind: parsedKeeper.kind,
        title: parsedKeeper.title,
        content: parsedKeeper.content,
        details: parsedKeeper.details,
        symbols: parsedKeeper.symbols,
        links: parsedKeeper.links,
        supersedes: retired.topic_key,
        citations: parsedKeeper.citations,
        paths: parsedKeeper.paths,
        autoInject: parsedKeeper.auto_inject,
      });
      retiredIds.add(retired.id);
      retiredPairs.push({
        kept: keeper.topic_key,
        retired: retired.topic_key,
        scope: keeper.scope,
      });
    } catch {
      // leave unreadable keeper untouched
    }
  }

  return { retiredPairs, skippedCrossScope };
}

export async function runMemoryDoctor(params: {
  pi: ExtensionAPI;
  ctx: ExtensionContext;
  db: SqliteDatabase;
  repoId: string;
  repoRoot: string;
  storeRoot?: string;
  globalDir: string;
  config: MemrecConfig;
  calibration: CalibrationRecord | null;
  effectiveMode: MemrecEffectiveMode;
  classifierModel: ClassifierModel<ClassifierApi> | null;
  refresh?: boolean;
  repairRenames?: boolean;
  pruneOrphans?: boolean;
  force?: boolean;
  retireDuplicates?: boolean;
  nowMs?: number;
}): Promise<MemoryDoctorReport> {
  const storeRoot = params.storeRoot ?? params.repoRoot;
  const nowMs = params.nowMs ?? Date.now();
  const syncRes = syncMarkdownDirsToSqlite(params.db, {
    repoId: params.repoId,
    repoRoot: storeRoot,
    globalDir: params.globalDir,
  });

  let refreshedCards: Array<{ topicKey: string; paths: string[] }> | undefined;
  if (params.refresh) {
    const refreshRes = refreshAnchorVerifiedDigests({
      db: params.db,
      repoId: params.repoId,
      repoRoot: params.repoRoot,
      storeRoot,
      globalDir: params.globalDir,
    });
    refreshedCards = refreshRes.refreshedCards;
  }

  let repairedRenames: Array<{ topicKey: string; renames: Array<{ from: string; to: string }> }> | undefined;
  if (params.repairRenames) {
    const renameRes = await repairRenamedCitations({
      db: params.db,
      repoId: params.repoId,
      repoRoot: params.repoRoot,
      storeRoot,
      globalDir: params.globalDir,
      pi: params.pi,
    });
    repairedRenames = renameRes.repairedCards;
  }

  let prunedOrphans: Array<{ topicKey: string; missingPaths: string[] }> | undefined;
  let skippedOrphansOnDefaultBranch: Array<{ topicKey: string; missingPaths: string[] }> | undefined;
  let defaultBranchName: string | undefined;
  if (params.pruneOrphans) {
    const pruneRes = await pruneOrphanedCardsWithBranchGuard({
      pi: params.pi,
      db: params.db,
      repoId: params.repoId,
      repoRoot: params.repoRoot,
      storeRoot,
      globalDir: params.globalDir,
      force: params.force,
    });
    prunedOrphans = pruneRes.prunedCards;
    defaultBranchName = pruneRes.defaultBranch;
    if (pruneRes.skippedOnDefaultBranch.length > 0) {
      skippedOrphansOnDefaultBranch = pruneRes.skippedOnDefaultBranch;
    }
  }

  let cards = listEffectiveMemories(params.db, params.repoId, {
    includeMuted: true,
  });

  const candidatePairs = findDoctorConflictCandidates(cards, MAX_CONFLICT_PAIRS);
  let contradictions: ConflictPairResult[] = [];
  let duplicates: ConflictPairResult[] = [];
  let conflictCheckSkippedReason: string | undefined;

  if (params.effectiveMode === "lexical") {
    conflictCheckSkippedReason = "skipped in LEXICAL 0-RPC mode (0 LLM calls)";
  } else if (
    (params.refresh || params.repairRenames || params.pruneOrphans) &&
    !params.retireDuplicates
  ) {
    conflictCheckSkippedReason = params.refresh
      ? "skipped during --refresh (0 LLM calls)"
      : params.repairRenames
        ? "skipped during --repair-renames (0 LLM calls)"
        : "skipped during --prune-orphans (0 LLM calls)";
  } else if (candidatePairs.length > 0) {
    if (params.classifierModel && params.ctx.modelRegistry) {
      const conflictRes = await classifyPairwiseConflicts({
        classifier: params.ctx.modelRegistry,
        model: params.classifierModel,
        pairs: candidatePairs,
        timeoutMs: params.config.classifier.conflictTimeoutMs,
        parentSignal: params.ctx.signal,
        temperature: params.config.classifier.temperature,
        sessionId: params.ctx.sessionManager?.getSessionId?.(),
      });
      if (conflictRes.usage && params.config.classifier.appendSessionUsage) {
        params.pi.appendUsage({
          kind: "memrec-doctor-conflict",
          provider: params.classifierModel.provider,
          model: params.classifierModel.id,
          usage: conflictRes.usage,
          note: `${candidatePairs.length} pairs`,
        });
      }
      if (conflictRes.ok) {
        contradictions = conflictRes.flaggedContradictions;
        duplicates = conflictRes.flaggedDuplicates;
      } else {
        conflictCheckSkippedReason = conflictRes.errorMessage ?? "classifier error";
      }
    } else {
      conflictCheckSkippedReason = "no classifier model configured";
    }
  }

  let retiredDuplicates:
    | Array<{ kept: string; retired: string; scope: MemoryScope }>
    | undefined;
  if (params.retireDuplicates) {
    const retireRes = retireDuplicatePairs({
      db: params.db,
      repoId: params.repoId,
      repoRoot: params.repoRoot,
      storeRoot,
      globalDir: params.globalDir,
      duplicates,
    });
    retiredDuplicates = retireRes.retiredPairs;
    if (retiredDuplicates.length > 0) {
      cards = listEffectiveMemories(params.db, params.repoId, {
        includeMuted: true,
      });
    }
  }

  const orphanedCards: Array<{ topicKey: string; missingPaths: string[] }> = [];
  const driftedCards: Array<{ topicKey: string; driftedPaths: string[] }> = [];
  const mutedCards: Array<{ topicKey: string; ignoredStreak: number }> = [];
  const graduationCandidates: Array<{ topicKey: string; usedCount: number }> = [];
  const unanchoredRepoCards: Array<{ topicKey: string; kind: MemoryKind }> = [];
  const staleUnusedCards: Array<{
    topicKey: string;
    scope: MemoryScope;
    ageDays: number;
  }> = [];

  for (const card of cards) {
    if (card.citations.length > 0) {
      const check = verifyCitations(params.repoRoot, card.citations);
      if (check.status === "orphaned_path") {
        if (card.auto_inject === 1) {
          orphanedCards.push({
            topicKey: card.topic_key,
            missingPaths: check.missingPaths,
          });
        }
      } else if (check.status === "drifted_anchor") {
        driftedCards.push({
          topicKey: card.topic_key,
          driftedPaths: [
            ...check.driftedPaths,
            ...check.missingPaths.map((p) => `${p} (missing)`),
          ],
        });
      }
    }

    if (
      card.auto_inject === 0 ||
      card.ignored_streak >= params.config.hygiene.autoMuteIgnoredStreak
    ) {
      mutedCards.push({
        topicKey: card.topic_key,
        ignoredStreak: card.ignored_streak,
      });
    }

    if (
      card.used_count >= SKILL_PROMOTE_MIN_USED_COUNT &&
      card.auto_inject === 1 &&
      (card.paths?.length ?? 0) === 0
    ) {
      graduationCandidates.push({
        topicKey: card.topic_key,
        usedCount: card.used_count,
      });
    }

    if (
      card.auto_inject === 1 &&
      card.scope === "repo" &&
      card.citations.length === 0 &&
      (card.paths?.length ?? 0) === 0 &&
      card.symbols.length === 0
    ) {
      unanchoredRepoCards.push({
        topicKey: card.topic_key,
        kind: card.kind,
      });
    }

    const ageMs = nowMs - card.updated_at;
    if (
      card.auto_inject === 1 &&
      card.used_count === 0 &&
      card.updated_at > 0 &&
      ageMs > STALE_UNUSED_AGE_MS
    ) {
      staleUnusedCards.push({
        topicKey: card.topic_key,
        scope: card.scope,
        ageDays: Math.floor(ageMs / DAY_MS),
      });
    }
  }

  let calibrationHealthy = params.effectiveMode === "lexical";
  let calibrationStatus =
    params.effectiveMode === "lexical"
      ? params.config.mode === "enforce"
        ? "not required (AUTO-LEXICAL 0-RPC; no classifier configured)"
        : "not required (LEXICAL 0-RPC mode)"
      : "uncalibrated (OBSERVE mode)";
  if (params.calibration && params.classifierModel) {
    const check = validateActiveCalibration({
      calibration: params.calibration,
      model: params.classifierModel,
      explicitTemperature: params.config.classifier.temperature,
      alpha: params.config.alpha,
      minAuroc: params.config.minAuroc,
    });
    calibrationHealthy = params.effectiveMode === "lexical" || check.ok;
    calibrationStatus =
      params.effectiveMode === "lexical"
        ? `not required (LEXICAL 0-RPC mode; calibration ${check.ok ? "healthy" : "inactive"})`
        : check.ok
          ? `healthy (${params.effectiveMode.toUpperCase()}; AUROC=${params.calibration.auroc.toFixed(3)}, riskBound=${params.calibration.conformalTurnRiskBound.toFixed(4)}, schemaHash=${PROMPT_SCHEMA_HASH.slice(0, 12)})`
          : `${check.reason ?? "gate failed"} -> OBSERVE`;
  } else if (params.calibration && params.effectiveMode !== "lexical") {
    calibrationStatus = `calibration present (schemaHash=${params.calibration.promptSchemaHash.slice(0, 12)}) but no active classifier model`;
  }

  return {
    syncedUpserted: syncRes.upserted,
    syncedDeleted: syncRes.deleted,
    syncErrors: syncRes.errors,
    totalCards: cards.length,
    activeCards: cards.filter((c) => c.auto_inject === 1).length,
    ...(refreshedCards !== undefined ? { refreshedCards } : {}),
    ...(repairedRenames !== undefined ? { repairedRenames } : {}),
    ...(prunedOrphans !== undefined ? { prunedOrphans } : {}),
    ...(skippedOrphansOnDefaultBranch !== undefined
      ? { skippedOrphansOnDefaultBranch, ...(defaultBranchName ? { defaultBranchName } : {}) }
      : {}),
    ...(retiredDuplicates !== undefined ? { retiredDuplicates } : {}),
    orphanedCards,
    driftedCards,
    candidateConflictPairs: candidatePairs.length,
    contradictions,
    duplicates,
    conflictCheckSkippedReason,
    calibrationHealthy,
    calibrationStatus,
    mutedCards,
    graduationCandidates,
    unanchoredRepoCards,
    staleUnusedCards,
    pendingLessonsCount: countPendingLessons(storeRoot),
  };
}

export function formatDoctorReport(report: MemoryDoctorReport): string {
  const lines: string[] = [
    `memrec doctor summary (${report.activeCards} active / ${report.totalCards} total cards; sync +${report.syncedUpserted}/-${report.syncedDeleted})`,
    `Calibration: ${report.calibrationStatus}`,
  ];

  if (report.refreshedCards !== undefined) {
    if (report.refreshedCards.length > 0) {
      lines.push(
        `Refreshed anchor-verified digests (${report.refreshedCards.length}): ${report.refreshedCards.map((c) => `${c.topicKey} [${c.paths.join(", ")}]`).join("; ")}`,
      );
    } else {
      lines.push("Refreshed anchor-verified digests: 0");
    }
  }

  if (report.repairedRenames !== undefined) {
    if (report.repairedRenames.length > 0) {
      lines.push(
        `Repaired renamed citations (${report.repairedRenames.length}): ${report.repairedRenames.map((c) => `${c.topicKey} [${c.renames.map((r) => `${r.from}->${r.to}`).join(", ")}]`).join("; ")}`,
      );
    } else {
      lines.push("Repaired renamed citations: 0");
    }
  }

  if (report.prunedOrphans !== undefined) {
    if (report.prunedOrphans.length > 0) {
      lines.push(
        `Pruned orphaned cards (${report.prunedOrphans.length}; muted auto_inject=false, .md kept): ${report.prunedOrphans.map((c) => `${c.topicKey} [${c.missingPaths.join(", ")}]`).join("; ")}`,
      );
    } else {
      lines.push("Pruned orphaned cards: 0");
    }
  }

  if (report.skippedOrphansOnDefaultBranch && report.skippedOrphansOnDefaultBranch.length > 0) {
    const branchLabel = report.defaultBranchName ?? "default branch";
    lines.push(
      `Skipped ${report.skippedOrphansOnDefaultBranch.length} orphaned card(s) still present on "${branchLabel}" (pass --force to mute): ${report.skippedOrphansOnDefaultBranch.map((c) => `${c.topicKey} [${c.missingPaths.join(", ")}]`).join("; ")}`,
    );
  }

  if (report.retiredDuplicates !== undefined) {
    if (report.retiredDuplicates.length > 0) {
      lines.push(
        `Retired duplicate pairs (${report.retiredDuplicates.length}; linked supersedes + muted older): ${report.retiredDuplicates.map((r) => `${r.kept} supersedes ${r.retired} (${r.scope})`).join("; ")}`,
      );
    } else {
      lines.push("Retired duplicate pairs: 0");
    }
  }

  if (report.orphanedCards.length > 0) {
    lines.push(
      `Orphaned citations (${report.orphanedCards.length}): ${report.orphanedCards.map((c) => `${c.topicKey} [${c.missingPaths.join(", ")}]`).join("; ")}`,
    );
  } else {
    lines.push("Orphaned citations: 0");
  }

  if (report.driftedCards.length > 0) {
    lines.push(
      `Drifted citations (${report.driftedCards.length}): ${report.driftedCards.map((c) => `${c.topicKey} [${c.driftedPaths.join(", ")}]`).join("; ")}`,
    );
  } else {
    lines.push("Drifted citations: 0");
  }

  if (report.conflictCheckSkippedReason) {
    lines.push(
      `Conflict audit: skipped (${report.conflictCheckSkippedReason}; ${report.candidateConflictPairs} candidate pairs)`,
    );
  } else if (report.contradictions.length > 0 || report.duplicates.length > 0) {
    if (report.contradictions.length > 0) {
      lines.push(
        `Contradictions (${report.contradictions.length}): ${report.contradictions.map((c) => `${c.pair.a.topic_key} <-> ${c.pair.b.topic_key} (p=${c.contradictsProbability.toFixed(2)})`).join("; ")}`,
      );
    }
    if (report.duplicates.length > 0) {
      lines.push(
        `Duplicates (${report.duplicates.length}): ${report.duplicates.map((d) => `${d.pair.a.topic_key} ~= ${d.pair.b.topic_key} (p=${d.duplicatesProbability.toFixed(2)})`).join("; ")}`,
      );
    }
  } else {
    lines.push(
      `Conflict audit: 0 contradictions, 0 duplicates (${report.candidateConflictPairs} candidate pairs checked)`,
    );
  }

  if (report.mutedCards.length > 0) {
    lines.push(
      `Muted cards (${report.mutedCards.length}): ${report.mutedCards.map((m) => `${m.topicKey} (streak=${m.ignoredStreak})`).join(", ")}`,
    );
  }

  if (report.graduationCandidates.length > 0) {
    lines.push(
      `Graduation candidates (used_count >= ${SKILL_PROMOTE_MIN_USED_COUNT}; encode mechanical constraints in a test/linter + /memrec forget, or run /memrec promote <topicKey> for procedural workflows): ${report.graduationCandidates.map((g) => `${g.topicKey} (${g.usedCount}x)`).join(", ")}`,
    );
  }

  const unanchoredRepoCards = report.unanchoredRepoCards ?? [];
  if (unanchoredRepoCards.length > 0) {
    lines.push(
      `Unanchored repo cards (${unanchoredRepoCards.length}; attach paths: / citeFiles / symbols or /memrec forget if derivable from repo code): ${unanchoredRepoCards.map((c) => `${c.topicKey} (${c.kind})`).join(", ")}`,
    );
  }

  const staleUnusedCards = report.staleUnusedCards ?? [];
  if (staleUnusedCards.length > 0) {
    lines.push(
      `Stale unused cards (${staleUnusedCards.length}; review for model-upgrade hygiene or /memrec forget): ${staleUnusedCards.map((c) => `${c.topicKey} (${c.scope}, ${c.ageDays}d, 0 uses)`).join(", ")}`,
    );
  }

  if (report.pendingLessonsCount > 0) {
    lines.push(
      `Pending lessons: ${report.pendingLessonsCount} awaiting /memrec review`,
    );
  }

  if (report.syncErrors.length > 0) {
    lines.push(
      `Sync errors (${report.syncErrors.length}): ${report.syncErrors.map((e) => `${path.basename(e.file)}: ${e.reason}`).join("; ")}`,
    );
  }

  return lines.join("\n");
}

interface PromoteMemoryResult {
  ok: boolean;
  reason?: string;
  topicKey?: string;
  skillSlug?: string;
  skillPath?: string;
  skillRelPath?: string;
}

const SKILL_DESCRIPTION_MAX_CHARS = 160;
const SKILL_DESCRIPTION_MAX_TRIGGERS = 2;

function buildCompactSkillDescription(params: {
  safeTitle: string;
  skillSlug: string;
  paths?: readonly string[];
  citations: ReadonlyArray<{ path: string }>;
  symbols: readonly string[];
}): string {
  const baseTitle = params.safeTitle || params.skillSlug;
  const triggers: string[] = [];
  const seen = new Set<string>();
  const addTrigger = (raw: string, isPathGlob = false): void => {
    if (triggers.length >= SKILL_DESCRIPTION_MAX_TRIGGERS) return;
    const cleaned = redactSafeText(raw, 60).replace(/\s+/g, " ").trim();
    if (!cleaned || cleaned.includes("[REDACTED")) return;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) return;
    seen.add(key);
    if (isPathGlob) {
      const globBase = path.posix.basename(cleaned.replace(/\\/g, "/"));
      if (globBase && !/[*?[\]{}]/.test(globBase)) {
        seen.add(globBase.toLowerCase());
      }
    }
    triggers.push(cleaned);
  };

  for (const glob of params.paths ?? []) {
    if (isSensitiveFilePath(glob)) continue;
    addTrigger(glob, true);
  }
  for (const citation of params.citations) {
    if (isSensitiveFilePath(citation.path)) continue;
    const base = path.posix.basename(citation.path.replace(/\\/g, "/"));
    if (base && base !== "." && base !== "/") {
      addTrigger(base);
    }
  }
  for (const sym of params.symbols) {
    addTrigger(sym);
  }

  let candidate = baseTitle;
  for (let count = triggers.length; count >= 1; count -= 1) {
    const withTriggers = `${baseTitle} (applies to ${triggers.slice(0, count).join(", ")})`;
    if (withTriggers.length <= SKILL_DESCRIPTION_MAX_CHARS) {
      candidate = withTriggers;
      break;
    }
  }

  const compact = redactSafeText(candidate, SKILL_DESCRIPTION_MAX_CHARS)
    .replace(/\s+/g, " ")
    .trim();

  return compact || params.skillSlug;
}

/**
 * Graduates a memory card to a native Pi Skill at
 * `<storeRoot ?? repoRoot>/.pi/skills/<slug>/SKILL.md` and mutes
 * `auto_inject = 0` on the source card (both SQLite and canonical `.md`).
 */
export function promoteMemoryToSkill(params: {
  db: SqliteDatabase;
  repoId: string;
  repoRoot: string;
  storeRoot?: string;
  topicKey: string;
  scope?: MemoryScope;
  force?: boolean;
}): PromoteMemoryResult {
  const detail = readMemoryDetails(params.db, {
    repoId: params.repoId,
    topicKey: params.topicKey.trim(),
    scope: params.scope,
  });
  if (!detail) {
    return {
      ok: false,
      reason: `Memory "${params.topicKey}" not found`,
    };
  }

  const { card, details } = detail;
  if (!params.force && card.used_count < SKILL_PROMOTE_MIN_USED_COUNT) {
    return {
      ok: false,
      reason: `Memory "${card.topic_key}" has used_count=${card.used_count} (< ${SKILL_PROMOTE_MIN_USED_COUNT}); prove utility across >= ${SKILL_PROMOTE_MIN_USED_COUNT} distinct sessions or pass --force.`,
    };
  }

  const skillSlug = topicKeyToSkillSlug(card.topic_key);
  const skillRelPath = `.pi/skills/${skillSlug}/SKILL.md`;
  const targetRoot = params.storeRoot ?? params.repoRoot;
  const skillPath = path.join(targetRoot, ".pi", "skills", skillSlug, "SKILL.md");

  if (!params.force && fs.existsSync(skillPath)) {
    try {
      const existing = fs.readFileSync(skillPath, "utf8");
      const m = existing.match(/^promoted_from_topic_key:\s*(.+)$/m);
      let existingOrigin = "";
      if (m) {
        const rawVal = m[1]!.trim();
        try {
          const parsed = JSON.parse(rawVal) as unknown;
          existingOrigin = typeof parsed === "string" ? parsed : rawVal;
        } catch {
          existingOrigin = rawVal.replace(/^['"]|['"]$/g, "");
        }
      }
      if (existingOrigin.toLowerCase() !== card.topic_key.toLowerCase()) {
        return {
          ok: false,
          reason: `Refusing to overwrite existing skill at ${skillRelPath} (not promoted from "${card.topic_key}"); pass --force to overwrite.`,
        };
      }
    } catch {
      return {
        ok: false,
        reason: `Refusing to overwrite unreadable existing skill at ${skillRelPath}; pass --force to overwrite.`,
      };
    }
  }

  const safeTitle = redactSafeText(card.title, 200).replace(/\s+/g, " ").trim();
  const safeDesc = buildCompactSkillDescription({
    safeTitle,
    skillSlug,
    paths: card.paths,
    citations: card.citations,
    symbols: card.symbols,
  });
  const safeL1 = redactSafeText(card.content, 0);
  const safeL2 = details ? redactSafeText(details, 0) : "";
  const safeSymbols = card.symbols
    .map((s) => redactSafeText(s, 120).replace(/[`\r\n]+/g, " ").trim())
    .filter((s) => s.length > 0 && !s.includes("[REDACTED"));
  const safeCitedPaths = card.citations
    .map((c) => c.path.trim())
    .filter((p) => p.length > 0 && !isSensitiveFilePath(p))
    .map((p) => redactSafeText(p, 240).replace(/[`\r\n]+/g, "").trim())
    .filter((p) => p.length > 0 && !p.includes("[REDACTED"));

  const mdLines: string[] = [
    "---",
    `name: ${skillSlug}`,
    `description: ${JSON.stringify(safeDesc)}`,
    `promoted_from_topic_key: ${JSON.stringify(card.topic_key)}`,
    "---",
    "",
    `# ${safeTitle || card.topic_key}`,
    "",
    safeL1,
  ];

  if (safeSymbols.length > 0) {
    mdLines.push("", `**Key symbols:** ${safeSymbols.map((s) => `\`${s}\``).join(", ")}`);
  }
  if (safeCitedPaths.length > 0) {
    mdLines.push(
      "",
      `**Cited files:** ${safeCitedPaths.map((p) => `\`${p}\``).join(", ")}`,
    );
  }
  if (safeL2) {
    mdLines.push("", "## Details", "", safeL2);
  }
  mdLines.push("");

  writeFileAtomicSync(skillPath, mdLines.join("\n"));

  setMemoryAutoInject(params.db, {
    repoId: params.repoId,
    id: card.id,
    autoInject: false,
  });

  return {
    ok: true,
    topicKey: card.topic_key,
    skillSlug,
    skillPath,
    skillRelPath,
  };
}

function findGoldenTurnsPath(repoRoot: string, storeRoot: string = repoRoot): string | null {
  const candidates = [
    path.join(repoRoot, "eval", "golden-turns.json"),
    ...(storeRoot !== repoRoot ? [path.join(storeRoot, "eval", "golden-turns.json")] : []),
    path.resolve(MODULE_DIR, "..", "eval", "golden-turns.json"),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return null;
}

async function runInSessionCalibration(params: {
  pi: ExtensionAPI;
  ctx: ExtensionCommandContext;
  bridge: LifecycleToolsBridge;
}): Promise<string> {
  const snap = params.bridge.getSnapshot();
  const model = params.bridge.resolveClassifierModel(params.ctx);
  if (!model || !params.ctx.modelRegistry) {
    return "Calibration requires an active classifier model in models.json (or run `node scripts/calibrate.ts`).";
  }

  const storeRoot = snap.storeRoot ?? snap.repoRoot;
  const goldenPath = findGoldenTurnsPath(snap.repoRoot, storeRoot);
  if (!goldenPath) {
    return "Could not locate eval/golden-turns.json. Run `node scripts/calibrate.ts --golden <path>`.";
  }

  let turns: GoldenTurnSpec[];
  let stagingLessons: GoldenStagingLessonSpec[] = [];
  try {
    const rawGolden = fs.readFileSync(goldenPath, "utf8");
    turns = parseGoldenTurnsJson(rawGolden, goldenPath);
    stagingLessons = parseGoldenStagingLessonsJson(rawGolden);
  } catch (err) {
    return `Golden turns load failed (${goldenPath}): ${err instanceof Error ? err.message : String(err)}`;
  }

  const evalRes = await evaluateGoldenTurnsForCalibration({
    turns,
    stagingLessons,
    classifier: params.ctx.modelRegistry,
    model,
    alpha: snap.config.alpha,
    minAuroc: snap.config.minAuroc,
    timeoutMs: Math.max(snap.config.classifier.timeoutMs, 2000),
    temperature: snap.config.classifier.temperature,
    parentSignal: params.ctx.signal,
    abortOnFirstError: true,
    onTurnScored: (turn, res) => {
      if (res.usage && snap.config.classifier.appendSessionUsage) {
        params.pi.appendUsage({
          kind: "memrec-calibrate",
          provider: model.provider,
          model: model.id,
          usage: res.usage,
          note: turn.id,
        });
      }
    },
  });
  if (!evalRes.ok || !evalRes.record) {
    const first = evalRes.failedTurns[0];
    return `Calibration failed on turn ${first?.id ?? "unknown"}: ${first?.error ?? "classifier error"}`;
  }

  const record = evalRes.record;
  if (!evalRes.passedGate) {
    return `Calibration gate failed (${evalRes.gateCheck.reason ?? "invalid calibration"}; AUROC=${record.auroc.toFixed(3)} min=${snap.config.minAuroc}, riskBound=${record.conformalTurnRiskBound.toFixed(4)} alpha=${snap.config.alpha}); existing calibration preserved.`;
  }

  const targetRoot = fs.existsSync(path.join(snap.repoRoot, snap.config.calibrationFile))
    ? snap.repoRoot
    : storeRoot;
  let calPath: string;
  if (path.isAbsolute(snap.config.calibrationFile)) {
    calPath = snap.config.calibrationFile;
  } else {
    const safeCalRel = normalizeRepoRelativePath(targetRoot, snap.config.calibrationFile);
    if (
      !safeCalRel ||
      safeCalRel === ".git" ||
      safeCalRel.startsWith(".git/") ||
      isSensitiveFilePath(safeCalRel)
    ) {
      return `Refusing to write calibration to unsafe path "${snap.config.calibrationFile}".`;
    }
    calPath = path.join(targetRoot, safeCalRel);
  }
  writeFileAtomicSync(calPath, `${JSON.stringify(record, null, 2)}\n`);
  params.bridge.refreshCalibration(params.ctx, true);

  const afterSnap = params.bridge.getSnapshot();
  const stagingLine =
    typeof record.compactionThreshold === "number" &&
    typeof record.stagingAuroc === "number"
      ? `Staging threshold>=${record.compactionThreshold.toFixed(3)} (AUROC=${record.stagingAuroc.toFixed(3)}, FPR=${(record.stagingEmpiricalFpr ?? 0).toFixed(3)}, recall=${(record.stagingRecall ?? 0).toFixed(3)})`
      : null;
  return [
    `Calibrated ${turns.length} turns (${record.nPosTurns} pos / ${record.nNegTurns} neg) -> ${snap.config.calibrationFile}`,
    `AUROC=${record.auroc.toFixed(3)}, riskBound=${record.conformalTurnRiskBound.toFixed(4)} (alpha=${record.alpha}), gate>=${record.gateThreshold.toFixed(3)}, cand>=${record.candidateThreshold.toFixed(3)}`,
    ...(stagingLine ? [stagingLine] : []),
    `Effective mode: ${afterSnap.effectiveMode}`,
  ].join("\n");
}

function formatMemoryGetOutput(
  detail: NonNullable<ReturnType<typeof readMemoryDetails>>,
  repoRoot: string,
): string {
  const { card, details, linkedCards } = detail;
  const citationCheck = verifyCitations(repoRoot, card.citations);
  const lines: string[] = [];

  if (citationCheck.status === "drifted_anchor") {
    const affected = [
      ...citationCheck.driftedPaths,
      ...citationCheck.missingPaths.map((p) => `${p} (missing)`),
    ];
    lines.push(
      `${STALE_CITATION_PREFIX} Drifted paths: ${affected.join(", ")}`,
    );
  } else if (citationCheck.status === "orphaned_path") {
    lines.push(
      `[ORPHANED CITATION - FILE MISSING] Missing paths: ${citationCheck.missingPaths.join(", ")}`,
    );
  }

  lines.push(
    `[${card.scope}:${card.kind}] ${card.topic_key} — ${card.title}`,
    `Path: ${card.md_rel_display} | auto_inject=${card.auto_inject === 1} | used=${card.used_count}`,
    "",
    card.content,
  );

  if (card.symbols.length > 0) {
    lines.push("", `Symbols: ${card.symbols.join(", ")}`);
  }
  if (card.citations.length > 0) {
    lines.push(
      `Citations: ${card.citations.map((c) => (c.anchor ? `${c.path} (${c.anchor})` : c.path)).join(", ")}`,
    );
  }
  if (card.paths && card.paths.length > 0) {
    lines.push(`Paths: ${card.paths.join(", ")}`);
  }
  if (details) {
    lines.push("", "## Details", "", details);
  }
  if (linkedCards.length > 0) {
    lines.push("", "## Linked Memories (1-hop)");
    for (const neighbor of linkedCards) {
      lines.push(
        `- [${neighbor.scope}:${neighbor.kind}] ${neighbor.topic_key} — ${neighbor.content}${neighbor.has_details ? ` (details: ${neighbor.md_rel_display})` : ""}`,
      );
    }
  }

  return lines.join("\n");
}

function parseScope(value: unknown): MemoryScope | undefined {
  return value === "repo" || value === "global" ? value : undefined;
}

function parseKind(value: unknown): MemoryKind | undefined {
  return value === "constraint" || value === "root_cause" || value === "dead_end"
    ? value
    : undefined;
}

const MEMORY_SUBCOMMANDS = [
  "ui",
  "init",
  "doctor",
  "why",
  "review",
  "curate",
  "promote",
  "calibrate",
  "sync",
  "reindex",
  "status",
  "search",
  "mode",
  "forget",
] as const;

const MEMORY_SUBCOMMAND_DESCRIPTIONS: Record<
  (typeof MEMORY_SUBCOMMANDS)[number],
  string
> = {
  ui: "Open interactive memrec panel",
  init: "Scan runner scripts, .claude/rules & focused fix commits into Pending",
  doctor: "Audit drifted citations, dead weight & rule conflicts",
  why: "Explain recent recall/suppression decisions from trace log",
  review: "Inspect or triage pending lessons",
  curate: "Curate pending lessons with Pi",
  promote: "Graduate a proven card (>= 3 distinct sessions) into a Pi Skill",
  calibrate: "Run Turn-Level Conformal Risk Control calibration",
  sync: "Sync Markdown memory files to SQLite",
  reindex: "Rebuild SQLite index from Markdown files",
  status: "Show mode, calibration, and card counts",
  search: "Search memories with 3-way wRRF + PPR",
  mode: "Switch mode (enforce | lexical | observe | off)",
  forget: "Delete a memory card from disk & SQLite",
};

interface DecisionTraceLine {
  timestamp?: string;
  mode?: string;
  trigger?: string;
  toolName?: string;
  file?: string;
  deterministicPathMatch?: boolean;
  skippedTier0?: boolean;
  circuitBreakerOpen?: boolean;
  error?: string;
  stage1Count?: number;
  stage1TopicKeys?: string[];
  gateScore?: number;
  gatePassed?: boolean;
  scoresByTopicKey?: Record<string, number>;
  wouldInjectIds?: number[];
  injectedIds?: number[];
  suppressedOrphanedIds?: number[];
  driftedIds?: number[];
  disputedIds?: number[];
  latencyMs?: number;
  evidenceKind?: string | null;
  hasCandidate?: boolean;
  worthStagingProb?: number | null;
  threshold?: number | null;
  staged?: boolean;
  duplicate?: boolean;
}

/**
 * Formats the last `limit` (`1..20`, default `5`) records from
 * `.pi/memrec-decisions.jsonl` into a concise human-readable recall audit.
 */
export function explainRecentDecisions(params: {
  db: SqliteDatabase | null;
  repoId: string;
  repoRoot: string;
  calibration: CalibrationRecord | null;
  effectiveMode: MemrecEffectiveMode;
  limit?: number;
}): string {
  const count = Math.max(1, Math.min(20, Math.trunc(params.limit ?? 5)));
  const logPath = path.join(params.repoRoot, DECISIONS_LOG_REL_PATH);
  let recent: DecisionTraceLine[] = [];
  if (fs.existsSync(logPath)) {
    try {
      const rawLines = fs.readFileSync(logPath, "utf8").split(/\r?\n/);
      for (let i = rawLines.length - 1; i >= 0 && recent.length < count; i -= 1) {
        const trimmed = rawLines[i]!.trim();
        if (!trimmed) continue;
        try {
          const parsed = JSON.parse(trimmed) as DecisionTraceLine;
          if (parsed && typeof parsed === "object") {
            recent.push(parsed);
          }
        } catch {
          // skip malformed JSONL line
        }
      }
      recent.reverse();
    } catch {
      recent = [];
    }
  }
  if (recent.length === 0) {
    return "No recall decisions logged yet (.pi/memrec-decisions.jsonl is empty).";
  }
  const idToTopic = new Map<number, string>();
  if (params.db) {
    for (const card of listEffectiveMemories(params.db, params.repoId, { includeMuted: true })) {
      idToTopic.set(card.id, card.topic_key);
    }
  }
  const mapIds = (ids: readonly number[] | undefined): string =>
    (ids ?? []).map((id) => idToTopic.get(id) ?? `#${id}`).join(", ");

  const lines: string[] = [
    `memrec why — last ${recent.length} decision(s) | mode=${params.effectiveMode.toUpperCase()}`,
  ];
  for (let i = 0; i < recent.length; i += 1) {
    const e = recent[i]!;
    const idx = i + 1;
    const modeTag = (e.mode ?? "?").toUpperCase();
    const trigger = e.trigger ?? "turn0";
    if (trigger === "settle_stage") {
      const probPart =
        typeof e.worthStagingProb === "number"
          ? `p=${e.worthStagingProb.toFixed(3)}${typeof e.threshold === "number" ? ` vs thr=${e.threshold.toFixed(3)}` : ""}`
          : "0-RPC deterministic";
      lines.push(
        `${idx}. [settle_stage | ${modeTag}] kind=${e.evidenceKind ?? "none"} | ${probPart} -> staged=${e.staged ? "yes" : "no"}${e.duplicate ? " (duplicate)" : ""}`,
      );
      continue;
    }

    const metaParts = [trigger, modeTag];
    if (e.toolName) metaParts.push(e.toolName);
    if (e.file) metaParts.push(e.file);
    if (e.deterministicPathMatch) metaParts.push("paths: 0-RPC");
    if (typeof e.latencyMs === "number") metaParts.push(`${Math.round(e.latencyMs)}ms`);
    lines.push(`${idx}. [${metaParts.join(" | ")}]`);

    if (e.skippedTier0) {
      lines.push("   Skipped (Tier-0 trivial/empty prompt)");
      continue;
    }
    if (e.circuitBreakerOpen) {
      lines.push("   Skipped (classifier circuit breaker open)");
      continue;
    }
    if (e.error) {
      lines.push(`   Error: ${e.error}`);
      continue;
    }

    const stage1List =
      e.stage1TopicKeys && e.stage1TopicKeys.length > 0
        ? e.stage1TopicKeys.join(", ")
        : "none";
    const regime: GoldenTurnRegime =
      trigger === "tool_result_stderr" || trigger === "stderr_jit"
        ? "stderr_jit"
        : trigger === "tool_result"
          ? "file_jit"
          : "turn0";
    const thrPart =
      e.mode === "lexical" && !e.deterministicPathMatch
        ? ` vs 0-RPC thr=${DEFAULT_ZERO_RPC_THRESHOLDS[regime].toFixed(3)} (${regime})`
        : params.calibration && !e.deterministicPathMatch && e.mode !== "lexical"
          ? (() => {
              const t = resolveCalibrationThresholds(params.calibration, regime);
              return ` vs gate=${t.gateThreshold.toFixed(3)}/cand=${t.candidateThreshold.toFixed(3)} (${regime})`;
            })()
          : "";
    const gatePart =
      typeof e.gateScore === "number"
        ? ` | gate=${e.gateScore.toFixed(3)}${thrPart} (${e.gatePassed ? "PASS" : "BLOCK"})`
        : "";
    lines.push(`   Stage-1 (${e.stage1Count ?? 0}): ${stage1List}${gatePart}`);

    const scoreEntries = Object.entries(e.scoresByTopicKey ?? {});
    if (scoreEntries.length > 0) {
      lines.push(
        `   Scores: ${scoreEntries.map(([k, v]) => `${k}=${v.toFixed(3)}`).join(", ")}`,
      );
    }

    const outcomeParts: string[] = [];
    if (e.injectedIds && e.injectedIds.length > 0) {
      outcomeParts.push(`Injected: ${mapIds(e.injectedIds)}`);
    } else if (e.wouldInjectIds && e.wouldInjectIds.length > 0) {
      outcomeParts.push(`Shadow (would inject in enforce): ${mapIds(e.wouldInjectIds)}`);
    } else {
      outcomeParts.push("Injected: none");
    }
    if (e.suppressedOrphanedIds && e.suppressedOrphanedIds.length > 0) {
      outcomeParts.push(`Dropped orphaned: ${mapIds(e.suppressedOrphanedIds)}`);
    }
    if (e.driftedIds && e.driftedIds.length > 0) {
      outcomeParts.push(`Drifted ([STALE WARNING]): ${mapIds(e.driftedIds)}`);
    }
    if (e.disputedIds && e.disputedIds.length > 0) {
      outcomeParts.push(`Disputed: ${mapIds(e.disputedIds)}`);
    }
    lines.push(`   ${outcomeParts.join(" | ")}`);
  }

  return lines.join("\n");
}

/**
 * Registers the LLM-callable `memory` tool (`save`, `get`, `search`, `forget`,
 * `handoff`) and the `/memory` slash command suite.
 */
export function registerMemoryLifecycleTools(
  pi: ExtensionAPI,
  bridge: LifecycleToolsBridge,
): void {
  const forgetByTopicKey = (
    db: SqliteDatabase,
    ctx: ExtensionContext,
    topicKey: string,
    scope?: MemoryScope,
    alwaysUpdateStatus = false,
  ) => {
    const snap = bridge.getSnapshot();
    let removed: SavedMemoryRecord | null;
    try {
      removed = forgetMemory(db, { repoId: snap.repoId, topicKey, scope });
    } catch (err) {
      return { ok: false as const, reason: "delete_failed" as const, message: `Failed to delete memory "${topicKey}": ${err instanceof Error ? err.message : String(err)}` };
    }
    if (!removed) return { ok: false as const, reason: "not_found" as const, message: `Memory "${topicKey}" not found.` };
    snap.activeInjectedIds.delete(removed.id);
    if (alwaysUpdateStatus || hasInteractiveTui(ctx)) bridge.updatePendingLessonsStatus(ctx);
    return { ok: true as const, record: removed, message: `Forgot [${removed.scope}:${removed.kind}] ${removed.topic_key} (${removed.md_rel_display}).` };
  };

  const searchFormatted = (
    db: SqliteDatabase,
    opts: { query: string; includeMuted: boolean; limit: number; verbose: boolean },
  ) => {
    const snap = bridge.getSnapshot();
    const safeQuery = redactSafeText(opts.query, 0);
    const hits = recallCandidates(db, {
      repoId: snap.repoId,
      repoRoot: snap.repoRoot,
      prompt: safeQuery,
      rrfK: snap.config.retrieval.rrfK,
      pprAlpha: snap.config.retrieval.pprAlpha,
      pprIters: snap.config.retrieval.pprIters,
      ...(opts.verbose ? { activeFiles: [...snap.sessionModifiedFiles] } : {}),
      includeMuted: opts.includeMuted,
      limit: opts.limit,
    });
    const text =
      hits.length === 0
        ? (opts.verbose ? `No memories matched query "${safeQuery}".` : `No memories matched "${opts.query}".`)
        : hits.map((c) =>
            opts.verbose
              ? `- [${c.scope}:${c.kind}] ${c.topic_key} (score=${c.score.toFixed(4)}) — ${c.content}${c.has_details ? ` (details: ${c.md_rel_display})` : ""}${c.links.length > 0 ? ` [links: ${c.links.join(", ")}]` : ""}${c.auto_inject === 0 ? " [muted]" : ""}`
              : `- [${c.scope}:${c.kind}] ${c.topic_key} (${c.score.toFixed(4)}) — ${c.content}${c.auto_inject === 0 ? " [muted]" : ""}`,
          ).join("\n");
    return { hits, text };
  };

  const runDoctorWithRefresh = async (
    ctx: ExtensionContext,
    fallbackDb: SqliteDatabase,
    opts:
      | boolean
      | {
          refresh?: boolean;
          repairRenames?: boolean;
          pruneOrphans?: boolean;
          force?: boolean;
          retireDuplicates?: boolean;
        } = false,
  ) => {
    const options = typeof opts === "boolean" ? { refresh: opts } : opts;
    bridge.refreshCalibration(ctx, true);
    const cur = bridge.getSnapshot();
    const report = await runMemoryDoctor({
      pi, ctx, db: cur.db ?? fallbackDb, repoId: cur.repoId, repoRoot: cur.repoRoot,
      storeRoot: cur.storeRoot ?? cur.repoRoot, globalDir: bridge.getGlobalMemoriesDir(),
      config: cur.config, calibration: cur.calibrationValid === false ? null : cur.calibration, effectiveMode: cur.effectiveMode,
      classifierModel: bridge.resolveClassifierModel(ctx),
      ...(options.refresh ? { refresh: true } : {}),
      ...(options.repairRenames ? { repairRenames: true } : {}),
      ...(options.pruneOrphans ? { pruneOrphans: true } : {}),
      ...(options.force ? { force: true } : {}),
      ...(options.retireDuplicates ? { retireDuplicates: true } : {}),
    });
    return { report, formatted: formatDoctorReport(report) };
  };

  const parseAndSaveEditedMarkdown = (
    fallbackDb: SqliteDatabase,
    opts: {
      editedText: string;
      defaultScope: MemoryScope;
      fallbackTopicKey?: string;
      rejectPlaceholder?: boolean;
      rejectExisting?: boolean;
      replaceCard?: { cardId: number; topicKey: string; scope: MemoryScope };
    },
  ) => {
    let oldMdPath: string | null = null;
    let oldMdText: string | null = null;
    let oldMdMtimeMs: number | null = null;
    try {
      const cur = bridge.getSnapshot();
      const curStore = cur.storeRoot ?? cur.repoRoot;
      const curDb = cur.db ?? fallbackDb;
      const parsed = parseMemoryMarkdown(opts.editedText, {
        scope: opts.defaultScope,
        ...(opts.fallbackTopicKey !== undefined ? { fallbackTopicKey: opts.fallbackTopicKey } : {}),
      });
      if (opts.rejectPlaceholder && (containsManualFixPlaceholder(parsed.content) || containsManualFixPlaceholder(parsed.details))) {
        return { ok: false as const, error: "Replace <describe verified code fix> with the verified code fix before saving." };
      }
      const targetScope = parsed.scope;
      if (opts.rejectExisting) {
        const existing = readMemoryDetails(curDb, {
          repoId: cur.repoId,
          topicKey: parsed.topic_key,
          scope: targetScope,
        });
        if (existing && existing.card.scope === targetScope) {
          return {
            ok: false as const,
            error: `Card "${parsed.topic_key}" already exists in ${targetScope} scope; pick a distinct topic_key or edit the existing card in Cards tab.`,
          };
        }
      }
      const replacing =
        opts.replaceCard !== undefined &&
        (targetScope !== opts.replaceCard.scope || parsed.topic_key.toLowerCase() !== opts.replaceCard.topicKey.toLowerCase());
      if (replacing && opts.replaceCard) {
        const existing = readMemoryDetails(curDb, { repoId: cur.repoId, topicKey: parsed.topic_key, scope: targetScope });
        if (existing && existing.card.id !== opts.replaceCard.cardId) {
          return { ok: false as const, error: `Topic key "${parsed.topic_key}" already exists in ${targetScope} scope.` };
        }
      }
      const saveCard = () =>
        saveMemory(curDb, {
          repoId: cur.repoId, repoRoot: curStore, globalDir: bridge.getGlobalMemoriesDir(),
          scope: targetScope, topicKey: parsed.topic_key, kind: parsed.kind, title: parsed.title,
          content: parsed.content, details: parsed.details, symbols: parsed.symbols, links: parsed.links,
          supersedes: parsed.supersedes, citations: resolveEditedCitations(cur.repoRoot, targetScope, parsed.citations),
          paths: parsed.paths, autoInject: parsed.auto_inject,
        });

      const saved = replacing && opts.replaceCard
        ? curDb.transaction(() => {
            const prev = curDb.prepare<{ md_abs_path: string; used_count: number; ignored_streak: number; last_used_session_id: string }>(
              `SELECT md_abs_path, used_count, ignored_streak, last_used_session_id FROM memories WHERE id = ?`,
            ).get(opts.replaceCard!.cardId);
            if (prev?.md_abs_path && fs.existsSync(prev.md_abs_path)) {
              oldMdPath = prev.md_abs_path;
              oldMdText = fs.readFileSync(prev.md_abs_path, "utf8");
              oldMdMtimeMs = fs.statSync(prev.md_abs_path).mtimeMs;
            }
            forgetMemory(curDb, { repoId: cur.repoId, topicKey: opts.replaceCard!.topicKey, scope: opts.replaceCard!.scope });
            const rec = saveCard();
            if (prev && (prev.used_count > 0 || prev.ignored_streak > 0 || prev.last_used_session_id.length > 0)) {
              curDb.prepare(`UPDATE memories SET used_count = ?, ignored_streak = ?, last_used_session_id = ? WHERE id = ?`)
                .run(prev.used_count, prev.ignored_streak, prev.last_used_session_id, rec.id);
              curDb.bumpMutationVersion();
            }
            return rec;
          })
        : saveCard();

      if (replacing && opts.replaceCard) cur.activeInjectedIds.delete(opts.replaceCard.cardId);
      return { ok: true as const, saved, savedId: saved.id, topicKey: saved.topic_key };
    } catch (err) {
      if (oldMdPath && oldMdText !== null) {
        try {
          writeFileAtomicSync(oldMdPath, oldMdText);
          if (oldMdMtimeMs !== null) {
            fs.utimesSync(oldMdPath, oldMdMtimeMs / 1000, oldMdMtimeMs / 1000);
          }
        } catch { /* best-effort restore */ }
      }
      return { ok: false as const, error: err instanceof Error ? err.message : String(err) };
    }
  };

  if (typeof pi.registerTool === "function") pi.registerTool({
    name: "memory",
    label: "Memory",
    description: "Manage repo/global memories.",
    promptSnippet: "Repo/global memories",
    promptGuidelines: MEMORY_TOOL_PROMPT_GUIDELINES,
    parameters: MEMORY_TOOL_PARAMETERS,
    async execute(
      _toolCallId: string,
      rawParams: unknown,
      _signal: AbortSignal | undefined,
      _onUpdate: unknown,
      ctx: ExtensionToolContext,
    ) {
      const params = (rawParams ?? {}) as MemoryToolParams;
      if (!ctx.isProjectTrusted()) {
        return textResult("Memory tool disabled: project is not trusted.", {
          ok: false,
          reason: "untrusted_project",
        });
      }
      if (!bridge.ensureInitialized(ctx)) {
        return textResult("Memory store could not be initialized.", {
          ok: false,
          reason: "init_failed",
        });
      }

      const snap = bridge.getSnapshot();
      const storeRoot = snap.storeRoot ?? snap.repoRoot;
      const db = snap.db;
      if (!db) {
        return textResult("Memory database is not open.", {
          ok: false,
          reason: "db_closed",
        });
      }

      const action = params.action;

      if (action === "save") {
        const topicKey = params.topicKey?.trim() ?? "";
        const kind = parseKind(params.kind);
        const title = params.title?.trim() ?? "";
        const content = params.content?.trim() ?? "";
        const scope: MemoryScope = parseScope(params.scope) ?? "repo";

        if (!topicKey || !kind || !title || !content) {
          return textResult(
            "memory(action='save') requires topicKey, kind, title, and content (40-450 char contrastive guardrail).",
            { ok: false, reason: "missing_fields" },
          );
        }

        const citations =
          scope === "repo"
            ? captureCitations(snap.repoRoot, params.citeFiles ?? [])
            : [];
        let saved: SavedMemoryRecord;
        try {
          saved = saveMemory(db, {
            repoId: snap.repoId,
            repoRoot: storeRoot,
            globalDir: bridge.getGlobalMemoriesDir(),
            scope,
            topicKey,
            kind,
            title,
            content,
            details: params.details,
            symbols: params.symbols,
            links: params.links,
            supersedes: params.supersedes,
            citations,
            paths: scope === "repo" ? params.paths : undefined,
          });
        } catch (err) {
          return textResult(
            `Rejected memory save: ${err instanceof Error ? err.message : String(err)}`,
            { ok: false, reason: "validation_failed" },
          );
        }

        snap.activeInjectedIds.add(saved.id);
        snap.currentRunTopicKeysAccessed.add(saved.topic_key);

        const removedPending = removeMatchingPendingLessons(storeRoot, {
          topicKey: saved.topic_key,
          title: saved.title,
          citedPaths: saved.citations.map((c) => c.path),
          content: saved.content,
          details: params.details,
        });
        if (removedPending > 0 || hasInteractiveTui(ctx)) {
          bridge.updatePendingLessonsStatus(ctx);
        }

        const savedPaths = saved.paths ?? [];
        return textResult(
          [
            `Saved [${saved.scope}:${saved.kind}] ${saved.topic_key} -> ${saved.md_rel_display}`,
            `Citations: ${saved.citations.length} | Links: ${saved.links.length}${savedPaths.length > 0 ? ` | Paths: ${savedPaths.length}` : ""}${removedPending > 0 ? ` | Cleared ${removedPending} pending lesson(s)` : ""}`,
          ].join("\n"),
          {
            ok: true,
            id: saved.id,
            topicKey: saved.topic_key,
            scope: saved.scope,
            mdRelDisplay: saved.md_rel_display,
            ...(savedPaths.length > 0 ? { paths: savedPaths } : {}),
            removedPending,
          },
        );
      }

      if (action === "get") {
        const topicKey = params.topicKey?.trim() ?? "";
        if (!topicKey) {
          return textResult("memory(action='get') requires topicKey.", {
            ok: false,
            reason: "missing_topic_key",
          });
        }
        const detail = readMemoryDetails(db, {
          repoId: snap.repoId,
          topicKey,
          scope: parseScope(params.scope),
        });
        if (!detail) {
          return textResult(`Memory "${topicKey}" not found.`, {
            ok: false,
            reason: "not_found",
          });
        }

        recordServeOutcome(db, {
          id: detail.card.id,
          touched: true,
          sessionId: ctx.sessionManager?.getSessionId?.(),
          autoMuteStreak: snap.config.hygiene.autoMuteIgnoredStreak,
        });
        snap.activeInjectedIds.add(detail.card.id);
        snap.currentRunTopicKeysAccessed.add(detail.card.topic_key);

        // Reflect incremented used_count in output
        const refreshed =
          readMemoryDetails(db, {
            repoId: snap.repoId,
            id: detail.card.id,
          }) ?? detail;

        return textResult(formatMemoryGetOutput(refreshed, snap.repoRoot), {
          ok: true,
          id: refreshed.card.id,
          topicKey: refreshed.card.topic_key,
          hasDetails: refreshed.details.length > 0,
          linkedCount: refreshed.linkedCards.length,
          usedCount: refreshed.card.used_count,
        });
      }

      if (action === "search") {
        const query = params.query?.trim() ?? "";
        const includeMuted = params.includeMuted ?? false;

        if (!query) {
          const all = listEffectiveMemories(db, snap.repoId, {
            includeMuted,
          }).slice(0, 20);
          if (all.length === 0) {
            return textResult("No memories stored for this repository.", {
              ok: true,
              count: 0,
            });
          }
          const lines = all.map(
            (c) =>
              `- [${c.scope}:${c.kind}] ${c.topic_key} — ${c.content}${c.has_details ? ` (details: ${c.md_rel_display})` : ""}${c.links.length > 0 ? ` [links: ${c.links.join(", ")}]` : ""}${c.auto_inject === 0 ? " [muted]" : ""}`,
          );
          return textResult(lines.join("\n"), { ok: true, count: all.length });
        }

        const { hits, text } = searchFormatted(db, {
          query,
          includeMuted,
          limit: 12,
          verbose: true,
        });
        return textResult(text, {
          ok: true,
          count: hits.length,
          ...(hits.length > 0 ? { topicKeys: hits.map((h) => h.topic_key) } : {}),
        });
      }

      if (action === "forget") {
        const topicKey = params.topicKey?.trim() ?? "";
        if (!topicKey) {
          return textResult("memory(action='forget') requires topicKey.", {
            ok: false,
            reason: "missing_topic_key",
          });
        }
        const res = forgetByTopicKey(db, ctx, topicKey, parseScope(params.scope));
        if (!res.ok) {
          return textResult(res.message, { ok: false, reason: res.reason });
        }
        return textResult(res.message, {
          ok: true,
          id: res.record.id,
          topicKey: res.record.topic_key,
        });
      }

      if (action === "handoff") {
        const handoff = params.handoff;
        if (!handoff) {
          return textResult(
            "memory(action='handoff') requires a handoff object ({ cancel: true } or { goal, currentState, nextSteps }).",
            { ok: false, reason: "missing_handoff" },
          );
        }
        if (handoff.cancel === true) {
          const cancelled = cancelHandoff(snap.repoRoot);
          return textResult(
            cancelled
              ? `Cleared pending session handoff (${HANDOFF_REL_PATH}).`
              : "No pending session handoff to clear.",
            { ok: true, cancelled },
          );
        }

        const goal = handoff.goal?.trim() ?? "";
        const currentState = handoff.currentState?.trim() ?? "";
        const nextSteps = handoff.nextSteps?.trim() ?? "";
        if (!goal || !currentState || !nextSteps) {
          return textResult(
            "memory(action='handoff') requires goal, currentState, and nextSteps (or cancel=true).",
            { ok: false, reason: "missing_handoff_fields" },
          );
        }

        const handoffPath = writeManualHandoff(snap.repoRoot, {
          goal,
          currentState,
          failedApproaches: handoff.failedApproaches,
          nextSteps,
          modifiedFiles: [...snap.sessionModifiedFiles],
          lastPassingCommand: snap.lastPassingCommand,
          verifiedSinceLastEdit: snap.hadEdits ? snap.verifiedSinceLastEdit : undefined,
        });
        return textResult(
          `Saved manual session handoff to ${HANDOFF_REL_PATH} (will be claimed once on the next session).`,
          { ok: true, path: handoffPath },
        );
      }

      return textResult(`Unknown memory action "${String(action)}".`, {
        ok: false,
        reason: "unknown_action",
      });
    },
    renderCall(args, theme) {
      return renderMemoryToolCall(args as Partial<MemoryToolParams>, theme);
    },
    renderResult(result, options, theme) {
      return renderMemoryToolResult(
        result as AgentToolResult<Record<string, unknown>>,
        options,
        theme,
      );
    },
  });

  if (typeof pi.registerCommand === "function") pi.registerCommand("memrec", {
    description:
      "Open interactive memrec panel or run subcommands (ui, init, doctor, why, review, curate, promote, calibrate, sync, reindex, status, search, mode, forget)",
    getArgumentCompletions(prefix: string) {
      const trimmedStart = prefix.trimStart();
      const firstSpace = trimmedStart.indexOf(" ");
      if (firstSpace === -1) {
        const lower = trimmedStart.toLowerCase();
        return MEMORY_SUBCOMMANDS.filter((cmd) => cmd.startsWith(lower)).map(
          (cmd) => ({
            value: cmd,
            label: cmd,
            description: MEMORY_SUBCOMMAND_DESCRIPTIONS[cmd],
          }),
        );
      }

      const sub = trimmedStart.slice(0, firstSpace).toLowerCase();
      const argPrefix = trimmedStart.slice(firstSpace + 1).trimStart();
      const argLower = argPrefix.toLowerCase();

      if (sub === "mode") {
        if (/\s/.test(argPrefix)) return null;
        const modes: Array<{ value: string; description: string }> = [
          { value: "enforce", description: "Enforce calibrated conformal gate (observe if uncalibrated)" },
          { value: "lexical", description: "0-RPC paths: + BM25F + cited-file recall (no classifier required)" },
          { value: "observe", description: "Shadow-log only (no prompt injection)" },
          { value: "off", description: "Disable all automatic hooks and classifier calls" },
        ];
        return modes
          .filter((m) => m.value.startsWith(argLower))
          .map((m) => ({
            value: `mode ${m.value}`,
            label: m.value,
            description: m.description,
          }));
      }

      if (sub === "doctor") {
        const parts = argPrefix.split(/\s+/);
        const lastTok = (parts.at(-1) ?? "").toLowerCase();
        const priorTokens = parts.slice(0, -1).filter(Boolean);
        const usedLower = new Set(priorTokens.map((t) => t.toLowerCase()));
        const opts: Array<{ value: string; description: string }> = [
          {
            value: "--refresh",
            description:
              "Re-stamp sha256 strictly on anchor-verified cards (0 LLM calls)",
          },
          {
            value: "--repair-renames",
            description:
              "Heal orphaned citations matching a unique live anchor (0 LLM calls)",
          },
          {
            value: "--prune-orphans",
            description:
              "Mute auto_inject on orphaned-path repo cards (keeps .md, 0 LLM calls)",
          },
          {
            value: "--retire-duplicates",
            description:
              "Link supersedes and mute older card in confirmed same-scope duplicate pairs",
          },
          ...(usedLower.has("--prune-orphans")
            ? [
                {
                  value: "--force",
                  description:
                    "Allow --prune-orphans to mute paths still present on the default branch",
                },
              ]
            : []),
        ];
        return opts
          .filter((o) => !usedLower.has(o.value) && o.value.startsWith(lastTok))
          .map((o) => ({
            value: `doctor ${[...priorTokens, o.value].join(" ")}`,
            label: o.value,
            description: o.description,
          }));
      }

      if (sub === "curate") {
        if (/\s/.test(argPrefix)) return null;
        const opts: Array<{ value: string; description: string }> = [
          {
            value: "--fast",
            description: "Save ready pending drafts directly (0 chat-LLM tokens)",
          },
          {
            value: "--llm",
            description: "Always send pending lessons to Pi for LLM curation",
          },
        ];
        return opts
          .filter((o) => o.value.startsWith(argLower))
          .map((o) => ({
            value: `curate ${o.value}`,
            label: o.value,
            description: o.description,
          }));
      }

      if (sub === "review") {
        const opts: Array<{ value: string; description: string }> = [
          { value: "dismiss ", description: "Dismiss one pending lesson by index or ID" },
          { value: "clear", description: "Clear all pending lessons" },
        ];
        return opts
          .filter((o) => o.value.startsWith(argLower))
          .map((o) => ({
            value: `review ${o.value}`,
            label: o.value.trim(),
            description: o.description,
          }));
      }

      if (sub === "forget" || sub === "promote") {
        if (/\s/.test(argPrefix)) return null;
        const snap = bridge.getSnapshot();
        if (!snap.db) return null;
        const cards = listEffectiveMemories(snap.db, snap.repoId, {
          includeMuted: true,
        });
        if (sub === "promote") {
          cards.sort((a, b) => b.used_count - a.used_count);
        }
        const matched = cards.filter((c) =>
          c.topic_key.toLowerCase().startsWith(argLower),
        );
        if (matched.length === 0) return null;
        return matched.slice(0, 20).map((c) => ({
          value: `${sub} ${c.topic_key}`,
          label: c.topic_key,
          description:
            sub === "promote"
              ? `[${c.scope}] used=${c.used_count}${c.used_count >= SKILL_PROMOTE_MIN_USED_COUNT ? " (ready)" : ""} — ${c.title}`
              : `[${c.scope}:${c.kind}] ${c.title}`,
        }));
      }

      return null;
    },
    async handler(rawArgs: string, ctx: ExtensionCommandContext): Promise<void> {
      const notify = (msg: string, type: "info" | "warning" | "error" = "info"): void => {
        ctx.ui?.notify?.(msg, type);
      };

      if (!ctx.isProjectTrusted()) {
        notify("memrec commands disabled: project is not trusted.", "warning");
        return;
      }
      if (!bridge.ensureInitialized(ctx)) {
        notify("Memory store could not be initialized.", "error");
        return;
      }

      const snap = bridge.getSnapshot();
      const storeRoot = snap.storeRoot ?? snap.repoRoot;
      const db = snap.db;
      if (!db) {
        notify("Memory database is not open.", "error");
        return;
      }

      const VACUOUS_GIT_COMMIT_FIX_RE =
        /preserve the fix invariant verified in that commit\.?$/i;

      const resolveFastCurateDraft = (
        item: PendingLessonRecord,
        mode: "auto" | "fast",
      ): {
        topicKey: string;
        kind: MemoryKind;
        title: string;
        content: string;
        details?: string;
        symbols?: string[];
        omitTouchedFileCitations?: boolean;
      } | null => {
        const rawContent =
          typeof item.content === "string" ? item.content.trim() : "";
        if (
          mode === "auto" &&
          (rawContent.length === 0 ||
            item.evidenceKind === "init_git_commit" ||
            item.evidenceKind === "init_runner_script" ||
            item.evidenceKind === "init_claude_rule")
        ) {
          return null;
        }
        const draft = synthesizePendingCardDraft(item);
        const content =
          rawContent.length > 0
            ? item.evidenceKind === "user_correction"
              ? draft.content.trim()
              : rawContent
            : draft.needsManualFixDetail
              ? ""
              : draft.content.trim();
        if (
          !content ||
          containsManualFixPlaceholder(content) ||
          VACUOUS_GIT_COMMIT_FIX_RE.test(content)
        ) {
          return null;
        }
        if (!validateMemoryContent(content).ok) {
          return null;
        }
        const topicKey =
          (typeof item.topicKey === "string" ? item.topicKey.trim() : "") ||
          draft.topicKey.trim();
        const title =
          (typeof item.title === "string" ? item.title.trim() : "") ||
          draft.title.trim();
        const kind = parseKind(draft.kind);
        if (!topicKey || !title || !kind) {
          return null;
        }
        const details = draft.details ?? item.details;
        return {
          topicKey,
          kind,
          title,
          content,
          ...(details ? { details } : {}),
          ...(draft.symbols && draft.symbols.length > 0 ? { symbols: draft.symbols } : {}),
          ...(draft.omitTouchedFileCitations ? { omitTouchedFileCitations: true } : {}),
        };
      };

      const dispatchCurate = async (opts: {
        ids?: readonly string[];
        limit?: number;
        mode?: "auto" | "fast" | "llm";
      }): Promise<void> => {
        await ctx.waitForIdle?.();

        const cur = bridge.getSnapshot();
        const curStore = cur.storeRoot ?? cur.repoRoot;
        const curDb = cur.db ?? db;
        const pending = readPendingLessons(curStore);
        if (pending.length === 0) {
          notify("No pending lessons awaiting curation.", "info");
          return;
        }

        let batch: PendingLessonRecord[];
        if (opts.ids && opts.ids.length > 0) {
          const wanted = new Set(opts.ids);
          batch = pending.filter((p) => wanted.has(p.id));
        } else {
          const kindRank = (kind: PendingLessonRecord["evidenceKind"]): number =>
            kind === "verified_fix" || kind === "verified_dead_end"
              ? 0
              : kind === "user_correction"
                ? 1
                : 2;
          const sorted = [...pending].sort((a, b) => {
            const rankDiff = kindRank(a.evidenceKind) - kindRank(b.evidenceKind);
            if (rankDiff !== 0) return rankDiff;
            if (a.evidenceKind === "user_correction") {
              return (b.repeatCount ?? 1) - (a.repeatCount ?? 1);
            }
            return 0;
          });
          batch = sorted.slice(0, opts.limit ?? 5);
        }

        if (batch.length === 0) {
          notify("No matching pending lessons awaiting curation.", "info");
          return;
        }

        const curateMode = opts.mode ?? "auto";
        const fastSavedIds = new Set<string>();
        const fastSavedTopicKeys: string[] = [];
        const remainingForLlm: PendingLessonRecord[] = [];

        if (curateMode !== "llm") {
          for (const item of batch) {
            const ready = resolveFastCurateDraft(item, curateMode);
            if (!ready) {
              remainingForLlm.push(item);
              continue;
            }
            try {
              const { citations, paths: defaultPaths } =
                resolvePendingLessonCitationsAndPaths(
                  cur.repoRoot,
                  item,
                  ready.omitTouchedFileCitations,
                );
              const saved = saveMemory(curDb, {
                repoId: cur.repoId,
                repoRoot: curStore,
                globalDir: bridge.getGlobalMemoriesDir(),
                scope: "repo",
                topicKey: ready.topicKey,
                kind: ready.kind,
                title: ready.title,
                content: ready.content,
                ...(ready.details ? { details: ready.details } : {}),
                ...(ready.symbols && ready.symbols.length > 0
                  ? { symbols: ready.symbols }
                  : {}),
                citations,
                ...(defaultPaths.length > 0 ? { paths: defaultPaths } : {}),
              });
              cur.activeInjectedIds.add(saved.id);
              cur.currentRunTopicKeysAccessed.add(saved.topic_key);
              fastSavedIds.add(item.id);
              fastSavedTopicKeys.push(saved.topic_key);
            } catch {
              remainingForLlm.push(item);
            }
          }

          if (fastSavedIds.size > 0) {
            updatePendingLessons(curStore, (current) => {
              const remaining = current.filter((p) => !fastSavedIds.has(p.id));
              return remaining.length === current.length ? null : remaining;
            });
            bridge.updatePendingLessonsStatus(ctx);
          }
        } else {
          remainingForLlm.push(...batch);
        }

        if (remainingForLlm.length === 0) {
          notify(
            `Curated ${fastSavedTopicKeys.length} ready pending lesson(s) directly (0 chat-LLM tokens): ${fastSavedTopicKeys.join(", ")}.`,
            "info",
          );
          return;
        }

        if (curateMode === "fast") {
          notify(
            fastSavedTopicKeys.length > 0
              ? `Saved ${fastSavedTopicKeys.length} ready pending lesson(s) directly (0 chat-LLM tokens): ${fastSavedTopicKeys.join(", ")}. Left ${remainingForLlm.length} unready item(s) queued.`
              : `No ready pending lessons could be fast-saved (0 chat-LLM tokens); ${remainingForLlm.length} item(s) remain queued.`,
            "info",
          );
          return;
        }

        if (typeof pi.sendUserMessage !== "function") {
          notify(
            fastSavedTopicKeys.length > 0
              ? `Saved ${fastSavedTopicKeys.length} ready lesson(s) directly (${fastSavedTopicKeys.join(", ")}), but cannot dispatch ${remainingForLlm.length} remaining item(s): pi.sendUserMessage is unavailable.`
              : "Cannot dispatch /memrec curate: pi.sendUserMessage is unavailable.",
            "warning",
          );
          return;
        }

        if (fastSavedTopicKeys.length > 0) {
          notify(
            `Saved ${fastSavedTopicKeys.length} ready pending lesson(s) directly (0 chat-LLM tokens): ${fastSavedTopicKeys.join(", ")}. Forwarding ${remainingForLlm.length} remaining item(s) to Pi.`,
            "info",
          );
        }

        const itemLines = remainingForLlm.map((item, idx) => {
          const headerParts: string[] = [`${idx + 1}. [${item.evidenceKind}]`];
          if (typeof item.repeatCount === "number" && item.repeatCount > 1) {
            headerParts.push(`(repeated ${item.repeatCount}x)`);
          }
          const primaryText = redactSafeText(
            (typeof item.content === "string" && item.content) ||
              (typeof item.errorExcerpt === "string" && item.errorExcerpt) ||
              (typeof item.userGoal === "string" ? item.userGoal : ""),
            300,
          );
          const titleText =
            typeof item.title === "string" ? redactSafeText(item.title, 160) : "";
          if (titleText && !primaryText.includes(titleText)) {
            headerParts.push(`**${titleText}**`);
          }
          const safeFiles = Array.isArray(item.touchedFiles)
            ? item.touchedFiles
                .filter((f): f is string => typeof f === "string" && f.trim().length > 0)
                .map((f) => redactSafeText(f, 120))
                .filter((f) => f.length > 0)
            : [];
          if (safeFiles.length > 0) {
            headerParts.push(`files: ${safeFiles.map((f) => `\`${f}\``).join(", ")}`);
          }
          if (Array.isArray(item.paths) && item.paths.length > 0) {
            headerParts.push(
              `paths: ${item.paths.map((p) => `\`${redactSafeText(p, 120)}\``).join(", ")}`,
            );
          }

          const detailParts: string[] = [];
          if (typeof item.failedCommand === "string" && item.failedCommand) {
            detailParts.push(
              `failed: \`${redactSafeText(item.failedCommand, 160)}\``,
            );
          }
          if (typeof item.passingCommand === "string" && item.passingCommand) {
            detailParts.push(
              `passed: \`${redactSafeText(item.passingCommand, 160)}\``,
            );
          }
          const editDiffText =
            typeof item.editExcerpt === "string"
              ? redactSafeText(item.editExcerpt, 500)
              : "";
          if (editDiffText) {
            detailParts.push(`diff: ${editDiffText}`);
          }
          if (typeof item.details === "string" && item.details.trim().length > 0) {
            detailParts.push(
              `details: ${redactSafeText(item.details, 400).replace(/\s+/g, " ").trim()}`,
            );
          }
          if (primaryText) {
            detailParts.push(primaryText);
          }
          const goalText =
            typeof item.userGoal === "string"
              ? redactSafeText(item.userGoal, 160)
              : "";
          if (goalText && !primaryText.includes(goalText)) {
            detailParts.push(`goal: ${goalText}`);
          }

          return `${headerParts.join(" ")}${detailParts.length > 0 ? ` — ${detailParts.join(" | ")}` : ""}`;
        });

        const prompt = [
          `Curate the following ${remainingForLlm.length} pending lesson candidate${remainingForLlm.length === 1 ? "" : "s"}:`,
          "",
          ...itemLines,
          "",
          "Instructions:",
          "- Inspect referenced commits or files only if needed.",
          "- Call `memory(action='save', ...)` solely for durable, non-obvious guardrails absent from `AGENTS.md`.",
          "- Skip trivial or self-evident items without saving them, and finish with one short summary of what was saved vs skipped.",
        ].join("\n");

        bridge.markCuratingLessons(
          remainingForLlm.map((b) => b.id),
          prompt,
        );
        if (ctx.isIdle?.() === false) {
          pi.sendUserMessage(prompt, { deliverAs: "followUp" });
        } else {
          pi.sendUserMessage(prompt);
        }
      };

      const syncFromDisk = (force: boolean) => {
        const cur = bridge.getSnapshot();
        return syncMarkdownDirsToSqlite(cur.db ?? db, {
          repoId: cur.repoId,
          repoRoot: cur.storeRoot ?? cur.repoRoot,
          globalDir: bridge.getGlobalMemoriesDir(),
          force,
        });
      };

      const openInteractivePanel = async (
        initialTab: MemoryPanelTab,
        initialDoctorText?: string,
        initialDoctorTitle?: string,
      ): Promise<void> => {
        const outcome = await runMemoryPanelSession({
          ctx,
          initialTab,
          initialDoctorText,
          initialDoctorTitle,
          handlers: {
            getSnapshot: () => bridge.getSnapshot(),
            getGlobalMemoriesDir: () => bridge.getGlobalMemoriesDir(),
            setMode: (mode) => bridge.setMode(ctx, mode),
            updateStatus: () => bridge.updatePendingLessonsStatus(ctx),
            runInit: async () => {
              const cur = bridge.getSnapshot();
              const curStore = cur.storeRoot ?? cur.repoRoot;
              const res = await runMemoryInit(pi, cur.repoRoot, curStore);
              const rulePart =
                res.stagedClaudeRules > 0
                  ? ` + ${res.stagedClaudeRules} .claude rule(s)`
                  : "";
              return `Staged ${res.stagedRunners} runner(s)${rulePart} + ${res.stagedCommits} commit(s) (rejected ${res.rejectedTrivial} trivial, ${res.rejectedBulk} bulk).`;
            },
            runDoctor: () => runDoctorWithRefresh(ctx, db, false),
            explainWhy: () => {
              const cur = bridge.getSnapshot();
              return explainRecentDecisions({
                db: cur.db ?? db,
                repoId: cur.repoId,
                repoRoot: cur.repoRoot,
                calibration: cur.calibrationValid === false ? null : cur.calibration,
                effectiveMode: cur.effectiveMode,
                limit: 5,
              });
            },
            repairRenames: async () => {
              const cur = bridge.getSnapshot();
              const res = await repairRenamedCitations({
                db: cur.db ?? db,
                repoId: cur.repoId,
                repoRoot: cur.repoRoot,
                storeRoot: cur.storeRoot ?? cur.repoRoot,
                globalDir: bridge.getGlobalMemoriesDir(),
                pi,
              });
              if (res.repairedCards.length === 0) {
                return `Repaired 0 renamed citations (skipped ${res.skippedNoAnchor} unanchored, ${res.skippedAmbiguous} ambiguous, ${res.skippedUnresolved} unresolved).`;
              }
              return `Repaired ${res.repairedCards.length} card(s): ${res.repairedCards.map((c) => c.topicKey).join(", ")}.`;
            },
            runCalibrate: async () => runInSessionCalibration({ pi, ctx, bridge }),
            runReindex: async () => {
              const res = syncFromDisk(true);
              return `Rebuilt ${res.upserted} card(s), deleted ${res.deleted}, errors=${res.errors.length}.`;
            },
            refreshDigests: async () => {
              const cur = bridge.getSnapshot();
              const res = refreshAnchorVerifiedDigests({
                db: cur.db ?? db,
                repoId: cur.repoId,
                repoRoot: cur.repoRoot,
                storeRoot: cur.storeRoot ?? cur.repoRoot,
                globalDir: bridge.getGlobalMemoriesDir(),
              });
              if (res.refreshedCards.length === 0) {
                return `Refreshed 0 anchor-verified digests (skipped ${res.skippedDrifted} drifted, ${res.skippedOrphaned} orphaned, ${res.skippedNoAnchor} unanchored).`;
              }
              return `Refreshed ${res.refreshedCards.length} anchor-verified card(s): ${res.refreshedCards.map((c) => c.topicKey).join(", ")}.`;
            },
            pruneOrphans: async () => {
              const cur = bridge.getSnapshot();
              const res = await pruneOrphanedCardsWithBranchGuard({
                pi,
                db: cur.db ?? db,
                repoId: cur.repoId,
                repoRoot: cur.repoRoot,
                storeRoot: cur.storeRoot ?? cur.repoRoot,
                globalDir: bridge.getGlobalMemoriesDir(),
              });
              const skippedPart =
                res.skippedOnDefaultBranch.length > 0
                  ? ` (skipped ${res.skippedOnDefaultBranch.length} present on ${res.defaultBranch ?? "default branch"})`
                  : "";
              if (res.prunedCards.length === 0) {
                return `Pruned 0 orphaned cards${skippedPart}.`;
              }
              return `Pruned (muted) ${res.prunedCards.length} orphaned card(s): ${res.prunedCards.map((c) => c.topicKey).join(", ")}${skippedPart}.`;
            },
            promotePendingDraft: async (input) => {
              const res = parseAndSaveEditedMarkdown(db, {
                editedText: input.editedText,
                defaultScope: "repo",
                rejectPlaceholder: true,
                rejectExisting: true,
              });
              if (!res.ok) return res;
              const cur = bridge.getSnapshot();
              cur.activeInjectedIds.add(res.saved.id);
              cur.currentRunTopicKeysAccessed.add(res.saved.topic_key);
              updatePendingLessons(cur.storeRoot ?? cur.repoRoot, (current) => {
                const remaining = current.filter((p) => p.id !== input.lessonId);
                return remaining.length === current.length ? null : remaining;
              });
              bridge.updatePendingLessonsStatus(ctx);
              return { ok: true, savedId: res.savedId, topicKey: res.topicKey };
            },
            promoteCard: (topicKey, scope, force) => {
              const cur = bridge.getSnapshot();
              return promoteMemoryToSkill({
                db: cur.db ?? db,
                repoId: cur.repoId,
                repoRoot: cur.repoRoot,
                storeRoot: cur.storeRoot ?? cur.repoRoot,
                topicKey,
                scope,
                force,
              });
            },
            saveEditedCard: async (input) => {
              const res = parseAndSaveEditedMarkdown(db, {
                editedText: input.editedText,
                defaultScope: input.scope,
                fallbackTopicKey: input.topicKey,
                replaceCard: {
                  cardId: input.cardId,
                  topicKey: input.topicKey,
                  scope: input.scope,
                },
              });
              return res.ok
                ? { ok: true, savedId: res.savedId, topicKey: res.topicKey }
                : res;
            },
          },
        });
        if (outcome.curateIds && outcome.curateIds.length > 0) {
          await dispatchCurate({ ids: outcome.curateIds });
        } else if (outcome.curateBatchLimit) {
          await dispatchCurate({ limit: outcome.curateBatchLimit });
        }
      };

      const interactiveTui = hasInteractiveTui(ctx);
      const trimmed = rawArgs.trim();
      const firstSpace = trimmed.indexOf(" ");
      const rawSub = (firstSpace === -1 ? trimmed : trimmed.slice(0, firstSpace)).toLowerCase();
      const rest = firstSpace === -1 ? "" : trimmed.slice(firstSpace + 1).trim();

      // Bare `/memrec` or `/memrec ui`: open interactive TUI overlay when available
      if (rawSub === "" || rawSub === "ui") {
        if (interactiveTui) {
          const cards = listEffectiveMemories(db, snap.repoId, {
            includeMuted: true,
          });
          const pendingCount = countPendingLessons(storeRoot);
          const defaultTab: MemoryPanelTab =
            pendingCount > 0 && cards.length === 0 ? "pending" : "cards";
          await openInteractivePanel(defaultTab);
          return;
        }
        if (rawSub === "ui") {
          notify("Interactive /memrec UI requires Pi TUI mode. Showing status instead.", "info");
        }
      }

      const sub = rawSub === "" || rawSub === "ui" ? "status" : rawSub;

      if (sub === "init") {
        const res = await runMemoryInit(pi, snap.repoRoot, storeRoot);
        bridge.updatePendingLessonsStatus(ctx);
        const rulePart =
          res.stagedClaudeRules > 0
            ? ` + ${res.stagedClaudeRules} .claude rule(s)`
            : "";
        notify(
          [
            `memrec init complete: staged ${res.stagedRunners} runner script(s)${rulePart} + ${res.stagedCommits} focused commit(s) into .pi/memories/.pending-lessons.jsonl`,
            res.gitScanned
              ? `RepoMem git filter rejected ${res.rejectedTrivial} trivial subject(s) and ${res.rejectedBulk} bulk/empty sweep(s) (${res.duplicatesSkipped} already staged).`
              : `No .git directory detected (${res.duplicatesSkipped} already staged).`,
            "Run /memrec review to inspect staged items or save proven guardrails via memory(action='save').",
          ].join("\n"),
          "info",
        );
        return;
      }

      if (sub === "why") {
        let limit = 5;
        if (rest.length > 0) {
          if (!/^\d+$/.test(rest)) {
            notify("Usage: /memrec why [1-20]", "warning");
            return;
          }
          const parsed = Number.parseInt(rest, 10);
          if (parsed < 1 || parsed > 20) {
            notify("Usage: /memrec why [1-20]", "warning");
            return;
          }
          limit = parsed;
        }
        bridge.refreshCalibration(ctx, false);
        const cur = bridge.getSnapshot();
        const formatted = explainRecentDecisions({
          db: cur.db ?? db,
          repoId: cur.repoId,
          repoRoot: cur.repoRoot,
          calibration: cur.calibrationValid === false ? null : cur.calibration,
          effectiveMode: cur.effectiveMode,
          limit,
        });
        if (interactiveTui) {
          await openInteractivePanel("health", formatted, "Recent Recall Trace");
          return;
        }
        notify(formatted, "info");
        return;
      }

      if (sub === "review") {
        const pending = readPendingLessons(storeRoot);
        if (rest.toLowerCase() === "clear") {
          writePendingLessons(storeRoot, []);
          bridge.updatePendingLessonsStatus(ctx);
          notify(`Cleared ${pending.length} pending lesson(s).`, "info");
          return;
        }
        if (rest.toLowerCase().startsWith("dismiss ")) {
          const target = rest.slice("dismiss ".length).trim();
          const idx = Number.parseInt(target, 10);
          let remainingCount = 0;
          const removedCount = updatePendingLessons(storeRoot, (current) => {
            const remaining =
              Number.isInteger(idx) && idx >= 1 && idx <= current.length
                ? current.filter((_, i) => i !== idx - 1)
                : current.filter((p) => p.id !== target);
            remainingCount = remaining.length;
            return remaining.length === current.length ? null : remaining;
          });
          bridge.updatePendingLessonsStatus(ctx);
          notify(
            removedCount > 0
              ? `Dismissed ${removedCount} pending lesson(s); ${remainingCount} remaining.`
              : `No pending lesson matched "${target}".`,
            removedCount > 0 ? "info" : "warning",
          );
          return;
        }

        if (rest.length === 0 && interactiveTui) {
          await openInteractivePanel("pending");
          return;
        }

        if (pending.length === 0) {
          notify("No pending lessons awaiting review.", "info");
          return;
        }

        const lines = [
          `Pending lessons (${pending.length}) in .pi/memories/.pending-lessons.jsonl:`,
          ...pending.map((item, i) => {
            const files =
              item.touchedFiles.length > 0
                ? ` [${item.touchedFiles.join(", ")}]`
                : "";
            const repeatTag =
              typeof item.repeatCount === "number" && item.repeatCount > 1
                ? ` ×${item.repeatCount}`
                : "";
            const detail = item.content || item.errorExcerpt || item.userGoal;
            return `${i + 1}. (${item.evidenceKind})${repeatTag} ${item.id}${files} — ${detail}`;
          }),
          "Promote via memory(action='save', ...), dismiss one via `/memrec review dismiss <n|id>`, or clear all via `/memrec review clear`.",
        ];
        notify(lines.join("\n"), "info");
        return;
      }

      if (sub === "curate") {
        let limit = 5;
        let seenLimit = false;
        let sawFast = false;
        let sawLlm = false;
        const tokens = rest.length > 0 ? rest.split(/\s+/).filter(Boolean) : [];
        for (const tok of tokens) {
          const lower = tok.toLowerCase();
          if (lower === "--fast") {
            sawFast = true;
            continue;
          }
          if (lower === "--llm") {
            sawLlm = true;
            continue;
          }
          if (!seenLimit && /^-?\d+$/.test(tok)) {
            const parsed = Number.parseInt(tok, 10);
            limit = Math.max(1, Math.min(10, parsed));
            seenLimit = true;
            continue;
          }
          notify("Usage: /memrec curate [1-10] [--fast|--llm]", "warning");
          return;
        }
        if (sawFast && sawLlm) {
          notify("Usage: /memrec curate [1-10] [--fast|--llm]", "warning");
          return;
        }

        if (readPendingLessons(storeRoot).length === 0) {
          notify("No pending lessons awaiting curation.", "info");
          return;
        }

        await dispatchCurate({
          limit,
          mode: sawLlm ? "llm" : sawFast ? "fast" : "auto",
        });
        return;
      }

      if (sub === "doctor") {
        const extraDoctorArgs = rest
          .replace(/(?:^|\s)(?:--refresh|--repair-renames|--prune-orphans|--retire-duplicates|--force)(?=\s|$)/g, " ")
          .trim();
        if (extraDoctorArgs.length > 0) {
          notify("Usage: /memrec doctor [--refresh] [--repair-renames] [--prune-orphans] [--retire-duplicates] [--force]", "warning");
          return;
        }
        const refresh = /(?:^|\s)--refresh(?:\s|$)/.test(rest);
        const repairRenames = /(?:^|\s)--repair-renames(?:\s|$)/.test(rest);
        const pruneOrphans = /(?:^|\s)--prune-orphans(?:\s|$)/.test(rest);
        const retireDuplicates = /(?:^|\s)--retire-duplicates(?:\s|$)/.test(rest);
        const force = /(?:^|\s)--force(?:\s|$)/.test(rest);
        const { report, formatted } = await runDoctorWithRefresh(ctx, db, {
          refresh,
          repairRenames,
          pruneOrphans,
          force,
          retireDuplicates,
        });
        if (repairRenames || pruneOrphans || retireDuplicates) {
          bridge.updatePendingLessonsStatus(ctx);
        }
        if (interactiveTui) {
          await openInteractivePanel("health", formatted, "Last Doctor Report");
          return;
        }
        notify(
          formatted,
          report.contradictions.length > 0 || report.orphanedCards.length > 0
            ? "warning"
            : "info",
        );
        return;
      }

      if (sub === "promote") {
        let force = /(?:^|\s)--force(?:\s|$)/.test(rest);
        const scopeMatch = rest.match(/--scope\s+(repo|global)\b/i);
        let scope: MemoryScope | undefined = scopeMatch
          ? (scopeMatch[1]!.toLowerCase() as MemoryScope)
          : undefined;
        let topicKey = rest
          .replace(/(?:^|\s)--force(?:\s|$)/g, " ")
          .replace(/--scope\s+(repo|global)\b/i, " ")
          .trim();
        if (!topicKey && interactiveTui) {
          const cards = listEffectiveMemories(db, snap.repoId, {
            includeMuted: true,
          }).sort((a, b) => b.used_count - a.used_count);
          if (cards.length === 0) {
            notify("No memory cards available to promote.", "info");
            return;
          }
          const options = cards.map(
            (c) =>
              `[${c.scope}] ${c.topic_key}  [used=${c.used_count}${c.used_count >= SKILL_PROMOTE_MIN_USED_COUNT ? " ready" : ""}] — ${c.title}`,
          );
          const picked = await ctx.ui.select("Promote memory card to Skill:", options);
          if (!picked) return;
          const idx = options.indexOf(picked);
          const card = cards[idx];
          if (!card) return;
          topicKey = card.topic_key;
          scope = card.scope;
          if (!force && card.used_count < SKILL_PROMOTE_MIN_USED_COUNT) {
            const ok = await ctx.ui.confirm(
              `Force promote "${card.topic_key}"?`,
              `This card has used_count=${card.used_count} (<${SKILL_PROMOTE_MIN_USED_COUNT} distinct sessions). Promote to a Pi Skill anyway?`,
            );
            if (!ok) return;
            force = true;
          }
        }
        if (!topicKey) {
          notify("Usage: /memrec promote <topicKey> [--scope repo|global] [--force]", "warning");
          return;
        }
        const res = promoteMemoryToSkill({
          db,
          repoId: snap.repoId,
          repoRoot: snap.repoRoot,
          storeRoot,
          topicKey,
          scope,
          force,
        });
        if (!res.ok) {
          notify(res.reason ?? "Promotion failed.", "error");
          return;
        }
        bridge.updatePendingLessonsStatus(ctx);
        notify(
          `Promoted "${res.topicKey}" to Skill ${res.skillRelPath} and muted auto_inject on the source memory card.`,
          "info",
        );
        return;
      }

      if (sub === "calibrate") {
        const msg = await runInSessionCalibration({ pi, ctx, bridge });
        bridge.updatePendingLessonsStatus(ctx);
        notify(msg, msg.startsWith("Calibrated") ? "info" : "warning");
        return;
      }

      if (sub === "sync") {
        const res = syncFromDisk(false);
        bridge.updatePendingLessonsStatus(ctx);
        notify(
          `memrec sync: upserted=${res.upserted}, deleted=${res.deleted}, unchanged=${res.skippedUnchanged}, errors=${res.errors.length}`,
          res.errors.length > 0 ? "warning" : "info",
        );
        return;
      }

      if (sub === "reindex") {
        const res = syncFromDisk(true);
        bridge.updatePendingLessonsStatus(ctx);
        notify(
          `memrec reindex: rebuilt ${res.upserted} card(s), deleted ${res.deleted}, errors=${res.errors.length}`,
          res.errors.length > 0 ? "warning" : "info",
        );
        return;
      }

      if (sub === "status") {
        bridge.refreshCalibration(ctx, false);
        const cur = bridge.getSnapshot();
        const cards = listEffectiveMemories(db, cur.repoId, {
          includeMuted: true,
        });
        const repoCount = cards.filter((c) => c.scope === "repo").length;
        const globalCount = cards.filter((c) => c.scope === "global").length;
        const mutedCount = cards.filter((c) => c.auto_inject === 0).length;
        const pendingCount = countPendingLessons(cur.storeRoot ?? cur.repoRoot);
        const handoffExists = fs.existsSync(path.join(cur.repoRoot, HANDOFF_REL_PATH));
        const calSummary = cur.calibration
          ? `AUROC=${cur.calibration.auroc.toFixed(3)}, riskBound=${cur.calibration.conformalTurnRiskBound.toFixed(4)}, schema=${cur.calibration.promptSchemaHash === PROMPT_SCHEMA_HASH ? "match" : "MISMATCH"}`
          : cur.effectiveMode === "lexical"
            ? cur.config.mode === "enforce"
              ? "not required (auto 0-RPC LEXICAL)"
              : "not required (0-RPC LEXICAL)"
            : "uncalibrated";
        notify(
          [
            `memrec status (${cur.repoId})`,
            `Mode: effective=${cur.effectiveMode.toUpperCase()} (configured=${cur.config.mode.toUpperCase()}) | Calibration: ${calSummary}`,
            `Cards: ${cards.length} total (${repoCount} repo, ${globalCount} global, ${mutedCount} muted) | maxInject=${cur.config.maxInject}`,
            `Pending lessons: ${pendingCount} | Pending handoff: ${handoffExists ? "yes" : "no"}`,
          ].join("\n"),
          "info",
        );
        return;
      }

      if (sub === "search") {
        const includeMuted = /(?:^|\s)--all(?:\s|$)/.test(rest);
        const query = rest.replace(/(?:^|\s)--all(?:\s|$)/g, " ").trim();
        if (!query) {
          notify("Usage: /memrec search <query> [--all]", "warning");
          return;
        }
        const { text } = searchFormatted(db, {
          query,
          includeMuted,
          limit: 10,
          verbose: false,
        });
        notify(text, "info");
        return;
      }

      if (sub === "mode") {
        let requested = rest.toLowerCase();
        if (!requested && interactiveTui) {
          const modeOptions = [
            `${snap.config.mode === "enforce" ? "ENFORCE (current)" : "enforce"} — enforce calibrated conformal gate (observe if uncalibrated)`,
            `${snap.config.mode === "lexical" ? "LEXICAL (current)" : "lexical"} — 0-RPC paths: + BM25F + cited-file recall (no classifier required)`,
            `${snap.config.mode === "observe" ? "OBSERVE (current)" : "observe"} — shadow-log only (no injection)`,
            `${snap.config.mode === "off" ? "OFF (current)" : "off"} — disable all automatic hooks and classifier calls`,
          ];
          const picked = await ctx.ui.select(
            `memrec mode (effective: ${snap.effectiveMode.toUpperCase()}):`,
            modeOptions,
          );
          if (!picked) return;
          requested = (picked.split(" ")[0] ?? "").toLowerCase();
        }
        if (
          requested !== "enforce" &&
          requested !== "lexical" &&
          requested !== "observe" &&
          requested !== "off"
        ) {
          notify(
            `Current mode: configured=${snap.config.mode.toUpperCase()}, effective=${snap.effectiveMode.toUpperCase()}. Usage: /memrec mode <enforce|lexical|observe|off>`,
            "info",
          );
          return;
        }
        const res = bridge.setMode(ctx, requested);
        bridge.updatePendingLessonsStatus(ctx);
        notify(
          `memrec mode set to "${requested.toUpperCase()}" -> effective mode: ${res.effectiveMode.toUpperCase()}${res.reason ? ` (${res.reason})` : ""}`,
          res.effectiveMode === requested
            ? "info"
            : "warning",
        );
        return;
      }

      if (sub === "forget") {
        let scope: MemoryScope | undefined;
        let topicKey = "";
        if (!rest && interactiveTui) {
          const cards = listEffectiveMemories(db, snap.repoId, {
            includeMuted: true,
          });
          if (cards.length === 0) {
            notify("No memory cards to forget.", "info");
            return;
          }
          const options = cards.map(
            (c) => `[${c.scope}:${c.kind}] ${c.topic_key} — ${c.title}`,
          );
          const picked = await ctx.ui.select("Forget which memory card?", options);
          if (!picked) return;
          const idx = options.indexOf(picked);
          const card = cards[idx];
          if (!card) return;
          const ok = await ctx.ui.confirm(
            `Delete "${card.topic_key}"?`,
            `Remove ${card.md_rel_display} from disk and SQLite?`,
          );
          if (!ok) return;
          topicKey = card.topic_key;
          scope = card.scope;
        } else {
          if (!rest) {
            notify("Usage: /memrec forget <topicKey> [--scope repo|global]", "warning");
            return;
          }
          const scopeMatch = rest.match(/--scope\s+(repo|global)\b/i);
          scope = scopeMatch
            ? (scopeMatch[1]!.toLowerCase() as MemoryScope)
            : undefined;
          topicKey = rest.replace(/--scope\s+(repo|global)\b/i, "").trim();
        }
        const res = forgetByTopicKey(db, ctx, topicKey, scope, true);
        if (!res.ok) {
          notify(res.message, res.reason === "delete_failed" ? "error" : "warning");
          return;
        }
        notify(res.message, "info");
        return;
      }

      notify(
        `Unknown /memrec subcommand "${sub}". Available: ${MEMORY_SUBCOMMANDS.join(", ")}`,
        "warning",
      );
    },
  });
}
