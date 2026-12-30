import crypto from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import {
  isSensitiveFilePath,
  normalizePosixPath,
  normalizeRepoRelativePath,
  redactSecretsAndPrivate,
  scrubSensitiveInlinePaths,
  type MemoryCitation,
} from "./verify.ts";

function scrubCardText(input: string): string {
  return scrubSensitiveInlinePaths(redactSecretsAndPrivate(input));
}

export { isSensitiveFilePath, redactSecretsAndPrivate } from "./verify.ts";

const GLOBAL_SCOPE_ID = "__global__";
export const DEFAULT_RRF_K = 60;
export const DEFAULT_PPR_ALPHA = 0.5;
export const DEFAULT_PPR_ITERS = 10;
export const AUTO_MUTE_IGNORED_STREAK = 5;

export type MemoryScope = "repo" | "global";
export type MemoryKind = "constraint" | "root_cause" | "dead_end";

interface SqliteRunResult {
  changes: number;
  lastInsertRowid: number;
}

interface SqliteStatement<TRow = Record<string, unknown>> {
  run(...params: unknown[]): SqliteRunResult;
  get(...params: unknown[]): TRow | undefined;
  all(...params: unknown[]): TRow[];
}

export interface SqliteDatabase {
  readonly runtime: "bun" | "node";
  readonly path: string;
  exec(sql: string): void;
  prepare<TRow = Record<string, unknown>>(sql: string): SqliteStatement<TRow>;
  transaction<T>(fn: () => T): T;
  close(): void;
  readonly mutationVersion: number;
  bumpMutationVersion(): void;
}

interface CanonicalRepoInfo {
  repoId: string;
  repoRoot: string;
  commonRoot?: string;
}

interface ParsedMemoryCard {
  topic_key: string;
  scope: MemoryScope;
  kind: MemoryKind;
  title: string;
  content: string;
  details: string;
  symbols: string[];
  links: string[];
  supersedes?: string;
  citations: MemoryCitation[];
  paths?: string[];
  auto_inject: boolean;
  updated_at: number;
}

interface SaveMemoryInput {
  repoId: string;
  repoRoot: string;
  globalDir?: string;
  scope: MemoryScope;
  topicKey: string;
  kind: MemoryKind;
  title: string;
  content: string;
  details?: string;
  symbols?: readonly string[];
  links?: readonly string[];
  supersedes?: string;
  citations?: readonly MemoryCitation[];
  paths?: readonly string[];
  autoInject?: boolean;
  updatedAt?: number;
}

export interface SavedMemoryRecord {
  id: number;
  scope_id: string;
  scope: MemoryScope;
  topic_key: string;
  md_abs_path: string;
  md_rel_display: string;
  md_mtime_ms: number;
  kind: MemoryKind;
  title: string;
  content: string;
  has_details: 0 | 1;
  symbols: string[];
  links: string[];
  citations: MemoryCitation[];
  paths?: string[];
  used_count: number;
  ignored_streak: number;
  auto_inject: 0 | 1;
  updated_at: number;
}

interface MemoryDetailsResult {
  card: SavedMemoryRecord;
  details: string;
  linkedCards: SavedMemoryRecord[];
}

interface SyncMarkdownOptions {
  repoId: string;
  repoRoot: string;
  globalDir?: string;
  force?: boolean;
}

interface SyncMarkdownResult {
  upserted: number;
  deleted: number;
  skippedUnchanged: number;
  errors: Array<{ file: string; reason: string }>;
}

interface RecallQuery {
  repoId: string;
  repoRoot?: string;
  cwd?: string;
  prompt: string;
  rrfK?: number;
  pprAlpha?: number;
  pprIters?: number;
  activeFiles?: readonly string[];
  promptFiles?: ReadonlySet<string>;
  excludeIds?: ReadonlyArray<number> | ReadonlySet<number>;
  includeMuted?: boolean;
  limit?: number;
  pruneLexicalTail?: boolean;
}

export interface RecallCandidate {
  id: number;
  scope_id: string;
  scope: MemoryScope;
  topic_key: string;
  md_abs_path: string;
  md_rel_display: string;
  kind: MemoryKind;
  title: string;
  content: string;
  has_details: 0 | 1;
  symbols: string[];
  links: string[];
  citations: MemoryCitation[];
  paths?: string[];
  used_count: number;
  ignored_streak: number;
  auto_inject: 0 | 1;
  updated_at: number;
  score: number;
  rrfScore: number;
  bm25Rank?: number;
  bm25Score?: number;
  fileScore?: number;
  pprScore?: number;
}

interface AssociativePprInput {
  repoId: string;
  repoRoot?: string;
  prompt: string;
  activeFiles?: readonly string[];
  primarySeeds?: ReadonlyArray<{ id: number; normScore: number }>;
  excludeIds?: ReadonlyArray<number> | ReadonlySet<number>;
  includeMuted?: boolean;
  pprAlpha?: number;
  pprIters?: number;
}

interface AssociativePprResult {
  scoresById: Map<number, number>;
  ranked: Array<{ id: number; score: number }>;
  nodeCount: number;
  edgeCount: number;
}

type ValidationResult =
  | { ok: true }
  | { ok: false; reason: string };

interface RawSqliteStatement {
  run(...params: unknown[]): { changes?: number | bigint; lastInsertRowid?: number | bigint } | void;
  get(...params: unknown[]): unknown;
  all(...params: unknown[]): unknown[];
  finalize?(): void;
}

interface RawSqliteDatabase {
  exec(sql: string): void;
  prepare(sql: string): RawSqliteStatement;
  close(): void;
}

interface MemoryRow {
  id: number;
  scope_id: string;
  topic_key: string;
  md_abs_path: string;
  md_rel_display: string;
  md_mtime_ms: number;
  kind: MemoryKind;
  title: string;
  content: string;
  has_details: number;
  symbols_json: string;
  links_json: string;
  citations_json: string;
  paths_json: string;
  used_count: number;
  ignored_streak: number;
  auto_inject: number;
  updated_at: number;
}

export const MAX_PURE_LEXICAL_AUTO_CANDIDATES = 3;

const PROMPT_FILE_PATH_RE =
  /(?:^|[\s"'`(\[])((?:[A-Za-z0-9_.-]+[\\/])*[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,10})(?=$|[\s"'`),;:?!\]]|\.(?=$|[\s"'`),;:?!\]]))/g;

export const HUB_MANIFEST_BASENAMES: ReadonlySet<string> = new Set([
  "package.json",
  "package-lock.json",
  "pnpm-lock.yaml",
  "bun.lock",
  "bun.lockb",
  "tsconfig.json",
  "tsconfig.base.json",
  "jsconfig.json",
  "pyproject.toml",
  "cargo.toml",
  "go.mod",
  "makefile",
  "gnumakefile",
  "justfile",
]);

export function extractExplicitExistingPromptFiles(
  prompt: string,
  repoRoot: string | undefined,
  cwd?: string,
): Set<string> {
  const out = new Set<string>();
  if (!repoRoot || !prompt) return out;
  const resolvedRoot = path.resolve(repoRoot);
  const resolvedCwd = cwd ? path.resolve(cwd) : resolvedRoot;
  for (const match of prompt.matchAll(PROMPT_FILE_PATH_RE)) {
    const raw = match[1];
    if (!raw) continue;
    let rel: string | null = null;
    if (!path.isAbsolute(raw) && resolvedCwd !== resolvedRoot) {
      const cwdCandidate = path.resolve(resolvedCwd, raw);
      const cwdRel = normalizeRepoRelativePath(resolvedRoot, cwdCandidate);
      if (cwdRel && !isSensitiveFilePath(cwdRel)) {
        try {
          if (fs.statSync(path.resolve(resolvedRoot, cwdRel)).isFile()) {
            rel = cwdRel;
          }
        } catch {
          // fall back to repoRoot check below
        }
      }
    }
    if (!rel) {
      rel = normalizeRepoRelativePath(resolvedRoot, raw);
    }
    if (!rel || isSensitiveFilePath(rel)) continue;
    const relLower = rel.toLowerCase();
    const base = path.posix.basename(relLower);
    if (HUB_MANIFEST_BASENAMES.has(base)) continue;
    try {
      const abs = path.resolve(resolvedRoot, rel);
      if (fs.statSync(abs).isFile()) {
        out.add(relLower);
      }
    } catch {
      // non-existent path token (e.g. version string or dotted identifier)
    }
  }
  return out;
}

interface CachedCard {
  id: number;
  scope_id: string;
  scope: MemoryScope;
  topic_key: string;
  md_abs_path: string;
  md_rel_display: string;
  kind: MemoryKind;
  title: string;
  content: string;
  has_details: 0 | 1;
  symbols: string[];
  links: string[];
  citations: MemoryCitation[];
  paths: string[];
  indexedTokens: ReadonlySet<string>;
  used_count: number;
  ignored_streak: number;
  auto_inject: 0 | 1;
  updated_at: number;
}

interface CompiledPathGlobEntry {
  cardIdx: number;
  pattern: string;
  regex: RegExp;
  specificity: number;
}

interface RepoIndexCache {
  key: string;
  mutationVersion: number;
  dataVersion: number;
  cards: CachedCard[];
  idToCardIdx: Map<number, number>;
  // Direct file & symbol inverted maps for Leg 2
  fileToCards: Map<string, Int32Array>;
  symbolToCards: Map<string, Int32Array>;
  tokenDocFreq: Map<string, number>;
  symbolDocFreq: Map<string, number>;
  // Precompiled repo-card `paths:` glob matchers for deterministic File-JIT
  pathGlobEntries: CompiledPathGlobEntry[];
  cardPathRegexes: RegExp[][];
  // CSR bipartite graph: [0..Nc-1] = cards, [Nc..Nc+Nf-1] = features
  numCards: number;
  numFeatures: number;
  numNodes: number;
  edgeCount: number;
  featureKeyToIdx: Map<string, number>;
  featFreq: Int32Array;
  rowPtr: Int32Array;
  colIdx: Int32Array;
  edgeWeight: Float64Array;
  invDeg: Float64Array;
  danglingNodes: Int32Array;
  // Reusable PPR scratch buffers (0 allocations per query)
  pprR: Float64Array;
  pprX: Float64Array;
  pprNext: Float64Array;
  pprRIndices: Int32Array;
  // Prepared FTS5 statement cached per DB
  ftsStmt: SqliteStatement<{ id: number; rank_score: number }>;
}

const require = createRequire(import.meta.url);
const indexCaches = new WeakMap<SqliteDatabase, Map<string, RepoIndexCache>>();

const MEMORY_ROW_COLUMNS =
  "id, scope_id, topic_key, md_abs_path, md_rel_display, md_mtime_ms, kind, title, content, has_details, symbols_json, links_json, citations_json, paths_json, used_count, ignored_streak, auto_inject, updated_at";

const SCHEMA_DDL = `
CREATE TABLE IF NOT EXISTS memories (
  id              INTEGER PRIMARY KEY,
  scope_id        TEXT NOT NULL,
  topic_key       TEXT NOT NULL COLLATE NOCASE,
  md_abs_path     TEXT NOT NULL,
  md_rel_display  TEXT NOT NULL,
  md_mtime_ms     INTEGER NOT NULL,
  kind            TEXT NOT NULL CHECK (kind IN ('constraint', 'root_cause', 'dead_end')),
  title           TEXT NOT NULL,
  content         TEXT NOT NULL,
  has_details     INTEGER NOT NULL DEFAULT 0 CHECK (has_details IN (0, 1)),
  symbols_json    TEXT NOT NULL DEFAULT '[]',
  links_json      TEXT NOT NULL DEFAULT '[]',
  citations_json  TEXT NOT NULL DEFAULT '[]',
  paths_json      TEXT NOT NULL DEFAULT '[]',
  used_count      INTEGER NOT NULL DEFAULT 0,
  ignored_streak  INTEGER NOT NULL DEFAULT 0,
  auto_inject     INTEGER NOT NULL DEFAULT 1 CHECK (auto_inject IN (0, 1)),
  updated_at      INTEGER NOT NULL,
  last_used_session_id TEXT NOT NULL DEFAULT '',
  UNIQUE(scope_id, topic_key)
);

CREATE TABLE IF NOT EXISTS memory_links (
  from_id       INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  to_topic_key  TEXT NOT NULL COLLATE NOCASE,
  PRIMARY KEY (from_id, to_topic_key)
);
CREATE INDEX IF NOT EXISTS idx_memory_links_target ON memory_links(to_topic_key);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
  title_tok, symbols_tok, body_tok,
  tokenize = "unicode61 remove_diacritics 1 tokenchars '-_./'"
);
`;

export function openSqlite(dbPath: string): SqliteDatabase {
  if (dbPath !== ":memory:") {
    fs.mkdirSync(path.dirname(path.resolve(dbPath)), { recursive: true });
  }

  const isBun =
    typeof (globalThis as { Bun?: unknown }).Bun !== "undefined" ||
    Boolean(process.versions.bun);

  let rawDb: RawSqliteDatabase;
  const runtime: "bun" | "node" = isBun ? "bun" : "node";

  if (isBun) {
    const bunSqlite = require("bun:sqlite") as {
      Database: new (filename: string) => RawSqliteDatabase;
    };
    rawDb = new bunSqlite.Database(dbPath);
  } else {
    const nodeSqlite = require("node:sqlite") as {
      DatabaseSync: new (filename: string) => RawSqliteDatabase;
    };
    rawDb = new nodeSqlite.DatabaseSync(dbPath);
  }

  rawDb.exec(`
    PRAGMA busy_timeout = 3000;
    PRAGMA journal_mode = WAL;
    PRAGMA synchronous = NORMAL;
    PRAGMA foreign_keys = ON;
  `);
  rawDb.exec(SCHEMA_DDL);

  const readMemoryColumns = (): Array<{ name?: string }> => {
    const stmt = rawDb.prepare("PRAGMA table_info(memories)");
    try {
      return stmt.all() as Array<{ name?: string }>;
    } finally {
      try {
        stmt.finalize?.();
      } catch {
        // ignore close/finalize errors on fallback runtimes
      }
    }
  };
  const cols = readMemoryColumns();
  if (!cols.some((c) => c.name === "last_used_session_id")) {
    try {
      rawDb.exec(
        `ALTER TABLE memories ADD COLUMN last_used_session_id TEXT NOT NULL DEFAULT ''`,
      );
    } catch (err) {
      if (!readMemoryColumns().some((c) => c.name === "last_used_session_id")) {
        throw err;
      }
    }
  }
  if (!cols.some((c) => c.name === "paths_json")) {
    try {
      rawDb.exec(
        `ALTER TABLE memories ADD COLUMN paths_json TEXT NOT NULL DEFAULT '[]'`,
      );
    } catch (err) {
      if (!readMemoryColumns().some((c) => c.name === "paths_json")) {
        throw err;
      }
    }
  }
  try {
    for (const legacyCol of ["embedding_blob", "embedding_model"]) {
      if (cols.some((c) => c.name === legacyCol)) {
        rawDb.exec(`ALTER TABLE memories DROP COLUMN ${legacyCol}`);
      }
    }
  } catch {
    // fail-open if an older SQLite build blocks DROP COLUMN; MEMORY_ROW_COLUMNS still skips legacy columns
  }

  let mutationVersion = 1;
  let txDepth = 0;
  const stmtCache = new Map<string, RawSqliteStatement>();

  const wrapper: SqliteDatabase = {
    runtime,
    path: dbPath,
    get mutationVersion() {
      return mutationVersion;
    },
    bumpMutationVersion() {
      mutationVersion += 1;
    },
    exec(sql: string) {
      rawDb.exec(sql);
    },
    prepare<TRow = Record<string, unknown>>(sql: string): SqliteStatement<TRow> {
      let stmt = stmtCache.get(sql);
      if (!stmt) {
        stmt = rawDb.prepare(sql);
        stmtCache.set(sql, stmt);
      }
      const cachedStmt = stmt;
      return {
        run(...params: unknown[]): SqliteRunResult {
          const res = cachedStmt.run(...params);
          return {
            changes: Number(res?.changes ?? 0),
            lastInsertRowid: Number(res?.lastInsertRowid ?? 0),
          };
        },
        get(...params: unknown[]): TRow | undefined {
          const row = cachedStmt.get(...params);
          return (row ?? undefined) as TRow | undefined;
        },
        all(...params: unknown[]): TRow[] {
          return cachedStmt.all(...params) as TRow[];
        },
      };
    },
    transaction<T>(fn: () => T): T {
      const sp = txDepth > 0 ? `sp_${txDepth}` : null;
      txDepth += 1;
      rawDb.exec(sp ? `SAVEPOINT ${sp}` : "BEGIN IMMEDIATE");
      try {
        const result = fn();
        rawDb.exec(sp ? `RELEASE SAVEPOINT ${sp}` : "COMMIT");
        return result;
      } catch (err) {
        try {
          rawDb.exec(sp ? `ROLLBACK TO SAVEPOINT ${sp}` : "ROLLBACK");
        } catch {
          // ignore secondary rollback failure
        }
        throw err;
      } finally {
        txDepth -= 1;
      }
    },
    close() {
      indexCaches.delete(wrapper);
      for (const stmt of stmtCache.values()) {
        try {
          stmt.finalize?.();
        } catch {
          // ignore already finalized statements
        }
      }
      stmtCache.clear();
      rawDb.close();
    },
  };

  return wrapper;
}

function sanitizeSlug(raw: string, maxLen = 32): string {
  const cleaned = raw
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, "-")
    .replace(/-{2,}/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, maxLen)
    .replace(/-+$/g, "");
  return cleaned || "repo";
}

function normalizeGitOriginUrl(rawUrl: string): { canonical: string; slugHint: string } {
  const trimmed = rawUrl.trim();
  // SCP-style SSH: git@github.com:org/repo.git
  const scpMatch = trimmed.match(/^(?:[^@\s]+@)?([A-Za-z0-9.-]+):([^/].*)$/);
  if (scpMatch && !/^[a-zA-Z]:[\\/]/.test(trimmed) && !trimmed.includes("://")) {
    const host = scpMatch[1].toLowerCase();
    const repoPath = scpMatch[2]
      .replaceAll("\\", "/")
      .replace(/^\/+|\/+$/g, "")
      .replace(/\.git$/i, "");
    const canonical = `${host}/${repoPath}`;
    const slugHint = repoPath.split("/").filter(Boolean).at(-1) ?? host;
    return { canonical, slugHint };
  }

  // Standard URL: https://..., ssh://..., git://...
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(trimmed)) {
    try {
      const parsed = new URL(trimmed);
      const host = parsed.hostname.toLowerCase();
      const port = parsed.port ? `:${parsed.port}` : "";
      const pathname = parsed.pathname
        .replace(/^\/+|\/+$/g, "")
        .replace(/\.git$/i, "");
      const canonical = `${host}${port}/${pathname}`;
      const slugHint = pathname.split("/").filter(Boolean).at(-1) ?? host;
      return { canonical, slugHint };
    } catch {
      // fall through to path normalization
    }
  }

  const normPath = trimmed
    .replaceAll("\\", "/")
    .replace(/\/+$/g, "")
    .replace(/\.git$/i, "");
  const canonical = process.platform === "win32" ? normPath.toLowerCase() : normPath;
  const slugHint = normPath.split("/").filter(Boolean).at(-1) ?? "repo";
  return { canonical, slugHint };
}

function readGitOriginUrl(gitConfigPath: string): string | null {
  let text: string;
  try {
    text = fs.readFileSync(gitConfigPath, "utf8");
  } catch {
    return null;
  }

  let inOriginSection = false;
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#") || line.startsWith(";")) continue;
    if (line.startsWith("[")) {
      inOriginSection = /^\[remote\s+"origin"\]$/i.test(line);
      continue;
    }
    if (inOriginSection) {
      const match = line.match(/^url\s*=\s*(.+)$/i);
      if (match) {
        return match[1].trim();
      }
    }
  }
  return null;
}

function safeRealpath(targetPath: string): string {
  try {
    return fs.realpathSync(targetPath);
  } catch {
    return path.resolve(targetPath);
  }
}

function pathCompareKey(targetPath: string): string {
  const resolved = path.resolve(targetPath);
  return process.platform === "win32" ? resolved.toLowerCase() : resolved;
}

export function resolveCanonicalRepo(cwd: string): CanonicalRepoInfo {
  const gitDirs = resolveGitDirsForRoot(cwd);
  const finalRepoRoot = gitDirs?.repoRoot ?? path.resolve(cwd);
  const commonGitDir = gitDirs?.commonGitDir ?? null;
  let identitySeed: string;
  let slugHint: string;

  if (commonGitDir) {
    const originUrl = readGitOriginUrl(path.join(commonGitDir, "config"));
    if (originUrl) {
      const norm = normalizeGitOriginUrl(originUrl);
      identitySeed = `origin:${norm.canonical}`;
      slugHint = norm.slugHint;
    } else {
      const realCommon = safeRealpath(commonGitDir).replaceAll("\\", "/");
      identitySeed =
        process.platform === "win32"
          ? `gitdir:${realCommon.toLowerCase()}`
          : `gitdir:${realCommon}`;
      const base = path.basename(realCommon);
      slugHint =
        base === ".git"
          ? path.basename(path.dirname(realCommon))
          : base.replace(/\.git$/i, "");
    }
  } else {
    const realRoot = safeRealpath(finalRepoRoot).replaceAll("\\", "/");
    identitySeed =
      process.platform === "win32"
        ? `dir:${realRoot.toLowerCase()}`
        : `dir:${realRoot}`;
    slugHint = path.basename(realRoot);
  }

  const slug = sanitizeSlug(slugHint, 32);
  const hash8 = crypto
    .createHash("sha256")
    .update(identitySeed)
    .digest("hex")
    .slice(0, 8);

  let commonRoot: string | undefined;
  if (commonGitDir && path.basename(commonGitDir) === ".git") {
    const candidateCommon = path.dirname(commonGitDir);
    const normCommon = safeRealpath(candidateCommon).replaceAll("\\", "/");
    const normRepo = safeRealpath(finalRepoRoot).replaceAll("\\", "/");
    const same =
      process.platform === "win32"
        ? normCommon.toLowerCase() === normRepo.toLowerCase()
        : normCommon === normRepo;
    if (!same) {
      commonRoot = candidateCommon;
    }
  }

  return {
    repoId: `repo_${slug}__${hash8}`,
    repoRoot: finalRepoRoot,
    ...(commonRoot ? { commonRoot } : {}),
  };
}

const PI_RUNTIME_GITIGNORE_CONTENT = [
  "# pi-memory-recommender derived/ephemeral runtime state",
  "memory.sqlite*",
  "memrec-decisions*.jsonl",
  "handoff.md",
  "handoff.consumed.md",
  ".handoff.claim.*.tmp",
  "memories/.pending-lessons.jsonl",
  "memories/.pending-lessons*.lock*",
  "",
].join("\n");

/**
 * Writes a self-contained `<rootDir>/.pi/.gitignore` ignoring only derived or
 * ephemeral runtime files while keeping `memories/*.md`, `skills/`, and config
 * trackable. Never overwrites an existing `.pi/.gitignore` or touches root `.gitignore`.
 */
export function ensurePiRuntimeGitignore(rootDir: string): boolean {
  try {
    const piDir = path.join(rootDir, ".pi");
    const gitignorePath = path.join(piDir, ".gitignore");
    if (fs.existsSync(gitignorePath)) return false;
    writeFileAtomicSync(gitignorePath, PI_RUNTIME_GITIGNORE_CONTENT);
    return true;
  } catch {
    return false;
  }
}

function resolveGitDirsForRoot(
  startPath: string,
): { repoRoot: string; gitDir: string; commonGitDir: string } | null {
  let current = path.resolve(startPath);
  try {
    const stat = fs.statSync(current);
    if (!stat.isDirectory()) {
      current = path.dirname(current);
    }
  } catch {
    // keep resolved root
  }

  while (true) {
    const dotGitPath = path.join(current, ".git");
    try {
      const stat = fs.statSync(dotGitPath);
      if (stat.isDirectory()) {
        let commonGitDir = dotGitPath;
        const commondirFile = path.join(dotGitPath, "commondir");
        if (fs.existsSync(commondirFile)) {
          const relCommon = fs.readFileSync(commondirFile, "utf8").trim();
          if (relCommon) {
            commonGitDir = path.resolve(dotGitPath, relCommon);
          }
        }
        return { repoRoot: current, gitDir: dotGitPath, commonGitDir };
      }
      if (stat.isFile()) {
        const content = fs.readFileSync(dotGitPath, "utf8");
        const match = content.match(/^gitdir:\s*(.+)$/mi);
        if (match) {
          const gitDir = path.resolve(current, match[1].trim());
          let commonGitDir = gitDir;
          const commondirFile = path.join(gitDir, "commondir");
          if (fs.existsSync(commondirFile)) {
            const relCommon = fs.readFileSync(commondirFile, "utf8").trim();
            if (relCommon) {
              commonGitDir = path.resolve(gitDir, relCommon);
            }
          }
          return { repoRoot: current, gitDir, commonGitDir };
        }
      }
    } catch {
      // keep walking up
    }
    const parent = path.dirname(current);
    if (parent === current) return null;
    current = parent;
  }
}

function gitRefExistsInCommonDir(commonGitDir: string, refPath: string): boolean {
  const normRef = refPath.replaceAll("\\", "/").replace(/^\/+/, "");
  try {
    if (fs.statSync(path.join(commonGitDir, ...normRef.split("/"))).isFile()) {
      return true;
    }
  } catch {
    // fall through to packed-refs
  }
  try {
    const packedPath = path.join(commonGitDir, "packed-refs");
    if (!fs.existsSync(packedPath)) return false;
    const content = fs.readFileSync(packedPath, "utf8");
    for (const rawLine of content.split(/\r?\n/)) {
      const line = rawLine.trim();
      if (!line || line.startsWith("#") || line.startsWith("^")) continue;
      const spaceIdx = line.indexOf(" ");
      if (spaceIdx > 0 && line.slice(spaceIdx + 1).trim() === normRef) {
        return true;
      }
    }
  } catch {
    // fail-open
  }
  return false;
}

/**
 * Reads the current git branch name (or `detached@<sha7>`) in pure `node:fs`
 * with zero subprocesses. Works for both regular clones and linked worktrees.
 */
export function readGitBranchName(repoRoot: string): string | undefined {
  const dirs = resolveGitDirsForRoot(repoRoot);
  if (!dirs) return undefined;
  try {
    const headRaw = fs.readFileSync(path.join(dirs.gitDir, "HEAD"), "utf8").trim();
    if (!headRaw) return undefined;
    const refMatch = headRaw.match(/^ref:\s*refs\/heads\/(.+)$/i);
    if (refMatch) return refMatch[1]!.trim() || undefined;
    if (/^[0-9a-f]{40,64}$/i.test(headRaw)) {
      return `detached@${headRaw.slice(0, 7).toLowerCase()}`;
    }
  } catch {
    // fail-open
  }
  return undefined;
}

/**
 * Resolves the repo's default branch ref (`origin/<name>`, `main`, or `master`)
 * in pure `node:fs` with zero subprocesses.
 */
export function readDefaultGitBranchRef(repoRoot: string): string | undefined {
  const dirs = resolveGitDirsForRoot(repoRoot);
  if (!dirs) return undefined;
  try {
    const originHeadPath = path.join(
      dirs.commonGitDir,
      "refs",
      "remotes",
      "origin",
      "HEAD",
    );
    if (fs.existsSync(originHeadPath)) {
      const raw = fs.readFileSync(originHeadPath, "utf8").trim();
      const match = raw.match(/^ref:\s*refs\/remotes\/origin\/(.+)$/i);
      if (match) {
        const name = match[1]!.trim();
        if (name) {
          if (gitRefExistsInCommonDir(dirs.commonGitDir, `refs/remotes/origin/${name}`)) {
            return `origin/${name}`;
          }
          if (gitRefExistsInCommonDir(dirs.commonGitDir, `refs/heads/${name}`)) {
            return name;
          }
        }
      }
    }
  } catch {
    // fall through to local main/master
  }
  for (const candidate of ["main", "master"] as const) {
    if (gitRefExistsInCommonDir(dirs.commonGitDir, `refs/heads/${candidate}`)) {
      return candidate;
    }
    if (gitRefExistsInCommonDir(dirs.commonGitDir, `refs/remotes/origin/${candidate}`)) {
      return `origin/${candidate}`;
    }
  }
  return undefined;
}

const MAX_TOKEN_LEN = 128;
const HAS_ALNUM_RE = /[\p{L}\p{N}]/u;
const CLEAN_EXACT_TOKEN_RE = /^[\p{L}\p{N}_./:-]+$/u;

function splitIdentifierParts(raw: string): string[] {
  const parts: string[] = [];
  for (const exprChunk of raw.split(/[^\p{L}\p{N}_./-]+/u)) {
    const trimmed = exprChunk
      .replace(/^[^\p{L}\p{N}\-_/]+/u, "")
      .replace(/[^\p{L}\p{N}_/-]+$/u, "");
    if (!trimmed) continue;
    const lowerChunk = trimmed.toLowerCase();
    if (
      lowerChunk.length >= 2 &&
      lowerChunk.length <= MAX_TOKEN_LEN &&
      HAS_ALNUM_RE.test(lowerChunk)
    ) {
      parts.push(lowerChunk);
    }
    for (const seg of trimmed.split(/[/:._\-]+/)) {
      if (!seg) continue;
      const lowerSeg = seg.toLowerCase();
      if (
        lowerSeg.length >= 2 &&
        lowerSeg.length <= MAX_TOKEN_LEN &&
        HAS_ALNUM_RE.test(lowerSeg)
      ) {
        parts.push(lowerSeg);
      }
      const camelSplit = seg
        .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
        .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")
        .split(/\s+/);
      if (camelSplit.length > 1) {
        for (const piece of camelSplit) {
          const lower = piece.toLowerCase();
          if (
            lower.length >= 2 &&
            lower.length <= MAX_TOKEN_LEN &&
            HAS_ALNUM_RE.test(lower)
          ) {
            parts.push(lower);
          }
        }
      }
    }
  }
  return parts;
}

function extractTokensList(input: string, maxTokens = 4096): string[] {
  if (!input) return [];
  const normalized = input.replaceAll("\u0000", " ").replaceAll("\\", "/");
  const out: string[] = [];
  const seen = new Set<string>();

  const pushUnique = (tok: string): boolean => {
    if (out.length >= maxTokens) return false;
    if (seen.has(tok)) return true;
    seen.add(tok);
    out.push(tok);
    return true;
  };

  for (const rawChunk of normalized.split(/\s+/)) {
    if (!rawChunk || out.length >= maxTokens) break;
    // Drop hostile oversized unbroken tokens BEFORE running cleanup regexes
    if (rawChunk.length > MAX_TOKEN_LEN * 2) {
      continue;
    }
    // Strip boundary punctuation while keeping leading '-' (for flags like --ctx-checkpoints / -c)
    // and internal path/flag/identifier characters (- _ . / :).
    // Strip trailing '.' too so sentence-ending periods (e.g. "`scripts/foo.mjs`.") cannot trap closing quotes/backticks.
    const cleaned = rawChunk
      .replace(/^[^\p{L}\p{N}\-_/]+/u, "")
      .replace(/[^\p{L}\p{N}_/-]+$/u, "");

    if (!cleaned || cleaned.length > MAX_TOKEN_LEN) {
      continue;
    }

    const lowerExact = cleaned.toLowerCase();
    if (
      lowerExact.length >= 2 &&
      lowerExact.length <= MAX_TOKEN_LEN &&
      HAS_ALNUM_RE.test(lowerExact) &&
      CLEAN_EXACT_TOKEN_RE.test(lowerExact)
    ) {
      if (!pushUnique(lowerExact)) break;
    }

    // Preserve path filename/extension forms (e.g. start.ps1) and sub-tokens
    if (cleaned.includes("/")) {
      const segments = cleaned.split("/").filter(Boolean);
      for (const seg of segments) {
        if (out.length >= maxTokens) break;
        const lowerSeg = seg.toLowerCase();
        if (
          lowerSeg.length >= 2 &&
          lowerSeg.length <= MAX_TOKEN_LEN &&
          HAS_ALNUM_RE.test(lowerSeg) &&
          CLEAN_EXACT_TOKEN_RE.test(lowerSeg)
        ) {
          pushUnique(lowerSeg);
        }
      }
    }

    const subTokens = splitIdentifierParts(cleaned);
    for (const sub of subTokens) {
      if (!pushUnique(sub)) break;
    }
  }

  return out;
}

export function tokenizeCodeAndText(input: string): string {
  return extractTokensList(input).join(" ");
}

const SINGLE_TOKEN_GENERIC_NOUNS: ReadonlySet<string> = new Set([
  "cache",
  "worker",
  "status",
  "packet",
  "retry",
  "sort",
  "config",
  "error",
  "build",
  "server",
  "client",
  "query",
  "index",
  "state",
  "store",
  "table",
  "field",
  "value",
  "model",
  "token",
  "event",
  "queue",
  "batch",
  "frame",
  "limit",
  "count",
  "debug",
  "style",
  "order",
  "logic",
  "format",
  "handler",
  "parser",
  "helper",
  "runner",
  "script",
  "module",
  "plugin",
  "memory",
  "metric",
  "logger",
  "schema",
  "router",
  "render",
  "layout",
  "header",
  "footer",
  "filter",
  "search",
  "branch",
  "commit",
  "stream",
  "buffer",
  "socket",
  "thread",
  "signal",
  "cursor",
  "window",
  "target",
  "source",
  "output",
  "result",
  "option",
  "object",
  "string",
  "number",
  "record",
  "method",
  "policy",
  "budget",
  "ledger",
  "prompt",
  "answer",
  "report",
]);

const STAGE1_AUTO_STOPWORDS: ReadonlySet<string> = new Set([
  // English function words and prepositions
  "a",
  "an",
  "the",
  "in",
  "on",
  "at",
  "to",
  "for",
  "of",
  "with",
  "by",
  "from",
  "as",
  "is",
  "are",
  "be",
  "was",
  "were",
  "or",
  "and",
  "not",
  "no",
  "so",
  "if",
  "it",
  "its",
  "that",
  "this",
  "these",
  "those",
  "into",
  "via",
  "over",
  "after",
  "before",
  "under",
  "up",
  "out",
  "all",
  "any",
  "only",
  "also",
  "then",
  "than",
  "when",
  "where",
  "which",
  "who",
  "how",
  "can",
  "should",
  "must",
  "will",
  "would",
  "may",
  "might",
  "do",
  "does",
  "did",
  "done",
  "has",
  "have",
  "had",
  "inside",
  "outside",
  "without",
  "within",
  "between",
  "across",
  "during",
  "through",
  "against",
  "around",
  "properly",
  "correctly",
  // Guardrail template words & generic coding prompt verbs
  "avoid",
  "instead",
  "because",
  "prefer",
  "never",
  "always",
  "update",
  "fix",
  "implement",
  "add",
  "change",
  "modify",
  "make",
  "ensure",
  "check",
  "verify",
  "pass",
  "passes",
  "passing",
  "fail",
  "fails",
  "failing",
  "return",
  "returns",
  "returning",
  "export",
  "exports",
  "use",
  "using",
  "used",
  "run",
  "running",
  "write",
  "edit",
  "read",
  "create",
  "handle",
  "support",
  "keep",
  "set",
  // Bare generic directory segments & bare file extensions
  "src",
  "lib",
  "app",
  "pkg",
  "cmd",
  "internal",
  "scripts",
  "script",
  "utils",
  "helpers",
  "ts",
  "tsx",
  "js",
  "jsx",
  "mjs",
  "cjs",
  "py",
  "rs",
  "go",
  "java",
  "kt",
  "cpp",
  "hpp",
  "md",
  "txt",
  "yml",
  "yaml",
  "node",
]);

/**
 * Returns true when an original (pre-split) non-stopword prompt token is a
 * compound code/CLI identifier containing an internal `.`, `/`, `_`, `-`, `:`
 * (or leading `--` CLI flag) or an original camelCase / mixed-case transition
 * before lowercasing.
 */
export function isCompoundTechnicalToken(tok: string): boolean {
  const trimmed = tok
    .trim()
    .replace(/^[^\p{L}\p{N}\-_/]+/u, "")
    .replace(/[^\p{L}\p{N}_/-]+$/u, "");
  if (trimmed.length < 2) return false;
  const lower = trimmed.toLowerCase();
  if (STAGE1_AUTO_STOPWORDS.has(lower)) return false;
  if (/^--[\p{L}\p{N}]/u.test(trimmed)) return true;
  if (/[\p{L}\p{N}][._/:-]+[\p{L}\p{N}]/u.test(trimmed)) return true;
  if (/[a-z0-9][A-Z]/.test(trimmed)) return true;
  if (/[A-Z]{2,}[a-z]/.test(trimmed)) return true;
  return false;
}

export function extractCompoundPromptTokens(input: string, maxTokens = 64): Set<string> {
  const out = new Set<string>();
  if (!input) return out;
  const normalized = input.replaceAll("\u0000", " ").replaceAll("\\", "/");
  const addIfCompound = (candidate: string) => {
    if (out.size >= maxTokens) return;
    if (!isCompoundTechnicalToken(candidate)) return;
    const lower = candidate.toLowerCase();
    if (
      lower.length >= 2 &&
      lower.length <= MAX_TOKEN_LEN &&
      HAS_ALNUM_RE.test(lower) &&
      CLEAN_EXACT_TOKEN_RE.test(lower) &&
      !STAGE1_AUTO_STOPWORDS.has(lower)
    ) {
      out.add(lower);
    }
  };

  for (const rawChunk of normalized.split(/\s+/)) {
    if (!rawChunk || out.size >= maxTokens) break;
    if (rawChunk.length > MAX_TOKEN_LEN * 2) continue;
    const cleaned = rawChunk
      .replace(/^[^\p{L}\p{N}\-_/]+/u, "")
      .replace(/[^\p{L}\p{N}_/-]+$/u, "");
    if (!cleaned || cleaned.length > MAX_TOKEN_LEN) continue;

    if (CLEAN_EXACT_TOKEN_RE.test(cleaned)) {
      addIfCompound(cleaned);
      if (cleaned.includes("/")) {
        for (const seg of cleaned.split("/")) {
          if (seg) addIfCompound(seg);
        }
      }
    }

    for (const exprChunk of cleaned.split(/[^\p{L}\p{N}_./:-]+/u)) {
      if (!exprChunk) continue;
      const exprTrim = exprChunk
        .replace(/^[^\p{L}\p{N}\-_/]+/u, "")
        .replace(/[^\p{L}\p{N}_/-]+$/u, "");
      if (!exprTrim) continue;
      addIfCompound(exprTrim);
      if (exprTrim.includes("/")) {
        for (const seg of exprTrim.split("/")) {
          if (seg) addIfCompound(seg);
        }
      }
    }
  }
  return out;
}

function buildFtsOrQueryFromTokens(rawTokens: readonly string[], maxTokens = 64): string {
  const cap = Math.max(1, Math.min(maxTokens, 256));
  const unique: string[] = [];
  const seen = new Set<string>();

  for (const tok of rawTokens) {
    if (tok.length < 2 || tok.length > MAX_TOKEN_LEN) continue;
    if (!HAS_ALNUM_RE.test(tok)) continue;
    if (seen.has(tok)) continue;
    seen.add(tok);
    unique.push(`"${tok.replaceAll('"', '""')}"`);
    if (unique.length >= cap) break;
  }

  return unique.join(" OR ");
}

export function buildSafeFtsOrQuery(prompt: string, maxTokens = 64): string {
  const cap = Math.max(1, Math.min(maxTokens, 256));
  return buildFtsOrQueryFromTokens(extractTokensList(prompt, cap * 4), cap);
}

function collapseSingleLine(input: string): string {
  return input.replace(/[\r\n\t]+/g, " ").replace(/ {2,}/g, " ").trim();
}

const WIN32_TRANSIENT_RENAME_CODES = new Set(["EPERM", "EBUSY", "EACCES"]);
const WIN32_RENAME_RETRY_DELAYS_MS = [10, 20, 40] as const;
const ATOMIC_SLEEP_BUF =
  typeof SharedArrayBuffer === "function"
    ? new Int32Array(new SharedArrayBuffer(4))
    : null;

export function sleepSyncMs(ms: number): void {
  if (ATOMIC_SLEEP_BUF) {
    try {
      Atomics.wait(ATOMIC_SLEEP_BUF, 0, 0, ms);
      return;
    } catch {
      // fall through to short busy wait if main thread disallows Atomics.wait
    }
  }
  const end = Date.now() + ms;
  while (Date.now() < end) {
    // bounded short spin
  }
}

interface WriteFileAtomicOptions {
  platform?: NodeJS.Platform;
  renameSync?: (oldPath: string, newPath: string) => void;
  sleepSync?: (ms: number) => void;
}

export function renameSyncWithWin32Retry(
  tmpPath: string,
  filePath: string,
  options?: WriteFileAtomicOptions,
): void {
  const platform = options?.platform ?? process.platform;
  const renameFn = options?.renameSync ?? fs.renameSync;
  const sleepFn = options?.sleepSync ?? sleepSyncMs;
  const maxAttempts =
    platform === "win32" ? WIN32_RENAME_RETRY_DELAYS_MS.length + 1 : 1;

  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    try {
      renameFn(tmpPath, filePath);
      return;
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code;
      const isRetryable =
        platform === "win32" &&
        typeof code === "string" &&
        WIN32_TRANSIENT_RENAME_CODES.has(code);
      if (!isRetryable || attempt >= maxAttempts - 1) {
        throw err;
      }
      sleepFn(WIN32_RENAME_RETRY_DELAYS_MS[attempt]!);
    }
  }
}

export function writeFileAtomicSync(
  filePath: string,
  content: string,
  options?: WriteFileAtomicOptions,
): void {
  const dir = path.dirname(filePath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = path.join(
    dir,
    `.${path.basename(filePath)}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}.tmp`,
  );
  try {
    fs.writeFileSync(tmpPath, content, "utf8");
    renameSyncWithWin32Retry(tmpPath, filePath, options);
  } catch (err) {
    try {
      if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
    } catch {
      // ignore cleanup error
    }
    throw err;
  }
}

const GENERIC_PLATITUDE_RE =
  /^(?:always\s+)?(?:write\s+clean\s+code|keep\s+(?:the\s+)?code\s+clean|follow\s+best\s+practices|use\s+meaningful\s+(?:variable\s+)?names|write\s+good\s+tests|keep\s+functions\s+small|don't\s+repeat\s+yourself|always\s+handle\s+errors\s+properly|refactor\s+often)\b/i;

const ACTIONABLE_GUARDRAIL_RE =
  /\b(?:when|avoid|instead|never|always|must|requires?|causes?|because|fails?|breaks?|do\s+not|don't|prefer|cap|limit|route|disable|enable|set|pass|use)\b|->|→/i;

const MONOLOGUE_START_RE =
  /^(?:i\s+(?:tried|thought|ran|noticed|spent|started|checked|attempted)|first\s+i\s+|today\s+i\s+|earlier\s+i\s+)/i;

export function validateMemoryContent(
  content: string,
  details?: string,
): ValidationResult {
  const trimmed = content.trim();
  if (trimmed.length < 40) {
    return {
      ok: false,
      reason: `L1 content must be at least 40 characters (got ${trimmed.length})`,
    };
  }
  if (trimmed.length > 450) {
    return {
      ok: false,
      reason: `L1 content must be at most 450 characters (got ${trimmed.length})`,
    };
  }

  if (details !== undefined && details.trim().length > 3000) {
    return {
      ok: false,
      reason: `L2 details must be at most 3000 characters (got ${details.trim().length})`,
    };
  }

  if (/(?:^|\r?\n)## Details(?:\r?\n|$)/.test(trimmed)) {
    return {
      ok: false,
      reason: "L1 content must not contain a '## Details' heading; pass L2 text via details",
    };
  }

  // Reject directory-tree dumps
  const lines = trimmed.split(/\r?\n/);
  const treeGlyphLines = lines.filter((line) =>
    /(?:├──|└──|├─|└─|│\s+|\|--\s+|`--\s+)/.test(line),
  ).length;
  if (treeGlyphLines >= 2) {
    return {
      ok: false,
      reason: "Directory-tree dumps are not allowed as memory cards",
    };
  }
  const dirListingLines = lines.filter((line) =>
    /^\s*[-*]?\s*[\w.-]+(?:\/[\w.-]+)*\/\s*(?:#.*)?$/.test(line),
  ).length;
  if (dirListingLines >= 4) {
    return {
      ok: false,
      reason: "Directory-tree overviews are not allowed as memory cards",
    };
  }

  // Reject generic style platitudes lacking concrete technical anchors
  const hasTechnicalAnchor =
    /[`'"/\\:]|--?[a-z0-9]|\d|->|→|\[\[/.test(trimmed);
  if (GENERIC_PLATITUDE_RE.test(trimmed) && !hasTechnicalAnchor) {
    return {
      ok: false,
      reason: "Generic style platitudes without concrete constraints are rejected",
    };
  }

  // Reject raw first-person failure monologues lacking actionable guardrail structure
  const firstPersonCount = (trimmed.match(/\b(?:i|my|me)\b/gi) ?? []).length;
  if (
    (MONOLOGUE_START_RE.test(trimmed) || firstPersonCount >= 3) &&
    !ACTIONABLE_GUARDRAIL_RE.test(trimmed)
  ) {
    return {
      ok: false,
      reason: "Raw first-person narrative monologues must be distilled into a contrastive guardrail",
    };
  }

  return { ok: true };
}

export function extractWikiLinks(text: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  const re = /\[\[([^\]\r\n]+)\]\]/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(text)) !== null) {
    const key = match[1].trim();
    if (key && !seen.has(key)) {
      seen.add(key);
      out.push(key);
    }
  }
  return out;
}

function topicKeyToSlug(topicKey: string): string {
  const slug = topicKey
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/-{2,}/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 80)
    .replace(/-+$/g, "");
  return slug || "memory";
}

export function getDefaultGlobalMemoriesDir(): string {
  const agentDir = process.env.PI_CODING_AGENT_DIR?.trim();
  if (agentDir) {
    return path.join(agentDir, "memories");
  }
  return path.join(os.homedir(), ".pi", "agent", "memories");
}

function mergeLinks(
  topicKey: string,
  explicitLinks: readonly string[],
  content: string,
  details: string,
): string[] {
  const seen = new Set<string>();
  const merged: string[] = [];
  const selfLower = topicKey.trim().toLowerCase();

  const add = (raw: string) => {
    const trimmed = raw.trim();
    const cleaned =
      trimmed.startsWith("[[") && trimmed.endsWith("]]")
        ? trimmed.slice(2, -2).trim()
        : trimmed;
    if (!cleaned) return;
    const lower = cleaned.toLowerCase();
    if (lower === selfLower || seen.has(lower)) return;
    seen.add(lower);
    merged.push(cleaned);
  };

  for (const link of explicitLinks) add(link);
  for (const link of extractWikiLinks(content)) add(link);
  for (const link of extractWikiLinks(details)) add(link);
  return merged;
}

export const MAX_CARD_PATHS = 8;

function normalizePathGlob(raw: string): string | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed || /[\r\n\0]/.test(trimmed)) return null;
  const slashed = trimmed.replaceAll("\\", "/");
  if (
    slashed === "~" ||
    slashed.startsWith("/") ||
    slashed.startsWith("~/") ||
    /^[A-Za-z]:/.test(slashed)
  ) {
    return null;
  }
  const norm = slashed
    .replace(/^\.\/+/, "")
    .replace(/\/{2,}/g, "/")
    .replace(/\/+$/, "")
    .replace(/(?:^|\/)\*\*(?:\/\*\*)+(?=$|\/)/g, (m) =>
      m.startsWith("/") ? "/**" : "**",
    );
  if (!norm || norm.includes("..")) return null;
  if (
    isSensitiveFilePath(norm) ||
    isSensitiveFilePath(norm.replace(/[*?]+/g, "x")) ||
    isSensitiveFilePath(norm.replace(/[*?]+/g, ""))
  ) {
    return null;
  }
  return norm;
}

function compileNormalizedGlob(norm: string): RegExp | null {
  let src = "^";
  for (let i = 0; i < norm.length; ) {
    if (norm.startsWith("**/", i)) {
      src += "(?:.+/)?";
      i += 3;
    } else if (norm.startsWith("/**", i) && i + 3 === norm.length) {
      src += "(?:/.*)?";
      i += 3;
    } else if (norm[i] === "*") {
      src += "[^/]*";
      while (norm[i] === "*") i += 1;
    } else if (norm[i] === "?") {
      src += "[^/]";
      i += 1;
    } else {
      src += norm[i]!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      i += 1;
    }
  }
  src += "$";

  const re = new RegExp(src, "i");
  if (re.test("a") && re.test("b") && re.test("foo.ts")) {
    return null;
  }
  return re;
}

export function compilePosixGlob(pattern: string): RegExp | null {
  const norm = normalizePathGlob(pattern);
  return norm ? compileNormalizedGlob(norm) : null;
}

function expandSingleBraceGlob(raw: string): string[] {
  const trimmed = typeof raw === "string" ? raw.trim() : "";
  const m = trimmed.match(/^([^{}]*)\{([^{}]+)\}([^{}]*)$/);
  if (!m) return [raw];
  const parts = m[2]!.split(",").map((s) => s.trim()).filter(Boolean);
  if (parts.length < 2 || parts.length > MAX_CARD_PATHS) return [raw];
  return parts.map((p) => `${m[1]}${p}${m[3]}`);
}

export function normalizePathGlobs(
  rawPaths: readonly string[] | undefined,
): string[] {
  if (!Array.isArray(rawPaths) || rawPaths.length === 0) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of rawPaths) {
    for (const expanded of expandSingleBraceGlob(raw)) {
      const norm = normalizePathGlob(expanded);
      if (!norm || !compileNormalizedGlob(norm)) continue;
      const key = norm.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(norm);
      if (out.length >= MAX_CARD_PATHS) return out;
    }
  }
  return out;
}

function globSpecificity(pattern: string): number {
  const literalLen = pattern.replace(/\*\*\/|\/\*\*|[*?]/g, "").length;
  const wildcardCount = (pattern.match(/[*?]/g) ?? []).length;
  return literalLen * 1000 - wildcardCount;
}

export function serializeMemoryMarkdown(card: ParsedMemoryCard): string {
  const supersedes = card.supersedes?.trim() ?? "";
  const safePaths =
    card.scope === "global" ? [] : normalizePathGlobs(card.paths);
  const lines = [
    "---",
    `topic_key: ${JSON.stringify(card.topic_key)}`,
    `scope: ${JSON.stringify(card.scope)}`,
    `kind: ${JSON.stringify(card.kind)}`,
    `title: ${JSON.stringify(card.title)}`,
    `symbols: ${JSON.stringify(card.symbols)}`,
    `links: ${JSON.stringify(card.links)}`,
    ...(supersedes.length > 0 ? [`supersedes: ${JSON.stringify(supersedes)}`] : []),
    `citations: ${JSON.stringify(card.citations)}`,
    ...(safePaths.length > 0 ? [`paths: ${JSON.stringify(safePaths)}`] : []),
    `auto_inject: ${card.auto_inject ? "true" : "false"}`,
    `updated_at: ${Math.trunc(card.updated_at)}`,
    "---",
    card.content.trim(),
  ];

  const detailsTrimmed = card.details.trim();
  if (detailsTrimmed.length > 0) {
    lines.push("", "## Details", detailsTrimmed);
  }
  return `${lines.join("\n")}\n`;
}

function parseScalarValue(raw: string): string {
  const trimmed = raw.trim();
  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
    (trimmed.startsWith("'") && trimmed.endsWith("'"))
  ) {
    try {
      if (trimmed.startsWith('"')) {
        return String(JSON.parse(trimmed));
      }
    } catch {
      // fall through
    }
    return trimmed.slice(1, -1);
  }
  return trimmed.replace(/\s+#.*$/, "").trim();
}

function parseJsonArray<T>(raw: string | undefined, fallback: T[]): T[] {
  if (!raw) return fallback;
  try {
    const parsed = JSON.parse(raw.trim());
    return Array.isArray(parsed) ? (parsed as T[]) : fallback;
  } catch {
    return fallback;
  }
}

export function parseMemoryMarkdown(
  markdown: string,
  defaults?: { scope?: MemoryScope; fallbackTopicKey?: string; fallbackMtimeMs?: number },
): ParsedMemoryCard {
  const normalizedMd = markdown.replace(/^\uFEFF/, "");
  const fmMatch = normalizedMd.match(/^---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n([\s\S]*))?$/);
  if (!fmMatch) {
    throw new Error("Memory Markdown file is missing YAML frontmatter block");
  }

  const fmBlock = fmMatch[1];
  const body = fmMatch[2] ?? "";
  const fields = new Map<string, string>();
  const listFields = new Map<string, string[]>();
  let activeListKey: string | null = null;

  for (const line of fmBlock.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    if (activeListKey && /^-\s+/.test(trimmed)) {
      const item = parseScalarValue(trimmed.replace(/^-\s+/, ""));
      if (item) {
        let list = listFields.get(activeListKey);
        if (!list) {
          list = [];
          listFields.set(activeListKey, list);
        }
        list.push(item);
      }
      continue;
    }
    activeListKey = null;
    const colonIdx = trimmed.indexOf(":");
    if (colonIdx <= 0) continue;
    const key = trimmed.slice(0, colonIdx).trim();
    const rawVal = trimmed.slice(colonIdx + 1).trim();
    const val = rawVal.startsWith("#") ? "" : rawVal;
    fields.set(key, val);
    if (val === "") {
      activeListKey = key;
    }
  }

  const topic_key =
    parseScalarValue(fields.get("topic_key") ?? "") ||
    defaults?.fallbackTopicKey ||
    "";
  if (!topic_key) {
    throw new Error("Memory Markdown frontmatter is missing topic_key");
  }

  const rawScope = parseScalarValue(fields.get("scope") ?? "");
  const scope: MemoryScope =
    rawScope === "global" || rawScope === "repo"
      ? rawScope
      : (defaults?.scope ?? "repo");

  const rawKind = parseScalarValue(fields.get("kind") ?? "");
  const kind: MemoryKind =
    rawKind === "constraint" || rawKind === "root_cause" || rawKind === "dead_end"
      ? rawKind
      : "constraint";

  const title = parseScalarValue(fields.get("title") ?? "") || topic_key;
  const rawSymbolsField = fields.get("symbols");
  const symbols = (
    rawSymbolsField
      ? parseJsonArray<string>(rawSymbolsField, [])
      : (listFields.get("symbols") ?? [])
  )
    .map((s) => String(s).trim())
    .filter(Boolean);
  const rawLinksField = fields.get("links");
  const rawLinks = (
    rawLinksField
      ? parseJsonArray<string>(rawLinksField, [])
      : (listFields.get("links") ?? [])
  )
    .map((s) => String(s).trim())
    .filter(Boolean);
  const rawSupersedes = collapseSingleLine(
    parseScalarValue(fields.get("supersedes") ?? ""),
  ).trim();
  const supersedes =
    rawSupersedes.length > 0 && !/[\r\n\[\]]/.test(rawSupersedes)
      ? rawSupersedes
      : undefined;
  const citations = parseJsonArray<Partial<MemoryCitation>>(
    fields.get("citations"),
    [],
  )
    .filter(
      (c): c is Partial<MemoryCitation> & { path: string } =>
        Boolean(c) &&
        typeof c.path === "string" &&
        (c.sha256 === undefined || typeof c.sha256 === "string") &&
        !isSensitiveFilePath(c.path),
    )
    .map((c) => ({
      path: c.path,
      sha256: typeof c.sha256 === "string" ? c.sha256 : "",
      ...(typeof c.anchor === "string" && c.anchor.trim().length > 0
        ? { anchor: c.anchor }
        : {}),
    }));

  const rawPathsField = fields.get("paths");
  const rawPaths = rawPathsField
    ? parseJsonArray<string>(rawPathsField, [])
    : (listFields.get("paths") ?? []);
  const paths = scope === "global" ? [] : normalizePathGlobs(rawPaths);

  const rawAuto = parseScalarValue(fields.get("auto_inject") ?? "true").toLowerCase();
  const auto_inject = rawAuto !== "false" && rawAuto !== "0";

  const rawUpdated = parseScalarValue(fields.get("updated_at") ?? "");
  const parsedNum = Number(rawUpdated);
  const updated_at = Number.isFinite(parsedNum) && parsedNum > 0
    ? Math.trunc(parsedNum)
    : Math.trunc(defaults?.fallbackMtimeMs ?? Date.now());

  const detailsSplit = body.split(/\r?\n##[ \t]+Details[ \t]*\r?\n/);
  const content = (detailsSplit[0] ?? "").trim();
  const details = detailsSplit.slice(1).join("\n## Details\n").trim();
  const validSupersedes =
    auto_inject &&
    supersedes &&
    supersedes.toLowerCase() !== topic_key.toLowerCase()
      ? supersedes
      : undefined;
  const links = mergeLinks(
    topic_key,
    validSupersedes ? [...rawLinks, validSupersedes] : rawLinks,
    content,
    details,
  );

  return {
    topic_key,
    scope,
    kind,
    title,
    content,
    details,
    symbols,
    links,
    ...(supersedes ? { supersedes } : {}),
    citations,
    ...(paths.length > 0 ? { paths } : {}),
    auto_inject,
    updated_at,
  };
}

function retireSupersededCard(
  db: SqliteDatabase,
  scopeId: string,
  supersedesTopicKey: string,
): SavedMemoryRecord | null {
  const targetKey = supersedesTopicKey.trim();
  if (!targetKey) return null;
  const targetRow = db
    .prepare<MemoryRow>(
      `SELECT ${MEMORY_ROW_COLUMNS} FROM memories WHERE scope_id = ? AND topic_key = ?`,
    )
    .get(scopeId, targetKey);
  if (!targetRow || targetRow.auto_inject !== 1) return null;
  return setMemoryAutoInject(db, {
    repoId: scopeId,
    id: targetRow.id,
    autoInject: false,
  });
}

function rowToSavedRecord(row: MemoryRow): SavedMemoryRecord {
  const symbols = parseJsonArray<string>(row.symbols_json, []);
  const links = parseJsonArray<string>(row.links_json, []);
  const citations = parseJsonArray<MemoryCitation>(row.citations_json, []);
  const paths =
    row.scope_id === GLOBAL_SCOPE_ID
      ? []
      : normalizePathGlobs(parseJsonArray<string>(row.paths_json, []));
  return {
    id: row.id,
    scope_id: row.scope_id,
    scope: row.scope_id === GLOBAL_SCOPE_ID ? "global" : "repo",
    topic_key: row.topic_key,
    md_abs_path: row.md_abs_path,
    md_rel_display: row.md_rel_display,
    md_mtime_ms: row.md_mtime_ms,
    kind: row.kind,
    title: row.title,
    content: row.content,
    has_details: row.has_details === 1 ? 1 : 0,
    symbols,
    links,
    citations,
    paths,
    used_count: row.used_count,
    ignored_streak: row.ignored_streak,
    auto_inject: row.auto_inject === 1 ? 1 : 0,
    updated_at: row.updated_at,
  };
}

function upsertMemoryRow(
  db: SqliteDatabase,
  params: {
    scopeId: string;
    topicKey: string;
    mdAbsPath: string;
    mdRelDisplay: string;
    mdMtimeMs: number;
    kind: MemoryKind;
    title: string;
    content: string;
    hasDetails: 0 | 1;
    symbols: string[];
    links: string[];
    citations: MemoryCitation[];
    paths?: string[];
    autoInject: 0 | 1;
    updatedAt: number;
  },
): SavedMemoryRecord {
  const citedPaths = params.citations.map((c) => c.path);
  const safePaths =
    params.scopeId === GLOBAL_SCOPE_ID ? [] : normalizePathGlobs(params.paths);
  const titleTok = tokenizeCodeAndText(`${params.topicKey} ${params.title}`);
  const symbolsTok = tokenizeCodeAndText(
    `${params.symbols.join(" ")} ${citedPaths.join(" ")}`,
  );
  const bodyTok = tokenizeCodeAndText(params.content);

  const saved = db.transaction(() => {
    const existing = db
      .prepare<MemoryRow>(
        `SELECT ${MEMORY_ROW_COLUMNS} FROM memories WHERE scope_id = ? AND topic_key = ?`,
      )
      .get(params.scopeId, params.topicKey);

    let id: number;
    if (existing) {
      id = existing.id;

      db.prepare(
        `UPDATE memories SET
           topic_key = ?,
           md_abs_path = ?,
           md_rel_display = ?,
           md_mtime_ms = ?,
           kind = ?,
           title = ?,
           content = ?,
           has_details = ?,
           symbols_json = ?,
           links_json = ?,
           citations_json = ?,
           paths_json = ?,
           auto_inject = ?,
           updated_at = ?
         WHERE id = ?`,
      ).run(
        params.topicKey,
        params.mdAbsPath,
        params.mdRelDisplay,
        Math.trunc(params.mdMtimeMs),
        params.kind,
        params.title,
        params.content,
        params.hasDetails,
        JSON.stringify(params.symbols),
        JSON.stringify(params.links),
        JSON.stringify(params.citations),
        JSON.stringify(safePaths),
        params.autoInject,
        Math.trunc(params.updatedAt),
        id,
      );
    } else {
      const res = db
        .prepare(
          `INSERT INTO memories (
             scope_id, topic_key, md_abs_path, md_rel_display, md_mtime_ms,
             kind, title, content, has_details,
             symbols_json, links_json, citations_json, paths_json,
             used_count, ignored_streak, auto_inject, updated_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)`,
        )
        .run(
          params.scopeId,
          params.topicKey,
          params.mdAbsPath,
          params.mdRelDisplay,
          Math.trunc(params.mdMtimeMs),
          params.kind,
          params.title,
          params.content,
          params.hasDetails,
          JSON.stringify(params.symbols),
          JSON.stringify(params.links),
          JSON.stringify(params.citations),
          JSON.stringify(safePaths),
          params.autoInject,
          Math.trunc(params.updatedAt),
        );
      id = res.lastInsertRowid;
    }

    db.prepare(`DELETE FROM memory_links WHERE from_id = ?`).run(id);
    if (params.links.length > 0) {
      const insertLink = db.prepare(
        `INSERT OR IGNORE INTO memory_links (from_id, to_topic_key) VALUES (?, ?)`,
      );
      for (const target of params.links) {
        insertLink.run(id, target);
      }
    }

    db.prepare(`DELETE FROM memories_fts WHERE rowid = ?`).run(id);
    db.prepare(
      `INSERT INTO memories_fts(rowid, title_tok, symbols_tok, body_tok) VALUES (?, ?, ?, ?)`,
    ).run(id, titleTok, symbolsTok, bodyTok);

    const row = db
      .prepare<MemoryRow>(`SELECT ${MEMORY_ROW_COLUMNS} FROM memories WHERE id = ?`)
      .get(id);
    if (!row) {
      throw new Error(`Failed to reload saved memory row id=${id}`);
    }
    return rowToSavedRecord(row);
  });

  db.bumpMutationVersion();
  return saved;
}

function sanitizeCardFields(input: {
  topicKey: string;
  scope: MemoryScope;
  title: string;
  content: string;
  details?: string;
  symbols?: readonly string[];
  citations?: readonly MemoryCitation[];
  paths?: readonly string[];
  supersedes?: string;
  rejectEmptyAfterRedaction?: boolean;
}) {
  const title = collapseSingleLine(scrubCardText(input.title));
  const content = scrubCardText(input.content).trim();
  const details = input.details !== undefined ? scrubCardText(input.details).trim() : "";
  if (input.rejectEmptyAfterRedaction && !content) {
    return { ok: false as const, reason: "Memory content is empty after redacting private blocks" };
  }
  const validation = validateMemoryContent(content, details);
  if (!validation.ok) return { ok: false as const, reason: validation.reason };

  const symbols = (input.symbols ?? [])
    .map((s) => collapseSingleLine(scrubCardText(s)))
    .filter(Boolean);
  const citations: MemoryCitation[] =
    input.scope === "global"
      ? []
      : (input.citations ?? [])
          .map((c) => ({
            path: normalizePosixPath(c.path),
            sha256: c.sha256,
            ...(c.anchor ? { anchor: scrubCardText(c.anchor).trim().slice(0, 120) } : {}),
          }))
          .filter((c) => c.path.length > 0 && !isSensitiveFilePath(c.path));
  const paths = input.scope === "global" ? [] : normalizePathGlobs(input.paths);
  const rawSup =
    typeof input.supersedes === "string"
      ? collapseSingleLine(scrubCardText(input.supersedes)).trim()
      : "";
  const supersedes =
    rawSup.length > 0 && !/[\r\n\[\]]/.test(rawSup) && rawSup.toLowerCase() !== input.topicKey.toLowerCase()
      ? rawSup
      : undefined;

  return { ok: true as const, title, content, details, symbols, citations, paths, supersedes };
}

function formatGlobalRelDisplay(globalDir: string, fileName: string): string {
  const fullPath = path.resolve(globalDir, fileName);
  const home = path.resolve(os.homedir());
  const rel = path.relative(home, fullPath);
  if (
    rel &&
    rel !== "." &&
    rel !== ".." &&
    !rel.startsWith(`..${path.sep}`) &&
    !path.isAbsolute(rel)
  ) {
    return `~/${normalizePosixPath(rel)}`;
  }
  return normalizePosixPath(fullPath);
}

export function saveMemory(
  db: SqliteDatabase,
  input: SaveMemoryInput,
): SavedMemoryRecord {
  const topicKey = input.topicKey.trim();
  if (!topicKey) throw new Error("topicKey is required");
  if (/[\r\n\[\]]/.test(topicKey)) {
    throw new Error("topicKey must not contain newlines or square brackets");
  }

  const sanitized = sanitizeCardFields({ ...input, topicKey, rejectEmptyAfterRedaction: true });
  if (!sanitized.ok) throw new Error(sanitized.reason);
  const {
    title: safeTitle,
    content: safeContent,
    details: safeDetails,
    symbols: safeSymbols,
    citations: safeCitations,
    paths: safePaths,
    supersedes: validSupersedes,
  } = sanitized;
  const autoInject = input.autoInject ?? true;

  const mergedLinks = mergeLinks(
    topicKey,
    autoInject && validSupersedes
      ? [...(input.links ?? []), validSupersedes]
      : (input.links ?? []),
    safeContent,
    safeDetails,
  );

  const scopeId = input.scope === "global" ? GLOBAL_SCOPE_ID : input.repoId;
  const slug = topicKeyToSlug(topicKey);
  const targetDir =
    input.scope === "global"
      ? (input.globalDir ?? getDefaultGlobalMemoriesDir())
      : path.join(path.resolve(input.repoRoot), ".pi", "memories");
  fs.mkdirSync(targetDir, { recursive: true });

  const topicLower = topicKey.toLowerCase();
  const existing = db
    .prepare<{ md_abs_path: string }>(
      `SELECT md_abs_path FROM memories WHERE scope_id = ? AND topic_key = ?`,
    )
    .get(scopeId, topicKey);

  let fileName: string | null = null;
  if (
    existing &&
    pathCompareKey(path.dirname(existing.md_abs_path)) === pathCompareKey(targetDir)
  ) {
    const candidateName = path.basename(existing.md_abs_path);
    const otherOwner = db
      .prepare<{ topic_key: string }>(
        `SELECT topic_key FROM memories WHERE scope_id = ? AND md_abs_path = ? AND topic_key != ?`,
      )
      .get(scopeId, existing.md_abs_path, topicKey);
    if (!otherOwner) {
      fileName = candidateName;
    }
  }

  if (!fileName) {
    const primaryName = `${slug}.md`;
    const primaryPath = path.join(targetDir, primaryName);
    let collision = false;

    const dbOwner = db
      .prepare<{ topic_key: string }>(
        `SELECT topic_key FROM memories WHERE scope_id = ? AND md_abs_path = ?`,
      )
      .get(scopeId, primaryPath);
    if (dbOwner && dbOwner.topic_key.toLowerCase() !== topicLower) {
      collision = true;
    }

    if (!collision && fs.existsSync(primaryPath)) {
      try {
        const diskText = fs.readFileSync(primaryPath, "utf8");
        const diskParsed = parseMemoryMarkdown(diskText, {
          scope: input.scope,
          fallbackTopicKey: slug,
        });
        if (diskParsed.topic_key.toLowerCase() !== topicLower) {
          collision = true;
        }
      } catch {
        collision = true;
      }
    }

    if (collision) {
      const hash6 = crypto
        .createHash("sha256")
        .update(topicLower)
        .digest("hex")
        .slice(0, 6);
      fileName = `${slug}-${hash6}.md`;
    } else {
      fileName = primaryName;
    }
  }

  const mdAbsPath = path.join(targetDir, fileName);
  const mdRelDisplay =
    input.scope === "global"
      ? formatGlobalRelDisplay(targetDir, fileName)
      : `.pi/memories/${fileName}`;

  const updatedAt = Math.trunc(input.updatedAt ?? Date.now());

  const mdText = serializeMemoryMarkdown({
    topic_key: topicKey,
    scope: input.scope,
    kind: input.kind,
    title: safeTitle || topicKey,
    content: safeContent,
    details: safeDetails,
    symbols: safeSymbols,
    links: mergedLinks,
    ...(validSupersedes ? { supersedes: validSupersedes } : {}),
    citations: safeCitations,
    ...(safePaths.length > 0 ? { paths: safePaths } : {}),
    auto_inject: autoInject,
    updated_at: updatedAt,
  });

  let prevDiskText: string | null = null;
  let prevDiskMtimeMs: number | null = null;
  if (fs.existsSync(mdAbsPath)) {
    prevDiskText = fs.readFileSync(mdAbsPath, "utf8");
    prevDiskMtimeMs = fs.statSync(mdAbsPath).mtimeMs;
  }
  writeFileAtomicSync(mdAbsPath, mdText);
  const stat = fs.statSync(mdAbsPath);

  let saved: SavedMemoryRecord;
  try {
    saved = upsertMemoryRow(db, {
      scopeId,
      topicKey,
      mdAbsPath,
      mdRelDisplay,
      mdMtimeMs: Math.trunc(stat.mtimeMs),
      kind: input.kind,
      title: safeTitle || topicKey,
      content: safeContent,
      hasDetails: safeDetails.length > 0 ? 1 : 0,
      symbols: safeSymbols,
      links: mergedLinks,
      citations: safeCitations,
      paths: safePaths,
      autoInject: autoInject ? 1 : 0,
      updatedAt,
    });

    if (autoInject && validSupersedes) {
      retireSupersededCard(db, scopeId, validSupersedes);
    }
  } catch (err) {
    try {
      if (prevDiskText !== null) {
        writeFileAtomicSync(mdAbsPath, prevDiskText);
        if (prevDiskMtimeMs !== null) {
          fs.utimesSync(mdAbsPath, prevDiskMtimeMs / 1000, prevDiskMtimeMs / 1000);
        }
      } else {
        fs.unlinkSync(mdAbsPath);
      }
    } catch {
      // best-effort disk rollback
    }
    throw err;
  }

  return saved;
}

export function syncMarkdownDirsToSqlite(
  db: SqliteDatabase,
  options: SyncMarkdownOptions,
): SyncMarkdownResult {
  const repoMemoriesDir = path.join(
    path.resolve(options.repoRoot),
    ".pi",
    "memories",
  );
  const globalMemoriesDir = options.globalDir ?? getDefaultGlobalMemoriesDir();

  const dirs: Array<{
    dir: string;
    scope: MemoryScope;
    scopeId: string;
    relPrefix: string;
  }> = [
    {
      dir: repoMemoriesDir,
      scope: "repo",
      scopeId: options.repoId,
      relPrefix: ".pi/memories/",
    },
    {
      dir: globalMemoriesDir,
      scope: "global",
      scopeId: GLOBAL_SCOPE_ID,
      relPrefix: "",
    },
  ];

  const existingRows = db
    .prepare<MemoryRow>(
      `SELECT ${MEMORY_ROW_COLUMNS} FROM memories WHERE scope_id IN (?, ?)`,
    )
    .all(options.repoId, GLOBAL_SCOPE_ID);

  const existingByScopeAndPath = new Map<string, MemoryRow>();
  for (const row of existingRows) {
    existingByScopeAndPath.set(
      `${row.scope_id}\0${pathCompareKey(row.md_abs_path)}`,
      row,
    );
  }

  const seenDbIds = new Set<number>();
  const seenTopicInScope = new Map<string, string>();
  const pendingSupersedes: Array<{ scopeId: string; targetTopicKey: string }> = [];
  let upserted = 0;
  let deleted = 0;
  let skippedUnchanged = 0;
  const errors: Array<{ file: string; reason: string }> = [];

  for (const spec of dirs) {
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(spec.dir, { withFileTypes: true });
    } catch {
      continue;
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));

    const toParse: Array<{
      name: string;
      absPath: string;
      mtimeMs: number;
      existing: MemoryRow | undefined;
    }> = [];

    // Pass 1: preserve unchanged files and seed seenTopicInScope before parsing new/modified files
    // so an earlier-sorting duplicate filename cannot silently hijack an existing card's row.
    for (const entry of entries) {
      if (!entry.isFile() || !entry.name.endsWith(".md")) continue;
      const absPath = path.resolve(spec.dir, entry.name);
      let stat: fs.Stats;
      try {
        stat = fs.statSync(absPath);
      } catch {
        continue;
      }

      const mtimeMs = Math.trunc(stat.mtimeMs);
      const existing = existingByScopeAndPath.get(
        `${spec.scopeId}\0${pathCompareKey(absPath)}`,
      );
      if (existing && !options.force && existing.md_mtime_ms === mtimeMs) {
        const topicScopeKey = `${spec.scopeId}\0${existing.topic_key.toLowerCase()}`;
        if (seenTopicInScope.has(topicScopeKey)) {
          errors.push({
            file: absPath,
            reason: `Duplicate topic_key "${existing.topic_key}" already defined in ${seenTopicInScope.get(topicScopeKey)}`,
          });
        } else {
          seenTopicInScope.set(topicScopeKey, absPath);
          skippedUnchanged += 1;
        }
        seenDbIds.add(existing.id);
        continue;
      }
      toParse.push({ name: entry.name, absPath, mtimeMs, existing });
    }

    // Pass 2: parse new or modified files (or all files when force=true) inside one WAL transaction
    db.transaction(() => {
      for (const { name, absPath, mtimeMs, existing } of toParse) {
        try {
          const rawText = fs.readFileSync(absPath, "utf8");
          const parsed = parseMemoryMarkdown(rawText, {
            scope: spec.scope,
            fallbackTopicKey: name.slice(0, -3),
            fallbackMtimeMs: mtimeMs,
          });
          const s = sanitizeCardFields({ ...parsed, topicKey: parsed.topic_key, scope: spec.scope });
          if (!s.ok) {
            errors.push({ file: absPath, reason: s.reason });
            if (existing) seenDbIds.add(existing.id);
            continue;
          }
          const topicScopeKey = `${spec.scopeId}\0${parsed.topic_key.toLowerCase()}`;
          if (seenTopicInScope.has(topicScopeKey)) {
            errors.push({
              file: absPath,
              reason: `Duplicate topic_key "${parsed.topic_key}" already defined in ${seenTopicInScope.get(topicScopeKey)}`,
            });
            if (existing) seenDbIds.add(existing.id);
            continue;
          }
          seenTopicInScope.set(topicScopeKey, absPath);

          const links = mergeLinks(parsed.topic_key, parsed.links, s.content, s.details);
          const mdRelDisplay =
            spec.scope === "global"
              ? formatGlobalRelDisplay(spec.dir, name)
              : `${spec.relPrefix}${name}`;
          const saved = upsertMemoryRow(db, {
            scopeId: spec.scopeId,
            topicKey: parsed.topic_key,
            mdAbsPath: absPath,
            mdRelDisplay,
            mdMtimeMs: mtimeMs,
            kind: parsed.kind,
            title: s.title || parsed.topic_key,
            content: s.content,
            hasDetails: s.details.length > 0 ? 1 : 0,
            symbols: s.symbols,
            links,
            citations: s.citations,
            paths: s.paths,
            autoInject: parsed.auto_inject ? 1 : 0,
            updatedAt: parsed.updated_at,
          });
          const validSupersedes = s.supersedes;
          const fileChanged = !existing || existing.md_mtime_ms !== mtimeMs;
          if (fileChanged && parsed.auto_inject && validSupersedes) {
            pendingSupersedes.push({
              scopeId: spec.scopeId,
              targetTopicKey: validSupersedes,
            });
          }
          seenDbIds.add(saved.id);
          upserted += 1;
        } catch (err) {
          errors.push({
            file: absPath,
            reason: err instanceof Error ? err.message : String(err),
          });
          if (existing) seenDbIds.add(existing.id);
        }
      }
    });
  }

  // Delete rows whose canonical .md file no longer exists on disk
  const staleIds = existingRows
    .filter((row) => !seenDbIds.has(row.id))
    .map((row) => row.id);

  if (staleIds.length > 0) {
    db.transaction(() => {
      const delFts = db.prepare(`DELETE FROM memories_fts WHERE rowid = ?`);
      const delMem = db.prepare(`DELETE FROM memories WHERE id = ?`);
      for (const id of staleIds) {
        delFts.run(id);
        delMem.run(id);
      }
    });
    deleted = staleIds.length;
    db.bumpMutationVersion();
  }

  if (options.force) {
    db.transaction(() => {
      db.exec(
        `DELETE FROM memories_fts WHERE rowid NOT IN (SELECT id FROM memories);
         DELETE FROM memory_links WHERE from_id NOT IN (SELECT id FROM memories);`,
      );
    });
    db.bumpMutationVersion();
  }

  for (const item of pendingSupersedes) {
    retireSupersededCard(db, item.scopeId, item.targetTopicKey);
  }

  return { upserted, deleted, skippedUnchanged, errors };
}

function findEffectiveMemoryRow(
  db: SqliteDatabase,
  input: {
    repoId: string;
    id?: number;
    topicKey?: string;
    scope?: MemoryScope;
  },
): MemoryRow | undefined {
  if (input.id !== undefined) {
    return db
      .prepare<MemoryRow>(`SELECT ${MEMORY_ROW_COLUMNS} FROM memories WHERE id = ?`)
      .get(input.id);
  }
  const topicKey = input.topicKey?.trim();
  if (!topicKey) return undefined;
  const byScopeAndTopic = db.prepare<MemoryRow>(
    `SELECT ${MEMORY_ROW_COLUMNS} FROM memories WHERE scope_id = ? AND topic_key = ?`,
  );
  if (input.scope === "repo") {
    return byScopeAndTopic.get(input.repoId, topicKey);
  }
  if (input.scope === "global") {
    return byScopeAndTopic.get(GLOBAL_SCOPE_ID, topicKey);
  }
  return (
    byScopeAndTopic.get(input.repoId, topicKey) ??
    byScopeAndTopic.get(GLOBAL_SCOPE_ID, topicKey)
  );
}

export function readMemoryDetails(
  db: SqliteDatabase,
  input: {
    repoId: string;
    id?: number;
    topicKey?: string;
    scope?: MemoryScope;
  },
): MemoryDetailsResult | null {
  const row = findEffectiveMemoryRow(db, input);
  if (!row) return null;
  const card = rowToSavedRecord(row);

  let details = "";
  try {
    const rawMd = fs.readFileSync(card.md_abs_path, "utf8");
    const parsed = parseMemoryMarkdown(rawMd, {
      scope: card.scope,
      fallbackTopicKey: card.topic_key,
    });
    details = scrubCardText(parsed.details).trim();
  } catch {
    details = "";
  }

  // Collect 1-hop neighbors (outgoing links + incoming links) with repo-over-global precedence
  const neighborTopicKeys = new Set<string>(card.links);
  const incomingRows = db
    .prepare<{ topic_key: string }>(
      `SELECT m.topic_key
       FROM memory_links ml
       JOIN memories m ON m.id = ml.from_id
       WHERE ml.to_topic_key = ? AND m.scope_id IN (?, ?)`,
    )
    .all(card.topic_key, input.repoId, GLOBAL_SCOPE_ID);

  for (const inc of incomingRows) {
    if (inc.topic_key !== card.topic_key) {
      neighborTopicKeys.add(inc.topic_key);
    }
  }

  const linkedCards: SavedMemoryRecord[] = [];
  const fetchByTopic = db.prepare<MemoryRow>(
    `SELECT ${MEMORY_ROW_COLUMNS} FROM memories WHERE scope_id = ? AND topic_key = ?`,
  );

  for (const key of neighborTopicKeys) {
    const neighborRow =
      fetchByTopic.get(input.repoId, key) ??
      fetchByTopic.get(GLOBAL_SCOPE_ID, key);
    if (neighborRow && neighborRow.id !== card.id) {
      linkedCards.push(rowToSavedRecord(neighborRow));
    }
  }

  return { card, details, linkedCards };
}

export function recordServeOutcome(
  db: SqliteDatabase,
  input: ({ ids: readonly number[] } | { id: number }) & {
    touched: boolean;
    autoMuteStreak?: number;
    sessionId?: string;
    disputed?: boolean;
    ignoreAlreadyRecorded?: boolean;
  },
): void {
  const ids = "ids" in input ? input.ids : [input.id];
  if (ids.length === 0) return;

  const sessionId =
    typeof input.sessionId === "string" ? input.sessionId.trim() : "";
  const disputed = input.disputed === true;

  const muteThreshold =
    typeof input.autoMuteStreak === "number" &&
    Number.isFinite(input.autoMuteStreak) &&
    input.autoMuteStreak >= 1
      ? Math.floor(input.autoMuteStreak)
      : AUTO_MUTE_IGNORED_STREAK;

  const mutedRows: Array<{ id: number; scope_id: string }> = [];

  db.transaction(() => {
    if (input.touched) {
      if (!sessionId) {
        const stmt = db.prepare(
          `UPDATE memories
           SET used_count = used_count + 1, ignored_streak = 0
           WHERE id = ?`,
        );
        for (const id of ids) {
          stmt.run(id);
        }
      } else {
        const stmt = db.prepare(
          `UPDATE memories
           SET used_count = CASE
                 WHEN last_used_session_id != ? THEN used_count + 1
                 ELSE used_count
               END,
               last_used_session_id = ?,
               ignored_streak = 0
           WHERE id = ?`,
        );
        for (const id of ids) {
          stmt.run(sessionId, sessionId, id);
        }
      }
    } else if (disputed && input.ignoreAlreadyRecorded) {
      const decStmt = db.prepare(
        `UPDATE memories
         SET used_count = MAX(0, used_count - 1),
             last_used_session_id = ''
         WHERE id = ?`,
      );
      for (const id of ids) {
        decStmt.run(id);
      }
    } else {
      const incStmt = db.prepare(
        `UPDATE memories
         SET used_count = CASE WHEN ? = 1 THEN MAX(0, used_count - 1) ELSE used_count END,
             last_used_session_id = CASE WHEN ? = 1 THEN '' ELSE last_used_session_id END,
             ignored_streak = ignored_streak + 1,
             auto_inject = CASE WHEN ignored_streak + 1 >= ? THEN 0 ELSE auto_inject END
         WHERE id = ?`,
      );
      const checkStmt = db.prepare<{
        id: number;
        scope_id: string;
        auto_inject: number;
      }>(`SELECT id, scope_id, auto_inject FROM memories WHERE id = ?`);

      const disputedFlag = disputed ? 1 : 0;
      for (const id of ids) {
        incStmt.run(disputedFlag, disputedFlag, muteThreshold, id);
        const updated = checkStmt.get(id);
        if (updated && updated.auto_inject === 0) {
          mutedRows.push({ id: updated.id, scope_id: updated.scope_id });
        }
      }
    }
  });

  // Persist auto_inject: false back to canonical .md file if auto-muted (preserving scope & fallback topic_key)
  for (const row of mutedRows) {
    setMemoryAutoInject(db, {
      repoId: row.scope_id,
      id: row.id,
      autoInject: false,
    });
  }

  if (mutedRows.length > 0) {
    // setMemoryAutoInject already bumped mutationVersion
  } else {
    const perDb = indexCaches.get(db);
    if (perDb && perDb.size > 0) {
      const readCounts = db.prepare<{
        used_count: number;
        ignored_streak: number;
      }>(`SELECT used_count, ignored_streak FROM memories WHERE id = ?`);
      const updatedCounts = new Map<
        number,
        { used_count: number; ignored_streak: number }
      >();
      for (const id of ids) {
        if (updatedCounts.has(id)) continue;
        const row = readCounts.get(id);
        if (row) {
          updatedCounts.set(id, row);
        }
      }
      for (const cache of perDb.values()) {
        for (const [id, counts] of updatedCounts) {
          const idx = cache.idToCardIdx.get(id);
          if (idx !== undefined) {
            const card = cache.cards[idx]!;
            card.used_count = counts.used_count;
            card.ignored_streak = counts.ignored_streak;
          }
        }
      }
    }
  }
}

function getSqliteDataVersion(db: SqliteDatabase): number {
  const row = db
    .prepare<{ data_version: number }>(`PRAGMA data_version`)
    .get();
  return Number(row?.data_version ?? 0);
}

function buildRepoIndexCache(
  db: SqliteDatabase,
  repoId: string,
  includeMuted: boolean,
  dataVersion: number,
): RepoIndexCache {
  const rawRows = db
    .prepare<MemoryRow>(
      `SELECT ${MEMORY_ROW_COLUMNS} FROM memories
       WHERE scope_id IN (?, ?)
       ORDER BY CASE WHEN scope_id = ? THEN 0 ELSE 1 END ASC, id ASC`,
    )
    .all(repoId, GLOBAL_SCOPE_ID, repoId);

  // Enforce deterministic repo-over-global precedence on topic_key
  const seenTopics = new Set<string>();
  const effectiveRows: MemoryRow[] = [];
  for (const row of rawRows) {
    const key = row.topic_key.toLowerCase();
    if (seenTopics.has(key)) continue;
    seenTopics.add(key);
    if (!includeMuted && row.auto_inject !== 1) continue;
    effectiveRows.push(row);
  }

  const numCards = effectiveRows.length;
  const cards: CachedCard[] = new Array(numCards);
  const idToCardIdx = new Map<number, number>();
  const topicToCardIdx = new Map<string, number>();

  // First pass: decode cards and collect features
  const pathGlobEntries: CompiledPathGlobEntry[] = [];
  const cardPathRegexes: RegExp[][] = Array.from({ length: numCards }, () => []);
  for (let i = 0; i < numCards; i += 1) {
    const row = effectiveRows[i];
    const symbols = parseJsonArray<string>(row.symbols_json, []);
    const links = parseJsonArray<string>(row.links_json, []);
    const citations = parseJsonArray<MemoryCitation>(row.citations_json, []);
    const scope: MemoryScope =
      row.scope_id === GLOBAL_SCOPE_ID ? "global" : "repo";
    const paths =
      scope === "global"
        ? []
        : normalizePathGlobs(parseJsonArray<string>(row.paths_json, []));
    const safeCitedPaths = citations
      .map((c) => normalizePosixPath(c.path))
      .filter((p) => p.length > 0 && !isSensitiveFilePath(p));
    const indexedTokens = new Set<string>(
      extractTokensList(
        `${row.topic_key} ${row.title} ${symbols.join(" ")} ${safeCitedPaths.join(" ")} ${row.content}`,
      ),
    );

    cards[i] = {
      id: row.id,
      scope_id: row.scope_id,
      scope,
      topic_key: row.topic_key,
      md_abs_path: row.md_abs_path,
      md_rel_display: row.md_rel_display,
      kind: row.kind,
      title: row.title,
      content: row.content,
      has_details: row.has_details === 1 ? 1 : 0,
      symbols,
      links,
      citations,
      paths,
      indexedTokens,
      used_count: row.used_count,
      ignored_streak: row.ignored_streak,
      auto_inject: row.auto_inject === 1 ? 1 : 0,
      updated_at: row.updated_at,
    };
    idToCardIdx.set(row.id, i);
    topicToCardIdx.set(row.topic_key.toLowerCase(), i);

    if (scope === "repo" && paths.length > 0) {
      for (const pattern of paths) {
        const regex = compileNormalizedGlob(pattern);
        if (!regex) continue;
        pathGlobEntries.push({
          cardIdx: i,
          pattern,
          regex,
          specificity: globSpecificity(pattern),
        });
        cardPathRegexes[i]!.push(regex);
      }
    }
  }

  // Build inverted maps (file -> cards, symbol -> cards) and bipartite CSR features
  const fileLists = new Map<string, number[]>();
  const symbolLists = new Map<string, number[]>();
  const featureKeyToIdx = new Map<string, number>();
  const featureCardSets: number[][] = [];
  const cardFeatures: number[][] = Array.from({ length: numCards }, () => []);

  const ensureFeature = (key: string): number => {
    let fIdx = featureKeyToIdx.get(key);
    if (fIdx === undefined) {
      fIdx = featureCardSets.length;
      featureKeyToIdx.set(key, fIdx);
      featureCardSets.push([]);
    }
    return fIdx;
  };

  const attachFeature = (cardIdx: number, featKey: string, seenForCard: Set<number>) => {
    const fIdx = ensureFeature(featKey);
    if (seenForCard.has(fIdx)) return;
    seenForCard.add(fIdx);
    featureCardSets[fIdx].push(cardIdx);
    cardFeatures[cardIdx].push(fIdx);
  };

  const cardSeenSets: Set<number>[] = Array.from(
    { length: numCards },
    () => new Set<number>(),
  );

  for (let i = 0; i < numCards; i += 1) {
    const card = cards[i];
    const seen = cardSeenSets[i];

    // Own topic_key link feature (allows prompt mention or incoming wikilink to connect directly)
    attachFeature(i, `link:${card.topic_key.toLowerCase()}`, seen);

    // Outgoing [[wikilink]] targets
    for (const target of card.links) {
      const targetLower = target.toLowerCase();
      attachFeature(i, `link:${targetLower}`, seen);
      const targetCardIdx = topicToCardIdx.get(targetLower);
      if (targetCardIdx !== undefined && targetCardIdx !== i) {
        attachFeature(targetCardIdx, `link:${targetLower}`, cardSeenSets[targetCardIdx]);
      }
    }

    // Cited files
    for (const citation of card.citations) {
      const normPath = normalizePosixPath(citation.path).toLowerCase();
      if (!normPath || isSensitiveFilePath(normPath)) continue;
      attachFeature(i, `file:${normPath}`, seen);

      let list = fileLists.get(normPath);
      if (!list) {
        list = [];
        fileLists.set(normPath, list);
      }
      if (list.at(-1) !== i) list.push(i);
    }

    // Symbols (exact normalized symbols in CSR graph so sub-tokens don't form artificial hubs;
    // FTS5 symbols_tok handles camelCase/snake_case sub-token matching)
    for (const sym of card.symbols) {
      const symLower = sym.trim().toLowerCase();
      if (!symLower) continue;
      attachFeature(i, `sym:${symLower}`, seen);
      let list = symbolLists.get(symLower);
      if (!list) {
        list = [];
        symbolLists.set(symLower, list);
      }
      if (list.at(-1) !== i) list.push(i);
    }
  }

  const fileToCards = new Map<string, Int32Array>();
  for (const [k, arr] of fileLists) {
    fileToCards.set(k, Int32Array.from(arr));
  }
  const symbolToCards = new Map<string, Int32Array>();
  for (const [k, arr] of symbolLists) {
    symbolToCards.set(k, Int32Array.from(arr));
  }

  const tokenDocFreq = new Map<string, number>();
  const symbolDocFreq = new Map<string, number>();
  for (let i = 0; i < numCards; i += 1) {
    const card = cards[i]!;
    for (const tok of card.indexedTokens) {
      tokenDocFreq.set(tok, (tokenDocFreq.get(tok) ?? 0) + 1);
    }
    const seenSyms = new Set<string>();
    for (const sym of card.symbols) {
      const symLower = sym.trim().toLowerCase();
      if (!symLower || seenSyms.has(symLower)) continue;
      seenSyms.add(symLower);
      symbolDocFreq.set(symLower, (symbolDocFreq.get(symLower) ?? 0) + 1);
    }
  }

  const numFeatures = featureCardSets.length;
  const numNodes = numCards + numFeatures;
  const featFreq = new Int32Array(numFeatures);
  for (let f = 0; f < numFeatures; f += 1) {
    featFreq[f] = featureCardSets[f].length;
  }

  // Count directed CSR edges:
  // - Card -> Feature: bridging features (featFreq >= 2) weighted by specificity s_u = 1 / featFreq[u]
  //   (skipping degree-1 dead-end self-loops prevents wasting walk mass away from real coupled links)
  // - Feature -> Card: all connected cards with uniform out-degree weight 1 / featFreq[u]
  let totalEdges = 0;
  for (let c = 0; c < numCards; c += 1) {
    for (const f of cardFeatures[c]) {
      if (featFreq[f] >= 2) totalEdges += 1;
    }
  }
  for (let f = 0; f < numFeatures; f += 1) {
    totalEdges += featFreq[f];
  }

  const rowPtr = new Int32Array(numNodes + 1);
  const colIdx = new Int32Array(totalEdges);
  const edgeWeight = new Float64Array(totalEdges);
  const invDeg = new Float64Array(numNodes);

  let cursor = 0;
  // Card rows: 0 .. numCards - 1
  for (let c = 0; c < numCards; c += 1) {
    rowPtr[c] = cursor;
    let weightSum = 0;
    const feats = cardFeatures[c];
    for (let j = 0; j < feats.length; j += 1) {
      const f = feats[j];
      if (featFreq[f] >= 2) {
        weightSum += 1 / featFreq[f];
      }
    }
    if (weightSum > 0) {
      invDeg[c] = 1 / weightSum;
      for (let j = 0; j < feats.length; j += 1) {
        const f = feats[j];
        if (featFreq[f] >= 2) {
          colIdx[cursor] = numCards + f;
          edgeWeight[cursor] = (1 / featFreq[f]) / weightSum;
          cursor += 1;
        }
      }
    } else {
      invDeg[c] = 0;
    }
  }

  // Feature rows: numCards .. numNodes - 1
  for (let f = 0; f < numFeatures; f += 1) {
    const nodeIdx = numCards + f;
    rowPtr[nodeIdx] = cursor;
    const adj = featureCardSets[f];
    const deg = adj.length;
    if (deg > 0) {
      const inv = 1 / deg;
      invDeg[nodeIdx] = inv;
      for (let j = 0; j < deg; j += 1) {
        colIdx[cursor] = adj[j];
        edgeWeight[cursor] = inv;
        cursor += 1;
      }
    } else {
      invDeg[nodeIdx] = 0;
    }
  }
  rowPtr[numNodes] = cursor;

  const danglingList: number[] = [];
  for (let u = 0; u < numNodes; u += 1) {
    if (rowPtr[u] === rowPtr[u + 1]) {
      danglingList.push(u);
    }
  }
  const danglingNodes = Int32Array.from(danglingList);

  const ftsStmt = db.prepare<{ id: number; rank_score: number }>(
    // CROSS JOIN keeps memories_fts as outer scan + PK lookup on SQLite 3.51.2 (Bun)
    `SELECT memories_fts.rowid AS id, bm25(memories_fts, 3.0, 2.5, 1.0) AS rank_score
     FROM memories_fts
     CROSS JOIN memories m ON m.id = memories_fts.rowid
     WHERE memories_fts MATCH ?
       AND m.scope_id IN (?, ?)
       AND (? = 1 OR m.auto_inject = 1)
     ORDER BY rank_score ASC
     LIMIT 128`,
  );

  return {
    key: `${repoId}\0${includeMuted ? "1" : "0"}`,
    mutationVersion: db.mutationVersion,
    dataVersion,
    cards,
    idToCardIdx,
    fileToCards,
    symbolToCards,
    tokenDocFreq,
    symbolDocFreq,
    pathGlobEntries,
    cardPathRegexes,
    numCards,
    numFeatures,
    numNodes,
    edgeCount: totalEdges,
    featureKeyToIdx,
    featFreq,
    rowPtr,
    colIdx,
    edgeWeight,
    invDeg,
    danglingNodes,
    pprR: new Float64Array(numNodes),
    pprX: new Float64Array(numNodes),
    pprNext: new Float64Array(numNodes),
    pprRIndices: new Int32Array(numNodes),
    ftsStmt,
  };
}

function getOrBuildRepoIndexCache(
  db: SqliteDatabase,
  repoId: string,
  includeMuted: boolean,
): RepoIndexCache {
  const key = `${repoId}\0${includeMuted ? "1" : "0"}`;
  let perDb = indexCaches.get(db);
  if (!perDb) {
    perDb = new Map();
    indexCaches.set(db, perDb);
  }
  const dataVersion = getSqliteDataVersion(db);
  const existing = perDb.get(key);
  if (
    existing &&
    existing.mutationVersion === db.mutationVersion &&
    existing.dataVersion === dataVersion
  ) {
    return existing;
  }

  const rebuilt = buildRepoIndexCache(db, repoId, includeMuted, dataVersion);
  perDb.set(key, rebuilt);
  return rebuilt;
}

function toExcludeSet(
  excludeIds?: ReadonlyArray<number> | ReadonlySet<number>,
): ReadonlySet<number> | null {
  if (!excludeIds) return null;
  if (Array.isArray(excludeIds)) {
    return excludeIds.length > 0 ? new Set(excludeIds) : null;
  }
  const setLike = excludeIds as ReadonlySet<number>;
  return setLike.size > 0 ? setLike : null;
}

function resolveActiveFileKeys(
  cache: RepoIndexCache,
  rawFile: string,
  repoRoot?: string,
): string[] {
  if (repoRoot) {
    const rel = normalizeRepoRelativePath(repoRoot, rawFile)?.toLowerCase();
    if (rel) {
      return !isSensitiveFilePath(rel) && cache.fileToCards.has(rel)
        ? [rel]
        : [];
    }
    const trimmed = rawFile.trim();
    const normRaw = normalizePosixPath(trimmed);
    if (
      path.isAbsolute(trimmed) ||
      normRaw.startsWith("/") ||
      /^[A-Za-z]:\//.test(normRaw)
    ) {
      return [];
    }
  }
  const norm = normalizePosixPath(rawFile).toLowerCase();
  if (!norm || isSensitiveFilePath(norm)) return [];
  if (cache.fileToCards.has(norm)) {
    return [norm];
  }
  if (norm.startsWith("/") || /^[a-z]:\//.test(norm)) {
    const matches: string[] = [];
    for (const k of cache.fileToCards.keys()) {
      if (norm.endsWith(`/${k}`)) {
        matches.push(k);
      }
    }
    return matches;
  }
  return [];
}

function runPprRawOnCache(
  cache: RepoIndexCache,
  params: {
    repoRoot?: string;
    activeFiles: readonly string[];
    promptTokens: readonly string[];
    primarySeeds: ReadonlyArray<{ cardIdx: number; normScore: number }>;
    pprAlpha?: number;
    pprIters?: number;
    featureSeededCardsOut?: Set<number>;
    compoundOnlyLinkAndFileSeeds?: ReadonlySet<string>;
  },
): Float64Array | null {
  const {
    numCards,
    numNodes,
    rowPtr,
    colIdx,
    edgeWeight,
    invDeg,
    featFreq,
    featureKeyToIdx,
    danglingNodes,
    pprRIndices,
  } = cache;
  if (numCards === 0 || numNodes === 0) {
    return null;
  }

  const r = cache.pprR;
  r.fill(0);
  let rSum = 0;
  let rCount = 0;

  const addReset = (nodeIdx: number, weight: number) => {
    if (r[nodeIdx] === 0) {
      pprRIndices[rCount] = nodeIdx;
      rCount += 1;
    }
    r[nodeIdx] += weight;
    rSum += weight;
  };

  const seenFeatures = new Set<number>();
  const seedFeature = (key: string) => {
    const fIdx = featureKeyToIdx.get(key);
    if (fIdx === undefined || seenFeatures.has(fIdx)) return;
    seenFeatures.add(fIdx);
    const freq = featFreq[fIdx];
    if (freq <= 0) return;
    addReset(numCards + fIdx, 1 / freq);
    if (params.featureSeededCardsOut) {
      const fNode = numCards + fIdx;
      const start = rowPtr[fNode];
      const end = rowPtr[fNode + 1];
      for (let e = start; e < end; e += 1) {
        params.featureSeededCardsOut.add(colIdx[e]!);
      }
    }
  };

  for (const rawFile of params.activeFiles) {
    for (const key of resolveActiveFileKeys(cache, rawFile, params.repoRoot)) {
      seedFeature(`file:${key}`);
    }
  }

  for (const tok of params.promptTokens) {
    if (
      !params.compoundOnlyLinkAndFileSeeds ||
      params.compoundOnlyLinkAndFileSeeds.has(tok)
    ) {
      seedFeature(`sym:${tok}`);
      seedFeature(`link:${tok}`);
      seedFeature(`file:${tok}`);
    }
  }

  // Passage reset: HippoRAG 2 Table 5 weight 0.05 on top-5 primary hits
  const seedLimit = Math.min(5, params.primarySeeds.length);
  for (let i = 0; i < seedLimit; i += 1) {
    const seed = params.primarySeeds[i];
    if (seed.normScore <= 0) continue;
    addReset(seed.cardIdx, 0.05 * seed.normScore);
  }

  if (rSum <= 0 || rCount === 0) {
    return null;
  }

  const invRSum = 1 / rSum;
  for (let i = 0; i < rCount; i += 1) {
    r[pprRIndices[i]] *= invRSum;
  }

  let x = cache.pprX;
  let next = cache.pprNext;
  x.fill(0);
  for (let i = 0; i < rCount; i += 1) {
    const idx = pprRIndices[i];
    x[idx] = r[idx];
  }

  const alpha =
    typeof params.pprAlpha === "number" &&
    Number.isFinite(params.pprAlpha) &&
    params.pprAlpha > 0 &&
    params.pprAlpha < 1
      ? params.pprAlpha
      : DEFAULT_PPR_ALPHA;
  const iters =
    typeof params.pprIters === "number" && Number.isFinite(params.pprIters)
      ? Math.max(1, Math.min(50, Math.floor(params.pprIters)))
      : DEFAULT_PPR_ITERS;
  const damp = 1 - alpha;
  const danglingLen = danglingNodes.length;

  for (let iter = 0; iter < iters; iter += 1) {
    let danglingMass = 0;
    for (let i = 0; i < danglingLen; i += 1) {
      danglingMass += x[danglingNodes[i]];
    }

    next.fill(0);
    const teleportScale = alpha + damp * danglingMass;
    for (let i = 0; i < rCount; i += 1) {
      const idx = pprRIndices[i];
      next[idx] = teleportScale * r[idx];
    }

    for (let u = 0; u < numCards; u += 1) {
      const xu = x[u];
      if (xu === 0) continue;
      const start = rowPtr[u];
      const end = rowPtr[u + 1];
      if (start === end) continue;
      const contrib = damp * xu;
      for (let e = start; e < end; e += 1) {
        next[colIdx[e]] += contrib * edgeWeight[e];
      }
    }
    for (let u = numCards; u < numNodes; u += 1) {
      const xu = x[u];
      if (xu === 0) continue;
      const start = rowPtr[u];
      const end = rowPtr[u + 1];
      if (start === end) continue;
      const scaled = damp * xu * invDeg[u];
      for (let e = start; e < end; e += 1) {
        next[colIdx[e]] += scaled;
      }
    }

    const tmp = x;
    x = next;
    next = tmp;
  }

  cache.pprX = x;
  cache.pprNext = next;
  return x;
}

function runPprOnCache(
  cache: RepoIndexCache,
  params: {
    repoRoot?: string;
    activeFiles: readonly string[];
    promptTokens: readonly string[];
    primarySeeds: ReadonlyArray<{ cardIdx: number; normScore: number }>;
    excludeSet: ReadonlySet<number> | null;
    pprAlpha?: number;
    pprIters?: number;
  },
): AssociativePprResult {
  const x = runPprRawOnCache(cache, params);
  if (!x) {
    return {
      scoresById: new Map(),
      ranked: [],
      nodeCount: cache.numNodes,
      edgeCount: cache.edgeCount,
    };
  }

  const scoresById = new Map<number, number>();
  const ranked: Array<{ id: number; score: number }> = [];

  for (let c = 0; c < cache.numCards; c += 1) {
    const score = x[c];
    if (score <= 0) continue;
    const id = cache.cards[c].id;
    if (params.excludeSet?.has(id)) continue;
    scoresById.set(id, score);
    ranked.push({ id, score });
  }

  ranked.sort((a, b) => b.score - a.score || a.id - b.id);

  return {
    scoresById,
    ranked,
    nodeCount: cache.numNodes,
    edgeCount: cache.edgeCount,
  };
}

export function runAssociativePpr(
  db: SqliteDatabase,
  input: AssociativePprInput,
): AssociativePprResult {
  const cache = getOrBuildRepoIndexCache(
    db,
    input.repoId,
    input.includeMuted ?? false,
  );
  const promptTokens = extractTokensList(input.prompt, 64);
  const primarySeeds: Array<{ cardIdx: number; normScore: number }> = [];
  if (input.primarySeeds) {
    for (const seed of input.primarySeeds) {
      const idx = cache.idToCardIdx.get(seed.id);
      if (idx !== undefined) {
        primarySeeds.push({ cardIdx: idx, normScore: seed.normScore });
      }
    }
  }

  return runPprOnCache(cache, {
    repoRoot: input.repoRoot,
    activeFiles: input.activeFiles ?? [],
    promptTokens,
    primarySeeds,
    excludeSet: toExcludeSet(input.excludeIds),
    pprAlpha: input.pprAlpha,
    pprIters: input.pprIters,
  });
}

function insertTopKWithAscIdx(
  topIdx: Int32Array,
  topVal: Float64Array,
  len: number,
  k: number,
  idx: number,
  val: number,
): number {
  if (len === k && val <= topVal[k - 1]!) {
    return len;
  }
  let pos = len < k ? len : k - 1;
  while (pos > 0 && val > topVal[pos - 1]!) {
    topVal[pos] = topVal[pos - 1]!;
    topIdx[pos] = topIdx[pos - 1]!;
    pos -= 1;
  }
  topVal[pos] = val;
  topIdx[pos] = idx;
  return len < k ? len + 1 : k;
}

function outranksCandidate(
  cards: readonly CachedCard[],
  idxA: number,
  rrfA: number,
  idxB: number,
  rrfB: number,
): boolean {
  if (Math.abs(rrfA - rrfB) > 1e-9) return rrfA > rrfB;
  const cardA = cards[idxA]!;
  const cardB = cards[idxB]!;
  if (cardA.scope !== cardB.scope) {
    return cardA.scope === "repo";
  }
  const usedA = Math.min(cardA.used_count, 10);
  const usedB = Math.min(cardB.used_count, 10);
  if (usedA !== usedB) {
    return usedA > usedB;
  }
  if (cardA.updated_at !== cardB.updated_at) {
    return cardA.updated_at > cardB.updated_at;
  }
  return cardA.id < cardB.id;
}

export function recallCandidates(
  db: SqliteDatabase,
  query: RecallQuery,
): RecallCandidate[] {
  const limit = query.limit ?? 12;
  if (limit <= 0) return [];

  const rrfK =
    typeof query.rrfK === "number" && Number.isFinite(query.rrfK) && query.rrfK > 0
      ? query.rrfK
      : DEFAULT_RRF_K;

  const includeMuted = query.includeMuted ?? false;
  const cache = getOrBuildRepoIndexCache(db, query.repoId, includeMuted);
  if (cache.numCards === 0) return [];

  const excludeSet = toExcludeSet(query.excludeIds);
  const safePrompt = scrubCardText(query.prompt);
  const activeFiles = query.activeFiles ?? [];
  const effectivePromptTokens = (() => {
    if (query.pruneLexicalTail !== true) {
      return extractTokensList(safePrompt, 64);
    }
    const filtered = extractTokensList(safePrompt, 256).filter(
      (t) => !STAGE1_AUTO_STOPWORDS.has(t),
    );
    if (filtered.length <= 64) {
      return filtered;
    }
    const combined: string[] = [];
    const seen = new Set<string>();
    for (const tok of filtered.slice(0, 40)) {
      if (seen.has(tok)) continue;
      seen.add(tok);
      combined.push(tok);
    }
    for (const tok of filtered.slice(-24)) {
      if (seen.has(tok)) continue;
      seen.add(tok);
      combined.push(tok);
      if (combined.length >= 64) break;
    }
    return combined;
  })();
  if (
    query.pruneLexicalTail === true &&
    effectivePromptTokens.length === 0 &&
    activeFiles.length === 0
  ) {
    return [];
  }
  const compoundPromptTokens = extractCompoundPromptTokens(safePrompt, 64);
  const topIdxBuf = new Int32Array(64);
  const topValBuf = new Float64Array(64);

  // Leg 1: Field-weighted FTS5 BM25F (w = 1.0)
  const bm25RankByIdx = new Map<number, number>();
  const bm25ScoreByIdx = new Map<number, number>();
  let maxBm25Score = 0;
  const ftsQuery = buildFtsOrQueryFromTokens(effectivePromptTokens, 64);
  if (ftsQuery.length > 0) {
    try {
      const rows = cache.ftsStmt.all(
        ftsQuery,
        query.repoId,
        GLOBAL_SCOPE_ID,
        includeMuted ? 1 : 0,
      );
      let rank = 1;
      for (const row of rows) {
        const idx = cache.idToCardIdx.get(row.id);
        if (idx === undefined) continue;
        if (excludeSet?.has(row.id)) continue;
        bm25RankByIdx.set(idx, rank);
        const bm25Score = Math.max(0, -row.rank_score);
        bm25ScoreByIdx.set(idx, bm25Score);
        if (bm25Score > maxBm25Score) {
          maxBm25Score = bm25Score;
        }
        rank += 1;
        if (rank > 64) break;
      }
    } catch {
      // fail-open on unexpected FTS edge case
    }
  }

  // Leg 2: Direct touched-file & symbol affinity (w = 1.25, hub-specificity scaled)
  const fileRawScoreByIdx = new Map<number, number>();
  const fileSpecByIdx = new Map<number, number>();
  const directPromptAffinityIdxs = new Set<number>();
  const promptFilesLower = query.promptFiles
    ? new Set(
        [...query.promptFiles]
          .map((pf) => normalizePosixPath(pf).toLowerCase())
          .filter(Boolean),
      )
    : null;

  for (const rawFile of activeFiles) {
    const rel = query.repoRoot
      ? normalizeRepoRelativePath(query.repoRoot, rawFile)
      : normalizePosixPath(rawFile);
    const relLower = rel ? rel.toLowerCase() : "";
    const isCurrentPromptFile =
      promptFilesLower === null ||
      (relLower !== "" && promptFilesLower.has(relLower));
    const matchedCitedIdxs = new Set<number>();
    for (const key of resolveActiveFileKeys(cache, rawFile, query.repoRoot)) {
      const matches = cache.fileToCards.get(key);
      if (!matches || matches.length === 0) continue;
      const spec = 1 / matches.length;
      for (let i = 0; i < matches.length; i += 1) {
        const idx = matches[i];
        if (excludeSet?.has(cache.cards[idx].id)) continue;
        matchedCitedIdxs.add(idx);
        if (isCurrentPromptFile) {
          directPromptAffinityIdxs.add(idx);
        }
        fileRawScoreByIdx.set(idx, (fileRawScoreByIdx.get(idx) ?? 0) + spec);
        fileSpecByIdx.set(idx, Math.max(fileSpecByIdx.get(idx) ?? 0, spec));
      }
    }
    if (cache.pathGlobEntries.length > 0) {
      if (rel && !isSensitiveFilePath(rel)) {
        const globMatched = new Set<number>();
        for (let i = 0; i < cache.pathGlobEntries.length; i += 1) {
          const entry = cache.pathGlobEntries[i]!;
          const card = cache.cards[entry.cardIdx]!;
          if (card.scope !== "repo" || excludeSet?.has(card.id)) continue;
          if (entry.regex.test(rel)) {
            globMatched.add(entry.cardIdx);
          }
        }
        if (globMatched.size > 0) {
          const spec = 1 / globMatched.size;
          for (const idx of globMatched) {
            if (matchedCitedIdxs.has(idx)) continue;
            if (isCurrentPromptFile) {
              directPromptAffinityIdxs.add(idx);
            }
            fileRawScoreByIdx.set(idx, (fileRawScoreByIdx.get(idx) ?? 0) + spec);
            fileSpecByIdx.set(idx, Math.max(fileSpecByIdx.get(idx) ?? 0, spec));
          }
        }
      }
    }
  }

  // Direct exact symbol affinity strictly from compound technical prompt tokens
  // (bare single-word lowercase tokens like "http", "retry", "timeout" stay on
  // Leg-1 BM25 where passesTokenSupport, passesTargetFileScope, and pruneLexicalTail apply).
  for (const tok of compoundPromptTokens) {
    const matches = cache.symbolToCards.get(tok);
    if (!matches || matches.length === 0) continue;
    const spec = 1 / matches.length;
    for (let i = 0; i < matches.length; i += 1) {
      const idx = matches[i];
      if (excludeSet?.has(cache.cards[idx].id)) continue;
      directPromptAffinityIdxs.add(idx);
      fileRawScoreByIdx.set(idx, (fileRawScoreByIdx.get(idx) ?? 0) + 0.5 * spec);
      fileSpecByIdx.set(idx, Math.max(fileSpecByIdx.get(idx) ?? 0, spec));
    }
  }

  const fileHits: Array<{ idx: number; score: number }> = [];
  for (const [idx, score] of fileRawScoreByIdx) {
    fileHits.push({ idx, score });
  }
  fileHits.sort((a, b) => b.score - a.score || a.idx - b.idx);
  const fileRankByIdx = new Map<number, number>();
  for (let i = 0; i < fileHits.length; i += 1) {
    fileRankByIdx.set(fileHits[i].idx, i + 1);
  }

  // Stage-1 Trigger-First pure-lexical anchor gate & explicit target-file conflict guard
  if (query.pruneLexicalTail === true && bm25RankByIdx.size > 0) {
    const uniqueEffectivePromptTokens = [...new Set(effectivePromptTokens)];
    const explicitExistingPromptFiles =
      query.promptFiles ??
      extractExplicitExistingPromptFiles(safePrompt, query.repoRoot, query.cwd);
    const nonFileCompoundPromptTokens: string[] = [];
    if (explicitExistingPromptFiles.size > 0) {
      const explicitFileAndBases = new Set<string>(explicitExistingPromptFiles);
      for (const pf of explicitExistingPromptFiles) {
        explicitFileAndBases.add(path.posix.basename(pf));
      }
      for (const compTok of compoundPromptTokens) {
        if (!explicitFileAndBases.has(compTok)) {
          nonFileCompoundPromptTokens.push(compTok);
        }
      }
    }
    const normalizedActiveFiles = new Set<string>();
    for (const rawFile of activeFiles) {
      const rel = query.repoRoot
        ? normalizeRepoRelativePath(query.repoRoot, rawFile)?.toLowerCase()
        : normalizePosixPath(rawFile).toLowerCase();
      if (rel && !isSensitiveFilePath(rel)) {
        normalizedActiveFiles.add(rel);
      }
    }

    let prunedAny = false;
    const rareDfCap = Math.max(1, Math.floor(cache.numCards * 0.15));
    for (const [idx] of [...bm25ScoreByIdx.entries()]) {
      if (directPromptAffinityIdxs.has(idx)) continue;
      const card = cache.cards[idx]!;
      const matchedStems = new Set<string>();
      const matchedRawTokens: string[] = [];
      for (let i = 0; i < uniqueEffectivePromptTokens.length; i += 1) {
        const tok = uniqueEffectivePromptTokens[i]!;
        if (card.indexedTokens.has(tok)) {
          matchedRawTokens.push(tok);
          const stem =
            tok.length >= 4 && /^[a-z]+s$/.test(tok) && !tok.endsWith("ss")
              ? tok.slice(0, -1)
              : tok;
          matchedStems.add(stem);
        }
      }
      const matchedTokenCount = matchedStems.size;
      let hasCompoundMatch = false;
      for (const compTok of compoundPromptTokens) {
        if (card.indexedTokens.has(compTok)) {
          hasCompoundMatch = true;
          break;
        }
      }
      const hasRareSingleSymbolToken =
        matchedTokenCount === 1 &&
        uniqueEffectivePromptTokens.length <= 2 &&
        matchedRawTokens.some(
          (tok) =>
            tok.length >= 4 &&
            !SINGLE_TOKEN_GENERIC_NOUNS.has(tok) &&
            (cache.tokenDocFreq.get(tok) ?? 0) <= rareDfCap &&
            card.symbols.some((s) => s.trim().toLowerCase() === tok),
        );

      const passesTokenSupport =
        matchedTokenCount >= 2 || hasCompoundMatch || hasRareSingleSymbolToken;

      let passesTargetFileScope = true;
      if (
        explicitExistingPromptFiles.size > 0 &&
        card.scope === "repo" &&
        card.citations.length > 0
      ) {
        const pathRegexes = cache.cardPathRegexes[idx] ?? [];
        const matchesCardPathGlob = (relLower: string): boolean =>
          pathRegexes.some((re) => re.test(relLower));
        const citesRelevantFile =
          card.citations.some((cit) => {
            const p = normalizePosixPath(cit.path).toLowerCase();
            return (
              explicitExistingPromptFiles.has(p) ||
              normalizedActiveFiles.has(p) ||
              HUB_MANIFEST_BASENAMES.has(path.posix.basename(p))
            );
          }) ||
          (pathRegexes.length > 0 &&
            ([...explicitExistingPromptFiles].some(matchesCardPathGlob) ||
              [...normalizedActiveFiles].some(matchesCardPathGlob)));
        if (!citesRelevantFile) {
          let hasNonFileCompoundMatch = false;
          for (let i = 0; i < nonFileCompoundPromptTokens.length; i += 1) {
            if (card.indexedTokens.has(nonFileCompoundPromptTokens[i]!)) {
              hasNonFileCompoundMatch = true;
              break;
            }
          }
          const hasExplicitCardSymbolInPrompt = card.symbols.some((sym) => {
            const symTrimmed = sym.trim();
            if (symTrimmed.length < 3) return false;
            const escaped = symTrimmed.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
            return new RegExp(
              `(?<![A-Za-z0-9_./-])${escaped}(?![A-Za-z0-9_])`,
              "i",
            ).test(safePrompt);
          });
          if (!hasExplicitCardSymbolInPrompt && !hasNonFileCompoundMatch) {
            passesTargetFileScope = false;
          }
        }
      }

      if (!passesTokenSupport || !passesTargetFileScope) {
        bm25RankByIdx.delete(idx);
        bm25ScoreByIdx.delete(idx);
        prunedAny = true;
      }
    }

    if (prunedAny) {
      maxBm25Score = 0;
      for (const score of bm25ScoreByIdx.values()) {
        if (score > maxBm25Score) maxBm25Score = score;
      }
    }
  }

  // Compute top-5 primary lexical/specific-file hits to seed PPR passage reset
  const primaryScoreByIdx = new Map<number, number>();
  const minPrimaryBm25 = 0.35 * maxBm25Score;
  for (const [idx, rank] of bm25RankByIdx) {
    if (
      query.pruneLexicalTail === true &&
      !fileRankByIdx.has(idx) &&
      (bm25ScoreByIdx.get(idx) ?? 0) < minPrimaryBm25
    ) {
      continue;
    }
    primaryScoreByIdx.set(idx, (primaryScoreByIdx.get(idx) ?? 0) + 1.0 / (rrfK + rank));
  }
  for (const [idx, rank] of fileRankByIdx) {
    const spec = fileSpecByIdx.get(idx) ?? 0;
    // Only seed passage reset from file hits if specific (<= 5 cards) or already has lexical match
    if (spec >= 0.2 || primaryScoreByIdx.has(idx)) {
      const scale = Math.min(1.0, 3 * spec);
      primaryScoreByIdx.set(
        idx,
        (primaryScoreByIdx.get(idx) ?? 0) + (1.25 * scale) / (rrfK + rank),
      );
    }
  }

  const primaryList: Array<{ cardIdx: number; score: number }> = [];
  for (const [cardIdx, score] of primaryScoreByIdx) {
    primaryList.push({ cardIdx, score });
  }
  primaryList.sort((a, b) => b.score - a.score || a.cardIdx - b.cardIdx);
  const maxPrimary = primaryList[0]?.score ?? 0;
  const primarySeeds: Array<{ cardIdx: number; normScore: number }> = [];
  const primarySeedSet = new Set<number>();
  if (maxPrimary > 0) {
    const topK = Math.min(5, primaryList.length);
    for (let i = 0; i < topK; i += 1) {
      primarySeeds.push({
        cardIdx: primaryList[i].cardIdx,
        normScore: primaryList[i].score / maxPrimary,
      });
      primarySeedSet.add(primaryList[i].cardIdx);
    }
  }

  // Leg 3: Specificity-Weighted CSR HippoRAG PPR (w = 0.75)
  const featureSeededCards = new Set<number>();
  const pprX = runPprRawOnCache(cache, {
    repoRoot: query.repoRoot,
    activeFiles,
    promptTokens: effectivePromptTokens,
    primarySeeds,
    pprAlpha: query.pprAlpha,
    pprIters: query.pprIters,
    featureSeededCardsOut: featureSeededCards,
    compoundOnlyLinkAndFileSeeds:
      query.pruneLexicalTail === true ? compoundPromptTokens : undefined,
  });

  const pprRankByIdx = new Map<number, number>();
  const pprScoreByIdx = new Map<number, number>();
  if (pprX) {
    let maxCardPpr = 0;
    for (let c = 0; c < cache.numCards; c += 1) {
      const score = pprX[c];
      if (score <= maxCardPpr) continue;
      if (excludeSet?.has(cache.cards[c].id)) continue;
      maxCardPpr = score;
    }

    if (maxCardPpr > 0) {
      // Filter out hub-suppressed tail noise (< 2% of top card PPR score) from receiving artificial RRF ranks
      const pprNoiseFloor = maxCardPpr * 0.02;
      let pprLen = 0;
      for (let c = 0; c < cache.numCards; c += 1) {
        const score = pprX[c];
        if (score < pprNoiseFloor) continue;
        if (excludeSet?.has(cache.cards[c].id)) continue;
        pprLen = insertTopKWithAscIdx(topIdxBuf, topValBuf, pprLen, 64, c, score);
      }
      for (let i = 0; i < pprLen; i += 1) {
        const idx = topIdxBuf[i]!;
        pprRankByIdx.set(idx, i + 1);
        pprScoreByIdx.set(idx, topValBuf[i]!);
      }
    }
  }

  // Fuse all 3 legs via Weighted Reciprocal Rank Fusion (k = 60)
  const candidateIndices = new Set<number>();
  for (const idx of bm25RankByIdx.keys()) candidateIndices.add(idx);
  for (const idx of fileRankByIdx.keys()) candidateIndices.add(idx);
  for (const idx of pprRankByIdx.keys()) candidateIndices.add(idx);

  const capLimit = Math.min(limit, candidateIndices.size);
  if (capLimit <= 0) return [];
  const winIdx = new Int32Array(capLimit);
  const winRrf = new Float64Array(capLimit);
  let winLen = 0;

  for (const idx of candidateIndices) {
    let rrfScore = 0;

    const bm25Rank = bm25RankByIdx.get(idx);
    if (bm25Rank !== undefined) {
      rrfScore += 1.0 / (rrfK + bm25Rank);
    }

    const fileRank = fileRankByIdx.get(idx);
    if (fileRank !== undefined) {
      const spec = fileSpecByIdx.get(idx) ?? 0;
      const fileScale = Math.min(1.0, 3 * spec);
      rrfScore += (1.25 * fileScale) / (rrfK + fileRank);
    }

    const pprRankVal = pprRankByIdx.get(idx);
    if (pprRankVal !== undefined) {
      rrfScore += 0.75 / (rrfK + pprRankVal);
    }

    if (
      winLen === capLimit &&
      !outranksCandidate(
        cache.cards,
        idx,
        rrfScore,
        winIdx[capLimit - 1]!,
        winRrf[capLimit - 1]!,
      )
    ) {
      continue;
    }

    let pos = winLen < capLimit ? winLen : capLimit - 1;
    while (
      pos > 0 &&
      outranksCandidate(
        cache.cards,
        idx,
        rrfScore,
        winIdx[pos - 1]!,
        winRrf[pos - 1]!,
      )
    ) {
      winIdx[pos] = winIdx[pos - 1]!;
      winRrf[pos] = winRrf[pos - 1]!;
      pos -= 1;
    }
    winIdx[pos] = idx;
    winRrf[pos] = rrfScore;
    if (winLen < capLimit) winLen += 1;
  }

  const candidates: RecallCandidate[] = new Array(winLen);
  for (let i = 0; i < winLen; i += 1) {
    const idx = winIdx[i]!;
    candidates[i] = cachedCardToRecallCandidate(cache.cards[idx]!, {
      score: winRrf[i]!,
      rrfScore: winRrf[i]!,
      bm25Rank: bm25RankByIdx.get(idx),
      bm25Score: bm25ScoreByIdx.get(idx),
      fileScore: fileRawScoreByIdx.get(idx),
      pprScore: pprScoreByIdx.get(idx),
    });
  }

  if (query.pruneLexicalTail === true && candidates.length > 0) {
    const minTailRrf = Math.min(0.55 * candidates[0]!.rrfScore, 1 / (rrfK + 4));
    const minTailBm25 = 0.35 * maxBm25Score;
    const pruned: RecallCandidate[] = [];
    let pureLexicalCount = 0;
    for (let i = 0; i < candidates.length; i += 1) {
      const c = candidates[i]!;
      const idx = cache.idToCardIdx.get(c.id)!;
      const hasLeg2 = c.fileScore !== undefined && c.fileScore > 0;
      const hasDirectLeg2 = directPromptAffinityIdxs.has(idx);
      const hasCarryoverOnlyLeg2 = hasLeg2 && !hasDirectLeg2;
      if (hasCarryoverOnlyLeg2 && (c.bm25Score ?? 0) <= 0) {
        continue;
      }
      const hasGenuineLeg3 =
        c.pprScore !== undefined &&
        c.pprScore > 0 &&
        (!primarySeedSet.has(idx) || featureSeededCards.has(idx));
      if (hasDirectLeg2 || hasCarryoverOnlyLeg2 || hasGenuineLeg3) {
        pruned.push(c);
        continue;
      }
      if ((c.bm25Score ?? 0) < minTailBm25) {
        continue;
      }
      if (i > 0 && c.rrfScore < minTailRrf) {
        continue;
      }
      if (pureLexicalCount >= MAX_PURE_LEXICAL_AUTO_CANDIDATES) {
        continue;
      }
      pureLexicalCount += 1;
      pruned.push(c);
    }
    return pruned;
  }

  return candidates;
}

function cachedCardToRecallCandidate(
  card: CachedCard,
  scores: {
    score: number;
    rrfScore: number;
    bm25Rank?: number;
    bm25Score?: number;
    fileScore?: number;
    pprScore?: number;
  },
): RecallCandidate {
  const { indexedTokens: _, ...base } = card;
  const rec: RecallCandidate = { ...base, score: scores.score, rrfScore: scores.rrfScore };
  if (scores.bm25Rank !== undefined) rec.bm25Rank = scores.bm25Rank;
  if (scores.bm25Score !== undefined) rec.bm25Score = scores.bm25Score;
  if (scores.fileScore !== undefined) rec.fileScore = scores.fileScore;
  if (scores.pprScore !== undefined) rec.pprScore = scores.pprScore;
  return rec;
}

/**
 * O(1) in-memory cited-file lookup backed by `RepoIndexCache.fileToCards`
 * (`includeMuted = false`, repo-over-global `topic_key` precedence), sorted
 * deterministically by `used_count DESC, updated_at DESC, id ASC`.
 */
export function recallCitedFileCandidates(
  db: SqliteDatabase,
  repoId: string,
  relPosixPath: string,
  excludeIds?: ReadonlyArray<number> | ReadonlySet<number>,
): RecallCandidate[] {
  const normPath = normalizePosixPath(relPosixPath);
  if (!normPath || isSensitiveFilePath(normPath)) return [];

  const normPathLower = normPath.toLowerCase();
  const cache = getOrBuildRepoIndexCache(db, repoId, false);
  const cardIdxs = cache.fileToCards.get(normPathLower);
  if (!cardIdxs || cardIdxs.length === 0) return [];

  const excluded = toExcludeSet(excludeIds);
  const matches: RecallCandidate[] = [];
  for (let i = 0; i < cardIdxs.length; i += 1) {
    const card = cache.cards[cardIdxs[i]!]!;
    if (excluded?.has(card.id)) continue;
    if (
      !card.citations.some(
        (cit) => normalizePosixPath(cit.path).toLowerCase() === normPathLower,
      )
    ) {
      continue;
    }
    matches.push(
      cachedCardToRecallCandidate(card, { score: 1, rrfScore: 1, fileScore: 1 }),
    );
  }

  matches.sort((a, b) => {
    if (b.used_count !== a.used_count) return b.used_count - a.used_count;
    if (b.updated_at !== a.updated_at) return b.updated_at - a.updated_at;
    return a.id - b.id;
  });
  return matches;
}

/**
 * In-memory `paths:` glob lookup backed by precompiled regexes on
 * `RepoIndexCache` (`includeMuted = false`, repo cards only), ordered
 * deterministically by specificity (more literal path characters first), then `id ASC`.
 */
export function recallPathGlobCandidates(
  db: SqliteDatabase,
  repoId: string,
  relPosixPath: string,
  excludeIds?: ReadonlyArray<number> | ReadonlySet<number>,
): RecallCandidate[] {
  const normPath = normalizePosixPath(relPosixPath);
  if (!normPath || isSensitiveFilePath(normPath)) return [];

  const cache = getOrBuildRepoIndexCache(db, repoId, false);
  if (cache.pathGlobEntries.length === 0) return [];

  const excluded = toExcludeSet(excludeIds);
  const bestByCardIdx = new Map<number, number>();
  for (let i = 0; i < cache.pathGlobEntries.length; i += 1) {
    const entry = cache.pathGlobEntries[i]!;
    const card = cache.cards[entry.cardIdx]!;
    if (card.scope !== "repo") continue;
    if (excluded?.has(card.id)) continue;
    if (!entry.regex.test(normPath)) continue;
    const prev = bestByCardIdx.get(entry.cardIdx);
    if (prev === undefined || entry.specificity > prev) {
      bestByCardIdx.set(entry.cardIdx, entry.specificity);
    }
  }
  if (bestByCardIdx.size === 0) return [];

  const matched: Array<{ card: CachedCard; specificity: number }> = [];
  for (const [cardIdx, specificity] of bestByCardIdx) {
    matched.push({ card: cache.cards[cardIdx]!, specificity });
  }
  matched.sort((a, b) => {
    if (b.specificity !== a.specificity) return b.specificity - a.specificity;
    return a.card.id - b.card.id;
  });

  return matched.map(({ card, specificity }) =>
    cachedCardToRecallCandidate(card, {
      score: specificity,
      rrfScore: 1,
      fileScore: 1,
    }),
  );
}

/**
 * Lists effective memory cards for `(repoId, GLOBAL_SCOPE_ID)` enforcing
 * repo-over-global precedence on `topic_key`.
 */
export function listEffectiveMemories(
  db: SqliteDatabase,
  repoId: string,
  options: { includeMuted?: boolean } = {},
): SavedMemoryRecord[] {
  const includeMuted = options.includeMuted ?? true;

  const rawRows = db
    .prepare<MemoryRow>(
      `SELECT ${MEMORY_ROW_COLUMNS} FROM memories
       WHERE scope_id IN (?, ?)
       ORDER BY CASE WHEN scope_id = ? THEN 0 ELSE 1 END ASC, updated_at DESC, id ASC`,
    )
    .all(repoId, GLOBAL_SCOPE_ID, repoId);

  const seenTopics = new Set<string>();
  const out: SavedMemoryRecord[] = [];
  for (const row of rawRows) {
    const key = row.topic_key.toLowerCase();
    if (seenTopics.has(key)) continue;
    seenTopics.add(key);
    if (!includeMuted && row.auto_inject !== 1) continue;
    out.push(rowToSavedRecord(row));
  }
  return out;
}

/**
 * Counts effective memory cards for `(repoId, GLOBAL_SCOPE_ID)` without loading
 * row bodies or JSON columns.
 */
export function countEffectiveMemories(
  db: SqliteDatabase,
  repoId: string,
): number {
  const row = db
    .prepare<{ n: number }>(
      `SELECT COUNT(DISTINCT LOWER(topic_key)) AS n
       FROM memories
       WHERE scope_id IN (?, ?)`,
    )
    .get(repoId, GLOBAL_SCOPE_ID);
  return Number(row?.n ?? 0);
}

/**
 * Sets `auto_inject` on a memory card in SQLite AND persists the change back to
 * its canonical `.md` file so future disk syncs preserve it.
 */
export function setMemoryAutoInject(
  db: SqliteDatabase,
  input: {
    repoId: string;
    id?: number;
    topicKey?: string;
    scope?: MemoryScope;
    autoInject: boolean;
  },
): SavedMemoryRecord | null {
  const row = findEffectiveMemoryRow(db, input);
  if (!row) return null;

  const flag = input.autoInject ? 1 : 0;
  let newMtimeMs = row.md_mtime_ms;
  try {
    if (fs.existsSync(row.md_abs_path)) {
      const raw = fs.readFileSync(row.md_abs_path, "utf8");
      const parsed = parseMemoryMarkdown(raw, {
        scope: row.scope_id === GLOBAL_SCOPE_ID ? "global" : "repo",
        fallbackTopicKey: row.topic_key,
      });
      if (parsed.auto_inject !== input.autoInject) {
        parsed.auto_inject = input.autoInject;
        writeFileAtomicSync(row.md_abs_path, serializeMemoryMarkdown(parsed));
        newMtimeMs = Math.trunc(fs.statSync(row.md_abs_path).mtimeMs);
      }
    }
  } catch {
    // ignore disk update error; still update SQLite
  }

  db.prepare(
    `UPDATE memories
     SET auto_inject = ?,
         ignored_streak = CASE WHEN ? = 1 THEN 0 ELSE ignored_streak END,
         md_mtime_ms = ?
     WHERE id = ?`,
  ).run(flag, flag, newMtimeMs, row.id);
  db.bumpMutationVersion();

  const updated = db
    .prepare<MemoryRow>(`SELECT ${MEMORY_ROW_COLUMNS} FROM memories WHERE id = ?`)
    .get(row.id);
  return updated ? rowToSavedRecord(updated) : null;
}

/**
 * Deletes a memory card from disk (`.md`) and SQLite (`memories`, `memories_fts`,
 * `memory_links`), bumping `mutationVersion`.
 */
export function forgetMemory(
  db: SqliteDatabase,
  input: { repoId: string; topicKey: string; scope?: MemoryScope },
): SavedMemoryRecord | null {
  const topicKey = input.topicKey.trim();
  if (!topicKey) return null;

  const row = findEffectiveMemoryRow(db, {
    repoId: input.repoId,
    topicKey,
    scope: input.scope,
  });
  if (!row) return null;

  const deletedRecord = rowToSavedRecord(row);
  try {
    fs.unlinkSync(row.md_abs_path);
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") {
      throw err;
    }
  }

  db.transaction(() => {
    db.prepare(`DELETE FROM memories_fts WHERE rowid = ?`).run(row.id);
    db.prepare(`DELETE FROM memory_links WHERE from_id = ?`).run(row.id);
    db.prepare(`DELETE FROM memories WHERE id = ?`).run(row.id);
  });
  db.bumpMutationVersion();
  return deletedRecord;
}

/**
 * Returns cached active-card corpus document frequencies for 0-RPC scoring and
 * rare single-noun guards without rebuilding the index.
 */
export function getRepoCorpusStats(
  db: SqliteDatabase,
  repoId: string,
  includeMuted = false,
): {
  numCards: number;
  tokenDocFreq: ReadonlyMap<string, number>;
  symbolDocFreq: ReadonlyMap<string, number>;
} {
  const cache = getOrBuildRepoIndexCache(db, repoId, includeMuted);
  return {
    numCards: cache.numCards,
    tokenDocFreq: cache.tokenDocFreq,
    symbolDocFreq: cache.symbolDocFreq,
  };
}
