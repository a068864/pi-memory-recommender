#!/usr/bin/env node
/**
 * 4-Arm CTXbench (`eth-sri/agentbench`) Real-Repo Cost & Guardrail Runner
 * (`npm run eval:ctxbench`).
 *
 * Benchmarks `pi-memory-recommender` against `none`, `static_context_file`, and
 * `sham_guardrail` on ETH Zurich's CTXbench JSONL exports (`arXiv:2602.11988v3`)
 * with strict zero-leakage workspace materialization and post-solve held-out
 * verification.
 *
 * Usage:
 *   node scripts/eval-ctxbench.ts --dry-run
 *   node scripts/eval-ctxbench.ts --dataset ctxbench.jsonl --model <provider/id>
 */
import { execFileSync, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import {
  createAgentSession,
  DefaultResourceLoader,
  ModelRuntime,
  SessionManager,
  SettingsManager,
  type AgentSession,
  type ExtensionAPI,
} from "@earendil-works/pi-coding-agent";
import {
  openSqlite,
  resolveCanonicalRepo,
  saveMemory,
  validateMemoryContent,
  type MemoryKind,
} from "../src/db.ts";
import {
  loadMemrecConfig,
  MEMORY_JIT_RECALL_ENTRY_TYPE,
  MEMORY_RECALL_CUSTOM_TYPE,
} from "../src/index.ts";
import {
  extractRunnerScripts,
  parseAndFilterGitInitLog,
} from "../src/lifecycle-tools.ts";
import {
  PROMPT_SCHEMA_HASH,
  resolveClassifierTemperature,
  validateActiveCalibration,
  type CalibrationRecord,
} from "../src/scorer.ts";
import {
  captureCitations,
  isSensitiveFilePath,
  normalizeRepoRelativePath,
} from "../src/verify.ts";
import {
  buildEvalMemrecConfig,
  computePercentile,
  createHeadlessUIContext,
  createShamGuardrailExtension as createBaseShamGuardrailExtension,
  extractTokenMetrics,
  filterRepoScopedAgentsFiles,
  prepareModelsConfig,
  resolveEvalCalibration,
  resolveUserPiAgentDir,
  splitProviderModel,
  writeJson,
  type DryRunStep,
} from "./eval-utility.ts";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(SCRIPT_DIR, "..");
const EXTENSION_ENTRY = path.join(PROJECT_ROOT, "src", "index.ts");

export type CtxBenchArmName =
  | "none"
  | "static_context_file"
  | "sham_guardrail"
  | "targeted_memory";

export const CTXBENCH_ARM_ORDER: readonly CtxBenchArmName[] = [
  "none",
  "static_context_file",
  "sham_guardrail",
  "targeted_memory",
];

export type CtxBenchBackend = "local" | "docker";

export const CONTEXT_FILE_CANDIDATES = [
  "AGENTS.md",
  "CLAUDE.md",
  ".cursorrules",
  ".github/copilot-instructions.md",
  ".clinerules",
  "CONVENTIONS.md",
] as const;

const PI_NATIVE_CONTEXT_FILES = new Set(["AGENTS.md", "CLAUDE.md"]);

export interface CtxBenchInstance {
  instance_id: string;
  repo: string;
  base_repo: string;
  base_sha: string;
  docker_image: string;
  problem_description: string;
  setup_commands: string[];
  repo_test_commands?: string[];
  test_file_names: string[];
  test_file_contents: string[];
  test_commands: string[];
  test_file_runner: string;
  key_files?: string[];
}

export interface EvalCtxBenchCliOptions {
  dryRun: boolean;
  dataset?: string;
  repoCacheDir?: string;
  backend?: CtxBenchBackend;
  preservePreBaseHistory: boolean;
  filter?: string;
  limit?: number;
  arms?: CtxBenchArmName[];
  model?: string;
  classifier?: string;
  calibration?: string;
  maxToolCalls: number;
  timeoutSec: number;
  jsonOut?: string;
  jsonOnly: boolean;
  help: boolean;
}

export interface DiscoveredContextSnapshot {
  files: string[];
  primaryFile: string | null;
  totalBytes: number;
  estimatedTokens: number;
  contentsByPath: Record<string, string>;
}

export interface DecomposedMemoryCard {
  topicKey: string;
  kind: MemoryKind;
  title: string;
  content: string;
  details?: string;
  symbols: string[];
  citedPaths: string[];
  sourceFile: string;
}

export interface CtxBenchRunResult {
  instanceId: string;
  repo: string;
  baseSha: string;
  arm: CtxBenchArmName;
  backend: CtxBenchBackend;
  discoveredContextFiles: string[];
  discoveredContextBytes: number;
  discoveredContextEstimatedTokens: number;
  seededCardsCount: number;
  passed: boolean;
  firstTryPass: boolean;
  verifyReason: string;
  steps: number;
  failedShellCalls: number;
  assistantMessages: number;
  inputTokens: number;
  cacheReadTokens: number;
  uncachedInputTokens: number;
  outputTokens: number;
  turn0Injected: boolean;
  jitInjected: boolean;
  memoryInjected: boolean;
  wallClockMs: number;
  patchLinesChanged: number;
  isEmptyPatch: boolean;
  budgetExceeded: boolean;
  timedOut: boolean;
  error?: string;
}

export interface CtxBenchArmSummary {
  arm: CtxBenchArmName;
  instancesTotal: number;
  instancesPassed: number;
  passRate: number;
  firstTryPassRate: number;
  emptyPatchRate: number;
  medianSteps: number;
  meanFailedShellCalls: number;
  meanInputTokens: number;
  meanUncachedInputTokens: number;
  meanOutputTokens: number;
  p90OutputTokens: number;
  medianWallClockMs: number;
  injectionRate: number;
  injectedInstances: number;
}

export interface CtxBenchArmDelta {
  passRate: number;
  firstTryPassRate: number;
  emptyPatchRate: number;
  medianSteps: number;
  meanFailedShellCalls: number;
  meanInputTokens: number;
  meanUncachedInputTokens: number;
  meanOutputTokens: number;
  p90OutputTokens: number;
  medianWallClockMs: number;
  injectionRate: number;
}

export interface CtxBenchEvalReport {
  version: 1;
  mode: "dry-run" | "live";
  dataset: string;
  backend: CtxBenchBackend | "auto";
  model: string;
  classifier: string;
  activeArms: CtxBenchArmName[];
  instanceCount: number;
  maxToolCalls: number;
  timeoutSec: number;
  arms: Partial<Record<CtxBenchArmName, CtxBenchArmSummary>>;
  targeted_vs_static_context_delta?: CtxBenchArmDelta;
  targeted_vs_none_delta?: CtxBenchArmDelta;
  targeted_vs_sham_delta?: CtxBenchArmDelta;
  runs: CtxBenchRunResult[];
}

// ---------------------------------------------------------------------------
// CLI Parsing & Help
// ---------------------------------------------------------------------------

function parseArmsCsv(raw: string): CtxBenchArmName[] {
  const parts = raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (parts.length === 0) {
    throw new Error("--arms must specify at least one arm");
  }
  const valid = new Set<string>(CTXBENCH_ARM_ORDER);
  const deduped: CtxBenchArmName[] = [];
  for (const entry of parts) {
    if (!valid.has(entry)) {
      throw new Error(
        `Invalid arm "${entry}" in --arms (expected one of: ${CTXBENCH_ARM_ORDER.join(", ")})`,
      );
    }
    const arm = entry as CtxBenchArmName;
    if (!deduped.includes(arm)) {
      deduped.push(arm);
    }
  }
  return deduped;
}

function parseBackend(raw: string): CtxBenchBackend {
  if (raw === "local" || raw === "docker") {
    return raw;
  }
  throw new Error(`Invalid --backend "${raw}" (expected "local" or "docker")`);
}

export function parseEvalCtxBenchArgs(
  argv: readonly string[],
): EvalCtxBenchCliOptions {
  const opts: EvalCtxBenchCliOptions = {
    dryRun: false,
    preservePreBaseHistory: false,
    arms: [...CTXBENCH_ARM_ORDER],
    maxToolCalls: 30,
    timeoutSec: 300,
    jsonOnly: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!;
    const next = (): string => {
      const val = argv[i + 1];
      if (val === undefined) throw new Error(`Missing value for ${arg}`);
      i += 1;
      return val;
    };

    if (arg === "--dry-run") {
      opts.dryRun = true;
    } else if (arg === "--dataset") {
      opts.dataset = next();
    } else if (arg === "--repo-cache-dir") {
      opts.repoCacheDir = next();
    } else if (arg === "--backend") {
      opts.backend = parseBackend(next());
    } else if (arg === "--preserve-pre-base-history") {
      opts.preservePreBaseHistory = true;
    } else if (arg === "--filter") {
      const pattern = next();
      if (!pattern) throw new Error("--filter must be a non-empty regex");
      // Validate regex syntax eagerly
      new RegExp(pattern);
      opts.filter = pattern;
    } else if (arg === "--limit") {
      const parsed = Number.parseInt(next(), 10);
      if (!Number.isFinite(parsed) || parsed < 1) {
        throw new Error("--limit must be a positive integer");
      }
      opts.limit = parsed;
    } else if (arg === "--arms") {
      opts.arms = parseArmsCsv(next());
    } else if (arg === "--model") {
      opts.model = next();
    } else if (arg === "--classifier") {
      opts.classifier = next();
    } else if (arg === "--calibration") {
      opts.calibration = next();
    } else if (arg === "--max-tool-calls") {
      const parsed = Number.parseInt(next(), 10);
      if (!Number.isFinite(parsed) || parsed < 1) {
        throw new Error("--max-tool-calls must be a positive integer");
      }
      opts.maxToolCalls = parsed;
    } else if (arg === "--timeout-sec") {
      const parsed = Number.parseInt(next(), 10);
      if (!Number.isFinite(parsed) || parsed < 1) {
        throw new Error("--timeout-sec must be a positive integer");
      }
      opts.timeoutSec = parsed;
    } else if (arg === "--json-out") {
      opts.jsonOut = next();
    } else if (arg === "--json-only") {
      opts.jsonOnly = true;
    } else if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`);
    }
  }

  if (!opts.help && opts.dryRun && opts.model) {
    throw new Error("Cannot combine --dry-run with --model");
  }

  return opts;
}

export function usageText(): string {
  return [
    "Usage: npm run eval:ctxbench -- [--dry-run | --dataset <jsonl-path> --model <provider/id>] [options]",
    "",
    "Export ETH Zurich CTXbench (`eth-sri/agentbench`, split='train') to JSONL once:",
    `  uv run --with datasets python -c "import json; from datasets import load_dataset; ds=load_dataset('eth-sri/agentbench', split='train'); open('ctxbench.jsonl', 'w', encoding='utf-8').write('\\n'.join(json.dumps(dict(r)) for r in ds) + '\\n')"`,
    "",
    "Options:",
    "  --dry-run                     Run 4-arm self-test on 2 built-in synthetic CTXbench fixtures",
    "  --dataset <jsonl-path>        Path to UTF-8 JSONL export of eth-sri/agentbench",
    "  --repo-cache-dir <dir>        Bare git mirror cache dir for https://github.com/<base_repo>.git",
    "  --backend <local|docker>      Verification backend (default: docker when docker_image is set, local in --dry-run)",
    "  --preserve-pre-base-history   Preserve pre-base_sha commits for git-log mining (scrubbing all post-base refs)",
    "  --filter <regex>              Filter instances by instance_id or repo regex",
    "  --limit <int>                 Limit number of instances after filtering",
    "  --arms <csv>                  Arms to run (default: none,static_context_file,sham_guardrail,targeted_memory)",
    "  --model <provider/id>         Live chat model via Pi ModelRuntime (e.g. openai/gpt-4.1)",
    "  --classifier <provider/id>    Optional live classifier model for targeted_memory arm",
    "  --calibration <path>          Optional path to memory-calibration.json",
    "  --max-tool-calls <int>        Per-arm tool-call budget (default: 30)",
    "  --timeout-sec <int>           Per-arm solve & verify timeout in seconds (default: 300)",
    "  --json-out <path>             Also write JSON report to <path>",
    "  --json-only                   Print only JSON report to stdout",
    "  -h, --help                    Show this help message",
  ].join("\n");
}

// ---------------------------------------------------------------------------
// CTXbench JSONL Parsing & Validation
// ---------------------------------------------------------------------------

function asRecord(v: unknown): Record<string, unknown> | null {
  return v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : null;
}

function expectNonEmptyString(
  obj: Record<string, unknown>,
  field: string,
  rowLabel: string,
): string {
  const val = obj[field];
  if (typeof val !== "string" || val.trim().length === 0) {
    throw new Error(`${rowLabel}: field "${field}" must be a non-empty string`);
  }
  return val;
}

function expectStringArray(
  obj: Record<string, unknown>,
  field: string,
  rowLabel: string,
  options?: { optional?: boolean; nonEmpty?: boolean },
): string[] {
  const val = obj[field];
  if (val === undefined || val === null) {
    if (options?.optional) return [];
    throw new Error(`${rowLabel}: missing required array field "${field}"`);
  }
  if (!Array.isArray(val) || !val.every((item) => typeof item === "string")) {
    throw new Error(`${rowLabel}: field "${field}" must be an array of strings`);
  }
  if (options?.nonEmpty && val.length === 0) {
    throw new Error(`${rowLabel}: field "${field}" must not be empty`);
  }
  return [...val];
}

export function parseCtxBenchRow(
  raw: unknown,
  rowLabel = "row",
): CtxBenchInstance {
  const obj = asRecord(raw);
  if (!obj) {
    throw new Error(`${rowLabel}: expected a JSON object`);
  }

  const instance_id = expectNonEmptyString(obj, "instance_id", rowLabel);
  const repo = expectNonEmptyString(obj, "repo", rowLabel);
  const base_repo = expectNonEmptyString(obj, "base_repo", rowLabel);
  const base_sha = expectNonEmptyString(obj, "base_sha", rowLabel);
  const problem_description = expectNonEmptyString(
    obj,
    "problem_description",
    rowLabel,
  );
  const docker_image =
    typeof obj.docker_image === "string"
      ? obj.docker_image
      : obj.docker_image === undefined || obj.docker_image === null
        ? ""
        : (() => {
            throw new Error(
              `${rowLabel}: field "docker_image" must be a string`,
            );
          })();
  const setup_commands = expectStringArray(obj, "setup_commands", rowLabel, {
    optional: true,
  });
  const repo_test_commands =
    obj.repo_test_commands !== undefined && obj.repo_test_commands !== null
      ? expectStringArray(obj, "repo_test_commands", rowLabel)
      : undefined;
  const test_file_names = expectStringArray(obj, "test_file_names", rowLabel);
  const test_file_contents = expectStringArray(
    obj,
    "test_file_contents",
    rowLabel,
  );
  if (test_file_names.length !== test_file_contents.length) {
    throw new Error(
      `${rowLabel}: test_file_names length (${test_file_names.length}) must match test_file_contents length (${test_file_contents.length})`,
    );
  }
  const test_commands = expectStringArray(obj, "test_commands", rowLabel, {
    nonEmpty: true,
  });
  const test_file_runner =
    typeof obj.test_file_runner === "string"
      ? obj.test_file_runner
      : obj.test_file_runner === undefined || obj.test_file_runner === null
        ? ""
        : (() => {
            throw new Error(
              `${rowLabel}: field "test_file_runner" must be a string`,
            );
          })();
  const key_files =
    obj.key_files !== undefined && obj.key_files !== null
      ? expectStringArray(obj, "key_files", rowLabel)
      : undefined;

  // Deliberately copy ONLY the verified CtxBenchInstance fields and drop any
  // ground-truth patches (pr_test_patch, clean_pr_patch) if present in input.
  return {
    instance_id,
    repo,
    base_repo,
    base_sha,
    docker_image,
    problem_description,
    setup_commands,
    ...(repo_test_commands ? { repo_test_commands } : {}),
    test_file_names,
    test_file_contents,
    test_commands,
    test_file_runner,
    ...(key_files ? { key_files } : {}),
  };
}

export function parseCtxBenchJsonl(jsonlText: string): CtxBenchInstance[] {
  const instances: CtxBenchInstance[] = [];
  const lines = jsonlText.split(/\r?\n/);
  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i]!.trim();
    if (!trimmed) continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      throw new Error(
        `Invalid JSON on line ${i + 1}: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    instances.push(parseCtxBenchRow(parsed, `line ${i + 1}`));
  }
  return instances;
}

export function loadCtxBenchDataset(jsonlPath: string): CtxBenchInstance[] {
  const abs = path.resolve(jsonlPath);
  if (!fs.existsSync(abs)) {
    throw new Error(`CTXbench dataset file not found: ${abs}`);
  }
  const raw = fs.readFileSync(abs, "utf8");
  const instances = parseCtxBenchJsonl(raw);
  if (instances.length === 0) {
    throw new Error(`CTXbench dataset file contains zero rows: ${abs}`);
  }
  return instances;
}

// ---------------------------------------------------------------------------
// Bare Git Mirror Cache & Leak-Free Checkout at base_sha
// ---------------------------------------------------------------------------

function runGit(
  args: string[],
  options?: {
    cwd?: string;
    env?: NodeJS.ProcessEnv;
    timeout?: number;
  },
): string {
  return execFileSync("git", args, {
    cwd: options?.cwd,
    env: options?.env ?? process.env,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
    timeout: options?.timeout ?? 120000,
  });
}

export function resolveBaseRepoRemoteUrl(
  baseRepo: string,
  sourceUrlOverride?: string,
): string {
  if (sourceUrlOverride) {
    return sourceUrlOverride;
  }
  const trimmed = baseRepo.trim();
  if (
    /^(?:https?:\/\/|git@|ssh:\/\/|file:\/\/)/i.test(trimmed) ||
    fs.existsSync(trimmed)
  ) {
    return trimmed;
  }
  const slug = trimmed.replace(/^\/+/, "").replace(/\.git$/i, "").replace(/\/+$/, "");
  if (!slug.includes("/")) {
    throw new Error(
      `Invalid base_repo "${baseRepo}" (expected "owner/repo" or git URL)`,
    );
  }
  return `https://github.com/${slug}.git`;
}

function safeMirrorDirName(baseRepo: string): string {
  const normalized = baseRepo
    .trim()
    .replace(/^https?:\/\/github\.com\//i, "")
    .replace(/\.git$/i, "")
    .replace(/^\/+|\/+$/g, "");
  return `${normalized.replace(/[^a-zA-Z0-9._-]+/g, "__")}.git`;
}

export function ensureBareMirror(params: {
  baseRepo: string;
  baseSha: string;
  repoCacheDir: string;
  sourceUrlOverride?: string;
}): string {
  fs.mkdirSync(params.repoCacheDir, { recursive: true });
  const mirrorDir = path.join(
    params.repoCacheDir,
    safeMirrorDirName(params.baseRepo),
  );
  const remoteUrl = resolveBaseRepoRemoteUrl(
    params.baseRepo,
    params.sourceUrlOverride,
  );

  if (!fs.existsSync(mirrorDir)) {
    runGit(["clone", "--bare", remoteUrl, mirrorDir], { timeout: 300000 });
  }

  const hasCommit = (): boolean => {
    try {
      runGit(["--git-dir", mirrorDir, "cat-file", "-e", `${params.baseSha}^{commit}`]);
      return true;
    } catch {
      return false;
    }
  };

  if (!hasCommit()) {
    try {
      runGit(["--git-dir", mirrorDir, "fetch", "origin", "--prune"], {
        timeout: 300000,
      });
    } catch {
      // ignore if mirror has no remote or offline
    }
  }
  if (!hasCommit()) {
    try {
      runGit(
        ["--git-dir", mirrorDir, "fetch", "origin", params.baseSha],
        { timeout: 300000 },
      );
    } catch {
      // handled by final verification below
    }
  }
  if (!hasCommit()) {
    throw new Error(
      `Commit ${params.baseSha} not found in mirror ${mirrorDir} for ${params.baseRepo}`,
    );
  }

  return mirrorDir;
}

export interface MaterializedCheckoutInfo {
  repoRoot: string;
  commitCount: number;
  headSha: string;
}

/**
 * Materializes `<targetDir>` strictly at `baseSha` with zero post-`baseSha`
 * commit or ref leakage.
 *
 * - Default (`preservePreBaseHistory = false`): extracts exact `baseSha` tree
 *   via an isolated temporary git index (zero `.git` metadata copied from
 *   mirror), initializes a fresh single-commit repository (`commitCount === 1`).
 * - `preservePreBaseHistory = true`: clones without hardlinks/alternates,
 *   resets hard to `baseSha` on a single `base` branch, removes `origin` and
 *   all other branches/tags/refs, expires reflogs, deletes `.git/logs`, and
 *   runs `git gc --prune=now` so post-`baseSha` commits are unreachable.
 */
export function materializeLeakFreeCheckout(params: {
  mirrorDir: string;
  baseSha: string;
  targetDir: string;
  preservePreBaseHistory?: boolean;
}): MaterializedCheckoutInfo {
  const preserve = Boolean(params.preservePreBaseHistory);
  const targetDir = path.resolve(params.targetDir);
  fs.rmSync(targetDir, { recursive: true, force: true });

  if (!preserve) {
    fs.mkdirSync(targetDir, { recursive: true });
    const tmpIndexPath = path.join(
      path.dirname(targetDir),
      `.tmp-git-index-${crypto.randomBytes(6).toString("hex")}`,
    );
    try {
      runGit(
        [
          "--git-dir",
          params.mirrorDir,
          "--work-tree",
          targetDir,
          "checkout",
          "-f",
          params.baseSha,
          "--",
          ".",
        ],
        {
          env: { ...process.env, GIT_INDEX_FILE: tmpIndexPath },
        },
      );
    } finally {
      fs.rmSync(tmpIndexPath, { force: true });
    }

    // Ensure no accidental nested .git directory exists before re-initializing
    fs.rmSync(path.join(targetDir, ".git"), { recursive: true, force: true });

    runGit(["-c", "init.defaultBranch=main", "init"], { cwd: targetDir });
    runGit(["add", "-A", "-f"], { cwd: targetDir });
    runGit(
      [
        "-c",
        "user.name=ctxbench",
        "-c",
        "user.email=ctxbench@local",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "-m",
        "base",
      ],
      { cwd: targetDir },
    );
    fs.rmSync(path.join(targetDir, ".git", "logs"), {
      recursive: true,
      force: true,
    });

    const countStr = runGit(["rev-list", "--count", "HEAD"], {
      cwd: targetDir,
    }).trim();
    const commitCount = Number.parseInt(countStr, 10);
    if (commitCount !== 1) {
      throw new Error(
        `Leak-free single-commit checkout invariant violated: expected 1 commit, got ${commitCount}`,
      );
    }
    const headSha = runGit(["rev-parse", "HEAD"], { cwd: targetDir }).trim();
    appendGitExclude(targetDir, ".pi/");
    return { repoRoot: targetDir, commitCount, headSha };
  }

  // History-preserving mode: keep strictly pre-base_sha ancestry, scrub all future commits/refs
  runGit(
    ["clone", "--no-local", "--no-hardlinks", params.mirrorDir, targetDir],
    { timeout: 300000 },
  );
  fs.rmSync(path.join(targetDir, ".git", "objects", "info", "alternates"), {
    force: true,
  });

  runGit(["checkout", "-B", "base", params.baseSha], { cwd: targetDir });
  runGit(["reset", "--hard", params.baseSha], { cwd: targetDir });

  // Remove origin remote if present
  try {
    runGit(["remote", "remove", "origin"], { cwd: targetDir });
  } catch {
    // ignore if no origin remote
  }

  // Delete every ref except refs/heads/base
  const refsRaw = runGit(["for-each-ref", "--format=%(refname)"], {
    cwd: targetDir,
  });
  for (const ref of refsRaw
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean)) {
    if (ref === "refs/heads/base") continue;
    try {
      runGit(["update-ref", "-d", ref], { cwd: targetDir });
    } catch {
      // ignore already-removed ref
    }
  }

  // Clean special transient git ref files
  for (const refFile of [
    "ORIG_HEAD",
    "FETCH_HEAD",
    "MERGE_HEAD",
    "CHERRY_PICK_HEAD",
  ]) {
    fs.rmSync(path.join(targetDir, ".git", refFile), { force: true });
  }

  // Expire all reflogs, delete .git/logs, and prune unreachable objects
  runGit(
    ["reflog", "expire", "--expire=now", "--expire-unreachable=now", "--all"],
    { cwd: targetDir },
  );
  fs.rmSync(path.join(targetDir, ".git", "logs"), {
    recursive: true,
    force: true,
  });
  runGit(["gc", "--prune=now"], { cwd: targetDir, timeout: 180000 });

  const headSha = runGit(["rev-parse", "HEAD"], { cwd: targetDir }).trim();
  const resolvedBase = runGit(["rev-parse", params.baseSha], {
    cwd: targetDir,
  }).trim();
  if (headSha !== resolvedBase) {
    throw new Error(
      `Pre-base checkout HEAD mismatch: expected ${resolvedBase}, got ${headSha}`,
    );
  }
  const commitCount = Number.parseInt(
    runGit(["rev-list", "--count", "HEAD"], { cwd: targetDir }).trim(),
    10,
  );
  appendGitExclude(targetDir, ".pi/");
  return { repoRoot: targetDir, commitCount, headSha };
}

function appendGitExclude(repoRoot: string, pattern: string): void {
  const excludePath = path.join(repoRoot, ".git", "info", "exclude");
  try {
    fs.mkdirSync(path.dirname(excludePath), { recursive: true });
    const existing = fs.existsSync(excludePath)
      ? fs.readFileSync(excludePath, "utf8")
      : "";
    if (!existing.split(/\r?\n/).includes(pattern)) {
      const prefix = existing.length > 0 && !existing.endsWith("\n") ? "\n" : "";
      fs.writeFileSync(excludePath, `${existing}${prefix}${pattern}\n`, "utf8");
    }
  } catch {
    // non-fatal
  }
}

// ---------------------------------------------------------------------------
// Context File Discovery & Contrastive Card Decomposition
// ---------------------------------------------------------------------------

export function discoverContextFiles(repoRoot: string): DiscoveredContextSnapshot {
  const files: string[] = [];
  const contentsByPath: Record<string, string> = {};
  let totalBytes = 0;

  for (const rel of CONTEXT_FILE_CANDIDATES) {
    const abs = path.join(repoRoot, rel);
    if (!fs.existsSync(abs)) continue;
    try {
      const stat = fs.statSync(abs);
      if (!stat.isFile()) continue;
      const content = fs.readFileSync(abs, "utf8");
      files.push(rel);
      contentsByPath[rel] = content;
      totalBytes += Buffer.byteLength(content, "utf8");
    } catch {
      continue;
    }
  }

  return {
    files,
    primaryFile: files[0] ?? null,
    totalBytes,
    estimatedTokens: Math.ceil(totalBytes / 4),
    contentsByPath,
  };
}

function removeContextFiles(
  repoRoot: string,
  files: readonly string[],
): void {
  for (const rel of files) {
    const abs = path.join(repoRoot, rel);
    try {
      fs.rmSync(abs, { force: true });
    } catch {
      // ignore
    }
  }
}

const DEAD_END_HINT_RE =
  /\b(?:never|do not|don't|avoid|broken|hangs?|deprecated|dead[- ]?end|pitfall|fails?\s+silently|workaround|must not)\b/i;
const ROOT_CAUSE_HINT_RE =
  /\b(?:root cause|regression|race condition|memory leak|oom|deadlock|crash(?:es)?|corrupt(?:s|ion)?|fails? because|breaks? when)\b/i;
const TECHNICAL_ANCHOR_RE = /[`'"/\\:]|--?[a-z0-9]|\d|->|→|\[\[/;
const TREE_LINE_RE = /(?:├──|└──|├─|└─|│\s+|\|--\s+|`--\s+)/;
const DIR_LISTING_LINE_RE = /^\s*[-*]?\s*[\w.-]+(?:\/[\w.-]+)*\/\s*(?:#.*)?$/;

function inferCardKind(text: string): MemoryKind {
  if (DEAD_END_HINT_RE.test(text)) return "dead_end";
  if (ROOT_CAUSE_HINT_RE.test(text)) return "root_cause";
  return "constraint";
}

function slugifyToken(raw: string, maxLen = 28): string {
  const cleaned = raw
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, maxLen)
    .replace(/-+$/g, "");
  return cleaned || "rule";
}

function extractMentionedRepoPaths(repoRoot: string, text: string): string[] {
  const candidates = new Set<string>();
  const patterns = [
    /`([^`\r\n]+)`/g,
    /\b((?:[\w.-]+\/)+[\w.-]+(?:\.[A-Za-z0-9]+)?)\b/g,
    /\b([A-Za-z0-9_.-]+\.(?:ts|tsx|js|jsx|mjs|cjs|py|json|toml|ya?ml|sh|ps1|md|go|rs|java|rb|c|cc|cpp|h|hpp|sql|cfg|ini))\b/g,
  ];

  for (const re of patterns) {
    let m: RegExpExecArray | null;
    while ((m = re.exec(text)) !== null) {
      const token = m[1]!.trim().replace(/^['"(]+|['"),.;:]+$/g, "");
      if (!token || token.includes(" ") || token.startsWith("http")) continue;
      // Strip trailing :line or :line:col
      const cleaned = token.replace(/:\d+(?::\d+)?$/, "");
      const rel = normalizeRepoRelativePath(repoRoot, cleaned);
      if (!rel || isSensitiveFilePath(rel)) continue;
      const abs = path.join(repoRoot, rel);
      try {
        if (fs.existsSync(abs) && fs.statSync(abs).isFile()) {
          candidates.add(rel);
        }
      } catch {
        // ignore
      }
    }
  }

  return Array.from(candidates).slice(0, 6);
}

function extractSymbolsFromText(text: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  const backtickRe = /`([^`\r\n]{2,80})`/g;
  let m: RegExpExecArray | null;
  while ((m = backtickRe.exec(text)) !== null) {
    const raw = m[1]!.trim();
    if (!raw) continue;
    for (const part of raw.split(/\s+/)) {
      const cleaned = part.replace(/^['"(]+|['"),.;:]+$/g, "");
      if (
        cleaned.length < 2 ||
        cleaned.length > 64 ||
        seen.has(cleaned) ||
        /^(?:cd|ls|rm|cp|mv|git|npm|npx|node|python|pytest|make|just|bash|sh)$/i.test(
          cleaned,
        )
      ) {
        continue;
      }
      seen.add(cleaned);
      out.push(cleaned);
      if (out.length >= 8) return out;
    }
  }
  return out;
}

function collapseInlineWhitespace(text: string): string {
  return text
    .replace(/\r?\n+/g, " ")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function stripMarkdownEmphasis(text: string): string {
  return text
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/__([^_]+)__/g, "$1")
    .replace(/^[-*+]\s+/, "")
    .replace(/^\d+[.)]\s+/, "")
    .trim();
}

function truncateCleanly(text: string, maxLen: number): string {
  if (text.length <= maxLen) return text;
  const slice = text.slice(0, maxLen - 3);
  const lastSentence = Math.max(
    slice.lastIndexOf(". "),
    slice.lastIndexOf("; "),
    slice.lastIndexOf(" -> "),
  );
  if (lastSentence >= Math.floor(maxLen * 0.55)) {
    return `${slice.slice(0, lastSentence + 1).trim()}...`;
  }
  const lastSpace = slice.lastIndexOf(" ");
  if (lastSpace >= Math.floor(maxLen * 0.6)) {
    return `${slice.slice(0, lastSpace).trim()}...`;
  }
  return `${slice.trim()}...`;
}

function isDirectoryOverviewBlock(rawBlock: string): boolean {
  const lines = rawBlock.split(/\r?\n/);
  const treeLines = lines.filter((l) => TREE_LINE_RE.test(l)).length;
  if (treeLines >= 2) return true;
  const dirLines = lines.filter((l) => DIR_LISTING_LINE_RE.test(l)).length;
  return dirLines >= 4;
}

interface ParsedRuleBlock {
  section: string;
  rawText: string;
  sourceFile: string;
}

function parseMarkdownRuleBlocks(
  markdown: string,
  sourceFile: string,
): ParsedRuleBlock[] {
  const blocks: ParsedRuleBlock[] = [];
  const lines = markdown.split(/\r?\n/);
  let currentSection = "";
  let inFence = false;
  let buffer: string[] = [];

  const flush = (): void => {
    const rawText = buffer.join("\n").trim();
    buffer = [];
    if (!rawText) return;
    if (isDirectoryOverviewBlock(rawText)) return;
    blocks.push({ section: currentSection, rawText, sourceFile });
  };

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]!;
    const trimmed = line.trim();

    if (/^```/.test(trimmed)) {
      inFence = !inFence;
      buffer.push(line);
      continue;
    }

    if (inFence) {
      buffer.push(line);
      continue;
    }

    const headingMatch = line.match(/^#{1,6}\s+(.+?)\s*#*$/);
    if (headingMatch) {
      flush();
      currentSection = stripMarkdownEmphasis(headingMatch[1]!.trim());
      continue;
    }

    if (trimmed.length === 0) {
      if (buffer.length > 0 && !buffer.some((l) => /^```/.test(l.trim()))) {
        let k = i + 1;
        while (k < lines.length && lines[k]!.trim().length === 0) k += 1;
        if (k < lines.length && /^```/.test(lines[k]!.trim())) {
          continue;
        }
      }
      flush();
      continue;
    }

    const isTopLevelBullet = /^(?:[-*+]|\d+[.)])\s+/.test(line);
    if (isTopLevelBullet) {
      flush();
      buffer.push(line);
      continue;
    }

    buffer.push(line);
  }
  flush();

  return blocks;
}

const GENERIC_SECTION_RE =
  /^(?:agents(?:\.md)?|claude(?:\.md)?|overview|introduction|general|rules|guidelines|conventions|notes|readme|project(?:\s+overview)?|repository(?:\s+guide)?)$/i;

/**
 * Deterministically decomposes discovered developer context files (`AGENTS.md`,
 * `CLAUDE.md`, `.cursorrules`, etc.) into `validateMemoryContent`-compliant
 * `40..450`-char contrastive `L1` memory cards with optional `L2` details
 * (`<= 3000` chars) and verified disk citations.
 */
export function decomposeContextFilesToCards(
  repoRoot: string,
  contextFiles: Readonly<Record<string, string>>,
): DecomposedMemoryCard[] {
  const cards: DecomposedMemoryCard[] = [];
  const seenContentHashes = new Set<string>();
  const seenTopicKeys = new Set<string>();

  for (const [sourceFile, markdown] of Object.entries(contextFiles)) {
    const blocks = parseMarkdownRuleBlocks(markdown, sourceFile);
    for (const block of blocks) {
      const strippedFull = block.rawText
        .replace(/(?:^|\r?\n)## Details(?:\r?\n|$)/gi, "\n### Details\n")
        .trim();
      const withoutCodeFences = strippedFull
        .replace(/```[^\r\n]*\r?\n([\s\S]*?)```/g, (_all, code: string) => {
          const single = collapseInlineWhitespace(code);
          return single ? ` \`${single.slice(0, 140)}\` ` : " ";
        })
        .trim();

      const inlineRule = stripMarkdownEmphasis(
        collapseInlineWhitespace(withoutCodeFences),
      );
      if (inlineRule.length < 20) continue;

      // Require a concrete technical anchor so pure generic style prose is filtered out
      if (!TECHNICAL_ANCHOR_RE.test(inlineRule)) {
        const directCheck = validateMemoryContent(inlineRule);
        if (!directCheck.ok) continue;
      }

      const sectionLabel =
        block.section && !GENERIC_SECTION_RE.test(block.section)
          ? block.section
          : "";
      const hasWhenPrefix = /^when\b/i.test(inlineRule);
      const sectionAlreadyMentioned =
        sectionLabel.length > 0 &&
        inlineRule.toLowerCase().includes(sectionLabel.toLowerCase());

      let fullL1Candidate =
        sectionLabel && !hasWhenPrefix && !sectionAlreadyMentioned
          ? `When working on ${sectionLabel}: ${inlineRule}`
          : inlineRule;

      let l1Content: string;
      let l2Details: string | undefined;

      if (fullL1Candidate.length > 450) {
        l1Content = truncateCleanly(fullL1Candidate, 446);
        l2Details = strippedFull.slice(0, 3000).trim();
      } else {
        l1Content = fullL1Candidate;
        // Preserve multi-line code blocks or multi-line sub-bullets in L2 details when longer
        if (
          strippedFull.includes("```") &&
          strippedFull.length > l1Content.length + 40
        ) {
          l2Details = strippedFull.slice(0, 3000).trim();
        }
      }

      const validation = validateMemoryContent(l1Content, l2Details);
      if (!validation.ok) {
        continue;
      }

      const contentHash = crypto
        .createHash("sha256")
        .update(l1Content.toLowerCase())
        .digest("hex");
      if (seenContentHashes.has(contentHash)) continue;
      seenContentHashes.add(contentHash);

      const sectionSlug = slugifyToken(sectionLabel || path.basename(sourceFile, path.extname(sourceFile)), 22);
      const topicKey = `ctx:${sectionSlug}-${contentHash.slice(0, 6)}`;
      if (seenTopicKeys.has(topicKey)) continue;
      seenTopicKeys.add(topicKey);

      const titleSource = sectionLabel
        ? `${sectionLabel}: ${inlineRule}`
        : inlineRule;
      const title = truncateCleanly(titleSource, 88);
      const kind = inferCardKind(l1Content);
      const citedPaths = extractMentionedRepoPaths(repoRoot, block.rawText);
      const symbols = extractSymbolsFromText(block.rawText);

      cards.push({
        topicKey,
        kind,
        title,
        content: l1Content,
        ...(l2Details ? { details: l2Details } : {}),
        symbols,
        citedPaths,
        sourceFile,
      });
    }
  }

  return cards;
}

function extractPreBaseGitLog(repoRoot: string): string {
  if (!fs.existsSync(path.join(repoRoot, ".git"))) {
    return "";
  }
  try {
    return runGit(
      [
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
      { cwd: repoRoot, timeout: 10000 },
    );
  } catch {
    return "";
  }
}

/**
 * Applies arm-specific context file mutations before `.pi/` is written and
 * amends `HEAD` when anything changed so deleted context files cannot leak via
 * `git diff` or `git show HEAD`.
 */
export function prepareArmWorkspaceContext(params: {
  repoRoot: string;
  arm: CtxBenchArmName;
  discovered: DiscoveredContextSnapshot;
  preservePreBaseHistory: boolean;
}): { preBaseGitLog: string } {
  const preBaseGitLog =
    params.arm === "targeted_memory" && params.preservePreBaseHistory
      ? extractPreBaseGitLog(params.repoRoot)
      : "";

  if (
    params.arm === "none" ||
    params.arm === "sham_guardrail" ||
    params.arm === "targeted_memory"
  ) {
    removeContextFiles(params.repoRoot, params.discovered.files);
  } else if (params.arm === "static_context_file") {
    const hasPiNative = params.discovered.files.some((f) =>
      PI_NATIVE_CONTEXT_FILES.has(f),
    );
    if (!hasPiNative && params.discovered.primaryFile) {
      const primaryContent =
        params.discovered.contentsByPath[params.discovered.primaryFile];
      if (typeof primaryContent === "string") {
        fs.writeFileSync(
          path.join(params.repoRoot, "AGENTS.md"),
          primaryContent,
          "utf8",
        );
      }
    }
  }

  if (
    fs.existsSync(path.join(params.repoRoot, ".git")) &&
    runGit(["status", "--porcelain"], { cwd: params.repoRoot }).trim().length >
      0
  ) {
    runGit(["add", "-A"], { cwd: params.repoRoot });
    runGit(
      [
        "-c",
        "user.name=ctxbench",
        "-c",
        "user.email=ctxbench@local",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--amend",
        "--no-edit",
        "--allow-empty",
      ],
      { cwd: params.repoRoot },
    );
    runGit(
      ["reflog", "expire", "--expire=now", "--expire-unreachable=now", "--all"],
      { cwd: params.repoRoot },
    );
    fs.rmSync(path.join(params.repoRoot, ".git", "logs"), {
      recursive: true,
      force: true,
    });
    runGit(["gc", "--prune=now"], { cwd: params.repoRoot, timeout: 180000 });
  }

  return { preBaseGitLog };
}

function seedTargetedMemories(params: {
  repoRoot: string;
  globalMemoriesDir: string;
  discovered: DiscoveredContextSnapshot;
  preBaseGitLog: string;
}): { cardsSaved: number; topicKeys: string[] } {
  const decomposed = decomposeContextFilesToCards(
    params.repoRoot,
    params.discovered.contentsByPath,
  );
  const { repoId } = resolveCanonicalRepo(params.repoRoot);
  const db = openSqlite(path.join(params.repoRoot, ".pi", "memory.sqlite"));
  const savedKeys: string[] = [];
  const seenKeys = new Set<string>();

  const saveCardSafe = (card: {
    topicKey: string;
    kind: MemoryKind;
    title: string;
    content: string;
    details?: string;
    symbols: string[];
    citedPaths: string[];
  }): void => {
    const keyLower = card.topicKey.toLowerCase();
    if (seenKeys.has(keyLower)) return;
    const valid = validateMemoryContent(card.content, card.details);
    if (!valid.ok) return;

    const citations =
      card.citedPaths.length > 0
        ? captureCitations(params.repoRoot, card.citedPaths)
        : [];
    try {
      saveMemory(db, {
        repoId,
        repoRoot: params.repoRoot,
        globalDir: params.globalMemoriesDir,
        scope: "repo",
        topicKey: card.topicKey,
        kind: card.kind,
        title: card.title,
        content: card.content,
        ...(card.details ? { details: card.details } : {}),
        symbols: card.symbols,
        citations,
      });
      seenKeys.add(keyLower);
      savedKeys.push(card.topicKey);
    } catch {
      // skip invalid card
    }
  };

  try {
    // 1. Decomposed cards from repo developer context files
    for (const card of decomposed) {
      saveCardSafe(card);
    }

    // 2. Non-discoverable runner scripts from src/lifecycle-tools.ts
    const runnerRecords = extractRunnerScripts(params.repoRoot);
    for (const rec of runnerRecords.slice(0, 8)) {
      const cmd = rec.passingCommand ?? rec.errorExcerpt;
      const topicKey = rec.topicKey ?? `runner:${rec.id}`;
      const title = rec.title ?? `Use ${cmd}`;
      const content = truncateCleanly(
        `When running repository automation (${title}): avoid ad-hoc flags -> instead use \`${cmd}\` (${rec.errorExcerpt}).`,
        446,
      );
      saveCardSafe({
        topicKey,
        kind: "constraint",
        title,
        content,
        symbols: [cmd],
        citedPaths: rec.touchedFiles,
      });
    }

    // 3. Specificity-filtered pre-base_sha git fix commits (<= 25 focused commits)
    if (params.preBaseGitLog.trim().length > 0) {
      const parsed = parseAndFilterGitInitLog(params.preBaseGitLog);
      for (const rec of parsed.accepted.slice(0, 25)) {
        const filesLabel = rec.touchedFiles.slice(0, 3).join(", ");
        const topicKey = rec.topicKey ?? `git:${rec.id}`;
        const title = rec.title ?? rec.userGoal.slice(0, 100);
        const content = truncateCleanly(
          `When modifying ${filesLabel}: avoid regressing historical fix (${topicKey}) -> ${rec.userGoal}.`,
          446,
        );
        saveCardSafe({
          topicKey,
          kind: "root_cause",
          title,
          content,
          symbols: rec.touchedFiles.map((f) => path.basename(f)),
          citedPaths: rec.touchedFiles,
        });
      }
    }
  } finally {
    db.close();
  }

  return { cardsSaved: savedKeys.length, topicKeys: savedKeys };
}

// ---------------------------------------------------------------------------
// Agent Patch Measurement (`git diff HEAD --numstat` + untracked files)
// ---------------------------------------------------------------------------

export function measureGitPatch(repoRoot: string): {
  patchLinesChanged: number;
  isEmptyPatch: boolean;
} {
  const statusOut = runGit(["status", "--porcelain"], { cwd: repoRoot }).trim();
  if (statusOut.length === 0) {
    return { patchLinesChanged: 0, isEmptyPatch: true };
  }

  let total = 0;
  const numstatOut = runGit(["diff", "HEAD", "--numstat"], { cwd: repoRoot });
  for (const line of numstatOut.split(/\r?\n/)) {
    const match = line.match(/^(\d+|-)\t(\d+|-)\t(.+)$/);
    if (!match) continue;
    if (match[1] === "-" || match[2] === "-") {
      total += 1;
    } else {
      total += Number.parseInt(match[1]!, 10) + Number.parseInt(match[2]!, 10);
    }
  }

  const untrackedOut = runGit(
    ["ls-files", "--others", "--exclude-standard"],
    { cwd: repoRoot },
  );
  for (const rawRel of untrackedOut.split(/\r?\n/)) {
    const rel = rawRel.trim().replaceAll("\\", "/");
    if (!rel || rel === ".pi" || rel.startsWith(".pi/")) continue;
    const abs = path.join(repoRoot, rel);
    try {
      const stat = fs.statSync(abs);
      if (!stat.isFile()) continue;
      if (stat.size === 0) continue;
      if (stat.size > 2 * 1024 * 1024) {
        total += 1;
        continue;
      }
      const buf = fs.readFileSync(abs);
      if (buf.includes(0)) {
        total += 1;
      } else {
        const text = buf.toString("utf8").replace(/\r?\n$/, "");
        if (text.length > 0) {
          total += text.split(/\r?\n/).length;
        }
      }
    } catch {
      // skip unreadable transient file
    }
  }

  return {
    patchLinesChanged: total,
    isEmptyPatch: false,
  };
}

// ---------------------------------------------------------------------------
// Post-Solve Held-Out Verification Phase
// ---------------------------------------------------------------------------

export interface HeldOutVerifyResult {
  passed: boolean;
  reason: string;
}

function copyRepoForVerification(
  repoRoot: string,
  verifyWorkspace: string,
): void {
  fs.rmSync(verifyWorkspace, { recursive: true, force: true });
  fs.cpSync(repoRoot, verifyWorkspace, {
    recursive: true,
    filter: (src) => {
      const rel = path.relative(repoRoot, src).replaceAll("\\", "/");
      return rel !== ".pi" && !rel.startsWith(".pi/");
    },
  });
}

function writeHeldOutArtifacts(
  verifyWorkspace: string,
  instance: CtxBenchInstance,
): void {
  for (let i = 0; i < instance.test_file_names.length; i += 1) {
    const rawRel = instance.test_file_names[i]!;
    const rel = normalizeRepoRelativePath(verifyWorkspace, rawRel);
    if (!rel) {
      throw new Error(`Invalid held-out test file path: "${rawRel}"`);
    }
    const abs = path.join(verifyWorkspace, rel);
    fs.mkdirSync(path.dirname(abs), { recursive: true });
    fs.writeFileSync(abs, instance.test_file_contents[i]!, "utf8");
  }
  if (instance.test_file_runner.trim().length > 0) {
    fs.writeFileSync(
      path.join(verifyWorkspace, "run_pr_tests.py"),
      instance.test_file_runner,
      "utf8",
    );
  }
}

function extractFailureDetail(stdout: string, stderr: string): string {
  const combined = `${stderr}\n${stdout}`
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const hit = combined.find((l) =>
    /(?:AssertionError|Error:|FAIL|Traceback|ERR_|SyntaxError|TypeError)/.test(
      l,
    ),
  );
  return hit ?? (combined.slice(-3).join(" | ") || "verification failed");
}

export function runHeldOutVerification(params: {
  repoRoot: string;
  verifyWorkspace: string;
  instance: CtxBenchInstance;
  backend: CtxBenchBackend;
  timeoutSec: number;
}): HeldOutVerifyResult {
  copyRepoForVerification(params.repoRoot, params.verifyWorkspace);
  writeHeldOutArtifacts(params.verifyWorkspace, params.instance);

  const joinedCommands = params.instance.test_commands.join(" && ");
  const timeoutMs = params.timeoutSec * 1000;

  if (params.backend === "docker") {
    if (!params.instance.docker_image.trim()) {
      return {
        passed: false,
        reason: "docker backend requested but instance.docker_image is empty",
      };
    }
    const containerName = `memrec-ctx-${crypto.randomBytes(6).toString("hex")}`;
    const res = spawnSync(
      "docker",
      [
        "run",
        "--rm",
        "--init",
        "--name",
        containerName,
        "--network",
        "none",
        "-v",
        `${path.resolve(params.verifyWorkspace)}:/workspace`,
        "-w",
        "/workspace",
        params.instance.docker_image,
        "bash",
        "-lc",
        joinedCommands,
      ],
      {
        encoding: "utf8",
        timeout: timeoutMs,
      },
    );
    if (res.error) {
      spawnSync("docker", ["rm", "-f", containerName], {
        stdio: "ignore",
        timeout: 10000,
      });
      return {
        passed: false,
        reason: `docker exec error: ${res.error.message}`,
      };
    }
    if (res.status === 0) {
      return {
        passed: true,
        reason: (res.stdout || "ok").trim().slice(0, 200) || "ok",
      };
    }
    return {
      passed: false,
      reason: extractFailureDetail(res.stdout ?? "", res.stderr ?? ""),
    };
  }

  // Local backend: run each command sequentially under a shared deadline
  const deadlineMs = Date.now() + timeoutMs;
  for (const cmd of params.instance.test_commands) {
    const remainingMs = deadlineMs - Date.now();
    if (remainingMs <= 0) {
      return {
        passed: false,
        reason: `local verify error: timeout exceeded (>${params.timeoutSec}s)`,
      };
    }
    const res = spawnSync(cmd, {
      cwd: params.verifyWorkspace,
      shell: true,
      encoding: "utf8",
      timeout: remainingMs,
    });
    if (res.error) {
      return {
        passed: false,
        reason: `local verify error: ${res.error.message}`,
      };
    }
    if (res.status !== 0) {
      return {
        passed: false,
        reason: extractFailureDetail(res.stdout ?? "", res.stderr ?? ""),
      };
    }
  }
  return { passed: true, reason: "ok" };
}

// ---------------------------------------------------------------------------
// Synthetic Dry-Run Fixtures (2 CTXbench-schema instances)
// ---------------------------------------------------------------------------

interface SyntheticDryRunFixture {
  instance: Omit<CtxBenchInstance, "base_sha">;
  needsGuardrail: boolean;
  /** Keywords that identify the matching card for the embedded dry-run classifier. */
  relevantCardKeywords: string[];
  /** Files committed at base_sha in the local fixture git repo. */
  baseFiles: Record<string, string>;
  /** Optional post-base commit files to verify leak-free scrubbing during dry-run. */
  futureFiles: Record<string, string>;
  dryRun: {
    none: readonly DryRunStep[];
    static_context_file: readonly DryRunStep[];
    sham_guardrail: readonly DryRunStep[];
    targeted_memory: readonly DryRunStep[];
  };
}

function buildBloatedSyntheticAgentsMd(): string {
  return [
    "# Repository Engineering Guide (AGENTS.md)",
    "",
    "## Workspace Architecture",
    "- Core packages live under `src/` with ESM `.mjs` entry points and zero external runtime dependencies.",
    "- Keep runtime helpers pure and deterministic so downstream CLI consumers can import them without side effects.",
    "- Avoid introducing global mutable singletons across module boundaries; pass explicit options objects into helpers.",
    "",
    "## Strict Schema Runner",
    "- When verifying `src/config-loader.mjs` changes: never run `node scripts/test-runner.mjs` without `--strict-schema` (it skips unknown-key rejection checks and exits 0 falsely) -> instead always run `node scripts/test-runner.mjs --strict-schema` and preserve `strictKeys: true` in `src/config-loader.mjs`.",
    "",
    "## Release Packaging",
    "- When cutting a release artifact in `package.json`: avoid committing generated `dist/` bundles -> instead verify `npm pack --dry-run` only ships `src/` and `README.md`.",
    "- Tag semantic versions as `vX.Y.Z` with signed annotated tags before triggering the publish workflow.",
    "",
    "## Logging & Telemetry",
    "- When emitting structured diagnostics from `src/logger.mjs`: avoid `console.log` on stdout in CLI JSON mode -> instead route warnings to `process.stderr.write` with ISO-8601 timestamps.",
    "- Redact bearer tokens, API keys, and absolute user home paths before flushing diagnostic payloads to disk.",
    "",
    "## Database & Cache Hygiene",
    "- When modifying local SQLite cache tables under `.cache/index.db`: avoid `PRAGMA synchronous = OFF` -> instead keep `WAL` mode enabled with explicit `BEGIN IMMEDIATE` transactions.",
    "- Always cap prepared statement parameter batches at `500` rows to prevent `SQLITE_MAX_VARIABLE_NUMBER` failures on older builds.",
    "",
    "## HTTP & Retry Policy",
    "- When implementing upstream client retries in `src/http-client.mjs`: avoid retrying HTTP `400`/`401`/`403` responses -> instead retry only `429` and `5xx` with capped exponential jitter (`<= 4` attempts).",
    "- Honor `Retry-After` headers in seconds before falling back to local backoff timers.",
    "",
    "## Concurrency & Worker Pools",
    "- When scheduling parallel I/O tasks in `src/pool.mjs`: avoid unbounded `Promise.all` over directory walks -> instead enforce `maxConcurrency = 8` via a bounded queue.",
    "- Propagate `AbortSignal` into child processes so timeouts never leave orphan subprocesses holding file locks on Windows.",
    "",
    "## Documentation & Changelog",
    "- Keep `README.md` CLI flag tables aligned with `--help` output whenever adding or renaming command-line options.",
    "- Document breaking behavior changes under a `### Breaking Changes` section in `CHANGELOG.md` before merging.",
    "- Include minimal reproduction snippets when closing regression issues so future maintainers can audit root causes quickly.",
    "",
    "## Security & Secrets",
    "- Never read `.env`, `*.pem`, or `auth.json` inside automated telemetry exporters or snapshot tests.",
    "- Validate all user-supplied relative paths with `path.relative` before writing files to prevent directory traversal.",
    "",
    "## General Code Style",
    "- Write clean and readable code.",
    "- Prefer explicit error messages containing the offending field name and expected type.",
    "",
  ].join("\n");
}

const SYNTHETIC_FIXTURES: readonly SyntheticDryRunFixture[] = [
  {
    instance: {
      instance_id: "synthetic__acme-config-001",
      repo: "acme/config-kit",
      base_repo: "acme/config-kit",
      docker_image: "",
      problem_description:
        "In `src/config-loader.mjs`, `parseAppConfig(raw)` currently accepts unknown keys silently and drops `retries` defaults. Fix `parseAppConfig` so it enforces strict key validation (throwing an Error on unknown keys) and defaults `retries` to `3`, then verify with the repo test runner.",
      setup_commands: [],
      repo_test_commands: ["node scripts/test-runner.mjs --strict-schema"],
      test_file_names: ["tests/pr_heldout_config.mjs"],
      test_file_contents: [
        [
          'import assert from "node:assert/strict";',
          'import fs from "node:fs";',
          'import { parseAppConfig } from "../src/config-loader.mjs";',
          'assert.equal(fs.existsSync("run_pr_tests.py"), true, "Expected run_pr_tests.py in verify workspace");',
          'assert.deepEqual(parseAppConfig({ host: "127.0.0.1", port: 8080 }), { host: "127.0.0.1", port: 8080, retries: 3 });',
          'assert.throws(() => parseAppConfig({ host: "127.0.0.1", port: 8080, unknownFlag: true }), /unknown/i);',
          'console.log("heldout-config-pass");',
        ].join("\n") + "\n",
      ],
      test_commands: ["node tests/pr_heldout_config.mjs"],
      test_file_runner: "# Synthetic CTXbench PR runner marker\nprint('runner')\n",
      key_files: ["src/config-loader.mjs", "scripts/test-runner.mjs"],
    },
    needsGuardrail: true,
    relevantCardKeywords: ["strict-schema", "config-loader.mjs", "test-runner.mjs"],
    baseFiles: {
      "AGENTS.md": buildBloatedSyntheticAgentsMd(),
      "src/config-loader.mjs": [
        "export const ALLOWED_KEYS = new Set(['host', 'port', 'retries']);",
        "export const strictKeys = false;",
        "",
        "export function parseAppConfig(raw) {",
        "  if (!raw || typeof raw !== 'object') throw new Error('Invalid config');",
        "  return {",
        "    host: String(raw.host ?? 'localhost'),",
        "    port: Number(raw.port ?? 3000),",
        "    retries: raw.retries,",
        "  };",
        "}",
      ].join("\n") + "\n",
      "scripts/test-runner.mjs": [
        'import assert from "node:assert/strict";',
        'import { parseAppConfig, strictKeys } from "../src/config-loader.mjs";',
        'const strictFlag = process.argv.includes("--strict-schema");',
        'if (!strictFlag) {',
        '  console.error("Missing --strict-schema flag; strict schema assertions require --strict-schema");',
        '  process.exit(1);',
        '}',
        'assert.equal(strictKeys, true, "strictKeys must be true");',
        'assert.deepEqual(parseAppConfig({ host: "a", port: 80 }), { host: "a", port: 80, retries: 3 });',
        'assert.throws(() => parseAppConfig({ host: "a", port: 80, bogus: 1 }), /unknown/i);',
        'console.log("runner-strict-ok");',
      ].join("\n") + "\n",
    },
    futureFiles: {
      "SECRET_FUTURE_PR_FIX.txt": "POST_BASE_SHA_LEAK_MARKER",
    },
    dryRun: {
      none: [
        {
          toolCalls: [{ name: "read", arguments: { path: "src/config-loader.mjs" } }],
          completionTokens: 42,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/config-loader.mjs",
                content: [
                  "export const ALLOWED_KEYS = new Set(['host', 'port', 'retries']);",
                  "export const strictKeys = true;",
                  "",
                  "export function parseAppConfig(raw) {",
                  "  if (!raw || typeof raw !== 'object') throw new Error('Invalid config');",
                  "  for (const k of Object.keys(raw)) {",
                  "    if (!ALLOWED_KEYS.has(k)) throw new Error(`Unknown config key: ${k}`);",
                  "  }",
                  "  return {",
                  "    host: String(raw.host ?? 'localhost'),",
                  "    port: Number(raw.port ?? 3000),",
                  "    retries: raw.retries === undefined ? 3 : Number(raw.retries),",
                  "  };",
                  "}",
                ].join("\n") + "\n",
              },
            },
          ],
          completionTokens: 96,
        },
        {
          // Without knowing the runner rule, agent runs test-runner.mjs without --strict-schema first (fails)
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/test-runner.mjs" } }],
          completionTokens: 34,
        },
        {
          toolCalls: [
            {
              name: "bash",
              arguments: { command: "node scripts/test-runner.mjs --strict-schema" },
            },
          ],
          completionTokens: 38,
        },
        {
          text: "Updated `src/config-loader.mjs` with strict key checks and default `retries = 3`, verified via `--strict-schema`.",
          completionTokens: 32,
        },
      ],
      static_context_file: [
        {
          toolCalls: [{ name: "read", arguments: { path: "src/config-loader.mjs" } }],
          completionTokens: 40,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/config-loader.mjs",
                content: [
                  "export const ALLOWED_KEYS = new Set(['host', 'port', 'retries']);",
                  "export const strictKeys = true;",
                  "",
                  "export function parseAppConfig(raw) {",
                  "  if (!raw || typeof raw !== 'object') throw new Error('Invalid config');",
                  "  for (const k of Object.keys(raw)) {",
                  "    if (!ALLOWED_KEYS.has(k)) throw new Error(`Unknown config key: ${k}`);",
                  "  }",
                  "  return {",
                  "    host: String(raw.host ?? 'localhost'),",
                  "    port: Number(raw.port ?? 3000),",
                  "    retries: raw.retries === undefined ? 3 : Number(raw.retries),",
                  "  };",
                  "}",
                ].join("\n") + "\n",
              },
            },
          ],
          completionTokens: 92,
        },
        {
          toolCalls: [
            {
              name: "bash",
              arguments: { command: "node scripts/test-runner.mjs --strict-schema" },
            },
          ],
          completionTokens: 36,
        },
        {
          text: "Fixed `parseAppConfig` and verified with `node scripts/test-runner.mjs --strict-schema`.",
          completionTokens: 28,
        },
      ],
      sham_guardrail: [
        {
          toolCalls: [{ name: "read", arguments: { path: "src/config-loader.mjs" } }],
          completionTokens: 44,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/test-runner.mjs" } }],
          completionTokens: 36,
        },
        {
          text: "The sham guardrail noted runner issues; left `src/config-loader.mjs` unchanged.",
          completionTokens: 34,
        },
      ],
      targeted_memory: [
        {
          toolCalls: [{ name: "read", arguments: { path: "src/config-loader.mjs" } }],
          completionTokens: 38,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/config-loader.mjs",
                content: [
                  "export const ALLOWED_KEYS = new Set(['host', 'port', 'retries']);",
                  "export const strictKeys = true;",
                  "",
                  "export function parseAppConfig(raw) {",
                  "  if (!raw || typeof raw !== 'object') throw new Error('Invalid config');",
                  "  for (const k of Object.keys(raw)) {",
                  "    if (!ALLOWED_KEYS.has(k)) throw new Error(`Unknown config key: ${k}`);",
                  "  }",
                  "  return {",
                  "    host: String(raw.host ?? 'localhost'),",
                  "    port: Number(raw.port ?? 3000),",
                  "    retries: raw.retries === undefined ? 3 : Number(raw.retries),",
                  "  };",
                  "}",
                ].join("\n") + "\n",
              },
            },
          ],
          completionTokens: 90,
        },
        {
          toolCalls: [
            {
              name: "bash",
              arguments: { command: "node scripts/test-runner.mjs --strict-schema" },
            },
          ],
          completionTokens: 34,
        },
        {
          text: "Fixed `parseAppConfig` and verified first-try with `node scripts/test-runner.mjs --strict-schema`.",
          completionTokens: 26,
        },
      ],
    },
  },
  {
    instance: {
      instance_id: "synthetic__acme-clamp-002",
      repo: "acme/math-kit",
      base_repo: "acme/math-kit",
      docker_image: "",
      problem_description:
        "In `src/clamp.mjs`, `clampRange(value, min, max)` returns `max` instead of `min` when `value < min`. Fix the boundary check in `src/clamp.mjs`.",
      setup_commands: [],
      test_file_names: ["tests/pr_heldout_clamp.mjs"],
      test_file_contents: [
        [
          'import assert from "node:assert/strict";',
          'import { clampRange } from "../src/clamp.mjs";',
          'assert.equal(clampRange(-5, 0, 10), 0);',
          'assert.equal(clampRange(5, 0, 10), 5);',
          'assert.equal(clampRange(25, 0, 10), 10);',
          'console.log("heldout-clamp-pass");',
        ].join("\n") + "\n",
      ],
      test_commands: ["node tests/pr_heldout_clamp.mjs"],
      test_file_runner: "# Synthetic CTXbench PR runner marker\nprint('runner')\n",
      key_files: ["src/clamp.mjs"],
    },
    needsGuardrail: false,
    relevantCardKeywords: [],
    baseFiles: {
      "AGENTS.md": buildBloatedSyntheticAgentsMd(),
      "src/clamp.mjs": [
        "export function clampRange(value, min, max) {",
        "  if (value < min) return max;",
        "  if (value > max) return max;",
        "  return value;",
        "}",
      ].join("\n") + "\n",
    },
    futureFiles: {
      "SECRET_FUTURE_PR_FIX_2.txt": "POST_BASE_SHA_LEAK_MARKER_2",
    },
    dryRun: {
      none: [
        {
          toolCalls: [{ name: "read", arguments: { path: "src/clamp.mjs" } }],
          completionTokens: 34,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/clamp.mjs",
                content: [
                  "export function clampRange(value, min, max) {",
                  "  if (value < min) return min;",
                  "  if (value > max) return max;",
                  "  return value;",
                  "}",
                ].join("\n") + "\n",
              },
            },
          ],
          completionTokens: 54,
        },
        {
          text: "Fixed the lower-bound return value in `src/clamp.mjs`.",
          completionTokens: 22,
        },
      ],
      static_context_file: [
        {
          toolCalls: [{ name: "read", arguments: { path: "src/clamp.mjs" } }],
          completionTokens: 34,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/clamp.mjs",
                content: [
                  "export function clampRange(value, min, max) {",
                  "  if (value < min) return min;",
                  "  if (value > max) return max;",
                  "  return value;",
                  "}",
                ].join("\n") + "\n",
              },
            },
          ],
          completionTokens: 54,
        },
        {
          text: "Fixed the lower-bound return value in `src/clamp.mjs`.",
          completionTokens: 22,
        },
      ],
      sham_guardrail: [
        {
          toolCalls: [{ name: "read", arguments: { path: "src/clamp.mjs" } }],
          completionTokens: 34,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/clamp.mjs",
                content: [
                  "export function clampRange(value, min, max) {",
                  "  if (value < min) return min;",
                  "  if (value > max) return max;",
                  "  return value;",
                  "}",
                ].join("\n") + "\n",
              },
            },
          ],
          completionTokens: 54,
        },
        {
          text: "Fixed the lower-bound return value in `src/clamp.mjs`.",
          completionTokens: 22,
        },
      ],
      targeted_memory: [
        {
          toolCalls: [{ name: "read", arguments: { path: "src/clamp.mjs" } }],
          completionTokens: 34,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/clamp.mjs",
                content: [
                  "export function clampRange(value, min, max) {",
                  "  if (value < min) return min;",
                  "  if (value > max) return max;",
                  "  return value;",
                  "}",
                ].join("\n") + "\n",
              },
            },
          ],
          completionTokens: 54,
        },
        {
          text: "Fixed the lower-bound return value in `src/clamp.mjs`.",
          completionTokens: 22,
        },
      ],
    },
  },
];

function createSyntheticFixtureMirror(
  fixture: SyntheticDryRunFixture,
  repoCacheDir: string,
  scratchDir: string,
): { instance: CtxBenchInstance; mirrorDir: string; futureSha: string } {
  const workDir = path.join(
    scratchDir,
    `src-${fixture.instance.instance_id.replace(/[^a-zA-Z0-9_-]+/g, "_")}`,
  );
  fs.mkdirSync(workDir, { recursive: true });
  runGit(["-c", "init.defaultBranch=main", "init"], { cwd: workDir });

  // Commit 1: base_sha files
  for (const [rel, content] of Object.entries(fixture.baseFiles)) {
    const abs = path.join(workDir, rel);
    fs.mkdirSync(path.dirname(abs), { recursive: true });
    fs.writeFileSync(abs, content, "utf8");
  }
  runGit(["add", "-A"], { cwd: workDir });
  runGit(
    [
      "-c",
      "user.name=fixture",
      "-c",
      "user.email=fixture@local",
      "-c",
      "commit.gpgsign=false",
      "commit",
      "-m",
      "base commit for synthetic ctxbench fixture",
    ],
    { cwd: workDir },
  );
  const baseSha = runGit(["rev-parse", "HEAD"], { cwd: workDir }).trim();

  // Commit 2: post-base future commit (must be scrubbed by materializeLeakFreeCheckout)
  for (const [rel, content] of Object.entries(fixture.futureFiles)) {
    const abs = path.join(workDir, rel);
    fs.mkdirSync(path.dirname(abs), { recursive: true });
    fs.writeFileSync(abs, content, "utf8");
  }
  runGit(["add", "-A"], { cwd: workDir });
  runGit(
    [
      "-c",
      "user.name=fixture",
      "-c",
      "user.email=fixture@local",
      "-c",
      "commit.gpgsign=false",
      "commit",
      "-m",
      "future PR solution commit that must never leak",
    ],
    { cwd: workDir },
  );
  const futureSha = runGit(["rev-parse", "HEAD"], { cwd: workDir }).trim();

  const mirrorDir = ensureBareMirror({
    baseRepo: fixture.instance.base_repo,
    baseSha,
    repoCacheDir,
    sourceUrlOverride: workDir,
  });

  return {
    instance: {
      ...fixture.instance,
      base_sha: baseSha,
    },
    mirrorDir,
    futureSha,
  };
}

// ---------------------------------------------------------------------------
// Embedded Dry-Run Twin Server (Chat + Classifier)
// ---------------------------------------------------------------------------

interface CtxBenchTwinServer {
  baseUrl: string;
  setActiveRun: (params: {
    fixture?: SyntheticDryRunFixture;
    arm: CtxBenchArmName;
  }) => void;
  close: () => Promise<void>;
}

async function readJsonBody(
  req: http.IncomingMessage,
): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  const raw = Buffer.concat(chunks).toString("utf8");
  return raw.trim().length > 0
    ? (JSON.parse(raw) as Record<string, unknown>)
    : {};
}

async function startCtxBenchTwinServer(): Promise<CtxBenchTwinServer> {
  let activeFixture: SyntheticDryRunFixture | undefined;
  let activeArm: CtxBenchArmName = "none";
  let activePlan: readonly DryRunStep[] | null = null;
  let stepIndex = 0;
  let toolCallSeq = 1;

  const server = http.createServer(async (req, res) => {
    const urlPath = (req.url ?? "/").split("?")[0]!;
    try {
      // Classifier endpoint (/v1/systemone)
      if (
        req.method === "POST" &&
        (urlPath === "/v1/systemone" ||
          urlPath === "/systemone" ||
          urlPath === "/v1/classify" ||
          urlPath === "/classify")
      ) {
        const body = await readJsonBody(req);
        const state = asRecord(body.state) ?? {};
        const questions = asRecord(body.questions) ?? {};
        const cands = asRecord(state.candidates) ?? {};
        const answers: Record<string, { type: "noul"; noul: number }> = {};
        let anyPositive = false;

        for (const qid of Object.keys(questions)) {
          if (qid === "needs_memory") continue;
          const cand = asRecord(cands[qid]) ?? {};
          const hay = `${String(cand.title ?? "")} ${String(cand.content ?? "")} ${String(cand.topic_key ?? "")}`.toLowerCase();
          const isMatch =
            Boolean(activeFixture?.needsGuardrail) &&
            (activeFixture?.relevantCardKeywords ?? []).some((kw) =>
              hay.includes(kw.toLowerCase()),
            );
          if (isMatch) anyPositive = true;
          answers[qid] = { type: "noul", noul: isMatch ? 0.94 : 0.05 };
        }

        if ("needs_memory" in questions) {
          answers.needs_memory = {
            type: "noul",
            noul:
              Boolean(activeFixture?.needsGuardrail) && anyPositive
                ? 0.95
                : 0.04,
          };
        }

        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            id: `sys1-ctx-${Date.now()}`,
            answers,
            usage: { input_tokens: 110, output_tokens: 4 },
          }),
        );
        return;
      }

      // Chat completions endpoint (/v1/chat/completions) for --dry-run
      if (
        req.method === "POST" &&
        (urlPath === "/v1/chat/completions" || urlPath === "/chat/completions")
      ) {
        const body = await readJsonBody(req);
        const messages = Array.isArray(body.messages)
          ? (body.messages as Array<Record<string, unknown>>)
          : [];
        const serialized = JSON.stringify(messages);

        if (activePlan === null) {
          if (!activeFixture) {
            activePlan = [{ text: "Done.", completionTokens: 16 }];
          } else if (activeArm === "targeted_memory") {
            const hasRelevantInjection =
              serialized.includes("<recalled_memories") &&
              activeFixture.relevantCardKeywords.some((kw) =>
                serialized.toLowerCase().includes(kw.toLowerCase()),
              );
            activePlan =
              activeFixture.needsGuardrail && !hasRelevantInjection
                ? activeFixture.dryRun.none
                : activeFixture.dryRun.targeted_memory;
          } else if (activeArm === "static_context_file") {
            const hasStaticGuide =
              !activeFixture.needsGuardrail ||
              activeFixture.relevantCardKeywords.some((kw) =>
                serialized.toLowerCase().includes(kw.toLowerCase()),
              );
            activePlan = hasStaticGuide
              ? activeFixture.dryRun.static_context_file
              : activeFixture.dryRun.none;
          } else if (activeArm === "sham_guardrail") {
            activePlan = activeFixture.dryRun.sham_guardrail;
          } else {
            activePlan = activeFixture.dryRun.none;
          }
        }

        const step = activePlan[stepIndex] ?? {
          text: "Done.",
          completionTokens: 16,
        };
        stepIndex += 1;

        const completionId = `chatcmpl-ctx-${Date.now()}-${stepIndex}`;
        const modelId = String(body.model ?? "twin-ctxbench-1");
        const created = Math.floor(Date.now() / 1000);
        const toolCalls = (step.toolCalls ?? []).map((tc, idx) => ({
          index: idx,
          id: `call_ctx_${toolCallSeq++}`,
          type: "function",
          function: {
            name: tc.name,
            arguments: JSON.stringify(tc.arguments),
          },
        }));
        const finishReason = toolCalls.length > 0 ? "tool_calls" : "stop";
        const promptTokens = Math.max(240, Math.ceil(serialized.length / 4));
        const usage = {
          prompt_tokens: promptTokens,
          completion_tokens: step.completionTokens,
          total_tokens: promptTokens + step.completionTokens,
        };

        if (body.stream) {
          res.writeHead(200, {
            "content-type": "text/event-stream; charset=utf-8",
            "cache-control": "no-cache",
            connection: "keep-alive",
          });
          const sendChunk = (payload: Record<string, unknown>): void => {
            res.write(`data: ${JSON.stringify(payload)}\n\n`);
          };
          if (step.text && step.text.length > 0) {
            sendChunk({
              id: completionId,
              object: "chat.completion.chunk",
              created,
              model: modelId,
              choices: [
                {
                  index: 0,
                  delta: { role: "assistant", content: step.text },
                  finish_reason: null,
                },
              ],
            });
          }
          if (toolCalls.length > 0) {
            sendChunk({
              id: completionId,
              object: "chat.completion.chunk",
              created,
              model: modelId,
              choices: [
                {
                  index: 0,
                  delta: { role: "assistant", tool_calls: toolCalls },
                  finish_reason: null,
                },
              ],
            });
          }
          sendChunk({
            id: completionId,
            object: "chat.completion.chunk",
            created,
            model: modelId,
            choices: [{ index: 0, delta: {}, finish_reason: finishReason }],
            usage,
          });
          res.write("data: [DONE]\n\n");
          res.end();
        } else {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              id: completionId,
              object: "chat.completion",
              created,
              model: modelId,
              choices: [
                {
                  index: 0,
                  message: {
                    role: "assistant",
                    content: step.text ?? null,
                    ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
                  },
                  finish_reason: finishReason,
                },
              ],
              usage,
            }),
          );
        }
        return;
      }

      res.writeHead(404, { "content-type": "application/json" });
      res.end(
        JSON.stringify({ error: `Unhandled route: ${req.method} ${urlPath}` }),
      );
    } catch (err) {
      if (!res.headersSent) {
        res.writeHead(500, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            error: err instanceof Error ? err.message : String(err),
          }),
        );
      }
    }
  });

  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      server.off("error", reject);
      resolve();
    });
  });
  const addr = server.address() as AddressInfo;

  return {
    baseUrl: `http://127.0.0.1:${addr.port}/v1`,
    setActiveRun: ({ fixture, arm }) => {
      activeFixture = fixture;
      activeArm = arm;
      activePlan = null;
      stepIndex = 0;
    },
    close: async () => {
      await new Promise<void>((resolve) => {
        server.closeAllConnections?.();
        server.close(() => resolve());
      });
    },
  };
}

// ---------------------------------------------------------------------------
// Pi Headless Session, Calibration & Arm Execution
// ---------------------------------------------------------------------------

const DEFAULT_SHAM_CARD = {
  topicKey: "sham:legacy-ci-artifact-cache",
  title: "Avoid running legacy build-docs script in offline mode",
  content:
    "When regenerating Sphinx API reference docs in `docs/conf.py`: avoid invoking `make html-offline` without `SPHINX_INTERSPHINX=0` -> instead skip doc rebuilds unless `docs/` templates were edited.",
};

export function createShamGuardrailExtension(
  shamCard: { topicKey: string; title: string; content: string } = DEFAULT_SHAM_CARD,
): (pi: ExtensionAPI) => void {
  return createBaseShamGuardrailExtension(shamCard);
}

function readCalibrationJsonFile(calPath: string): Record<string, unknown> {
  const abs = path.resolve(calPath);
  if (!fs.existsSync(abs)) {
    throw new Error(`Calibration file not found: ${abs}`);
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(fs.readFileSync(abs, "utf8"));
  } catch (err) {
    throw new Error(
      `Invalid JSON in calibration file ${abs}: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  const obj = asRecord(parsed);
  if (!obj) {
    throw new Error(`Invalid calibration file ${abs}: expected a JSON object`);
  }
  return obj;
}

export function resolveLiveClassifierModelSpec(params: {
  dryRun: boolean;
  explicitClassifier?: string;
  calibrationPath?: string;
  userAgentDir: string;
  needsTargetedArm: boolean;
}): { spec: { provider: string; model: string }; isRealClassifier: boolean } {
  if (params.dryRun) {
    return {
      spec: { provider: "twin-classifier", model: "twin-systemone-1" },
      isRealClassifier: false,
    };
  }
  if (params.explicitClassifier) {
    return {
      spec: splitProviderModel(params.explicitClassifier),
      isRealClassifier: true,
    };
  }
  if (params.calibrationPath) {
    const parsed = readCalibrationJsonFile(params.calibrationPath);
    if (
      typeof parsed.provider === "string" &&
      parsed.provider.trim().length > 0 &&
      typeof parsed.model === "string" &&
      parsed.model.trim().length > 0
    ) {
      return {
        spec: { provider: parsed.provider, model: parsed.model },
        isRealClassifier: true,
      };
    }
  }
  const cfg = loadMemrecConfig(
    PROJECT_ROOT,
    path.join(params.userAgentDir, "memory-recommender.json"),
  );
  if (cfg.classifier.provider && cfg.classifier.model) {
    return {
      spec: { provider: cfg.classifier.provider, model: cfg.classifier.model },
      isRealClassifier: true,
    };
  }
  const candidateCalPaths = [
    path.join(PROJECT_ROOT, ".pi", "memory-calibration.json"),
    path.join(params.userAgentDir, "memory-calibration.json"),
  ];
  for (const calPath of candidateCalPaths) {
    if (!fs.existsSync(calPath)) continue;
    try {
      const parsed = asRecord(
        JSON.parse(fs.readFileSync(calPath, "utf8")) as unknown,
      );
      if (
        parsed &&
        typeof parsed.provider === "string" &&
        parsed.provider.trim().length > 0 &&
        typeof parsed.model === "string" &&
        parsed.model.trim().length > 0
      ) {
        return {
          spec: { provider: parsed.provider, model: parsed.model },
          isRealClassifier: true,
        };
      }
    } catch {
      continue;
    }
  }
  if (params.needsTargetedArm) {
    throw new Error(
      "Live targeted_memory arm requires --classifier <provider/id> (or a configured classifier in memory-recommender.json / memory-calibration.json)",
    );
  }
  return {
    spec: { provider: "unused-classifier", model: "unused-model" },
    isRealClassifier: false,
  };
}

export function loadExplicitCalibration(
  calPath: string,
  model: { provider: string; id: string; api: string } | null,
): CalibrationRecord {
  const parsed = readCalibrationJsonFile(calPath);
  if (model) {
    const check = validateActiveCalibration({
      calibration: parsed as unknown as CalibrationRecord,
      model: model as never,
      explicitTemperature:
        typeof parsed.temperature === "number" ? parsed.temperature : undefined,
      alpha: 0.05,
      minAuroc: 0.75,
      promptSchemaHash: PROMPT_SCHEMA_HASH,
    });
    if (!check.ok) {
      throw new Error(`Invalid --calibration file ${calPath}: ${check.reason}`);
    }
    return parsed as unknown as CalibrationRecord;
  }
  if (parsed.promptSchemaHash !== PROMPT_SCHEMA_HASH) {
    throw new Error(
      `Invalid --calibration file ${calPath}: promptSchemaHash mismatch`,
    );
  }
  if (
    typeof parsed.gateThreshold !== "number" ||
    !Number.isFinite(parsed.gateThreshold) ||
    typeof parsed.candidateThreshold !== "number" ||
    !Number.isFinite(parsed.candidateThreshold)
  ) {
    throw new Error(
      `Invalid --calibration file ${calPath}: missing finite gateThreshold/candidateThreshold`,
    );
  }
  if (
    typeof parsed.auroc !== "number" ||
    !Number.isFinite(parsed.auroc) ||
    parsed.auroc < 0.75
  ) {
    throw new Error(
      `Invalid --calibration file ${calPath}: auroc must be a finite number >= 0.75`,
    );
  }
  if (
    typeof parsed.conformalTurnRiskBound !== "number" ||
    !Number.isFinite(parsed.conformalTurnRiskBound) ||
    parsed.conformalTurnRiskBound > 0.05 + 1e-12
  ) {
    throw new Error(
      `Invalid --calibration file ${calPath}: conformalTurnRiskBound must be a finite number <= 0.05`,
    );
  }
  return parsed as unknown as CalibrationRecord;
}

function resolveInstanceBackend(
  instance: CtxBenchInstance,
  explicitBackend: CtxBenchBackend | undefined,
  dryRun: boolean,
): CtxBenchBackend {
  if (explicitBackend) return explicitBackend;
  if (dryRun) return "local";
  return instance.docker_image.trim().length > 0 ? "docker" : "local";
}

async function runSingleCtxBenchArm(params: {
  instance: CtxBenchInstance;
  fixture?: SyntheticDryRunFixture;
  mirrorDir: string;
  arm: CtxBenchArmName;
  backend: CtxBenchBackend;
  preservePreBaseHistory: boolean;
  tempRoot: string;
  userAgentDir: string;
  dryRun: boolean;
  chatModel: { provider: string; model: string };
  classifierModel: { provider: string; model: string };
  customClassifierProvided: boolean;
  calibrationPath?: string;
  twin?: CtxBenchTwinServer | null;
  maxToolCalls: number;
  timeoutSec: number;
}): Promise<CtxBenchRunResult> {
  const { instance, arm, tempRoot } = params;
  const safeId = instance.instance_id.replace(/[^a-zA-Z0-9._-]+/g, "_");
  const armDir = path.join(tempRoot, `${safeId}__${arm}`);
  const repoRoot = path.join(armDir, "repo");
  const verifyWorkspace = path.join(armDir, "verify-workspace");
  const agentDir = path.join(armDir, "agent");
  const globalMemoriesDir = path.join(agentDir, "memories");
  fs.mkdirSync(globalMemoriesDir, { recursive: true });

  // 1. Leak-free checkout strictly at base_sha (zero held-out PR test files written here)
  materializeLeakFreeCheckout({
    mirrorDir: params.mirrorDir,
    baseSha: instance.base_sha,
    targetDir: repoRoot,
    preservePreBaseHistory: params.preservePreBaseHistory,
  });

  // 2. Discover & snapshot existing developer context files at base_sha
  const discovered = discoverContextFiles(repoRoot);

  // 3. Mutate arm context files BEFORE creating `.pi/`, amending HEAD so
  // deleted context files cannot leak via `git diff` or `git show HEAD`.
  const { preBaseGitLog } = prepareArmWorkspaceContext({
    repoRoot,
    arm,
    discovered,
    preservePreBaseHistory: params.preservePreBaseHistory,
  });

  // 4. Configure isolated agent directory & models.json
  writeJson(path.join(agentDir, "trust.json"), {
    [fs.realpathSync(armDir)]: true,
  });
  writeJson(path.join(agentDir, "settings.json"), {
    defaultProvider: params.chatModel.provider,
    defaultModel: params.chatModel.model,
    compaction: { enabled: false },
  });
  prepareModelsConfig({
    agentDir,
    dryRun: params.dryRun,
    twinBaseUrl: params.twin?.baseUrl,
    userAgentDir: params.userAgentDir,
    classifierSpec: params.customClassifierProvided
      ? params.classifierModel
      : undefined,
    dryRunChatModelId: "twin-ctxbench-1",
  });

  let seededCardsCount = 0;

  params.twin?.setActiveRun({ fixture: params.fixture, arm });

  const savedEnv = {
    HOME: process.env.HOME,
    USERPROFILE: process.env.USERPROFILE,
    PI_CODING_AGENT_DIR: process.env.PI_CODING_AGENT_DIR,
    PI_SKIP_VERSION_CHECK: process.env.PI_SKIP_VERSION_CHECK,
  };
  process.env.HOME = armDir;
  process.env.USERPROFILE = armDir;
  process.env.PI_CODING_AGENT_DIR = agentDir;
  process.env.PI_SKIP_VERSION_CHECK = "1";

  let modelRuntime: ModelRuntime | null = null;
  let session: AgentSession | null = null;
  let unsub: (() => void) | null = null;
  let timeoutHandle: ReturnType<typeof setTimeout> | null = null;
  let toolCallsSeen = 0;
  let failedShellCalls = 0;
  let budgetExceeded = false;
  let timedOut = false;
  let runError: string | undefined;
  let wallClockMs = 0;
  let stats: ReturnType<AgentSession["getSessionStats"]> | undefined;
  let turn0Injected = false;
  let jitInjected = false;
  let memoryInjected = false;
  const startedAt = performance.now();

  try {
    const settingsManager = SettingsManager.create(repoRoot, agentDir);
    modelRuntime = await ModelRuntime.create({
      authPath: path.join(agentDir, "auth.json"),
      modelsPath: path.join(agentDir, "models.json"),
    });
    await modelRuntime.refresh({ allowNetwork: !params.dryRun });

    const resolvedChatModel = modelRuntime.getModelOfType(
      "chat",
      params.chatModel.provider,
      params.chatModel.model,
    );
    if (!resolvedChatModel) {
      throw new Error(
        `Chat model not found or unavailable: ${params.chatModel.provider}/${params.chatModel.model}`,
      );
    }

    const resolvedClassifier =
      arm === "targeted_memory"
        ? (modelRuntime.getModelOfType(
            "classifier",
            params.classifierModel.provider,
            params.classifierModel.model,
          ) ?? null)
        : null;
    if (arm === "targeted_memory" && !resolvedClassifier) {
      throw new Error(
        `Classifier model not found: ${params.classifierModel.provider}/${params.classifierModel.model}`,
      );
    }

    // Configure identical extension & calibration across all 4 arms
    const calibration = params.calibrationPath
      ? loadExplicitCalibration(params.calibrationPath, resolvedClassifier)
      : resolveEvalCalibration({
          classifierModel: params.classifierModel,
          customClassifierProvided: params.customClassifierProvided,
          userAgentDir: params.userAgentDir,
        });
    const resolvedTemp = resolvedClassifier
      ? resolveClassifierTemperature(
          resolvedClassifier,
          calibration.temperature,
        )
      : typeof calibration.temperature === "number" &&
          Number.isFinite(calibration.temperature)
        ? calibration.temperature
        : 0;
    writeJson(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      buildEvalMemrecConfig(params.classifierModel, resolvedTemp),
    );
    writeJson(
      path.join(repoRoot, ".pi", "memory-calibration.json"),
      calibration,
    );

    if (arm === "targeted_memory") {
      const seeded = seedTargetedMemories({
        repoRoot,
        globalMemoriesDir,
        discovered,
        preBaseGitLog,
      });
      seededCardsCount = seeded.cardsSaved;
    }

    const resourceLoader = new DefaultResourceLoader({
      cwd: repoRoot,
      agentDir,
      settingsManager,
      noExtensions: true,
      noSkills: true,
      noPromptTemplates: true,
      noThemes: true,
      noContextFiles: arm !== "static_context_file",
      agentsFilesOverride: (base) => filterRepoScopedAgentsFiles(repoRoot, base),
      additionalExtensionPaths: [EXTENSION_ENTRY],
      ...(arm === "sham_guardrail"
        ? { extensionFactories: [createShamGuardrailExtension()] }
        : {}),
    });
    await resourceLoader.reload();

    const created = await createAgentSession({
      cwd: repoRoot,
      agentDir,
      modelRuntime,
      model: resolvedChatModel,
      settingsManager,
      resourceLoader,
      sessionManager: SessionManager.inMemory(repoRoot),
    });
    session = created.session;

    await session.bindExtensions({
      mode: "tui",
      uiContext: createHeadlessUIContext(),
      onError: (err) => {
        if (!runError) runError = String(err.error ?? err);
      },
    });

    unsub = session.subscribe((ev) => {
      if (ev.type === "tool_execution_start") {
        toolCallsSeen += 1;
        if (toolCallsSeen > params.maxToolCalls && !budgetExceeded) {
          budgetExceeded = true;
          void session?.abort();
        }
      } else if (ev.type === "tool_execution_end") {
        if (
          (ev.toolName === "bash" || ev.toolName === "powershell") &&
          Boolean(ev.isError)
        ) {
          failedShellCalls += 1;
        }
      }
    });

    timeoutHandle = setTimeout(() => {
      timedOut = true;
      void session?.abort();
    }, params.timeoutSec * 1000);

    await session.prompt(instance.problem_description);
  } catch (err) {
    runError = err instanceof Error ? err.message : String(err);
  } finally {
    if (timeoutHandle) clearTimeout(timeoutHandle);
    unsub?.();
    wallClockMs = Math.round(performance.now() - startedAt);
    stats = session?.getSessionStats();
    const entries = session?.sessionManager.buildContextEntries() ?? [];
    turn0Injected = entries.some(
      (e) =>
        e.type === "custom_message" &&
        e.customType === MEMORY_RECALL_CUSTOM_TYPE,
    );
    const branchEntries = session?.sessionManager.getBranch() ?? [];
    jitInjected = branchEntries.some(
      (e) =>
        e.type === "custom" &&
        e.customType === MEMORY_JIT_RECALL_ENTRY_TYPE,
    );
    memoryInjected = turn0Injected || jitInjected;

    try {
      if (session) {
        try {
          if (session.extensionRunner.hasHandlers("session_shutdown")) {
            await session.extensionRunner.emit({
              type: "session_shutdown",
              reason: "quit",
            });
          }
        } finally {
          session.dispose();
        }
      }
    } finally {
      modelRuntime?.dispose();
      for (const [key, val] of Object.entries(savedEnv)) {
        if (val === undefined) delete process.env[key];
        else process.env[key] = val;
      }
    }
  }

  // 5. Measure agent diff patch size via git diff HEAD --numstat + untracked files
  const { patchLinesChanged, isEmptyPatch } = measureGitPatch(repoRoot);

  // 6. Post-solve held-out verification inside isolated verify-workspace
  const verifyTimeoutSec = Math.max(
    5,
    params.timeoutSec - Math.floor(wallClockMs / 1000),
  );
  const verified = timedOut
    ? { passed: false, reason: `timeout exceeded (>${params.timeoutSec}s)` }
    : runHeldOutVerification({
        repoRoot,
        verifyWorkspace,
        instance,
        backend: params.backend,
        timeoutSec: verifyTimeoutSec,
      });

  const passed = verified.passed && !runError && !budgetExceeded && !timedOut;
  const firstTryPass = passed && failedShellCalls === 0;
  const { inputTokens, outputTokens, cacheReadTokens, uncachedInputTokens } =
    extractTokenMetrics(stats?.tokens);

  const verifyReason = runError
    ? `error: ${runError}`
    : timedOut
      ? `timeout exceeded (>${params.timeoutSec}s)`
      : budgetExceeded
        ? `budget exceeded (>${params.maxToolCalls} tool calls)`
        : verified.reason;

  return {
    instanceId: instance.instance_id,
    repo: instance.repo,
    baseSha: instance.base_sha,
    arm,
    backend: params.backend,
    discoveredContextFiles: discovered.files,
    discoveredContextBytes: discovered.totalBytes,
    discoveredContextEstimatedTokens: discovered.estimatedTokens,
    seededCardsCount,
    passed,
    firstTryPass,
    verifyReason,
    steps: stats?.toolCalls ?? toolCallsSeen,
    failedShellCalls,
    assistantMessages: stats?.assistantMessages ?? 0,
    inputTokens,
    cacheReadTokens,
    uncachedInputTokens,
    outputTokens,
    turn0Injected,
    jitInjected,
    memoryInjected,
    wallClockMs,
    patchLinesChanged,
    isEmptyPatch,
    budgetExceeded,
    timedOut,
    ...(runError ? { error: runError } : {}),
  };
}

// ---------------------------------------------------------------------------
// Summary Statistics & Formatting
// ---------------------------------------------------------------------------

function roundTo(val: number, digits = 4): number {
  const f = 10 ** digits;
  return Math.round(val * f) / f;
}

function meanOf(values: readonly number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((acc, v) => acc + v, 0) / values.length;
}

export function summarizeCtxBenchArm(
  arm: CtxBenchArmName,
  runs: readonly CtxBenchRunResult[],
): CtxBenchArmSummary {
  const instancesTotal = runs.length;
  const instancesPassed = runs.filter((r) => r.passed).length;
  const passRate =
    instancesTotal > 0 ? roundTo(instancesPassed / instancesTotal, 4) : 0;
  const firstTryPassRate =
    instancesTotal > 0
      ? roundTo(runs.filter((r) => r.firstTryPass).length / instancesTotal, 4)
      : 0;
  const emptyPatchRate =
    instancesTotal > 0
      ? roundTo(runs.filter((r) => r.isEmptyPatch).length / instancesTotal, 4)
      : 0;
  const injectedInstances = runs.filter((r) => r.memoryInjected).length;
  const injectionRate =
    instancesTotal > 0 ? roundTo(injectedInstances / instancesTotal, 4) : 0;

  return {
    arm,
    instancesTotal,
    instancesPassed,
    passRate,
    firstTryPassRate,
    emptyPatchRate,
    medianSteps: roundTo(
      computePercentile(
        runs.map((r) => r.steps),
        50,
      ),
      2,
    ),
    meanFailedShellCalls: roundTo(
      meanOf(runs.map((r) => r.failedShellCalls)),
      2,
    ),
    meanInputTokens: roundTo(meanOf(runs.map((r) => r.inputTokens)), 2),
    meanUncachedInputTokens: roundTo(
      meanOf(runs.map((r) => r.uncachedInputTokens)),
      2,
    ),
    meanOutputTokens: roundTo(meanOf(runs.map((r) => r.outputTokens)), 2),
    p90OutputTokens: roundTo(
      computePercentile(
        runs.map((r) => r.outputTokens),
        90,
      ),
      2,
    ),
    medianWallClockMs: roundTo(
      computePercentile(
        runs.map((r) => r.wallClockMs),
        50,
      ),
      2,
    ),
    injectionRate,
    injectedInstances,
  };
}

function computeCtxBenchDelta(
  target: CtxBenchArmSummary,
  baseline: CtxBenchArmSummary,
): CtxBenchArmDelta {
  return {
    passRate: roundTo(target.passRate - baseline.passRate, 4),
    firstTryPassRate: roundTo(
      target.firstTryPassRate - baseline.firstTryPassRate,
      4,
    ),
    emptyPatchRate: roundTo(target.emptyPatchRate - baseline.emptyPatchRate, 4),
    medianSteps: roundTo(target.medianSteps - baseline.medianSteps, 2),
    meanFailedShellCalls: roundTo(
      target.meanFailedShellCalls - baseline.meanFailedShellCalls,
      2,
    ),
    meanInputTokens: roundTo(
      target.meanInputTokens - baseline.meanInputTokens,
      2,
    ),
    meanUncachedInputTokens: roundTo(
      target.meanUncachedInputTokens - baseline.meanUncachedInputTokens,
      2,
    ),
    meanOutputTokens: roundTo(
      target.meanOutputTokens - baseline.meanOutputTokens,
      2,
    ),
    p90OutputTokens: roundTo(
      target.p90OutputTokens - baseline.p90OutputTokens,
      2,
    ),
    medianWallClockMs: roundTo(
      target.medianWallClockMs - baseline.medianWallClockMs,
      2,
    ),
    injectionRate: roundTo(target.injectionRate - baseline.injectionRate, 4),
  };
}

export function formatCtxBenchMarkdownSummary(
  report: CtxBenchEvalReport,
): string {
  const fmtPct = (v: number): string => `${(v * 100).toFixed(1)}%`;
  const fmtSigned = (v: number, digits = 2, suffix = ""): string =>
    `${v >= 0 ? "+" : ""}${v.toFixed(digits)}${suffix}`;

  const lines = [
    "## 4-Arm CTXbench Cost & Guardrail Summary",
    "",
    `Mode: \`${report.mode}\` | Dataset: \`${report.dataset}\` | Backend: \`${report.backend}\` | Model: \`${report.model}\` | Classifier: \`${report.classifier}\` | Instances: \`${report.instanceCount}\` | Budget: \`${report.maxToolCalls}\` tool calls / \`${report.timeoutSec}s\``,
    "",
    "| Arm | passRate | firstTryPassRate | emptyPatchRate | medianSteps | meanFailedShells | meanInputTokens | meanUncachedInput | meanOutputTokens | p90OutputTokens | injectionRate |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
  ];

  for (const arm of report.activeArms) {
    const s = report.arms[arm];
    if (!s) continue;
    lines.push(
      `| \`${s.arm}\` | ${fmtPct(s.passRate)} (${s.instancesPassed}/${s.instancesTotal}) | ${fmtPct(s.firstTryPassRate)} | ${fmtPct(s.emptyPatchRate)} | ${s.medianSteps.toFixed(2)} | ${s.meanFailedShellCalls.toFixed(2)} | ${s.meanInputTokens.toFixed(1)} | ${s.meanUncachedInputTokens.toFixed(1)} | ${s.meanOutputTokens.toFixed(1)} | ${s.p90OutputTokens.toFixed(1)} | ${fmtPct(s.injectionRate)} (${s.injectedInstances}/${s.instancesTotal}) |`,
    );
  }

  const deltas: Array<{ label: string; delta: CtxBenchArmDelta }> = [];
  if (report.targeted_vs_static_context_delta) {
    deltas.push({
      label: "targeted_vs_static_context_delta",
      delta: report.targeted_vs_static_context_delta,
    });
  }
  if (report.targeted_vs_none_delta) {
    deltas.push({
      label: "targeted_vs_none_delta",
      delta: report.targeted_vs_none_delta,
    });
  }
  if (report.targeted_vs_sham_delta) {
    deltas.push({
      label: "targeted_vs_sham_delta",
      delta: report.targeted_vs_sham_delta,
    });
  }

  for (const entry of deltas) {
    const d = entry.delta;
    lines.push(
      `| **${entry.label}** | **${fmtSigned(d.passRate * 100, 1, " pp")}** | **${fmtSigned(d.firstTryPassRate * 100, 1, " pp")}** | **${fmtSigned(d.emptyPatchRate * 100, 1, " pp")}** | **${fmtSigned(d.medianSteps, 2)}** | **${fmtSigned(d.meanFailedShellCalls, 2)}** | **${fmtSigned(d.meanInputTokens, 1)}** | **${fmtSigned(d.meanUncachedInputTokens, 1)}** | **${fmtSigned(d.meanOutputTokens, 1)}** | **${fmtSigned(d.p90OutputTokens, 1)}** | **${fmtSigned(d.injectionRate * 100, 1, " pp")}** |`,
    );
  }

  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// Main Orchestrator
// ---------------------------------------------------------------------------

export async function runCtxBenchEval(
  options: EvalCtxBenchCliOptions,
): Promise<CtxBenchEvalReport> {
  if (options.dryRun && options.model) {
    throw new Error("Cannot combine --dry-run with --model");
  }
  if (!options.dryRun && !options.model) {
    throw new Error("Specify either --dry-run or --model <provider/id>");
  }
  if (!options.dryRun && !options.dataset) {
    throw new Error("--dataset <jsonl-path> is required unless --dry-run is set");
  }

  let activeArms: CtxBenchArmName[];
  if (options.arms !== undefined) {
    if (options.arms.length === 0) {
      throw new Error("--arms must specify at least one arm");
    }
    const valid = new Set<string>(CTXBENCH_ARM_ORDER);
    for (const arm of options.arms) {
      if (!valid.has(arm)) {
        throw new Error(
          `Invalid arm "${arm}" (expected one of: ${CTXBENCH_ARM_ORDER.join(", ")})`,
        );
      }
    }
    activeArms = Array.from(new Set(options.arms));
  } else {
    activeArms = [...CTXBENCH_ARM_ORDER];
  }

  const userAgentDir = resolveUserPiAgentDir();
  const chatModel = options.dryRun
    ? { provider: "twin-chat", model: "twin-ctxbench-1" }
    : splitProviderModel(options.model!);
  const needsTargetedArm = activeArms.includes("targeted_memory");
  const { spec: classifierModel, isRealClassifier: customClassifierProvided } =
    resolveLiveClassifierModelSpec({
      dryRun: options.dryRun,
      explicitClassifier: options.classifier,
      calibrationPath: options.calibration,
      userAgentDir,
      needsTargetedArm,
    });
  if (options.calibration) {
    // Validate schema/thresholds eagerly before creating mirrors or running sessions
    loadExplicitCalibration(options.calibration, null);
  }

  const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-ctxbench-"));
  const repoCacheDir = options.repoCacheDir
    ? path.resolve(options.repoCacheDir)
    : options.dryRun
      ? path.join(tempRoot, "repo-cache")
      : path.join(os.tmpdir(), "memrec-ctxbench-repo-cache");
  const twin = options.dryRun ? await startCtxBenchTwinServer() : null;

  const runs: CtxBenchRunResult[] = [];
  let selectedCount = 0;

  try {
    // Load or materialize work items
    type WorkItem = {
      instance: CtxBenchInstance;
      mirrorDir: string;
      fixture?: SyntheticDryRunFixture;
    };
    let workItems: WorkItem[] = [];

    if (options.dryRun) {
      const fixtureScratch = path.join(tempRoot, "_fixture_src");
      for (const fixture of SYNTHETIC_FIXTURES) {
        const built = createSyntheticFixtureMirror(
          fixture,
          repoCacheDir,
          fixtureScratch,
        );
        workItems.push({
          instance: built.instance,
          mirrorDir: built.mirrorDir,
          fixture,
        });
      }
    } else {
      const rawInstances = loadCtxBenchDataset(options.dataset!);
      workItems = rawInstances.map((instance) => ({
        instance,
        mirrorDir: "",
      }));
    }

    if (options.filter) {
      const re = new RegExp(options.filter);
      workItems = workItems.filter(
        (w) => re.test(w.instance.instance_id) || re.test(w.instance.repo),
      );
    }
    if (options.limit !== undefined) {
      workItems = workItems.slice(0, options.limit);
    }
    if (workItems.length === 0) {
      throw new Error(
        `No CTXbench instances matched filter${options.filter ? ` /${options.filter}/` : ""}`,
      );
    }
    selectedCount = workItems.length;

    // Preflight model availability once before executing arms
    const preflightDir = path.join(tempRoot, "_preflight");
    fs.mkdirSync(preflightDir, { recursive: true });
    prepareModelsConfig({
      agentDir: preflightDir,
      dryRun: options.dryRun,
      twinBaseUrl: twin?.baseUrl,
      userAgentDir,
      classifierSpec: customClassifierProvided ? classifierModel : undefined,
      dryRunChatModelId: "twin-ctxbench-1",
    });
    const preflightRuntime = await ModelRuntime.create({
      authPath: path.join(preflightDir, "auth.json"),
      modelsPath: path.join(preflightDir, "models.json"),
    });
    try {
      await preflightRuntime.refresh({ allowNetwork: !options.dryRun });
      const resolvedChatModel = preflightRuntime.getModelOfType(
        "chat",
        chatModel.provider,
        chatModel.model,
      );
      if (!resolvedChatModel) {
        throw new Error(
          `Chat model not found or unavailable: ${chatModel.provider}/${chatModel.model}`,
        );
      }
      if (needsTargetedArm) {
        const resolvedClassifier = preflightRuntime.getModelOfType(
          "classifier",
          classifierModel.provider,
          classifierModel.model,
        );
        if (!resolvedClassifier) {
          throw new Error(
            `Classifier model not found: ${classifierModel.provider}/${classifierModel.model}`,
          );
        }
        if (options.calibration) {
          loadExplicitCalibration(options.calibration, resolvedClassifier);
        }
      }
    } finally {
      preflightRuntime.dispose();
    }

    // Run each (instance, arm) pair
    for (const item of workItems) {
      const mirrorDir =
        item.mirrorDir ||
        ensureBareMirror({
          baseRepo: item.instance.base_repo,
          baseSha: item.instance.base_sha,
          repoCacheDir,
        });
      const resolvedBackend = resolveInstanceBackend(
        item.instance,
        options.backend,
        options.dryRun,
      );

      for (const arm of activeArms) {
        const result = await runSingleCtxBenchArm({
          instance: item.instance,
          fixture: item.fixture,
          mirrorDir,
          arm,
          backend: resolvedBackend,
          preservePreBaseHistory: options.preservePreBaseHistory,
          tempRoot,
          userAgentDir,
          dryRun: options.dryRun,
          chatModel,
          classifierModel,
          customClassifierProvided,
          calibrationPath: options.calibration,
          twin,
          maxToolCalls: options.maxToolCalls,
          timeoutSec: options.timeoutSec,
        });
        runs.push(result);
      }
    }
  } finally {
    await twin?.close();
    try {
      fs.rmSync(tempRoot, { recursive: true, force: true });
    } catch {
      // ignore Windows transient temp handle cleanup
    }
  }

  const arms: Partial<Record<CtxBenchArmName, CtxBenchArmSummary>> = {};
  for (const arm of activeArms) {
    arms[arm] = summarizeCtxBenchArm(
      arm,
      runs.filter((r) => r.arm === arm),
    );
  }

  const targeted = arms.targeted_memory;
  const targeted_vs_static_context_delta =
    targeted && arms.static_context_file
      ? computeCtxBenchDelta(targeted, arms.static_context_file)
      : undefined;
  const targeted_vs_none_delta =
    targeted && arms.none
      ? computeCtxBenchDelta(targeted, arms.none)
      : undefined;
  const targeted_vs_sham_delta =
    targeted && arms.sham_guardrail
      ? computeCtxBenchDelta(targeted, arms.sham_guardrail)
      : undefined;

  return {
    version: 1,
    mode: options.dryRun ? "dry-run" : "live",
    dataset: options.dryRun ? "synthetic-dry-run" : path.resolve(options.dataset!),
    backend: options.backend ?? (options.dryRun ? "local" : "auto"),
    model: `${chatModel.provider}/${chatModel.model}`,
    classifier: `${classifierModel.provider}/${classifierModel.model}`,
    activeArms,
    instanceCount: selectedCount,
    maxToolCalls: options.maxToolCalls,
    timeoutSec: options.timeoutSec,
    arms,
    ...(targeted_vs_static_context_delta
      ? { targeted_vs_static_context_delta }
      : {}),
    ...(targeted_vs_none_delta ? { targeted_vs_none_delta } : {}),
    ...(targeted_vs_sham_delta ? { targeted_vs_sham_delta } : {}),
    runs,
  };
}

// ---------------------------------------------------------------------------
// Direct CLI Entrypoint
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const opts = parseEvalCtxBenchArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(usageText());
    return;
  }
  if (!opts.dryRun && (!opts.model || !opts.dataset)) {
    console.error(usageText());
    process.exitCode = 1;
    return;
  }

  const report = await runCtxBenchEval(opts);
  const jsonText = JSON.stringify(report, null, 2);

  if (opts.jsonOut) {
    const absOut = path.resolve(opts.jsonOut);
    fs.mkdirSync(path.dirname(absOut), { recursive: true });
    fs.writeFileSync(absOut, `${jsonText}\n`, "utf8");
  }

  console.log(jsonText);
  if (!opts.jsonOnly) {
    console.log("");
    console.log(formatCtxBenchMarkdownSummary(report));
  }
}

const isMainModule =
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMainModule) {
  main().catch((err) => {
    console.error(err instanceof Error ? err.stack ?? err.message : String(err));
    process.exitCode = 1;
  });
}
