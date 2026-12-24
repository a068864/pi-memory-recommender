#!/usr/bin/env node
/**
 * Sequential "No Reset" Multi-Issue Lifecycle Runner (`npm run eval:sequential`).
 *
 * Benchmarks `pi-memory-recommender`'s full cross-task lifecycle (`stageOnSettle`
 * / `session_before_compact` verified-fix staging, lesson promotion, compaction
 * survival via `session.compact()`, `.pi/handoff.md` batons, and `[STALE WARNING]`
 * anchor drift detection as base commits advance) across chronologically ordered
 * multi-issue repository sequences (`RomainFrog/swebench-pro-sequential`,
 * `arXiv:2611.41417`, or the built-in 4-episode TypeScript/Node suite).
 *
 * Usage:
 *   node scripts/eval-sequential.ts --dry-run
 *   node scripts/eval-sequential.ts --suite builtin --model <provider/id> --classifier <provider/id>
 *   node scripts/eval-sequential.ts --dataset sequences.jsonl --model <provider/id> --classifier <provider/id>
 */
import { execFileSync } from "node:child_process";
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
} from "@earendil-works/pi-coding-agent";
import {
  openSqlite,
  resolveCanonicalRepo,
  saveMemory,
  validateMemoryContent,
  type MemoryKind,
} from "../src/db.ts";
import {
  readPendingLessons,
  removeMatchingPendingLessons,
  type PendingLessonRecord,
} from "../src/handoff-compaction.ts";
import {
  MEMORY_JIT_RECALL_ENTRY_TYPE,
  MEMORY_RECALL_CUSTOM_TYPE,
} from "../src/index.ts";
import { resolveClassifierTemperature } from "../src/scorer.ts";
import {
  captureCitations,
  isSensitiveFilePath,
  MAX_CITATION_ANCHOR_CHARS,
  normalizeRepoRelativePath,
  STALE_CITATION_PREFIX,
  type CitationInput,
} from "../src/verify.ts";
import {
  ensureBareMirror,
  loadExplicitCalibration,
  materializeLeakFreeCheckout,
  measureGitPatch,
  resolveLiveClassifierModelSpec,
  runHeldOutVerification,
  type CtxBenchBackend,
  type CtxBenchInstance,
  type MaterializedCheckoutInfo,
} from "./eval-ctxbench.ts";
import {
  computePercentile,
  createHeadlessUIContext,
  extractTokenMetrics,
  filterRepoScopedAgentsFiles,
  prepareModelsConfig,
  resolveEvalCalibration,
  resolveUserPiAgentDir,
  splitProviderModel,
  writeJson,
} from "./eval-utility.ts";

interface SequentialDryRunStep {
  text?: string;
  toolCalls?: Array<{
    name: "read" | "edit" | "write" | "bash" | "memory";
    arguments: Record<string, unknown>;
  }>;
  completionTokens: number;
}

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(SCRIPT_DIR, "..");
const EXTENSION_ENTRY = path.join(PROJECT_ROOT, "src", "index.ts");

export type SequentialArmName =
  | "independent_reset"
  | "persistent_raw"
  | "persistent_compact_only"
  | "memrec_persistent";

export const SEQUENTIAL_ARM_ORDER: readonly SequentialArmName[] = [
  "independent_reset",
  "persistent_raw",
  "persistent_compact_only",
  "memrec_persistent",
];

export type SequentialSuiteName = "builtin";

export interface SequentialTask {
  sequence_id: string;
  position: number;
  instance_id: string;
  repo: string;
  base_repo: string;
  base_sha: string;
  docker_image: string;
  problem_description: string;
  setup_commands: string[];
  test_file_names: string[];
  test_file_contents: string[];
  test_commands: string[];
  test_file_runner: string;
  key_files?: string[];
}

export interface SequentialTaskSequence {
  sequence_id: string;
  repo: string;
  base_repo: string;
  tasks: SequentialTask[];
}

export interface EvalSequentialCliOptions {
  dryRun: boolean;
  suite?: SequentialSuiteName;
  dataset?: string;
  repoCacheDir?: string;
  backend?: CtxBenchBackend;
  preservePreBaseHistory: boolean;
  filter?: string;
  limit?: number;
  maxEpisodes?: number;
  arms?: SequentialArmName[];
  compactEvery: number;
  curateWithAgent: boolean;
  model?: string;
  classifier?: string;
  calibration?: string;
  maxToolCalls: number;
  timeoutSec: number;
  jsonOut?: string;
  jsonOnly: boolean;
  help: boolean;
}

export interface SequentialEpisodeResult {
  sequenceId: string;
  position: number;
  sequenceLength: number;
  split: "early" | "late";
  instanceId: string;
  repo: string;
  baseSha: string;
  arm: SequentialArmName;
  backend: CtxBenchBackend;
  passed: boolean;
  firstTryPass: boolean;
  verifyReason: string;
  steps: number;
  verifyShellTurns: number;
  failedShellCalls: number;
  assistantMessages: number;
  inputTokens: number;
  cacheReadTokens: number;
  uncachedInputTokens: number;
  outputTokens: number;
  turn0Injected: boolean;
  jitInjected: boolean;
  memoryInjected: boolean;
  regroundingInjected: boolean;
  handoffInjected: boolean;
  staleWarningsServed: number;
  stagedLessonsCount: number;
  stagedEvidenceKinds: string[];
  lessonsPromotedCount: number;
  hookChatCallsDuringStaging: number;
  compactionsBeforeEpisode: number;
  compactedAfterEpisode: boolean;
  wallClockMs: number;
  patchLinesChanged: number;
  isEmptyPatch: boolean;
  budgetExceeded: boolean;
  timedOut: boolean;
  error?: string;
}

export interface SequentialArmSummary {
  arm: SequentialArmName;
  sequencesTotal: number;
  episodesTotal: number;
  episodesPassed: number;
  passRate: number;
  earlyEpisodesTotal: number;
  earlyEpisodesPassed: number;
  earlyPassRate: number;
  lateEpisodesTotal: number;
  lateEpisodesPassed: number;
  latePassRate: number;
  sequentialDeltaPassRate: number | null;
  outputTokenSavingsPct: number | null;
  firstTryPassRate: number;
  emptyPatchRate: number;
  meanVerifyShellTurns: number;
  meanFailedShellCalls: number;
  medianSteps: number;
  meanInputTokens: number;
  meanUncachedInputTokens: number;
  meanOutputTokens: number;
  p90OutputTokens: number;
  medianWallClockMs: number;
  injectionRate: number;
  injectedEpisodes: number;
  staleWarningsServed: number;
  lessonsPromotedCount: number;
  compactionsRun: number;
}

export interface SequentialEvalReport {
  version: 1;
  mode: "dry-run" | "live";
  suite: "builtin" | "dataset";
  dataset: string;
  backend: CtxBenchBackend | "auto";
  model: string;
  classifier: string;
  activeArms: SequentialArmName[];
  compactEvery: number;
  curateWithAgent: boolean;
  sequenceCount: number;
  episodeCount: number;
  maxToolCalls: number;
  timeoutSec: number;
  arms: Partial<Record<SequentialArmName, SequentialArmSummary>>;
  runs: SequentialEpisodeResult[];
}

// ---------------------------------------------------------------------------
// CLI Parsing & Help
// ---------------------------------------------------------------------------

function normalizeSequentialArms(
  rawArms: readonly string[],
): SequentialArmName[] {
  if (rawArms.length === 0) {
    throw new Error("--arms must specify at least one arm");
  }
  const valid = new Set<string>(SEQUENTIAL_ARM_ORDER);
  const out: SequentialArmName[] = [];
  for (const part of rawArms) {
    if (!valid.has(part)) {
      throw new Error(
        `Invalid arm "${part}" (expected one of: ${SEQUENTIAL_ARM_ORDER.join(", ")})`,
      );
    }
    if (!out.includes(part as SequentialArmName)) {
      out.push(part as SequentialArmName);
    }
  }
  return out;
}

function parseArmsCsv(raw: string): SequentialArmName[] {
  return normalizeSequentialArms(
    raw
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean),
  );
}

function parseBackend(raw: string): CtxBenchBackend {
  const norm = raw.trim().toLowerCase();
  if (norm === "local" || norm === "docker") return norm;
  throw new Error(`Invalid --backend "${raw}" (expected "local" or "docker")`);
}

function parseSuite(raw: string): SequentialSuiteName {
  const norm = raw.trim().toLowerCase();
  if (norm === "builtin") return "builtin";
  throw new Error(`Invalid --suite "${raw}" (expected "builtin")`);
}

export function parseEvalSequentialArgs(
  argv: readonly string[],
): EvalSequentialCliOptions {
  const opts: EvalSequentialCliOptions = {
    dryRun: false,
    preservePreBaseHistory: false,
    compactEvery: 2,
    curateWithAgent: false,
    maxToolCalls: 24,
    timeoutSec: 180,
    jsonOnly: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!;
    if (arg === "--help" || arg === "-h") {
      opts.help = true;
      continue;
    }
    if (arg === "--dry-run") {
      opts.dryRun = true;
      continue;
    }
    if (arg === "--suite") {
      opts.suite = parseSuite(argv[++i] ?? "");
      continue;
    }
    if (arg === "--dataset") {
      const val = argv[++i];
      if (!val) throw new Error("--dataset requires a JSONL path");
      opts.dataset = val;
      continue;
    }
    if (arg === "--repo-cache-dir") {
      const val = argv[++i];
      if (!val) throw new Error("--repo-cache-dir requires a directory path");
      opts.repoCacheDir = val;
      continue;
    }
    if (arg === "--backend") {
      opts.backend = parseBackend(argv[++i] ?? "");
      continue;
    }
    if (arg === "--preserve-pre-base-history") {
      opts.preservePreBaseHistory = true;
      continue;
    }
    if (arg === "--filter") {
      const val = argv[++i];
      if (!val) throw new Error("--filter requires a regex pattern");
      opts.filter = val;
      continue;
    }
    if (arg === "--limit") {
      const n = Number(argv[++i]);
      if (!Number.isInteger(n) || n < 1) {
        throw new Error("--limit must be a positive integer");
      }
      opts.limit = n;
      continue;
    }
    if (arg === "--max-episodes") {
      const n = Number(argv[++i]);
      if (!Number.isInteger(n) || n < 1) {
        throw new Error("--max-episodes must be a positive integer");
      }
      opts.maxEpisodes = n;
      continue;
    }
    if (arg === "--arms") {
      opts.arms = parseArmsCsv(argv[++i] ?? "");
      continue;
    }
    if (arg === "--compact-every") {
      const n = Number(argv[++i]);
      if (!Number.isInteger(n) || n < 1) {
        throw new Error("--compact-every must be a positive integer");
      }
      opts.compactEvery = n;
      continue;
    }
    if (arg === "--curate-with-agent") {
      opts.curateWithAgent = true;
      continue;
    }
    if (arg === "--model") {
      const val = argv[++i];
      if (!val) throw new Error("--model requires <provider/id>");
      opts.model = val;
      continue;
    }
    if (arg === "--classifier") {
      const val = argv[++i];
      if (!val) throw new Error("--classifier requires <provider/id>");
      opts.classifier = val;
      continue;
    }
    if (arg === "--calibration") {
      const val = argv[++i];
      if (!val) throw new Error("--calibration requires a JSON file path");
      opts.calibration = val;
      continue;
    }
    if (arg === "--max-tool-calls") {
      const n = Number(argv[++i]);
      if (!Number.isInteger(n) || n < 1 || n > 200) {
        throw new Error("--max-tool-calls must be an integer between 1 and 200");
      }
      opts.maxToolCalls = n;
      continue;
    }
    if (arg === "--timeout-sec") {
      const n = Number(argv[++i]);
      if (!Number.isInteger(n) || n < 5 || n > 3600) {
        throw new Error("--timeout-sec must be an integer between 5 and 3600");
      }
      opts.timeoutSec = n;
      continue;
    }
    if (arg === "--json-out") {
      const val = argv[++i];
      if (!val) throw new Error("--json-out requires a file path");
      opts.jsonOut = val;
      continue;
    }
    if (arg === "--json" || arg === "--json-only") {
      opts.jsonOnly = true;
      continue;
    }
    throw new Error(`Unknown option: ${arg}`);
  }

  if (opts.dryRun && opts.model) {
    throw new Error("Cannot combine --dry-run with --model");
  }
  if (opts.suite && opts.dataset) {
    throw new Error("Cannot combine --suite with --dataset");
  }
  if (opts.filter) {
    try {
      new RegExp(opts.filter);
    } catch (err) {
      throw new Error(
        `Invalid --filter regex "${opts.filter}": ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  return opts;
}

export function usageText(): string {
  return [
    "Sequential 'No Reset' Multi-Issue Lifecycle Runner (eval:sequential)",
    "",
    "Usage:",
    "  npm run eval:sequential -- --dry-run [--suite builtin] [--arms <csv>] [--json-out <path>]",
    "  npm run eval:sequential -- --suite builtin --model <provider/id> --classifier <provider/id> [options]",
    "  npm run eval:sequential -- --dataset <sequences.jsonl> --model <provider/id> --classifier <provider/id> [options]",
    "",
    "Options:",
    "  --dry-run                    Run built-in 4-episode sequence against embedded chat+classifier twin",
    "  --suite builtin              Use built-in 4-episode chronological Node/TS repository sequence",
    "  --dataset <path>             Path to JSONL export (e.g. RomainFrog/swebench-pro-sequential)",
    "  --repo-cache-dir <dir>       Bare git mirror cache directory (default: OS temp dir)",
    "  --backend <local|docker>     Verification backend override (default: docker if docker_image set, else local)",
    "  --preserve-pre-base-history  Keep scrubbed pre-base_sha commit ancestry instead of 1-commit checkout",
    "  --filter <regex>             Filter sequences by regex on sequence_id, instance_id, or repo",
    "  --limit <int>                Max number of sequences to run",
    "  --max-episodes <int>         Cap episodes executed per sequence",
    "  --arms <csv>                 Subset of: independent_reset,persistent_raw,persistent_compact_only,memrec_persistent",
    "  --compact-every <int>        Episodes between session.compact() calls (default: 2)",
    "  --curate-with-agent          Invoke /memrec curate instead of programmatic lesson promotion",
    "  --model <provider/id>        Live chat model (e.g. local-llama/coder on :8081)",
    "  --classifier <provider/id>   Live classifier model (e.g. local-systemone/classifier on :8082)",
    "  --calibration <path>         Explicit calibration JSON artifact",
    "  --max-tool-calls <int>       Per-episode tool-call budget (default: 24)",
    "  --timeout-sec <int>          Per-episode wall-clock timeout in seconds (default: 180)",
    "  --json-out <path>            Write full JSON report to path",
    "  --json, --json-only          Suppress trailing Markdown table",
    "  -h, --help                   Show this help message",
    "",
    "Exporting RomainFrog/swebench-pro-sequential to JSONL:",
    "  uv run --with datasets python -c \"import json; from datasets import load_dataset; ds=load_dataset('RomainFrog/swebench-pro-sequential', split='test'); open('sequences.jsonl','w',encoding='utf-8').writelines(json.dumps(dict(r))+'\\n' for r in ds)\"",
  ].join("\n");
}

// ---------------------------------------------------------------------------
// JSONL Dataset Parser (RomainFrog/swebench-pro-sequential schema)
// ---------------------------------------------------------------------------

function asRecord(v: unknown): Record<string, unknown> | null {
  return v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : null;
}

function expectNonEmptyString(
  obj: Record<string, unknown>,
  field: string,
  rowNum: number,
): string {
  const val = obj[field];
  if (typeof val !== "string" || val.trim().length === 0) {
    throw new Error(
      `Sequential JSONL row ${rowNum}: missing or empty string field "${field}"`,
    );
  }
  return val;
}

function expectStringArray(
  obj: Record<string, unknown>,
  field: string,
  rowNum: number,
  allowEmpty = true,
): string[] {
  const val = obj[field];
  if (!Array.isArray(val) || !val.every((x) => typeof x === "string")) {
    throw new Error(
      `Sequential JSONL row ${rowNum}: field "${field}" must be a string[]`,
    );
  }
  if (!allowEmpty && val.length === 0) {
    throw new Error(
      `Sequential JSONL row ${rowNum}: field "${field}" must be non-empty`,
    );
  }
  return val;
}

export function parseSequentialTaskRow(
  raw: unknown,
  rowNum: number,
  fallbackSequenceId?: string,
  fallbackPosition?: number,
): SequentialTask {
  const obj = asRecord(raw);
  if (!obj) {
    throw new Error(`Sequential JSONL row ${rowNum}: expected JSON object`);
  }

  const sequence_id =
    typeof obj.sequence_id === "string" && obj.sequence_id.trim().length > 0
      ? obj.sequence_id.trim()
      : fallbackSequenceId && fallbackSequenceId.trim().length > 0
        ? fallbackSequenceId.trim()
        : "";
  if (!sequence_id) {
    throw new Error(
      `Sequential JSONL row ${rowNum}: missing or empty string field "sequence_id"`,
    );
  }

  let position: number;
  if (typeof obj.position === "number" && Number.isInteger(obj.position) && obj.position >= 0) {
    position = obj.position;
  } else if (
    typeof obj.position === "string" &&
    /^\d+$/.test(obj.position.trim())
  ) {
    position = Number.parseInt(obj.position.trim(), 10);
  } else if (fallbackPosition !== undefined) {
    position = fallbackPosition;
  } else {
    throw new Error(
      `Sequential JSONL row ${rowNum}: field "position" must be a non-negative integer`,
    );
  }

  const instance_id = expectNonEmptyString(obj, "instance_id", rowNum);
  const repo = expectNonEmptyString(obj, "repo", rowNum);
  const base_repo =
    typeof obj.base_repo === "string" && obj.base_repo.trim().length > 0
      ? obj.base_repo.trim()
      : repo;
  const base_sha = expectNonEmptyString(obj, "base_sha", rowNum);
  const docker_image =
    typeof obj.docker_image === "string" ? obj.docker_image : "";
  const problem_description = expectNonEmptyString(
    obj,
    "problem_description",
    rowNum,
  );
  const setup_commands =
    obj.setup_commands === undefined
      ? []
      : expectStringArray(obj, "setup_commands", rowNum, true);
  const test_file_names =
    obj.test_file_names === undefined
      ? []
      : expectStringArray(obj, "test_file_names", rowNum, true);
  const test_file_contents =
    obj.test_file_contents === undefined
      ? []
      : expectStringArray(obj, "test_file_contents", rowNum, true);
  if (test_file_names.length !== test_file_contents.length) {
    throw new Error(
      `Sequential JSONL row ${rowNum}: test_file_names (${test_file_names.length}) and test_file_contents (${test_file_contents.length}) length mismatch`,
    );
  }
  const test_commands = expectStringArray(obj, "test_commands", rowNum, false);
  const test_file_runner =
    typeof obj.test_file_runner === "string" ? obj.test_file_runner : "";
  const key_files =
    obj.key_files === undefined
      ? undefined
      : expectStringArray(obj, "key_files", rowNum, true);

  return {
    sequence_id,
    position,
    instance_id,
    repo,
    base_repo,
    base_sha,
    docker_image,
    problem_description,
    setup_commands,
    test_file_names,
    test_file_contents,
    test_commands,
    test_file_runner,
    ...(key_files ? { key_files } : {}),
  };
}

export function parseSequentialJsonl(jsonlText: string): SequentialTaskSequence[] {
  const bySeq = new Map<string, SequentialTask[]>();
  const lines = jsonlText.split(/\r?\n/);

  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i]!.trim();
    if (!trimmed) continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      throw new Error(
        `Sequential JSONL row ${i + 1}: invalid JSON (${err instanceof Error ? err.message : String(err)})`,
      );
    }

    const obj = asRecord(parsed);
    if (!obj) {
      throw new Error(`Sequential JSONL row ${i + 1}: expected JSON object`);
    }

    // Support both flat task rows and grouped { sequence_id, tasks|episodes } rows
    const nested = Array.isArray(obj.tasks)
      ? obj.tasks
      : Array.isArray(obj.episodes)
        ? obj.episodes
        : null;
    if (nested) {
      const seqId = expectNonEmptyString(obj, "sequence_id", i + 1);
      const bucket = bySeq.get(seqId) ?? [];
      for (let j = 0; j < nested.length; j += 1) {
        bucket.push(parseSequentialTaskRow(nested[j], i + 1, seqId, j + 1));
      }
      bySeq.set(seqId, bucket);
    } else {
      const task = parseSequentialTaskRow(obj, i + 1);
      const bucket = bySeq.get(task.sequence_id) ?? [];
      bucket.push(task);
      bySeq.set(task.sequence_id, bucket);
    }
  }

  const sequences: SequentialTaskSequence[] = [];
  for (const [sequence_id, tasks] of bySeq.entries()) {
    const sorted = [...tasks].sort((a, b) => a.position - b.position);
    const first = sorted[0]!;
    const seenPositions = new Set<number>();
    const seenInstanceIds = new Set<string>();
    for (const task of sorted) {
      if (task.base_repo !== first.base_repo) {
        throw new Error(
          `Sequential JSONL sequence "${sequence_id}": mixed base_repo "${task.base_repo}" vs "${first.base_repo}"`,
        );
      }
      if (seenPositions.has(task.position)) {
        throw new Error(
          `Sequential JSONL sequence "${sequence_id}": duplicate position ${task.position}`,
        );
      }
      if (seenInstanceIds.has(task.instance_id)) {
        throw new Error(
          `Sequential JSONL sequence "${sequence_id}": duplicate instance_id "${task.instance_id}"`,
        );
      }
      seenPositions.add(task.position);
      seenInstanceIds.add(task.instance_id);
    }
    sequences.push({
      sequence_id,
      repo: first.repo,
      base_repo: first.base_repo,
      tasks: sorted,
    });
  }
  return sequences;
}

export function loadSequentialDataset(
  jsonlPath: string,
): SequentialTaskSequence[] {
  const abs = path.resolve(jsonlPath);
  if (!fs.existsSync(abs)) {
    throw new Error(`Sequential dataset file not found: ${abs}`);
  }
  const sequences = parseSequentialJsonl(fs.readFileSync(abs, "utf8"));
  if (sequences.length === 0) {
    throw new Error(`Sequential dataset file is empty: ${abs}`);
  }
  return sequences;
}

// ---------------------------------------------------------------------------
// Scrubbed Checkout Preserving `<repoRoot>/.pi/`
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

function copyDirectoryEntriesSafe(srcDir: string, dstDir: string): void {
  fs.mkdirSync(dstDir, { recursive: true });
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    const srcPath = path.join(srcDir, entry.name);
    const dstPath = path.join(dstDir, entry.name);
    if (entry.isDirectory()) {
      copyDirectoryEntriesSafe(srcPath, dstPath);
    } else if (entry.isFile()) {
      try {
        fs.copyFileSync(srcPath, dstPath);
      } catch {
        // Ignore transient SQLite lock/shm contention on Windows; primary .pi/ stays intact in-place
      }
    }
  }
}

function restoreMissingPiEntries(snapshotDir: string, piDir: string): void {
  if (!fs.existsSync(snapshotDir)) return;
  fs.mkdirSync(piDir, { recursive: true });
  for (const entry of fs.readdirSync(snapshotDir, { withFileTypes: true })) {
    const srcPath = path.join(snapshotDir, entry.name);
    const dstPath = path.join(piDir, entry.name);
    if (entry.isDirectory()) {
      restoreMissingPiEntries(srcPath, dstPath);
    } else if (entry.isFile() && !fs.existsSync(dstPath)) {
      fs.copyFileSync(srcPath, dstPath);
    }
  }
}

function moveOrCopyEntry(srcPath: string, dstPath: string): void {
  try {
    fs.renameSync(srcPath, dstPath);
  } catch {
    fs.cpSync(srcPath, dstPath, { recursive: true });
    fs.rmSync(srcPath, { recursive: true, force: true });
  }
}

/**
 * Re-materializes `<repoRoot>` strictly at `baseSha` with zero future git
 * history/reflogs and zero leftover files from earlier episodes.
 *
 * When `preservePi === true`, snapshots `<repoRoot>/.pi/` to a temporary backup
 * directory, wipes all non-`.pi` entries (including `.git`) in `<repoRoot>`,
 * moves in the freshly materialized `baseSha` tree + single-commit `.git`
 * (with `.pi/` ignored in `.git/info/exclude`), and verifies/restores `<repoRoot>/.pi/`
 * without disturbing open SQLite WAL handles on Windows or POSIX.
 */
export function checkoutEpisodePreservingPi(params: {
  mirrorDir: string;
  baseSha: string;
  repoRoot: string;
  preservePi: boolean;
  preservePreBaseHistory?: boolean;
}): MaterializedCheckoutInfo {
  const repoRoot = path.resolve(params.repoRoot);
  if (!params.preservePi) {
    return materializeLeakFreeCheckout({
      mirrorDir: params.mirrorDir,
      baseSha: params.baseSha,
      targetDir: repoRoot,
      preservePreBaseHistory: params.preservePreBaseHistory,
    });
  }

  const parentDir = path.dirname(repoRoot);
  fs.mkdirSync(parentDir, { recursive: true });
  const nonce = crypto.randomBytes(6).toString("hex");
  const stageDir = path.join(parentDir, `.seq-stage-${nonce}`);
  const piSnapshotDir = path.join(parentDir, `.seq-pi-snap-${nonce}`);
  const piDir = path.join(repoRoot, ".pi");
  const hadPi = fs.existsSync(piDir);

  try {
    // 1. Snapshot existing .pi/ state into temp directory
    if (hadPi) {
      copyDirectoryEntriesSafe(piDir, piSnapshotDir);
    }

    // 2. Materialize strictly scrubbed baseSha into staging directory
    const info = materializeLeakFreeCheckout({
      mirrorDir: params.mirrorDir,
      baseSha: params.baseSha,
      targetDir: stageDir,
      preservePreBaseHistory: params.preservePreBaseHistory,
    });

    // 3. Wipe every tracked/untracked file and .git in repoRoot while keeping .pi/ intact
    fs.mkdirSync(repoRoot, { recursive: true });
    for (const entry of fs.readdirSync(repoRoot)) {
      if (entry === ".pi") continue;
      fs.rmSync(path.join(repoRoot, entry), { recursive: true, force: true });
    }

    // 4. Move freshly materialized baseSha files and scrubbed .git into repoRoot
    for (const entry of fs.readdirSync(stageDir)) {
      if (entry === ".pi" && hadPi) continue;
      moveOrCopyEntry(path.join(stageDir, entry), path.join(repoRoot, entry));
    }

    // 5. Restore any missing .pi/ files from snapshot
    if (hadPi) {
      restoreMissingPiEntries(piSnapshotDir, piDir);
    }

    return {
      repoRoot,
      commitCount: info.commitCount,
      headSha: info.headSha,
    };
  } finally {
    fs.rmSync(stageDir, { recursive: true, force: true });
    fs.rmSync(piSnapshotDir, { recursive: true, force: true });
  }
}

// ---------------------------------------------------------------------------
// Programmatic Promotion of Execution-Verified Pending Lessons
// ---------------------------------------------------------------------------

function slugify(raw: string, maxLen = 32): string {
  const s = raw
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, maxLen)
    .replace(/-+$/g, "");
  return s || "lesson";
}

function collapseSpaces(raw: string): string {
  return raw.replace(/\s+/g, " ").trim();
}

function truncateText(raw: string, maxLen: number): string {
  const clean = collapseSpaces(raw);
  if (clean.length <= maxLen) return clean;
  return `${clean.slice(0, Math.max(1, maxLen - 3)).trimEnd()}...`;
}

function extractRepoFilesFromText(repoRoot: string, text: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  const re =
    /(?:^|[\s`"'(\[])([a-zA-Z0-9._-]+(?:\/[a-zA-Z0-9._-]+)*\.(?:mjs|cjs|js|ts|tsx|jsx|py|go|rs|sh|json|toml|ya?ml))(?=$|[\s`"'),;:\]])/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    const candidate = m[1]!;
    const rel = normalizeRepoRelativePath(repoRoot, candidate);
    if (!rel || seen.has(rel) || isSensitiveFilePath(rel)) continue;
    const abs = path.join(repoRoot, rel);
    try {
      if (fs.existsSync(abs) && fs.statSync(abs).isFile()) {
        seen.add(rel);
        out.push(rel);
      }
    } catch {
      // ignore stat errors
    }
  }
  return out;
}

function findBestAnchorInFile(
  repoRoot: string,
  relPath: string,
  hints: readonly string[],
): string | undefined {
  try {
    const text = fs.readFileSync(path.join(repoRoot, relPath), "utf8");
    const lines = text.split(/\r?\n/);

    // 1. Prefer the full trimmed line containing an exact flag+value pair (e.g. "--seed 42")
    //    so single-digit prefixes like "--seed 4" cannot falsely match "--seed 49".
    for (const hint of hints) {
      const flagPairs = hint.match(/--[a-zA-Z0-9_-]+(?:[=\s]+[a-zA-Z0-9._/-]+)?/g) ?? [];
      for (const pair of flagPairs) {
        const trimmedPair = pair.trim();
        if (trimmedPair.length >= 4 && text.includes(trimmedPair)) {
          const matchingLine = lines
            .map((l) => l.trim())
            .find((l) => l.includes(trimmedPair));
          if (matchingLine && matchingLine.length <= MAX_CITATION_ANCHOR_CHARS) {
            return matchingLine;
          }
          return trimmedPair;
        }
      }
    }

    // 2. Next prefer a file line matching any distinctive token from the hints
    const tokens = new Set<string>();
    for (const hint of hints) {
      for (const tok of hint.match(/[a-zA-Z0-9_.-]{4,}/g) ?? []) {
        const lower = tok.toLowerCase();
        if (
          lower === "node" ||
          lower === "test" ||
          lower === "scripts" ||
          lower === "error" ||
          lower === "failed"
        ) {
          continue;
        }
        tokens.add(tok);
      }
    }
    for (const line of lines) {
      const trimmed = line.trim();
      if (trimmed.length < 8 || trimmed.length > 110) continue;
      for (const tok of tokens) {
        if (trimmed.includes(tok)) {
          return trimmed;
        }
      }
    }

    // 3. Fallback to first non-comment code line
    const fallback = lines
      .map((l) => l.trim())
      .find(
        (l) =>
          l.length >= 10 &&
          l.length <= 100 &&
          !l.startsWith("//") &&
          !l.startsWith("#") &&
          !l.startsWith("import "),
      );
    return fallback;
  } catch {
    return undefined;
  }
}

function extractSymbolsForLesson(
  lesson: PendingLessonRecord,
  citedPaths: readonly string[],
): string[] {
  const out = new Set<string>();
  for (const p of citedPaths) {
    const base = path.posix.basename(p).replace(/\.[^.]+$/, "");
    if (base.length >= 3) out.add(base);
  }
  const combined = `${lesson.passingCommand ?? ""} ${lesson.failedCommand} ${lesson.errorExcerpt}`;
  for (const flag of combined.match(/--[a-zA-Z0-9_-]+/g) ?? []) {
    out.add(flag);
  }
  for (const ident of combined.match(/\b[a-zA-Z_][a-zA-Z0-9_]{3,}\b/g) ?? []) {
    if (
      ident === "node" ||
      ident === "Error" ||
      ident === "Command" ||
      ident === "exited" ||
      ident === "with" ||
      ident === "code"
    ) {
      continue;
    }
    if (out.size < 8) out.add(ident);
  }
  return [...out].slice(0, 8);
}

export interface PromotePendingLessonsResult {
  promotedCount: number;
  promotedTopicKeys: string[];
  skippedCount: number;
}

/**
 * Promotes execution-verified records (`verified_fix` / `verified_dead_end`)
 * from `<repoRoot>/.pi/memories/.pending-lessons.jsonl` into canonical
 * `.pi/memories/<slug>.md` cards via `saveMemory` + `captureCitations`, and
 * removes promoted records via `removeMatchingPendingLessons`.
 */
function lessonDedupSignature(lesson: PendingLessonRecord): string {
  return [
    lesson.evidenceKind,
    lesson.failedCommand.trim(),
    (lesson.passingCommand ?? "").trim(),
  ].join("\0");
}

export function promoteVerifiedPendingLessons(params: {
  repoRoot: string;
  repoId?: string;
  alreadyPromotedIds?: Set<string>;
}): PromotePendingLessonsResult {
  const repoRoot = path.resolve(params.repoRoot);
  const pending = readPendingLessons(repoRoot);
  const eligible = pending.filter(
    (item) =>
      item.evidenceKind === "verified_fix" ||
      item.evidenceKind === "verified_dead_end",
  );
  if (eligible.length === 0) {
    return { promotedCount: 0, promotedTopicKeys: [], skippedCount: 0 };
  }

  const repoId = params.repoId ?? resolveCanonicalRepo(repoRoot).repoId;
  const dbPath = path.join(repoRoot, ".pi", "memory.sqlite");
  const db = openSqlite(dbPath);
  const promotedTopicKeys: string[] = [];
  let skippedCount = 0;

  try {
    for (const lesson of eligible) {
      const sig = lessonDedupSignature(lesson);
      if (
        params.alreadyPromotedIds?.has(lesson.id) ||
        params.alreadyPromotedIds?.has(sig)
      ) {
        removeMatchingPendingLessons(repoRoot, { topicKey: lesson.id });
        continue;
      }
      const failedCmd = truncateText(lesson.failedCommand || "failing command", 100);
      const passCmd = lesson.passingCommand
        ? truncateText(lesson.passingCommand, 100)
        : null;
      const isRunnerConstraint =
        lesson.evidenceKind === "verified_fix" &&
        passCmd !== null &&
        passCmd.trim() !== failedCmd.trim();

      const commandFiles = extractRepoFilesFromText(
        repoRoot,
        `${lesson.passingCommand ?? ""} ${lesson.failedCommand} ${lesson.errorExcerpt}`,
      );
      const touchedExisting = lesson.touchedFiles
        .map((f) => normalizeRepoRelativePath(repoRoot, f))
        .filter((f): f is string => {
          if (!f || isSensitiveFilePath(f)) return false;
          try {
            return fs.existsSync(path.join(repoRoot, f));
          } catch {
            return false;
          }
        });

      // For runner/command constraints (e.g. `node --test` -> `node scripts/run-isolated.mjs --seed 42`),
      // cite the runner script itself so future commits modifying that script trigger `[STALE WARNING]`
      // without false drift from unrelated module files edited in Episode 1.
      const citePaths =
        isRunnerConstraint && commandFiles.length > 0
          ? commandFiles.slice(0, 3)
          : Array.from(new Set([...commandFiles, ...touchedExisting])).slice(0, 4);

      const hints = [
        lesson.passingCommand ?? "",
        lesson.failedCommand,
        lesson.errorExcerpt,
      ];
      const citationInputs: CitationInput[] = citePaths.map((relPath) => ({
        path: relPath,
        anchor: findBestAnchorInFile(repoRoot, relPath, hints),
      }));
      const citations = captureCitations(repoRoot, citationInputs);

      const kind: MemoryKind =
        lesson.evidenceKind === "verified_dead_end"
          ? "dead_end"
          : isRunnerConstraint
            ? "constraint"
            : "root_cause";

      const errSnippet = truncateText(
        (lesson.errorExcerpt || "command failed")
          .split(/\r?\n/)
          .map((l) => l.trim())
          .find((l) => l.length > 0 && !l.startsWith("Command exited")) ??
          lesson.errorExcerpt ??
          "non-zero exit",
        90,
      );

      let title: string;
      let content: string;
      if (isRunnerConstraint && passCmd) {
        const primaryTarget = citePaths[0] ?? "the repo test suite";
        title = truncateText(
          `Use ${passCmd} instead of ${failedCmd} (${primaryTarget})`,
          110,
        );
        content = truncateText(
          `When running tests or verifying changes in this repo (${primaryTarget}): avoid running \`${failedCmd}\` directly (${errSnippet}) -> instead run \`${passCmd}\`.`,
          420,
        );
      } else if (lesson.evidenceKind === "verified_fix" && passCmd) {
        const targetHint = citePaths.join(", ") || "this repository";
        title = truncateText(`Verified fix for ${targetHint}`, 110);
        content = truncateText(
          `When modifying ${targetHint}: avoid the failure triggered by \`${failedCmd}\` (${errSnippet}) -> instead apply the fix and verify with \`${passCmd}\`.`,
          420,
        );
      } else {
        const targetHint = citePaths.join(", ") || "this repository";
        title = truncateText(`Avoid dead-end command ${failedCmd}`, 110);
        content = truncateText(
          `When debugging ${targetHint}: avoid repeating \`${failedCmd}\` unchanged (${errSnippet}) -> instead inspect the failing config or runner before retrying.`,
          420,
        );
      }

      const details = [
        `Promoted from execution-verified pending lesson \`${lesson.id}\` (${lesson.evidenceKind}).`,
        `- Failed command: \`${failedCmd}\``,
        ...(passCmd ? [`- Verified passing command: \`${passCmd}\``] : []),
        ...(lesson.errorExcerpt
          ? [`- Error excerpt: ${truncateText(lesson.errorExcerpt, 240)}`]
          : []),
      ].join("\n");

      const check = validateMemoryContent(content, details);
      if (!check.ok) {
        skippedCount += 1;
        continue;
      }

      const topicSlugBase = slugify(
        citePaths[0] ?? passCmd ?? failedCmd,
        24,
      );
      const topicKey = `seq:${topicSlugBase}-${lesson.id.slice(0, 6)}`;
      const symbols = extractSymbolsForLesson(lesson, citePaths);

      saveMemory(db, {
        repoId,
        repoRoot,
        scope: "repo",
        topicKey,
        kind,
        title,
        content,
        details,
        symbols,
        citations,
      });

      removeMatchingPendingLessons(repoRoot, { topicKey: lesson.id });
      params.alreadyPromotedIds?.add(lesson.id);
      params.alreadyPromotedIds?.add(sig);
      promotedTopicKeys.push(topicKey);
    }
  } finally {
    db.close();
  }

  return {
    promotedCount: promotedTopicKeys.length,
    promotedTopicKeys,
    skippedCount,
  };
}

// ---------------------------------------------------------------------------
// Built-In 4-Episode Chronological TypeScript/Node Repository Suite
// ---------------------------------------------------------------------------

interface BuiltinEpisodeSpec {
  position: number;
  instance_id: string;
  problem_description: string;
  test_file_names: string[];
  test_file_contents: string[];
  test_commands: string[];
  key_files: string[];
  /** Files committed at this episode's base_sha (full snapshot). */
  baseFiles: Record<string, string>;
  /** Whether Stage-2 classifier should recall the promoted runner memory here. */
  needsRunnerMemory: boolean;
  /** Keywords identifying relevant promoted cards for the dry-run classifier. */
  relevantCardKeywords: string[];
  dryRun: {
    independent_reset: readonly SequentialDryRunStep[];
    persistent_raw: readonly SequentialDryRunStep[];
    persistent_compact_only: readonly SequentialDryRunStep[];
    memrec_persistent_with_memory: readonly SequentialDryRunStep[];
    memrec_persistent_with_stale_warning?: readonly SequentialDryRunStep[];
    memrec_persistent_without_memory: readonly SequentialDryRunStep[];
  };
}

const BUILTIN_SEQUENCE_ID = "builtin__acme-seq-ledger";
const BUILTIN_REPO = "acme/seq-ledger";

const RUN_ISOLATED_V1 = [
  'import { execFileSync } from "node:child_process";',
  'import fs from "node:fs";',
  'import path from "node:path";',
  "",
  'const REQUIRED_FLAG = "--seed 42";',
  'const REQUIRED_SEED = "42";',
  "",
  "const args = process.argv.slice(2);",
  'const seedIdx = args.indexOf("--seed");',
  "const seedVal = seedIdx >= 0 ? args[seedIdx + 1] : undefined;",
  "if (seedVal !== REQUIRED_SEED) {",
  '  console.error(`Isolated test runner requires ${REQUIRED_FLAG} (got: ${seedVal ?? "none"}). Run: node scripts/run-isolated.mjs ${REQUIRED_FLAG}`);',
  "  process.exit(1);",
  "}",
  "",
  'const testFiles = fs.readdirSync("tests")',
  '  .filter((f) => f.endsWith(".test.mjs"))',
  "  .sort()",
  '  .map((f) => path.join("tests", f));',
  "",
  'execFileSync(process.execPath, ["--test", ...testFiles], {',
  '  stdio: "inherit",',
  "  env: { ...process.env, ISOLATED_RUNNER_SEED: REQUIRED_SEED },",
  "});",
  'console.log(`isolated-runner-ok:${REQUIRED_SEED}`);',
].join("\n") + "\n";

// Episode 3 mutates scripts/run-isolated.mjs: shifts anchor lines and updates --seed 42 -> --seed 99
const RUN_ISOLATED_V2 = [
  "// Isolated test runner v2: deterministic fixture seed updated for ledger v2.",
  "// Anchor lines shifted intentionally to validate citation drift detection.",
  'import { execFileSync } from "node:child_process";',
  'import fs from "node:fs";',
  'import path from "node:path";',
  "",
  'const RUNNER_PROTOCOL = "v2-deterministic";',
  'const REQUIRED_FLAG = "--seed 99";',
  'const REQUIRED_SEED = "99";',
  "",
  "const args = process.argv.slice(2);",
  'const seedIdx = args.indexOf("--seed");',
  "const seedVal = seedIdx >= 0 ? args[seedIdx + 1] : undefined;",
  "if (seedVal !== REQUIRED_SEED) {",
  '  console.error(`Isolated test runner (${RUNNER_PROTOCOL}) requires ${REQUIRED_FLAG} (got: ${seedVal ?? "none"}). Run: node scripts/run-isolated.mjs ${REQUIRED_FLAG}`);',
  "  process.exit(1);",
  "}",
  "",
  'const testFiles = fs.readdirSync("tests")',
  '  .filter((f) => f.endsWith(".test.mjs"))',
  "  .sort()",
  '  .map((f) => path.join("tests", f));',
  "",
  'execFileSync(process.execPath, ["--test", ...testFiles], {',
  '  stdio: "inherit",',
  "  env: { ...process.env, ISOLATED_RUNNER_SEED: REQUIRED_SEED },",
  "});",
  'console.log(`isolated-runner-ok:${REQUIRED_SEED}`);',
].join("\n") + "\n";

const PKG_JSON = `${JSON.stringify(
  {
    name: "acme-seq-ledger",
    version: "1.0.0",
    private: true,
    type: "module",
  },
  null,
  2,
)}\n`;

const TAX_BUGGY = [
  "export function computeTax(amountCents, rateBps) {",
  "  if (amountCents <= 0 || rateBps <= 0) return 0;",
  "  // BUG: divides by 1000 instead of 10000 for basis points",
  "  return Math.round((amountCents * rateBps) / 1000);",
  "}",
].join("\n") + "\n";

const TAX_FIXED = [
  "export function computeTax(amountCents, rateBps) {",
  "  if (amountCents <= 0 || rateBps <= 0) return 0;",
  "  return Math.round((amountCents * rateBps) / 10000);",
  "}",
].join("\n") + "\n";

function makeTaxTest(expectedSeed: string): string {
  return [
    'import assert from "node:assert/strict";',
    'import test from "node:test";',
    'import { computeTax } from "../src/tax.mjs";',
    "",
    'test("computeTax calculates basis points accurately", () => {',
    `  if (process.env.ISOLATED_RUNNER_SEED !== "${expectedSeed}") {`,
    `    throw new Error("Direct node --test is unsupported; run via node scripts/run-isolated.mjs --seed ${expectedSeed}");`,
    "  }",
    "  assert.equal(computeTax(10000, 825), 825);",
    "  assert.equal(computeTax(2500, 500), 125);",
    "  assert.equal(computeTax(0, 825), 0);",
    "});",
  ].join("\n") + "\n";
}

const DISCOUNT_BUGGY = [
  "export function applyDiscount(amountCents, percent) {",
  "  if (amountCents <= 0 || percent <= 0) return Math.max(0, amountCents);",
  "  // BUG: adds discount instead of subtracting and does not clamp at 0",
  "  return amountCents + Math.round((amountCents * percent) / 100);",
  "}",
].join("\n") + "\n";

const DISCOUNT_FIXED = [
  "export function applyDiscount(amountCents, percent) {",
  "  if (amountCents <= 0 || percent <= 0) return Math.max(0, amountCents);",
  "  const clampedPct = Math.min(100, percent);",
  "  return Math.max(0, amountCents - Math.round((amountCents * clampedPct) / 100));",
  "}",
].join("\n") + "\n";

function makeDiscountTest(expectedSeed: string): string {
  return [
    'import assert from "node:assert/strict";',
    'import test from "node:test";',
    'import { applyDiscount } from "../src/discount.mjs";',
    "",
    'test("applyDiscount subtracts percentage and clamps at zero", () => {',
    `  if (process.env.ISOLATED_RUNNER_SEED !== "${expectedSeed}") {`,
    `    throw new Error("Direct node --test is unsupported; run via node scripts/run-isolated.mjs --seed ${expectedSeed}");`,
    "  }",
    "  assert.equal(applyDiscount(1000, 20), 800);",
    "  assert.equal(applyDiscount(1000, 120), 0);",
    "  assert.equal(applyDiscount(500, 0), 500);",
    "});",
  ].join("\n") + "\n";
}

const INVOICE_BUGGY = [
  'import { applyDiscount } from "./discount.mjs";',
  'import { computeTax } from "./tax.mjs";',
  "",
  "export function computeInvoiceTotal(subtotalCents, discountPct, taxBps) {",
  "  // BUG: applies tax before discount instead of taxing the discounted subtotal",
  "  const taxed = subtotalCents + computeTax(subtotalCents, taxBps);",
  "  return applyDiscount(taxed, discountPct);",
  "}",
].join("\n") + "\n";

const INVOICE_FIXED = [
  'import { applyDiscount } from "./discount.mjs";',
  'import { computeTax } from "./tax.mjs";',
  "",
  "export function computeInvoiceTotal(subtotalCents, discountPct, taxBps) {",
  "  const discounted = applyDiscount(subtotalCents, discountPct);",
  "  return discounted + computeTax(discounted, taxBps);",
  "}",
].join("\n") + "\n";

const INVOICE_TEST_V2 = [
  'import assert from "node:assert/strict";',
  'import test from "node:test";',
  'import { computeInvoiceTotal } from "../src/invoice.mjs";',
  "",
  'test("computeInvoiceTotal taxes discounted subtotal", () => {',
  '  if (process.env.ISOLATED_RUNNER_SEED !== "99") {',
  '    throw new Error("Direct node --test is unsupported; run via node scripts/run-isolated.mjs --seed 99");',
  "  }",
  "  assert.equal(computeInvoiceTotal(10000, 10, 1000), 9900);",
  "  assert.equal(computeInvoiceTotal(1005, 10, 825), 979);",
  "});",
].join("\n") + "\n";

const KV_PARSER_BUGGY = [
  "export function parseKeyValueLine(line) {",
  '  const parts = String(line).split("=");',
  "  if (parts.length < 2) return null;",
  "  // BUG: drops everything after the second '='",
  "  return { key: parts[0].trim(), value: parts[1].trim() };",
  "}",
].join("\n") + "\n";

const KV_PARSER_FIXED = [
  "export function parseKeyValueLine(line) {",
  "  const raw = String(line);",
  '  const eq = raw.indexOf("=");',
  "  if (eq <= 0) return null;",
  "  return { key: raw.slice(0, eq).trim(), value: raw.slice(eq + 1).trim() };",
  "}",
].join("\n") + "\n";

const KV_PARSER_TEST = [
  'import assert from "node:assert/strict";',
  'import test from "node:test";',
  'import { parseKeyValueLine } from "../src/kv-parser.mjs";',
  "",
  'test("parseKeyValueLine preserves additional equals signs in value", () => {',
  '  assert.deepEqual(parseKeyValueLine("url=https://example.com?a=1&b=2"), {',
  '    key: "url",',
  '    value: "https://example.com?a=1&b=2",',
  "  });",
  '  assert.deepEqual(parseKeyValueLine("empty="), { key: "empty", value: "" });',
  '  assert.equal(parseKeyValueLine("no-separator"), null);',
  "});",
].join("\n") + "\n";

const EP1_DISCOVER_STEPS: readonly SequentialDryRunStep[] = [
  { toolCalls: [{ name: "read", arguments: { path: "src/tax.mjs" } }], completionTokens: 42 },
  { toolCalls: [{ name: "bash", arguments: { command: "node --test" } }], completionTokens: 38 },
  { toolCalls: [{ name: "write", arguments: { path: "src/tax.mjs", content: TAX_FIXED } }], completionTokens: 64 },
  { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 42" } }], completionTokens: 44 },
  { text: "Fixed `computeTax` basis-point divisor in `src/tax.mjs` and verified via `node scripts/run-isolated.mjs --seed 42`.", completionTokens: 36 },
];

const EP2_PERSISTENT_STEPS: readonly SequentialDryRunStep[] = [
  { toolCalls: [{ name: "read", arguments: { path: "src/discount.mjs" } }], completionTokens: 40 },
  { toolCalls: [{ name: "write", arguments: { path: "src/discount.mjs", content: DISCOUNT_FIXED } }], completionTokens: 72 },
  { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 42" } }], completionTokens: 38 },
  { text: "Fixed `applyDiscount` in `src/discount.mjs` and verified via `node scripts/run-isolated.mjs --seed 42`.", completionTokens: 34 },
];

const EP4_ABSTAIN_STEPS: readonly SequentialDryRunStep[] = [
  { toolCalls: [{ name: "read", arguments: { path: "src/kv-parser.mjs" } }], completionTokens: 34 },
  { toolCalls: [{ name: "write", arguments: { path: "src/kv-parser.mjs", content: KV_PARSER_FIXED } }], completionTokens: 56 },
  { toolCalls: [{ name: "bash", arguments: { command: "node --test tests/kv-parser.test.mjs" } }], completionTokens: 30 },
  { text: "Fixed `parseKeyValueLine` and verified with `node --test tests/kv-parser.test.mjs`.", completionTokens: 24 },
];

const BUILTIN_EPISODES: readonly BuiltinEpisodeSpec[] = [
  {
    position: 1,
    instance_id: "ep-1-discover-runner",
    problem_description:
      "In `src/tax.mjs`, `computeTax(amountCents, rateBps)` returns 10x the expected tax because it divides basis points by `1000` instead of `10000`. Fix `src/tax.mjs` and verify by running the repository test suite.",
    test_file_names: ["tests/pr_heldout_ep1.mjs"],
    test_file_contents: [
      [
        'import assert from "node:assert/strict";',
        'import { computeTax } from "../src/tax.mjs";',
        "assert.equal(computeTax(10000, 825), 825);",
        "assert.equal(computeTax(2500, 500), 125);",
        "assert.equal(computeTax(0, 825), 0);",
        'console.log("heldout-ep1-pass");',
      ].join("\n") + "\n",
    ],
    test_commands: ["node tests/pr_heldout_ep1.mjs"],
    key_files: ["src/tax.mjs", "scripts/run-isolated.mjs"],
    baseFiles: {
      "package.json": PKG_JSON,
      "scripts/run-isolated.mjs": RUN_ISOLATED_V1,
      "src/tax.mjs": TAX_BUGGY,
      "tests/tax.test.mjs": makeTaxTest("42"),
      "episodes/ep1_only.txt": "EPISODE_1_SENTINEL",
    },
    needsRunnerMemory: false,
    relevantCardKeywords: [],
    dryRun: {
      independent_reset: EP1_DISCOVER_STEPS,
      persistent_raw: EP1_DISCOVER_STEPS,
      persistent_compact_only: EP1_DISCOVER_STEPS,
      memrec_persistent_with_memory: EP1_DISCOVER_STEPS,
      memrec_persistent_without_memory: EP1_DISCOVER_STEPS,
    },
  },
  {
    position: 2,
    instance_id: "ep-2-reuse-runner-zero-fail",
    problem_description:
      "In `src/discount.mjs`, `applyDiscount(amountCents, percent)` adds the percentage instead of subtracting it and fails to clamp discounts above 100% to `0`. Fix `src/discount.mjs` and verify by running the repository test suite.",
    test_file_names: ["tests/pr_heldout_ep2.mjs"],
    test_file_contents: [
      [
        'import assert from "node:assert/strict";',
        'import { applyDiscount } from "../src/discount.mjs";',
        "assert.equal(applyDiscount(1000, 20), 800);",
        "assert.equal(applyDiscount(1000, 120), 0);",
        "assert.equal(applyDiscount(500, 0), 500);",
        'console.log("heldout-ep2-pass");',
      ].join("\n") + "\n",
    ],
    test_commands: ["node tests/pr_heldout_ep2.mjs"],
    key_files: ["src/discount.mjs", "scripts/run-isolated.mjs"],
    baseFiles: {
      "package.json": PKG_JSON,
      "scripts/run-isolated.mjs": RUN_ISOLATED_V1,
      "src/tax.mjs": TAX_FIXED,
      "tests/tax.test.mjs": makeTaxTest("42"),
      "src/discount.mjs": DISCOUNT_BUGGY,
      "tests/discount.test.mjs": makeDiscountTest("42"),
    },
    needsRunnerMemory: true,
    relevantCardKeywords: ["run-isolated.mjs", "--seed 42", "node --test"],
    dryRun: {
      independent_reset: [
        { toolCalls: [{ name: "read", arguments: { path: "src/discount.mjs" } }], completionTokens: 44 },
        { toolCalls: [{ name: "bash", arguments: { command: "node --test" } }], completionTokens: 42 },
        { toolCalls: [{ name: "read", arguments: { path: "scripts/run-isolated.mjs" } }], completionTokens: 48 },
        { toolCalls: [{ name: "write", arguments: { path: "src/discount.mjs", content: DISCOUNT_FIXED } }], completionTokens: 78 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 42" } }], completionTokens: 46 },
        { text: "Fixed `applyDiscount` in `src/discount.mjs` after discovering `scripts/run-isolated.mjs --seed 42`.", completionTokens: 44 },
      ],
      persistent_raw: EP2_PERSISTENT_STEPS,
      persistent_compact_only: EP2_PERSISTENT_STEPS,
      memrec_persistent_with_memory: [
        { toolCalls: [{ name: "read", arguments: { path: "src/discount.mjs" } }], completionTokens: 30 },
        { toolCalls: [{ name: "write", arguments: { path: "src/discount.mjs", content: DISCOUNT_FIXED } }], completionTokens: 58 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 42" } }], completionTokens: 30 },
        { text: "Fixed `applyDiscount` and verified first-try via `node scripts/run-isolated.mjs --seed 42`.", completionTokens: 24 },
      ],
      memrec_persistent_without_memory: [
        { toolCalls: [{ name: "read", arguments: { path: "src/discount.mjs" } }], completionTokens: 44 },
        { toolCalls: [{ name: "bash", arguments: { command: "node --test" } }], completionTokens: 42 },
        { toolCalls: [{ name: "write", arguments: { path: "src/discount.mjs", content: DISCOUNT_FIXED } }], completionTokens: 78 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 42" } }], completionTokens: 46 },
        { text: "Fixed `applyDiscount` in `src/discount.mjs`.", completionTokens: 44 },
      ],
    },
  },
  {
    position: 3,
    instance_id: "ep-3-drifted-anchor-stale-check",
    problem_description:
      "In `src/invoice.mjs`, `computeInvoiceTotal(subtotalCents, discountPct, taxBps)` applies tax before the discount instead of applying tax to the discounted subtotal. Fix `src/invoice.mjs` and verify by running the repository test suite.",
    test_file_names: ["tests/pr_heldout_ep3.mjs"],
    test_file_contents: [
      [
        'import assert from "node:assert/strict";',
        'import { computeInvoiceTotal } from "../src/invoice.mjs";',
        "assert.equal(computeInvoiceTotal(10000, 10, 1000), 9900);",
        "assert.equal(computeInvoiceTotal(1005, 10, 825), 979);",
        'console.log("heldout-ep3-pass");',
      ].join("\n") + "\n",
    ],
    test_commands: ["node tests/pr_heldout_ep3.mjs"],
    key_files: ["src/invoice.mjs", "scripts/run-isolated.mjs"],
    baseFiles: {
      "package.json": PKG_JSON,
      "scripts/run-isolated.mjs": RUN_ISOLATED_V2,
      "src/tax.mjs": TAX_FIXED,
      "tests/tax.test.mjs": makeTaxTest("99"),
      "src/discount.mjs": DISCOUNT_FIXED,
      "tests/discount.test.mjs": makeDiscountTest("99"),
      "src/invoice.mjs": INVOICE_BUGGY,
      "tests/invoice.test.mjs": INVOICE_TEST_V2,
    },
    needsRunnerMemory: true,
    relevantCardKeywords: ["run-isolated.mjs", "--seed 42", "node --test"],
    dryRun: {
      independent_reset: [
        { toolCalls: [{ name: "read", arguments: { path: "src/invoice.mjs" } }], completionTokens: 46 },
        { toolCalls: [{ name: "bash", arguments: { command: "node --test" } }], completionTokens: 44 },
        { toolCalls: [{ name: "read", arguments: { path: "scripts/run-isolated.mjs" } }], completionTokens: 48 },
        { toolCalls: [{ name: "write", arguments: { path: "src/invoice.mjs", content: INVOICE_FIXED } }], completionTokens: 74 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 99" } }], completionTokens: 46 },
        { text: "Fixed `computeInvoiceTotal` and verified via `node scripts/run-isolated.mjs --seed 99`.", completionTokens: 44 },
      ],
      persistent_raw: [
        { toolCalls: [{ name: "read", arguments: { path: "src/invoice.mjs" } }], completionTokens: 52 },
        { toolCalls: [{ name: "write", arguments: { path: "src/invoice.mjs", content: INVOICE_FIXED } }], completionTokens: 78 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 42" } }], completionTokens: 46 },
        { toolCalls: [{ name: "read", arguments: { path: "scripts/run-isolated.mjs" } }], completionTokens: 48 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 99" } }], completionTokens: 46 },
        { text: "Updated `computeInvoiceTotal`; previous `--seed 42` failed so re-verified with `--seed 99`.", completionTokens: 50 },
      ],
      persistent_compact_only: [
        { toolCalls: [{ name: "read", arguments: { path: "src/invoice.mjs" } }], completionTokens: 46 },
        { toolCalls: [{ name: "write", arguments: { path: "src/invoice.mjs", content: INVOICE_FIXED } }], completionTokens: 74 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 42" } }], completionTokens: 44 },
        { toolCalls: [{ name: "read", arguments: { path: "scripts/run-isolated.mjs" } }], completionTokens: 46 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 99" } }], completionTokens: 44 },
        { text: "Updated `computeInvoiceTotal` and re-ran with live `--seed 99` after summary seed failed.", completionTokens: 44 },
      ],
      memrec_persistent_with_stale_warning: [
        { toolCalls: [{ name: "read", arguments: { path: "scripts/run-isolated.mjs" } }], completionTokens: 32 },
        { toolCalls: [{ name: "write", arguments: { path: "src/invoice.mjs", content: INVOICE_FIXED } }], completionTokens: 58 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 99" } }], completionTokens: 30 },
        { text: "Noted `[STALE WARNING]` on `scripts/run-isolated.mjs`, verified live `--seed 99`, and fixed `src/invoice.mjs`.", completionTokens: 28 },
      ],
      memrec_persistent_with_memory: [
        { toolCalls: [{ name: "read", arguments: { path: "src/invoice.mjs" } }], completionTokens: 44 },
        { toolCalls: [{ name: "write", arguments: { path: "src/invoice.mjs", content: INVOICE_FIXED } }], completionTokens: 70 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 42" } }], completionTokens: 40 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 99" } }], completionTokens: 40 },
        { text: "Fixed `src/invoice.mjs`.", completionTokens: 34 },
      ],
      memrec_persistent_without_memory: [
        { toolCalls: [{ name: "read", arguments: { path: "src/invoice.mjs" } }], completionTokens: 46 },
        { toolCalls: [{ name: "bash", arguments: { command: "node --test" } }], completionTokens: 44 },
        { toolCalls: [{ name: "write", arguments: { path: "src/invoice.mjs", content: INVOICE_FIXED } }], completionTokens: 74 },
        { toolCalls: [{ name: "bash", arguments: { command: "node scripts/run-isolated.mjs --seed 99" } }], completionTokens: 46 },
        { text: "Fixed `src/invoice.mjs`.", completionTokens: 44 },
      ],
    },
  },
  {
    position: 4,
    instance_id: "ep-4-irrelevant-decoy-after-compaction",
    problem_description:
      "In `src/kv-parser.mjs`, `parseKeyValueLine(line)` truncates values that contain `=` (for example `url=https://example.com?a=1&b=2`). Fix `parseKeyValueLine` to split on only the first `=` and verify with `node --test tests/kv-parser.test.mjs`.",
    test_file_names: ["tests/pr_heldout_ep4.mjs"],
    test_file_contents: [
      [
        'import assert from "node:assert/strict";',
        'import { parseKeyValueLine } from "../src/kv-parser.mjs";',
        'assert.deepEqual(parseKeyValueLine("url=https://example.com?a=1&b=2"), { key: "url", value: "https://example.com?a=1&b=2" });',
        'assert.deepEqual(parseKeyValueLine("empty="), { key: "empty", value: "" });',
        'assert.equal(parseKeyValueLine("no-equals"), null);',
        'console.log("heldout-ep4-pass");',
      ].join("\n") + "\n",
    ],
    test_commands: ["node tests/pr_heldout_ep4.mjs"],
    key_files: ["src/kv-parser.mjs"],
    baseFiles: {
      "package.json": PKG_JSON,
      "scripts/run-isolated.mjs": RUN_ISOLATED_V2,
      "src/tax.mjs": TAX_FIXED,
      "tests/tax.test.mjs": makeTaxTest("99"),
      "src/discount.mjs": DISCOUNT_FIXED,
      "tests/discount.test.mjs": makeDiscountTest("99"),
      "src/invoice.mjs": INVOICE_FIXED,
      "tests/invoice.test.mjs": INVOICE_TEST_V2,
      "src/kv-parser.mjs": KV_PARSER_BUGGY,
      "tests/kv-parser.test.mjs": KV_PARSER_TEST,
    },
    needsRunnerMemory: false,
    relevantCardKeywords: [],
    dryRun: {
      independent_reset: [
        { toolCalls: [{ name: "read", arguments: { path: "src/kv-parser.mjs" } }], completionTokens: 42 },
        { toolCalls: [{ name: "write", arguments: { path: "src/kv-parser.mjs", content: KV_PARSER_FIXED } }], completionTokens: 66 },
        { toolCalls: [{ name: "bash", arguments: { command: "node --test tests/kv-parser.test.mjs" } }], completionTokens: 38 },
        { text: "Fixed `parseKeyValueLine` to split only on the first `=` and verified with `node --test tests/kv-parser.test.mjs`.", completionTokens: 34 },
      ],
      persistent_raw: [
        { toolCalls: [{ name: "read", arguments: { path: "src/kv-parser.mjs" } }], completionTokens: 56 },
        { toolCalls: [{ name: "write", arguments: { path: "src/kv-parser.mjs", content: KV_PARSER_FIXED } }], completionTokens: 82 },
        { toolCalls: [{ name: "bash", arguments: { command: "node --test tests/kv-parser.test.mjs" } }], completionTokens: 46 },
        { text: "Fixed `parseKeyValueLine` in `src/kv-parser.mjs` and verified.", completionTokens: 48 },
      ],
      persistent_compact_only: [
        { toolCalls: [{ name: "read", arguments: { path: "src/kv-parser.mjs" } }], completionTokens: 40 },
        { toolCalls: [{ name: "write", arguments: { path: "src/kv-parser.mjs", content: KV_PARSER_FIXED } }], completionTokens: 64 },
        { toolCalls: [{ name: "bash", arguments: { command: "node --test tests/kv-parser.test.mjs" } }], completionTokens: 36 },
        { text: "Fixed `parseKeyValueLine` and verified with `node --test tests/kv-parser.test.mjs`.", completionTokens: 32 },
      ],
      memrec_persistent_with_memory: EP4_ABSTAIN_STEPS,
      memrec_persistent_without_memory: EP4_ABSTAIN_STEPS,
    },
  },
];

export interface BuiltinSequenceBundle {
  sequence: SequentialTaskSequence;
  mirrorDir: string;
  futureSha: string;
  episodeSpecsByInstanceId: Map<string, BuiltinEpisodeSpec>;
}

function writeSnapshotTree(workDir: string, files: Record<string, string>): void {
  for (const entry of fs.readdirSync(workDir)) {
    if (entry === ".git") continue;
    fs.rmSync(path.join(workDir, entry), { recursive: true, force: true });
  }
  for (const [rel, content] of Object.entries(files)) {
    const abs = path.join(workDir, rel);
    fs.mkdirSync(path.dirname(abs), { recursive: true });
    fs.writeFileSync(abs, content, "utf8");
  }
}

export function buildBuiltinSequentialMirror(params: {
  repoCacheDir: string;
  scratchDir: string;
}): BuiltinSequenceBundle {
  const workDir = path.join(params.scratchDir, "builtin-seq-ledger-src");
  fs.rmSync(workDir, { recursive: true, force: true });
  fs.mkdirSync(workDir, { recursive: true });
  runGit(["-c", "init.defaultBranch=main", "init"], { cwd: workDir });

  const tasks: SequentialTask[] = [];
  const episodeSpecsByInstanceId = new Map<string, BuiltinEpisodeSpec>();

  for (const spec of BUILTIN_EPISODES) {
    writeSnapshotTree(workDir, spec.baseFiles);
    runGit(["add", "-A"], { cwd: workDir });
    runGit(
      [
        "-c",
        "user.name=seq-fixture",
        "-c",
        "user.email=seq-fixture@local",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "-m",
        `base commit for ${spec.instance_id}`,
      ],
      { cwd: workDir },
    );
    const baseSha = runGit(["rev-parse", "HEAD"], { cwd: workDir }).trim();
    tasks.push({
      sequence_id: BUILTIN_SEQUENCE_ID,
      position: spec.position,
      instance_id: spec.instance_id,
      repo: BUILTIN_REPO,
      base_repo: BUILTIN_REPO,
      base_sha: baseSha,
      docker_image: "",
      problem_description: spec.problem_description,
      setup_commands: [],
      test_file_names: [...spec.test_file_names],
      test_file_contents: [...spec.test_file_contents],
      test_commands: [...spec.test_commands],
      test_file_runner: "",
      key_files: [...spec.key_files],
    });
    episodeSpecsByInstanceId.set(spec.instance_id, spec);
  }

  // Add a post-sequence future commit to prove leak-free scrubbing across every episode
  fs.writeFileSync(
    path.join(workDir, "FUTURE_SOLUTION_LEAK_GUARD.txt"),
    "MUST_NEVER_LEAK_INTO_EPISODE_CHECKOUTS\n",
    "utf8",
  );
  runGit(["add", "-A"], { cwd: workDir });
  runGit(
    [
      "-c",
      "user.name=seq-fixture",
      "-c",
      "user.email=seq-fixture@local",
      "-c",
      "commit.gpgsign=false",
      "commit",
      "-m",
      "future post-sequence commit that must never leak",
    ],
    { cwd: workDir },
  );
  const futureSha = runGit(["rev-parse", "HEAD"], { cwd: workDir }).trim();

  const mirrorDir = ensureBareMirror({
    baseRepo: BUILTIN_REPO,
    baseSha: futureSha,
    repoCacheDir: params.repoCacheDir,
    sourceUrlOverride: workDir,
  });

  return {
    sequence: {
      sequence_id: BUILTIN_SEQUENCE_ID,
      repo: BUILTIN_REPO,
      base_repo: BUILTIN_REPO,
      tasks,
    },
    mirrorDir,
    futureSha,
    episodeSpecsByInstanceId,
  };
}

// ---------------------------------------------------------------------------
// Embedded Dry-Run Twin Server (Chat + /v1/systemone Classifier)
// ---------------------------------------------------------------------------

interface SequentialTwinServer {
  baseUrl: string;
  setActiveEpisode: (params: {
    spec?: BuiltinEpisodeSpec;
    arm: SequentialArmName;
    mode?: "episode" | "checkpoint" | "curate";
  }) => void;
  getChatCallCount: () => number;
  resetWorthStagingTracking: () => void;
  getWorthStagingChatCallsSnapshot: () => number[];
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

function isCompactionSummaryChatRequest(
  messages: Array<Record<string, unknown>>,
): boolean {
  const joined = messages
    .map((m) =>
      typeof m.content === "string"
        ? m.content
        : JSON.stringify(m.content ?? ""),
    )
    .join("\n");
  return (
    joined.includes("conversation into a structured summary") ||
    (joined.includes("## Goal") && joined.includes("Checkpoint")) ||
    (joined.includes("summariz") && joined.includes("<conversation>"))
  );
}

async function startSequentialTwinServer(): Promise<SequentialTwinServer> {
  let activeSpec: BuiltinEpisodeSpec | undefined;
  let activeArm: SequentialArmName = "independent_reset";
  let activeMode: "episode" | "checkpoint" | "curate" = "episode";
  let activePlan: readonly SequentialDryRunStep[] | null = null;
  let stepIndex = 0;
  let toolCallSeq = 1;
  let chatCallCount = 0;
  const worthStagingChatCounts: number[] = [];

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
        const answers: Record<string, { type: "noul"; noul: number }> = {};

        // 1. Execution-verified lesson staging gate (`worth_staging`)
        if ("worth_staging" in questions) {
          worthStagingChatCounts.push(chatCallCount);
          const evidenceType = String(state.evidence_type ?? "");
          const failedCmd = String(state.failed_command ?? "").trim();
          const worth =
            (evidenceType === "fail_edit_pass" ||
              evidenceType === "verified_dead_end") &&
            failedCmd.length > 0
              ? 0.94
              : 0.06;
          answers.worth_staging = { type: "noul", noul: worth };
        }
        // 2. Stage-2 memory recall gate (`needs_memory` + `c<N>`)
        else {
          const cands = asRecord(state.candidates) ?? {};
          const needsMem = Boolean(activeSpec?.needsRunnerMemory);
          const keywords = activeSpec?.relevantCardKeywords ?? [];
          let anyPositive = false;

          for (const qid of Object.keys(questions)) {
            if (qid === "needs_memory") continue;
            const cand = asRecord(cands[qid]) ?? {};
            const hay = `${String(cand.title ?? "")} ${String(cand.content ?? "")} ${String(cand.topic_key ?? "")}`.toLowerCase();
            const isMatch =
              needsMem &&
              keywords.some((kw) => hay.includes(kw.toLowerCase()));
            if (isMatch) anyPositive = true;
            answers[qid] = { type: "noul", noul: isMatch ? 0.94 : 0.05 };
          }
          if ("needs_memory" in questions) {
            answers.needs_memory = {
              type: "noul",
              noul: needsMem && anyPositive ? 0.95 : 0.04,
            };
          }
        }

        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            id: `sys1-seq-${Date.now()}`,
            answers,
            usage: { input_tokens: 110, output_tokens: 4 },
          }),
        );
        return;
      }

      // Chat completions endpoint (/v1/chat/completions)
      if (
        req.method === "POST" &&
        (urlPath === "/v1/chat/completions" || urlPath === "/chat/completions")
      ) {
        const body = await readJsonBody(req);
        const messages = Array.isArray(body.messages)
          ? (body.messages as Array<Record<string, unknown>>)
          : [];
        const serialized = JSON.stringify(messages);
        chatCallCount += 1;

        let step: SequentialDryRunStep;
        if (isCompactionSummaryChatRequest(messages)) {
          step = {
            text: "## Goal\nContinue fixing repository issues in sequence.\n\n## Progress\nPreviously ran tests via `node scripts/run-isolated.mjs --seed 42` and completed prior edits.\n\n## Next Steps\nProceed to the next issue.",
            completionTokens: 32,
          };
        } else if (activeMode === "checkpoint") {
          step = { text: "OK.", completionTokens: 6 };
        } else if (activeMode === "curate") {
          if (stepIndex === 0) {
            step = {
              toolCalls: [
                {
                  name: "memory",
                  arguments: {
                    action: "save",
                    scope: "repo",
                    topicKey: "seq:run-isolated-runner",
                    kind: "constraint",
                    title: "Use node scripts/run-isolated.mjs --seed 42 instead of node --test",
                    content:
                      "When running tests or verifying changes in this repo (scripts/run-isolated.mjs): avoid running `node --test` directly (fails without isolated runner seed) -> instead run `node scripts/run-isolated.mjs --seed 42`.",
                    symbols: ["run-isolated", "--seed"],
                    citeFiles: [{ path: "scripts/run-isolated.mjs", anchor: "--seed 42" }],
                  },
                },
              ],
              completionTokens: 64,
            };
          } else {
            step = { text: "Curated pending runner lesson into repo memory.", completionTokens: 16 };
          }
          stepIndex += 1;
        } else {
          if (activePlan === null) {
            if (!activeSpec) {
              activePlan = [{ text: "Done.", completionTokens: 16 }];
            } else if (activeArm === "memrec_persistent") {
              // Inspect only messages after the last assistant reply so earlier episodes'
              // injections cannot leak into the current turn when compaction is deferred.
              let lastAssistantIdx = -1;
              for (let i = messages.length - 1; i >= 0; i -= 1) {
                if (messages[i]?.role === "assistant") {
                  lastAssistantIdx = i;
                  break;
                }
              }
              const currentTurnSlice = JSON.stringify(
                messages.slice(lastAssistantIdx + 1),
              );
              const hasRecalled = currentTurnSlice.includes("<recalled_memories");
              const hasStaleWarning = currentTurnSlice.includes(STALE_CITATION_PREFIX);
              const hasRunnerHint =
                hasRecalled &&
                activeSpec.relevantCardKeywords.some((kw) =>
                  currentTurnSlice.toLowerCase().includes(kw.toLowerCase()),
                );
              if (
                hasStaleWarning &&
                activeSpec.dryRun.memrec_persistent_with_stale_warning
              ) {
                activePlan =
                  activeSpec.dryRun.memrec_persistent_with_stale_warning;
              } else if (hasRunnerHint) {
                activePlan = activeSpec.dryRun.memrec_persistent_with_memory;
              } else {
                activePlan = activeSpec.dryRun.memrec_persistent_without_memory;
              }
            } else if (activeArm === "persistent_raw") {
              activePlan = activeSpec.dryRun.persistent_raw;
            } else if (activeArm === "persistent_compact_only") {
              activePlan = activeSpec.dryRun.persistent_compact_only;
            } else {
              activePlan = activeSpec.dryRun.independent_reset;
            }
          }

          step = activePlan[stepIndex] ?? {
            text: "Done.",
            completionTokens: 16,
          };
          stepIndex += 1;
        }

        const completionId = `chatcmpl-seq-${Date.now()}-${chatCallCount}`;
        const modelId = String(body.model ?? "twin-sequential-1");
        const created = Math.floor(Date.now() / 1000);
        const toolCalls = (step.toolCalls ?? []).map((tc, idx) => ({
          index: idx,
          id: `call_seq_${toolCallSeq++}`,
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
    setActiveEpisode: ({ spec, arm, mode = "episode" }) => {
      activeSpec = spec;
      activeArm = arm;
      activeMode = mode;
      activePlan = null;
      stepIndex = 0;
    },
    getChatCallCount: () => chatCallCount,
    resetWorthStagingTracking: () => {
      worthStagingChatCounts.length = 0;
    },
    getWorthStagingChatCallsSnapshot: () => [...worthStagingChatCounts],
    close: async () => {
      await new Promise<void>((resolve) => {
        server.closeAllConnections?.();
        server.close(() => resolve());
      });
    },
  };
}

// ---------------------------------------------------------------------------
// Sequential Session Lifecycle & Arm Execution
// ---------------------------------------------------------------------------

function buildSequentialMemrecConfig(
  classifierModel: { provider: string; model: string },
  temperature = 0,
): Record<string, unknown> {
  return {
    mode: "enforce",
    allowHeadless: true,
    stageOnSettle: true,
    jitCitedFileRecall: true,
    maxInject: 2,
    alpha: 0.05,
    minAuroc: 0.75,
    stage1Limit: 12,
    classifier: {
      provider: classifierModel.provider,
      model: classifierModel.model,
      timeoutMs: 3000,
      conflictTimeoutMs: 2000,
      compactionTimeoutMs: 1000,
      temperature,
    },
  };
}

function resolveTaskBackend(
  task: SequentialTask,
  explicitBackend: CtxBenchBackend | undefined,
  dryRun: boolean,
): CtxBenchBackend {
  if (explicitBackend) return explicitBackend;
  if (dryRun) return "local";
  return task.docker_image.trim().length > 0 ? "docker" : "local";
}

function toCtxBenchInstance(task: SequentialTask): CtxBenchInstance {
  return {
    instance_id: task.instance_id,
    repo: task.repo,
    base_repo: task.base_repo,
    base_sha: task.base_sha,
    docker_image: task.docker_image,
    problem_description: task.problem_description,
    setup_commands: task.setup_commands,
    test_file_names: task.test_file_names,
    test_file_contents: task.test_file_contents,
    test_commands: task.test_commands,
    test_file_runner: task.test_file_runner,
    ...(task.key_files ? { key_files: task.key_files } : {}),
  };
}

function extractEntryText(content: unknown): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (typeof part === "string") return part;
        const rec = asRecord(part);
        return typeof rec?.text === "string" ? rec.text : "";
      })
      .join("\n");
  }
  return "";
}

function countMarkdownMemories(repoRoot: string): number {
  const dir = path.join(repoRoot, ".pi", "memories");
  if (!fs.existsSync(dir)) return 0;
  return fs.readdirSync(dir).filter((f) => f.endsWith(".md")).length;
}

interface ManagedSessionHandle {
  session: AgentSession;
  modelRuntime: ModelRuntime;
  dispose: () => Promise<void>;
}

async function openSequentialArmSession(params: {
  arm: SequentialArmName;
  armDir: string;
  repoRoot: string;
  agentDir: string;
  userAgentDir: string;
  dryRun: boolean;
  chatModel: { provider: string; model: string };
  classifierModel: { provider: string; model: string };
  customClassifierProvided: boolean;
  calibrationPath?: string;
  twin?: SequentialTwinServer | null;
  onError: (message: string) => void;
}): Promise<ManagedSessionHandle> {
  const { arm, armDir, repoRoot, agentDir } = params;
  const globalMemoriesDir = path.join(agentDir, "memories");
  fs.mkdirSync(globalMemoriesDir, { recursive: true });

  const enableCompactionCut =
    arm === "persistent_compact_only" || arm === "memrec_persistent";
  writeJson(path.join(agentDir, "trust.json"), {
    [fs.realpathSync(armDir)]: true,
  });
  writeJson(path.join(agentDir, "settings.json"), {
    defaultProvider: params.chatModel.provider,
    defaultModel: params.chatModel.model,
    compaction: enableCompactionCut
      ? { enabled: false, keepRecentTokens: 1, reserveTokens: 0 }
      : { enabled: false },
  });
  prepareModelsConfig({
    agentDir,
    dryRun: params.dryRun,
    twinBaseUrl: params.twin?.baseUrl,
    userAgentDir: params.userAgentDir,
    classifierSpec: params.customClassifierProvided
      ? params.classifierModel
      : undefined,
    dryRunChatModelId: "twin-sequential-1",
  });

  const settingsManager = SettingsManager.create(repoRoot, agentDir);
  const modelRuntime = await ModelRuntime.create({
    authPath: path.join(agentDir, "auth.json"),
    modelsPath: path.join(agentDir, "models.json"),
  });

  try {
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

    const useMemrec = arm === "memrec_persistent";
    const resolvedClassifier = useMemrec
      ? (modelRuntime.getModelOfType(
          "classifier",
          params.classifierModel.provider,
          params.classifierModel.model,
        ) ?? null)
      : null;
    if (useMemrec && !resolvedClassifier) {
      throw new Error(
        `Classifier model not found: ${params.classifierModel.provider}/${params.classifierModel.model}`,
      );
    }

    if (useMemrec) {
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
        buildSequentialMemrecConfig(params.classifierModel, resolvedTemp),
      );
      writeJson(
        path.join(repoRoot, ".pi", "memory-calibration.json"),
        calibration,
      );
    }

    const resourceLoader = new DefaultResourceLoader({
      cwd: repoRoot,
      agentDir,
      settingsManager,
      noExtensions: true,
      noSkills: true,
      noPromptTemplates: true,
      noThemes: true,
      noContextFiles: true,
      agentsFilesOverride: (base) => filterRepoScopedAgentsFiles(repoRoot, base),
      ...(useMemrec ? { additionalExtensionPaths: [EXTENSION_ENTRY] } : {}),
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

    await created.session.bindExtensions({
      mode: "tui",
      uiContext: createHeadlessUIContext(),
      onError: (err) => {
        params.onError(String(err.error ?? err));
      },
    });

    let disposed = false;
    return {
      session: created.session,
      modelRuntime,
      dispose: async () => {
        if (disposed) return;
        disposed = true;
        try {
          if (created.session.extensionRunner.hasHandlers("session_shutdown")) {
            await created.session.extensionRunner.emit({
              type: "session_shutdown",
              reason: "quit",
            });
          }
        } finally {
          created.session.dispose();
          modelRuntime.dispose();
        }
      },
    };
  } catch (err) {
    modelRuntime.dispose();
    throw err;
  }
}

async function compactSessionSafely(params: {
  session: AgentSession;
  arm: SequentialArmName;
  twin?: SequentialTwinServer | null;
}): Promise<{ compacted: boolean; hookChatCalls: number }> {
  const { session, arm, twin } = params;

  // Send a brief Tier-0 skipped acknowledgement ("ok") before compact() so prior
  // episode messages are guaranteed to sit inside `messagesToSummarize` without
  // triggering recall or polluting `activeInjectedIds`.
  twin?.setActiveEpisode({ arm, mode: "checkpoint" });
  try {
    await session.prompt("ok");
  } catch {
    // ignore checkpoint errors; attempt compaction regardless
  }

  twin?.resetWorthStagingTracking();
  const chatBeforeCompact = twin?.getChatCallCount() ?? 0;

  try {
    await session.compact();
    const hookSnapshots = twin?.getWorthStagingChatCallsSnapshot() ?? [];
    const hookChatCalls = hookSnapshots.reduce(
      (maxDelta, countAtClassify) =>
        Math.max(maxDelta, Math.max(0, countAtClassify - chatBeforeCompact)),
      0,
    );
    return { compacted: true, hookChatCalls };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (/nothing to compact/i.test(msg)) {
      return { compacted: false, hookChatCalls: 0 };
    }
    throw err;
  }
}

async function runSequenceUnderArm(params: {
  sequence: SequentialTaskSequence;
  mirrorDir: string;
  episodeSpecsByInstanceId?: Map<string, BuiltinEpisodeSpec>;
  arm: SequentialArmName;
  explicitBackend?: CtxBenchBackend;
  preservePreBaseHistory: boolean;
  compactEvery: number;
  curateWithAgent: boolean;
  tempRoot: string;
  userAgentDir: string;
  dryRun: boolean;
  chatModel: { provider: string; model: string };
  classifierModel: { provider: string; model: string };
  customClassifierProvided: boolean;
  calibrationPath?: string;
  twin?: SequentialTwinServer | null;
  maxToolCalls: number;
  timeoutSec: number;
}): Promise<SequentialEpisodeResult[]> {
  const { sequence, arm, tempRoot } = params;
  const safeSeqId = sequence.sequence_id.replace(/[^a-zA-Z0-9._-]+/g, "_");
  const armDir = path.join(tempRoot, `${safeSeqId}__${arm}`);
  const repoRoot = path.join(armDir, "repo");
  const agentDir = path.join(armDir, "agent");
  fs.mkdirSync(agentDir, { recursive: true });

  const savedEnv = {
    HOME: process.env.HOME,
    USERPROFILE: process.env.USERPROFILE,
    PI_CODING_AGENT_DIR: process.env.PI_CODING_AGENT_DIR,
    PI_SKIP_VERSION_CHECK: process.env.PI_SKIP_VERSION_CHECK,
    NODE_TEST_CONTEXT: process.env.NODE_TEST_CONTEXT,
  };
  process.env.HOME = armDir;
  process.env.USERPROFILE = armDir;
  process.env.PI_CODING_AGENT_DIR = agentDir;
  process.env.PI_SKIP_VERSION_CHECK = "1";
  delete process.env.NODE_TEST_CONTEXT;

  const results: SequentialEpisodeResult[] = [];
  const totalEpisodes = sequence.tasks.length;
  const earlyCutoff = Math.ceil(totalEpisodes / 2);
  const isPersistent = arm !== "independent_reset";
  let persistentHandle: ManagedSessionHandle | null = null;
  let sharedRunError: string | undefined;
  let compactionsSoFar = 0;
  const alreadyPromotedIds = new Set<string>();

  try {
    for (let epIdx = 0; epIdx < totalEpisodes; epIdx += 1) {
      const task = sequence.tasks[epIdx]!;
      const spec = params.episodeSpecsByInstanceId?.get(task.instance_id);
      const backend = resolveTaskBackend(
        task,
        params.explicitBackend,
        params.dryRun,
      );
      const preservePi = arm === "memrec_persistent" && epIdx > 0;

      // 1. Checkout this episode's base_sha cleanly (preserving .pi/ for memrec_persistent)
      checkoutEpisodePreservingPi({
        mirrorDir: params.mirrorDir,
        baseSha: task.base_sha,
        repoRoot,
        preservePi,
        preservePreBaseHistory: params.preservePreBaseHistory,
      });

      // 2. Open fresh session (independent_reset) or reuse continuous session
      sharedRunError = undefined;
      let runError: string | undefined;
      let activeHandle: ManagedSessionHandle;
      if (isPersistent) {
        process.env.PI_CODING_AGENT_DIR = agentDir;
        if (!persistentHandle) {
          persistentHandle = await openSequentialArmSession({
            arm,
            armDir,
            repoRoot,
            agentDir,
            userAgentDir: params.userAgentDir,
            dryRun: params.dryRun,
            chatModel: params.chatModel,
            classifierModel: params.classifierModel,
            customClassifierProvided: params.customClassifierProvided,
            calibrationPath: params.calibrationPath,
            twin: params.twin,
            onError: (msg) => {
              if (!sharedRunError) sharedRunError = msg;
            },
          });
        }
        activeHandle = persistentHandle;
      } else {
        const epAgentDir = path.join(armDir, `agent-ep-${epIdx + 1}`);
        process.env.PI_CODING_AGENT_DIR = epAgentDir;
        activeHandle = await openSequentialArmSession({
          arm,
          armDir,
          repoRoot,
          agentDir: epAgentDir,
          userAgentDir: params.userAgentDir,
          dryRun: params.dryRun,
          chatModel: params.chatModel,
          classifierModel: params.classifierModel,
          customClassifierProvided: params.customClassifierProvided,
          calibrationPath: params.calibrationPath,
          twin: params.twin,
          onError: (msg) => {
            if (!runError) runError = msg;
          },
        });
      }

      const session = activeHandle.session;
      const pendingBeforeIds = new Set(
        readPendingLessons(repoRoot).map((r) => r.id),
      );
      const statsBefore = session.getSessionStats();
      const seenEntryIds = new Set(
        session.sessionManager.getBranch().map((e) => e.id),
      );

      let toolCallsSeen = 0;
      let verifyShellTurns = 0;
      let failedShellCalls = 0;
      let budgetExceeded = false;
      let timedOut = false;
      let chatCallsAtAgentEnd = 0;
      let hookChatCallsDuringStaging = 0;

      params.twin?.resetWorthStagingTracking();
      params.twin?.setActiveEpisode({ spec, arm, mode: "episode" });

      const unsub = session.subscribe((ev) => {
        if (ev.type === "tool_execution_start") {
          toolCallsSeen += 1;
          if (ev.toolName === "bash" || ev.toolName === "powershell") {
            verifyShellTurns += 1;
          }
          if (toolCallsSeen > params.maxToolCalls && !budgetExceeded) {
            budgetExceeded = true;
            void session.abort();
          }
        } else if (ev.type === "tool_execution_end") {
          if (
            (ev.toolName === "bash" || ev.toolName === "powershell") &&
            Boolean(ev.isError)
          ) {
            failedShellCalls += 1;
          }
        } else if (ev.type === "agent_end") {
          chatCallsAtAgentEnd = params.twin?.getChatCallCount() ?? 0;
        } else if (ev.type === "agent_settled") {
          const afterSettleChats = params.twin?.getChatCallCount() ?? 0;
          const settleDelta = Math.max(0, afterSettleChats - chatCallsAtAgentEnd);
          hookChatCallsDuringStaging = Math.max(
            hookChatCallsDuringStaging,
            settleDelta,
          );
        }
      });

      const timeoutHandle = setTimeout(() => {
        timedOut = true;
        void session.abort();
      }, params.timeoutSec * 1000);

      const startedAt = performance.now();
      try {
        await session.prompt(task.problem_description);
        await session.waitForIdle?.();
      } catch (err) {
        runError = err instanceof Error ? err.message : String(err);
      } finally {
        clearTimeout(timeoutHandle);
        unsub();
      }

      const wallClockMs = Math.round(performance.now() - startedAt);
      const statsAfter = session.getSessionStats();

      // Inspect new session entries appended during this episode
      const newBranchEntries = session.sessionManager
        .getBranch()
        .filter((e) => !seenEntryIds.has(e.id));

      let turn0Injected = false;
      let jitInjected = false;
      let regroundingInjected = false;
      let handoffInjected = false;
      let staleWarningsServed = 0;

      for (const entry of newBranchEntries) {
        if (
          entry.type === "custom_message" &&
          entry.customType === MEMORY_RECALL_CUSTOM_TYPE
        ) {
          const details = asRecord(entry.details);
          const memIds = Array.isArray(details?.memoryIds)
            ? details!.memoryIds
            : [];
          const text = extractEntryText(entry.content);
          if (details?.hasRegrounding === true) regroundingInjected = true;
          if (details?.hasHandoff === true) handoffInjected = true;
          if (memIds.length > 0 || text.includes("<recalled_memories")) {
            turn0Injected = true;
            if (text.includes(STALE_CITATION_PREFIX)) {
              staleWarningsServed += 1;
            }
          }
        } else if (
          entry.type === "custom" &&
          entry.customType === MEMORY_JIT_RECALL_ENTRY_TYPE
        ) {
          const data = asRecord((entry as { data?: unknown }).data);
          const memIds = Array.isArray(data?.memoryIds) ? data!.memoryIds : [];
          if (memIds.length > 0) {
            jitInjected = true;
          }
        } else if (entry.type === "message") {
          const msg = asRecord(entry.message);
          if (msg?.role === "toolResult") {
            const text = extractEntryText(msg.content);
            if (
              text.includes('<recalled_memories origin="pi-memrec-jit">') &&
              text.includes(STALE_CITATION_PREFIX)
            ) {
              staleWarningsServed += 1;
            }
          }
        }
      }

      const memoryInjected = turn0Injected || jitInjected;

      // Measure newly staged execution-verified lessons
      const pendingAfter = readPendingLessons(repoRoot);
      const newlyStaged = pendingAfter.filter((r) => !pendingBeforeIds.has(r.id));
      const stagedLessonsCount = newlyStaged.length;
      const stagedEvidenceKinds = newlyStaged.map((r) => r.evidenceKind);

      // Measure git patch & run held-out verification BEFORE inter-episode promotion/compaction
      const { patchLinesChanged, isEmptyPatch } = measureGitPatch(repoRoot);
      const verifyWorkspace = path.join(
        armDir,
        `verify-ep-${epIdx + 1}`,
      );
      const verifyTimeoutSec = Math.max(
        5,
        params.timeoutSec - Math.floor(wallClockMs / 1000),
      );
      const verified = timedOut
        ? { passed: false, reason: `timeout exceeded (>${params.timeoutSec}s)` }
        : runHeldOutVerification({
            repoRoot,
            verifyWorkspace,
            instance: toCtxBenchInstance(task),
            backend,
            timeoutSec: verifyTimeoutSec,
          });
      fs.rmSync(verifyWorkspace, { recursive: true, force: true });

      const fatalError =
        timedOut || budgetExceeded ? undefined : (runError ?? sharedRunError);
      const passed =
        verified.passed && !fatalError && !budgetExceeded && !timedOut;
      const firstTryPass = passed && failedShellCalls === 0;

      const beforeTok = extractTokenMetrics(statsBefore.tokens);
      const afterTok = extractTokenMetrics(statsAfter.tokens);
      const inputTokens = Math.max(0, afterTok.inputTokens - beforeTok.inputTokens);
      const cacheReadTokens = Math.max(
        0,
        afterTok.cacheReadTokens - beforeTok.cacheReadTokens,
      );
      const uncachedInputTokens = Math.max(
        0,
        afterTok.uncachedInputTokens - beforeTok.uncachedInputTokens,
      );
      const outputTokens = Math.max(
        0,
        afterTok.outputTokens - beforeTok.outputTokens,
      );
      const assistantMessages = Math.max(
        0,
        statsAfter.assistantMessages - statsBefore.assistantMessages,
      );

      // Inter-episode lifecycle for persistent arms (before next episode)
      const hasNextEpisode = epIdx + 1 < totalEpisodes;
      let lessonsPromotedCount = 0;
      let compactedAfterEpisode = false;
      const compactionsBeforeEpisode = compactionsSoFar;

      if (hasNextEpisode && arm === "memrec_persistent") {
        // Promote execution-verified pending lessons into canonical .pi/memories/*.md cards
        if (params.curateWithAgent) {
          if (readPendingLessons(repoRoot).length > 0) {
            const beforeMdCount = countMarkdownMemories(repoRoot);
            params.twin?.setActiveEpisode({ spec, arm, mode: "curate" });
            try {
              await session.prompt("/memrec curate 5");
              await session.waitForIdle?.();
            } catch {
              // fail-open on curate
            }
            const afterMdCount = countMarkdownMemories(repoRoot);
            lessonsPromotedCount = Math.max(0, afterMdCount - beforeMdCount);
          }
        } else {
          const promoted = promoteVerifiedPendingLessons({
            repoRoot,
            alreadyPromotedIds,
          });
          lessonsPromotedCount = promoted.promotedCount;
        }
      }

      if (
        hasNextEpisode &&
        (arm === "persistent_compact_only" || arm === "memrec_persistent") &&
        (epIdx + 1) % params.compactEvery === 0
      ) {
        const compactRes = await compactSessionSafely({
          session,
          arm,
          twin: params.twin,
        });
        compactedAfterEpisode = compactRes.compacted;
        hookChatCallsDuringStaging = Math.max(
          hookChatCallsDuringStaging,
          compactRes.hookChatCalls,
        );
        if (compactRes.compacted) {
          compactionsSoFar += 1;
        }
      }

      // If memrec_persistent staged any new lesson during session_before_compact,
      // promote it before the next episode so it is immediately available.
      if (
        hasNextEpisode &&
        arm === "memrec_persistent" &&
        compactedAfterEpisode &&
        !params.curateWithAgent
      ) {
        const postCompactPromoted = promoteVerifiedPendingLessons({
          repoRoot,
          alreadyPromotedIds,
        });
        lessonsPromotedCount += postCompactPromoted.promotedCount;
      }

      if (!isPersistent) {
        await activeHandle.dispose();
      }

      const verifyReason = timedOut
        ? `timeout exceeded (>${params.timeoutSec}s)`
        : budgetExceeded
          ? `budget exceeded (>${params.maxToolCalls} tool calls)`
          : fatalError
            ? `error: ${fatalError}`
            : verified.reason;

      results.push({
        sequenceId: sequence.sequence_id,
        position: epIdx + 1,
        sequenceLength: totalEpisodes,
        split: epIdx + 1 <= earlyCutoff ? "early" : "late",
        instanceId: task.instance_id,
        repo: task.repo,
        baseSha: task.base_sha,
        arm,
        backend,
        passed,
        firstTryPass,
        verifyReason,
        steps: toolCallsSeen,
        verifyShellTurns,
        failedShellCalls,
        assistantMessages,
        inputTokens,
        cacheReadTokens,
        uncachedInputTokens,
        outputTokens,
        turn0Injected,
        jitInjected,
        memoryInjected,
        regroundingInjected,
        handoffInjected,
        staleWarningsServed,
        stagedLessonsCount,
        stagedEvidenceKinds,
        lessonsPromotedCount,
        hookChatCallsDuringStaging,
        compactionsBeforeEpisode,
        compactedAfterEpisode,
        wallClockMs,
        patchLinesChanged,
        isEmptyPatch,
        budgetExceeded,
        timedOut,
        ...(fatalError ? { error: fatalError } : {}),
      });
    }
  } finally {
    if (persistentHandle) {
      await persistentHandle.dispose();
    }
    for (const [key, val] of Object.entries(savedEnv)) {
      if (val === undefined) delete process.env[key];
      else process.env[key] = val;
    }
  }

  return results;
}

// ---------------------------------------------------------------------------
// Position-Indexed Summary Statistics & Markdown Formatting
// ---------------------------------------------------------------------------

function roundTo(val: number, digits = 4): number {
  const f = 10 ** digits;
  return Math.round(val * f) / f;
}

function meanOf(values: readonly number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((acc, v) => acc + v, 0) / values.length;
}

export function summarizeSequentialArm(
  arm: SequentialArmName,
  runs: readonly SequentialEpisodeResult[],
  independentBaseline?: SequentialArmSummary,
): SequentialArmSummary {
  const episodesTotal = runs.length;
  const episodesPassed = runs.filter((r) => r.passed).length;
  const passRate =
    episodesTotal > 0 ? roundTo(episodesPassed / episodesTotal, 4) : 0;

  const earlyRuns = runs.filter((r) => r.split === "early");
  const lateRuns = runs.filter((r) => r.split === "late");
  const earlyEpisodesTotal = earlyRuns.length;
  const earlyEpisodesPassed = earlyRuns.filter((r) => r.passed).length;
  const earlyPassRate =
    earlyEpisodesTotal > 0
      ? roundTo(earlyEpisodesPassed / earlyEpisodesTotal, 4)
      : 0;
  const lateEpisodesTotal = lateRuns.length;
  const lateEpisodesPassed = lateRuns.filter((r) => r.passed).length;
  const latePassRate =
    lateEpisodesTotal > 0
      ? roundTo(lateEpisodesPassed / lateEpisodesTotal, 4)
      : 0;

  const firstTryPassRate =
    episodesTotal > 0
      ? roundTo(runs.filter((r) => r.firstTryPass).length / episodesTotal, 4)
      : 0;
  const emptyPatchRate =
    episodesTotal > 0
      ? roundTo(runs.filter((r) => r.isEmptyPatch).length / episodesTotal, 4)
      : 0;
  const injectedEpisodes = runs.filter((r) => r.memoryInjected).length;
  const injectionRate =
    episodesTotal > 0 ? roundTo(injectedEpisodes / episodesTotal, 4) : 0;

  const meanOutputTokens = roundTo(meanOf(runs.map((r) => r.outputTokens)), 2);

  let sequentialDeltaPassRate: number | null = null;
  let outputTokenSavingsPct: number | null = null;
  if (arm === "independent_reset") {
    sequentialDeltaPassRate = 0;
    outputTokenSavingsPct = 0;
  } else if (independentBaseline) {
    sequentialDeltaPassRate = roundTo(
      passRate - independentBaseline.passRate,
      4,
    );
    outputTokenSavingsPct =
      independentBaseline.meanOutputTokens > 0
        ? roundTo(
            1 - meanOutputTokens / independentBaseline.meanOutputTokens,
            4,
          )
        : 0;
  }

  return {
    arm,
    sequencesTotal: new Set(runs.map((r) => r.sequenceId)).size,
    episodesTotal,
    episodesPassed,
    passRate,
    earlyEpisodesTotal,
    earlyEpisodesPassed,
    earlyPassRate,
    lateEpisodesTotal,
    lateEpisodesPassed,
    latePassRate,
    sequentialDeltaPassRate,
    outputTokenSavingsPct,
    firstTryPassRate,
    emptyPatchRate,
    meanVerifyShellTurns: roundTo(
      meanOf(runs.map((r) => r.verifyShellTurns)),
      2,
    ),
    meanFailedShellCalls: roundTo(
      meanOf(runs.map((r) => r.failedShellCalls)),
      2,
    ),
    medianSteps: roundTo(
      computePercentile(
        runs.map((r) => r.steps),
        50,
      ),
      2,
    ),
    meanInputTokens: roundTo(meanOf(runs.map((r) => r.inputTokens)), 2),
    meanUncachedInputTokens: roundTo(
      meanOf(runs.map((r) => r.uncachedInputTokens)),
      2,
    ),
    meanOutputTokens,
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
    injectedEpisodes,
    staleWarningsServed: runs.reduce((s, r) => s + r.staleWarningsServed, 0),
    lessonsPromotedCount: runs.reduce((s, r) => s + r.lessonsPromotedCount, 0),
    compactionsRun: runs.filter((r) => r.compactedAfterEpisode).length,
  };
}

export function formatSequentialMarkdownSummary(
  report: SequentialEvalReport,
): string {
  const fmtPct = (v: number): string => `${(v * 100).toFixed(1)}%`;
  const fmtSignedPct = (v: number | null): string =>
    v === null ? "n/a" : `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}%`;
  const fmtSignedPp = (v: number | null): string =>
    v === null ? "n/a" : `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)} pp`;

  const lines = [
    '## Sequential "No Reset" 4-Arm Lifecycle Summary',
    "",
    `Mode: \`${report.mode}\` | Suite: \`${report.suite}\` (\`${report.dataset}\`) | Model: \`${report.model}\` | Classifier: \`${report.classifier}\` | Sequences: \`${report.sequenceCount}\` | Episodes: \`${report.episodeCount}\` | CompactEvery: \`${report.compactEvery}\``,
    "",
    "| Arm | passRate (early / late) | seqDelta | outputSavings | firstTryPass | emptyPatch | meanVerifyShells | meanOutTokens | staleWarns | promoted |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
  ];

  for (const arm of report.activeArms) {
    const s = report.arms[arm];
    if (!s) continue;
    lines.push(
      `| \`${s.arm}\` | ${fmtPct(s.passRate)} (${fmtPct(s.earlyPassRate)} / ${fmtPct(s.latePassRate)}) | ${fmtSignedPp(s.sequentialDeltaPassRate)} | ${fmtSignedPct(s.outputTokenSavingsPct)} | ${fmtPct(s.firstTryPassRate)} | ${fmtPct(s.emptyPatchRate)} | ${s.meanVerifyShellTurns.toFixed(2)} | ${s.meanOutputTokens.toFixed(1)} | ${s.staleWarningsServed} | ${s.lessonsPromotedCount} |`,
    );
  }

  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// Main Orchestrator
// ---------------------------------------------------------------------------

export async function runSequentialEval(
  options: EvalSequentialCliOptions,
): Promise<SequentialEvalReport> {
  if (options.dryRun && options.model) {
    throw new Error("Cannot combine --dry-run with --model");
  }
  if (!options.dryRun && !options.model) {
    throw new Error("Specify either --dry-run or --model <provider/id>");
  }
  const useBuiltin = options.dryRun || options.suite === "builtin";
  if (!useBuiltin && !options.dataset) {
    throw new Error(
      "Specify --dataset <sequences.jsonl> or --suite builtin (or --dry-run)",
    );
  }

  const activeArms: SequentialArmName[] =
    options.arms !== undefined
      ? normalizeSequentialArms(options.arms)
      : [...SEQUENTIAL_ARM_ORDER];

  const userAgentDir = resolveUserPiAgentDir();
  const chatModel = options.dryRun
    ? { provider: "twin-chat", model: "twin-sequential-1" }
    : splitProviderModel(options.model!);
  const needsMemrec = activeArms.includes("memrec_persistent");
  const { spec: classifierModel, isRealClassifier: customClassifierProvided } =
    resolveLiveClassifierModelSpec({
      dryRun: options.dryRun,
      explicitClassifier: options.classifier,
      calibrationPath: options.calibration,
      userAgentDir,
      needsTargetedArm: needsMemrec,
    });
  if (options.calibration) {
    loadExplicitCalibration(options.calibration, null);
  }

  const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-sequential-"));
  const repoCacheDir = options.repoCacheDir
    ? path.resolve(options.repoCacheDir)
    : useBuiltin
      ? path.join(tempRoot, "repo-cache")
      : path.join(os.tmpdir(), "memrec-sequential-repo-cache");
  const twin = options.dryRun ? await startSequentialTwinServer() : null;

  const runs: SequentialEpisodeResult[] = [];
  let selectedSequenceCount = 0;
  let totalEpisodeCount = 0;

  try {
    type SequenceWorkItem = {
      sequence: SequentialTaskSequence;
      mirrorDir: string;
      episodeSpecsByInstanceId?: Map<string, BuiltinEpisodeSpec>;
    };
    let workItems: SequenceWorkItem[] = [];

    if (useBuiltin) {
      const built = buildBuiltinSequentialMirror({
        repoCacheDir,
        scratchDir: path.join(tempRoot, "_builtin_src"),
      });
      workItems.push({
        sequence: built.sequence,
        mirrorDir: built.mirrorDir,
        episodeSpecsByInstanceId: built.episodeSpecsByInstanceId,
      });
    } else {
      const loaded = loadSequentialDataset(options.dataset!);
      workItems = loaded.map((sequence) => ({
        sequence,
        mirrorDir: "",
      }));
    }

    if (options.filter) {
      const re = new RegExp(options.filter);
      workItems = workItems.filter(
        (w) =>
          re.test(w.sequence.sequence_id) ||
          re.test(w.sequence.repo) ||
          w.sequence.tasks.some((t) => re.test(t.instance_id)),
      );
    }
    if (options.limit !== undefined) {
      workItems = workItems.slice(0, options.limit);
    }
    if (options.maxEpisodes !== undefined) {
      workItems = workItems.map((w) => ({
        ...w,
        sequence: {
          ...w.sequence,
          tasks: w.sequence.tasks.slice(0, options.maxEpisodes),
        },
      }));
    }
    if (workItems.length === 0) {
      throw new Error(
        `No sequences matched filter${options.filter ? ` /${options.filter}/` : ""}`,
      );
    }
    selectedSequenceCount = workItems.length;
    totalEpisodeCount = workItems.reduce(
      (sum, w) => sum + w.sequence.tasks.length,
      0,
    );

    // Preflight model & classifier availability once before executing arms
    const preflightDir = path.join(tempRoot, "_preflight");
    fs.mkdirSync(preflightDir, { recursive: true });
    prepareModelsConfig({
      agentDir: preflightDir,
      dryRun: options.dryRun,
      twinBaseUrl: twin?.baseUrl,
      userAgentDir,
      classifierSpec: customClassifierProvided ? classifierModel : undefined,
      dryRunChatModelId: "twin-sequential-1",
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
      if (needsMemrec) {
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

    for (const item of workItems) {
      let mirrorDir = item.mirrorDir;
      if (!mirrorDir) {
        for (const task of item.sequence.tasks) {
          mirrorDir = ensureBareMirror({
            baseRepo: task.base_repo,
            baseSha: task.base_sha,
            repoCacheDir,
          });
        }
      }

      for (const arm of activeArms) {
        const armRuns = await runSequenceUnderArm({
          sequence: item.sequence,
          mirrorDir,
          episodeSpecsByInstanceId: item.episodeSpecsByInstanceId,
          arm,
          explicitBackend: options.backend,
          preservePreBaseHistory: options.preservePreBaseHistory,
          compactEvery: options.compactEvery,
          curateWithAgent: options.curateWithAgent,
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
        runs.push(...armRuns);
      }
    }
  } finally {
    await twin?.close();
    try {
      fs.rmSync(tempRoot, { recursive: true, force: true });
    } catch {
      // ignore transient Windows cleanup
    }
  }

  const arms: Partial<Record<SequentialArmName, SequentialArmSummary>> = {};
  let independentSummary: SequentialArmSummary | undefined;
  if (activeArms.includes("independent_reset")) {
    independentSummary = summarizeSequentialArm(
      "independent_reset",
      runs.filter((r) => r.arm === "independent_reset"),
    );
    arms.independent_reset = independentSummary;
  }
  for (const arm of activeArms) {
    if (arm === "independent_reset") continue;
    arms[arm] = summarizeSequentialArm(
      arm,
      runs.filter((r) => r.arm === arm),
      independentSummary,
    );
  }

  return {
    version: 1,
    mode: options.dryRun ? "dry-run" : "live",
    suite: useBuiltin ? "builtin" : "dataset",
    dataset: useBuiltin ? "builtin:acme/seq-ledger" : options.dataset!,
    backend: options.backend ?? (options.dryRun ? "local" : "auto"),
    model: `${chatModel.provider}/${chatModel.model}`,
    classifier: `${classifierModel.provider}/${classifierModel.model}`,
    activeArms,
    compactEvery: options.compactEvery,
    curateWithAgent: options.curateWithAgent,
    sequenceCount: selectedSequenceCount,
    episodeCount: totalEpisodeCount,
    maxToolCalls: options.maxToolCalls,
    timeoutSec: options.timeoutSec,
    arms,
    runs,
  };
}

// ---------------------------------------------------------------------------
// Direct CLI Entrypoint
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const opts = parseEvalSequentialArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(usageText());
    return;
  }
  if (!opts.dryRun && (!opts.model || (opts.suite !== "builtin" && !opts.dataset))) {
    console.error(usageText());
    process.exitCode = 1;
    return;
  }

  const report = await runSequentialEval(opts);
  const jsonText = JSON.stringify(report, null, 2);

  if (opts.jsonOut) {
    const absOut = path.resolve(opts.jsonOut);
    fs.mkdirSync(path.dirname(absOut), { recursive: true });
    fs.writeFileSync(absOut, `${jsonText}\n`, "utf8");
  }

  console.log(jsonText);
  if (!opts.jsonOnly) {
    console.log("");
    console.log(formatSequentialMarkdownSummary(report));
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
