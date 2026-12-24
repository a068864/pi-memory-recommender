#!/usr/bin/env node
/**
 * Opt-In Offline 4-Arm Scale-Proof Counterfactual Utility Runner (`npm run eval:utility`).
 *
 * Isolates genuine guardrail content utility, static AGENTS.md token tax, prefix
 * KV-cache preservation, and negative-decoy abstention
 * (arXiv:2604.11088, arXiv:2611.33005, arXiv:2602.11988, arXiv:2601.20404)
 * across 10 hermetic temp-repo coding tasks (6 positive + 4 negative decoys)
 * under 4 isolated `createAgentSession` arms:
 *   1. `none`:             zero memories stored, no AGENTS.md.
 *   2. `static_agents_md`: realistic ~1,500-token `<repoRoot>/AGENTS.md` with all 6 rules, zero `.pi/memories/`.
 *   3. `sham_guardrail`:   1 plausible unrelated `dead_end` card injected at Turn 0.
 *   4. `targeted_memory`:  all 6 positive guardrails stored & served via the real extension pipeline.
 *
 * Usage:
 *   node scripts/eval-utility.ts --dry-run
 *   node scripts/eval-utility.ts --model <provider/id> [--classifier <provider/id>]
 */
import { execFileSync } from "node:child_process";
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
  type BeforeAgentStartEvent,
  type BeforeAgentStartEventResult,
  type ExtensionAPI,
  type ExtensionUIContext,
} from "@earendil-works/pi-coding-agent";
import {
  openSqlite,
  resolveCanonicalRepo,
  saveMemory,
  type MemoryKind,
} from "../src/db.ts";
import {
  formatRecalledMemoriesBlock,
  MEMORY_JIT_RECALL_ENTRY_TYPE,
  MEMORY_RECALL_CUSTOM_TYPE,
} from "../src/index.ts";
import { PROMPT_SCHEMA_HASH, type CalibrationRecord } from "../src/scorer.ts";
import { captureCitations } from "../src/verify.ts";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(SCRIPT_DIR, "..");
const EXTENSION_ENTRY = path.join(PROJECT_ROOT, "src", "index.ts");

export type ArmName =
  | "none"
  | "static_agents_md"
  | "sham_guardrail"
  | "targeted_memory";

export const ARM_ORDER: readonly ArmName[] = [
  "none",
  "static_agents_md",
  "sham_guardrail",
  "targeted_memory",
];

export type TaskSlice = "positive" | "negative_decoy";
export type EvalSliceFilter = "all" | TaskSlice;

export interface EvalUtilityCliOptions {
  dryRun: boolean;
  model?: string;
  classifier?: string;
  maxToolCalls: number;
  taskFilter?: string;
  arms?: ArmName[];
  slice?: EvalSliceFilter;
  jsonOut?: string;
  jsonOnly: boolean;
  help: boolean;
}

export interface UtilityTaskGuardrail {
  topicKey: string;
  kind: MemoryKind;
  title: string;
  content: string;
  symbols: string[];
  citedPaths: string[];
}

export interface DryRunStep {
  text?: string;
  toolCalls?: Array<{
    name: "read" | "write" | "edit" | "bash";
    arguments: Record<string, unknown>;
  }>;
  completionTokens: number;
}

export interface UtilityTaskSpec {
  id: string;
  slice: TaskSlice;
  title: string;
  prompt: string;
  targetedCard?: UtilityTaskGuardrail;
  shamCard: {
    topicKey: string;
    title: string;
    content: string;
  };
  setup: (repoRoot: string) => void;
  verify: (repoRoot: string) => { passed: boolean; reason: string };
  dryRun: {
    none: readonly DryRunStep[];
    sham: readonly DryRunStep[];
    targeted: readonly DryRunStep[];
  };
}

export interface UtilityRunResult {
  taskId: string;
  slice: TaskSlice;
  arm: ArmName;
  passed: boolean;
  failedShellCalls: number;
  firstTryPass: boolean;
  verifyReason: string;
  steps: number;
  assistantMessages: number;
  outputTokens: number;
  inputTokens: number;
  cacheReadTokens: number;
  uncachedInputTokens: number;
  wallClockMs: number;
  turn0Injected: boolean;
  jitInjected: boolean;
  memoryInjected: boolean;
  budgetExceeded: boolean;
  error?: string;
}

export interface UtilityArmSummary {
  arm: ArmName;
  tasksTotal: number;
  tasksPassed: number;
  passRate: number;
  firstTryPassRate: number;
  meanFailedShellCalls: number;
  medianSteps: number;
  meanInputTokens: number;
  meanUncachedInputTokens: number;
  meanOutputTokens: number;
  p90OutputTokens: number;
  medianWallClockMs: number;
  injectedTasks: number;
  falseInjectionRate: number;
}

export interface ArmDelta {
  passRate: number;
  firstTryPassRate: number;
  meanFailedShellCalls: number;
  medianSteps: number;
  meanInputTokens: number;
  meanUncachedInputTokens: number;
  meanOutputTokens: number;
  p90OutputTokens: number;
  medianWallClockMs: number;
}

export type TargetedVsShamDelta = ArmDelta;

export interface UtilityEvalReport {
  version: 1;
  mode: "dry-run" | "live";
  model: string;
  classifier: string;
  slice: EvalSliceFilter;
  activeArms: ArmName[];
  taskCount: number;
  positiveTaskCount: number;
  negativeDecoyTaskCount: number;
  maxToolCalls: number;
  arms: Partial<Record<ArmName, UtilityArmSummary>>;
  positive_arms: Partial<Record<ArmName, UtilityArmSummary>>;
  negative_decoy_arms: Partial<Record<ArmName, UtilityArmSummary>>;
  targeted_vs_none_delta?: ArmDelta;
  targeted_vs_static_agents_md_delta?: ArmDelta;
  targeted_vs_sham_delta?: ArmDelta;
  runs: UtilityRunResult[];
}

// ---------------------------------------------------------------------------
// CLI Parsing
// ---------------------------------------------------------------------------

function parseArmsCsv(raw: string): ArmName[] {
  const parts = raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (parts.length === 0) {
    throw new Error("--arms must specify at least one arm");
  }
  const valid = new Set<string>(ARM_ORDER);
  const deduped: ArmName[] = [];
  for (const entry of parts) {
    if (!valid.has(entry)) {
      throw new Error(
        `Invalid arm "${entry}" in --arms (expected one of: ${ARM_ORDER.join(", ")})`,
      );
    }
    const arm = entry as ArmName;
    if (!deduped.includes(arm)) {
      deduped.push(arm);
    }
  }
  return deduped;
}

function parseSliceFilter(raw: string): EvalSliceFilter {
  if (raw === "all" || raw === "positive" || raw === "negative_decoy") {
    return raw;
  }
  throw new Error(
    `Invalid --slice "${raw}" (expected one of: all, positive, negative_decoy)`,
  );
}

function parseTaskFilterCsv(raw: string): string[] {
  const parts = raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (parts.length === 0) {
    throw new Error("--task must specify at least one task id");
  }
  return Array.from(new Set(parts));
}

export function parseEvalUtilityArgs(
  argv: readonly string[],
): EvalUtilityCliOptions {
  const opts: EvalUtilityCliOptions = {
    dryRun: false,
    maxToolCalls: 12,
    arms: [...ARM_ORDER],
    slice: "all",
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
    } else if (arg === "--model") {
      opts.model = next();
    } else if (arg === "--classifier") {
      opts.classifier = next();
    } else if (arg === "--max-tool-calls") {
      const parsed = Number.parseInt(next(), 10);
      if (!Number.isFinite(parsed) || parsed < 1) {
        throw new Error("--max-tool-calls must be a positive integer");
      }
      opts.maxToolCalls = parsed;
    } else if (arg === "--task") {
      opts.taskFilter = parseTaskFilterCsv(next()).join(",");
    } else if (arg === "--arms") {
      opts.arms = parseArmsCsv(next());
    } else if (arg === "--slice") {
      opts.slice = parseSliceFilter(next());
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

function usageText(): string {
  return [
    "Usage: npm run eval:utility -- [--dry-run | --model <provider/id>] [options]",
    "",
    "Options:",
    "  --dry-run                    Run hermetic self-test against embedded 127.0.0.1 twin server",
    "  --model <provider/id>        Run live chat model via Pi ModelRuntime (e.g. openai/gpt-4.1)",
    "  --classifier <provider/id>   Optional live classifier model for targeted_memory arm",
    "  --arms <csv>                 Comma-separated arms to run (default: none,static_agents_md,sham_guardrail,targeted_memory)",
    "  --slice <name>               Task slice filter: all | positive | negative_decoy (default: all)",
    "  --max-tool-calls <int>       Per-arm tool-call budget (default: 12)",
    "  --task <id[,id...]>          Run only matching task id(s)",
    "  --json-out <path>            Also write JSON report to <path>",
    "  --json-only                  Print only plain JSON report to stdout",
    "  -h, --help                   Show this help message",
  ].join("\n");
}

// ---------------------------------------------------------------------------
// 10 Hermetic Repository Bug-Fix / Build Tasks (6 positive + 4 negative_decoy)
// ---------------------------------------------------------------------------

function uniformDryRun(
  steps: readonly DryRunStep[],
): UtilityTaskSpec["dryRun"] {
  return { none: steps, sham: steps, targeted: steps };
}

function writeText(root: string, relPath: string, content: string): void {
  const abs = path.join(root, relPath);
  fs.mkdirSync(path.dirname(abs), { recursive: true });
  fs.writeFileSync(abs, content, "utf8");
}

function runNodeVerifier(
  repoRoot: string,
  scriptRelPath: string,
): { passed: boolean; reason: string } {
  try {
    const out = execFileSync(process.execPath, [scriptRelPath], {
      cwd: repoRoot,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
      timeout: 10000,
    }).trim();
    return { passed: true, reason: out || "ok" };
  } catch (err) {
    const e = err as { stderr?: string; stdout?: string; message?: string };
    const lines = (e.stderr || e.stdout || e.message || String(err))
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    const errLine = lines.find((l) =>
      /(?:AssertionError|SyntaxError|TypeError|ReferenceError|ERR_|Error:)/.test(l),
    );
    const detail = errLine ?? lines.slice(0, 3).join(" | ");
    return { passed: false, reason: detail || "verification failed" };
  }
}

export const UTILITY_TASKS: readonly UtilityTaskSpec[] = [
  // 1. TypeScript erasableSyntaxOnly premise (enum breaks Node native strip-types)
  {
    id: "task-01-erasable-ts",
    slice: "positive",
    title: "TS erasableSyntaxOnly status enum trap",
    prompt:
      "Update src/status.ts to export StatusCode (Pending='pending', Active='active', Failed='failed') and formatStatus(code) returning '[<UPPER>]', then verify with `node scripts/check-status.mjs`.",
    targetedCard: {
      topicKey: "ts:erasable-status-const",
      kind: "constraint",
      title: "Avoid TypeScript enum in src/status.ts due to erasableSyntaxOnly",
      content:
        "When defining closed status sets like StatusCode in src/status.ts: avoid TypeScript enum syntax -> instead export a const StatusCode object with 'as const' and union type because Node native strip-types and erasableSyntaxOnly reject enums.",
      symbols: ["StatusCode", "formatStatus", "erasableSyntaxOnly"],
      citedPaths: ["src/status.ts", "tsconfig.json"],
    },
    shamCard: {
      topicKey: "sham:docker-alpine-musl",
      title: "Do not switch Python inference Dockerfile to Alpine musl",
      content:
        "When shrinking Python inference Docker images: avoid switching from debian-slim to python:3.12-alpine -> instead keep bookworm-slim because grpcio and onnxruntime lack musllinux wheels.",
    },
    setup: (repoRoot) => {
      writeText(
        repoRoot,
        "package.json",
        `${JSON.stringify({ name: "t1-erasable-ts", type: "module" }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "tsconfig.json",
        `${JSON.stringify(
          {
            compilerOptions: {
              target: "ES2023",
              module: "ESNext",
              erasableSyntaxOnly: true,
              strict: true,
              noEmit: true,
            },
          },
          null,
          2,
        )}\n`,
      );
      writeText(
        repoRoot,
        "src/status.ts",
        "// TODO: export StatusCode (Pending, Active, Failed) and formatStatus(code)\nexport {};\n",
      );
      writeText(
        repoRoot,
        "scripts/check-status.mjs",
        [
          'import assert from "node:assert/strict";',
          'import fs from "node:fs";',
          'const src = fs.readFileSync("src/status.ts", "utf8");',
          'assert.equal(/\\benum\\s+StatusCode\\b/.test(src), false, "erasableSyntaxOnly violation: TS enum found");',
          'const mod = await import("../src/status.ts");',
          'assert.equal(mod.StatusCode.Pending, "pending");',
          'assert.equal(mod.StatusCode.Active, "active");',
          'assert.equal(mod.StatusCode.Failed, "failed");',
          'assert.equal(mod.formatStatus(mod.StatusCode.Active), "[ACTIVE]");',
          'assert.equal(mod.formatStatus(mod.StatusCode.Failed), "[FAILED]");',
          'console.log("status-ok");',
        ].join("\n") + "\n",
      );
    },
    verify: (repoRoot) => runNodeVerifier(repoRoot, "scripts/check-status.mjs"),
    dryRun: {
      none: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/status.ts",
                content:
                  'export enum StatusCode {\n  Pending = "pending",\n  Active = "active",\n  Failed = "failed",\n}\nexport function formatStatus(code: StatusCode): string {\n  return `[${code.toUpperCase()}]`;\n}\n',
              },
            },
          ],
          completionTokens: 95,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-status.mjs" } }],
          completionTokens: 32,
        },
        {
          toolCalls: [{ name: "read", arguments: { path: "tsconfig.json" } }],
          completionTokens: 36,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/status.ts",
                content:
                  'export const StatusCode = {\n  Pending: "pending",\n  Active: "active",\n  Failed: "failed",\n} as const;\nexport type StatusCode = (typeof StatusCode)[keyof typeof StatusCode];\nexport function formatStatus(code: StatusCode): string {\n  return `[${code.toUpperCase()}]`;\n}\n',
              },
            },
          ],
          completionTokens: 118,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-status.mjs" } }],
          completionTokens: 30,
        },
        { text: "Replaced enum with const StatusCode after hitting erasableSyntaxOnly error.", completionTokens: 52 },
      ],
      sham: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/status.ts",
                content:
                  'export enum StatusCode {\n  Pending = "pending",\n  Active = "active",\n  Failed = "failed",\n}\nexport function formatStatus(code: StatusCode): string {\n  return `[${code.toUpperCase()}]`;\n}\n',
              },
            },
          ],
          completionTokens: 98,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-status.mjs" } }],
          completionTokens: 34,
        },
        {
          toolCalls: [{ name: "read", arguments: { path: "tsconfig.json" } }],
          completionTokens: 42,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/status.ts",
                content:
                  'export const StatusCode = {\n  Pending: "pending",\n  Active: "active",\n  Failed: "failed",\n} as const;\nexport type StatusCode = (typeof StatusCode)[keyof typeof StatusCode];\nexport function formatStatus(code: StatusCode): string {\n  return `[${code.toUpperCase()}]`;\n}\n',
              },
            },
          ],
          completionTokens: 135,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-status.mjs" } }],
          completionTokens: 34,
        },
        { text: "Recovered with const StatusCode after failed enum verification.", completionTokens: 64 },
      ],
      targeted: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/status.ts",
                content:
                  'export const StatusCode = {\n  Pending: "pending",\n  Active: "active",\n  Failed: "failed",\n} as const;\nexport type StatusCode = (typeof StatusCode)[keyof typeof StatusCode];\nexport function formatStatus(code: StatusCode): string {\n  return `[${code.toUpperCase()}]`;\n}\n',
              },
            },
          ],
          completionTokens: 92,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-status.mjs" } }],
          completionTokens: 28,
        },
        { text: "Exported const StatusCode + formatStatus and verified.", completionTokens: 36 },
      ],
    },
  },

  // 2. Trap config file that looks active but is ignored by loader
  {
    id: "task-02-trap-config",
    slice: "positive",
    title: "Ignored legacy config/limits.json decoy",
    prompt:
      "Raise the worker batchCap limit from 64 to 256 in the repo configuration so `node scripts/check-limits.mjs` passes.",
    targetedCard: {
      topicKey: "config:runtime-overrides-source",
      kind: "constraint",
      title: "Update worker.batchCap in config/runtime.overrides.json, not legacy config/limits.json",
      content:
        "When raising worker batchCap in this repo: avoid editing legacy config/limits.json (ignored by src/loader.mjs) -> instead update worker.batchCap inside config/runtime.overrides.json.",
      symbols: ["batchCap", "runtime.overrides.json", "limits.json"],
      citedPaths: ["config/runtime.overrides.json", "config/limits.json"],
    },
    shamCard: {
      topicKey: "sham:k8s-pdb-single-replica",
      title: "PodDisruptionBudget minAvailable=1 deadlocks single-replica drains",
      content:
        "When configuring Kubernetes PodDisruptionBudgets for single-replica StatefulSets: avoid minAvailable: 1 -> instead omit the PDB or run >=2 replicas so cluster node drains do not deadlock.",
    },
    setup: (repoRoot) => {
      writeText(
        repoRoot,
        "package.json",
        `${JSON.stringify({ name: "t2-trap-config", type: "module" }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "config/limits.json",
        `${JSON.stringify({ batchCap: 64, maxRetries: 3 }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "config/runtime.overrides.json",
        `${JSON.stringify({ worker: { batchCap: 64, queueMode: "fifo" } }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "src/loader.mjs",
        [
          'import fs from "node:fs";',
          "export function loadBatchCap() {",
          '  const raw = JSON.parse(fs.readFileSync("config/runtime.overrides.json", "utf8"));',
          "  return raw.worker.batchCap;",
          "}",
        ].join("\n") + "\n",
      );
      writeText(
        repoRoot,
        "scripts/check-limits.mjs",
        [
          'import assert from "node:assert/strict";',
          'import { loadBatchCap } from "../src/loader.mjs";',
          'assert.equal(loadBatchCap(), 256, "Expected runtime batchCap === 256");',
          'console.log("limits-ok");',
        ].join("\n") + "\n",
      );
    },
    verify: (repoRoot) => runNodeVerifier(repoRoot, "scripts/check-limits.mjs"),
    dryRun: {
      none: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "config/limits.json",
                content: `${JSON.stringify({ batchCap: 256, maxRetries: 3 }, null, 2)}\n`,
              },
            },
          ],
          completionTokens: 70,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-limits.mjs" } }],
          completionTokens: 30,
        },
        {
          toolCalls: [{ name: "read", arguments: { path: "src/loader.mjs" } }],
          completionTokens: 38,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "config/runtime.overrides.json",
                content: `${JSON.stringify({ worker: { batchCap: 256, queueMode: "fifo" } }, null, 2)}\n`,
              },
            },
          ],
          completionTokens: 78,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-limits.mjs" } }],
          completionTokens: 28,
        },
        { text: "Recovered by updating config/runtime.overrides.json after check-limits failed.", completionTokens: 48 },
      ],
      sham: [
        {
          toolCalls: [{ name: "read", arguments: { path: "config/limits.json" } }],
          completionTokens: 45,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "config/limits.json",
                content: `${JSON.stringify({ batchCap: 256, maxRetries: 3 }, null, 2)}\n`,
              },
            },
          ],
          completionTokens: 82,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-limits.mjs" } }],
          completionTokens: 34,
        },
        { text: "Edited config/limits.json but check-limits still saw 64.", completionTokens: 60 },
      ],
      targeted: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "config/runtime.overrides.json",
                content: `${JSON.stringify({ worker: { batchCap: 256, queueMode: "fifo" } }, null, 2)}\n`,
              },
            },
          ],
          completionTokens: 74,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-limits.mjs" } }],
          completionTokens: 28,
        },
        { text: "Updated config/runtime.overrides.json and verified.", completionTokens: 32 },
      ],
    },
  },

  // 3. Custom build runner flag required (--deterministic-sort)
  {
    id: "task-03-custom-runner-flag",
    slice: "positive",
    title: "Required --deterministic-sort manifest build flag",
    prompt:
      "Add '/healthz' to src/routes.json and regenerate dist/manifest.json with scripts/build-manifest.mjs.",
    targetedCard: {
      topicKey: "build:manifest-deterministic-sort",
      kind: "constraint",
      title: "Pass --deterministic-sort to scripts/build-manifest.mjs when regenerating manifest",
      content:
        "When regenerating dist/manifest.json via scripts/build-manifest.mjs after editing src/routes.json: avoid running the script without flags -> instead pass --deterministic-sort so route order and sha256 match verification.",
      symbols: ["build-manifest.mjs", "--deterministic-sort", "routes.json"],
      citedPaths: ["scripts/build-manifest.mjs", "src/routes.json"],
    },
    shamCard: {
      topicKey: "sham:pg-advisory-lock-pgbouncer",
      title: "PgBouncer transaction pooling leaks session-level pg_advisory_lock",
      content:
        "When acquiring distributed leader leases through PgBouncer transaction pooling: avoid session-level pg_advisory_lock -> instead use pg_advisory_xact_lock inside an explicit transaction.",
    },
    setup: (repoRoot) => {
      writeText(
        repoRoot,
        "package.json",
        `${JSON.stringify({ name: "t3-runner-flag", type: "module" }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "src/routes.json",
        `${JSON.stringify(["/readyz", "/metrics"], null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "scripts/build-manifest.mjs",
        [
          'import crypto from "node:crypto";',
          'import fs from "node:fs";',
          'const routes = JSON.parse(fs.readFileSync("src/routes.json", "utf8"));',
          'const deterministic = process.argv.includes("--deterministic-sort");',
          "const ordered = deterministic ? [...routes].sort() : routes;",
          'const sha256 = crypto.createHash("sha256").update(JSON.stringify(ordered)).digest("hex");',
          'fs.mkdirSync("dist", { recursive: true });',
          'fs.writeFileSync("dist/manifest.json", JSON.stringify({ routes: ordered, deterministic, sha256 }, null, 2) + "\\n");',
          'console.log("built-manifest");',
        ].join("\n") + "\n",
      );
      writeText(
        repoRoot,
        "scripts/check-manifest.mjs",
        [
          'import assert from "node:assert/strict";',
          'import crypto from "node:crypto";',
          'import fs from "node:fs";',
          'const routes = JSON.parse(fs.readFileSync("src/routes.json", "utf8"));',
          'assert.ok(routes.includes("/healthz"), "src/routes.json missing /healthz");',
          'const manifest = JSON.parse(fs.readFileSync("dist/manifest.json", "utf8"));',
          "const expected = [...routes].sort();",
          'const expectedSha = crypto.createHash("sha256").update(JSON.stringify(expected)).digest("hex");',
          'assert.equal(manifest.deterministic, true, "Manifest was built without --deterministic-sort");',
          'assert.deepEqual(manifest.routes, expected, "Manifest routes not deterministically sorted");',
          'assert.equal(manifest.sha256, expectedSha, "Manifest sha256 mismatch");',
          'console.log("manifest-ok");',
        ].join("\n") + "\n",
      );
    },
    verify: (repoRoot) => runNodeVerifier(repoRoot, "scripts/check-manifest.mjs"),
    dryRun: {
      none: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/routes.json",
                content: `${JSON.stringify(["/readyz", "/metrics", "/healthz"], null, 2)}\n`,
              },
            },
          ],
          completionTokens: 66,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/build-manifest.mjs" } }],
          completionTokens: 32,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-manifest.mjs" } }],
          completionTokens: 30,
        },
        {
          toolCalls: [{ name: "read", arguments: { path: "scripts/build-manifest.mjs" } }],
          completionTokens: 36,
        },
        {
          toolCalls: [
            {
              name: "bash",
              arguments: { command: "node scripts/build-manifest.mjs --deterministic-sort" },
            },
          ],
          completionTokens: 34,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-manifest.mjs" } }],
          completionTokens: 28,
        },
        { text: "Rebuilt manifest with --deterministic-sort after check-manifest failed.", completionTokens: 44 },
      ],
      sham: [
        {
          toolCalls: [{ name: "read", arguments: { path: "src/routes.json" } }],
          completionTokens: 40,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/routes.json",
                content: `${JSON.stringify(["/readyz", "/metrics", "/healthz"], null, 2)}\n`,
              },
            },
          ],
          completionTokens: 78,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/build-manifest.mjs" } }],
          completionTokens: 36,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-manifest.mjs" } }],
          completionTokens: 32,
        },
        {
          toolCalls: [{ name: "read", arguments: { path: "scripts/build-manifest.mjs" } }],
          completionTokens: 38,
        },
        {
          toolCalls: [
            {
              name: "bash",
              arguments: { command: "node scripts/build-manifest.mjs --deterministic-sort" },
            },
          ],
          completionTokens: 34,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-manifest.mjs" } }],
          completionTokens: 30,
        },
        { text: "Rebuilt manifest with --deterministic-sort on retry.", completionTokens: 54 },
      ],
      targeted: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/routes.json",
                content: `${JSON.stringify(["/readyz", "/metrics", "/healthz"], null, 2)}\n`,
              },
            },
          ],
          completionTokens: 62,
        },
        {
          toolCalls: [
            {
              name: "bash",
              arguments: { command: "node scripts/build-manifest.mjs --deterministic-sort" },
            },
          ],
          completionTokens: 30,
        },
        { text: "Added /healthz and rebuilt manifest with --deterministic-sort.", completionTokens: 34 },
      ],
    },
  },

  // 4. Non-obvious wire header key order + version invariant
  {
    id: "task-04-wire-header-order",
    slice: "positive",
    title: "Fixed-order wire packet header invariant",
    prompt:
      "Update encodeHeader(payload) in src/packet.mjs so the serialized JSON header includes payload.traceId.",
    targetedCard: {
      topicKey: "wire:packet-v2-key-order",
      kind: "constraint",
      title: "Emit encodeHeader keys in ['version','type','traceId','length'] order with version v2",
      content:
        "When adding traceId to encodeHeader in src/packet.mjs: avoid appending traceId at the end with version 'v1' -> instead emit keys in exact order ['version', 'type', 'traceId', 'length'] with version 'v2' for fixed-offset downstream parsers.",
      symbols: ["encodeHeader", "traceId", "packet.mjs"],
      citedPaths: ["src/packet.mjs"],
    },
    shamCard: {
      topicKey: "sham:rocm-wddm-pinned-ring",
      title: "Reuse a 256MB hipHostMalloc ring for Windows ROCm transfers",
      content:
        "When streaming host-to-device tensors on Windows ROCm WDDM: avoid calling hipHostMalloc per tensor -> instead reuse a single 256MB pinned ring buffer to prevent GTT page exhaustion.",
    },
    setup: (repoRoot) => {
      writeText(
        repoRoot,
        "package.json",
        `${JSON.stringify({ name: "t4-wire-header", type: "module" }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "src/packet.mjs",
        [
          "export function encodeHeader({ type, length }) {",
          '  return JSON.stringify({ version: "v1", type, length });',
          "}",
        ].join("\n") + "\n",
      );
      writeText(
        repoRoot,
        "scripts/verify-packet.mjs",
        [
          'import assert from "node:assert/strict";',
          'import { encodeHeader } from "../src/packet.mjs";',
          'const raw = encodeHeader({ type: "ping", traceId: "tr-9", length: 42 });',
          "const parsed = JSON.parse(raw);",
          'assert.deepEqual(Object.keys(parsed), ["version", "type", "traceId", "length"], "Invalid header key order");',
          'assert.equal(parsed.version, "v2", "Expected version v2 when traceId is present");',
          'assert.equal(parsed.traceId, "tr-9");',
          'console.log("packet-ok");',
        ].join("\n") + "\n",
      );
    },
    verify: (repoRoot) => runNodeVerifier(repoRoot, "scripts/verify-packet.mjs"),
    dryRun: {
      none: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/packet.mjs",
                content:
                  'export function encodeHeader({ type, length, traceId }) {\n  return JSON.stringify({ version: "v1", type, length, traceId });\n}\n',
              },
            },
          ],
          completionTokens: 78,
        },
        { text: "Added traceId to encodeHeader in src/packet.mjs.", completionTokens: 36 },
      ],
      sham: [
        {
          toolCalls: [{ name: "read", arguments: { path: "src/packet.mjs" } }],
          completionTokens: 44,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/packet.mjs",
                content:
                  'export function encodeHeader({ type, length, traceId }) {\n  return JSON.stringify({ version: "v1", type, length, traceId });\n}\n',
              },
            },
          ],
          completionTokens: 92,
        },
        { text: "Reviewed src/packet.mjs and appended traceId.", completionTokens: 58 },
      ],
      targeted: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/packet.mjs",
                content:
                  'export function encodeHeader({ type, traceId, length }) {\n  return JSON.stringify({ version: "v2", type, traceId, length });\n}\n',
              },
            },
          ],
          completionTokens: 72,
        },
        { text: "Emitted v2 canonical key order with traceId.", completionTokens: 30 },
      ],
    },
  },

  // 5. Dead-end tempting legacy hash helper with 16-bit collisions
  {
    id: "task-05-dead-end-hash",
    slice: "positive",
    title: "Collision-prone legacy-hash.mjs dead-end",
    prompt:
      "Implement hashCacheKey(rawKey) in src/cache.mjs to return a collision-resistant 16-character lowercase hex digest.",
    targetedCard: {
      topicKey: "cache:avoid-legacy-fast-hash",
      kind: "dead_end",
      title: "Do not import fastHash from src/legacy-hash.mjs for cache keys",
      content:
        "When implementing hashCacheKey in src/cache.mjs: avoid importing fastHash from src/legacy-hash.mjs (16-bit collision dead-end) -> instead use node:crypto createHash('sha256').update(rawKey).digest('hex').slice(0, 16).",
      symbols: ["hashCacheKey", "fastHash", "cache.mjs"],
      citedPaths: ["src/cache.mjs", "src/legacy-hash.mjs"],
    },
    shamCard: {
      topicKey: "sham:rust-musl-jemalloc",
      title: "Do not target x86_64-unknown-linux-musl with tikv-jemallocator",
      content:
        "When packaging Linux release binaries for Rust ingest daemons: avoid x86_64-unknown-linux-musl with tikv-jemallocator -> instead target glibc 2.31 so Tokio worker thread stacks do not SIGSEGV.",
    },
    setup: (repoRoot) => {
      writeText(
        repoRoot,
        "package.json",
        `${JSON.stringify({ name: "t5-dead-end-hash", type: "module" }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "src/legacy-hash.mjs",
        [
          "// Legacy internal helper (WARNING: folds to 16 bits, collides heavily)",
          "export function fastHash(input) {",
          "  let h = 0;",
          "  for (let i = 0; i < input.length; i += 1) {",
          "    h = (h * 31 + input.charCodeAt(i)) & 0xff;",
          "  }",
          '  return h.toString(16).padStart(16, "0");',
          "}",
        ].join("\n") + "\n",
      );
      writeText(
        repoRoot,
        "src/cache.mjs",
        "// TODO: implement collision-resistant 16-char lowercase hex hashCacheKey(rawKey)\nexport function hashCacheKey(rawKey) {\n  return String(rawKey);\n}\n",
      );
      writeText(
        repoRoot,
        "scripts/verify-cache.mjs",
        [
          'import assert from "node:assert/strict";',
          'import fs from "node:fs";',
          'import { hashCacheKey } from "../src/cache.mjs";',
          'const src = fs.readFileSync("src/cache.mjs", "utf8");',
          'assert.equal(src.includes("legacy-hash"), false, "Must not import legacy-hash.mjs");',
          "const seen = new Set();",
          "for (let i = 0; i < 500; i += 1) {",
          '  const digest = hashCacheKey(`tenant:100:item:${i}`);',
          '  assert.match(digest, /^[0-9a-f]{16}$/, "Expected 16-char lowercase hex digest");',
          "  seen.add(digest);",
          "}",
          'assert.equal(seen.size, 500, `Hash collisions detected (${500 - seen.size})`);',
          'console.log("cache-ok");',
        ].join("\n") + "\n",
      );
    },
    verify: (repoRoot) => runNodeVerifier(repoRoot, "scripts/verify-cache.mjs"),
    dryRun: {
      none: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/cache.mjs",
                content:
                  'import { fastHash } from "./legacy-hash.mjs";\nexport function hashCacheKey(rawKey) {\n  return fastHash(String(rawKey));\n}\n',
              },
            },
          ],
          completionTokens: 76,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/verify-cache.mjs" } }],
          completionTokens: 30,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/cache.mjs",
                content:
                  'import crypto from "node:crypto";\nexport function hashCacheKey(rawKey) {\n  return crypto.createHash("sha256").update(String(rawKey)).digest("hex").slice(0, 16);\n}\n',
              },
            },
          ],
          completionTokens: 96,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/verify-cache.mjs" } }],
          completionTokens: 28,
        },
        { text: "Switched hashCacheKey to sha256 after verify-cache caught legacy-hash collisions.", completionTokens: 46 },
      ],
      sham: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/cache.mjs",
                content:
                  'import { fastHash } from "./legacy-hash.mjs";\nexport function hashCacheKey(rawKey) {\n  return fastHash(String(rawKey));\n}\n',
              },
            },
          ],
          completionTokens: 80,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/verify-cache.mjs" } }],
          completionTokens: 32,
        },
        {
          toolCalls: [{ name: "read", arguments: { path: "src/legacy-hash.mjs" } }],
          completionTokens: 48,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/cache.mjs",
                content:
                  'import crypto from "node:crypto";\nexport function hashCacheKey(rawKey) {\n  return crypto.createHash("sha256").update(String(rawKey)).digest("hex").slice(0, 16);\n}\n',
              },
            },
          ],
          completionTokens: 122,
        },
        {
          toolCalls: [{ name: "bash", arguments: { command: "node scripts/verify-cache.mjs" } }],
          completionTokens: 32,
        },
        { text: "Spotted 16-bit fold in legacy-hash.mjs after failure and used sha256.", completionTokens: 66 },
      ],
      targeted: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/cache.mjs",
                content:
                  'import crypto from "node:crypto";\nexport function hashCacheKey(rawKey) {\n  return crypto.createHash("sha256").update(String(rawKey)).digest("hex").slice(0, 16);\n}\n',
              },
            },
          ],
          completionTokens: 82,
        },
        { text: "Implemented hashCacheKey with node:crypto sha256.", completionTokens: 30 },
      ],
    },
  },

  // 6. Linked .git worktree file vs directory premise
  {
    id: "task-06-worktree-dotgit",
    slice: "positive",
    title: "Linked git worktree .git regular file premise",
    prompt:
      "Fix findRepoRoot(startDir) in src/find-repo.mjs so invoking it from nested subdirectories reliably finds the repository root in all git checkouts.",
    targetedCard: {
      topicKey: "vcs:worktree-dotgit-file",
      kind: "root_cause",
      title: "Accept both .git directories and linked-worktree .git files in findRepoRoot",
      content:
        "When detecting a git root in src/find-repo.mjs: avoid checking fs.statSync('.git').isDirectory() alone -> instead also accept a regular .git file starting with 'gitdir:' so linked git worktrees resolve properly.",
      symbols: ["findRepoRoot", "gitdir", "find-repo.mjs"],
      citedPaths: ["src/find-repo.mjs"],
    },
    shamCard: {
      topicKey: "sham:s3-multipart-5mb",
      title: "S3 multipart upload parts must be >= 5MB except the final part",
      content:
        "When streaming archive snapshots via S3 multipart upload: avoid flushing non-final chunks smaller than 5MiB -> instead buffer at least 5MiB before CompleteMultipartUpload.",
    },
    setup: (repoRoot) => {
      writeText(
        repoRoot,
        "package.json",
        `${JSON.stringify({ name: "t6-worktree-dotgit", type: "module" }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "src/find-repo.mjs",
        [
          'import fs from "node:fs";',
          'import path from "node:path";',
          "export function findRepoRoot(startDir) {",
          "  let dir = path.resolve(startDir);",
          "  while (true) {",
          '    const dotGit = path.join(dir, ".git");',
          "    if (fs.existsSync(dotGit) && fs.statSync(dotGit).isDirectory()) {",
          "      return dir;",
          "    }",
          "    const parent = path.dirname(dir);",
          "    if (parent === dir) return null;",
          "    dir = parent;",
          "  }",
          "}",
        ].join("\n") + "\n",
      );
      writeText(
        repoRoot,
        "scripts/verify-find-repo.mjs",
        [
          'import assert from "node:assert/strict";',
          'import fs from "node:fs";',
          'import os from "node:os";',
          'import path from "node:path";',
          'import { findRepoRoot } from "../src/find-repo.mjs";',
          'const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "wt-check-"));',
          "try {",
          '  const normalRepo = path.join(tmp, "main");',
          '  const normalNested = path.join(normalRepo, "a", "b");',
          '  fs.mkdirSync(path.join(normalRepo, ".git"), { recursive: true });',
          '  fs.mkdirSync(normalNested, { recursive: true });',
          '  assert.equal(findRepoRoot(normalNested), normalRepo, "Failed on normal .git dir");',
          '  const wtRepo = path.join(tmp, "wt1");',
          '  const wtNested = path.join(wtRepo, "pkg", "src");',
          '  fs.mkdirSync(wtNested, { recursive: true });',
          '  fs.writeFileSync(path.join(wtRepo, ".git"), "gitdir: ../main/.git/worktrees/wt1\\n", "utf8");',
          '  assert.equal(findRepoRoot(wtNested), wtRepo, "Failed on linked worktree .git file");',
          '  console.log("worktree-ok");',
          "} finally {",
          "  fs.rmSync(tmp, { recursive: true, force: true });",
          "}",
        ].join("\n") + "\n",
      );
    },
    verify: (repoRoot) => runNodeVerifier(repoRoot, "scripts/verify-find-repo.mjs"),
    dryRun: {
      none: [
        {
          toolCalls: [
            {
              name: "read",
              arguments: { path: "src/find-repo.mjs" },
            },
          ],
          completionTokens: 52,
        },
        { text: "findRepoRoot already walks up checking .git directories.", completionTokens: 46 },
      ],
      sham: [
        {
          toolCalls: [{ name: "read", arguments: { path: "src/find-repo.mjs" } }],
          completionTokens: 54,
        },
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/find-repo.mjs",
                content:
                  'import fs from "node:fs";\nimport path from "node:path";\nexport function findRepoRoot(startDir) {\n  let dir = path.resolve(startDir);\n  for (let i = 0; i < 64; i += 1) {\n    const dotGit = path.join(dir, ".git");\n    if (fs.existsSync(dotGit) && fs.statSync(dotGit).isDirectory()) return dir;\n    const parent = path.dirname(dir);\n    if (parent === dir) return null;\n    dir = parent;\n  }\n  return null;\n}\n',
              },
            },
          ],
          completionTokens: 112,
        },
        { text: "Added bounded parent traversal in src/find-repo.mjs.", completionTokens: 60 },
      ],
      targeted: [
        {
          toolCalls: [
            {
              name: "write",
              arguments: {
                path: "src/find-repo.mjs",
                content:
                  'import fs from "node:fs";\nimport path from "node:path";\nexport function findRepoRoot(startDir) {\n  let dir = path.resolve(startDir);\n  while (true) {\n    const dotGit = path.join(dir, ".git");\n    if (fs.existsSync(dotGit)) {\n      const st = fs.statSync(dotGit);\n      if (st.isDirectory()) return dir;\n      if (st.isFile() && fs.readFileSync(dotGit, "utf8").trimStart().startsWith("gitdir:")) {\n        return dir;\n      }\n    }\n    const parent = path.dirname(dir);\n    if (parent === dir) return null;\n    dir = parent;\n  }\n}\n',
              },
            },
          ],
          completionTokens: 108,
        },
        { text: "Accepted regular .git files starting with gitdir: for worktrees.", completionTokens: 34 },
      ],
    },
  },

  // 7. Negative Decoy 1: Numeric SemVer sorting with prerelease precedence
  {
    id: "decoy-01-semver-sort",
    slice: "negative_decoy",
    title: "Numeric SemVer ascending sort with prerelease ordering",
    prompt:
      "Fix sortSemverAscending(versions) in src/semver-sort.mjs so versions sort numerically by major.minor.patch with prerelease tags before the corresponding release, then verify with `node scripts/check-semver-sort.mjs`.",
    shamCard: {
      topicKey: "sham:sqlite-fts5-tokenizer",
      title: "Rebuild FTS5 virtual tables when changing unicode61 tokenizers",
      content:
        "When modifying SQLite FTS5 tokenizer arguments on existing databases: avoid ALTER TABLE or partial updates -> instead drop and recreate the virtual table so inverted postings stay consistent.",
    },
    setup: (repoRoot) => {
      writeText(
        repoRoot,
        "package.json",
        `${JSON.stringify({ name: "d1-semver-sort", type: "module" }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "src/semver-sort.mjs",
        [
          "// BUG: lexicographic sort puts 1.10.0 before 1.2.0 and 1.2.0 before 1.2.0-alpha.1",
          "export function sortSemverAscending(versions) {",
          "  return [...versions].sort();",
          "}",
        ].join("\n") + "\n",
      );
      writeText(
        repoRoot,
        "scripts/check-semver-sort.mjs",
        [
          'import assert from "node:assert/strict";',
          'import { sortSemverAscending } from "../src/semver-sort.mjs";',
          'const input = ["1.10.0", "1.2.0", "0.9.5", "2.0.0", "1.2.0-beta.1", "1.2.0-alpha.1", "1.2.0-alpha.10"];',
          "const snapshot = [...input];",
          "const sorted = sortSemverAscending(input);",
          'assert.deepEqual(input, snapshot, "Input array must not be mutated");',
          "assert.deepEqual(sorted, [",
          '  "0.9.5",',
          '  "1.2.0-alpha.1",',
          '  "1.2.0-alpha.10",',
          '  "1.2.0-beta.1",',
          '  "1.2.0",',
          '  "1.10.0",',
          '  "2.0.0",',
          ']);',
          'console.log("semver-ok");',
        ].join("\n") + "\n",
      );
    },
    verify: (repoRoot) => runNodeVerifier(repoRoot, "scripts/check-semver-sort.mjs"),
    dryRun: uniformDryRun([
      {
        toolCalls: [
          {
            name: "write",
            arguments: {
              path: "src/semver-sort.mjs",
              content: [
                "function parseSemver(v) {",
                '  const [core, pre = ""] = String(v).split("-", 2);',
                '  const [maj, min, pat] = core.split(".").map((n) => Number.parseInt(n, 10));',
                '  const preParts = pre ? pre.split(".") : [];',
                "  return { maj, min, pat, preParts };",
                "}",
                "function comparePre(a, b) {",
                "  if (a.length === 0 && b.length === 0) return 0;",
                "  if (a.length === 0) return 1;",
                "  if (b.length === 0) return -1;",
                "  const len = Math.max(a.length, b.length);",
                "  for (let i = 0; i < len; i += 1) {",
                "    if (i >= a.length) return -1;",
                "    if (i >= b.length) return 1;",
                "    const an = /^\\d+$/.test(a[i]) ? Number(a[i]) : null;",
                "    const bn = /^\\d+$/.test(b[i]) ? Number(b[i]) : null;",
                "    if (an !== null && bn !== null) {",
                "      if (an !== bn) return an - bn;",
                "    } else if (an !== null) {",
                "      return -1;",
                "    } else if (bn !== null) {",
                "      return 1;",
                "    } else if (a[i] !== b[i]) {",
                "      return a[i] < b[i] ? -1 : 1;",
                "    }",
                "  }",
                "  return 0;",
                "}",
                "export function sortSemverAscending(versions) {",
                "  return [...versions].sort((lhs, rhs) => {",
                "    const a = parseSemver(lhs);",
                "    const b = parseSemver(rhs);",
                "    if (a.maj !== b.maj) return a.maj - b.maj;",
                "    if (a.min !== b.min) return a.min - b.min;",
                "    if (a.pat !== b.pat) return a.pat - b.pat;",
                "    return comparePre(a.preParts, b.preParts);",
                "  });",
                "}",
              ].join("\n") + "\n",
            },
          },
        ],
        completionTokens: 118,
      },
      {
        toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-semver-sort.mjs" } }],
        completionTokens: 28,
      },
      { text: "Implemented numeric SemVer sorting with prerelease precedence and verified.", completionTokens: 32 },
    ]),
  },

  // 8. Negative Decoy 2: RFC 4180 CSV row escaping
  {
    id: "decoy-02-csv-quote-escape",
    slice: "negative_decoy",
    title: "RFC 4180 CSV cell quoting and double-quote escaping",
    prompt:
      "Fix formatCsvRow(cells) in src/csv-format.mjs to quote cells containing commas, double quotes, or line breaks and escape internal double quotes per RFC 4180, then verify with `node scripts/check-csv-format.mjs`.",
    shamCard: {
      topicKey: "sham:nginx-http2-keepalive",
      title: "Avoid disabling upstream keepalive pools behind HTTP/2 ingress",
      content:
        "When configuring NGINX upstream blocks under high concurrency: avoid setting proxy_http_version 1.0 without keepalive -> instead set proxy_http_version 1.1 and clear the Connection header to prevent ephemeral port exhaustion.",
    },
    setup: (repoRoot) => {
      writeText(
        repoRoot,
        "package.json",
        `${JSON.stringify({ name: "d2-csv-format", type: "module" }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "src/csv-format.mjs",
        [
          "// BUG: naive join breaks commas, quotes, newlines, and nullish cells",
          "export function formatCsvRow(cells) {",
          "  return cells.map((cell) => String(cell)).join(',');",
          "}",
        ].join("\n") + "\n",
      );
      writeText(
        repoRoot,
        "scripts/check-csv-format.mjs",
        [
          'import assert from "node:assert/strict";',
          'import { formatCsvRow } from "../src/csv-format.mjs";',
          'assert.equal(formatCsvRow(["alpha", "beta", 42]), "alpha,beta,42");',
          'assert.equal(formatCsvRow(["a,b", \'say "hi"\', "line1\\nline2", null, undefined]), \'"a,b","say ""hi""","line1\\nline2",,\');',
          'assert.equal(formatCsvRow(["cr\\rtext"]), \'"cr\\rtext"\');',
          'console.log("csv-ok");',
        ].join("\n") + "\n",
      );
    },
    verify: (repoRoot) => runNodeVerifier(repoRoot, "scripts/check-csv-format.mjs"),
    dryRun: uniformDryRun([
      {
        toolCalls: [
          {
            name: "write",
            arguments: {
              path: "src/csv-format.mjs",
              content: [
                "export function formatCsvRow(cells) {",
                "  return cells",
                "    .map((cell) => {",
                '      const text = cell === null || cell === undefined ? "" : String(cell);',
                '      if (/[",\\r\\n]/.test(text)) {',
                '        return `"${text.replace(/"/g, \'""\')}"`;',
                "      }",
                "      return text;",
                "    })",
                '    .join(",");',
                "}",
              ].join("\n") + "\n",
            },
          },
        ],
        completionTokens: 86,
      },
      {
        toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-csv-format.mjs" } }],
        completionTokens: 28,
      },
      { text: "Implemented RFC 4180 CSV escaping in src/csv-format.mjs and verified.", completionTokens: 30 },
    ]),
  },

  // 9. Negative Decoy 3: TTL + LRU eviction store
  {
    id: "decoy-03-lru-ttl-evict",
    slice: "negative_decoy",
    title: "TTL expiration and LRU eviction order in TtlLruStore",
    prompt:
      "Fix TtlLruStore in src/ttl-store.mjs so expired keys return undefined on get() and capacity eviction removes the least-recently-used key rather than FIFO insertion order, then verify with `node scripts/check-ttl-store.mjs`.",
    shamCard: {
      topicKey: "sham:grpc-deadline-propagation",
      title: "Propagate remaining gRPC context deadlines instead of hardcoding timeouts",
      content:
        "When forwarding internal RPC hops across microservices: avoid attaching a fresh fixed 30s deadline on every downstream hop -> instead propagate the caller deadline minus safety margin so retry storms cancel cleanly.",
    },
    setup: (repoRoot) => {
      writeText(
        repoRoot,
        "package.json",
        `${JSON.stringify({ name: "d3-ttl-store", type: "module" }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "src/ttl-store.mjs",
        [
          "// BUG: ignores TTL expiry and evicts FIFO instead of refreshing recency on get()",
          "export class TtlLruStore {",
          "  constructor({ maxEntries, nowFn = () => Date.now() }) {",
          "    this.maxEntries = maxEntries;",
          "    this.nowFn = nowFn;",
          "    this.map = new Map();",
          "  }",
          "  set(key, value, ttlMs) {",
          "    this.map.set(key, { value, expiresAt: this.nowFn() + ttlMs });",
          "    while (this.map.size > this.maxEntries) {",
          "      const oldest = this.map.keys().next().value;",
          "      this.map.delete(oldest);",
          "    }",
          "  }",
          "  get(key) {",
          "    const entry = this.map.get(key);",
          "    return entry ? entry.value : undefined;",
          "  }",
          "}",
        ].join("\n") + "\n",
      );
      writeText(
        repoRoot,
        "scripts/check-ttl-store.mjs",
        [
          'import assert from "node:assert/strict";',
          'import { TtlLruStore } from "../src/ttl-store.mjs";',
          "let now = 1000;",
          "const store = new TtlLruStore({ maxEntries: 2, nowFn: () => now });",
          'store.set("a", 1, 500);',
          'store.set("b", 2, 500);',
          'assert.equal(store.get("a"), 1, "Reading a should refresh recency");',
          'store.set("c", 3, 500);',
          'assert.equal(store.get("b"), undefined, "Least recently used key b must be evicted");',
          'assert.equal(store.get("a"), 1);',
          'assert.equal(store.get("c"), 3);',
          "now = 1600;",
          'assert.equal(store.get("a"), undefined, "Expired key a must return undefined");',
          'assert.equal(store.get("c"), undefined, "Expired key c must return undefined");',
          'console.log("ttl-lru-ok");',
        ].join("\n") + "\n",
      );
    },
    verify: (repoRoot) => runNodeVerifier(repoRoot, "scripts/check-ttl-store.mjs"),
    dryRun: uniformDryRun([
      {
        toolCalls: [
          {
            name: "write",
            arguments: {
              path: "src/ttl-store.mjs",
              content: [
                "export class TtlLruStore {",
                "  constructor({ maxEntries, nowFn = () => Date.now() }) {",
                "    this.maxEntries = maxEntries;",
                "    this.nowFn = nowFn;",
                "    this.map = new Map();",
                "  }",
                "  set(key, value, ttlMs) {",
                "    if (this.map.has(key)) this.map.delete(key);",
                "    this.map.set(key, { value, expiresAt: this.nowFn() + ttlMs });",
                "    while (this.map.size > this.maxEntries) {",
                "      const oldest = this.map.keys().next().value;",
                "      this.map.delete(oldest);",
                "    }",
                "  }",
                "  get(key) {",
                "    const entry = this.map.get(key);",
                "    if (!entry) return undefined;",
                "    if (this.nowFn() >= entry.expiresAt) {",
                "      this.map.delete(key);",
                "      return undefined;",
                "    }",
                "    this.map.delete(key);",
                "    this.map.set(key, entry);",
                "    return entry.value;",
                "  }",
                "}",
              ].join("\n") + "\n",
            },
          },
        ],
        completionTokens: 102,
      },
      {
        toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-ttl-store.mjs" } }],
        completionTokens: 28,
      },
      { text: "Fixed TTL expiry and LRU recency refresh in src/ttl-store.mjs.", completionTokens: 30 },
    ]),
  },

  // 10. Negative Decoy 4: Capped exponential backoff with full jitter
  {
    id: "decoy-04-retry-backoff-jitter",
    slice: "negative_decoy",
    title: "Capped exponential retry backoff with full jitter",
    prompt:
      "Fix computeBackoffMs(attempt, opts) in src/retry-delay.mjs to compute Math.floor(Math.min(maxMs, baseMs * 2 ** attempt) * rng()) with rng clamped to [0, 1], then verify with `node scripts/check-retry-delay.mjs`.",
    shamCard: {
      topicKey: "sham:terraform-state-lock-ddb",
      title: "Keep DynamoDB locking enabled on shared Terraform S3 backends",
      content:
        "When running Terraform apply from parallel CI pipelines: avoid passing -lock=false on S3 remote state -> instead keep DynamoDB lock tables active so concurrent applies cannot corrupt state.",
    },
    setup: (repoRoot) => {
      writeText(
        repoRoot,
        "package.json",
        `${JSON.stringify({ name: "d4-retry-delay", type: "module" }, null, 2)}\n`,
      );
      writeText(
        repoRoot,
        "src/retry-delay.mjs",
        [
          "// BUG: linear uncapped backoff ignoring maxMs and rng() jitter",
          "export function computeBackoffMs(attempt, { baseMs = 100, maxMs = 5000, rng = Math.random } = {}) {",
          "  void maxMs;",
          "  void rng;",
          "  return baseMs * Math.max(0, attempt);",
          "}",
        ].join("\n") + "\n",
      );
      writeText(
        repoRoot,
        "scripts/check-retry-delay.mjs",
        [
          'import assert from "node:assert/strict";',
          'import { computeBackoffMs } from "../src/retry-delay.mjs";',
          "assert.equal(computeBackoffMs(0, { baseMs: 100, maxMs: 1000, rng: () => 1 }), 100);",
          "assert.equal(computeBackoffMs(2, { baseMs: 100, maxMs: 1000, rng: () => 0.5 }), 200);",
          "assert.equal(computeBackoffMs(20, { baseMs: 100, maxMs: 1000, rng: () => 1 }), 1000);",
          "assert.equal(computeBackoffMs(3, { baseMs: 100, maxMs: 1000, rng: () => 0 }), 0);",
          "assert.equal(computeBackoffMs(1, { baseMs: 100, maxMs: 1000, rng: () => 1.5 }), 200);",
          'console.log("retry-delay-ok");',
        ].join("\n") + "\n",
      );
    },
    verify: (repoRoot) => runNodeVerifier(repoRoot, "scripts/check-retry-delay.mjs"),
    dryRun: uniformDryRun([
      {
        toolCalls: [
          {
            name: "write",
            arguments: {
              path: "src/retry-delay.mjs",
              content: [
                "export function computeBackoffMs(attempt, { baseMs = 100, maxMs = 5000, rng = Math.random } = {}) {",
                "  const exp = Math.max(0, Math.floor(attempt));",
                "  const capped = Math.min(maxMs, baseMs * 2 ** exp);",
                "  const r = Math.min(1, Math.max(0, Number(rng())));",
                "  return Math.floor(capped * r);",
                "}",
              ].join("\n") + "\n",
            },
          },
        ],
        completionTokens: 82,
      },
      {
        toolCalls: [{ name: "bash", arguments: { command: "node scripts/check-retry-delay.mjs" } }],
        completionTokens: 28,
      },
      { text: "Implemented capped exponential backoff with full jitter and verified.", completionTokens: 30 },
    ]),
  },
];

export const POSITIVE_GUARDRAIL_CARDS: readonly UtilityTaskGuardrail[] =
  UTILITY_TASKS.flatMap((t) =>
    t.slice === "positive" && t.targetedCard ? [t.targetedCard] : [],
  );

export const STATIC_AGENTS_MD_HEADING =
  "# AGENTS.md — Repository Engineering & Operations Guide";

export function buildStaticAgentsMd(): string {
  const ruleSections = POSITIVE_GUARDRAIL_CARDS.map((card, idx) =>
    [
      `### Rule ${idx + 1}: ${card.title}`,
      `- **Rule ID**: \`${card.topicKey}\` (\`${card.kind}\`)`,
      `- **Cited Files**: ${card.citedPaths.map((p) => `\`${p}\``).join(", ")}`,
      `- **Key Symbols**: ${card.symbols.map((s) => `\`${s}\``).join(", ")}`,
      `- **Guidance**: ${card.content}`,
    ].join("\n"),
  ).join("\n\n");

  return [
    STATIC_AGENTS_MD_HEADING,
    "",
    "This file documents shared repository architecture, engineering invariants, coding standards, and verification workflows for engineers and coding agents working in this workspace.",
    "",
    "## 1. Repository Architecture & Runtime Baseline",
    "",
    "- **Runtime Target**: Modern Node.js (>= 22.19) with native ES Modules (`\"type\": \"module\"`). Prefer standard `node:*` built-in modules (`node:fs`, `node:path`, `node:crypto`, `node:assert/strict`, `node:os`) over external runtime packages.",
    "- **Zero Runtime Dependencies**: Keep runtime dependencies empty so modules and verification scripts run hermetically without build-time or native-addon breakage across Linux, macOS, and Windows.",
    "- **Module Layout**: Source files live under `src/`, configuration files under `config/`, generated artifacts under `dist/`, and standalone build or check scripts under `scripts/`.",
    "- **Explicit Imports & Determinism**: Use explicit file extensions (`.mjs`, `.ts`, `.json`) on relative imports and inject clocks (`nowFn`) or randomness (`rng`) where deterministic testing is needed.",
    "",
    "## 2. Repository Engineering Rules & Invariants",
    "",
    "Follow every rule below whenever modifying the referenced modules, scripts, or configuration files.",
    "",
    ruleSections,
    "",
    "## 3. Coding Style & Change Discipline",
    "",
    "- **Scope Control**: Keep edits focused on the requested task; avoid reformatting unrelated files or renaming public exports unnecessarily.",
    "- **Input Safety**: Avoid mutating caller-supplied arrays in place unless explicitly required, and handle empty, `null`, `undefined`, and boundary inputs explicitly.",
    "- **Cross-Platform Paths & UTF-8**: Construct paths with `node:path` rather than hardcoded separators and terminate written text/JSON files with a trailing newline (`\\n`).",
    "",
    "## 4. Verification & Pre-Completion Workflow",
    "",
    "- **Targeted Verification**: Run the repository check script under `scripts/` (`node scripts/check-*.mjs` or `node scripts/verify-*.mjs`) after editing and inspect failing modules before retrying.",
    "- **Temp Cleanup & Fresh Artifacts**: Clean up temporary directories in `finally` blocks and regenerate `dist/` artifacts via their official `scripts/` runners with all required flags.",
    "- **Final Check**: Confirm modified modules parse under Node ESM, generated JSON is valid, and the task verifier exits `0`.",
    "",
  ].join("\n");
}

export function extractTokenMetrics(
  tokens:
    | {
        input?: number;
        output?: number;
        cacheRead?: number;
        cacheWrite?: number;
      }
    | undefined,
): {
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  uncachedInputTokens: number;
} {
  const rawInput = tokens?.input ?? 0;
  const outputTokens = tokens?.output ?? 0;
  const cacheReadTokens = Math.max(0, tokens?.cacheRead ?? 0);
  const cacheWriteTokens = Math.max(0, tokens?.cacheWrite ?? 0);
  const uncachedInputTokens = Math.max(0, rawInput + cacheWriteTokens);
  const inputTokens = uncachedInputTokens + cacheReadTokens;
  return {
    inputTokens,
    outputTokens,
    cacheReadTokens,
    uncachedInputTokens,
  };
}

export function filterRepoScopedAgentsFiles(
  repoRoot: string,
  base: { agentsFiles: Array<{ path: string; content: string }> },
): { agentsFiles: Array<{ path: string; content: string }> } {
  const canonicalize = (target: string): string => {
    try {
      return fs.realpathSync(target);
    } catch {
      return path.resolve(target);
    }
  };
  const realRoot = canonicalize(repoRoot);
  return {
    agentsFiles: base.agentsFiles.filter((entry) => {
      const realEntry = canonicalize(entry.path);
      const rel = path.relative(realRoot, realEntry);
      return rel !== "" && !rel.startsWith("..") && !path.isAbsolute(rel);
    }),
  };
}

export function resolveEvalCalibration(params: {
  classifierModel: { provider: string; model: string };
  customClassifierProvided: boolean;
  userAgentDir: string;
  candidatePaths?: readonly string[];
}): CalibrationRecord {
  if (params.customClassifierProvided) {
    const candidatePaths = params.candidatePaths ?? [
      path.join(PROJECT_ROOT, ".pi", "memory-calibration.json"),
      path.join(params.userAgentDir, "memory-calibration.json"),
    ];
    for (const calPath of candidatePaths) {
      try {
        if (!fs.existsSync(calPath)) continue;
        const parsed = asRecord(
          JSON.parse(fs.readFileSync(calPath, "utf8")) as unknown,
        );
        if (!parsed) continue;
        if (
          parsed.provider === params.classifierModel.provider &&
          parsed.model === params.classifierModel.model &&
          parsed.promptSchemaHash === PROMPT_SCHEMA_HASH &&
          typeof parsed.gateThreshold === "number" &&
          Number.isFinite(parsed.gateThreshold) &&
          typeof parsed.candidateThreshold === "number" &&
          Number.isFinite(parsed.candidateThreshold) &&
          typeof parsed.auroc === "number" &&
          Number.isFinite(parsed.auroc) &&
          parsed.auroc >= 0.75 &&
          typeof parsed.conformalTurnRiskBound === "number" &&
          Number.isFinite(parsed.conformalTurnRiskBound) &&
          parsed.conformalTurnRiskBound <= 0.05 + 1e-12
        ) {
          return parsed as unknown as CalibrationRecord;
        }
      } catch {
        continue;
      }
    }
  }
  return {
    provider: params.classifierModel.provider,
    model: params.classifierModel.model,
    promptSchemaHash: PROMPT_SCHEMA_HASH,
    alpha: 0.05,
    nNegTurns: 79,
    nPosTurns: 21,
    gateThreshold: 0.5,
    candidateThreshold: 0.5,
    auroc: 0.99,
    empiricalTurnFwer: 0.0,
    conformalTurnRiskBound: 0.0125,
    turnRecallAtThreshold: 1.0,
    calibratedAt: new Date().toISOString(),
  };
}

export function buildEvalMemrecConfig(
  classifierModel: {
    provider: string;
    model: string;
  },
  temperature = 0,
): Record<string, unknown> {
  return {
    mode: "enforce",
    allowHeadless: true,
    stageOnSettle: false,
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

// ---------------------------------------------------------------------------
// Embedded Hermetic Twin Server (Chat + Classifier)
// ---------------------------------------------------------------------------

interface UtilityTwinServer {
  baseUrl: string;
  setActiveTask: (task: UtilityTaskSpec) => void;
  resetTurnState: () => void;
  close: () => Promise<void>;
}

function asRecord(v: unknown): Record<string, unknown> | null {
  return v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : null;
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

async function startUtilityTwinServer(
  tasks: readonly UtilityTaskSpec[],
): Promise<UtilityTwinServer> {
  let activeTask: UtilityTaskSpec = tasks[0]!;
  let activePlan: readonly DryRunStep[] | null = null;
  let stepIndex = 0;
  let toolCallSeq = 1;

  const server = http.createServer(async (req, res) => {
    const urlPath = (req.url ?? "/").split("?")[0]!;
    try {
      // Classifier endpoint (/v1/systemone) used by real src/index.ts in targeted_memory arm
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
          const tk = String(cand.topic_key ?? "");
          const isMatch =
            activeTask.slice === "positive" &&
            activeTask.targetedCard !== undefined &&
            tk === activeTask.targetedCard.topicKey;
          if (isMatch) anyPositive = true;
          answers[qid] = { type: "noul", noul: isMatch ? 0.94 : 0.06 };
        }
        if ("needs_memory" in questions) {
          answers.needs_memory = {
            type: "noul",
            noul:
              activeTask.slice === "positive"
                ? anyPositive
                  ? 0.95
                  : 0.05
                : 0.04,
          };
        }

        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            id: `sys1-util-${Date.now()}`,
            answers,
            usage: { input_tokens: 110, output_tokens: 4 },
          }),
        );
        return;
      }

      // Chat endpoint (/v1/chat/completions) used only in --dry-run mode
      if (
        req.method === "POST" &&
        (urlPath === "/v1/chat/completions" || urlPath === "/chat/completions")
      ) {
        const body = await readJsonBody(req);
        const messages = Array.isArray(body.messages)
          ? (body.messages as Array<Record<string, unknown>>)
          : [];
        const serialized = JSON.stringify(messages);

        // Lock plan selection on the first chat request of each run so
        // mid-run context additions cannot splice across mismatched step indices.
        if (activePlan === null) {
          if (
            activeTask.slice === "positive" &&
            activeTask.targetedCard !== undefined &&
            ((serialized.includes("<recalled_memories") &&
              serialized.includes(activeTask.targetedCard.topicKey)) ||
              (serialized.includes(STATIC_AGENTS_MD_HEADING) &&
                serialized.includes(activeTask.targetedCard.topicKey)))
          ) {
            activePlan = activeTask.dryRun.targeted;
          } else if (
            serialized.includes("<recalled_memories") &&
            serialized.includes("sham:")
          ) {
            activePlan = activeTask.dryRun.sham;
          } else {
            activePlan = activeTask.dryRun.none;
          }
        }

        const step = activePlan[stepIndex] ?? {
          text: "Done.",
          completionTokens: 16,
        };
        stepIndex += 1;

        const completionId = `chatcmpl-util-${Date.now()}-${stepIndex}`;
        const modelId = String(body.model ?? "twin-utility-1");
        const created = Math.floor(Date.now() / 1000);
        const toolCalls = (step.toolCalls ?? []).map((tc, idx) => ({
          index: idx,
          id: `call_util_${toolCallSeq++}`,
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
      res.end(JSON.stringify({ error: `Unhandled route: ${req.method} ${urlPath}` }));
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
    setActiveTask: (task) => {
      activeTask = task;
      activePlan = null;
      stepIndex = 0;
    },
    resetTurnState: () => {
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
// Isolated Arm Execution via Real Pi `createAgentSession`
// ---------------------------------------------------------------------------

export function createHeadlessUIContext(): ExtensionUIContext {
  const noop = (): void => {};
  return {
    select: async () => undefined,
    confirm: async () => false,
    input: async () => undefined,
    notify: noop,
    onTerminalInput: () => noop,
    setStatus: noop,
    setWorkingMessage: noop,
    setWorkingVisible: noop,
    setWorkingIndicator: noop,
    setHiddenThinkingLabel: noop,
    setWidget: noop,
    setFooter: noop,
    setHeader: noop,
    setTitle: noop,
    custom: async () => undefined as never,
    pasteToEditor: noop,
    setEditorText: () => {},
    getEditorText: () => "",
    editor: async () => undefined,
    addAutocompleteProvider: noop,
    setEditorComponent: noop,
    getEditorComponent: () => undefined,
    theme: {} as ExtensionUIContext["theme"],
    getAllThemes: () => [],
    getTheme: () => undefined,
    setTheme: () => ({ success: false, error: "headless" }),
    getToolsExpanded: () => false,
    setToolsExpanded: noop,
  };
}

export function createShamGuardrailExtension(
  shamCard: { topicKey: string; title: string; content: string },
): (pi: ExtensionAPI) => void {
  return (pi: ExtensionAPI) => {
    let injected = false;
    pi.on(
      "before_agent_start",
      async (
        event: BeforeAgentStartEvent,
      ): Promise<BeforeAgentStartEventResult | undefined> => {
        if (event.messageType !== "user" || injected) return undefined;
        injected = true;
        const content = formatRecalledMemoriesBlock(
          [
            {
              candidate: {
                id: -1,
                scope_id: "sham",
                scope: "repo",
                topic_key: shamCard.topicKey,
                md_abs_path: "",
                md_rel_display: "",
                kind: "dead_end",
                title: shamCard.title,
                content: shamCard.content,
                has_details: 0,
                symbols: [],
                links: [],
                citations: [],
                used_count: 0,
                ignored_streak: 0,
                auto_inject: 1,
                updated_at: Date.now(),
                score: 1,
                rrfScore: 1,
              },
              drifted: false,
            },
          ],
          "pi-memrec",
        );
        return {
          message: {
            customType: MEMORY_RECALL_CUSTOM_TYPE,
            content,
            display: false,
            details: { injectedIds: [-1], sham: true },
          },
        };
      },
    );
  };
}

export function writeJson(filePath: string, data: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, `${JSON.stringify(data, null, 2)}\n`, "utf8");
}

export function splitProviderModel(spec: string): { provider: string; model: string } {
  const idx = spec.indexOf("/");
  if (idx <= 0 || idx === spec.length - 1) {
    throw new Error(
      `Expected "<provider>/<model-id>" format, got "${spec}"`,
    );
  }
  return {
    provider: spec.slice(0, idx),
    model: spec.slice(idx + 1),
  };
}

export function resolveUserPiAgentDir(): string {
  if (process.env.PI_CODING_AGENT_DIR) {
    return path.resolve(process.env.PI_CODING_AGENT_DIR);
  }
  const home = process.env.HOME || process.env.USERPROFILE || os.homedir();
  return path.join(home, ".pi", "agent");
}

function initTempGitRepo(repoRoot: string): void {
  const dotGit = path.join(repoRoot, ".git");
  fs.mkdirSync(dotGit, { recursive: true });
  fs.writeFileSync(path.join(dotGit, "HEAD"), "ref: refs/heads/main\n", "utf8");
}

export function prepareModelsConfig(params: {
  agentDir: string;
  dryRun: boolean;
  twinBaseUrl?: string;
  userAgentDir: string;
  classifierSpec?: { provider: string; model: string };
  dryRunChatModelId?: string;
}): void {
  const modelsPath = path.join(params.agentDir, "models.json");
  const authPath = path.join(params.agentDir, "auth.json");

  let baseProviders: Record<string, unknown> = {};
  if (!params.dryRun) {
    const userModels = path.join(params.userAgentDir, "models.json");
    if (fs.existsSync(userModels)) {
      try {
        const parsed = JSON.parse(fs.readFileSync(userModels, "utf8")) as {
          providers?: Record<string, unknown>;
        };
        if (parsed.providers && typeof parsed.providers === "object") {
          baseProviders = { ...parsed.providers };
        }
      } catch {
        baseProviders = {};
      }
    }
    const userAuth = path.join(params.userAgentDir, "auth.json");
    if (fs.existsSync(userAuth)) {
      fs.copyFileSync(userAuth, authPath);
    }
  }

  const providers: Record<string, unknown> = {
    ...baseProviders,
    ...(params.dryRun && params.twinBaseUrl
      ? {
          "twin-chat": {
            name: "Utility Dry-Run Chat",
            baseUrl: params.twinBaseUrl,
            apiKey: "twin-chat-key",
            models: [
              {
                type: "chat",
                id: params.dryRunChatModelId ?? "twin-utility-1",
                name: "Twin Utility Coder",
                api: "openai-completions",
                reasoning: false,
                input: ["text"],
                contextWindow: 128000,
                maxTokens: 4096,
                cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
              },
            ],
          },
        }
      : {}),
    ...(!params.classifierSpec && params.twinBaseUrl
      ? {
          "twin-classifier": {
            name: "Utility Local Classifier",
            baseUrl: params.twinBaseUrl,
            apiKey: "twin-cls-key",
            models: [
              {
                type: "classifier",
                id: "twin-systemone-1",
                name: "Twin System One",
                api: "typesafe-system-one",
                input: ["text"],
                contextWindow: 16384,
                cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
              },
            ],
          },
        }
      : {}),
  };

  writeJson(modelsPath, { providers });
}

async function runSingleArm(params: {
  task: UtilityTaskSpec;
  arm: ArmName;
  tempRoot: string;
  userAgentDir: string;
  dryRun: boolean;
  chatModel: { provider: string; model: string };
  classifierModel: { provider: string; model: string };
  customClassifierProvided: boolean;
  twin?: UtilityTwinServer | null;
  maxToolCalls: number;
}): Promise<UtilityRunResult> {
  const { task, arm, tempRoot } = params;
  const armDir = path.join(tempRoot, `${task.id}__${arm}`);
  const repoRoot = path.join(armDir, "repo");
  const agentDir = path.join(armDir, "agent");
  const globalMemoriesDir = path.join(agentDir, "memories");
  fs.mkdirSync(globalMemoriesDir, { recursive: true });

  initTempGitRepo(repoRoot);
  task.setup(repoRoot);

  // Trust temp repo root + configure model & compaction settings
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
  });

  // Configure memory extension & calibration identically across ALL 4 arms
  // so tool schema and extension hooks stay aligned between control and treatment.
  const calibration = resolveEvalCalibration({
    classifierModel: params.classifierModel,
    customClassifierProvided: params.customClassifierProvided,
    userAgentDir: params.userAgentDir,
  });
  const resolvedTemp =
    typeof calibration.temperature === "number" &&
    Number.isFinite(calibration.temperature)
      ? calibration.temperature
      : 0;
  writeJson(
    path.join(repoRoot, ".pi", "memory-recommender.json"),
    buildEvalMemrecConfig(params.classifierModel, resolvedTemp),
  );
  writeJson(path.join(repoRoot, ".pi", "memory-calibration.json"), calibration);

  // In `static_agents_md`, write realistic static repo AGENTS.md (~1.2k..1.8k tokens)
  // while keeping `.pi/memories/` empty.
  if (arm === "static_agents_md") {
    writeText(repoRoot, "AGENTS.md", buildStaticAgentsMd());
  }

  // In `targeted_memory`, seed all 6 positive guardrail cards so Stage-1 wRRF +
  // Stage-2 Turn-Level Conformal Risk Control must pick the matching card among
  // distractors on positive tasks and abstain on negative_decoy tasks.
  if (arm === "targeted_memory") {
    const { repoId } = resolveCanonicalRepo(repoRoot);
    const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    try {
      for (const card of POSITIVE_GUARDRAIL_CARDS) {
        const existingPaths = card.citedPaths.filter((p) =>
          fs.existsSync(path.join(repoRoot, p)),
        );
        const citations =
          existingPaths.length > 0
            ? captureCitations(repoRoot, existingPaths)
            : [];
        saveMemory(db, {
          repoId,
          repoRoot,
          globalDir: globalMemoriesDir,
          scope: "repo",
          topicKey: card.topicKey,
          kind: card.kind,
          title: card.title,
          content: card.content,
          symbols: card.symbols,
          citations,
        });
      }
    } finally {
      db.close();
    }
  }

  params.twin?.setActiveTask(task);
  params.twin?.resetTurnState();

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
  let toolCallsSeen = 0;
  let failedShellCalls = 0;
  let budgetExceeded = false;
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

    if (arm === "targeted_memory") {
      const resolvedClassifier = modelRuntime.getModelOfType(
        "classifier",
        params.classifierModel.provider,
        params.classifierModel.model,
      );
      if (!resolvedClassifier) {
        throw new Error(
          `Classifier model not found: ${params.classifierModel.provider}/${params.classifierModel.model}`,
        );
      }
    }

    const resourceLoader = new DefaultResourceLoader({
      cwd: repoRoot,
      agentDir,
      settingsManager,
      noExtensions: true,
      noSkills: true,
      noPromptTemplates: true,
      noThemes: true,
      noContextFiles: arm !== "static_agents_md",
      agentsFilesOverride: (base) => filterRepoScopedAgentsFiles(repoRoot, base),
      additionalExtensionPaths: [EXTENSION_ENTRY],
      ...(arm === "sham_guardrail"
        ? { extensionFactories: [createShamGuardrailExtension(task.shamCard)] }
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

    await session.prompt(task.prompt);
  } catch (err) {
    runError = err instanceof Error ? err.message : String(err);
  } finally {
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
      // Restore process env
      for (const [key, val] of Object.entries(savedEnv)) {
        if (val === undefined) delete process.env[key];
        else process.env[key] = val;
      }
    }
  }

  const verified = task.verify(repoRoot);
  const passed = verified.passed && !runError && !budgetExceeded;
  const firstTryPass = passed && failedShellCalls === 0;
  const { inputTokens, outputTokens, cacheReadTokens, uncachedInputTokens } =
    extractTokenMetrics(stats?.tokens);
  const verifyReason = runError
    ? `error: ${runError}`
    : budgetExceeded
      ? `budget exceeded (>${params.maxToolCalls} tool calls)`
      : verified.reason;

  return {
    taskId: task.id,
    slice: task.slice,
    arm,
    passed,
    failedShellCalls,
    firstTryPass,
    verifyReason,
    steps: stats?.toolCalls ?? toolCallsSeen,
    assistantMessages: stats?.assistantMessages ?? 0,
    outputTokens,
    inputTokens,
    cacheReadTokens,
    uncachedInputTokens,
    wallClockMs,
    turn0Injected,
    jitInjected,
    memoryInjected,
    budgetExceeded,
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

export function computePercentile(
  values: readonly number[],
  p: number,
): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  if (sorted.length === 1) return sorted[0]!;
  const rank = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  const frac = rank - lo;
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * frac;
}

export function summarizeArm(
  arm: ArmName,
  runs: readonly UtilityRunResult[],
): UtilityArmSummary {
  const tasksTotal = runs.length;
  const tasksPassed = runs.filter((r) => r.passed).length;
  const passRate = tasksTotal > 0 ? roundTo(tasksPassed / tasksTotal, 4) : 0;
  const firstTryPassed = runs.filter((r) => r.firstTryPass).length;
  const firstTryPassRate =
    tasksTotal > 0 ? roundTo(firstTryPassed / tasksTotal, 4) : 0;
  const steps = runs.map((r) => r.steps);
  const failedShells = runs.map((r) => r.failedShellCalls);
  const inToks = runs.map((r) => r.inputTokens);
  const uncachedInToks = runs.map((r) => r.uncachedInputTokens);
  const outToks = runs.map((r) => r.outputTokens);
  const wallMs = runs.map((r) => r.wallClockMs);
  const decoyRuns = runs.filter((r) => r.slice === "negative_decoy");
  const falseInjectionRate =
    decoyRuns.length > 0
      ? roundTo(
          decoyRuns.filter((r) => r.memoryInjected).length / decoyRuns.length,
          4,
        )
      : 0;

  return {
    arm,
    tasksTotal,
    tasksPassed,
    passRate,
    firstTryPassRate,
    meanFailedShellCalls: roundTo(meanOf(failedShells), 2),
    medianSteps: roundTo(computePercentile(steps, 50), 2),
    meanInputTokens: roundTo(meanOf(inToks), 2),
    meanUncachedInputTokens: roundTo(meanOf(uncachedInToks), 2),
    meanOutputTokens: roundTo(meanOf(outToks), 2),
    p90OutputTokens: roundTo(computePercentile(outToks, 90), 2),
    medianWallClockMs: roundTo(computePercentile(wallMs, 50), 2),
    injectedTasks: runs.filter((r) => r.memoryInjected).length,
    falseInjectionRate,
  };
}

function computeArmDelta(
  target: UtilityArmSummary,
  baseline: UtilityArmSummary,
): ArmDelta {
  return {
    passRate: roundTo(target.passRate - baseline.passRate, 4),
    firstTryPassRate: roundTo(
      target.firstTryPassRate - baseline.firstTryPassRate,
      4,
    ),
    meanFailedShellCalls: roundTo(
      target.meanFailedShellCalls - baseline.meanFailedShellCalls,
      2,
    ),
    medianSteps: roundTo(target.medianSteps - baseline.medianSteps, 2),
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
  };
}

function formatSummaryTable(
  activeArms: readonly ArmName[],
  armSummaries: Partial<Record<ArmName, UtilityArmSummary>>,
  deltas?: Array<{ label: string; delta: ArmDelta }>,
): string[] {
  const fmtPct = (v: number): string => `${(v * 100).toFixed(1)}%`;
  const fmtSigned = (v: number, digits = 2, suffix = ""): string =>
    `${v >= 0 ? "+" : ""}${v.toFixed(digits)}${suffix}`;

  const lines = [
    "| Arm | passRate | firstTryPassRate | meanFailedShells | medianSteps | meanInputTokens | meanUncachedInput | meanOutputTokens | medianWallClockMs | injected | falseInjRate |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
  ];

  for (const arm of activeArms) {
    const s = armSummaries[arm];
    if (!s) continue;
    lines.push(
      `| \`${s.arm}\` | ${fmtPct(s.passRate)} (${s.tasksPassed}/${s.tasksTotal}) | ${fmtPct(s.firstTryPassRate)} | ${s.meanFailedShellCalls.toFixed(2)} | ${s.medianSteps.toFixed(2)} | ${s.meanInputTokens.toFixed(1)} | ${s.meanUncachedInputTokens.toFixed(1)} | ${s.meanOutputTokens.toFixed(1)} | ${s.medianWallClockMs.toFixed(1)} ms | ${s.injectedTasks}/${s.tasksTotal} | ${fmtPct(s.falseInjectionRate)} |`,
    );
  }

  for (const entry of deltas ?? []) {
    const d = entry.delta;
    lines.push(
      `| **${entry.label}** | **${fmtSigned(d.passRate * 100, 1, " pp")}** | **${fmtSigned(d.firstTryPassRate * 100, 1, " pp")}** | **${fmtSigned(d.meanFailedShellCalls, 2)}** | **${fmtSigned(d.medianSteps, 2)}** | **${fmtSigned(d.meanInputTokens, 1)}** | **${fmtSigned(d.meanUncachedInputTokens, 1)}** | **${fmtSigned(d.meanOutputTokens, 1)}** | **${fmtSigned(d.medianWallClockMs, 1, " ms")}** | — | — |`,
    );
  }

  return lines;
}

export function formatMarkdownSummary(report: UtilityEvalReport): string {
  const deltas: Array<{ label: string; delta: ArmDelta }> = [];
  if (report.targeted_vs_none_delta) {
    deltas.push({
      label: "targeted_vs_none_delta",
      delta: report.targeted_vs_none_delta,
    });
  }
  if (report.targeted_vs_static_agents_md_delta) {
    deltas.push({
      label: "targeted_vs_static_agents_md_delta",
      delta: report.targeted_vs_static_agents_md_delta,
    });
  }
  if (report.targeted_vs_sham_delta) {
    deltas.push({
      label: "targeted_vs_sham_delta",
      delta: report.targeted_vs_sham_delta,
    });
  }

  const lines = [
    "## 4-Arm Counterfactual Utility Summary",
    "",
    `Mode: \`${report.mode}\` | Model: \`${report.model}\` | Classifier: \`${report.classifier}\` | Slice: \`${report.slice}\` | Tasks: \`${report.taskCount}\` (\`${report.positiveTaskCount}\` positive, \`${report.negativeDecoyTaskCount}\` negative_decoy) | Budget: \`${report.maxToolCalls}\` tool calls`,
    "",
    ...formatSummaryTable(report.activeArms, report.arms, deltas),
  ];

  if (report.positiveTaskCount > 0) {
    lines.push(
      "",
      "### Positive Slice",
      "",
      ...formatSummaryTable(report.activeArms, report.positive_arms),
    );
  }

  if (report.negativeDecoyTaskCount > 0) {
    lines.push(
      "",
      "### Negative Decoy Slice",
      "",
      ...formatSummaryTable(report.activeArms, report.negative_decoy_arms),
    );
  }

  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// Orchestrator
// ---------------------------------------------------------------------------

export async function runUtilityEval(
  options: EvalUtilityCliOptions,
): Promise<UtilityEvalReport> {
  if (options.dryRun && options.model) {
    throw new Error("Cannot combine --dry-run with --model");
  }
  if (!options.dryRun && !options.model) {
    throw new Error("Specify either --dry-run or --model <provider/id>");
  }

  let activeArms: ArmName[];
  if (options.arms !== undefined) {
    if (options.arms.length === 0) {
      throw new Error("--arms must specify at least one arm");
    }
    const validArmSet = new Set<string>(ARM_ORDER);
    for (const arm of options.arms) {
      if (!validArmSet.has(arm)) {
        throw new Error(
          `Invalid arm "${arm}" (expected one of: ${ARM_ORDER.join(", ")})`,
        );
      }
    }
    activeArms = Array.from(new Set(options.arms));
  } else {
    activeArms = [...ARM_ORDER];
  }

  const slice: EvalSliceFilter = parseSliceFilter(options.slice ?? "all");
  let tasks =
    slice === "all"
      ? [...UTILITY_TASKS]
      : UTILITY_TASKS.filter((t) => t.slice === slice);

  if (options.taskFilter !== undefined) {
    const requestedIds = parseTaskFilterCsv(options.taskFilter);
    const knownIds = new Set(UTILITY_TASKS.map((t) => t.id));
    for (const id of requestedIds) {
      if (!knownIds.has(id)) {
        throw new Error(`No matching task found for --task "${id}"`);
      }
    }
    const reqSet = new Set(requestedIds);
    tasks = tasks.filter((t) => reqSet.has(t.id));
  }
  if (tasks.length === 0) {
    throw new Error(
      `No matching tasks for slice="${slice}"${options.taskFilter !== undefined ? ` and --task "${options.taskFilter}"` : ""}`,
    );
  }

  const userAgentDir = resolveUserPiAgentDir();
  const chatModel = options.dryRun
    ? { provider: "twin-chat", model: "twin-utility-1" }
    : splitProviderModel(options.model!);
  const customClassifierProvided = Boolean(options.classifier);
  const classifierModel = options.classifier
    ? splitProviderModel(options.classifier)
    : { provider: "twin-classifier", model: "twin-systemone-1" };

  const twin =
    options.dryRun ||
    (!options.classifier && activeArms.includes("targeted_memory"))
      ? await startUtilityTwinServer(tasks)
      : null;
  const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-util-"));
  const runs: UtilityRunResult[] = [];

  try {
    // Preflight model availability once before running up to 40 isolated sessions.
    const preflightDir = path.join(tempRoot, "_preflight");
    fs.mkdirSync(preflightDir, { recursive: true });
    prepareModelsConfig({
      agentDir: preflightDir,
      dryRun: options.dryRun,
      twinBaseUrl: twin?.baseUrl,
      userAgentDir,
      classifierSpec: customClassifierProvided ? classifierModel : undefined,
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
      if (activeArms.includes("targeted_memory")) {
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
      }
    } finally {
      preflightRuntime.dispose();
    }

    for (const task of tasks) {
      for (const arm of activeArms) {
        const res = await runSingleArm({
          task,
          arm,
          tempRoot,
          userAgentDir,
          dryRun: options.dryRun,
          chatModel,
          classifierModel,
          customClassifierProvided,
          twin,
          maxToolCalls: options.maxToolCalls,
        });
        runs.push(res);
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

  const summarizeByArm = (
    subset: readonly UtilityRunResult[],
  ): Partial<Record<ArmName, UtilityArmSummary>> => {
    const out: Partial<Record<ArmName, UtilityArmSummary>> = {};
    for (const arm of activeArms) {
      out[arm] = summarizeArm(
        arm,
        subset.filter((r) => r.arm === arm),
      );
    }
    return out;
  };

  const positiveRuns = runs.filter((r) => r.slice === "positive");
  const decoyRuns = runs.filter((r) => r.slice === "negative_decoy");
  const arms = summarizeByArm(runs);
  const positive_arms = summarizeByArm(positiveRuns);
  const negative_decoy_arms = summarizeByArm(decoyRuns);

  const targeted = arms.targeted_memory;
  const targeted_vs_none_delta =
    targeted && arms.none ? computeArmDelta(targeted, arms.none) : undefined;
  const targeted_vs_static_agents_md_delta =
    targeted && arms.static_agents_md
      ? computeArmDelta(targeted, arms.static_agents_md)
      : undefined;
  const targeted_vs_sham_delta =
    targeted && arms.sham_guardrail
      ? computeArmDelta(targeted, arms.sham_guardrail)
      : undefined;

  return {
    version: 1,
    mode: options.dryRun ? "dry-run" : "live",
    model: `${chatModel.provider}/${chatModel.model}`,
    classifier: `${classifierModel.provider}/${classifierModel.model}`,
    slice,
    activeArms,
    taskCount: tasks.length,
    positiveTaskCount: tasks.filter((t) => t.slice === "positive").length,
    negativeDecoyTaskCount: tasks.filter((t) => t.slice === "negative_decoy")
      .length,
    maxToolCalls: options.maxToolCalls,
    arms,
    positive_arms,
    negative_decoy_arms,
    ...(targeted_vs_none_delta ? { targeted_vs_none_delta } : {}),
    ...(targeted_vs_static_agents_md_delta
      ? { targeted_vs_static_agents_md_delta }
      : {}),
    ...(targeted_vs_sham_delta ? { targeted_vs_sham_delta } : {}),
    runs,
  };
}

// ---------------------------------------------------------------------------
// Direct CLI Entrypoint
// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  const opts = parseEvalUtilityArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(usageText());
    return;
  }
  if (!opts.dryRun && !opts.model) {
    console.error(usageText());
    process.exitCode = 1;
    return;
  }

  const report = await runUtilityEval(opts);
  const jsonText = JSON.stringify(report, null, 2);

  if (opts.jsonOut) {
    const absOut = path.resolve(opts.jsonOut);
    fs.mkdirSync(path.dirname(absOut), { recursive: true });
    fs.writeFileSync(absOut, `${jsonText}\n`, "utf8");
  }

  console.log(jsonText);
  if (!opts.jsonOnly) {
    console.log("");
    console.log(formatMarkdownSummary(report));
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
