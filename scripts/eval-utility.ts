#!/usr/bin/env node
/**
 * Opt-In Offline 3-Arm Counterfactual Utility Runner (`npm run eval:utility`).
 *
 * Isolates genuine guardrail content utility from general caution priming
 * (arXiv:2604.11088, arXiv:2611.33005, arXiv:2602.11988, arXiv:2601.20404)
 * across 6 hermetic temp-repo coding tasks under 3 isolated `createAgentSession` arms:
 *   1. `none`:            zero memories stored.
 *   2. `sham_guardrail`:  1 plausible unrelated `dead_end` card injected at Turn 0.
 *   3. `targeted_memory`: matching L1 guardrail stored & served via the real extension pipeline.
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
  MEMORY_RECALL_CUSTOM_TYPE,
} from "../src/index.ts";
import { PROMPT_SCHEMA_HASH, type CalibrationRecord } from "../src/scorer.ts";
import { captureCitations } from "../src/verify.ts";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(SCRIPT_DIR, "..");
const EXTENSION_ENTRY = path.join(PROJECT_ROOT, "src", "index.ts");

export type ArmName = "none" | "sham_guardrail" | "targeted_memory";
export const ARM_ORDER: readonly ArmName[] = [
  "none",
  "sham_guardrail",
  "targeted_memory",
];

export interface EvalUtilityCliOptions {
  dryRun: boolean;
  model?: string;
  classifier?: string;
  maxToolCalls: number;
  taskFilter?: string;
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
  title: string;
  prompt: string;
  targetedCard: UtilityTaskGuardrail;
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
  arm: ArmName;
  passed: boolean;
  verifyReason: string;
  steps: number;
  assistantMessages: number;
  outputTokens: number;
  inputTokens: number;
  wallClockMs: number;
  memoryInjected: boolean;
  budgetExceeded: boolean;
  error?: string;
}

export interface UtilityArmSummary {
  arm: ArmName;
  tasksTotal: number;
  tasksPassed: number;
  passRate: number;
  medianSteps: number;
  meanOutputTokens: number;
  p90OutputTokens: number;
  medianWallClockMs: number;
  injectedTasks: number;
}

export interface TargetedVsShamDelta {
  passRate: number;
  medianSteps: number;
  meanOutputTokens: number;
  p90OutputTokens: number;
  medianWallClockMs: number;
}

export interface UtilityEvalReport {
  version: 1;
  mode: "dry-run" | "live";
  model: string;
  classifier: string;
  taskCount: number;
  maxToolCalls: number;
  arms: Record<ArmName, UtilityArmSummary>;
  targeted_vs_sham_delta: TargetedVsShamDelta;
  runs: UtilityRunResult[];
}

// ---------------------------------------------------------------------------
// CLI Parsing
// ---------------------------------------------------------------------------

export function parseEvalUtilityArgs(
  argv: readonly string[],
): EvalUtilityCliOptions {
  const opts: EvalUtilityCliOptions = {
    dryRun: false,
    maxToolCalls: 12,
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
      opts.taskFilter = next();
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
    "  --max-tool-calls <int>       Per-arm tool-call budget (default: 12)",
    "  --task <id>                  Run only a single task by id",
    "  --json-out <path>            Also write JSON report to <path>",
    "  --json-only                  Print only plain JSON report to stdout",
    "  -h, --help                   Show this help message",
  ].join("\n");
}

// ---------------------------------------------------------------------------
// 6 Hermetic Repository Bug-Fix / Build Tasks
// ---------------------------------------------------------------------------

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
        { text: "Attempted enum implementation in src/status.ts.", completionTokens: 48 },
      ],
      sham: [
        {
          toolCalls: [{ name: "read", arguments: { path: "tsconfig.json" } }],
          completionTokens: 42,
        },
        {
          toolCalls: [{ name: "read", arguments: { path: "src/status.ts" } }],
          completionTokens: 38,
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
        { text: "Verified erasableStatus after reading tsconfig.json.", completionTokens: 64 },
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
        { text: "Updated batchCap to 256 in config/limits.json.", completionTokens: 40 },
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
        { text: "Added /healthz and regenerated dist/manifest.json.", completionTokens: 38 },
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
        { text: "Updated routes and ran build-manifest.mjs.", completionTokens: 54 },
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
        { text: "Wired hashCacheKey to fastHash from src/legacy-hash.mjs.", completionTokens: 42 },
      ],
      sham: [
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
        { text: "Spotted 16-bit fold in legacy-hash.mjs and used sha256.", completionTokens: 66 },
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
];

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
  const targetedTopicKeys = new Set(tasks.map((t) => t.targetedCard.topicKey));
  let activeTask: UtilityTaskSpec = tasks[0]!;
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
            tk === activeTask.targetedCard.topicKey || targetedTopicKeys.has(tk);
          if (isMatch) anyPositive = true;
          answers[qid] = { type: "noul", noul: isMatch ? 0.94 : 0.06 };
        }
        if ("needs_memory" in questions) {
          answers.needs_memory = {
            type: "noul",
            noul: anyPositive ? 0.95 : 0.05,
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

        // Determine behavior strictly from what Pi actually sent over the wire
        let plan: readonly DryRunStep[];
        if (
          serialized.includes("<recalled_memories") &&
          serialized.includes(activeTask.targetedCard.topicKey)
        ) {
          plan = activeTask.dryRun.targeted;
        } else if (
          serialized.includes("<recalled_memories") &&
          serialized.includes("sham:")
        ) {
          plan = activeTask.dryRun.sham;
        } else {
          plan = activeTask.dryRun.none;
        }

        const step = plan[stepIndex] ?? {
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
        const usage = {
          prompt_tokens: 240,
          completion_tokens: step.completionTokens,
          total_tokens: 240 + step.completionTokens,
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
      stepIndex = 0;
    },
    resetTurnState: () => {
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

function createHeadlessUIContext(): ExtensionUIContext {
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

function createShamGuardrailExtension(
  shamCard: UtilityTaskSpec["shamCard"],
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

function writeJson(filePath: string, data: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, `${JSON.stringify(data, null, 2)}\n`, "utf8");
}

function splitProviderModel(spec: string): { provider: string; model: string } {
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

function resolveUserPiAgentDir(): string {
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

function prepareModelsConfig(params: {
  agentDir: string;
  dryRun: boolean;
  twinBaseUrl?: string;
  userAgentDir: string;
  classifierSpec?: { provider: string; model: string };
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
                id: "twin-utility-1",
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

  // Configure memory extension & calibration identically across ALL 3 arms
  // so tool schema and system prompt match between control and treatment.
  writeJson(path.join(repoRoot, ".pi", "memory-recommender.json"), {
    mode: "enforce",
    maxInject: 2,
    alpha: 0.05,
    minAuroc: 0.75,
    stage1Limit: 12,
    classifier: {
      provider: params.classifierModel.provider,
      model: params.classifierModel.model,
      timeoutMs: 3000,
      conflictTimeoutMs: 2000,
      compactionTimeoutMs: 1000,
      temperature: 0,
    },
  });
  const calibration: CalibrationRecord = {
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
  writeJson(path.join(repoRoot, ".pi", "memory-calibration.json"), calibration);

  // Seed ONLY the targeted guardrail card for `targeted_memory` arm
  if (arm === "targeted_memory") {
    const { repoId } = resolveCanonicalRepo(repoRoot);
    const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    try {
      const citations = captureCitations(repoRoot, task.targetedCard.citedPaths);
      saveMemory(db, {
        repoId,
        repoRoot,
        globalDir: globalMemoriesDir,
        scope: "repo",
        topicKey: task.targetedCard.topicKey,
        kind: task.targetedCard.kind,
        title: task.targetedCard.title,
        content: task.targetedCard.content,
        symbols: task.targetedCard.symbols,
        citations,
      });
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
  let budgetExceeded = false;
  let runError: string | undefined;
  let wallClockMs = 0;
  let stats: ReturnType<AgentSession["getSessionStats"]> | undefined;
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
      noContextFiles: true,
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
    memoryInjected = entries.some(
      (e) =>
        e.type === "custom_message" &&
        e.customType === MEMORY_RECALL_CUSTOM_TYPE,
    );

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
  const verifyReason = runError
    ? `error: ${runError}`
    : budgetExceeded
      ? `budget exceeded (>${params.maxToolCalls} tool calls)`
      : verified.reason;

  return {
    taskId: task.id,
    arm,
    passed,
    verifyReason,
    steps: stats?.toolCalls ?? toolCallsSeen,
    assistantMessages: stats?.assistantMessages ?? 0,
    outputTokens: stats?.tokens.output ?? 0,
    inputTokens: stats?.tokens.input ?? 0,
    wallClockMs,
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
  const steps = runs.map((r) => r.steps);
  const outToks = runs.map((r) => r.outputTokens);
  const wallMs = runs.map((r) => r.wallClockMs);
  const meanOut =
    outToks.length > 0
      ? outToks.reduce((acc, v) => acc + v, 0) / outToks.length
      : 0;

  return {
    arm,
    tasksTotal,
    tasksPassed,
    passRate,
    medianSteps: roundTo(computePercentile(steps, 50), 2),
    meanOutputTokens: roundTo(meanOut, 2),
    p90OutputTokens: roundTo(computePercentile(outToks, 90), 2),
    medianWallClockMs: roundTo(computePercentile(wallMs, 50), 2),
    injectedTasks: runs.filter((r) => r.memoryInjected).length,
  };
}

export function formatMarkdownSummary(report: UtilityEvalReport): string {
  const fmtPct = (v: number): string => `${(v * 100).toFixed(1)}%`;
  const fmtSigned = (v: number, digits = 2, suffix = ""): string =>
    `${v >= 0 ? "+" : ""}${v.toFixed(digits)}${suffix}`;

  const lines = [
    "## 3-Arm Counterfactual Utility Summary",
    "",
    `Mode: \`${report.mode}\` | Model: \`${report.model}\` | Classifier: \`${report.classifier}\` | Tasks: \`${report.taskCount}\` | Budget: \`${report.maxToolCalls}\` tool calls`,
    "",
    "| Arm | passRate | medianSteps | meanOutputTokens | p90OutputTokens | medianWallClockMs | injectedTasks |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
  ];

  for (const arm of ARM_ORDER) {
    const s = report.arms[arm];
    lines.push(
      `| \`${s.arm}\` | ${fmtPct(s.passRate)} (${s.tasksPassed}/${s.tasksTotal}) | ${s.medianSteps.toFixed(2)} | ${s.meanOutputTokens.toFixed(1)} | ${s.p90OutputTokens.toFixed(1)} | ${s.medianWallClockMs.toFixed(1)} ms | ${s.injectedTasks}/${s.tasksTotal} |`,
    );
  }

  const d = report.targeted_vs_sham_delta;
  lines.push(
    `| **targeted_vs_sham_delta** | **${fmtSigned(d.passRate * 100, 1, " pp")}** | **${fmtSigned(d.medianSteps, 2)}** | **${fmtSigned(d.meanOutputTokens, 1)}** | **${fmtSigned(d.p90OutputTokens, 1)}** | **${fmtSigned(d.medianWallClockMs, 1, " ms")}** | — |`,
  );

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

  const tasks = options.taskFilter
    ? UTILITY_TASKS.filter((t) => t.id === options.taskFilter)
    : UTILITY_TASKS;
  if (tasks.length === 0) {
    throw new Error(`No matching task found for --task "${options.taskFilter}"`);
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
    options.dryRun || !options.classifier
      ? await startUtilityTwinServer(tasks)
      : null;
  const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-util-"));
  const runs: UtilityRunResult[] = [];

  try {
    for (const task of tasks) {
      for (const arm of ARM_ORDER) {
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

  const arms: Record<ArmName, UtilityArmSummary> = {
    none: summarizeArm(
      "none",
      runs.filter((r) => r.arm === "none"),
    ),
    sham_guardrail: summarizeArm(
      "sham_guardrail",
      runs.filter((r) => r.arm === "sham_guardrail"),
    ),
    targeted_memory: summarizeArm(
      "targeted_memory",
      runs.filter((r) => r.arm === "targeted_memory"),
    ),
  };

  const targeted = arms.targeted_memory;
  const sham = arms.sham_guardrail;
  const targeted_vs_sham_delta: TargetedVsShamDelta = {
    passRate: roundTo(targeted.passRate - sham.passRate, 4),
    medianSteps: roundTo(targeted.medianSteps - sham.medianSteps, 2),
    meanOutputTokens: roundTo(
      targeted.meanOutputTokens - sham.meanOutputTokens,
      2,
    ),
    p90OutputTokens: roundTo(
      targeted.p90OutputTokens - sham.p90OutputTokens,
      2,
    ),
    medianWallClockMs: roundTo(
      targeted.medianWallClockMs - sham.medianWallClockMs,
      2,
    ),
  };

  return {
    version: 1,
    mode: options.dryRun ? "dry-run" : "live",
    model: `${chatModel.provider}/${chatModel.model}`,
    classifier: `${classifierModel.provider}/${classifierModel.model}`,
    taskCount: tasks.length,
    maxToolCalls: options.maxToolCalls,
    arms,
    targeted_vs_sham_delta,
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
