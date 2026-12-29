#!/usr/bin/env node
/**
 * MEMREC Phase 5: Hermetic Real-Pi v1.11.0 Harness & Full-Feature E2E Verification.
 *
 * Exercises `./src/index.ts` inside the real `@earendil-works/pi-coding-agent` SDK
 * (`createAgentSession`, `DefaultResourceLoader` / `jiti`, `SessionManager`,
 * `ModelRuntime`, TypeBox tool validation) and the real `pi` CLI binary
 * (`pi -e ./src/index.ts -p ...` and `--mode json ...`) against a hermetic temp
 * sandbox + ephemeral `127.0.0.1:0` twin HTTP server (with optional `--live-classifier`).
 */
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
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
  type ExtensionError,
  type ExtensionUIContext,
  type LoadExtensionsResult,
} from "@earendil-works/pi-coding-agent";
import {
  forgetMemory,
  listEffectiveMemories,
  openSqlite,
  resolveCanonicalRepo,
  saveMemory,
  setMemoryAutoInject,
  type SqliteDatabase,
} from "../src/db.ts";
import {
  CONSUMED_HANDOFF_REL_PATH,
  HANDOFF_REL_PATH,
  PENDING_LESSONS_REL_PATH,
  readPendingLessons,
} from "../src/handoff-compaction.ts";
import {
  ASTUTE_RAG_AUTHORITY_LINE,
  ASTUTE_RAG_IGNORE_LINE,
  DECISIONS_LOG_REL_PATH,
  STALE_CITATION_PREFIX,
} from "../src/index.ts";
import {
  MEMORY_TOOL_PROMPT_GUIDELINES,
  topicKeyToSkillSlug,
} from "../src/lifecycle-tools.ts";
import { PROMPT_SCHEMA_HASH, type CalibrationRecord } from "../src/scorer.ts";
import { captureCitations } from "../src/verify.ts";
import { loadGoldenTurns, type GoldenTurnEntry } from "./calibrate.ts";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
export const PROJECT_ROOT = path.resolve(SCRIPT_DIR, "..");
export const EXTENSION_ENTRY = path.join(PROJECT_ROOT, "src", "index.ts");
export const GOLDEN_TURNS_PATH = path.join(PROJECT_ROOT, "eval", "golden-turns.json");
const CALIBRATE_SCRIPT = path.join(PROJECT_ROOT, "scripts", "calibrate.ts");
export const PI_CLI_ENTRY = path.join(
  PROJECT_ROOT,
  "node_modules",
  "@earendil-works",
  "pi-coding-agent",
  "dist",
  "bundle",
  "cli.js",
);
export const TSC_BIN = path.join(PROJECT_ROOT, "node_modules", "typescript", "bin", "tsc");

// ---------------------------------------------------------------------------
// CLI options (--live-classifier support)
// ---------------------------------------------------------------------------

interface HarnessCliOptions {
  liveClassifier: boolean;
  classifierEndpoint: string;
  classifierProvider: string;
  classifierModel: string;
  classifierApi: string;
  classifierApiKey: string;
}

function parseHarnessCliArgs(argv: readonly string[]): HarnessCliOptions {
  const opts: HarnessCliOptions = {
    liveClassifier: false,
    classifierEndpoint:
      process.env.MEMREC_CLASSIFIER_URL ?? "http://127.0.0.1:8082/v1",
    classifierProvider:
      process.env.MEMREC_CLASSIFIER_PROVIDER ?? "local-cpu-systemone",
    classifierModel:
      process.env.MEMREC_CLASSIFIER_MODEL ?? "openjev-local-cpu",
    classifierApi:
      process.env.MEMREC_CLASSIFIER_API ?? "typesafe-system-one",
    classifierApiKey:
      process.env.MEMREC_CLASSIFIER_API_KEY ??
      process.env.TYPESAFE_API_KEY ??
      process.env.OPENROUTER_API_KEY ??
      "local-cpu",
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!;
    const next = (): string => {
      const val = argv[i + 1];
      if (val === undefined) throw new Error(`Missing value for ${arg}`);
      i += 1;
      return val;
    };
    if (arg === "--live-classifier") {
      opts.liveClassifier = true;
    } else if (arg === "--classifier-endpoint") {
      opts.classifierEndpoint = next();
    } else if (arg === "--classifier-provider") {
      opts.classifierProvider = next();
    } else if (arg === "--classifier-model") {
      opts.classifierModel = next();
    } else if (arg === "--classifier-api") {
      opts.classifierApi = next();
    } else if (arg === "--classifier-api-key") {
      opts.classifierApiKey = next();
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`);
    }
  }
  return opts;
}

// ---------------------------------------------------------------------------
// Scripted Local Twin HTTP Server (`127.0.0.1:0`)
// ---------------------------------------------------------------------------

export interface ScriptedToolCall {
  id?: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface ScriptedChatReply {
  text?: string;
  toolCalls?: ScriptedToolCall[];
}

export interface CapturedChatRequest {
  model: string;
  stream?: boolean;
  messages: Array<Record<string, unknown>>;
  tools?: unknown[];
  raw: Record<string, unknown>;
}

export interface CapturedClassifierRequest {
  url: string;
  model?: string;
  state: Record<string, unknown>;
  questions: Record<string, Record<string, unknown>>;
  raw: Record<string, unknown>;
}

export interface TwinHttpServer {
  server: http.Server;
  baseUrl: string;
  port: number;
  capturedChatRequests: CapturedChatRequest[];
  capturedClassifierRequests: CapturedClassifierRequest[];
  classifierDelayMs: number;
  onClassifierRequest?: (req: CapturedClassifierRequest) => void;
  enqueueChatReply: (...replies: ScriptedChatReply[]) => void;
  clearChatQueue: () => void;
  close: () => Promise<void>;
}

function asRecord(v: unknown): Record<string, unknown> | null {
  return v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : null;
}

async function readJsonBody(req: http.IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  const raw = Buffer.concat(chunks).toString("utf8");
  return raw.trim().length > 0 ? (JSON.parse(raw) as Record<string, unknown>) : {};
}

async function sleepAbortable(ms: number, res: http.ServerResponse): Promise<boolean> {
  if (ms <= 0) return true;
  if (res.destroyed && !res.writableEnded) return false;
  return new Promise<boolean>((resolve) => {
    let settled = false;
    const finish = (ok: boolean): void => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      res.off("close", onClose);
      resolve(ok);
    };
    const onClose = (): void => {
      if (!res.writableEnded) finish(false);
    };
    const timer = setTimeout(() => finish(true), ms);
    res.once("close", onClose);
  });
}

function scoreCandidateForPrompt(
  prompt: string,
  candidate: Record<string, unknown>,
  activeFiles: readonly string[] = [],
): number {
  const topicKey = String(candidate.topic_key ?? "").toLowerCase();
  const title = String(candidate.title ?? "");
  const content = String(candidate.content ?? "");
  const pLower = prompt.toLowerCase();

  // Explicit hub distractor cards never apply unless directly named
  if (topicKey.startsWith("hub:distractor-")) {
    return 0.04;
  }

  // Conformal JIT recall for src/jit-hidden-target.ts & diagnostic stderr (H-13 Section 2)
  if (
    topicKey === "jit:hidden-target" &&
    activeFiles.some((f) => f.replaceAll("\\", "/").toLowerCase().endsWith("src/jit-hidden-target.ts"))
  ) {
    return 0.95;
  }
  if (topicKey === "jit:stderr-diag" && pLower.includes("err_ring_underflow")) {
    return 0.95;
  }

  // Drift & orphan verification prompt (H-08) — checked before generic ROCm match
  if (/\b(?:drift|orphan|anchor|deleted\s*card)\b/i.test(pLower)) {
    if (topicKey === "drift:anchor-card" || topicKey === "orphan:deleted-card") {
      return 0.92;
    }
    return 0.05;
  }

  // ROCm / WDDM / pinned DMA / GPU frame allocation paraphrase
  const isRocmPrompt =
    /\b(?:rocm|wddm|hipmalloc|pinned|dma|context\s*window|graphics\s*card|frame\s*allocation|spillover|buffer\s*cap|slow\s*aux)\b/i.test(
      pLower,
    );
  if (isRocmPrompt) {
    if (topicKey === "rocm:wddm-cap" || topicKey === "rocm:pinned-dma") {
      return 0.93;
    }
    if (topicKey === "rocm:bootstrap-test") {
      return 0.91;
    }
    return 0.06;
  }

  // Auto-mute verification prompt (H-10)
  if (/\b(?:quartz|telemetry\s*beacon|mute\s*check)\b/i.test(pLower)) {
    if (topicKey === "mute:test-card") {
      return 0.92;
    }
    return 0.05;
  }

  // Fallback token overlap against topic_key/title/content
  const cardText = `${topicKey} ${title} ${content}`.toLowerCase();
  const pTokens = new Set(
    pLower.split(/[^a-z0-9_:-]+/).filter((t) => t.length >= 4),
  );
  let overlap = 0;
  for (const tok of pTokens) {
    if (cardText.includes(tok)) overlap += 1;
  }
  return overlap >= 2 ? 0.84 : 0.05;
}

function detectPairwiseContradiction(
  a: Record<string, unknown>,
  b: Record<string, unknown>,
): { contradicts: number; duplicates: number } {
  const textA = `${String(a.title ?? "")} ${String(a.content ?? "")}`.toLowerCase();
  const textB = `${String(b.title ?? "")} ${String(b.content ?? "")}`.toLowerCase();

  // Incompatible `-c <N>` numeric flag values (e.g., `-c 65536` vs `-c 131072`)
  const ctxA = textA.match(/-c\s+(\d{4,7})/);
  const ctxB = textB.match(/-c\s+(\d{4,7})/);
  if (ctxA && ctxB && ctxA[1] !== ctxB[1]) {
    return { contradicts: 0.95, duplicates: 0.06 };
  }
  // Opposite prescriptions on same flag/limit
  if (
    (textA.includes("avoid") && textB.includes("always")) ||
    (textB.includes("avoid") && textA.includes("always"))
  ) {
    if (textA.includes("rocm") && textB.includes("rocm")) {
      return { contradicts: 0.91, duplicates: 0.07 };
    }
  }
  return { contradicts: 0.05, duplicates: 0.06 };
}

function isCompactionSummaryChatRequest(messages: Array<Record<string, unknown>>): boolean {
  const joined = messages
    .map((m) => (typeof m.content === "string" ? m.content : JSON.stringify(m.content ?? "")))
    .join("\n");
  return (
    joined.includes("conversation into a structured summary") ||
    joined.includes("## Goal") && joined.includes("Checkpoint") ||
    joined.includes("summariz") && joined.includes("<conversation>")
  );
}

export async function startTwinHttpServer(
  goldenTurns: readonly GoldenTurnEntry[],
  liveProxy?: { endpoint: string; apiKey: string },
): Promise<TwinHttpServer> {
  // Index golden-turns.json by normalized prompt for crisp, deterministic
  // 202-turn Mondrian calibration in H-03.
  const goldenByPrompt = new Map<string, GoldenTurnEntry>();
  for (const turn of goldenTurns) {
    goldenByPrompt.set(turn.prompt.trim().toLowerCase(), turn);
  }

  const capturedChatRequests: CapturedChatRequest[] = [];
  const capturedClassifierRequests: CapturedClassifierRequest[] = [];
  const chatReplyQueue: ScriptedChatReply[] = [];
  let toolCallSeq = 1;

  const twin: TwinHttpServer = {
    server: null as unknown as http.Server,
    baseUrl: "",
    port: 0,
    capturedChatRequests,
    capturedClassifierRequests,
    classifierDelayMs: 0,
    enqueueChatReply: (...replies: ScriptedChatReply[]) => {
      chatReplyQueue.push(...replies);
    },
    clearChatQueue: () => {
      chatReplyQueue.length = 0;
    },
    close: async () => {
      await new Promise<void>((resolve) => {
        twin.server.closeAllConnections?.();
        twin.server.close(() => resolve());
      });
    },
  };

  const server = http.createServer(async (req, res) => {
    const urlPath = (req.url ?? "/").split("?")[0]!;
    try {
      if (req.method === "POST" && (urlPath === "/v1/chat/completions" || urlPath === "/chat/completions")) {
        const body = await readJsonBody(req);
        const messages = Array.isArray(body.messages)
          ? (body.messages as Array<Record<string, unknown>>)
          : [];
        const cloned = structuredClone(body);
        capturedChatRequests.push({
          model: String(body.model ?? "twin-coder-1"),
          stream: Boolean(body.stream),
          messages: structuredClone(messages),
          tools: Array.isArray(body.tools) ? structuredClone(body.tools) : undefined,
          raw: cloned,
        });

        let reply: ScriptedChatReply;
        if (isCompactionSummaryChatRequest(messages)) {
          reply = {
            text: "## Goal\nContinue debugging and verification.\n\n## Progress\nCompleted earlier tool steps and verified fix.\n\n## Next Steps\nProceed with remaining checks.",
          };
        } else {
          reply = chatReplyQueue.shift() ?? { text: "Acknowledged." };
        }

        const completionId = `chatcmpl-twin-${Date.now()}-${capturedChatRequests.length}`;
        const modelId = String(body.model ?? "twin-coder-1");
        const created = Math.floor(Date.now() / 1000);
        const toolCalls = (reply.toolCalls ?? []).map((tc, index) => ({
          index,
          id: tc.id ?? `call_twin_${toolCallSeq++}`,
          type: "function",
          function: {
            name: tc.name,
            arguments: JSON.stringify(tc.arguments),
          },
        }));
        const finishReason = toolCalls.length > 0 ? "tool_calls" : "stop";
        const usage = {
          prompt_tokens: 180,
          completion_tokens: 24,
          total_tokens: 204,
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
          if (reply.text && reply.text.length > 0) {
            sendChunk({
              id: completionId,
              object: "chat.completion.chunk",
              created,
              model: modelId,
              choices: [
                {
                  index: 0,
                  delta: { role: "assistant", content: reply.text },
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
                  delta: {
                    role: "assistant",
                    tool_calls: toolCalls,
                  },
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
            choices: [
              {
                index: 0,
                delta: {},
                finish_reason: finishReason,
              },
            ],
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
                    content: reply.text ?? null,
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
        const captured: CapturedClassifierRequest = {
          url: urlPath,
          model: typeof body.model === "string" ? body.model : undefined,
          state: structuredClone(state),
          questions: structuredClone(questions) as Record<string, Record<string, unknown>>,
          raw: structuredClone(body),
        };
        capturedClassifierRequests.push(captured);
        twin.onClassifierRequest?.(captured);

        // Pass-through proxy to live classifier while keeping full request capture
        // (skip proxy for twin-systemone-1 used by H-12d timeout fail-open check)
        if (liveProxy && captured.model !== "twin-systemone-1") {
          const upstreamUrl = `${liveProxy.endpoint.replace(/\/+$/u, "")}/systemone`;
          const headers: Record<string, string> = { "content-type": "application/json" };
          if (liveProxy.apiKey) headers.authorization = `Bearer ${liveProxy.apiKey}`;
          const controller = new AbortController();
          const onClose = () => {
            if (!res.writableEnded) controller.abort();
          };
          if (res.destroyed && !res.writableEnded) {
            controller.abort();
          } else {
            res.once("close", onClose);
          }
          try {
            const upstream = await fetch(upstreamUrl, {
              method: "POST",
              headers,
              body: JSON.stringify(body),
              signal: controller.signal,
            });
            const text = await upstream.text();
            if (!res.destroyed) {
              res.writeHead(upstream.status, {
                "content-type": upstream.headers.get("content-type") ?? "application/json",
              });
              res.end(text);
            }
          } catch (err) {
            if (!res.destroyed) {
              res.writeHead(502, { "content-type": "application/json" });
              res.end(JSON.stringify({ error: String(err) }));
            }
          } finally {
            res.off("close", onClose);
          }
          return;
        }

        const stillOpen = await sleepAbortable(twin.classifierDelayMs, res);
        if (!stillOpen || res.destroyed) return;

        const answers: Record<string, { type: "noul"; noul: number }> = {};

        // Case 1: Compaction lesson gate (`worth_staging`)
        if ("worth_staging" in questions) {
          const evidenceType = String(state.evidence_type ?? "");
          const failedCmd = String(state.failed_command ?? "").trim();
          const worth =
            (evidenceType === "fail_edit_pass" ||
              evidenceType === "verified_dead_end") &&
            failedCmd.length > 0
              ? 0.92
              : 0.08;
          answers.worth_staging = { type: "noul", noul: worth };
        }
        // Case 2: Doctor pairwise conflict/duplicate audit (`pairs.p<K>`)
        else if (asRecord(state.pairs)) {
          const pairs = asRecord(state.pairs)!;
          for (const [slot, rawPair] of Object.entries(pairs)) {
            const pair = asRecord(rawPair);
            const a = asRecord(pair?.a) ?? {};
            const b = asRecord(pair?.b) ?? {};
            const scored = detectPairwiseContradiction(a, b);
            if (`${slot}_contradicts` in questions) {
              answers[`${slot}_contradicts`] = {
                type: "noul",
                noul: scored.contradicts,
              };
            }
            if (`${slot}_duplicates` in questions) {
              answers[`${slot}_duplicates`] = {
                type: "noul",
                noul: scored.duplicates,
              };
            }
          }
        }
        // Case 3: Stage-2 recall gate (`needs_memory` + `c<N>`)
        else {
          const prompt = String(state.prompt ?? "");
          const activeFiles = Array.isArray(state.active_files)
            ? state.active_files.filter((x): x is string => typeof x === "string")
            : [];
          const cands = asRecord(state.candidates) ?? {};
          const golden = goldenByPrompt.get(prompt.trim().toLowerCase());

          let maxCandScore = 0;
          for (const qid of Object.keys(questions)) {
            if (qid === "needs_memory") continue;
            const cand = asRecord(cands[qid]) ?? {};
            let prob: number;
            if (golden) {
              const tk = String(cand.topic_key ?? "");
              const isExpected = golden.expectedPositiveKeys.includes(tk);
              prob = isExpected ? 0.91 : 0.06;
            } else {
              prob = scoreCandidateForPrompt(prompt, cand, activeFiles);
            }
            if (prob > maxCandScore) maxCandScore = prob;
            answers[qid] = { type: "noul", noul: prob };
          }
          if ("needs_memory" in questions) {
            const gateProb = golden
              ? golden.expectedPositiveKeys.length > 0
                ? 0.93
                : 0.07
              : maxCandScore >= 0.7
                ? 0.93
                : 0.07;
            answers.needs_memory = { type: "noul", noul: gateProb };
          }
        }

        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            id: `sys1-twin-${capturedClassifierRequests.length}`,
            answers,
            usage: { input_tokens: 120, output_tokens: 4 },
          }),
        );
        return;
      }

      res.writeHead(404, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: `Unhandled twin route: ${req.method} ${urlPath}` }));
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
  twin.server = server;
  twin.port = addr.port;
  twin.baseUrl = `http://127.0.0.1:${addr.port}/v1`;
  return twin;
}

// ---------------------------------------------------------------------------
// Real Pi SDK Session Wrapper (zero mockPi stubs)
// ---------------------------------------------------------------------------

export interface RealPiSessionHandle {
  session: AgentSession;
  extensionsResult: LoadExtensionsResult;
  notifications: Array<{ message: string; type?: string }>;
  statuses: Map<string, string | undefined>;
  extensionErrors: ExtensionError[];
  dispose: () => Promise<void>;
}

export interface OpenRealPiSessionOptions {
  cwd: string;
  agentDir: string;
  sessionManager?: SessionManager;
  mode?: "tui" | "rpc" | "json" | "print";
  extensionPaths?: readonly string[];
}

const activeSessions = new Set<RealPiSessionHandle>();

export async function disposeAllActiveRealPiSessions(): Promise<void> {
  for (const handle of [...activeSessions]) {
    try {
      await handle.dispose();
    } catch {
      // ignore disposal errors during teardown
    }
  }
}

export function createCaptureUIContext(
  notifications: Array<{ message: string; type?: string }>,
  statuses: Map<string, string | undefined>,
): ExtensionUIContext {
  const noop = (): void => {};
  return {
    select: async () => undefined,
    confirm: async () => false,
    input: async () => undefined,
    notify: (message: string, type?: "info" | "warning" | "error") => {
      notifications.push({ message, type });
    },
    onTerminalInput: () => noop,
    setStatus: (key: string, text: string | undefined) => {
      statuses.set(key, text);
    },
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
    setEditorText: noop,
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

export async function openRealPiSession(opts: OpenRealPiSessionOptions): Promise<RealPiSessionHandle> {
  const settingsManager = SettingsManager.create(opts.cwd, opts.agentDir);
  const modelRuntime = await ModelRuntime.create({
    authPath: path.join(opts.agentDir, "auth.json"),
    modelsPath: path.join(opts.agentDir, "models.json"),
  });
  await modelRuntime.refresh({ allowNetwork: false });

  const resourceLoader = new DefaultResourceLoader({
    cwd: opts.cwd,
    agentDir: opts.agentDir,
    settingsManager,
    noExtensions: true,
    additionalExtensionPaths: opts.extensionPaths ? [...opts.extensionPaths] : [EXTENSION_ENTRY],
  });
  await resourceLoader.reload();

  const created = await createAgentSession({
    cwd: opts.cwd,
    agentDir: opts.agentDir,
    modelRuntime,
    settingsManager,
    resourceLoader,
    sessionManager: opts.sessionManager ?? SessionManager.inMemory(opts.cwd),
  });

  const notifications: Array<{ message: string; type?: string }> = [];
  const statuses = new Map<string, string | undefined>();
  const extensionErrors: ExtensionError[] = [];

  await created.session.bindExtensions({
    mode: opts.mode ?? "tui",
    uiContext: createCaptureUIContext(notifications, statuses),
    onError: (err) => {
      extensionErrors.push(err);
    },
  });

  let disposed = false;
  const handle: RealPiSessionHandle = {
    session: created.session,
    extensionsResult: created.extensionsResult,
    notifications,
    statuses,
    extensionErrors,
    dispose: async () => {
      if (disposed) return;
      disposed = true;
      activeSessions.delete(handle);
      try {
        if (created.session.extensionRunner.hasHandlers("session_shutdown")) {
          await created.session.extensionRunner.emit({
            type: "session_shutdown",
            reason: "quit",
          });
        }
      } finally {
        created.session.dispose();
      }
    },
  };
  activeSessions.add(handle);
  return handle;
}

// ---------------------------------------------------------------------------
// Sandbox Provisioning & Helpers
// ---------------------------------------------------------------------------

export function git(cwd: string, args: string[]): string {
  return execFileSync("git", args, {
    cwd,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  }).trim();
}

export async function runChildProcess(
  command: string,
  args: readonly string[],
  options: {
    cwd: string;
    env: NodeJS.ProcessEnv;
    timeoutMs?: number;
  },
): Promise<{ status: number; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const detached = process.platform !== "win32";
    const child = spawn(command, [...args], {
      cwd: options.cwd,
      env: options.env,
      stdio: ["ignore", "pipe", "pipe"],
      detached,
    });
    let stdout = "";
    let stderr = "";
    let settled = false;
    let timedOut = false;
    const finish = (code: number): void => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      if (timedOut) {
        resolve({
          status: -1,
          stdout,
          stderr: `${stderr}\n[timed out after ${options.timeoutMs}ms]`.trim(),
        });
        return;
      }
      resolve({ status: code, stdout, stderr });
    };
    child.stdout?.on("data", (chunk: Buffer) => {
      stdout += chunk.toString("utf8");
    });
    child.stderr?.on("data", (chunk: Buffer) => {
      stderr += chunk.toString("utf8");
    });
    const timer =
      options.timeoutMs && options.timeoutMs > 0
        ? setTimeout(() => {
            timedOut = true;
            if (process.platform === "win32" && child.pid) {
              try {
                execFileSync("taskkill", ["/F", "/T", "/PID", String(child.pid)], {
                  stdio: "ignore",
                });
              } catch {
                try {
                  child.kill("SIGKILL");
                } catch {
                  // ignore already-exited process
                }
              }
            } else if (detached && child.pid) {
              try {
                process.kill(-child.pid, "SIGKILL");
              } catch {
                try {
                  child.kill("SIGKILL");
                } catch {
                  // ignore already-exited process
                }
              }
            } else {
              child.kill("SIGTERM");
            }
            child.stdout?.destroy();
            child.stderr?.destroy();
            finish(-1);
          }, options.timeoutMs)
        : undefined;
    child.once("error", (err) => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      reject(err);
    });
    child.once("close", (code) => {
      finish(code ?? -1);
    });
  });
}

export function writeJson(filePath: string, data: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, `${JSON.stringify(data, null, 2)}\n`, "utf8");
}

function serializeChatMessages(req: CapturedChatRequest): string {
  return JSON.stringify(req.messages);
}

function extractSystemMessageText(req: CapturedChatRequest): string {
  const sys = req.messages.find(
    (m) => m.role === "system" || m.role === "developer",
  );
  if (!sys) return "";
  return typeof sys.content === "string" ? sys.content : JSON.stringify(sys.content);
}

function readLastDecisionTrace(repoRoot: string): Record<string, unknown> {
  const p = path.join(repoRoot, DECISIONS_LOG_REL_PATH);
  assert.ok(fs.existsSync(p), `Expected decision trace file at ${p}`);
  const lines = fs
    .readFileSync(p, "utf8")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  assert.ok(lines.length > 0, `Decision trace ${p} is empty`);
  return JSON.parse(lines[lines.length - 1]!) as Record<string, unknown>;
}

export function readSqliteAndClose<T>(
  repoRoot: string,
  fn: (db: SqliteDatabase) => T,
): T {
  const dbPath = path.join(repoRoot, ".pi", "memory.sqlite");
  const db = openSqlite(dbPath);
  try {
    return fn(db);
  } finally {
    db.close();
  }
}

export function deleteSqliteFiles(repoRoot: string): void {
  const base = path.join(repoRoot, ".pi", "memory.sqlite");
  for (const suffix of ["", "-wal", "-shm"]) {
    const p = `${base}${suffix}`;
    if (fs.existsSync(p)) {
      fs.unlinkSync(p);
    }
  }
}

export function writeMemrecProjectConfig(
  repoRoot: string,
  classifier: {
    provider: string;
    model: string;
    timeoutMs?: number;
    conflictTimeoutMs?: number;
    compactionTimeoutMs?: number;
    temperature?: number;
  },
  overrides: Record<string, unknown> = {},
): void {
  writeJson(path.join(repoRoot, ".pi", "memory-recommender.json"), {
    mode: "enforce",
    maxInject: 2,
    alpha: 0.05,
    minAuroc: 0.75,
    stage1Limit: 12,
    classifier: {
      provider: classifier.provider,
      model: classifier.model,
      timeoutMs: classifier.timeoutMs ?? 350,
      conflictTimeoutMs: classifier.conflictTimeoutMs ?? 800,
      compactionTimeoutMs: classifier.compactionTimeoutMs ?? 300,
      temperature: classifier.temperature ?? 0,
    },
    ...overrides,
  });
}

function auditSrcImports(srcDir: string, allowedPeers: ReadonlySet<string>): {
  fileCount: number;
  runtimeSpecifiers: string[];
  violations: string[];
} {
  const files = fs
    .readdirSync(srcDir)
    .filter((f) => f.endsWith(".ts"))
    .sort();
  const runtimeSpecifiers: string[] = [];
  const violations: string[] = [];

  // Match static ESM imports (excluding `import type ...`), dynamic `import("...")`,
  // `require("...")`, and runtime `export ... from "..."` re-exports
  const staticImportRe =
    /^\s*import\s+(?!type\b)(?:[\s\S]*?\s+from\s+)?["']([^"']+)["']/gm;
  const reExportRe =
    /^\s*export\s+(?!type\b)(?:\*|\{[\s\S]*?\})\s+from\s+["']([^"']+)["']/gm;
  const dynamicImportRe = /\bimport\(\s*["']([^"']+)["']\s*\)/g;
  const requireCallRe = /\b(?:require|createRequire\([^)]*\))\(\s*["']([^"']+)["']\s*\)/g;

  const checkSpecifier = (file: string, spec: string): void => {
    runtimeSpecifiers.push(`${file}: ${spec}`);
    if (spec.startsWith("node:") || spec.startsWith("bun:")) return;
    if ((spec.startsWith("./") || spec.startsWith("../")) && spec.endsWith(".ts")) {
      return;
    }
    if (allowedPeers.has(spec)) return;
    // Also allow subpath imports of declared peerDependencies (e.g. `@earendil-works/pi-ai/...`)
    for (const peer of allowedPeers) {
      if (spec.startsWith(`${peer}/`)) return;
    }
    violations.push(`${file} imports disallowed runtime specifier "${spec}"`);
  };

  for (const file of files) {
    const content = fs.readFileSync(path.join(srcDir, file), "utf8");
    for (const re of [staticImportRe, reExportRe, dynamicImportRe, requireCallRe]) {
      for (const m of content.matchAll(re)) {
        const spec = m[1];
        if (spec) checkSpecifier(file, spec);
      }
    }
  }
  return { fileCount: files.length, runtimeSpecifiers, violations };
}

// ---------------------------------------------------------------------------
// Scorecard runner
// ---------------------------------------------------------------------------

interface CheckRow {
  id: string;
  latencyMs: number;
  metric: string;
  status: "PASS" | "FAIL";
}

async function main(): Promise<void> {
  const cliOpts = parseHarnessCliArgs(process.argv.slice(2));
  const suiteStart = performance.now();
  const scorecard: CheckRow[] = [];

  const savedEnv = {
    HOME: process.env.HOME,
    USERPROFILE: process.env.USERPROFILE,
    PI_CODING_AGENT_DIR: process.env.PI_CODING_AGENT_DIR,
    PI_SKIP_VERSION_CHECK: process.env.PI_SKIP_VERSION_CHECK,
  };

  const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-memrec-e2e-"));
  const homeDir = path.join(tempRoot, "home");
  const agentDir = path.join(homeDir, ".pi", "agent");
  const repoMain = path.join(tempRoot, "repo-main");
  const repoWorktree = path.join(tempRoot, "repo-worktree");
  const repoWorktreeSubdir = path.join(repoWorktree, "subdir");

  let twin: TwinHttpServer | null = null;

  const runCheck = async (
    id: string,
    fn: () => Promise<string>,
  ): Promise<void> => {
    const t0 = performance.now();
    try {
      const metric = await fn();
      const latencyMs = Math.round(performance.now() - t0);
      scorecard.push({ id, latencyMs, metric, status: "PASS" });
      console.log(`[PASS] ${id} (${latencyMs} ms) — ${metric}`);
    } catch (err) {
      const latencyMs = Math.round(performance.now() - t0);
      const msg = err instanceof Error ? err.stack ?? err.message : String(err);
      scorecard.push({ id, latencyMs, metric: msg.split("\n")[0] ?? "FAIL", status: "FAIL" });
      console.error(`[FAIL] ${id} (${latencyMs} ms)\n${msg}`);
      throw err;
    }
  };

  try {
    // 1. Hermetic env isolation (zero touch on real home dir or :8081 GPU)
    fs.mkdirSync(agentDir, { recursive: true });
    fs.mkdirSync(repoMain, { recursive: true });
    process.env.HOME = homeDir;
    process.env.USERPROFILE = homeDir;
    process.env.PI_CODING_AGENT_DIR = agentDir;
    process.env.PI_SKIP_VERSION_CHECK = "1";

    const sandboxEnv: NodeJS.ProcessEnv = {
      ...process.env,
      HOME: homeDir,
      USERPROFILE: homeDir,
      PI_CODING_AGENT_DIR: agentDir,
      PI_SKIP_VERSION_CHECK: "1",
    };

    // 2. Start ephemeral 127.0.0.1:0 twin HTTP server
    const goldenTurns = loadGoldenTurns(GOLDEN_TURNS_PATH);
    const useLiveProxy =
      cliOpts.liveClassifier && cliOpts.classifierApi === "typesafe-system-one";
    twin = await startTwinHttpServer(
      goldenTurns,
      useLiveProxy
        ? { endpoint: cliOpts.classifierEndpoint, apiKey: cliOpts.classifierApiKey }
        : undefined,
    );

    const activeClassifier = cliOpts.liveClassifier
      ? {
          endpoint: useLiveProxy ? twin.baseUrl : cliOpts.classifierEndpoint,
          provider: cliOpts.classifierProvider,
          model: cliOpts.classifierModel,
          api: cliOpts.classifierApi,
          apiKey: cliOpts.classifierApiKey,
          timeoutMs: 5000,
          conflictTimeoutMs: 5000,
          compactionTimeoutMs: 5000,
        }
      : {
          endpoint: twin.baseUrl,
          provider: "twin-classifier",
          model: "twin-systemone-1",
          api: "typesafe-system-one",
          apiKey: "twin-cls-key",
        };

    // 3. Provision sandbox agentDir (models.json, settings.json, trust.json)
    writeJson(path.join(agentDir, "trust.json"), {
      [fs.realpathSync(tempRoot)]: true,
    });
    writeJson(path.join(agentDir, "settings.json"), {
      defaultProvider: "twin-chat",
      defaultModel: "twin-coder-1",
      compaction: {
        enabled: true,
        keepRecentTokens: 1,
        reserveTokens: 0,
      },
    });
    writeJson(path.join(agentDir, "models.json"), {
      providers: {
        "twin-chat": {
          name: "Twin Ephemeral Chat Server",
          baseUrl: twin.baseUrl,
          apiKey: "twin-chat-key",
          models: [
            {
              type: "chat",
              id: "twin-coder-1",
              name: "Twin Coder 1",
              api: "openai-completions",
              reasoning: false,
              input: ["text"],
              contextWindow: 128000,
              maxTokens: 4096,
              cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
            },
          ],
        },
        "twin-classifier": {
          name: "Twin Ephemeral Classifier",
          baseUrl: twin.baseUrl,
          apiKey: "twin-cls-key",
          models: [
            {
              type: "classifier",
              id: "twin-systemone-1",
              name: "Twin System One Classifier",
              api: "typesafe-system-one",
              input: ["text"],
              contextWindow: 16384,
              cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
            },
          ],
        },
        ...(activeClassifier.provider !== "twin-classifier"
          ? {
              [activeClassifier.provider]: {
                name: "Sandbox Classifier Provider",
                baseUrl: activeClassifier.endpoint,
                apiKey: activeClassifier.apiKey,
                models: [
                  {
                    type: "classifier",
                    id: activeClassifier.model,
                    name: "Sandbox System One Classifier",
                    api: activeClassifier.api,
                    input: ["text"],
                    contextWindow: 16384,
                    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
                  },
                ],
              },
            }
          : {}),
      },
    });

    // 4. Provision git repo-main + linked repo-worktree
    git(repoMain, ["init"]);
    git(repoMain, ["config", "user.name", "Memrec Test"]);
    git(repoMain, ["config", "user.email", "memrec-test@example.invalid"]);

    writeJson(path.join(repoMain, "package.json"), {
      name: "sandbox-rocm-repo",
      version: "0.0.1",
      scripts: {
        "test:gpu": "node scripts/run-gpu-tests.mjs --rocm-safe",
      },
    });
    fs.mkdirSync(path.join(repoMain, "src"), { recursive: true });
    fs.writeFileSync(
      path.join(repoMain, "src", "rocm-loader.ts"),
      "export const PINNED_WDDM_CAP_MB = 4096;\nexport const CTX_SIZE = 65536;\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(repoMain, "src", "dma-ring.ts"),
      "export const DMA_POOL_ALIGN = 256;\nexport const RING_SLOTS = 8;\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(repoMain, "src", "orphan-target.ts"),
      "export const TEMP_SHIM_V1 = true;\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(repoMain, "src", "app.ts"),
      "export function bootApp(): string {\n  return \"v1\";\n}\n",
      "utf8",
    );
    for (let i = 1; i <= 12; i += 1) {
      const idx = String(i).padStart(2, "0");
      fs.writeFileSync(
        path.join(repoMain, "src", `lint-${idx}.ts`),
        `export const LINT_${idx} = ${i};\n`,
        "utf8",
      );
    }
    git(repoMain, ["add", "."]);
    git(repoMain, ["commit", "-m", "chore: initial sandbox scaffold"]);

    // Focused 2-file ROCm fix commit (should pass RepoMem specificity filter)
    fs.writeFileSync(
      path.join(repoMain, "src", "rocm-loader.ts"),
      "const PINNED_WDDM_CAP_MB = 4096;\nexport const CTX_SIZE = 65536;\nexport { PINNED_WDDM_CAP_MB };\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(repoMain, "src", "dma-ring.ts"),
      "export const DMA_POOL_ALIGN = 256;\nexport const RING_SLOTS = 16;\n",
      "utf8",
    );
    git(repoMain, ["add", "src/rocm-loader.ts", "src/dma-ring.ts"]);
    git(repoMain, [
      "commit",
      "-m",
      "fix: cap ROCm WDDM pinned buffer to avoid hipMalloc OOM",
    ]);

    // Noisy 12-file lint sweep commit (should be rejected by RepoMem filter)
    for (let i = 1; i <= 12; i += 1) {
      const idx = String(i).padStart(2, "0");
      fs.writeFileSync(
        path.join(repoMain, "src", `lint-${idx}.ts`),
        `export const LINT_${idx} = ${i + 100};\n`,
        "utf8",
      );
    }
    git(repoMain, ["add", "."]);
    git(repoMain, ["commit", "-m", "fix lint"]);

    // Linked worktree
    git(repoMain, ["worktree", "add", repoWorktree, "-b", "feature-wt"]);
    fs.mkdirSync(repoWorktreeSubdir, { recursive: true });

    writeMemrecProjectConfig(repoMain, activeClassifier);

    const serverTwin = twin;
    const { repoId: mainRepoId } = resolveCanonicalRepo(repoMain);

    // =========================================================================
    // H-01: Production Packaging & jiti Cold Load (INV-1)
    // =========================================================================
    await runCheck("H-01", async () => {
      const pkg = JSON.parse(
        fs.readFileSync(path.join(PROJECT_ROOT, "package.json"), "utf8"),
      ) as {
        dependencies?: Record<string, string>;
        peerDependencies?: Record<string, string>;
      };
      assert.deepStrictEqual(
        pkg.dependencies ?? {},
        {},
        "package.json dependencies must equal {}",
      );

      const tsconfig = JSON.parse(
        fs.readFileSync(path.join(PROJECT_ROOT, "tsconfig.json"), "utf8"),
      ) as { compilerOptions?: { erasableSyntaxOnly?: boolean } };
      assert.strictEqual(
        tsconfig.compilerOptions?.erasableSyntaxOnly,
        true,
        "tsconfig.json must set erasableSyntaxOnly: true",
      );

      execFileSync(process.execPath, [TSC_BIN, "--noEmit"], {
        cwd: PROJECT_ROOT,
        stdio: "pipe",
      });

      const allowedPeers = new Set(Object.keys(pkg.peerDependencies ?? {}));
      const importAudit = auditSrcImports(
        path.join(PROJECT_ROOT, "src"),
        allowedPeers,
      );
      assert.deepStrictEqual(
        importAudit.violations,
        [],
        `Disallowed runtime imports in src/: ${importAudit.violations.join("; ")}`,
      );

      const handle = await openRealPiSession({
        cwd: repoMain,
        agentDir,
      });
      try {
        assert.deepStrictEqual(
          handle.extensionsResult.errors,
          [],
          `jiti extension load errors: ${JSON.stringify(handle.extensionsResult.errors)}`,
        );
        assert.deepStrictEqual(
          handle.extensionErrors,
          [],
          `runtime extension errors: ${JSON.stringify(handle.extensionErrors)}`,
        );

        const memTool = handle.session.getToolDefinition("memory");
        assert.ok(memTool, "memory tool must be registered in real AgentSession");
        assert.ok(
          memTool.parameters && typeof memTool.parameters === "object",
          "memory tool must expose TypeBox/JSON-Schema parameters",
        );

        const registeredCmds = handle.session.extensionRunner
          .getRegisteredCommands()
          .map((c) => c.invocationName);
        assert.ok(
          registeredCmds.includes("memrec"),
          `/memrec command must be registered (found: ${registeredCmds.join(", ")})`,
        );

        return `deps={}, tsc ok, ${importAudit.fileCount} src files audited (0 violations), jiti 0 errors, memory tool + /memrec command registered`;
      } finally {
        await handle.dispose();
      }
    });

    // =========================================================================
    // H-02: CLI Subprocess Headless Guards (-p & --mode json)
    // =========================================================================
    await runCheck("H-02", async () => {
      assert.ok(
        fs.existsSync(PI_CLI_ENTRY),
        `Real Pi CLI entry missing at ${PI_CLI_ENTRY}`,
      );
      const calPath = path.join(repoMain, ".pi", "memory-calibration.json");
      const tracePath = path.join(repoMain, DECISIONS_LOG_REL_PATH);
      const headlessMd = path.join(repoMain, ".pi", "memories", "rocm-headless-guard.md");
      if (fs.existsSync(tracePath)) fs.unlinkSync(tracePath);

      readSqliteAndClose(repoMain, (db) => {
        saveMemory(db, {
          repoId: mainRepoId,
          repoRoot: repoMain,
          scope: "repo",
          topicKey: "rocm:headless-guard",
          kind: "constraint",
          title: "Cap ROCm WDDM buffer in headless guard test",
          content:
            "When adjusting ROCm WDDM buffer caps: avoid unbounded allocations -> instead cap at 4096 MB to avoid hipMalloc OOM.",
          symbols: ["PINNED_WDDM_CAP_MB", "hipMalloc"],
        });
      });
      const headlessCal: CalibrationRecord = {
        provider: "twin-classifier",
        model: "twin-systemone-1",
        promptSchemaHash: PROMPT_SCHEMA_HASH,
        alpha: 0.05,
        nNegTurns: 39,
        nPosTurns: 11,
        gateThreshold: 0.55,
        candidateThreshold: 0.55,
        auroc: 0.94,
        empiricalTurnFwer: 0,
        conformalTurnRiskBound: 0.025,
        turnRecallAtThreshold: 0.91,
        calibratedAt: new Date().toISOString(),
      };
      writeJson(calPath, headlessCal);
      writeMemrecProjectConfig(repoMain, {
        provider: "twin-classifier",
        model: "twin-systemone-1",
      });

      const chatBefore = serverTwin.capturedChatRequests.length;
      const clsBefore = serverTwin.capturedClassifierRequests.length;

      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          { text: "pong-print" },
          { text: "pong-json" },
          { text: "rocm-print" },
          { text: "rocm-json" },
        );

        const runCli = (args: string[]) =>
          runChildProcess(process.execPath, [PI_CLI_ENTRY, ...args], {
            cwd: repoMain,
            env: sandboxEnv,
            timeoutMs: 15000,
          });

        const invocations: Array<{ label: string; args: string[] }> = [
          { label: "pi -p ping", args: ["-e", EXTENSION_ENTRY, "-p", "ping"] },
          { label: "pi --mode json ping", args: ["-e", EXTENSION_ENTRY, "--mode", "json", "ping"] },
          {
            label: "pi -p non-tier0",
            args: ["-e", EXTENSION_ENTRY, "-p", "Adjust ROCm WDDM buffer cap"],
          },
          {
            label: "pi --mode json non-tier0",
            args: ["-e", EXTENSION_ENTRY, "--mode", "json", "Adjust ROCm WDDM buffer cap"],
          },
        ];

        for (const inv of invocations) {
          const res = await runCli(inv.args);
          assert.strictEqual(
            res.status,
            0,
            `${inv.label} failed (status=${res.status}): ${res.stderr}`,
          );
        }

        const newClsCalls = serverTwin.capturedClassifierRequests.length - clsBefore;
        assert.strictEqual(
          newClsCalls,
          0,
          `Expected 0 classifier calls in headless CLI modes, got ${newClsCalls}`,
        );

        const newChats = serverTwin.capturedChatRequests.slice(chatBefore);
        assert.ok(
          newChats.length >= 4,
          `Expected >= 4 chat calls from -p and --mode json runs, got ${newChats.length}`,
        );
        for (const req of newChats) {
          const serialized = serializeChatMessages(req);
          assert.ok(
            !serialized.includes("<recalled_memories"),
            "Headless CLI must inject 0 <recalled_memories> blocks",
          );
        }

        assert.strictEqual(
          fs.existsSync(tracePath),
          false,
          `Headless CLI must not write decision trace ${tracePath}`,
        );

        return `4 CLI runs (-p & --mode json, Tier-0 + calibrated card-match) exit=0, 0 classifier calls, 0 <recalled_memories>, 0 traces`;
      } finally {
        if (fs.existsSync(headlessMd)) fs.unlinkSync(headlessMd);
        deleteSqliteFiles(repoMain);
        if (fs.existsSync(calPath)) fs.unlinkSync(calPath);
        if (fs.existsSync(tracePath)) fs.unlinkSync(tracePath);
        writeMemrecProjectConfig(repoMain, activeClassifier);
      }
    });

    // =========================================================================
    // H-03: Shadow Default -> 202-Turn Mondrian Conformal Calibration -> Config-Shift Lock
    // =========================================================================
    await runCheck("H-03", async () => {
      // Seed one matching repo card before calibration exists
      readSqliteAndClose(repoMain, (db) => {
        saveMemory(db, {
          repoId: mainRepoId,
          repoRoot: repoMain,
          scope: "repo",
          topicKey: "rocm:bootstrap-test",
          kind: "constraint",
          title: "Cap ROCm WDDM pinned buffer to prevent hipMalloc OOM",
          content:
            "When allocating ROCm WDDM pinned buffers on Windows: avoid exceeding 4096 MB -> instead cap pinned buffer allocations at 4096 MB to prevent hipMalloc OOM.",
          symbols: ["PINNED_WDDM_CAP_MB", "hipMalloc"],
        });
      });

      const calPath = path.join(repoMain, ".pi", "memory-calibration.json");
      if (fs.existsSync(calPath)) fs.unlinkSync(calPath);

      // 1. Uncalibrated shadow observe default
      const observeSession = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        const chatBefore = serverTwin.capturedChatRequests.length;
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply({ text: "Observe mode checked." });
        await observeSession.session.prompt(
          "Adjust the ROCm WDDM pinned buffer cap to avoid hipMalloc OOM",
        );
        const trace = readLastDecisionTrace(repoMain);
        assert.strictEqual(
          trace.mode,
          "observe",
          `Uncalibrated session must log mode: "observe" (got ${String(trace.mode)})`,
        );
        const newChats = serverTwin.capturedChatRequests.slice(chatBefore);
        assert.strictEqual(newChats.length, 1);
        assert.ok(
          !serializeChatMessages(newChats[0]!).includes("<recalled_memories"),
          "Uncalibrated observe mode must inject 0 <recalled_memories>",
        );
      } finally {
        await observeSession.dispose();
      }

      // 2. Run scripts/calibrate.ts over all 202 golden turns
      const calCmd = await runChildProcess(
        process.execPath,
        [
          CALIBRATE_SCRIPT,
          "--endpoint",
          activeClassifier.endpoint,
          "--provider",
          activeClassifier.provider,
          "--model",
          activeClassifier.model,
          "--api",
          activeClassifier.api,
          "--api-key",
          activeClassifier.apiKey,
          "--golden",
          GOLDEN_TURNS_PATH,
          "--out",
          calPath,
        ],
        {
          cwd: repoMain,
          env: sandboxEnv,
          timeoutMs: cliOpts.liveClassifier ? 90000 : 30000,
        },
      );
      assert.strictEqual(
        calCmd.status,
        0,
        `calibrate.ts failed (status=${calCmd.status}):\n${calCmd.stdout}\n${calCmd.stderr}`,
      );
      assert.ok(fs.existsSync(calPath), "Calibration file must be written by calibrate.ts");

      const validCalibrationJson = fs.readFileSync(calPath, "utf8");
      const calRecord = JSON.parse(validCalibrationJson) as CalibrationRecord;
      assert.strictEqual(
        calRecord.nPosTurns + calRecord.nNegTurns,
        202,
        `Expected 202 evaluated turns, got ${calRecord.nPosTurns + calRecord.nNegTurns}`,
      );
      assert.strictEqual(
        calRecord.nPosTurns,
        45,
        `Expected 45 positive turns, got ${calRecord.nPosTurns}`,
      );
      assert.strictEqual(
        calRecord.nNegTurns,
        157,
        `Expected 157 negative turns, got ${calRecord.nNegTurns}`,
      );
      assert.ok(
        calRecord.auroc >= 0.75,
        `Expected AUROC >= 0.75, got ${calRecord.auroc}`,
      );
      assert.ok(
        calRecord.conformalTurnRiskBound <= 0.05 + 1e-12,
        `Expected conformalTurnRiskBound <= 0.05, got ${calRecord.conformalTurnRiskBound}`,
      );

      // 3. Tamper promptSchemaHash -> automatic revert to observe
      const tampered: CalibrationRecord = {
        ...calRecord,
        promptSchemaHash: "tampered-schema-hash-0000",
      };
      writeJson(calPath, tampered);

      const tamperedSession = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        const chatBefore = serverTwin.capturedChatRequests.length;
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply({ text: "Tampered schema observe check." });
        await tamperedSession.session.prompt(
          "Adjust the ROCm WDDM pinned buffer cap to avoid hipMalloc OOM",
        );
        const trace = readLastDecisionTrace(repoMain);
        assert.strictEqual(
          trace.mode,
          "observe",
          `Tampered promptSchemaHash must revert to "observe" (got ${String(trace.mode)})`,
        );
        const newChats = serverTwin.capturedChatRequests.slice(chatBefore);
        assert.ok(
          !serializeChatMessages(newChats[0]!).includes("<recalled_memories"),
          "Tampered schema must inject 0 <recalled_memories>",
        );
      } finally {
        await tamperedSession.dispose();
      }

      // 4. Restore valid calibration -> enforce activates
      fs.writeFileSync(calPath, validCalibrationJson, "utf8");
      const enforceSession = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        const chatBefore = serverTwin.capturedChatRequests.length;
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply({ text: "Enforce mode active." });
        await enforceSession.session.prompt(
          "Adjust the ROCm WDDM pinned buffer cap to avoid hipMalloc OOM",
        );
        const trace = readLastDecisionTrace(repoMain);
        assert.strictEqual(
          trace.mode,
          "enforce",
          `Valid calibration must activate "enforce" (got ${String(trace.mode)})`,
        );
        const newChats = serverTwin.capturedChatRequests.slice(chatBefore);
        assert.ok(
          serializeChatMessages(newChats[0]!).includes("<recalled_memories"),
          "Enforce mode must inject <recalled_memories>",
        );
      } finally {
        await enforceSession.dispose();
      }

      // Remove bootstrap card so H-04 starts with a clean store
      const bootstrapMd = path.join(
        repoMain,
        ".pi",
        "memories",
        "rocm-bootstrap-test.md",
      );
      if (fs.existsSync(bootstrapMd)) fs.unlinkSync(bootstrapMd);
      deleteSqliteFiles(repoMain);

      return `observe->calibrated (AUROC=${calRecord.auroc.toFixed(3)}, risk=${calRecord.conformalTurnRiskBound.toFixed(3)})->tamper lock->enforce`;
    });

    // =========================================================================
    // H-04: Validated memory Tool (save/get/search/forget) & Dual-Scope Rebuild
    // =========================================================================
    const L2_DETAILS_MARKER = "VERBATIM_ROCM_WDDM_REPRO_DETAIL_BLOCK";
    const L2_DETAILS_BLOCK = [
      `# ${L2_DETAILS_MARKER}`,
      "Repro command: llama-server -c 65536 -b 4096 --no-mmap",
      ...Array.from(
        { length: 14 },
        (_, i) =>
          `Line ${String(i + 1).padStart(2, "0")}: Verify hipMalloc stays under 4096 MB pinned WDDM budget during tensor load.`,
      ),
    ].join("\n");
    assert.ok(
      L2_DETAILS_BLOCK.length >= 900,
      `Expected >= 900-char L2 details block, got ${L2_DETAILS_BLOCK.length}`,
    );

    await runCheck("H-04", async () => {
      const toolResults: Array<{ toolName: string; isError: boolean; text: string }> = [];

      const handle = await openRealPiSession({ cwd: repoMain, agentDir });
      const unsub = handle.session.subscribe((ev) => {
        if (ev.type === "tool_execution_end") {
          const text =
            ev.result?.content
              ?.map((b: { type: string; text?: string }) => (b.type === "text" ? b.text ?? "" : ""))
              .join("\n") ?? "";
          toolResults.push({
            toolName: ev.toolName,
            isError: Boolean(ev.isError),
            text,
          });
        }
      });

      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          {
            toolCalls: [
              // 1. Global card powershell:utf8
              {
                name: "memory",
                arguments: {
                  action: "save",
                  scope: "global",
                  topicKey: "powershell:utf8",
                  kind: "constraint",
                  title: "Force UTF-8 output encoding in Windows PowerShell 5.1",
                  content:
                    "When piping JSON or Unicode in Windows PowerShell 5.1: avoid default CP1252 redirection -> instead set [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false).",
                  symbols: ["OutputEncoding", "UTF8Encoding"],
                },
              },
              // 2a. Global rocm:wddm-cap (will be overridden by repo scope)
              {
                name: "memory",
                arguments: {
                  action: "save",
                  scope: "global",
                  topicKey: "rocm:wddm-cap",
                  kind: "constraint",
                  title: "Global fallback ROCm WDDM cap",
                  content:
                    "When running ROCm workloads globally: avoid unbounded host staging -> instead keep global fallback buffer conservative.",
                },
              },
              // 2b. Colliding repo rocm:wddm-cap with L2 details, link, citeFiles, <private>, secret
              {
                name: "memory",
                arguments: {
                  action: "save",
                  scope: "repo",
                  topicKey: "rocm:wddm-cap",
                  kind: "constraint",
                  title: "Cap ROCm WDDM context window at -c 65536 and pinned buffer at 4096 MB",
                  content:
                    "When configuring ROCm WDDM context window and pinned buffers: avoid -c 131072 or >4096 MB allocations -> instead cap at -c 65536 and 4096 MB to avoid hipMalloc OOM. <private>secret-note</private> token sk-live-99999999999999999999",
                  details: `${L2_DETAILS_BLOCK}\n<private>secret-note</private> sk-live-99999999999999999999`,
                  symbols: ["PINNED_WDDM_CAP_MB", "CTX_SIZE", "hipMalloc"],
                  links: ["rocm:pinned-dma"],
                  citeFiles: [
                    {
                      path: "src/rocm-loader.ts",
                      anchor: "const PINNED_WDDM_CAP_MB = 4096;",
                    },
                  ],
                },
              },
              // 3. Coupled card rocm:pinned-dma
              {
                name: "memory",
                arguments: {
                  action: "save",
                  scope: "repo",
                  topicKey: "rocm:pinned-dma",
                  kind: "root_cause",
                  title: "Align ROCm pinned DMA staging rings to 256 bytes",
                  content:
                    "When sizing ROCm pinned DMA transfer rings: avoid unaligned staging rings -> instead enforce 256-byte DMA_POOL_ALIGN to prevent page-fault stalls.",
                  symbols: ["DMA_POOL_ALIGN", "RING_SLOTS"],
                  links: ["rocm:wddm-cap"],
                  citeFiles: [
                    {
                      path: "src/dma-ring.ts",
                      anchor: "export const DMA_POOL_ALIGN = 256;",
                    },
                  ],
                },
              },
              // 4. Scratch card to forget
              {
                name: "memory",
                arguments: {
                  action: "save",
                  scope: "repo",
                  topicKey: "scratch:temp-note",
                  kind: "dead_end",
                  title: "Temporary scratch dead-end card for forget verification",
                  content:
                    "When testing temporary memory deletion: avoid keeping disposable scratch entries -> instead delete them immediately via memory forget.",
                },
              },
            ],
          },
          {
            toolCalls: [
              {
                name: "memory",
                arguments: { action: "search", query: "ROCm WDDM pinned buffer" },
              },
              {
                name: "memory",
                arguments: { action: "forget", topicKey: "scratch:temp-note" },
              },
            ],
          },
          { text: "All memory CRUD tool calls completed." },
        );

        await handle.session.prompt("Save, search, and forget test memory cards.");
      } finally {
        unsub();
        await handle.dispose();
      }

      assert.strictEqual(
        toolResults.length,
        7,
        `Expected 7 memory tool executions, got ${toolResults.length}`,
      );
      for (const r of toolResults) {
        assert.strictEqual(
          r.isError,
          false,
          `Tool ${r.toolName} failed validation/execution: ${r.text}`,
        );
      }
      const searchResult = toolResults.find(
        (r) => r.text.includes("rocm:wddm-cap") && !r.text.startsWith("Saved ") && !r.text.startsWith("Forgot "),
      );
      assert.ok(
        searchResult,
        `memory(search) must return rocm:wddm-cap (results: ${toolResults.map((r) => r.text).join(" | ")})`,
      );
      const forgetResult = toolResults.find((r) => r.text.includes("Forgot [repo:dead_end] scratch:temp-note"));
      assert.ok(
        forgetResult,
        `memory(forget) must confirm deletion of scratch:temp-note (results: ${toolResults.map((r) => r.text).join(" | ")})`,
      );

      // Verify zero raw secrets or <private> text on disk, in SQLite, or in capturedEmbedInputs
      const forbidden = ["secret-note", "sk-live-99999999999999999999"];
      const checkClean = (label: string, text: string): void => {
        for (const bad of forbidden) {
          assert.ok(
            !text.includes(bad),
            `Forbidden secret/private string "${bad}" leaked into ${label}`,
          );
        }
      };

      for (const dir of [
        path.join(repoMain, ".pi", "memories"),
        path.join(agentDir, "memories"),
      ]) {
        for (const f of fs.readdirSync(dir).filter((n) => n.endsWith(".md"))) {
          checkClean(path.join(dir, f), fs.readFileSync(path.join(dir, f), "utf8"));
        }
      }

      readSqliteAndClose(repoMain, (db) => {
        const rows = db
          .prepare("SELECT topic_key, title, content FROM memories")
          .all() as Array<{ topic_key: string; title: string; content: string }>;
        for (const row of rows) {
          checkClean(`sqlite:${row.topic_key}`, `${row.title}\n${row.content}`);
        }
      });

      // Delete SQLite completely and rebuild 100% from dual-scope .md files
      deleteSqliteFiles(repoMain);
      const rebuildSession = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        await rebuildSession.session.prompt("/memrec reindex");
      } finally {
        await rebuildSession.dispose();
      }

      readSqliteAndClose(repoMain, (db) => {
        const effective = listEffectiveMemories(db, mainRepoId, {
          includeMuted: true,
        });
        const byKey = new Map(effective.map((c) => [c.topic_key, c]));
        assert.ok(byKey.has("powershell:utf8"), "Global card powershell:utf8 must rebuild");
        assert.strictEqual(byKey.get("powershell:utf8")!.scope, "global");
        assert.ok(byKey.has("rocm:wddm-cap"), "Colliding card rocm:wddm-cap must rebuild");
        assert.strictEqual(
          byKey.get("rocm:wddm-cap")!.scope,
          "repo",
          "Repo scope must override global scope on colliding topic_key",
        );
        assert.ok(byKey.has("rocm:pinned-dma"), "Card rocm:pinned-dma must rebuild");
        assert.ok(
          !byKey.has("scratch:temp-note"),
          "Forgotten scratch card must not reappear after rebuild",
        );

        const links = db
          .prepare(
            "SELECT ml.to_topic_key FROM memory_links ml JOIN memories m ON m.id = ml.from_id WHERE m.topic_key = 'rocm:wddm-cap' AND m.scope_id = ?",
          )
          .all(mainRepoId) as Array<{ to_topic_key: string }>;
        assert.ok(
          links.some((l) => l.to_topic_key === "rocm:pinned-dma"),
          "memory_links must rebuild rocm:wddm-cap -> rocm:pinned-dma from .md",
        );
      });

      return `7 TypeBox-validated calls, 0 secret leaks, 100% SQLite+links rebuild`;
    });

    // =========================================================================
    // H-05: 3-Way wRRF + CSR HippoRAG PPR Hub Suppression + Astute RAG + L2 get
    // =========================================================================
    await runCheck("H-05", async () => {
      const distractorFiles: string[] = [];
      try {
        // Seed 50 distractor .md cards all citing hub file `package.json`
        const memDir = path.join(repoMain, ".pi", "memories");
        const pkgSha = crypto
          .createHash("sha256")
          .update(fs.readFileSync(path.join(repoMain, "package.json")))
          .digest("hex");

        for (let i = 1; i <= 50; i += 1) {
          const idx = String(i).padStart(2, "0");
          const fp = path.join(memDir, `hub-distractor-${idx}.md`);
          distractorFiles.push(fp);
          const md = [
            "---",
            `topic_key: "hub:distractor-${idx}"`,
            'scope: "repo"',
            'kind: "constraint"',
            `title: "Hub distractor rule ${idx} touching package.json"`,
            "symbols: []",
            "links: []",
            `citations: ${JSON.stringify([{ path: "package.json", sha256: pkgSha }])}`,
            "auto_inject: true",
            "used_count: 0",
            "ignored_streak: 0",
            "---",
            "",
            `When editing package.json field ${idx}: avoid unrelated distractor noise ${idx} -> instead keep manifest metadata clean.`,
            "",
          ].join("\n");
          fs.writeFileSync(fp, md, "utf8");
        }

        const usedBefore = readSqliteAndClose(repoMain, (db) => {
          const row = db
            .prepare(
              "SELECT used_count FROM memories WHERE scope_id = ? AND topic_key = 'rocm:wddm-cap'",
            )
            .get(mainRepoId) as { used_count: number } | undefined;
          return row?.used_count ?? 0;
        });

        const handle = await openRealPiSession({ cwd: repoMain, agentDir });
        let getToolOutput = "";
        const unsub = handle.session.subscribe((ev) => {
          if (ev.type === "tool_execution_end" && ev.toolName === "memory") {
            getToolOutput =
              ev.result?.content
                ?.map((b: { type: string; text?: string }) => (b.type === "text" ? b.text ?? "" : ""))
                .join("\n") ?? "";
          }
        });

        const chatBefore = serverTwin.capturedChatRequests.length;
        try {
          serverTwin.clearChatQueue();
          serverTwin.enqueueChatReply(
            {
              toolCalls: [
                {
                  name: "memory",
                  arguments: { action: "get", topicKey: "rocm:wddm-cap" },
                },
              ],
            },
            { text: "Checked L2 details for rocm:wddm-cap and linked rocm:pinned-dma." },
          );
          await handle.session.prompt(
            "Our Windows ROCm inference launcher is hitting hipMalloc OOM and pinned DMA transfer ring page-fault stalls when running the GPU script in package.json; what safe limits and ring alignment should we enforce?",
          );
        } finally {
          unsub();
          await handle.dispose();
        }

        const firstReq = serverTwin.capturedChatRequests[chatBefore]!;
        assert.ok(firstReq, "Expected chat request in H-05");
        const serialized = serializeChatMessages(firstReq);
        const recalledMatch = serialized.match(
          /<recalled_memories origin=\\"pi-memrec\\">([\s\S]*?)<\/recalled_memories>/,
        );
        assert.ok(recalledMatch, "Expected <recalled_memories> block in H-05 prompt");
        const block = recalledMatch[1]!.replace(/\\n/g, "\n");
        const lines = block
          .split("\n")
          .map((l) => l.trim())
          .filter(Boolean);

        assert.strictEqual(
          lines[0],
          ASTUTE_RAG_AUTHORITY_LINE,
          "First line inside <recalled_memories> must be Astute RAG authority rule",
        );
        assert.strictEqual(
          lines[1],
          ASTUTE_RAG_IGNORE_LINE,
          "Second line inside <recalled_memories> must be distraction-ignore rule",
        );

        const bulletLines = lines.filter((l) => l.startsWith("- "));
        assert.strictEqual(
          bulletLines.length,
          2,
          `Expected exactly 2 injected coupled cards (maxInject <= 2), got ${bulletLines.length}: ${bulletLines.join(" | ")}`,
        );
        assert.ok(
          block.includes("rocm:wddm-cap") && block.includes("rocm:pinned-dma"),
          `Expected coupled rocm:wddm-cap + rocm:pinned-dma in recalled block:\n${block}`,
        );
        assert.ok(
          !block.includes("hub:distractor-"),
          "0 hub-only distractor cards may flood recalled memories",
        );
        assert.ok(
          !block.includes(L2_DETAILS_MARKER) && !block.includes("## Details"),
          "Push payload must contain 0 L2 ## Details text",
        );

        // Verify memory(get) returned full L2 details + linked rocm:pinned-dma L1
        assert.ok(
          getToolOutput.includes(L2_DETAILS_MARKER),
          `memory(get) must return full L2 ## Details (got: ${getToolOutput.slice(0, 300)})`,
        );
        assert.ok(
          getToolOutput.includes("rocm:pinned-dma") &&
            getToolOutput.includes("256-byte DMA_POOL_ALIGN"),
          "memory(get) must return linked rocm:pinned-dma L1 summary",
        );

        const usedAfter = readSqliteAndClose(repoMain, (db) => {
          const row = db
            .prepare(
              "SELECT used_count FROM memories WHERE scope_id = ? AND topic_key = 'rocm:wddm-cap'",
            )
            .get(mainRepoId) as { used_count: number } | undefined;
          return row?.used_count ?? 0;
        });
        assert.ok(
          usedAfter > usedBefore,
          `Expected used_count to increment (${usedBefore} -> ${usedAfter})`,
        );

        return `2 coupled ROCm cards injected (0/50 hub distractors), Astute RAG header exact, L2+link get ok, used_count ${usedBefore}->${usedAfter}`;
      } finally {
        for (const fp of distractorFiles) {
          if (fs.existsSync(fp)) fs.unlinkSync(fp);
        }
      }
    });

    // =========================================================================
    // H-06: Byte-Exact Prefix KV-Cache Stability & Anti-Echo (INV-3)
    // =========================================================================
    await runCheck("H-06", async () => {
      const handle = await openRealPiSession({ cwd: repoMain, agentDir });
      const chatStart = serverTwin.capturedChatRequests.length;
      const clsStart = serverTwin.capturedClassifierRequests.length;

      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          // Turn 1, Step 1: read + bash tool loop
          {
            toolCalls: [
              { name: "read", arguments: { path: "src/rocm-loader.ts" } },
              {
                name: "bash",
                arguments: { command: 'node -e "console.log(\'rocm-check-ok\')"' },
              },
            ],
          },
          // Turn 1, Step 2: assistant completes Turn 1
          { text: "Verified src/rocm-loader.ts and ran check." },
          // Turn 2: follow-up reply
          { text: "Confirmed ROCm WDDM cap settings remain intact." },
        );

        await handle.session.prompt(
          "Inspect the ROCm WDDM buffer cap in src/rocm-loader.ts",
        );
        await handle.session.prompt(
          "Double check the ROCm WDDM pinned buffer cap and PowerShell UTF-8 encoding output",
        );
      } finally {
        await handle.dispose();
      }

      const reqs = serverTwin.capturedChatRequests.slice(chatStart);
      assert.strictEqual(
        reqs.length,
        3,
        `Expected 3 LLM calls across Turn 1 (2 calls) + Turn 2 (1 call), got ${reqs.length}`,
      );

      const sys0 = extractSystemMessageText(reqs[0]!);
      const sys1 = extractSystemMessageText(reqs[1]!);
      const sys2 = extractSystemMessageText(reqs[2]!);
      assert.ok(sys0.length > 0, "System prompt must be non-empty");
      assert.strictEqual(sys1, sys0, "System prompt must be byte-identical in Call 2");
      assert.strictEqual(sys2, sys0, "System prompt must be byte-identical in Call 3");

      // Turn 1's serialized message prefix inside Turn 2 must be 100% byte-identical
      const prefix1 = JSON.stringify(reqs[0]!.messages);
      const prefix2Slice = JSON.stringify(reqs[1]!.messages.slice(0, reqs[0]!.messages.length));
      assert.strictEqual(
        prefix2Slice,
        prefix1,
        "Call 1 message prefix must be 100% byte-identical inside Call 2",
      );

      const turn1Full = JSON.stringify(reqs[1]!.messages);
      const turn2Prefix = JSON.stringify(reqs[2]!.messages.slice(0, reqs[1]!.messages.length));
      assert.strictEqual(
        turn2Prefix,
        turn1Full,
        "Turn 1 serialized message prefix must be 100% byte-identical inside Turn 2",
      );

      // Turn 1 must have injected rocm:wddm-cap, and Turn 2 newly appended messages must NOT re-inject
      // any card already injected on Turn 1 (check card headers, not `[links: ...]` trailers on newly-recalled cards).
      const extractInjectedCardKeys = (serialized: string): string[] => {
        const keys: string[] = [];
        for (const m of serialized.matchAll(
          /- (?:\[STALE WARNING[^\]]*\] )?\[(?:repo|global):[^\]]+\] ([^\s—]+) —/gu,
        )) {
          if (m[1]) keys.push(m[1]);
        }
        return keys;
      };
      const turn1InjectedKeys = extractInjectedCardKeys(turn1Full);
      assert.ok(
        turn1InjectedKeys.includes("rocm:wddm-cap"),
        `Turn 1 must inject rocm:wddm-cap so Turn 2 dedup is exercised (got: ${turn1InjectedKeys.join(", ")})`,
      );
      const turn2NewMsgs = JSON.stringify(reqs[2]!.messages.slice(reqs[1]!.messages.length));
      const turn2InjectedKeys = extractInjectedCardKeys(turn2NewMsgs);
      const reinjectedKeys = turn2InjectedKeys.filter((k) => turn1InjectedKeys.includes(k));
      assert.strictEqual(
        reinjectedKeys.length,
        0,
        `Already-injected cards must not be re-injected on Turn 2 (activeInjectedIds dedup), re-injected: ${reinjectedKeys.join(", ")}`,
      );

      // Anti-echo: Turn 2 MUST invoke classifier (candidate powershell:utf8 remains) and state.recent_context must have 0 <recalled_memories> or <session_handoff>
      const clsCalls = serverTwin.capturedClassifierRequests.slice(clsStart);
      assert.ok(
        clsCalls.length >= 2,
        `Expected >= 2 classifier calls across Turn 1 & Turn 2 to verify anti-echo (got ${clsCalls.length})`,
      );
      const recentCtx = String(clsCalls[clsCalls.length - 1]!.state.recent_context ?? "");
      assert.ok(
        recentCtx.includes("Verified src/rocm-loader.ts"),
        `Expected Turn 2 recent_context to include Turn 1 text (got: ${recentCtx})`,
      );
      assert.ok(
        !recentCtx.includes("<recalled_memories") &&
          !recentCtx.includes("<session_handoff"),
        `Classifier recent_context leaked recalled/handoff tag: ${recentCtx}`,
      );

      return `3 calls byte-identical system (${sys0.length} B) + Turn1->Turn2 prefix exact, 0 re-inject, 0 echo`;
    });

    // =========================================================================
    // H-07: Linked .git Worktree Unification (INV-5)
    // =========================================================================
    await runCheck("H-07", async () => {
      const resolvedMain = resolveCanonicalRepo(repoMain);
      const resolvedWt = resolveCanonicalRepo(repoWorktreeSubdir);
      assert.strictEqual(
        resolvedWt.repoId,
        resolvedMain.repoId,
        `Linked worktree repo_id mismatch: ${resolvedWt.repoId} !== ${resolvedMain.repoId}`,
      );
      assert.strictEqual(
        fs.realpathSync(resolvedWt.commonRoot ?? "").toLowerCase(),
        fs.realpathSync(resolvedMain.repoRoot).toLowerCase(),
        "Linked worktree must resolve commonRoot to repo-main",
      );

      // Linked worktree prompt recalling repo-main's rocm:wddm-cap via unified repo_id + BM25F/PPR
      const worktreePrompt =
        "Check ROCm WDDM buffer cap before modifying hipMalloc allocation limits";

      const wtUsedBefore = readSqliteAndClose(repoMain, (db) => {
        db.prepare(
          "UPDATE memories SET ignored_streak = 2 WHERE scope_id = ? AND topic_key = 'rocm:wddm-cap'",
        ).run(mainRepoId);
        const row = db
          .prepare(
            "SELECT used_count FROM memories WHERE scope_id = ? AND topic_key = 'rocm:wddm-cap'",
          )
          .get(mainRepoId) as { used_count: number };
        return row.used_count;
      });

      const handle = await openRealPiSession({
        cwd: repoWorktreeSubdir,
        agentDir,
      });
      const chatBefore = serverTwin.capturedChatRequests.length;
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          {
            toolCalls: [
              { name: "read", arguments: { path: "../src/rocm-loader.ts" } },
            ],
          },
          {
            text: "Checked worktree loader file.",
          },
        );
        await handle.session.prompt(worktreePrompt);
      } finally {
        await handle.dispose();
      }

      const req = serverTwin.capturedChatRequests[chatBefore]!;
      const serialized = serializeChatMessages(req);
      assert.ok(
        serialized.includes("<recalled_memories") &&
          serialized.includes("rocm:wddm-cap"),
        "Linked worktree prompt must recall repo-main's rocm:wddm-cap via unified repo_id",
      );

      const wtAfter = readSqliteAndClose(repoMain, (db) => {
        return db
          .prepare(
            "SELECT used_count, ignored_streak FROM memories WHERE scope_id = ? AND topic_key = 'rocm:wddm-cap'",
          )
          .get(mainRepoId) as { used_count: number; ignored_streak: number };
      });
      assert.strictEqual(
        wtAfter.ignored_streak,
        0,
        "Touching ../src/rocm-loader.ts in linked worktree must reset ignored_streak to 0",
      );
      assert.strictEqual(
        wtAfter.used_count,
        wtUsedBefore + 1,
        `Touching ../src/rocm-loader.ts in linked worktree must increment used_count (${wtUsedBefore} -> ${wtAfter.used_count})`,
      );

      return `repo_id=${resolvedWt.repoId} unified (0 subprocesses), worktree recall hit rocm:wddm-cap, worktree read reset streak 2->0`;
    });

    // =========================================================================
    // H-08: JIT Working-Tree Citation Drift & Orphan Suppression (INV-8)
    // =========================================================================
    await runCheck("H-08", async () => {
      const origRocmLoader = fs.readFileSync(
        path.join(repoMain, "src", "rocm-loader.ts"),
        "utf8",
      );
      const driftMdPath = path.join(repoMain, ".pi", "memories", "drift-anchor-card.md");
      const orphanMdPath = path.join(repoMain, ".pi", "memories", "orphan-deleted-card.md");

      try {
        // Save Card 1 (will drift) and Card 2 (will be orphaned) via real memory tool
        const seedHandle = await openRealPiSession({ cwd: repoMain, agentDir });
        try {
          serverTwin.clearChatQueue();
          serverTwin.enqueueChatReply(
            {
              toolCalls: [
                {
                  name: "memory",
                  arguments: {
                    action: "save",
                    scope: "repo",
                    topicKey: "drift:anchor-card",
                    kind: "constraint",
                    title: "Verify pinned WDDM cap anchor before altering loader",
                    content:
                      "When modifying the loader drift anchor constant: avoid changing PINNED_WDDM_CAP_MB silently -> instead verify the anchor line first.",
                    citeFiles: [
                      {
                        path: "src/rocm-loader.ts",
                        anchor: "const PINNED_WDDM_CAP_MB = 4096;",
                      },
                    ],
                  },
                },
                {
                  name: "memory",
                  arguments: {
                    action: "save",
                    scope: "repo",
                    topicKey: "orphan:deleted-card",
                    kind: "constraint",
                    title: "Legacy shim orphan card tied to src/orphan-target.ts",
                    content:
                      "When touching the temporary orphan shim target: avoid enabling TEMP_SHIM_V1 in production -> instead remove it once migrated.",
                    citeFiles: [
                      {
                        path: "src/orphan-target.ts",
                        anchor: "export const TEMP_SHIM_V1 = true;",
                      },
                    ],
                  },
                },
              ],
            },
            { text: "Seeded drift and orphan cards." },
          );
          await seedHandle.session.prompt("Seed drift and orphan test cards.");
        } finally {
          await seedHandle.dispose();
        }

        const driftMdBefore = fs.readFileSync(driftMdPath, "utf8");
        const shaBeforeSqlite = readSqliteAndClose(repoMain, (db) => {
          const row = db
            .prepare(
              "SELECT citations_json FROM memories WHERE scope_id = ? AND topic_key = 'drift:anchor-card'",
            )
            .get(mainRepoId) as { citations_json: string };
          return row.citations_json;
        });

        // Mutate Card 1's cited file (deleting anchor line) and unlink Card 2's cited file
        fs.writeFileSync(
          path.join(repoMain, "src", "rocm-loader.ts"),
          "export const PINNED_WDDM_CAP_MB = 2048; // anchor changed\nexport const CTX_SIZE = 65536;\n",
          "utf8",
        );
        fs.unlinkSync(path.join(repoMain, "src", "orphan-target.ts"));

        const verifyHandle = await openRealPiSession({ cwd: repoMain, agentDir });
        const chatBefore = serverTwin.capturedChatRequests.length;
        try {
          serverTwin.clearChatQueue();
          serverTwin.enqueueChatReply({ text: "Checked drifted and orphan cards." });
          await verifyHandle.session.prompt(
            "I'm about to update the loader drift anchor constant in src/rocm-loader.ts and deploy the temporary orphan shim target src/orphan-target.ts to production; are there any repository constraints I need to follow?",
          );
        } finally {
          await verifyHandle.dispose();
        }

        const req = serverTwin.capturedChatRequests[chatBefore]!;
        const serialized = serializeChatMessages(req);
        assert.ok(
          serialized.includes(STALE_CITATION_PREFIX) &&
            serialized.includes("drift:anchor-card") &&
            serialized.includes("live src/rocm-loader.ts: export const PINNED_WDDM_CAP_MB = 2048;"),
          `Expected drifted Card 1 prefixed with ${STALE_CITATION_PREFIX} and actionable liveExcerpt: ${serialized}`,
        );
        assert.ok(
          !serialized.includes("orphan:deleted-card"),
          "Orphaned Card 2 must be suppressed 100% from recalled memories",
        );

        // Verify stored sha256 was NOT overwritten in .md or SQLite
        const driftMdAfter = fs.readFileSync(driftMdPath, "utf8");
        assert.strictEqual(
          driftMdAfter,
          driftMdBefore,
          "Card 1 .md stored sha256 must NOT be overwritten on drift warning",
        );
        const shaAfterSqlite = readSqliteAndClose(repoMain, (db) => {
          const row = db
            .prepare(
              "SELECT citations_json FROM memories WHERE scope_id = ? AND topic_key = 'drift:anchor-card'",
            )
            .get(mainRepoId) as { citations_json: string };
          return row.citations_json;
        });
        assert.strictEqual(
          shaAfterSqlite,
          shaBeforeSqlite,
          "Card 1 SQLite citations_json sha256 must NOT be overwritten on drift warning",
        );

        return `drifted Card 1 tagged [STALE WARNING] (sha256 immutable), orphaned Card 2 suppressed 100%`;
      } finally {
        fs.writeFileSync(
          path.join(repoMain, "src", "rocm-loader.ts"),
          origRocmLoader,
          "utf8",
        );
        if (fs.existsSync(driftMdPath)) fs.unlinkSync(driftMdPath);
        if (fs.existsSync(orphanMdPath)) fs.unlinkSync(orphanMdPath);
      }
    });

    // =========================================================================
    // H-09: Real Pi Compaction (session_before_compact -> session_compact) & Hard Execution Gate
    // =========================================================================
    await runCheck("H-09", async () => {
      const pendingPath = path.join(repoMain, PENDING_LESSONS_REL_PATH);
      if (fs.existsSync(pendingPath)) fs.unlinkSync(pendingPath);

      // (a) Prose + edit only (0 failed commands) -> compact -> 0 new pending lessons
      const proseEditSession = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          {
            toolCalls: [
              {
                name: "edit",
                arguments: {
                  path: "src/app.ts",
                  oldText: 'return "v1";',
                  newText: 'return "v2";',
                },
              },
            ],
          },
          { text: "Updated src/app.ts to v2 cleanly with zero failures." },
          { text: "Follow-up prose turn before compaction." },
        );
        await proseEditSession.session.prompt("Update src/app.ts return value to v2.");
        await proseEditSession.session.prompt("Confirm the edit is complete.");
        await proseEditSession.session.compact();
      } finally {
        await proseEditSession.dispose();
      }

      assert.strictEqual(
        readPendingLessons(repoMain).length,
        0,
        "Prose + edit with 0 failed commands must stage 0 pending lessons on compaction",
      );

      // (b) Real bash fail (exit 2, isError: true) -> edit fix -> bash exit 0 -> compact
      const verifiedFixSession = await openRealPiSession({ cwd: repoMain, agentDir });
      let sawBashErrorWithoutExitCode = false;
      const unsub = verifiedFixSession.session.subscribe((ev) => {
        if (ev.type === "tool_execution_end" && ev.toolName === "bash" && ev.isError) {
          const details = ev.result?.details as Record<string, unknown> | undefined;
          assert.ok(
            !details || !("exitCode" in details),
            "Pi v1.11.0 BashToolDetails should not expose exitCode",
          );
          sawBashErrorWithoutExitCode = true;
        }
      });

      const failCmd = 'node -e "console.error(\'hipErrorOutOfMemory: ROCm WDDM cap\'); process.exit(2)"';
      const passCmd = 'node -e "console.log(\'verified-pass: ROCm WDDM cap ok\')"';
      let chatCountAtHookClassify = -1;
      let chatCountBeforeCompact = 0;

      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          // Turn 1: inject rocm:wddm-cap, run failing bash -> edit -> passing bash
          {
            toolCalls: [
              { name: "bash", arguments: { command: failCmd } },
            ],
          },
          {
            toolCalls: [
              {
                name: "edit",
                arguments: {
                  path: "src/app.ts",
                  oldText: 'return "v2";',
                  newText: 'return "v3";',
                },
              },
            ],
          },
          {
            toolCalls: [
              { name: "bash", arguments: { command: passCmd } },
            ],
          },
          { text: "Fixed src/app.ts after exit code 2 failure and verified pass." },
          // Turn 2: brief turn so Turn 1 is guaranteed in messagesToSummarize
          { text: "Ready for compaction." },
          // Turn 3 (post-compaction): verifies re-grounding note + activeInjectedIds reset
          { text: "Post-compaction turn completed." },
          // Turn 4: verifies re-grounding note is only injected once
          { text: "Second post-compaction turn completed." },
        );

        await verifiedFixSession.session.prompt(
          "Fix the Windows ROCm WDDM hipMalloc OOM failure in src/app.ts",
        );
        await verifiedFixSession.session.prompt("Prepare to compact session context.");

        assert.ok(
          sawBashErrorWithoutExitCode,
          "Expected real Pi bash tool to report isError: true without BashToolDetails.exitCode",
        );

        chatCountBeforeCompact = serverTwin.capturedChatRequests.length;
        serverTwin.onClassifierRequest = (cap) => {
          if ("worth_staging" in cap.questions) {
            chatCountAtHookClassify = serverTwin.capturedChatRequests.length;
          }
        };

        await verifiedFixSession.session.compact();
        serverTwin.onClassifierRequest = undefined;

        if (!cliOpts.liveClassifier) {
          assert.strictEqual(
            chatCountAtHookClassify,
            chatCountBeforeCompact,
            "session_before_compact hook must make 0 chat-LLM calls",
          );
        }

        const pending = readPendingLessons(repoMain);
        assert.strictEqual(
          pending.length,
          1,
          `Expected 1 staged verified_fix lesson, got ${pending.length}`,
        );
        assert.strictEqual(pending[0]!.evidenceKind, "verified_fix");
        assert.ok(
          pending[0]!.failedCommand.includes("process.exit(2)"),
          `Expected verbatim failedCommand, got: ${pending[0]!.failedCommand}`,
        );
        assert.ok(
          (pending[0]!.passingCommand ?? "").includes("verified-pass"),
          `Expected verbatim passingCommand, got: ${String(pending[0]!.passingCommand)}`,
        );

        // Next prompt after compaction: injects re-grounding note ONCE + allows rocm:wddm-cap recall again (activeInjectedIds reset)
        const postCompactChatIdx = serverTwin.capturedChatRequests.length;
        await verifiedFixSession.session.prompt(
          "Now verify the Windows ROCm WDDM context window and pinned buffer limits so hipMalloc OOM does not recur.",
        );
        const postCompactReq = serverTwin.capturedChatRequests[postCompactChatIdx]!;
        const postCompactSerialized = serializeChatMessages(postCompactReq);
        assert.ok(
          postCompactSerialized.includes("process.exit(2)"),
          "Post-compaction prompt must inject failed-command re-grounding guard",
        );
        assert.ok(
          postCompactSerialized.includes("<recalled_memories") &&
            postCompactSerialized.includes("rocm:wddm-cap"),
          "Post-compaction activeInjectedIds reset must allow rocm:wddm-cap to be recalled again",
        );

        // Subsequent prompt must NOT repeat the re-grounding guard
        const secondPostIdx = serverTwin.capturedChatRequests.length;
        await verifiedFixSession.session.prompt("Summarize current status.");
        const secondNewMsgs = JSON.stringify(
          serverTwin.capturedChatRequests[secondPostIdx]!.messages.slice(
            postCompactReq.messages.length,
          ),
        );
        assert.ok(
          !secondNewMsgs.includes("Post-compaction guard"),
          "Post-compaction failed-command guard must only inject once",
        );
      } finally {
        serverTwin.onClassifierRequest = undefined;
        unsub();
        await verifiedFixSession.dispose();
      }

      return `prose+edit->0 staged; bash(exit 2)->edit->bash(0)->compact staged verified_fix (0 hook chat calls) + one-shot regrounding & ID reset`;
    });

    // =========================================================================
    // H-10: SessionManager Branch Reset (/tree), Support Reset & 5-Run Auto-Mute
    // =========================================================================
    await runCheck("H-10", async () => {
      // Part 1: SessionManager branch reset (/tree)
      const treeHandle = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          { text: "pong" },
          { text: "Branch A applied rocm:wddm-cap." },
          { text: "Branch A follow-up." },
          { text: "Branch B applied rocm:wddm-cap." },
        );

        await treeHandle.session.prompt("ping");
        const preInjectionLeaf = treeHandle.session.sessionManager.getLeafId();
        assert.ok(preInjectionLeaf, "Expected leaf ID before memory injection");

        const branchAChatIdx = serverTwin.capturedChatRequests.length;
        await treeHandle.session.prompt("Check ROCm WDDM buffer cap on branch A");
        assert.ok(
          serializeChatMessages(serverTwin.capturedChatRequests[branchAChatIdx]!).includes(
            "rocm:wddm-cap",
          ),
          "Branch A must inject rocm:wddm-cap",
        );

        // Navigate tree back to pre-injection leaf (fires real `session_tree`)
        const navRes = await treeHandle.session.navigateTree(preInjectionLeaf, {
          summarize: false,
        });
        assert.strictEqual(navRes.cancelled, false, "navigateTree must succeed");

        const branchBChatIdx = serverTwin.capturedChatRequests.length;
        await treeHandle.session.prompt("Check ROCm WDDM buffer cap on branch B");
        assert.ok(
          serializeChatMessages(serverTwin.capturedChatRequests[branchBChatIdx]!).includes(
            "rocm:wddm-cap",
          ),
          "Alternate branch after /tree must re-inject rocm:wddm-cap",
        );
      } finally {
        await treeHandle.dispose();
      }

      // Part 2: Support reset (touching cited file resets ignored_streak=0 & used_count++) + 5-run auto-mute
      const muteSeed = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          {
            toolCalls: [
              {
                name: "memory",
                arguments: {
                  action: "save",
                  scope: "repo",
                  topicKey: "mute:test-card",
                  kind: "constraint",
                  title: "Quartz telemetry beacon ring alignment guardrail",
                  content:
                    "When tuning the quartz telemetry beacon ring: avoid skipping DMA_POOL_ALIGN -> instead read src/dma-ring.ts before modifying slots.",
                  citeFiles: [
                    {
                      path: "src/dma-ring.ts",
                      anchor: "export const DMA_POOL_ALIGN = 256;",
                    },
                  ],
                },
              },
            ],
          },
          { text: "Saved mute:test-card." },
        );
        await muteSeed.session.prompt("Save quartz telemetry beacon card.");
      } finally {
        await muteSeed.dispose();
      }

      // Pre-bump ignored_streak to 2 so we verify touching cited file resets it back to 0
      readSqliteAndClose(repoMain, (db) => {
        db.prepare(
          "UPDATE memories SET ignored_streak = 2 WHERE scope_id = ? AND topic_key = 'mute:test-card'",
        ).run(mainRepoId);
      });

      // Touching cited file src/dma-ring.ts resets ignored_streak = 0 and increments used_count
      const touchSession = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          {
            toolCalls: [{ name: "read", arguments: { path: "src/dma-ring.ts" } }],
          },
          { text: "Inspected cited file." },
        );
        await touchSession.session.prompt(
          "I'm about to tune the quartz telemetry beacon ring and modify its slots directly — are there any quartz telemetry beacon constraints or files I must read first?",
        );
      } finally {
        await touchSession.dispose();
      }

      const afterTouch = readSqliteAndClose(repoMain, (db) => {
        return db
          .prepare(
            "SELECT used_count, ignored_streak, auto_inject FROM memories WHERE scope_id = ? AND topic_key = 'mute:test-card'",
          )
          .get(mainRepoId) as {
          used_count: number;
          ignored_streak: number;
          auto_inject: number;
        };
      });
      assert.strictEqual(afterTouch.ignored_streak, 0, "Touching cited file must reset ignored_streak to 0");
      assert.strictEqual(afterTouch.used_count, 1, "Touching cited file must increment used_count to 1");

      // 5 consecutive runs that ignore the served card -> auto_inject flips to 0
      for (let run = 1; run <= 5; run += 1) {
        const s = await openRealPiSession({ cwd: repoMain, agentDir });
        const idx = serverTwin.capturedChatRequests.length;
        try {
          serverTwin.clearChatQueue();
          serverTwin.enqueueChatReply({ text: `Unrelated response ${run}.` });
          await s.session.prompt(
            "I'm about to tune the quartz telemetry beacon ring and modify its slots directly — are there any quartz telemetry beacon constraints or files I must read first?",
          );
          assert.ok(
            serializeChatMessages(serverTwin.capturedChatRequests[idx]!).includes(
              "mute:test-card",
            ),
            `Run ${run} should serve mute:test-card before auto-mute threshold`,
          );
        } finally {
          await s.dispose();
        }
      }

      const afterFiveIgnores = readSqliteAndClose(repoMain, (db) => {
        return db
          .prepare(
            "SELECT ignored_streak, auto_inject FROM memories WHERE scope_id = ? AND topic_key = 'mute:test-card'",
          )
          .get(mainRepoId) as { ignored_streak: number; auto_inject: number };
      });
      assert.strictEqual(afterFiveIgnores.ignored_streak, 5);
      assert.strictEqual(
        afterFiveIgnores.auto_inject,
        0,
        "5 consecutive ignored serves must flip auto_inject = 0",
      );

      // Run 6 must suppress mute:test-card
      const run6Session = await openRealPiSession({ cwd: repoMain, agentDir });
      const run6Idx = serverTwin.capturedChatRequests.length;
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply({ text: "Run 6 clean." });
        await run6Session.session.prompt("Check quartz telemetry beacon run 6");
        assert.ok(
          !serializeChatMessages(serverTwin.capturedChatRequests[run6Idx]!).includes(
            "mute:test-card",
          ),
          "Run 6 must suppress auto-muted card",
        );
      } finally {
        await run6Session.dispose();
      }

      return `/tree branch re-inject ok, cited-file touch reset streak 2->0 (used=1), 5 ignores->auto_inject=0, Run 6 suppressed`;
    });

    // =========================================================================
    // H-11: Claim-Once Handoff Baton (manual Precedence vs session_shutdown [AUTO-HANDOFF])
    // =========================================================================
    await runCheck("H-11", async () => {
      const handoffPath = path.join(repoMain, HANDOFF_REL_PATH);
      const consumedPath = path.join(repoMain, CONSUMED_HANDOFF_REL_PATH);
      if (fs.existsSync(handoffPath)) fs.unlinkSync(handoffPath);
      if (fs.existsSync(consumedPath)) fs.unlinkSync(consumedPath);

      // (a) Session 1: edit + dispose() without manual handoff -> [AUTO-HANDOFF]
      const s1 = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          {
            toolCalls: [
              {
                name: "edit",
                arguments: {
                  path: "src/app.ts",
                  oldText: 'return "v3";',
                  newText: 'return "v4";',
                },
              },
            ],
          },
          { text: "Edited src/app.ts to v4." },
        );
        await s1.session.prompt("Advance src/app.ts version to v4.");
      } finally {
        await s1.dispose();
      }

      assert.ok(fs.existsSync(handoffPath), "session_shutdown must write .pi/handoff.md");
      const autoHandoffContent = fs.readFileSync(handoffPath, "utf8");
      assert.ok(
        autoHandoffContent.includes("[AUTO-HANDOFF]"),
        "Auto handoff must include [AUTO-HANDOFF]",
      );

      // Session 2: claims handoff once and renames to .pi/handoff.consumed.md
      const s2 = await openRealPiSession({ cwd: repoMain, agentDir });
      const s2Idx = serverTwin.capturedChatRequests.length;
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply({ text: "Session 2 received handoff." });
        await s2.session.prompt("Resume work on src/app.ts");
      } finally {
        await s2.dispose();
      }
      assert.ok(
        serializeChatMessages(serverTwin.capturedChatRequests[s2Idx]!).includes(
          "<session_handoff",
        ),
        "Session 2 must inject <session_handoff>",
      );
      assert.ok(!fs.existsSync(handoffPath), ".pi/handoff.md must be renamed on claim");
      assert.ok(
        fs.existsSync(consumedPath),
        ".pi/handoff.consumed.md must exist after claim",
      );

      // Session 3: 0 handoffs
      const s3 = await openRealPiSession({ cwd: repoMain, agentDir });
      const s3Idx = serverTwin.capturedChatRequests.length;
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply({ text: "Session 3 clean." });
        await s3.session.prompt("Continue without handoff.");
      } finally {
        await s3.dispose();
      }
      assert.ok(
        !serializeChatMessages(serverTwin.capturedChatRequests[s3Idx]!).includes(
          "<session_handoff",
        ),
        "Session 3 must inject 0 <session_handoff> blocks",
      );

      // (b) Session 4: manual handoff -> edit -> dispose() -> source: manual preserved!
      const s4 = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          {
            toolCalls: [
              {
                name: "memory",
                arguments: {
                  action: "handoff",
                  handoff: {
                    goal: "Complete Phase 5 E2E harness",
                    currentState: "Manual baton created before final edit",
                    nextSteps: "Verify manual precedence and cancel",
                  },
                },
              },
            ],
          },
          {
            toolCalls: [
              {
                name: "edit",
                arguments: {
                  path: "src/app.ts",
                  oldText: 'return "v4";',
                  newText: 'return "v5";',
                },
              },
            ],
          },
          { text: "Manual handoff saved and edit applied." },
        );
        await s4.session.prompt("Create manual handoff then edit src/app.ts to v5.");
      } finally {
        await s4.dispose();
      }

      assert.ok(fs.existsSync(handoffPath), "Manual handoff must remain at .pi/handoff.md");
      const manualContent = fs.readFileSync(handoffPath, "utf8");
      assert.ok(
        /source:\s*"?manual"?/i.test(manualContent) &&
          !manualContent.includes("[AUTO-HANDOFF]"),
        "session_shutdown must NEVER overwrite a source: manual handoff",
      );

      // Cancel test: save manual handoff on Turn 1 (after claim check) and cancel via memory(handoff, cancel:true)
      const s5 = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          {
            toolCalls: [
              {
                name: "memory",
                arguments: {
                  action: "handoff",
                  handoff: {
                    goal: "Temporary baton to cancel",
                    currentState: "Testing cancel",
                    nextSteps: "Delete baton",
                  },
                },
              },
            ],
          },
          {
            toolCalls: [
              {
                name: "memory",
                arguments: {
                  action: "handoff",
                  handoff: { cancel: true },
                },
              },
            ],
          },
          { text: "Cancelled manual handoff." },
        );
        await s5.session.prompt("Create and cancel a manual handoff.");
      } finally {
        await s5.dispose();
      }
      assert.ok(
        !fs.existsSync(handoffPath),
        "memory(action='handoff', handoff={ cancel: true }) must delete .pi/handoff.md",
      );

      return `[AUTO-HANDOFF] claimed once->.consumed.md, S3=0, manual survived shutdown edit, cancel=true deleted baton`;
    });

    // =========================================================================
    // H-12: /memrec Commands (init, review, doctor, promote) & Timeout Fail-Open
    // =========================================================================
    await runCheck("H-12", async () => {
      const pendingPath = path.join(repoMain, PENDING_LESSONS_REL_PATH);
      if (fs.existsSync(pendingPath)) fs.unlinkSync(pendingPath);

      // Isolate H-12 from H-10 auto-mute side effects (under --live-classifier,
      // H-10's 5 ignore runs can co-serve and mute rocm:wddm-cap / rocm:pinned-dma).
      readSqliteAndClose(repoMain, (db) => {
        setMemoryAutoInject(db, {
          repoId: mainRepoId,
          scope: "repo",
          topicKey: "rocm:wddm-cap",
          autoInject: true,
        });
        setMemoryAutoInject(db, {
          repoId: mainRepoId,
          scope: "repo",
          topicKey: "rocm:pinned-dma",
          autoInject: true,
        });
      });

      const cmdSession = await openRealPiSession({ cwd: repoMain, agentDir });
      try {
        // (a) /memrec init & /memrec review
        await cmdSession.session.prompt("/memrec init");
        const initNotice =
          cmdSession.notifications[cmdSession.notifications.length - 1]?.message ?? "";
        assert.ok(
          initNotice.includes("memrec init complete"),
          `Expected /memrec init notification (got: ${initNotice})`,
        );

        await cmdSession.session.prompt("/memrec review");
        const reviewNotice =
          cmdSession.notifications[cmdSession.notifications.length - 1]?.message ?? "";

        const staged = readPendingLessons(repoMain);
        assert.ok(
          staged.some(
            (s) =>
              (s.passingCommand ?? "").includes("test:gpu") ||
              s.errorExcerpt.includes("test:gpu"),
          ),
          `Expected /memrec init to stage package.json test:gpu script (staged: ${JSON.stringify(staged)})`,
        );
        assert.ok(
          staged.some((s) =>
            s.userGoal.toLowerCase().includes("cap rocm wddm pinned buffer"),
          ),
          "Expected /memrec init to stage 2-file ROCm OOM fix commit",
        );
        assert.ok(
          !staged.some((s) => s.userGoal.toLowerCase().includes("fix lint")),
          "RepoMem filter must reject 12-file 'fix lint' commit",
        );
        assert.ok(
          !reviewNotice.includes("├──") && !reviewNotice.includes("└──"),
          "/memrec init & review must contain 0 directory trees",
        );

        // (b) Save clashing -c 131072 card + drift src/rocm-loader.ts -> /memrec doctor (1 batched classify call)
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply(
          {
            toolCalls: [
              {
                name: "memory",
                arguments: {
                  action: "save",
                  scope: "repo",
                  topicKey: "rocm:ctx-131072",
                  kind: "constraint",
                  title: "Raise ROCm WDDM context window to -c 131072 for long prompts",
                  content:
                    "When configuring ROCm WDDM context window and pinned buffers: avoid capping at -c 65536 -> instead always set -c 131072 and 8192 MB pinned buffer.",
                  symbols: ["PINNED_WDDM_CAP_MB", "CTX_SIZE", "hipMalloc"],
                },
              },
            ],
          },
          { text: "Saved clashing rocm:ctx-131072 card." },
        );
        await cmdSession.session.prompt("Save clashing -c 131072 card.");

        // Drift src/rocm-loader.ts so doctor detects drifted citation alongside contradiction
        fs.writeFileSync(
          path.join(repoMain, "src", "rocm-loader.ts"),
          "export const PINNED_WDDM_CAP_MB = 3072; // drifted for doctor\nexport const CTX_SIZE = 65536;\n",
          "utf8",
        );

        const clsBeforeDoctor = serverTwin.capturedClassifierRequests.length;
        await cmdSession.session.prompt("/memrec doctor");
        const doctorNotice =
          cmdSession.notifications[cmdSession.notifications.length - 1]?.message ?? "";
        if (!cliOpts.liveClassifier) {
          assert.strictEqual(
            serverTwin.capturedClassifierRequests.length - clsBeforeDoctor,
            1,
            "Expected /memrec doctor to make exactly 1 batched classify() call",
          );
        }
        assert.ok(
          doctorNotice.includes("Contradictions") &&
            doctorNotice.includes("rocm:ctx-131072") &&
            doctorNotice.includes("rocm:wddm-cap"),
          `Expected /memrec doctor to report contradiction (got:\n${doctorNotice})`,
        );
        assert.ok(
          doctorNotice.includes("Drifted citations") &&
            doctorNotice.includes("src/rocm-loader.ts"),
          `Expected /memrec doctor to report drifted citation (got:\n${doctorNotice})`,
        );

        // (c) Set used_count = 3 and run /memrec promote rocm:wddm-cap
        const beforePromoteAutoInject = readSqliteAndClose(repoMain, (db) => {
          db.prepare(
            "UPDATE memories SET used_count = 3 WHERE scope_id = ? AND topic_key = 'rocm:wddm-cap'",
          ).run(mainRepoId);
          const row = db
            .prepare(
              "SELECT auto_inject FROM memories WHERE scope_id = ? AND topic_key = 'rocm:wddm-cap'",
            )
            .get(mainRepoId) as { auto_inject: number };
          return row.auto_inject;
        });
        assert.strictEqual(
          beforePromoteAutoInject,
          1,
          "rocm:wddm-cap must be active (auto_inject=1) before promotion",
        );

        await cmdSession.session.prompt("/memrec promote rocm:wddm-cap");
        const promoteNotice =
          cmdSession.notifications[cmdSession.notifications.length - 1]?.message ?? "";
        const expectedSkillSlug = topicKeyToSkillSlug("rocm:wddm-cap");
        const skillPath = path.join(
          repoMain,
          ".pi",
          "skills",
          expectedSkillSlug,
          "SKILL.md",
        );
        assert.ok(
          fs.existsSync(skillPath),
          `Expected promoted skill at ${skillPath} (notice: ${promoteNotice})`,
        );
        const skillText = fs.readFileSync(skillPath, "utf8");
        assert.ok(
          skillText.startsWith("---\n") &&
            skillText.includes(`name: ${expectedSkillSlug}`) &&
            skillText.includes('promoted_from_topic_key: "rocm:wddm-cap"'),
          "Promoted SKILL.md must contain valid Agent Skills frontmatter",
        );

        const promotedAutoInject = readSqliteAndClose(repoMain, (db) => {
          const row = db
            .prepare(
              "SELECT auto_inject FROM memories WHERE scope_id = ? AND topic_key = 'rocm:wddm-cap'",
            )
            .get(mainRepoId) as { auto_inject: number };
          return row.auto_inject;
        });
        assert.strictEqual(
          promotedAutoInject,
          0,
          "Promoted source memory card must set auto_inject = 0",
        );
      } finally {
        await cmdSession.dispose();
      }

      // Verify a fresh real Pi AgentSession discovers the promoted skill with 0 diagnostics
      const skillCheckSession = await openRealPiSession({ cwd: repoMain, agentDir });
      let discoveredSkillName = "";
      try {
        const { skills, diagnostics } = skillCheckSession.session.resourceLoader.getSkills();
        const found = skills.find(
          (s) => s.name === topicKeyToSkillSlug("rocm:wddm-cap"),
        );
        assert.ok(
          found,
          `Fresh AgentSession must discover promoted skill (found: ${skills.map((s) => s.name).join(", ")})`,
        );
        assert.strictEqual(
          diagnostics.length,
          0,
          `Expected 0 skill validation warnings, got: ${JSON.stringify(diagnostics)}`,
        );
        discoveredSkillName = found.name;
      } finally {
        await skillCheckSession.dispose();
      }

      // (d) Timeout Fail-Open (delayMs = 1500 on /v1/systemone -> < 700ms hook overhead, 0 errors)
      if (cliOpts.liveClassifier) {
        writeMemrecProjectConfig(repoMain, {
          provider: "twin-classifier",
          model: "twin-systemone-1",
          timeoutMs: 350,
        });
      }
      serverTwin.classifierDelayMs = 1500;

      const clsCountBefore = serverTwin.capturedClassifierRequests.length;
      const timeoutSession = await openRealPiSession({ cwd: repoMain, agentDir });
      let timeoutHookMs = 0;
      try {
        serverTwin.clearChatQueue();
        serverTwin.enqueueChatReply({ text: "Completed despite slow classifier." });
        const t0 = performance.now();
        await timeoutSession.session.prompt(
          "Inspect ROCm pinned DMA behavior under slow aux endpoints",
        );
        timeoutHookMs = Math.round(performance.now() - t0);
        assert.deepStrictEqual(
          timeoutSession.extensionErrors,
          [],
          "Timeout fail-open must throw 0 extension errors",
        );
        assert.ok(
          serverTwin.capturedClassifierRequests.length > clsCountBefore,
          "Expected H-12d timeout prompt to hit /v1/systemone",
        );
        const timeoutTrace = readLastDecisionTrace(repoMain);
        assert.strictEqual(
          timeoutTrace.timedOut,
          true,
          `Expected decision trace timedOut === true (got: ${JSON.stringify(timeoutTrace)})`,
        );
        assert.ok(
          timeoutHookMs < 700,
          `Expected prompt with 1500ms delayed classifier to fail open in < 700ms (got ${timeoutHookMs}ms)`,
        );
      } finally {
        serverTwin.classifierDelayMs = 0;
        if (cliOpts.liveClassifier) {
          writeMemrecProjectConfig(repoMain, activeClassifier);
        }
        await timeoutSession.dispose();
      }

      return `init/review filtered lint & staged OOM+test:gpu; doctor 1-call clash+drift; promote->${discoveredSkillName} discovered; timeout fail-open ${timeoutHookMs}ms (<700ms)`;
    });

    // =========================================================================
    // H-13: First-Principles Active-Read & Staged-Write E2E
    // =========================================================================
    await runCheck("H-13", async () => {
      const jitTargetAbs = path.join(repoMain, "src", "jit-hidden-target.ts");
      const tsconfigAbs = path.join(repoMain, "tsconfig.json");
      const hadTsconfig = fs.existsSync(tsconfigAbs);
      const appTsAbs = path.join(repoMain, "src", "app.ts");
      const pendingPath = path.join(repoMain, PENDING_LESSONS_REL_PATH);
      const origAppTs = fs.readFileSync(appTsAbs, "utf8");
      const setCardAuto = (key: string, val: number): void =>
        readSqliteAndClose(repoMain, (db) => {
          db.prepare("UPDATE memories SET auto_inject = ? WHERE scope_id = ? AND topic_key = ?").run(val, mainRepoId, key);
        });
      const getCardAuto = (key: string): number =>
        readSqliteAndClose(
          repoMain,
          (db) => (db.prepare("SELECT auto_inject FROM memories WHERE scope_id = ? AND topic_key = ?").get(mainRepoId, key) as { auto_inject: number }).auto_inject,
        );
      const origWddmAuto = getCardAuto("rocm:wddm-cap");
      const origDmaAuto = getCardAuto("rocm:pinned-dma");
      let clsDelta = 0;
      let deadEndStreak = -1;
      try {
        // 1. System prompt search guideline & accurate L2 has_details signal
        fs.writeFileSync(jitTargetAbs, "export const JIT_STRIDE_ALIGN = 64;\n", "utf8");
        if (!hadTsconfig) {
          fs.writeFileSync(tsconfigAbs, '{"compilerOptions":{"erasableSyntaxOnly":true}}\n', "utf8");
        }
        readSqliteAndClose(repoMain, (db) => {
          const jitCard = saveMemory(db, {
            repoId: mainRepoId, repoRoot: repoMain, scope: "repo", topicKey: "jit:hidden-target", kind: "constraint",
            title: "Align hidden JIT stride buffer to 64 bytes",
            content: "When adjusting hidden JIT stride buffers: avoid unaligned offsets -> instead keep JIT_STRIDE_ALIGN at 64 bytes.",
            symbols: ["JIT_STRIDE_ALIGN"],
            citations: captureCitations(repoMain, [{ path: "src/jit-hidden-target.ts", anchor: "export const JIT_STRIDE_ALIGN = 64;" }]),
          });
          assert.strictEqual(jitCard.has_details, 0, "jit:hidden-target must be L1-only");
          saveMemory(db, {
            repoId: mainRepoId, repoRoot: repoMain, scope: "repo", topicKey: "jit:tsconfig-hub", kind: "constraint",
            title: "Keep erasableSyntaxOnly enabled in tsconfig.json",
            content: "When editing tsconfig.json: avoid removing erasableSyntaxOnly -> instead keep Node strip-types compatibility.",
            symbols: ["erasableSyntaxOnly"],
            citations: captureCitations(repoMain, [{ path: "tsconfig.json", anchor: "erasableSyntaxOnly" }]),
          });
          saveMemory(db, {
            repoId: mainRepoId, repoRoot: repoMain, scope: "repo", topicKey: "jit:stderr-diag", kind: "root_cause",
            title: "Pass --ring-slots=16 on ERR_RING_UNDERFLOW",
            content: "When the worker fails with ERR_RING_UNDERFLOW: avoid default 4-slot rings -> instead pass --ring-slots=16.",
            symbols: ["ERR_RING_UNDERFLOW", "--ring-slots=16"],
          });
        });
        setCardAuto("rocm:wddm-cap", 1);
        setCardAuto("rocm:pinned-dma", 1);

        const s1 = await openRealPiSession({ cwd: repoMain, agentDir });
        const s1Idx = serverTwin.capturedChatRequests.length;
        try {
          serverTwin.clearChatQueue();
          serverTwin.enqueueChatReply({ text: "Checked ROCm cards." });
          await s1.session.prompt(
            "Our Windows ROCm inference launcher is hitting hipMalloc OOM and pinned DMA transfer ring page-fault stalls; what safe buffer cap and ring alignment should we enforce?",
          );
          const req = serverTwin.capturedChatRequests[s1Idx]!;
          const sysText = extractSystemMessageText(req);
          assert.ok(sysText.includes("action='search'") && sysText.includes(MEMORY_TOOL_PROMPT_GUIDELINES[2]!), "System prompt must include search guideline");
          const lines = serializeChatMessages(req).split("\\n");
          const wddmLine = lines.find((l) => l.includes("] rocm:wddm-cap"));
          const dmaLine = lines.find((l) => l.includes("] rocm:pinned-dma"));
          assert.ok(wddmLine && wddmLine.includes("(details:"), `L1+L2 card must include (details: ${wddmLine}`);
          assert.ok(dmaLine && !dmaLine.includes("(details:"), `L1-only card must omit (details: ${dmaLine}`);
        } finally {
          await s1.dispose();
          setCardAuto("rocm:wddm-cap", origWddmAuto);
          setCardAuto("rocm:pinned-dma", origDmaAuto);
        }

        // 2. Chokepoint conformal JIT recall (hub-manifest read skip + generic bash exit-1 skip + cited-file JIT + diagnostic stderr JIT) + prefix KV-cache byte identity
        const clsBefore = serverTwin.capturedClassifierRequests.length;
        const chatBeforeJit = serverTwin.capturedChatRequests.length;
        let clsAtToolStart = clsBefore;
        const s2 = await openRealPiSession({ cwd: repoMain, agentDir });
        const unsubJit = s2.session.subscribe((ev) => {
          if (ev.type === "tool_execution_start" && clsAtToolStart === clsBefore) clsAtToolStart = serverTwin.capturedClassifierRequests.length;
        });
        try {
          serverTwin.clearChatQueue();
          serverTwin.enqueueChatReply(
            {
              toolCalls: [
                { name: "read", arguments: { path: "tsconfig.json" } },
                { name: "bash", arguments: { command: 'node -e "process.exit(1)"' } },
                { name: "read", arguments: { path: "src/jit-hidden-target.ts" } },
                { name: "bash", arguments: { command: 'node -e "console.error(\'ERR_RING_UNDERFLOW: ring buffer depleted; pass --ring-slots=16\'); process.exit(2)"' } },
              ],
            },
            { text: "Checked jit-hidden-target.ts and stderr diagnostic." },
          );
          await s2.session.prompt("Inspect the background worker implementation");
          const jitChats = serverTwin.capturedChatRequests.slice(chatBeforeJit);
          assert.strictEqual(jitChats.length, 2, `Expected 2 chat calls, got ${jitChats.length}`);
          const [call1, call2] = [jitChats[0]!, jitChats[1]!];
          assert.strictEqual(JSON.stringify(call2.messages.slice(0, call1.messages.length)), JSON.stringify(call1.messages), "Call 1 prefix must be byte-identical in Call 2");
          const toolMsgs = call2.messages.slice(call1.messages.length).filter((m) => m.role === "tool");
          const tsconfigMsg = JSON.stringify(toolMsgs.find((m) => JSON.stringify(m).includes("erasableSyntaxOnly")) ?? "");
          const readMsg = JSON.stringify(toolMsgs.find((m) => JSON.stringify(m).includes("JIT_STRIDE_ALIGN")) ?? "");
          const genericBashMsg = JSON.stringify(toolMsgs.find((m) => JSON.stringify(m).includes("exited with code 1")) ?? "");
          const diagBashMsg = JSON.stringify(toolMsgs.find((m) => JSON.stringify(m).includes("ERR_RING_UNDERFLOW")) ?? "");
          assert.ok(tsconfigMsg.length > 0 && !tsconfigMsg.includes("<recalled_memories"), "hub manifest read(tsconfig.json) must have 0 recall blocks");
          assert.ok(readMsg.includes('<recalled_memories origin=\\"pi-memrec-jit\\">') && readMsg.includes("jit:hidden-target") && !readMsg.includes("(details:"), `read tool_result must inject L1-only pi-memrec-jit: ${readMsg}`);
          assert.ok(genericBashMsg.length > 0 && !genericBashMsg.includes("<recalled_memories"), "generic bash exit-1 must have 0 recall blocks");
          assert.ok(diagBashMsg.includes('<recalled_memories origin=\\"pi-memrec-jit\\">') && diagBashMsg.includes("jit:stderr-diag"), `diagnostic bash stderr must inject pi-memrec-jit: ${diagBashMsg}`);
          clsDelta = serverTwin.capturedClassifierRequests.length - clsBefore;
          const jitClsCalls = serverTwin.capturedClassifierRequests.slice(clsAtToolStart);
          assert.strictEqual(jitClsCalls.length, 2, `tool_result JIT recall must make exactly 2 conformal calls (1 read + 1 diagnostic stderr, skipping tsconfig.json & exit-1), got ${jitClsCalls.length}`);
          assert.strictEqual(jitClsCalls[0]!.state.prompt, "Inspect the background worker implementation", "JIT file classifier call must use real user goal");
          assert.ok(
            Array.isArray(jitClsCalls[0]!.state.active_files) &&
              jitClsCalls[0]!.state.active_files.includes("src/jit-hidden-target.ts"),
            `JIT classifier call must pass active_files: ["src/jit-hidden-target.ts"]`,
          );
          assert.ok(
            String(jitClsCalls[1]!.state.prompt ?? "").includes("ERR_RING_UNDERFLOW"),
            "Diagnostic stderr JIT call must include failure stderr in prompt",
          );
          assert.ok(clsDelta <= 3, `Expected <= 3 classifier calls (<=1 Turn-0 + 2 JIT), got ${clsDelta}`);
        } finally {
          unsubJit();
          await s2.dispose();
        }

        // 3. Structural dead_end auto-mute immunity
        readSqliteAndClose(repoMain, (db) => {
          saveMemory(db, {
            repoId: mainRepoId, repoRoot: repoMain, scope: "repo", topicKey: "jit:dead-end-guard", kind: "dead_end",
            title: "Cobalt scheduler dead-end guardrail",
            content: "When tuning the cobalt scheduler: avoid polling spinlocks -> instead keep cobalt scheduler event-driven.",
            symbols: ["COBALT_SCHED_CAP"], citations: captureCitations(repoMain, [{ path: "src/jit-hidden-target.ts" }]),
          });
          db.prepare("UPDATE memories SET ignored_streak = 4, auto_inject = 1 WHERE scope_id = ? AND topic_key = 'jit:dead-end-guard'").run(mainRepoId);
        });
        for (let run = 1; run <= 2; run += 1) {
          const s = await openRealPiSession({ cwd: repoMain, agentDir });
          const idx = serverTwin.capturedChatRequests.length;
          try {
            serverTwin.clearChatQueue();
            serverTwin.enqueueChatReply({ text: `Noted cobalt status ${run}.` });
            await s.session.prompt(`Check cobalt scheduler dead-end guardrail run ${run}`);
            assert.ok(serializeChatMessages(serverTwin.capturedChatRequests[idx]!).includes("jit:dead-end-guard"), `Expected dead_end run ${run} recall`);
          } finally {
            await s.dispose();
          }
        }
        const deadEndState = readSqliteAndClose(repoMain, (db) =>
          db.prepare("SELECT auto_inject, ignored_streak FROM memories WHERE scope_id = ? AND topic_key = 'jit:dead-end-guard'").get(mainRepoId) as { auto_inject: number; ignored_streak: number },
        );
        assert.strictEqual(deadEndState.auto_inject, 1, "dead_end card must never auto-mute");
        assert.strictEqual(deadEndState.ignored_streak, 4, "dead_end ignored_streak must stay at 4");
        deadEndStreak = deadEndState.ignored_streak;

        // 4. Quiet agent_settled verified_fix staging + Esc-safe /memrec curate drain
        if (fs.existsSync(pendingPath)) fs.unlinkSync(pendingPath);
        const s4 = await openRealPiSession({ cwd: repoMain, agentDir });
        const s4ChatBefore = serverTwin.capturedChatRequests.length;
        try {
          serverTwin.clearChatQueue();
          serverTwin.enqueueChatReply(
            { toolCalls: [{ name: "bash", arguments: { command: 'node -e "console.error(\'SQLITE_BUSY: database is locked during concurrent WAL write in src/app.ts without busy_timeout\'); process.exit(3)"' } }] },
            { toolCalls: [{ name: "edit", arguments: { path: "src/app.ts", oldText: 'return "v5";', newText: 'return "v6";' } }] },
            { toolCalls: [{ name: "bash", arguments: { command: 'node -e "console.log(\'active4-pass: SQLITE_BUSY resolved with busy_timeout=5000\')"' } }] },
            { text: "Fixed src/app.ts SQLITE_BUSY WAL lock contention and verified pass." },
          );
          await s4.session.prompt("Fix SQLite WAL busy_timeout lock contention failure in src/app.ts by enforcing PRAGMA busy_timeout = 5000");
          assert.strictEqual(serverTwin.capturedChatRequests.length - s4ChatBefore, 4, "agent_settled staging must fire 0 extra chat turns");
          const pending = readPendingLessons(repoMain);
          assert.strictEqual(pending.length, 1, `Expected 1 staged lesson, got ${pending.length}`);
          assert.strictEqual(pending[0]!.evidenceKind, "verified_fix");
          assert.strictEqual(s4.statuses.get("memrec"), "memrec: 1 pending lesson");
        } finally {
          await s4.dispose();
        }
        const curateSession = await openRealPiSession({ cwd: repoMain, agentDir });
        try {
          serverTwin.clearChatQueue();
          serverTwin.enqueueChatReply({ text: "Skipped trivial test edit." });
          await curateSession.session.prompt("/memrec curate");
          await curateSession.session.waitForIdle();
          assert.deepStrictEqual(curateSession.extensionErrors, [], "/memrec curate must throw 0 errors");
          assert.strictEqual(readPendingLessons(repoMain).length, 0, "/memrec curate must drain pending lessons");
          assert.strictEqual(curateSession.statuses.get("memrec"), undefined, "memrec status must clear after drain");
        } finally {
          await curateSession.dispose();
        }
        return `search guideline+has_details ok; JIT conformal 2-RPC (total cls=${clsDelta}, prefix byte-exact); dead_end streak=${deadEndStreak}; settle=4 chats+curate drained`;
      } finally {
        if (fs.existsSync(jitTargetAbs)) fs.unlinkSync(jitTargetAbs);
        if (!hadTsconfig && fs.existsSync(tsconfigAbs)) fs.unlinkSync(tsconfigAbs);
        if (fs.existsSync(pendingPath)) fs.unlinkSync(pendingPath);
        fs.writeFileSync(appTsAbs, origAppTs, "utf8");
        readSqliteAndClose(repoMain, (db) => {
          forgetMemory(db, { repoId: mainRepoId, topicKey: "jit:hidden-target", scope: "repo" });
          forgetMemory(db, { repoId: mainRepoId, topicKey: "jit:tsconfig-hub", scope: "repo" });
          forgetMemory(db, { repoId: mainRepoId, topicKey: "jit:stderr-diag", scope: "repo" });
          forgetMemory(db, { repoId: mainRepoId, topicKey: "jit:dead-end-guard", scope: "repo" });
        });
        setCardAuto("rocm:wddm-cap", origWddmAuto);
        setCardAuto("rocm:pinned-dma", origDmaAuto);
      }
    });

    // =========================================================================
    // Final Machine-Readable 13 / 13 Scorecard
    // =========================================================================
    const totalMs = Math.round(performance.now() - suiteStart);
    const passCount = scorecard.filter((r) => r.status === "PASS").length;
    console.log("\n=== MEMREC Phase 5 Real-Pi v1.11.0 E2E Scorecard ===");
    console.log("| Check ID | Latency ms | Key Verified Metric | Status |");
    console.log("| :--- | ---: | :--- | :---: |");
    for (const row of scorecard) {
      console.log(
        `| ${row.id} | ${row.latencyMs} | ${row.metric} | ${row.status} |`,
      );
    }
    console.log(
      `\nResult: ${passCount} / ${scorecard.length} checks passed in ${totalMs} ms (${cliOpts.liveClassifier ? "live-classifier" : "hermetic twin, 0 external network calls"})`,
    );

    assert.strictEqual(
      passCount,
      13,
      `Expected 13/13 passing checks, got ${passCount}/${scorecard.length}`,
    );
  } finally {
    // 1. Dispose any lingering AgentSessions (closes SQLite handles)
    for (const handle of [...activeSessions]) {
      try {
        await handle.dispose();
      } catch {
        // ignore
      }
    }
    // 2. Close ephemeral HTTP server
    if (twin) {
      await twin.close().catch(() => {});
    }
    // 3. Restore process.env
    for (const [key, val] of Object.entries(savedEnv)) {
      if (val === undefined) delete process.env[key];
      else process.env[key] = val;
    }
    // 4. Clean up temp sandbox (retry briefly on Windows if a handle just closed)
    for (let attempt = 0; attempt < 5; attempt += 1) {
      try {
        fs.rmSync(tempRoot, { recursive: true, force: true });
        break;
      } catch {
        await new Promise((r) => setTimeout(r, 60));
      }
    }
  }
}

export { main as runPiHarnessVerification };

const isDirectEntry =
  typeof process.argv[1] === "string" &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isDirectEntry) {
  main().catch((err) => {
    console.error(err instanceof Error ? err.stack ?? err.message : String(err));
    process.exitCode = 1;
  });
}
