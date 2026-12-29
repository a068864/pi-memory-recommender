import crypto from "node:crypto";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { performance } from "node:perf_hooks";
import type { GoldenStagingLessonSpec } from "../../src/scorer.ts";
import type { GoldenTurnEntry } from "../calibrate.ts";
import type { ScriptedChatReply } from "../verify-pi-harness-e2e.ts";
import {
  computeLcpBytes,
  computeLcpMessages,
  encodeRawWirePromptFrames,
} from "./stats.ts";
import type {
  BenchExecutionMode,
  DeterministicClassifierOverride,
  WireChatTurnMetric,
  WireClassifierRpcMetric,
} from "./types.ts";

export interface LiveEndpointConfig {
  chatEndpoint: string;
  chatApiKey?: string;
  chatTemperature?: number;
  classifierEndpoint?: string;
  classifierApiKey?: string;
  classifierApi?: string;
  allowSharedEndpoint?: boolean;
}

export interface WireProxyHandle {
  baseUrl: string;
  port: number;
  beginSession: (
    sessionIndex: number,
    replies?: readonly ScriptedChatReply[],
    overrides?: readonly DeterministicClassifierOverride[],
  ) => void;
  getSessionMetrics: (sessionIndex: number) => {
    chatTurns: WireChatTurnMetric[];
    classifierRpcs: WireClassifierRpcMetric[];
  };
  close: () => Promise<void>;
}

function asRecord(v: unknown): Record<string, unknown> | null {
  return v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : null;
}

async function readBodyBuffer(req: http.IncomingMessage): Promise<Buffer> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  return Buffer.concat(chunks);
}

function parseReportedCachedTokens(payload: Record<string, unknown>): number | null {
  const usage = asRecord(payload.usage);
  const details = asRecord(usage?.prompt_tokens_details);
  if (typeof details?.cached_tokens === "number") return details.cached_tokens;
  if (typeof usage?.cache_read_input_tokens === "number") {
    return usage.cache_read_input_tokens;
  }
  const timings = asRecord(payload.timings);
  if (typeof timings?.cache_n === "number") return timings.cache_n;
  return null;
}

function parsePromptAndCompletionTokens(
  payload: Record<string, unknown>,
  fallbackInputTokens: number,
  fallbackOutputTokens: number,
): { inputTotal: number; output: number } {
  const usage = asRecord(payload.usage);
  const inRaw =
    typeof usage?.prompt_tokens === "number"
      ? usage.prompt_tokens
      : typeof usage?.input_tokens === "number"
        ? usage.input_tokens
        : fallbackInputTokens;
  const outRaw =
    typeof usage?.completion_tokens === "number"
      ? usage.completion_tokens
      : typeof usage?.output_tokens === "number"
        ? usage.output_tokens
        : fallbackOutputTokens;
  return { inputTotal: inRaw, output: outRaw };
}

function extractSysPromptSha(messages: ReadonlyArray<Record<string, unknown>>): string {
  const sys = messages.find((m) => m.role === "system" || m.role === "developer");
  const text = sys
    ? typeof sys.content === "string"
      ? sys.content
      : JSON.stringify(sys.content ?? "")
    : "";
  return crypto.createHash("sha256").update(text).digest("hex").slice(0, 12);
}

export function assertIsolatedEndpoints(live: LiveEndpointConfig): void {
  if (live.allowSharedEndpoint || !live.classifierEndpoint) return;
  const chatUrl = new URL(live.chatEndpoint);
  const clsUrl = new URL(live.classifierEndpoint);
  const chatPort = chatUrl.port || (chatUrl.protocol === "https:" ? "443" : "80");
  const clsPort = clsUrl.port || (clsUrl.protocol === "https:" ? "443" : "80");
  if (chatUrl.hostname === clsUrl.hostname && chatPort === clsPort) {
    throw new Error(
      `INV-2_SLOT_COLLISION: chatEndpoint (${chatUrl.hostname}:${chatPort}) and classifierEndpoint (${clsUrl.hostname}:${clsPort}) must be isolated (pass --allow-shared-endpoint only for multi-tenant cloud routers).`,
    );
  }
}

export async function eraseLlamaCppSlots(chatEndpoint: string): Promise<void> {
  try {
    const origin = new URL(chatEndpoint).origin;
    let slotIds: number[] = [0];
    try {
      const listRes = await fetch(`${origin}/slots`, {
        method: "GET",
        signal: AbortSignal.timeout(1500),
      });
      if (listRes.ok) {
        const parsed = (await listRes.json()) as unknown;
        if (Array.isArray(parsed)) {
          const discovered = parsed
            .map((entry) => asRecord(entry)?.id)
            .filter((id): id is number => typeof id === "number" && Number.isInteger(id) && id >= 0);
          if (discovered.length > 0) {
            slotIds = Array.from(new Set(discovered)).sort((a, b) => a - b);
          }
        }
      } else {
        await listRes.body?.cancel();
      }
    } catch {
      // fall back to slot 0 when /slots listing is unsupported
    }
    for (const id of slotIds) {
      try {
        const res = await fetch(`${origin}/slots/${id}?action=erase`, {
          method: "POST",
          signal: AbortSignal.timeout(1500),
        });
        await res.body?.cancel();
      } catch {
        // fail-open per slot
      }
    }
  } catch {
    // fail-open when endpoint does not expose llama.cpp /slots API
  }
}

export async function warmClassifierEndpoint(params: {
  classifierEndpoint: string;
  classifierModel: string;
  classifierApi?: string;
  classifierApiKey?: string;
}): Promise<void> {
  try {
    const base = params.classifierEndpoint.replace(/\/+$/u, "");
    const headers: Record<string, string> = { "content-type": "application/json" };
    if (params.classifierApiKey) headers.authorization = `Bearer ${params.classifierApiKey}`;
    if (params.classifierApi === "llama-cpp-classify") {
      const root = base.replace(/\/v1$/u, "");
      const res = await fetch(`${root}/tokenize`, {
        method: "POST",
        headers,
        body: JSON.stringify({ content: "warmup" }),
        signal: AbortSignal.timeout(8000),
      });
      await res.body?.cancel();
      return;
    }
    const res = await fetch(`${base}/systemone`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        model: params.classifierModel,
        state: { prompt: "warmup" },
        questions: {
          warmup: {
            type: "noul",
            instructions: "Return true.",
            criteria: { true: "always", false: "never" },
          },
        },
      }),
      signal: AbortSignal.timeout(8000),
    });
    await res.body?.cancel();
  } catch {
    // fail-open: warm-up must never abort benchmark setup
  }
}

function scoreDeterministicClassifier(params: {
  state: Record<string, unknown>;
  questions: Record<string, Record<string, unknown>>;
  goldenByPrompt: ReadonlyMap<string, GoldenTurnEntry>;
  goldenStagingBySummary: ReadonlyMap<string, boolean>;
  overrides: readonly DeterministicClassifierOverride[];
}): Record<string, { type: "noul"; noul: number }> {
  const { state, questions, goldenByPrompt, goldenStagingBySummary, overrides } = params;
  const answers: Record<string, { type: "noul"; noul: number }> = {};

  if ("worth_staging" in questions) {
    const summaryKey = String(state.summary ?? "").trim().toLowerCase();
    const goldenWorth = goldenStagingBySummary.get(summaryKey);
    const evidenceType = String(state.evidence_type ?? "");
    const failedCmd = String(state.failed_command ?? "").trim();
    const matched = overrides.find((o) => typeof o.worthStagingScore === "number");
    const worth =
      matched?.worthStagingScore ??
      (goldenWorth !== undefined
        ? goldenWorth
          ? 0.91
          : 0.08
        : (evidenceType === "fail_edit_pass" || evidenceType === "verified_dead_end") &&
            failedCmd.length > 0
          ? 0.92
          : 0.08);
    answers.worth_staging = { type: "noul", noul: worth };
    return answers;
  }

  const prompt = String(state.prompt ?? "");
  const activeFiles = Array.isArray(state.active_files)
    ? state.active_files.filter((x): x is string => typeof x === "string")
    : [];
  const cands = asRecord(state.candidates) ?? {};
  const golden = goldenByPrompt.get(prompt.trim().toLowerCase());

  if (golden) {
    for (const qid of Object.keys(questions)) {
      if (qid === "needs_memory") continue;
      const tk = String(asRecord(cands[qid])?.topic_key ?? "");
      answers[qid] = {
        type: "noul",
        noul: golden.expectedPositiveKeys.includes(tk) ? 0.91 : 0.06,
      };
    }
    if ("needs_memory" in questions) {
      answers.needs_memory = {
        type: "noul",
        noul: golden.expectedPositiveKeys.length > 0 ? 0.93 : 0.07,
      };
    }
    return answers;
  }

  const pLower = prompt.toLowerCase();
  const activeNorm = activeFiles.map((f) => f.replaceAll("\\", "/").toLowerCase());
  const matchedOverride = overrides.find((o) => {
    const fileHit =
      !o.matchActiveFile ||
      activeNorm.some((f) => f.endsWith(o.matchActiveFile!.replaceAll("\\", "/").toLowerCase()));
    const promptHit =
      !o.matchPromptIncludes || pLower.includes(o.matchPromptIncludes.toLowerCase());
    return (o.matchActiveFile || o.matchPromptIncludes) && fileHit && promptHit;
  });

  for (const qid of Object.keys(questions)) {
    if (qid === "needs_memory") continue;
    const tk = String(asRecord(cands[qid])?.topic_key ?? "");
    const exact = matchedOverride?.scoresByTopicKey[tk];
    const wildcard =
      exact === undefined && matchedOverride
        ? Object.entries(matchedOverride.scoresByTopicKey).find(
            ([pat]) => pat.endsWith("*") && tk.startsWith(pat.slice(0, -1)),
          )?.[1]
        : undefined;
    const prob = exact ?? wildcard ?? 0.05;
    answers[qid] = { type: "noul", noul: prob };
  }
  if ("needs_memory" in questions) {
    answers.needs_memory = {
      type: "noul",
      noul: matchedOverride?.gateScore ?? 0.06,
    };
  }
  return answers;
}

export async function startWireProxy(params: {
  mode: BenchExecutionMode;
  goldenTurns: readonly GoldenTurnEntry[];
  goldenStagingLessons?: readonly GoldenStagingLessonSpec[];
  live?: LiveEndpointConfig;
}): Promise<WireProxyHandle> {
  if (params.mode === "live") {
    if (!params.live) throw new Error("Live mode requires live endpoint config");
    assertIsolatedEndpoints(params.live);
  }

  const goldenByPrompt = new Map<string, GoldenTurnEntry>();
  for (const t of params.goldenTurns) {
    goldenByPrompt.set(t.prompt.trim().toLowerCase(), t);
  }
  const goldenStagingBySummary = new Map<string, boolean>();
  for (const s of params.goldenStagingLessons ?? []) {
    goldenStagingBySummary.set(s.lesson.summary.trim().toLowerCase(), s.worthStaging);
  }

  let currentSessionIdx = 0;
  let chatQueue: ScriptedChatReply[] = [];
  let activeOverrides: DeterministicClassifierOverride[] = [];
  let prevFrame: Buffer | null = null;
  let prevMessages: Array<Record<string, unknown>> | null = null;
  let chatSeq = 0;
  let clsSeq = 0;
  let toolCallSeq = 1;

  const chatBySession = new Map<number, WireChatTurnMetric[]>();
  const clsBySession = new Map<number, WireClassifierRpcMetric[]>();

  const pushChat = (m: WireChatTurnMetric): void => {
    const arr = chatBySession.get(m.sessionIndex) ?? [];
    arr.push(m);
    chatBySession.set(m.sessionIndex, arr);
  };
  const pushCls = (m: WireClassifierRpcMetric): void => {
    const arr = clsBySession.get(m.sessionIndex) ?? [];
    arr.push(m);
    clsBySession.set(m.sessionIndex, arr);
  };

  const bindClientDisconnectAbort = (
    res: http.ServerResponse,
  ): { signal: AbortSignal; cleanup: () => void } => {
    const controller = new AbortController();
    const onClose = () => {
      if (!res.writableEnded) controller.abort();
    };
    if (res.destroyed && !res.writableEnded) {
      controller.abort();
    } else {
      // Listen on `res`, not `req` (which emits "close" on body EOF in Node/Bun).
      res.once("close", onClose);
    }
    return {
      signal: controller.signal,
      cleanup: () => res.off("close", onClose),
    };
  };

  const server = http.createServer(async (req, res) => {
    const reqSessionIdx = currentSessionIdx;
    const urlPath = (req.url ?? "/").split("?")[0]!;
    try {
      const rawBuf = await readBodyBuffer(req);
      const body =
        rawBuf.length > 0 ? (JSON.parse(rawBuf.toString("utf8")) as Record<string, unknown>) : {};

      if (
        req.method === "POST" &&
        (urlPath === "/v1/chat/completions" || urlPath === "/chat/completions")
      ) {
        const t0 = performance.now();
        const messages = Array.isArray(body.messages)
          ? (body.messages as Array<Record<string, unknown>>)
          : [];
        const frame = encodeRawWirePromptFrames(body.tools, messages);
        const lcpBytes = prevFrame ? computeLcpBytes(prevFrame, frame) : 0;
        const lcpMsgs = prevMessages ? computeLcpMessages(prevMessages, messages) : 0;
        prevFrame = frame;
        prevMessages = messages;
        const sysSha = extractSysPromptSha(messages);
        const estInTokens = Math.max(1, Math.ceil(frame.byteLength / 4));
        const estCachedTokens =
          lcpBytes > 0 ? Math.floor(estInTokens * (lcpBytes / frame.byteLength)) : 0;

        if (params.mode === "deterministic") {
          const reply = chatQueue.shift() ?? { text: "Done." };
          const toolCalls = (reply.toolCalls ?? []).map((tc, index) => ({
            index,
            id: tc.id ?? `call_bench_${toolCallSeq++}`,
            type: "function",
            function: { name: tc.name, arguments: JSON.stringify(tc.arguments) },
          }));
          const finishReason = toolCalls.length > 0 ? "tool_calls" : "stop";
          const outBytes = Buffer.byteLength(JSON.stringify(reply), "utf8");
          const outTokens = Math.max(4, Math.ceil(outBytes / 4));
          const usage = {
            prompt_tokens: estInTokens,
            completion_tokens: outTokens,
            total_tokens: estInTokens + outTokens,
            prompt_tokens_details: { cached_tokens: estCachedTokens },
          };
          const completionId = `chatcmpl-bench-${++chatSeq}`;
          const created = Math.floor(Date.now() / 1000);
          const modelId = String(body.model ?? "bench-coder");

          if (body.stream) {
            res.writeHead(200, {
              "content-type": "text/event-stream; charset=utf-8",
              "cache-control": "no-cache",
              connection: "keep-alive",
            });
            const emit = (p: Record<string, unknown>) =>
              res.write(`data: ${JSON.stringify(p)}\n\n`);
            if (reply.text) {
              emit({
                id: completionId,
                object: "chat.completion.chunk",
                created,
                model: modelId,
                choices: [{ index: 0, delta: { role: "assistant", content: reply.text }, finish_reason: null }],
              });
            }
            if (toolCalls.length > 0) {
              emit({
                id: completionId,
                object: "chat.completion.chunk",
                created,
                model: modelId,
                choices: [{ index: 0, delta: { role: "assistant", tool_calls: toolCalls }, finish_reason: null }],
              });
            }
            emit({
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

          const latencyMs = performance.now() - t0;
          pushChat({
            requestIndex: chatSeq,
            sessionIndex: reqSessionIdx,
            latencyMs,
            ttftMs: latencyMs,
            frameBytes: frame.byteLength,
            lcpBytesWithPrev: lcpBytes,
            messageCount: messages.length,
            lcpMessageCountWithPrev: lcpMsgs,
            systemPromptSha256: sysSha,
            inputTokensTotal: estInTokens,
            cachedInputTokens: estCachedTokens,
            uncachedInputTokens: estInTokens - estCachedTokens,
            outputTokens: outTokens,
            cacheTokenSource: "wire_lcp_estimate",
          });
          return;
        }

        // Live streaming/JSON pass-through to isolated chat endpoint.
        const live = params.live!;
        const upstreamBase = live.chatEndpoint.replace(/\/+$/u, "");
        const upstreamUrl = upstreamBase.endsWith("/chat/completions")
          ? upstreamBase
          : `${upstreamBase}/chat/completions`;
        const outboundBody: Record<string, unknown> = { ...body };
        if (typeof live.chatTemperature === "number") {
          outboundBody.temperature = live.chatTemperature;
        }
        if (outboundBody.stream) {
          outboundBody.stream_options = {
            ...(asRecord(outboundBody.stream_options) ?? {}),
            include_usage: true,
          };
        }
        const headers: Record<string, string> = { "content-type": "application/json" };
        if (live.chatApiKey) headers.authorization = `Bearer ${live.chatApiKey}`;

        const disconnect = bindClientDisconnectAbort(res);
        let ttftMs = 0;
        let outBytes = 0;
        let lastJsonUsage: Record<string, unknown> = {};
        const mergeSseLine = (rawLine: string): void => {
          const trimmed = rawLine.trim();
          if (!trimmed.startsWith("data:") || trimmed === "data: [DONE]") return;
          try {
            const chunk = JSON.parse(trimmed.slice(5).trim()) as Record<string, unknown>;
            if (chunk.usage) lastJsonUsage = { ...lastJsonUsage, usage: chunk.usage };
            if (chunk.timings) lastJsonUsage = { ...lastJsonUsage, timings: chunk.timings };
          } catch {
            // ignore partial chunk
          }
        };

        try {
          const upstream = await fetch(upstreamUrl, {
            method: "POST",
            headers,
            body: JSON.stringify(outboundBody),
            signal: disconnect.signal,
          });
          if (!res.destroyed) {
            res.writeHead(upstream.status, {
              "content-type": upstream.headers.get("content-type") ?? "application/json",
            });
          }
          if (upstream.body) {
            const reader = upstream.body.getReader();
            const decoder = new TextDecoder();
            let sseCarry = "";
            while (true) {
              const { done, value } = await reader.read();
              if (done) break;
              if (ttftMs === 0) ttftMs = performance.now() - t0;
              outBytes += value.byteLength;
              if (!res.destroyed) res.write(value);
              if (body.stream) {
                sseCarry += decoder.decode(value, { stream: true });
                const lines = sseCarry.split("\n");
                sseCarry = lines.pop() ?? "";
                for (const line of lines) mergeSseLine(line);
              } else {
                sseCarry += decoder.decode(value, { stream: true });
              }
            }
            sseCarry += decoder.decode();
            if (body.stream) {
              if (sseCarry.trim().length > 0) mergeSseLine(sseCarry);
            } else if (sseCarry.trim().length > 0) {
              try {
                lastJsonUsage = JSON.parse(sseCarry) as Record<string, unknown>;
              } catch {
                // ignore non-json upstream response
              }
            }
          }
          if (!res.destroyed) res.end();
        } catch (err) {
          if (!res.destroyed && !res.headersSent && !disconnect.signal.aborted) {
            try {
              res.writeHead(502, { "content-type": "application/json" });
              res.end(JSON.stringify({ error: String(err) }));
            } catch {
              // client socket already closed
            }
          } else if (!res.destroyed && !res.writableEnded && !disconnect.signal.aborted) {
            try {
              res.end();
            } catch {
              // client socket already closed
            }
          }
        } finally {
          disconnect.cleanup();
        }

        const latencyMs = performance.now() - t0;
        const estOutTokens = Math.max(1, Math.ceil(outBytes / 4));
        const { inputTotal, output } = parsePromptAndCompletionTokens(
          lastJsonUsage,
          estInTokens,
          estOutTokens,
        );
        const reportedCached = parseReportedCachedTokens(lastJsonUsage);
        const cachedInputTokens =
          reportedCached !== null ? Math.min(inputTotal, Math.max(0, reportedCached)) : estCachedTokens;

        pushChat({
          requestIndex: ++chatSeq,
          sessionIndex: reqSessionIdx,
          latencyMs,
          ttftMs: ttftMs || latencyMs,
          frameBytes: frame.byteLength,
          lcpBytesWithPrev: lcpBytes,
          messageCount: messages.length,
          lcpMessageCountWithPrev: lcpMsgs,
          systemPromptSha256: sysSha,
          inputTokensTotal: inputTotal,
          cachedInputTokens,
          uncachedInputTokens: Math.max(0, inputTotal - cachedInputTokens),
          outputTokens: output,
          cacheTokenSource: reportedCached !== null ? "provider" : "wire_lcp_estimate",
        });
        return;
      }

      if (
        req.method === "POST" &&
        (urlPath === "/v1/systemone" ||
          urlPath === "/systemone" ||
          urlPath === "/v1/decision" ||
          urlPath === "/decision" ||
          urlPath === "/v1/classify" ||
          urlPath === "/classify")
      ) {
        const t0 = performance.now();
        const questions = asRecord(body.questions) ?? asRecord(asRecord(body.context)?.questions) ?? {};
        const questionIds = Object.keys(questions);
        const state = asRecord(body.state) ?? asRecord(asRecord(body.context)?.state) ?? {};
        const estIn = Math.max(1, Math.ceil(rawBuf.byteLength / 4));

        if (params.mode === "deterministic") {
          const answers = scoreDeterministicClassifier({
            state,
            questions: questions as Record<string, Record<string, unknown>>,
            goldenByPrompt,
            goldenStagingBySummary,
            overrides: activeOverrides,
          });
          const outPayload = {
            id: `sys1-bench-${++clsSeq}`,
            answers,
            usage: { input_tokens: estIn, output_tokens: Math.max(2, questionIds.length * 2) },
          };
          const outStr = JSON.stringify(outPayload);
          res.writeHead(200, { "content-type": "application/json" });
          res.end(outStr);
          pushCls({
            requestIndex: clsSeq,
            sessionIndex: reqSessionIdx,
            urlPath,
            questionIds,
            latencyMs: performance.now() - t0,
            httpStatus: 200,
            timedOutOrAborted: false,
            inputTokens: estIn,
            outputTokens: outPayload.usage.output_tokens,
          });
          return;
        }

        // Live isolated classifier pass-through.
        const live = params.live!;
        if (!live.classifierEndpoint) {
          const outStr = JSON.stringify({
            error: "Classifier disabled (no classifierEndpoint configured)",
          });
          res.writeHead(503, { "content-type": "application/json" });
          res.end(outStr);
          pushCls({
            requestIndex: ++clsSeq,
            sessionIndex: reqSessionIdx,
            urlPath,
            questionIds,
            latencyMs: performance.now() - t0,
            httpStatus: 503,
            timedOutOrAborted: true,
            inputTokens: estIn,
            outputTokens: 0,
          });
          return;
        }
        const clsBase = live.classifierEndpoint.replace(/\/+$/u, "");
        const suffix = urlPath.startsWith("/v1/") ? urlPath.slice(3) : urlPath;
        const upstreamUrl = `${clsBase}${suffix}`;
        const headers: Record<string, string> = { "content-type": "application/json" };
        if (live.classifierApiKey) headers.authorization = `Bearer ${live.classifierApiKey}`;
        const disconnect = bindClientDisconnectAbort(res);
        let httpStatus = 502;
        let timedOutOrAborted = false;
        let outText = "";
        let clsIn = estIn;
        let clsOut = Math.max(1, questionIds.length * 2);
        try {
          const upstream = await fetch(upstreamUrl, {
            method: "POST",
            headers,
            body: new Uint8Array(rawBuf),
            signal: disconnect.signal,
          });
          httpStatus = upstream.status;
          outText = await upstream.text();
          if (!res.destroyed) {
            res.writeHead(upstream.status, {
              "content-type": upstream.headers.get("content-type") ?? "application/json",
            });
            res.end(outText);
          }
          try {
            const parsed = JSON.parse(outText) as Record<string, unknown>;
            const toks = parsePromptAndCompletionTokens(parsed, estIn, clsOut);
            clsIn = toks.inputTotal;
            clsOut = toks.output;
          } catch {
            // keep byte-derived estimate
          }
        } catch (err) {
          timedOutOrAborted = true;
          if (!res.destroyed && !res.headersSent && !disconnect.signal.aborted) {
            try {
              res.writeHead(502, { "content-type": "application/json" });
              res.end(JSON.stringify({ error: String(err) }));
            } catch {
              // client socket already closed
            }
          }
        } finally {
          disconnect.cleanup();
        }
        if (disconnect.signal.aborted) timedOutOrAborted = true;
        pushCls({
          requestIndex: ++clsSeq,
          sessionIndex: reqSessionIdx,
          urlPath,
          questionIds,
          latencyMs: performance.now() - t0,
          httpStatus,
          timedOutOrAborted,
          inputTokens: clsIn,
          outputTokens: clsOut,
        });
        return;
      }

      if (
        params.mode === "live" &&
        req.method === "POST" &&
        (urlPath === "/tokenize" ||
          urlPath === "/apply-template" ||
          urlPath === "/completion")
      ) {
        const t0 = performance.now();
        const live = params.live!;
        if (!live.classifierEndpoint) {
          const outStr = JSON.stringify({
            error: "Classifier disabled (no classifierEndpoint configured)",
          });
          res.writeHead(503, { "content-type": "application/json" });
          res.end(outStr);
          pushCls({
            requestIndex: ++clsSeq,
            sessionIndex: reqSessionIdx,
            urlPath,
            questionIds: [],
            latencyMs: performance.now() - t0,
            httpStatus: 503,
            timedOutOrAborted: true,
            inputTokens: Math.max(1, Math.ceil(rawBuf.byteLength / 4)),
            outputTokens: 0,
          });
          return;
        }
        const clsRoot = live.classifierEndpoint.replace(/\/+$/u, "").replace(/\/v1$/u, "");
        const upstreamUrl = `${clsRoot}${urlPath}`;
        const headers: Record<string, string> = { "content-type": "application/json" };
        if (live.classifierApiKey) headers.authorization = `Bearer ${live.classifierApiKey}`;
        const disconnect = bindClientDisconnectAbort(res);
        let httpStatus = 502;
        let timedOutOrAborted = false;
        let clsIn = Math.max(1, Math.ceil(rawBuf.byteLength / 4));
        let clsOut = 1;
        try {
          const upstream = await fetch(upstreamUrl, {
            method: "POST",
            headers,
            body: new Uint8Array(rawBuf),
            signal: disconnect.signal,
          });
          httpStatus = upstream.status;
          const outText = await upstream.text();
          if (!res.destroyed) {
            res.writeHead(upstream.status, {
              "content-type": upstream.headers.get("content-type") ?? "application/json",
            });
            res.end(outText);
          }
          if (urlPath === "/completion") {
            try {
              const parsed = JSON.parse(outText) as Record<string, unknown>;
              const timings = asRecord(parsed.timings);
              if (typeof parsed.tokens_evaluated === "number") clsIn = parsed.tokens_evaluated;
              else if (typeof timings?.prompt_n === "number") clsIn = timings.prompt_n;
              if (typeof parsed.tokens_predicted === "number") clsOut = parsed.tokens_predicted;
              else if (typeof timings?.predicted_n === "number") clsOut = timings.predicted_n;
            } catch {
              // keep byte-derived estimate
            }
          }
        } catch (err) {
          timedOutOrAborted = true;
          if (!res.destroyed && !res.headersSent && !disconnect.signal.aborted) {
            try {
              res.writeHead(502, { "content-type": "application/json" });
              res.end(JSON.stringify({ error: String(err) }));
            } catch {
              // client socket already closed
            }
          }
        } finally {
          disconnect.cleanup();
        }
        if (urlPath === "/completion") {
          if (disconnect.signal.aborted) timedOutOrAborted = true;
          pushCls({
            requestIndex: ++clsSeq,
            sessionIndex: reqSessionIdx,
            urlPath,
            questionIds: ["llama_cpp_completion"],
            latencyMs: performance.now() - t0,
            httpStatus,
            timedOutOrAborted,
            inputTokens: clsIn,
            outputTokens: clsOut,
          });
        }
        return;
      }

      res.writeHead(404, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: `Unhandled route: ${req.method} ${urlPath}` }));
    } catch (err) {
      if (!res.headersSent) {
        res.writeHead(500, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: err instanceof Error ? err.message : String(err) }));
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

  const port = (server.address() as AddressInfo).port;
  return {
    baseUrl: `http://127.0.0.1:${port}/v1`,
    port,
    beginSession: (sessionIndex, replies = [], overrides = []) => {
      currentSessionIdx = sessionIndex;
      chatQueue = [...replies];
      activeOverrides = [...overrides];
      prevFrame = null;
      prevMessages = null;
    },
    getSessionMetrics: (sessionIndex) => ({
      chatTurns: [...(chatBySession.get(sessionIndex) ?? [])],
      classifierRpcs: [...(clsBySession.get(sessionIndex) ?? [])],
    }),
    close: async () => {
      await new Promise<void>((resolve) => {
        server.closeAllConnections?.();
        server.close(() => resolve());
      });
    },
  };
}
