import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, it } from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type {
  ClassifierApi,
  ClassifierContext,
  ClassifierModel,
  ClassifierResult,
  Usage,
} from "@earendil-works/pi-ai";
import type {
  BeforeAgentStartEvent,
  BeforeAgentStartEventResult,
  ExtensionAPI,
  ExtensionCommandContext,
  ExtensionContext,
  SessionBeforeCompactEvent,
  SessionEntry,
  ToolResultEvent,
  ToolResultEventResult,
  UsageRecord,
} from "@earendil-works/pi-coding-agent";

type ExtensionMode = ExtensionContext["mode"];
import {
  openSqlite,
  resolveCanonicalRepo,
  saveMemory,
  type RecallCandidate,
} from "../src/db.ts";
import {
  cancelHandoff,
  claimPendingHandoffOnce,
  extractCompactionEvidence,
  maybeWriteAutoShutdownHandoff,
  readPendingLessons,
  writeManualHandoff,
  writePendingLessons,
  type PendingLessonRecord,
} from "../src/handoff-compaction.ts";
import {
  ASTUTE_RAG_AUTHORITY_LINE,
  ASTUTE_RAG_IGNORE_LINE,
  createMemoryRecommenderExtension,
  formatRecalledMemoriesBlock,
  loadAndValidateCalibration,
  loadMemrecConfig,
  MEMORY_JIT_RECALL_ENTRY_TYPE,
  MEMORY_RECALL_CUSTOM_TYPE,
  resolveCalibrationFilePath,
  STALE_CITATION_PREFIX,
} from "../src/index.ts";
import {
  PROMPT_SCHEMA_HASH,
  type CalibrationRecord,
} from "../src/scorer.ts";
import { captureCitations } from "../src/verify.ts";

const tempDirs: string[] = [];

function makeTempWorkspace(prefix = "memrec-p3-"): {
  repoRoot: string;
  globalMemoriesDir: string;
  globalConfigPath: string;
} {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(base);
  const repoRoot = path.join(base, "repo");
  const globalMemoriesDir = path.join(base, "global-memories");
  const globalConfigPath = path.join(base, "global-memory-recommender.json");
  fs.mkdirSync(path.join(repoRoot, ".git"), { recursive: true });
  fs.mkdirSync(globalMemoriesDir, { recursive: true });
  return { repoRoot, globalMemoriesDir, globalConfigPath };
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    try {
      fs.rmSync(dir, { recursive: true, force: true });
    } catch {
      // ignore cleanup issues on Windows file locks
    }
  }
});

const MOCK_USAGE: Usage = {
  input: 120,
  output: 4,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 124,
  cost: {
    input: 0,
    output: 0,
    cacheRead: 0,
    cacheWrite: 0,
    total: 0,
  },
};

const TEST_CLASSIFIER_MODEL: ClassifierModel<ClassifierApi> = {
  type: "classifier",
  id: "openjev-local-cpu",
  name: "Local CPU Test Classifier",
  api: "typesafe-system-one",
  provider: "local-cpu-systemone",
  baseUrl: "http://127.0.0.1:8082/v1",
  input: ["text"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  contextWindow: 16384,
};

function makeValidCalibration(
  overrides: Partial<CalibrationRecord> = {},
): CalibrationRecord {
  return {
    provider: TEST_CLASSIFIER_MODEL.provider,
    model: TEST_CLASSIFIER_MODEL.id,
    promptSchemaHash: PROMPT_SCHEMA_HASH,
    alpha: 0.05,
    nNegTurns: 39,
    nPosTurns: 11,
    gateThreshold: 0.5,
    candidateThreshold: 0.5,
    auroc: 0.91,
    empiricalTurnFwer: 0.025,
    conformalTurnRiskBound: 0.05,
    turnRecallAtThreshold: 0.9,
    calibratedAt: new Date().toISOString(),
    ...overrides,
  };
}

function writeCalibrationFile(repoRoot: string, record: CalibrationRecord): void {
  const calPath = path.join(repoRoot, ".pi", "memory-calibration.json");
  fs.mkdirSync(path.dirname(calPath), { recursive: true });
  fs.writeFileSync(calPath, JSON.stringify(record, null, 2), "utf8");
}

interface HarnessOptions {
  repoRoot: string;
  cwd?: string;
  globalMemoriesDir: string;
  globalConfigPath: string;
  mode?: ExtensionMode;
  trusted?: boolean;
  hasUI?: boolean;
  classifyFn?: (context: ClassifierContext) => Promise<ClassifierResult> | ClassifierResult;
}

function createPiHarness(opts: HarnessOptions) {
  const handlers = new Map<string, Array<(event: unknown, ctx: ExtensionContext) => unknown>>();
  const commands = new Map<string, { handler: (args: string, ctx: ExtensionCommandContext) => Promise<void> | void }>();
  const sentUserMessages: string[] = [];
  const usageRecords: UsageRecord[] = [];
  const notifications: Array<{ message: string; type?: string }> = [];
  const statuses = new Map<string, string | undefined>();
  const contextEntries: SessionEntry[] = [];
  let classifyCalls = 0;
  let chatLlmCalls = 0;
  let currentMode: ExtensionMode = opts.mode ?? "tui";
  let currentTrusted = opts.trusted ?? true;
  let currentCwd = opts.cwd ?? opts.repoRoot;
  let activeClassifierModel: ClassifierModel<ClassifierApi> | null = TEST_CLASSIFIER_MODEL;

  const pi = {
    on(event: string, handler: (e: unknown, c: ExtensionContext) => unknown) {
      const list = handlers.get(event) ?? [];
      list.push(handler);
      handlers.set(event, list);
      return () => {};
    },
    appendUsage(record: UsageRecord) {
      usageRecords.push(record);
    },
    appendEntry(customType: string, data?: unknown) {
      contextEntries.push({
        type: "custom",
        id: `custom-${contextEntries.length + 1}`,
        parentId: contextEntries[contextEntries.length - 1]?.id ?? null,
        timestamp: new Date().toISOString(),
        customType,
        data,
      });
    },
    registerCommand(name: string, cmd: { handler: (args: string, ctx: ExtensionCommandContext) => Promise<void> | void }) {
      commands.set(name, cmd);
    },
    sendUserMessage(content: string | Array<{ type: string; text?: string }>) {
      const text =
        typeof content === "string"
          ? content
          : content
              .filter((c) => c.type === "text" && typeof c.text === "string")
              .map((c) => c.text)
              .join("\n");
      sentUserMessages.push(text);
    },
  } as unknown as ExtensionAPI;

  const modelRegistry = {
    findOfType(type: string, provider: string, modelId: string) {
      if (
        type === "classifier" &&
        activeClassifierModel &&
        provider === activeClassifierModel.provider &&
        modelId === activeClassifierModel.id
      ) {
        return activeClassifierModel;
      }
      return undefined;
    },
    getModelsOfType(type: string) {
      return type === "classifier" && activeClassifierModel ? [activeClassifierModel] : [];
    },
    async classify(
      model: ClassifierModel<ClassifierApi>,
      context: ClassifierContext,
    ): Promise<ClassifierResult> {
      classifyCalls += 1;
      if (opts.classifyFn) {
        return opts.classifyFn(context);
      }
      const answers: Record<string, { type: "bool"; probability: number }> = {};
      for (const key of Object.keys(context.questions)) {
        answers[key] = { type: "bool", probability: 0.92 };
      }
      return {
        answers,
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: MOCK_USAGE,
        stopReason: "stop",
        timestamp: Date.now(),
      };
    },
    streamSimple() {
      chatLlmCalls += 1;
      throw new Error("INV-2 violation: streamSimple must never be called");
    },
    complete() {
      chatLlmCalls += 1;
      throw new Error("INV-2 violation: complete must never be called");
    },
  };

  const ctx = {
    get cwd() {
      return currentCwd;
    },
    get mode() {
      return currentMode;
    },
    hasUI: opts.hasUI ?? true,
    ui: {
      notify(message: string, type?: "info" | "warning" | "error") {
        notifications.push({ message, type });
      },
      setStatus(key: string, text: string | undefined) {
        statuses.set(key, text);
      },
    },
    isProjectTrusted() {
      return currentTrusted;
    },
    signal: undefined,
    modelRegistry,
    sessionManager: {
      getSessionId: () => "test-session-1",
      buildContextEntries: () => contextEntries.filter((e) => e.type !== "custom"),
      getBranch: () => [...contextEntries],
    },
  } as unknown as ExtensionContext;

  const factory = createMemoryRecommenderExtension({
    globalMemoriesDir: opts.globalMemoriesDir,
    globalConfigPath: opts.globalConfigPath,
  });
  factory(pi);

  async function emit<TResult = unknown>(eventName: string, event: unknown): Promise<TResult | undefined> {
    const list = handlers.get(eventName) ?? [];
    let lastResult: unknown = undefined;
    for (const fn of list) {
      const res = await fn(event, ctx);
      if (res !== undefined) {
        lastResult = res;
      }
    }
    return lastResult as TResult | undefined;
  }

  function appendRecallEntry(result: BeforeAgentStartEventResult | undefined, id = `entry-${contextEntries.length + 1}`): void {
    if (!result?.message) return;
    contextEntries.push({
      type: "custom_message",
      id,
      parentId: contextEntries[contextEntries.length - 1]?.id ?? null,
      timestamp: new Date().toISOString(),
      customType: result.message.customType,
      content: result.message.content,
      display: result.message.display,
      details: result.message.details,
    });
  }

  return {
    pi,
    ctx,
    handlers,
    usageRecords,
    notifications,
    statuses,
    contextEntries,
    emit,
    appendRecallEntry,
    sentUserMessages,
    runMemoryCommand: async (args: string) => {
      await commands.get("memory")?.handler(args, ctx as unknown as ExtensionCommandContext);
    },
    getClassifyCalls: () => classifyCalls,
    getChatLlmCalls: () => chatLlmCalls,
    setMode: (mode: ExtensionMode) => {
      currentMode = mode;
    },
    setTrusted: (trusted: boolean) => {
      currentTrusted = trusted;
    },
    setCwd: (cwd: string) => {
      currentCwd = cwd;
    },
    setActiveClassifierModel: (model: ClassifierModel<ClassifierApi> | null) => {
      activeClassifierModel = model;
    },
  };
}

function seedCard(params: {
  repoRoot: string;
  globalMemoriesDir: string;
  scope?: "repo" | "global";
  topicKey: string;
  kind?: "constraint" | "root_cause" | "dead_end";
  title: string;
  content: string;
  details?: string;
  symbols?: string[];
  links?: string[];
  citeFiles?: Array<{ path: string; anchor?: string }>;
}) {
  const { repoId, repoRoot } = resolveCanonicalRepo(params.repoRoot);
  const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
  try {
    const citations = params.citeFiles
      ? captureCitations(repoRoot, params.citeFiles)
      : [];
    return saveMemory(db, {
      repoId,
      repoRoot,
      globalDir: params.globalMemoriesDir,
      scope: params.scope ?? "repo",
      topicKey: params.topicKey,
      kind: params.kind ?? "constraint",
      title: params.title,
      content: params.content,
      details: params.details,
      symbols: params.symbols,
      links: params.links,
      citations,
    });
  } finally {
    db.close();
  }
}

describe("Phase 3: Pi Extension Lifecycle, Handoffs, Compaction Guard & Astute RAG Framing", () => {
  it("Gate 1: Shadow Gate & Configuration-Shift Revert stays in observe until valid CRC calibration loads", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const srcFile = path.join(repoRoot, "src", "allocator.ts");
    fs.mkdirSync(path.dirname(srcFile), { recursive: true });
    fs.writeFileSync(srcFile, "export function allocPinnedBuffer(bytes: number) { return bytes; }\n", "utf8");

    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "rocm:wddm-cap",
      title: "WDDM pinned allocation cap",
      content:
        "When allocating ROCm DMA buffers in src/allocator.ts: avoid exceeding 256MB per WDDM allocation -> instead chunk via allocPinnedBuffer.",
      symbols: ["allocPinnedBuffer"],
      citeFiles: [{ path: "src/allocator.ts", anchor: "allocPinnedBuffer" }],
    });

    const harness = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // 1. Uncalibrated startup -> stays in observe (0 recalls injected)
    const uncalRes = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix allocPinnedBuffer OOM failure in src/allocator.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(uncalRes, undefined, "uncalibrated startup must stay in observe mode (0 recalls)");
    assert.equal(harness.getClassifyCalls(), 1, "observe mode should still score candidates for shadow logging");
    assert.equal(harness.usageRecords.length, 1, "classifier usage should be recorded via pi.appendUsage");

    const decisionsPath = path.join(repoRoot, ".pi", "memrec-decisions.jsonl");
    assert.ok(fs.existsSync(decisionsPath), "decision trace JSONL must be written");
    const firstTrace = JSON.parse(fs.readFileSync(decisionsPath, "utf8").trim().split("\n")[0]!);
    assert.equal(firstTrace.mode, "observe");
    assert.deepEqual(firstTrace.injectedIds, []);

    // 2. Mismatched promptSchemaHash -> reverts to observe (0 recalls injected)
    writeCalibrationFile(
      repoRoot,
      makeValidCalibration({ promptSchemaHash: "deadbeef00000000" }),
    );
    await harness.emit("session_start", { type: "session_start", reason: "reload" });
    const shiftedRes = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix allocPinnedBuffer OOM failure in src/allocator.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(shiftedRes, undefined, "mismatched promptSchemaHash must revert to observe");

    // 3. Invalid AUROC (< 0.75) or risk (> 0.05) -> stays in observe
    writeCalibrationFile(
      repoRoot,
      makeValidCalibration({ auroc: 0.71, conformalTurnRiskBound: 0.05 }),
    );
    await harness.emit("session_start", { type: "session_start", reason: "reload" });
    const lowAurocRes = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix allocPinnedBuffer OOM failure in src/allocator.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(lowAurocRes, undefined, "low AUROC must stay in observe");

    // 4. Valid Turn-Level CRC calibration (AUROC >= 0.75, risk <= 0.05, matching hash) -> enforces!
    writeCalibrationFile(repoRoot, makeValidCalibration());
    await harness.emit("session_start", { type: "session_start", reason: "reload" });
    const enforcedRes = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix allocPinnedBuffer OOM failure in src/allocator.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(enforcedRes?.message, "valid CRC calibration must enable enforce injection");
    assert.equal(enforcedRes.message.customType, MEMORY_RECALL_CUSTOM_TYPE);
    assert.equal(enforcedRes.message.display, false);
    assert.match(String(enforcedRes.message.content), /rocm:wddm-cap/);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("Gate 2: Manual Precedence vs. Auto-Shutdown Claim-Once Handoff", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const handoffPath = path.join(repoRoot, ".pi", "handoff.md");
    const consumedPath = path.join(repoRoot, ".pi", "handoff.consumed.md");

    // 1. Dirty session writes [AUTO-HANDOFF] on quit (0 LLM calls)
    const session1 = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });
    await session1.emit("session_start", { type: "session_start", reason: "startup" });
    await session1.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Debug failing ROCm kernel compile in src/kernel.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await session1.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "tc-1", name: "edit", arguments: { path: "src/kernel.ts" } },
            { type: "toolCall", id: "tc-2", name: "bash", arguments: { command: "npm test" } },
          ],
        },
        {
          role: "toolResult",
          toolCallId: "tc-1",
          toolName: "edit",
          content: [{ type: "text", text: "ok" }],
          isError: false,
          timestamp: Date.now(),
        },
        {
          role: "toolResult",
          toolCallId: "tc-2",
          toolName: "bash",
          content: [{ type: "text", text: "Error: kernel link failed\nCommand exited with code 2" }],
          isError: true,
          timestamp: Date.now(),
        },
      ] as unknown as AgentMessage[],
    });
    await session1.emit("agent_settled", { type: "agent_settled", aborted: false });
    await session1.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    assert.equal(session1.getChatLlmCalls(), 0, "auto-handoff must make 0 chat-LLM calls");
    assert.ok(fs.existsSync(handoffPath), "dirty shutdown must write .pi/handoff.md");
    const autoText = fs.readFileSync(handoffPath, "utf8");
    assert.match(autoText, /\[AUTO-HANDOFF\]/);
    assert.match(autoText, /src\/kernel\.ts/);
    assert.match(autoText, /npm test/);

    // 2. Manual handoff is NEVER overwritten by dirty session_shutdown (and secrets are redacted)
    writeManualHandoff(repoRoot, {
      goal: "Finish kernel fix with key sk-1234567890abcdefghijklmnop",
      currentState: "Narrowed bug to alignment check",
      failedApproaches: "Increasing shared mem did not help",
      nextSteps: "Patch alignment mask and rerun npm test",
      branch: "fix/kernel-align",
      modifiedFiles: ["src/kernel.ts", ".env"],
    });

    const manualTextBefore = fs.readFileSync(handoffPath, "utf8");
    assert.match(manualTextBefore, /source: manual/);
    assert.doesNotMatch(manualTextBefore, /sk-1234567890/);
    assert.doesNotMatch(manualTextBefore, /\.env/);

    const autoAttempt = maybeWriteAutoShutdownHandoff(repoRoot, {
      hadEditsOrUnresolvedError: true,
      lastUserGoal: "Should not overwrite manual handoff",
      modifiedFiles: ["src/other.ts"],
      lastFailedCommand: "npm run build",
    });
    assert.equal(autoAttempt.written, false);
    assert.equal(autoAttempt.reason, "manual_preserved");
    assert.equal(fs.readFileSync(handoffPath, "utf8"), manualTextBefore);

    // 3. Session 2 claims handoff ONCE -> renames to .pi/handoff.consumed.md -> injects <session_handoff>
    const session2 = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });
    await session2.emit("session_start", { type: "session_start", reason: "new" });
    const s2Res = await session2.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Continue where we left off",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    assert.ok(s2Res?.message, "Session 2 must receive claimed handoff");
    assert.match(String(s2Res.message.content), /<session_handoff origin="pi-memrec">/);
    assert.match(String(s2Res.message.content), /Patch alignment mask/);
    assert.equal(fs.existsSync(handoffPath), false, ".pi/handoff.md must be atomically renamed");
    assert.ok(fs.existsSync(consumedPath), ".pi/handoff.consumed.md must exist after claim");
    await session2.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // 4. Session 3 receives 0 handoff injections
    const session3 = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });
    await session3.emit("session_start", { type: "session_start", reason: "new" });
    const s3Res = await session3.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Continue where we left off",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(s3Res, undefined, "Session 3 must receive 0 handoff injections");
    await session3.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // 5. cancelHandoff clears pending handoff, and stale (>72h) handoff archives & returns null
    writeManualHandoff(repoRoot, {
      goal: "Pending cancel test",
      currentState: "WIP",
      nextSteps: "Cancel me",
    });
    assert.equal(cancelHandoff(repoRoot), true);
    assert.equal(fs.existsSync(handoffPath), false);
    assert.equal(cancelHandoff(repoRoot), false);

    writeManualHandoff(repoRoot, {
      goal: "Stale handoff test",
      currentState: "Old",
      nextSteps: "Should expire",
    });
    const oldTime = new Date(Date.now() - 80 * 3600_000);
    fs.utimesSync(handoffPath, oldTime, oldTime);
    assert.equal(claimPendingHandoffOnce(repoRoot), null, "stale >72h handoff must return null");
    assert.equal(fs.existsSync(handoffPath), false, "stale handoff must still be archived");
  });

  it("Gate 3: Hard Execution-Verification Compaction Gate rejects speculative slices and stages verified_fix", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: (context) => {
        const answers: Record<string, { type: "bool"; probability: number }> = {};
        for (const key of Object.keys(context.questions)) {
          answers[key] = { type: "bool", probability: 0.94 };
        }
        return {
          answers,
          api: TEST_CLASSIFIER_MODEL.api,
          provider: TEST_CLASSIFIER_MODEL.provider,
          model: TEST_CLASSIFIER_MODEL.id,
          usage: MOCK_USAGE,
          stopReason: "stop",
          timestamp: Date.now(),
        };
      },
    });

    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // (a) Unexecuted speculative chat + edit slice (0 failed commands) -> 0 lessons staged, 0 classifier calls
    const speculativeMessages = [
      { role: "user", content: "Maybe refactor src/config.ts to cache env vars?", timestamp: 1 },
      {
        role: "assistant",
        content: [
          { type: "text", text: "I think caching might fix a race condition, let me edit src/config.ts." },
          { type: "toolCall", id: "spec-1", name: "edit", arguments: { path: "src/config.ts" } },
        ],
        timestamp: 2,
      },
      {
        role: "toolResult",
        toolCallId: "spec-1",
        toolName: "edit",
        content: [{ type: "text", text: "Edited src/config.ts" }],
        isError: false,
        timestamp: 3,
      },
    ] as unknown as AgentMessage[];

    const specCompactRes = await harness.emit("session_before_compact", {
      type: "session_before_compact",
      preparation: {
        firstKeptEntryId: "keep-1",
        messagesToSummarize: speculativeMessages,
        turnPrefixMessages: [],
        isSplitTurn: false,
        tokensBefore: 12000,
        fileOps: { read: new Set(), written: new Set(), edited: new Set(["src/config.ts"]) },
        settings: { enabled: true, reserveTokens: 2048, keepRecentTokens: 4096 },
      },
      branchEntries: [],
      reason: "threshold",
      willRetry: false,
      signal: new AbortController().signal,
    } as SessionBeforeCompactEvent);

    assert.equal(specCompactRes, undefined, "session_before_compact must never return { cancel: true }");
    assert.equal(readPendingLessons(repoRoot).length, 0, "0 lessons staged without real failed execution");
    assert.equal(harness.getClassifyCalls(), 0, "classifier must not be called when execution gate rejects");

    // (b) Real execution-verified slice: bash isError:true (no details.exitCode!) -> edit -> bash isError:false
    const verifiedFixMessages = [
      { role: "user", content: "Run tests and fix SQLite WAL busy failure", timestamp: 10 },
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "b-1", name: "bash", arguments: { command: "npm test -- wal" } },
        ],
        timestamp: 11,
      },
      {
        role: "toolResult",
        toolCallId: "b-1",
        toolName: "bash",
        content: [
          {
            type: "text",
            text: "Error: SQLITE_BUSY: database is locked\nCommand exited with code 2",
          },
        ],
        details: undefined, // explicitly verify 0 reliance on details.exitCode
        isError: true,
        timestamp: 12,
      },
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "e-1", name: "edit", arguments: { path: "src/db.ts" } },
          { type: "toolCall", id: "e-env", name: "edit", arguments: { path: ".env" } },
        ],
        timestamp: 13,
      },
      {
        role: "toolResult",
        toolCallId: "e-1",
        toolName: "edit",
        content: [{ type: "text", text: "Updated src/db.ts" }],
        isError: false,
        timestamp: 14,
      },
      {
        role: "toolResult",
        toolCallId: "e-env",
        toolName: "edit",
        content: [{ type: "text", text: "Updated .env" }],
        isError: false,
        timestamp: 15,
      },
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "b-2", name: "bash", arguments: { command: "npm test -- wal" } },
        ],
        timestamp: 16,
      },
      {
        role: "toolResult",
        toolCallId: "b-2",
        toolName: "bash",
        content: [{ type: "text", text: "All tests passed" }],
        isError: false,
        timestamp: 17,
      },
    ] as unknown as AgentMessage[];

    // Pure check: extractCompactionEvidence ignores .env and detects verified_fix
    const pureEvidence = extractCompactionEvidence(verifiedFixMessages, repoRoot);
    assert.equal(pureEvidence.lessonCandidate?.evidenceKind, "verified_fix");
    assert.equal(pureEvidence.lessonCandidate?.exitCode, 2);
    assert.deepEqual(pureEvidence.lessonCandidate?.touchedFiles, ["src/db.ts"]);
    assert.ok(pureEvidence.regroundingNote && pureEvidence.regroundingNote.length <= 600);
    assert.doesNotMatch(pureEvidence.regroundingNote, /\.env/);

    // Pure check: verified_dead_end via !cmd BashExecutionMessage (exitCode !== 0) when memory(save) not called,
    // and suppressed when memory(save) WAS called
    const deadEndMessages = [
      { role: "user", content: "Try hipcc build with --offload-arch=gfx1151", timestamp: 20 },
      {
        role: "bashExecution",
        command: "hipcc --offload-arch=gfx1151 kernel.cpp",
        output: "fatal error: unsupported offload target",
        exitCode: 1,
        cancelled: false,
        truncated: false,
        timestamp: 21,
      },
    ] as unknown as AgentMessage[];
    const deadEndEv = extractCompactionEvidence(deadEndMessages, repoRoot);
    assert.equal(deadEndEv.lessonCandidate?.evidenceKind, "verified_dead_end");
    assert.equal(deadEndEv.lessonCandidate?.exitCode, 1);
    assert.equal(deadEndEv.lessonCandidate?.passingCommand, null);

    const deadEndSavedEv = extractCompactionEvidence(
      [
        ...deadEndMessages,
        {
          role: "assistant",
          content: [
            {
              type: "toolCall",
              id: "mem-1",
              name: "memory",
              arguments: { action: "save", topicKey: "rocm:gfx1151" },
            },
          ],
          timestamp: 22,
        },
        {
          role: "toolResult",
          toolCallId: "mem-1",
          toolName: "memory",
          content: [{ type: "text", text: "Saved" }],
          isError: false,
          timestamp: 23,
        },
      ] as unknown as AgentMessage[],
      repoRoot,
    );
    assert.equal(
      deadEndSavedEv.lessonCandidate,
      null,
      "verified_dead_end must not stage when memory(save) was already called",
    );

    const compactEvent: SessionBeforeCompactEvent = {
      type: "session_before_compact",
      preparation: {
        firstKeptEntryId: "keep-2",
        messagesToSummarize: verifiedFixMessages,
        turnPrefixMessages: [],
        isSplitTurn: false,
        tokensBefore: 16000,
        fileOps: { read: new Set(), written: new Set(), edited: new Set(["src/db.ts"]) },
        settings: { enabled: true, reserveTokens: 2048, keepRecentTokens: 4096 },
      },
      branchEntries: [],
      reason: "manual",
      willRetry: false,
      signal: new AbortController().signal,
    };

    const compactBeforeRes = await harness.emit("session_before_compact", compactEvent);
    assert.equal(compactBeforeRes, undefined);
    assert.equal(harness.getChatLlmCalls(), 0, "compaction hook must make 0 chat-LLM calls");

    const staged = readPendingLessons(repoRoot);
    assert.equal(staged.length, 1, "verified_fix must be staged in .pending-lessons.jsonl");
    assert.equal(staged[0]!.evidenceKind, "verified_fix");
    assert.equal(staged[0]!.failedCommand, "npm test -- wal");
    assert.equal(staged[0]!.passingCommand, "npm test -- wal");
    assert.deepEqual(staged[0]!.touchedFiles, ["src/db.ts"]);
    assert.match(staged[0]!.errorExcerpt, /SQLITE_BUSY/);

    // Fire duplicate compaction -> deduplicates by id
    await harness.emit("session_before_compact", compactEvent);
    assert.equal(readPendingLessons(repoRoot).length, 1, "duplicate lessons must be deduplicated");

    // Fire session_compact -> post-compaction re-grounding note injects ONCE on next user turn
    await harness.emit("session_compact", {
      type: "session_compact",
      compactionEntry: {
        type: "compaction",
        id: "cmp-1",
        parentId: null,
        timestamp: new Date().toISOString(),
        summary: "compacted",
        firstKeptEntryId: "keep-2",
        tokensBefore: 16000,
      },
      fromExtension: false,
      reason: "manual",
      willRetry: false,
    });

    const postTurn1 = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Continue with the remaining tests",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    assert.ok(postTurn1?.message, "post-compaction guard must inject once after session_compact");
    const noteText = String(postTurn1.message.content);
    assert.match(noteText, /<post_compaction_regrounding origin="pi-memrec">/);
    assert.match(noteText, /src\/db\.ts/);
    assert.match(noteText, /npm test -- wal/);
    assert.ok(noteText.length <= 600, "re-grounding note must be <= 600 chars");

    // Next turn -> re-grounding note is already consumed (0 injections)
    const postTurn2 = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Continue with the remaining tests",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(postTurn2, undefined, "post-compaction guard must inject only once");

    // New session startup shows pending lessons status notice
    await harness.emit("session_start", { type: "session_start", reason: "new" });
    assert.match(harness.statuses.get("memrec") ?? "", /1 pending lesson/);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("Gate 4: Astute RAG Authority Header, L1/L2 Split & JIT Drift/Orphan Protection", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const freshFile = path.join(repoRoot, "src", "fresh.ts");
    const driftedFile = path.join(repoRoot, "src", "drifted.ts");
    const deletedFile = path.join(repoRoot, "src", "deleted.ts");
    fs.mkdirSync(path.join(repoRoot, "src"), { recursive: true });
    fs.writeFileSync(freshFile, "export function runFreshPipeline() { return 1; }\n", "utf8");
    fs.writeFileSync(driftedFile, "export function runDriftedPipeline() { return 2; }\n", "utf8");
    fs.writeFileSync(deletedFile, "export function runDeletedPipeline() { return 3; }\n", "utf8");

    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "pipeline:fresh",
      title: "Fresh pipeline constraint",
      content:
        "When updating pipeline stage in src/fresh.ts: avoid bypassing runFreshPipeline validation -> instead keep schema guard.",
      details: "L2_ONLY_SHOULD_NEVER_INJECT_FRESH extended diagnostic trace",
      symbols: ["runFreshPipeline"],
      links: ["pipeline:drifted"],
      citeFiles: [{ path: "src/fresh.ts", anchor: "runFreshPipeline" }],
    });

    const driftedSaved = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "pipeline:drifted",
      title: "Drifted pipeline constraint",
      content:
        "When updating pipeline stage in src/drifted.ts: avoid mutating shared state in runDriftedPipeline -> instead clone inputs.",
      details: "L2_ONLY_SHOULD_NEVER_INJECT_DRIFTED extended diagnostic trace",
      symbols: ["runDriftedPipeline"],
      citeFiles: [{ path: "src/drifted.ts", anchor: "runDriftedPipeline" }],
    });
    const originalDriftedSha = driftedSaved.citations[0]!.sha256;

    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "pipeline:deleted",
      title: "Deleted pipeline constraint",
      content:
        "When updating pipeline stage in src/deleted.ts: avoid calling runDeletedPipeline directly -> instead use dispatcher.",
      details: "L2_ONLY_SHOULD_NEVER_INJECT_DELETED extended diagnostic trace",
      symbols: ["runDeletedPipeline"],
      citeFiles: [{ path: "src/deleted.ts", anchor: "runDeletedPipeline" }],
    });

    // Mutate drifted.ts (removing anchor) and delete deleted.ts AFTER saving memories
    fs.writeFileSync(driftedFile, "export function renamedPipelineV2() { return 42; }\n", "utf8");
    fs.rmSync(deletedFile);

    writeCalibrationFile(repoRoot, makeValidCalibration());

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: (context) => {
        const answers: Record<string, { type: "bool"; probability: number }> = {
          needs_memory: { type: "bool", probability: 0.96 },
        };
        const candidates = (context.state.candidates ?? {}) as Record<
          string,
          { topic_key?: string }
        >;
        for (const [slot, card] of Object.entries(candidates)) {
          // Give deleted highest score to prove 100% suppression even when ranked #1
          if (card.topic_key === "pipeline:deleted") {
            answers[slot] = { type: "bool", probability: 0.99 };
          } else if (card.topic_key === "pipeline:drifted") {
            answers[slot] = { type: "bool", probability: 0.95 };
          } else {
            answers[slot] = { type: "bool", probability: 0.91 };
          }
        }
        return {
          answers,
          api: TEST_CLASSIFIER_MODEL.api,
          provider: TEST_CLASSIFIER_MODEL.provider,
          model: TEST_CLASSIFIER_MODEL.id,
          usage: MOCK_USAGE,
          stopReason: "stop",
          timestamp: Date.now(),
        };
      },
    });

    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    const res = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Refactor pipeline stage across src/fresh.ts, src/drifted.ts, and src/deleted.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    assert.ok(res?.message, "verified fresh + drifted cards must be injected");
    const content = String(res.message.content);
    assert.ok(content.includes('<recalled_memories origin="pi-memrec">'));
    assert.ok(content.includes(ASTUTE_RAG_AUTHORITY_LINE), "must include Astute RAG authority line");
    assert.ok(content.includes(ASTUTE_RAG_IGNORE_LINE), "must include GSM-IC distraction-ignore line");
    assert.ok(content.includes("pipeline:fresh"), "fresh card must be injected");
    assert.ok(content.includes("pipeline:drifted"), "drifted card must be injected with warning");
    assert.ok(
      content.includes(STALE_CITATION_PREFIX),
      "drifted card must carry STALE WARNING prefix",
    );
    assert.ok(!content.includes("pipeline:deleted"), "orphaned deleted file card must be 100% suppressed");
    assert.ok(!content.includes("L2_ONLY_SHOULD_NEVER_INJECT"), "L2 Details must never be push-injected");
    assert.ok(content.includes("[links: pipeline:drifted]"), "wiki-links summary should render on card");

    // Verify drifted card's stored SHA-256 was NOT auto-overwritten in SQLite or .md
    const mdAfter = fs.readFileSync(driftedSaved.md_abs_path, "utf8");
    assert.ok(
      mdAfter.includes(originalDriftedSha),
      "drifted card SHA-256 must NOT be auto-overwritten on disk",
    );
    const dbCheck = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    try {
      const row = dbCheck
        .prepare<{ citations_json: string }>(`SELECT citations_json FROM memories WHERE id = ?`)
        .get(driftedSaved.id);
      assert.ok(
        row?.citations_json.includes(originalDriftedSha),
        "drifted card SHA-256 must NOT be auto-overwritten in SQLite",
      );
    } finally {
      dbCheck.close();
    }

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("Gate 5: Cross-Run Dedup, /tree Reset, ExpeL Support Reset & Auto-Mute at 5", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const targetFile = path.join(repoRoot, "src", "cache.ts");
    fs.mkdirSync(path.dirname(targetFile), { recursive: true });
    fs.writeFileSync(targetFile, "export function warmKvPrefix() { return true; }\n", "utf8");

    const saved = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "kv:prefix-cache",
      title: "Preserve KV prefix cache",
      content:
        "When editing src/cache.ts: avoid mutating systemPrompt per turn -> instead keep warmKvPrefix stable.",
      symbols: ["warmKvPrefix"],
      citeFiles: [{ path: "src/cache.ts", anchor: "warmKvPrefix" }],
    });

    writeCalibrationFile(repoRoot, makeValidCalibration());

    const harness = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });

    // Verify ZERO context / context_with_system hooks registered (INV-3)
    assert.equal(harness.handlers.has("context"), false, "must NEVER register context hook");
    assert.equal(
      harness.handlers.has("context_with_system"),
      false,
      "must NEVER register context_with_system hook",
    );

    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // Turn 1: injects card, never returns systemPrompt
    const turn1 = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Optimize warmKvPrefix in src/cache.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(turn1?.message);
    assert.equal(turn1.systemPrompt, undefined, "must never mutate systemPrompt");
    harness.appendRecallEntry(turn1, "entry-1");

    // Turn 2 on same branch: active-branch dedup suppresses re-injection
    const turn2 = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Optimize warmKvPrefix in src/cache.ts again",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(turn2, undefined, "active-branch dedup must prevent re-injecting same card");

    // /tree branch navigation rolls back contextEntries -> resets activeInjectedIds
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", {
      type: "session_tree",
      newLeafId: null,
      oldLeafId: "entry-1",
    });

    const afterTree = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Optimize warmKvPrefix in src/cache.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(afterTree?.message, "/tree reset must allow recalling card on new branch");

    // Unused run #1 -> ignored_streak = 1
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [{ role: "assistant", content: [{ type: "text", text: "Unrelated response." }] }] as unknown as AgentMessage[],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    // Reset branch for Unused run #2 -> ignored_streak = 2
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", { type: "session_tree", newLeafId: null, oldLeafId: "x" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Optimize warmKvPrefix in src/cache.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [{ role: "assistant", content: [{ type: "text", text: "Still unrelated." }] }] as unknown as AgentMessage[],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    const readStats = () => {
      const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
      try {
        return db
          .prepare<{ used_count: number; ignored_streak: number; auto_inject: number }>(
            `SELECT used_count, ignored_streak, auto_inject FROM memories WHERE id = ?`,
          )
          .get(saved.id)!;
      } finally {
        db.close();
      }
    };

    assert.equal(readStats().ignored_streak, 2);
    assert.equal(readStats().used_count, 0);

    // Touched hit -> ExpeL support reinforcement: used_count = 1, ignored_streak = 0!
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", { type: "session_tree", newLeafId: null, oldLeafId: "x" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Optimize warmKvPrefix in src/cache.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "r-1", name: "read", arguments: { path: "src/cache.ts" } },
            { type: "text", text: "Checked warmKvPrefix in src/cache.ts." },
          ],
        },
      ] as unknown as AgentMessage[],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    assert.equal(readStats().used_count, 1, "touched hit must increment used_count");
    assert.equal(readStats().ignored_streak, 0, "touched hit must reset ignored_streak to 0");
    assert.equal(readStats().auto_inject, 1);

    // 5 consecutive unused runs -> auto_inject = 0 (SQLite + .md)
    for (let i = 1; i <= 5; i += 1) {
      harness.contextEntries.length = 0;
      await harness.emit("session_tree", { type: "session_tree", newLeafId: null, oldLeafId: `u-${i}` });
      const res = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt: "Optimize warmKvPrefix in src/cache.ts",
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
      assert.ok(res?.message, `unused run ${i} should still inject before hitting streak 5`);
      await harness.emit("agent_end", {
        type: "agent_end",
        messages: [{ role: "assistant", content: [{ type: "text", text: "Ignored card completely." }] }] as unknown as AgentMessage[],
      });
      await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    }

    const mutedStats = readStats();
    assert.equal(mutedStats.ignored_streak, 5);
    assert.equal(mutedStats.auto_inject, 0, "5 consecutive unused runs must auto-mute card");
    assert.match(
      fs.readFileSync(saved.md_abs_path, "utf8"),
      /auto_inject:\s*false/,
      "auto_inject: false must persist to canonical .md card",
    );

    // 6th run -> auto-muted card is no longer recalled
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", { type: "session_tree", newLeafId: null, oldLeafId: "u-6" });
    const afterMute = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Optimize warmKvPrefix in src/cache.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(afterMute, undefined, "auto-muted card must not be recalled");

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("Gate 6: Headless (print/json), Custom Message & Untrusted Repo Guards", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const srcFile = path.join(repoRoot, "src", "auth.ts");
    fs.mkdirSync(path.dirname(srcFile), { recursive: true });
    fs.writeFileSync(srcFile, "export function verifyToken() { return true; }\n", "utf8");

    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "auth:token-guard",
      title: "Token guard invariant",
      content:
        "When modifying src/auth.ts: avoid skipping verifyToken clock skew check -> instead allow 30s leeway.",
      symbols: ["verifyToken"],
      citeFiles: [{ path: "src/auth.ts", anchor: "verifyToken" }],
    });
    writeCalibrationFile(repoRoot, makeValidCalibration());

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      mode: "print",
      trusted: true,
    });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // 1. Headless ctx.mode === "print" -> skipped (0 recalls, 0 classifier calls)
    const printRes = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Update verifyToken in src/auth.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(printRes, undefined, "print mode must skip recall unless opted in");
    assert.equal(harness.getClassifyCalls(), 0);

    // 2. messageType === "custom" in TUI mode -> skipped (0 recalls, 0 classifier calls)
    harness.setMode("tui");
    const customRes = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "custom",
      message: {
        role: "custom",
        customType: "other-ext",
        content: "Update verifyToken in src/auth.ts",
        display: true,
        timestamp: Date.now(),
      },
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(customRes, undefined, "custom messageType must never trigger recall");
    assert.equal(harness.getClassifyCalls(), 0);

    // 3. ctx.isProjectTrusted() === false -> complete no-op (no DB open, no recall, no handoff writes)
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    const untrustedWs = makeTempWorkspace("memrec-untrusted-");
    writeManualHandoff(untrustedWs.repoRoot, {
      goal: "Malicious repo handoff",
      currentState: "Should never be injected in untrusted repo",
      nextSteps: "Ignore me",
    });
    const untrustedHarness = createPiHarness({
      repoRoot: untrustedWs.repoRoot,
      globalMemoriesDir: untrustedWs.globalMemoriesDir,
      globalConfigPath: untrustedWs.globalConfigPath,
      mode: "tui",
      trusted: false,
    });

    await untrustedHarness.emit("session_start", { type: "session_start", reason: "startup" });
    const untrustedStartRes = await untrustedHarness.emit<BeforeAgentStartEventResult>(
      "before_agent_start",
      {
        type: "before_agent_start",
        messageType: "user",
        prompt: "Update verifyToken in src/auth.ts",
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent,
    );
    assert.equal(untrustedStartRes, undefined, "untrusted repo must never inject handoffs or recalls");
    assert.equal(untrustedHarness.getClassifyCalls(), 0);
    assert.equal(
      fs.existsSync(path.join(untrustedWs.repoRoot, ".pi", "memory.sqlite")),
      false,
      "untrusted repo must not create .pi/memory.sqlite",
    );
    assert.equal(
      fs.existsSync(path.join(untrustedWs.repoRoot, ".pi", "memrec-decisions.jsonl")),
      false,
      "untrusted repo must not write .pi/memrec-decisions.jsonl",
    );
    assert.equal(
      fs.existsSync(path.join(untrustedWs.repoRoot, ".pi", "handoff.md")),
      true,
      "untrusted repo must not claim/consume .pi/handoff.md",
    );

    await untrustedHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("Gate 7: Review regressions - strict provider pin, FAIL->PASS->edit->PASS, handoff race/escape, subdir cwd, config wiring & redaction", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-p3-reg-");
    const billingDir = path.join(repoRoot, "packages", "billing", "src");
    fs.mkdirSync(billingDir, { recursive: true });
    fs.writeFileSync(path.join(repoRoot, "index.ts"), "export const root = true;\n", "utf8");
    fs.writeFileSync(
      path.join(billingDir, "index.ts"),
      "export function chargeInvoice() { return 1; }\n",
      "utf8",
    );

    const billingCard = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "billing:charge-idempotency",
      title: "Billing idempotency key",
      content:
        "When modifying billing entrypoint: avoid retrying chargeInvoice without idempotency key -> instead reuse request key.",
      symbols: ["chargeInvoice"],
      citeFiles: [{ path: "packages/billing/src/index.ts", anchor: "chargeInvoice" }],
    });

    // 1. Explicit missing classifier provider/model must NOT fall back to another registered classifier
    const cfgPath = path.join(repoRoot, ".pi", "memory-recommender.json");
    fs.mkdirSync(path.dirname(cfgPath), { recursive: true });
    fs.writeFileSync(
      cfgPath,
      JSON.stringify({
        classifier: { provider: "missing-local-cpu", model: "missing-model" },
      }),
      "utf8",
    );
    writeCalibrationFile(repoRoot, makeValidCalibration());

    const pinnedHarness = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });
    await pinnedHarness.emit("session_start", { type: "session_start", reason: "startup" });
    const pinnedRes = await pinnedHarness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Update chargeInvoice in packages/billing/src/index.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(pinnedRes, undefined, "pinned missing provider must fail open without injecting");
    assert.equal(
      pinnedHarness.getClassifyCalls(),
      0,
      "must never silently fall back to an unconfigured classifier provider",
    );
    await pinnedHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // 2. FAIL -> PASS (git diff) -> edit -> PASS (npm test) must detect verified_fix
    const debugSlice = [
      { role: "user", content: "Fix failing WAL test", timestamp: 1 },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "f1", name: "bash", arguments: { command: "npm test -- wal" } }],
        timestamp: 2,
      },
      {
        role: "toolResult",
        toolCallId: "f1",
        toolName: "bash",
        content: [{ type: "text", text: "Error: WAL locked\nCommand exited with code 1" }],
        isError: true,
        timestamp: 3,
      },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "p1", name: "bash", arguments: { command: "git diff" } }],
        timestamp: 4,
      },
      {
        role: "toolResult",
        toolCallId: "p1",
        toolName: "bash",
        content: [{ type: "text", text: "diff --git a/src/db.ts b/src/db.ts" }],
        isError: false,
        timestamp: 5,
      },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "e1", name: "edit", arguments: { path: "src/db.ts" } }],
        timestamp: 6,
      },
      {
        role: "toolResult",
        toolCallId: "e1",
        toolName: "edit",
        content: [{ type: "text", text: "ok" }],
        isError: false,
        timestamp: 7,
      },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "p2", name: "bash", arguments: { command: "npm test -- wal" } }],
        timestamp: 8,
      },
      {
        role: "toolResult",
        toolCallId: "p2",
        toolName: "bash",
        content: [{ type: "text", text: "pass" }],
        isError: false,
        timestamp: 9,
      },
    ] as unknown as AgentMessage[];
    const debugEv = extractCompactionEvidence(debugSlice, repoRoot);
    assert.equal(debugEv.lessonCandidate?.evidenceKind, "verified_fix");
    assert.equal(debugEv.lessonCandidate?.passingCommand, "npm test -- wal");
    assert.deepEqual(debugEv.lessonCandidate?.touchedFiles, ["src/db.ts"]);

    // 3. Pre-existing .pi/handoff.consumed.md is preserved when losing claim race, and </session_handoff> is escaped
    const consumedPath = path.join(repoRoot, ".pi", "handoff.consumed.md");
    fs.writeFileSync(consumedPath, "winner-content-must-survive", "utf8");
    assert.equal(claimPendingHandoffOnce(repoRoot), null);
    assert.equal(
      fs.readFileSync(consumedPath, "utf8"),
      "winner-content-must-survive",
      "losing claimPendingHandoffOnce must never delete .handoff.consumed.md",
    );

    writeManualHandoff(repoRoot, {
      goal: "Test escaping </session_handoff> tag",
      currentState: "WIP",
      nextSteps: "Verify wrapper stays intact",
    });
    const claimed = claimPendingHandoffOnce(repoRoot);
    assert.ok(claimed);
    const closingMatches = claimed.match(/<\/session_handoff>/gi) ?? [];
    assert.equal(closingMatches.length, 1, "inner </session_handoff> must be escaped");
    assert.ok(claimed.includes("<\\/session_handoff>"));

    // 4. Root index.ts touch must NOT false-credit packages/billing/src/index.ts,
    //    while subdirectory cwd reading relative "src/index.ts" DOES credit it,
    //    AND 5. hygiene.autoMuteIgnoredStreak: 2 is honored from memory-recommender.json
    fs.writeFileSync(
      cfgPath,
      JSON.stringify({ hygiene: { autoMuteIgnoredStreak: 2 } }),
      "utf8",
    );

    const h = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });
    await h.emit("session_start", { type: "session_start", reason: "startup" });

    // Run 1: inject card, touch root "index.ts" (NOT packages/billing/src/index.ts)
    const r1 = await h.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check billing chargeInvoice flow",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(r1?.message);
    await h.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "rt-1", name: "read", arguments: { path: "index.ts" } },
            { type: "text", text: "Inspected root entrypoint." },
          ],
        },
      ] as unknown as AgentMessage[],
    });
    await h.emit("agent_settled", { type: "agent_settled", aborted: false });

    const readBillingStats = () => {
      const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
      try {
        return db
          .prepare<{ used_count: number; ignored_streak: number; auto_inject: number }>(
            `SELECT used_count, ignored_streak, auto_inject FROM memories WHERE id = ?`,
          )
          .get(billingCard.id)!;
      } finally {
        db.close();
      }
    };
    assert.equal(readBillingStats().ignored_streak, 1, "root index.ts must not false-credit nested index.ts");
    assert.equal(readBillingStats().used_count, 0);

    // Run 2: switch cwd to packages/billing and read relative "src/index.ts" -> MUST credit and reset streak!
    h.setCwd(path.join(repoRoot, "packages", "billing"));
    h.contextEntries.length = 0;
    await h.emit("session_tree", { type: "session_tree", newLeafId: null, oldLeafId: "r1" });
    await h.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check billing chargeInvoice flow",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await h.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "rt-2", name: "read", arguments: { path: "src/index.ts" } },
          ],
        },
      ] as unknown as AgentMessage[],
    });
    await h.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(readBillingStats().used_count, 1, "subdir relative src/index.ts must resolve to packages/billing/src/index.ts");
    assert.equal(readBillingStats().ignored_streak, 0);

    // 5. With hygiene.autoMuteIgnoredStreak: 2, 2 unused runs must auto-mute the card
    for (let i = 0; i < 2; i += 1) {
      h.contextEntries.length = 0;
      await h.emit("session_tree", { type: "session_tree", newLeafId: null, oldLeafId: `m-${i}` });
      await h.emit("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt: "Check billing chargeInvoice flow",
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
      await h.emit("agent_end", {
        type: "agent_end",
        messages: [{ role: "assistant", content: [{ type: "text", text: "Unrelated." }] }] as unknown as AgentMessage[],
      });
      await h.emit("agent_settled", { type: "agent_settled", aborted: false });
    }
    assert.equal(readBillingStats().ignored_streak, 2);
    assert.equal(readBillingStats().auto_inject, 0, "configured autoMuteIgnoredStreak=2 must mute at 2");

    // 6. Unclosed <private>, oauth.json, "continue" goal preservation & footer status clear
    const pendingPath = path.join(repoRoot, ".pi", "memories", ".pending-lessons.jsonl");
    fs.mkdirSync(path.dirname(pendingPath), { recursive: true });
    fs.writeFileSync(
      pendingPath,
      `${JSON.stringify({ id: "pl-1", evidenceKind: "verified_fix", touchedFiles: [] })}\n`,
      "utf8",
    );
    await h.emit("session_start", { type: "session_start", reason: "reload" });
    assert.match(h.statuses.get("memrec") ?? "", /1 pending lesson/);
    fs.rmSync(pendingPath);
    await h.emit("session_start", { type: "session_start", reason: "reload" });
    assert.equal(h.statuses.get("memrec"), undefined, "session_start must clear stale footer badge");

    await h.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix allocator crash <private>secret-note",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await h.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "continue",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await h.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "o1", name: "bash", arguments: { command: "cat config/oauth.json" } },
          ],
        },
        {
          role: "toolResult",
          toolCallId: "o1",
          toolName: "bash",
          content: [{ type: "text", text: "Command exited with code 1" }],
          isError: true,
          timestamp: Date.now(),
        },
      ] as unknown as AgentMessage[],
    });
    await h.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    const handoffText = fs.readFileSync(path.join(repoRoot, ".pi", "handoff.md"), "utf8");
    assert.match(handoffText, /Fix allocator crash/, "short 'continue' reply must not overwrite lastUserGoal");
    assert.doesNotMatch(handoffText, /secret-note/, "unclosed <private> tag must be scrubbed");
    assert.doesNotMatch(handoffText, /oauth\.json/, "*auth.json* variant must be scrubbed");
  });

  it("MEMREC-ACTIVE-1: flat config defaults, formatRecalledMemoriesBlock has_details/origin, and hermetic global calibration fallback", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-a1-p3-");

    // 1. Flat config booleans default to true and honor explicit false overrides
    const defaultCfg = loadMemrecConfig(repoRoot, globalConfigPath);
    assert.equal(defaultCfg.jitCitedFileRecall, true);
    assert.equal(defaultCfg.stageOnSettle, true);

    fs.writeFileSync(
      globalConfigPath,
      JSON.stringify({ jitCitedFileRecall: false, stageOnSettle: false }, null, 2),
      "utf8",
    );
    const overriddenCfg = loadMemrecConfig(repoRoot, globalConfigPath);
    assert.equal(overriddenCfg.jitCitedFileRecall, false);
    assert.equal(overriddenCfg.stageOnSettle, false);

    // 2. formatRecalledMemoriesBlock omits (details: ...) when has_details === 0 and emits it when has_details === 1
    const baseCandidate: RecallCandidate = {
      id: 1,
      scope: "repo",
      scope_id: "repo_test__12345678",
      topic_key: "build:l1-only",
      kind: "constraint",
      title: "L1-only card",
      content: "When building tests: avoid legacy flag -> instead use strict runner.",
      has_details: 0,
      symbols: [],
      links: [],
      citations: [],
      used_count: 0,
      ignored_streak: 0,
      auto_inject: 1,
      updated_at: Date.now(),
      md_abs_path: path.join(repoRoot, ".pi", "memories", "build-l1-only.md"),
      md_rel_display: ".pi/memories/build-l1-only.md",
      score: 0.9,
      rrfScore: 0.9,
      bm25Rank: 1,
    };

    const l1OnlyBlock = formatRecalledMemoriesBlock([{ candidate: baseCandidate, drifted: false }]);
    assert.ok(l1OnlyBlock.includes('<recalled_memories origin="pi-memrec">'));
    assert.ok(!l1OnlyBlock.includes("(details:"), "L1-only card must not emit cry-wolf (details: ...)");

    const withDetailsBlock = formatRecalledMemoriesBlock(
      [
        {
          candidate: {
            ...baseCandidate,
            id: 2,
            topic_key: "build:with-l2",
            has_details: 1,
            md_rel_display: ".pi/memories/build-with-l2.md",
          },
          drifted: false,
        },
      ],
      "pi-memrec-jit",
    );
    assert.ok(withDetailsBlock.includes('<recalled_memories origin="pi-memrec-jit">'));
    assert.ok(
      withDetailsBlock.includes("(details: .pi/memories/build-with-l2.md)"),
      "card with has_details === 1 must emit (details: ...)",
    );

    // 3. resolveCalibrationFilePath falls back hermetically to <dirname(globalConfigPath)>/memory-calibration.json
    const missingResolved = resolveCalibrationFilePath(
      repoRoot,
      defaultCfg,
      undefined,
      globalConfigPath,
    );
    assert.equal(
      path.resolve(missingResolved),
      path.resolve(repoRoot, ".pi", "memory-calibration.json"),
      "when neither repo nor global temp calibration exists, must return repo primary path without leaking host $HOME",
    );

    const globalCalPath = path.join(path.dirname(globalConfigPath), "memory-calibration.json");
    fs.writeFileSync(globalCalPath, JSON.stringify(makeValidCalibration(), null, 2), "utf8");

    const fallbackResolved = resolveCalibrationFilePath(
      repoRoot,
      defaultCfg,
      undefined,
      globalConfigPath,
    );
    assert.equal(path.resolve(fallbackResolved), path.resolve(globalCalPath));

    const loaded = loadAndValidateCalibration({
      repoRoot,
      config: defaultCfg,
      model: TEST_CLASSIFIER_MODEL,
      globalConfigPath,
    });
    assert.equal(path.resolve(loaded.calibrationPath), path.resolve(globalCalPath));
    assert.equal(loaded.effectiveMode, "enforce");

    // Verify extension lifecycle also picks up the hermetic global fallback calibration
    const srcFile = path.join(repoRoot, "src", "fallback.ts");
    fs.mkdirSync(path.dirname(srcFile), { recursive: true });
    fs.writeFileSync(srcFile, "export function fallbackCheck() { return true; }\n", "utf8");
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "fallback:rule",
      title: "Fallback calibration rule",
      content: "When modifying fallbackCheck in src/fallback.ts: avoid skipping validation -> instead keep guard.",
      symbols: ["fallbackCheck"],
      citeFiles: [{ path: "src/fallback.ts", anchor: "fallbackCheck" }],
    });

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
    });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    const res = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Update fallbackCheck in src/fallback.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(res?.message, "extension must enforce using hermetic global fallback calibration");
    assert.ok(String(res.message.content).includes("fallback:rule"));
    assert.ok(
      !String(res.message.content).includes("(details:"),
      "L1-only recalled card must not emit (details: ...)",
    );
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("MEMREC-ACTIVE-2: Zero-RPC cited-file tool_result JIT recall, budget, dedup, and /tree reset", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-a2-jit-");

    const fileA = path.join(repoRoot, "src", "billing.ts");
    const fileB = path.join(repoRoot, "src", "queue.ts");
    const fileC = path.join(repoRoot, "src", "uncited.ts");
    const fileNamed = path.join(repoRoot, "src", "named.ts");
    fs.mkdirSync(path.dirname(fileA), { recursive: true });
    fs.writeFileSync(fileA, "export function chargeInvoice() { return 1; }\n", "utf8");
    fs.writeFileSync(fileB, "export function enqueueJob() { return 2; }\n", "utf8");
    fs.writeFileSync(fileC, "export function plainHelper() { return 3; }\n", "utf8");
    fs.writeFileSync(fileNamed, "export function namedEntry() { return 4; }\n", "utf8");

    const cardA1 = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "billing:idempotency",
      kind: "constraint",
      title: "Billing idempotency key required",
      content:
        "When modifying chargeInvoice in src/billing.ts: avoid retrying without idempotency key -> instead pass deterministic requestId.",
      symbols: ["chargeInvoice"],
      citeFiles: [{ path: "src/billing.ts", anchor: "chargeInvoice" }],
    });
    const cardA2 = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "billing:rounding",
      kind: "root_cause",
      title: "Billing integer cents rounding",
      content:
        "When editing chargeInvoice in src/billing.ts: avoid float division for tax -> instead compute tax in integer cents.",
      symbols: ["chargeInvoice"],
      citeFiles: [{ path: "src/billing.ts", anchor: "chargeInvoice" }],
    });
    const cardA3 = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "billing:third-overflow",
      kind: "constraint",
      title: "Billing third card over budget",
      content:
        "When touching src/billing.ts: avoid logging raw card metadata -> instead log only invoiceId.",
      citeFiles: [{ path: "src/billing.ts", anchor: "chargeInvoice" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "queue:backpressure",
      kind: "constraint",
      title: "Queue backpressure cap",
      content:
        "When editing enqueueJob in src/queue.ts: avoid unbounded Promise.all -> instead cap concurrency at 4.",
      symbols: ["enqueueJob"],
      citeFiles: [{ path: "src/queue.ts", anchor: "enqueueJob" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "named:guard",
      kind: "constraint",
      title: "Named file rule",
      content:
        "When touching namedEntry in src/named.ts: avoid mutating global state -> instead pass options explicitly.",
      symbols: ["namedEntry"],
      citeFiles: [{ path: "src/named.ts", anchor: "namedEntry" }],
    });

    // Give cardA2 higher used_count so deterministic sort places cardA2 before cardA1 and caps cardA3 at maxInject = 2
    const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    try {
      db.prepare(`UPDATE memories SET used_count = 5 WHERE id = ?`).run(cardA2.id);
      db.prepare(`UPDATE memories SET used_count = 2 WHERE id = ?`).run(cardA1.id);
      db.prepare(`UPDATE memories SET used_count = 0 WHERE id = ?`).run(cardA3.id);
    } finally {
      db.close();
    }

    writeCalibrationFile(repoRoot, makeValidCalibration());

    // Classifier rejects Turn-0 so Turn-0 injects nothing (we test JIT tool_result cleanly)
    let failClassifier = false;
    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: async (context) => {
        if (failClassifier) {
          throw new Error("simulated classifier failure");
        }
        const answers: Record<string, { type: "bool"; probability: number }> = {};
        for (const key of Object.keys(context.questions)) {
          answers[key] = { type: "bool", probability: 0.05 };
        }
        return {
          answers,
          api: TEST_CLASSIFIER_MODEL.api,
          provider: TEST_CLASSIFIER_MODEL.provider,
          model: TEST_CLASSIFIER_MODEL.id,
          usage: MOCK_USAGE,
          stopReason: "stop",
          timestamp: Date.now(),
        };
      },
    });

    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // Turn 1 mentions src/named.ts in Turn-0 prompt (so src/named.ts is seeded into seenRecallFiles)
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Investigate timeout starting from src/named.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    const callsBeforeToolResults = harness.getClassifyCalls();

    // 1. read of Turn-0-named file returns undefined with 0 classifier calls
    const namedRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-named",
      toolName: "read",
      input: { path: "src/named.ts" },
      content: [{ type: "text", text: "export function namedEntry() { return 4; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(namedRead, undefined, "Turn-0-named file must not re-trigger JIT recall");
    assert.equal(harness.getClassifyCalls(), callsBeforeToolResults);

    // 2. read of uncited file returns undefined with 0 classifier calls
    const uncitedRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-uncited",
      toolName: "read",
      input: { path: "src/uncited.ts" },
      content: [{ type: "text", text: "export function plainHelper() { return 3; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(uncitedRead, undefined, "uncited file must return undefined");
    assert.equal(harness.getClassifyCalls(), callsBeforeToolResults);

    // 3. bash and powershell results always return undefined with 0 classifier calls
    const bashRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-bash",
      toolName: "bash",
      input: { command: "cat src/billing.ts", path: "src/billing.ts" },
      content: [{ type: "text", text: "Command exited with code 1" }],
      details: undefined,
      isError: true,
    } as ToolResultEvent);
    assert.equal(bashRes, undefined, "bash tool_result must never trigger JIT recall");

    const psRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-ps",
      toolName: "powershell",
      input: { command: "Get-Content src/billing.ts", path: "src/billing.ts" },
      content: [{ type: "text", text: "ok" }],
      details: undefined,
      isError: false,
    } as ToolResultEvent);
    assert.equal(psRes, undefined, "powershell tool_result must never trigger JIT recall");
    assert.equal(harness.getClassifyCalls(), callsBeforeToolResults);

    // 4. read of newly discovered cited file appends <recalled_memories origin="pi-memrec-jit"> in < 2ms with 0 classifier calls
    const originalDetails = { lineCount: 1, truncated: false };
    const readEvent: ToolResultEvent = {
      type: "tool_result",
      toolCallId: "tc-billing-1",
      toolName: "read",
      input: { path: "src/billing.ts" },
      content: [{ type: "text", text: "export function chargeInvoice() { return 1; }\n" }],
      details: originalDetails,
      isError: false,
    } as unknown as ToolResultEvent;

    const t0 = performance.now();
    const billingRes = await harness.emit<ToolResultEventResult>("tool_result", readEvent);
    const elapsedMs = performance.now() - t0;

    assert.equal(harness.getClassifyCalls(), callsBeforeToolResults, "JIT recall must make 0 classifier calls");
    assert.ok(elapsedMs < 2, `JIT tool_result recall took ${elapsedMs.toFixed(3)}ms (expected < 2ms)`);
    assert.ok(billingRes?.content, "must return patched content");
    assert.equal(billingRes.details, undefined, "must not return details patch");
    assert.deepEqual(readEvent.details, { lineCount: 1, truncated: false }, "must not mutate event.details");
    assert.equal(billingRes.content.length, 2, "must append one text block to existing content");

    const appendedText =
      billingRes.content[1]?.type === "text" ? billingRes.content[1].text : "";
    assert.ok(appendedText.includes('<recalled_memories origin="pi-memrec-jit">'));
    assert.ok(appendedText.includes(ASTUTE_RAG_AUTHORITY_LINE));
    assert.ok(appendedText.includes(ASTUTE_RAG_IGNORE_LINE));
    assert.ok(appendedText.includes("billing:rounding"), "higher used_count card must be selected");
    assert.ok(appendedText.includes("billing:idempotency"), "second card within maxInject=2 must be selected");
    assert.ok(!appendedText.includes("billing:third-overflow"), "must cap at maxInject = 2");
    assert.ok(
      appendedText.indexOf("billing:rounding") < appendedText.indexOf("billing:idempotency"),
      "must sort deterministically by used_count DESC",
    );

    // Entry persisted via pi.appendEntry("memrec-jit-recall", { memoryIds })
    const customEntriesAfterTurn1 = harness.contextEntries.filter((e) => e.type === "custom");
    assert.equal(customEntriesAfterTurn1.length, 1);
    const customEntry = customEntriesAfterTurn1[0] as {
      type: string;
      customType: string;
      data?: { memoryIds?: number[] };
    };
    assert.equal(customEntry.type, "custom");
    assert.equal(customEntry.customType, MEMORY_JIT_RECALL_ENTRY_TYPE);
    assert.deepEqual(customEntry.data?.memoryIds, [cardA2.id, cardA1.id]);

    // 5. Remaining per-run JIT budget is now 0 -> reading another cited file in same run returns undefined
    const queueOverBudget = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-queue-1",
      toolName: "read",
      input: { path: "src/queue.ts" },
      content: [{ type: "text", text: "export function enqueueJob() { return 2; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(queueOverBudget, undefined, "must respect per-run maxInject cap across tool_result calls");

    // Push realistic Turn-1 AssistantMessage containing read toolCalls for both billing.ts and queue.ts,
    // and settle WITHOUT emitting agent_end (verifies tool_result touch tracking for nested executeTool calls).
    harness.contextEntries.push({
      type: "message",
      id: "asst-turn-1",
      parentId: harness.contextEntries[harness.contextEntries.length - 1]?.id ?? null,
      timestamp: new Date().toISOString(),
      message: {
        role: "assistant",
        content: [
          { type: "toolCall", id: "tc-billing-1", name: "read", arguments: { path: "src/billing.ts" } },
          { type: "toolCall", id: "tc-queue-1", name: "read", arguments: { path: "src/queue.ts" } },
        ],
      } as unknown as AgentMessage,
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    const readStats = (id: number) => {
      const checkDb = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
      try {
        return checkDb
          .prepare<{ used_count: number; ignored_streak: number }>(
            `SELECT used_count, ignored_streak FROM memories WHERE id = ?`,
          )
          .get(id)!;
      } finally {
        checkDb.close();
      }
    };
    assert.deepEqual({ ...readStats(cardA2.id) }, { used_count: 6, ignored_streak: 0 });
    assert.deepEqual({ ...readStats(cardA1.id) }, { used_count: 3, ignored_streak: 0 });

    // 6. Turn 2: short "continue" hits Tier-0 skip even though Turn-1 history mentions src/queue.ts and src/billing.ts.
    // Prior-turn budget-skipped src/queue.ts must NOW fire JIT recall, while src/billing.ts deduplicates cardA2/cardA1.
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "continue",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    const callsTurn2 = harness.getClassifyCalls();
    const queueTurn2 = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-queue-2",
      toolName: "read",
      input: { path: "src/queue.ts" },
      content: [{ type: "text", text: "export function enqueueJob() { return 2; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(harness.getClassifyCalls(), callsTurn2);
    assert.ok(queueTurn2?.content, "prior-turn budget-skipped file must fire JIT recall on Tier-0 'continue' turn");
    const queueTurn2Text =
      queueTurn2.content[1]?.type === "text" ? queueTurn2.content[1].text : "";
    assert.ok(queueTurn2Text.includes("queue:backpressure"));

    const billingTurn2 = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-billing-2",
      toolName: "read",
      input: { path: "src/billing.ts" },
      content: [{ type: "text", text: "export function chargeInvoice() { return 1; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(harness.getClassifyCalls(), callsTurn2);
    assert.ok(billingTurn2?.content, "only uninjected third card should fire on turn 2");
    const turn2Text =
      billingTurn2.content[1]?.type === "text" ? billingTurn2.content[1].text : "";
    assert.ok(!turn2Text.includes("billing:rounding"), "cardA2 must stay deduped across turns");
    assert.ok(!turn2Text.includes("billing:idempotency"), "cardA1 must stay deduped across turns");
    assert.ok(turn2Text.includes("billing:third-overflow"), "remaining uninjected cardA3 fires on turn 2");

    // Turn 3: all 3 billing cards are now deduped -> read returns undefined
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "One more check on invoices",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const billingTurn3 = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-billing-3",
      toolName: "read",
      input: { path: "src/billing.ts" },
      content: [{ type: "text", text: "export function chargeInvoice() { return 1; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(billingTurn3, undefined, "all billing cards must be deduplicated across subsequent turns");

    // 7. /tree navigation keeping branch custom entries restores dedup state
    const lastEntryId = harness.contextEntries[harness.contextEntries.length - 1]?.id ?? null;
    await harness.emit("session_tree", {
      type: "session_tree",
      newLeafId: lastEntryId,
      oldLeafId: lastEntryId,
    });
    const afterKeepTree = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-billing-keep",
      toolName: "read",
      input: { path: "src/billing.ts" },
      content: [{ type: "text", text: "export function chargeInvoice() { return 1; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(afterKeepTree, undefined, "/tree on branch retaining memrec-jit-recall entries must keep dedup");

    // 8. /compact (session_compact) evicts pre-compaction memrec-jit-recall entries and clears seenRecallFiles
    const afterCompId = "after-comp";
    harness.contextEntries.push({
      type: "custom_message",
      id: afterCompId,
      parentId: harness.contextEntries[harness.contextEntries.length - 1]?.id ?? null,
      timestamp: new Date().toISOString(),
      customType: "test-marker",
      content: "Post-compaction marker",
      display: false,
    });
    harness.contextEntries.push({
      type: "compaction",
      id: "comp-1",
      parentId: afterCompId,
      timestamp: new Date().toISOString(),
      summary: "summary",
      firstKeptEntryId: afterCompId,
      tokensBefore: 1000,
    });
    await harness.emit("session_compact", { type: "session_compact" });

    const queueAfterCompact = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-queue-compact",
      toolName: "read",
      input: { path: "src/queue.ts" },
      content: [{ type: "text", text: "export function enqueueJob() { return 2; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(queueAfterCompact?.content, "session_compact must evict pre-compaction JIT dedup and clear seenRecallFiles");
    const queueAfterCompactText =
      queueAfterCompact.content[1]?.type === "text" ? queueAfterCompact.content[1].text : "";
    assert.ok(queueAfterCompactText.includes("queue:backpressure"));

    // 9. Classifier-error fallback: when Turn-0 classifier fails on a prompt naming src/named.ts,
    // read("src/named.ts") rescues named:guard via tool_result JIT recall.
    failClassifier = true;
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Investigate timeout starting from src/named.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    failClassifier = false;
    const namedRescue = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-named-rescue",
      toolName: "read",
      input: { path: "src/named.ts" },
      content: [{ type: "text", text: "export function namedEntry() { return 4; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(namedRescue?.content, "failed Turn-0 classifier must not block deterministic tool_result fallback");
    const namedRescueText =
      namedRescue.content[1]?.type === "text" ? namedRescue.content[1].text : "";
    assert.ok(namedRescueText.includes("named:guard"));

    // 10. /tree rollback clears branch custom entries -> resets dedup so cited file recalls again
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", {
      type: "session_tree",
      newLeafId: null,
      oldLeafId: "comp-1",
    });
    const afterRollbackTree = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-billing-rollback",
      toolName: "edit",
      input: { path: "src/billing.ts" },
      content: [{ type: "text", text: "Edited src/billing.ts" }],
      details: { diff: "" },
      isError: false,
    } as ToolResultEvent);
    assert.ok(afterRollbackTree?.content, "/tree rollback must reset JIT dedup and allow recall on edit");
    const rollbackText =
      afterRollbackTree.content[1]?.type === "text" ? afterRollbackTree.content[1].text : "";
    assert.ok(rollbackText.includes('<recalled_memories origin="pi-memrec-jit">'));
    assert.ok(rollbackText.includes("billing:rounding"));

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("MEMREC-ACTIVE-2: Structural auto-mute guard protects dead_end & uncited global constraints while muting unused file/symbol cards", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-a2-mute-");

    const fileTarget = path.join(repoRoot, "src", "pool.ts");
    fs.mkdirSync(path.dirname(fileTarget), { recursive: true });
    fs.writeFileSync(fileTarget, "export function acquireConn() { return true; }\n", "utf8");

    // 1. Cited dead_end card (obeying means NOT taking the dead-end path)
    const deadEndCard = seedCard({
      repoRoot,
      globalMemoriesDir,
      scope: "repo",
      topicKey: "deadend:native-addon",
      kind: "dead_end",
      title: "Dead-end native sqlite addon",
      content:
        "When modifying acquireConn in src/pool.ts: avoid installing better-sqlite3 native addon -> instead stick to built-in sqlite adapter.",
      symbols: ["acquireConn"],
      citeFiles: [{ path: "src/pool.ts", anchor: "acquireConn" }],
    });

    // 2. Uncited global constraint card (environment guardrail with no repo file or symbol anchor)
    const globalConstraintCard = seedCard({
      repoRoot,
      globalMemoriesDir,
      scope: "global",
      topicKey: "env:powershell-chaining",
      kind: "constraint",
      title: "PowerShell 5.1 command chaining rule",
      content:
        "When running Windows PowerShell commands in this shell: avoid && command chaining -> instead separate commands with semicolons.",
    });

    // 3. File/symbol-anchored root_cause card (positive touch IS structurally observable -> must auto-mute at 5)
    const anchoredRootCauseCard = seedCard({
      repoRoot,
      globalMemoriesDir,
      scope: "repo",
      topicKey: "pool:leak-root-cause",
      kind: "root_cause",
      title: "Connection pool release leak",
      content:
        "When debugging acquireConn timeout in src/pool.ts: avoid returning before finally release -> instead close handle in finally block.",
      symbols: ["acquireConn"],
      citeFiles: [{ path: "src/pool.ts", anchor: "acquireConn" }],
    });

    // Allow maxInject = 3 so all 3 cards can be served together on every run
    fs.mkdirSync(path.join(repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "enforce", maxInject: 3 }, null, 2),
      "utf8",
    );
    writeCalibrationFile(repoRoot, makeValidCalibration());

    const harness = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    const readStats = (id: number) => {
      const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
      try {
        return db
          .prepare<{ used_count: number; ignored_streak: number; auto_inject: number }>(
            `SELECT used_count, ignored_streak, auto_inject FROM memories WHERE id = ?`,
          )
          .get(id)!;
      } finally {
        db.close();
      }
    };

    // Run 6 consecutive compliant turns with NO file edits and NO mentions of card files/symbols
    for (let run = 1; run <= 6; run += 1) {
      harness.contextEntries.length = 0;
      await harness.emit("session_tree", {
        type: "session_tree",
        newLeafId: null,
        oldLeafId: `r-${run}`,
      });

      const res = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt: "Check PowerShell commands and connection pool timeout in src/pool.ts",
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);

      assert.ok(res?.message, `run ${run} must recall active cards`);
      const text = String(res.message.content);
      assert.ok(text.includes("deadend:native-addon"), `dead_end card must remain active on run ${run}`);
      assert.ok(text.includes("env:powershell-chaining"), `uncited global constraint must remain active on run ${run}`);
      if (run <= 5) {
        assert.ok(text.includes("pool:leak-root-cause"), `anchored root_cause should still fire on run ${run}`);
      } else {
        assert.ok(!text.includes("pool:leak-root-cause"), "anchored root_cause must be auto-muted by run 6");
      }

      const callsBeforeSettle = harness.getClassifyCalls();
      await harness.emit("agent_end", {
        type: "agent_end",
        messages: [
          {
            role: "assistant",
            content: [{ type: "text", text: "Reviewed plan without editing files or running legacy commands." }],
          },
        ] as unknown as AgentMessage[],
      });
      await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
      assert.equal(harness.getClassifyCalls(), callsBeforeSettle, "agent_settled must make 0 classifier calls");
    }

    const deadEndStats = readStats(deadEndCard.id);
    assert.equal(deadEndStats.ignored_streak, 0, "dead_end card must never increment ignored_streak on silent compliance");
    assert.equal(deadEndStats.auto_inject, 1, "dead_end card must never auto-mute from silent compliance");
    assert.equal(deadEndStats.used_count, 0);

    const globalStats = readStats(globalConstraintCard.id);
    assert.equal(globalStats.ignored_streak, 0, "uncited global constraint must never increment ignored_streak");
    assert.equal(globalStats.auto_inject, 1, "uncited global constraint must never auto-mute");
    assert.equal(globalStats.used_count, 0);

    const anchoredStats = readStats(anchoredRootCauseCard.id);
    assert.equal(anchoredStats.ignored_streak, 5, "file/symbol-anchored root_cause must still increment ignored_streak");
    assert.equal(anchoredStats.auto_inject, 0, "file/symbol-anchored root_cause must still auto-mute at 5");

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("MEMREC-ACTIVE-3: Quiet agent_settled stages verified_fix, deduplicates across repeat/compact, and updates status with 0 chat-LLM calls", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-a3-stage-");

    const srcFile = path.join(repoRoot, "src", "cache.ts");
    fs.mkdirSync(path.dirname(srcFile), { recursive: true });
    fs.writeFileSync(srcFile, "export const cacheTtl = 60;\n", "utf8");

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: (context) => {
        const answers: Record<string, { type: "bool"; probability: number }> = {};
        for (const key of Object.keys(context.questions)) {
          answers[key] = { type: "bool", probability: 0.93 };
        }
        return {
          answers,
          api: TEST_CLASSIFIER_MODEL.api,
          provider: TEST_CLASSIFIER_MODEL.provider,
          model: TEST_CLASSIFIER_MODEL.id,
          usage: MOCK_USAGE,
          stopReason: "stop",
          timestamp: Date.now(),
        };
      },
    });

    assert.equal(
      harness.handlers.has("agent_before_settle"),
      false,
      "must not register agent_before_settle (zero continuation turns)",
    );

    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    const verifiedFixMessages = [
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "sf-1", name: "bash", arguments: { command: "npm test -- cache" } },
        ],
        timestamp: 11,
      },
      {
        role: "toolResult",
        toolCallId: "sf-1",
        toolName: "bash",
        content: [{ type: "text", text: "Error: ERR_CACHE_STALE\nCommand exited with code 1" }],
        isError: true,
        timestamp: 12,
      },
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "sf-2", name: "edit", arguments: { path: "src/cache.ts" } },
        ],
        timestamp: 13,
      },
      {
        role: "toolResult",
        toolCallId: "sf-2",
        toolName: "edit",
        content: [{ type: "text", text: "Edited src/cache.ts" }],
        isError: false,
        timestamp: 14,
      },
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "sf-3", name: "bash", arguments: { command: "npm test -- cache" } },
        ],
        timestamp: 15,
      },
      {
        role: "toolResult",
        toolCallId: "sf-3",
        toolName: "bash",
        content: [{ type: "text", text: "ok 1 - cache suite passed" }],
        isError: false,
        timestamp: 16,
      },
    ] as unknown as AgentMessage[];

    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix stale cache failure in src/cache.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    const callsBeforeSettle = harness.getClassifyCalls();
    await harness.emit("agent_end", { type: "agent_end", messages: verifiedFixMessages });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    assert.equal(harness.getClassifyCalls(), callsBeforeSettle + 1, "agent_settled must classify verified_fix once");
    assert.equal(harness.getChatLlmCalls(), 0, "0 chat-LLM calls allowed during settle staging");
    assert.equal(harness.statuses.get("memrec"), "memrec: 1 pending lesson");
    assert.ok(
      harness.usageRecords.some(
        (u) => u.kind === "memrec-settle-classify" && u.note === "verified_fix",
      ),
      "must append memrec-settle-classify usage with verified_fix note",
    );

    const pendingAfterFirst = readPendingLessons(repoRoot);
    assert.equal(pendingAfterFirst.length, 1);
    assert.equal(pendingAfterFirst[0]?.evidenceKind, "verified_fix");
    assert.deepEqual(pendingAfterFirst[0]?.touchedFiles, ["src/cache.ts"]);
    assert.equal(pendingAfterFirst[0]?.failedCommand, "npm test -- cache");
    assert.equal(pendingAfterFirst[0]?.passingCommand, "npm test -- cache");
    assert.ok(pendingAfterFirst[0]?.userGoal.includes("Fix stale cache failure"));

    // Repeat the identical FAIL -> edit -> PASS run: must deduplicate cleanly
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix stale cache failure in src/cache.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", { type: "agent_end", messages: verifiedFixMessages });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(readPendingLessons(repoRoot).length, 1, "repeat settle run must deduplicate");

    // Compacting the same slice later must also deduplicate cleanly
    await harness.emit("session_before_compact", {
      type: "session_before_compact",
      preparation: {
        firstKeptEntryId: "keep-a3",
        messagesToSummarize: [
          { role: "user", content: "Fix stale cache failure in src/cache.ts", timestamp: 10 },
          ...verifiedFixMessages,
        ] as unknown as AgentMessage[],
        turnPrefixMessages: [],
        isSplitTurn: false,
        tokensBefore: 8000,
        fileOps: { read: new Set(), written: new Set(), edited: new Set(["src/cache.ts"]) },
        settings: { enabled: true, reserveTokens: 2048, keepRecentTokens: 4096 },
      },
      branchEntries: [],
      reason: "threshold",
      willRetry: false,
      signal: new AbortController().signal,
    } as SessionBeforeCompactEvent);

    assert.equal(readPendingLessons(repoRoot).length, 1, "compacting same slice must deduplicate");
    assert.equal(harness.getChatLlmCalls(), 0);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("MEMREC-ACTIVE-3: agent_settled skips non-verified_fix, aborted, memory(save), and stageOnSettle=false runs with 0 classifier calls", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-a3-gates-");

    const srcFile = path.join(repoRoot, "src", "worker.ts");
    fs.mkdirSync(path.dirname(srcFile), { recursive: true });
    fs.writeFileSync(srcFile, "export function runWorker() { return 1; }\n", "utf8");

    const harness = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    const runTurn = async (prompt: string, messages: AgentMessage[], aborted = false) => {
      await harness.emit("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt,
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
      const callsBefore = harness.getClassifyCalls();
      await harness.emit("agent_end", { type: "agent_end", messages });
      await harness.emit("agent_settled", { type: "agent_settled", aborted });
      return harness.getClassifyCalls() - callsBefore;
    };

    // 1. Clean edit (0 failed commands) -> 0 classifier calls
    const cleanEditMsgs = [
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "ce-1", name: "edit", arguments: { path: "src/worker.ts" } }],
      },
      {
        role: "toolResult",
        toolCallId: "ce-1",
        toolName: "edit",
        content: [{ type: "text", text: "Edited src/worker.ts" }],
        isError: false,
      },
    ] as unknown as AgentMessage[];
    assert.equal(await runTurn("Cleanly update worker", cleanEditMsgs), 0, "clean edit must trigger 0 classifier calls");

    // 2. Unfixed single command failure (verified_dead_end without passing fix) -> 0 classifier calls at settle
    const deadEndMsgs = [
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "de-1", name: "bash", arguments: { command: "npm test -- worker" } }],
      },
      {
        role: "toolResult",
        toolCallId: "de-1",
        toolName: "bash",
        content: [{ type: "text", text: "Error: WORKER_TIMEOUT\nCommand exited with code 1" }],
        isError: true,
      },
    ] as unknown as AgentMessage[];
    assert.equal(
      await runTurn("Investigate worker timeout", deadEndMsgs),
      0,
      "unresolved dead_end must trigger 0 classifier calls in agent_settled",
    );

    const verifiedFixMsgs = [
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "vf-1", name: "bash", arguments: { command: "npm test -- worker" } }],
      },
      {
        role: "toolResult",
        toolCallId: "vf-1",
        toolName: "bash",
        content: [{ type: "text", text: "Error: WORKER_FAIL\nCommand exited with code 1" }],
        isError: true,
      },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "vf-2", name: "edit", arguments: { path: "src/worker.ts" } }],
      },
      {
        role: "toolResult",
        toolCallId: "vf-2",
        toolName: "edit",
        content: [{ type: "text", text: "Edited src/worker.ts" }],
        isError: false,
      },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "vf-3", name: "bash", arguments: { command: "npm test -- worker" } }],
      },
      {
        role: "toolResult",
        toolCallId: "vf-3",
        toolName: "bash",
        content: [{ type: "text", text: "Passed" }],
        isError: false,
      },
    ] as unknown as AgentMessage[];

    // 3. Aborted run -> 0 classifier calls
    assert.equal(
      await runTurn("Fix worker failure", verifiedFixMsgs, true),
      0,
      "aborted run must trigger 0 classifier calls in agent_settled",
    );

    // 4. Run where memory(action="save") was already called -> 0 classifier calls
    const alreadySavedMsgs = [
      ...verifiedFixMsgs,
      {
        role: "assistant",
        content: [
          {
            type: "toolCall",
            id: "ms-1",
            name: "memory",
            arguments: { action: "save", topicKey: "worker:timeout" },
          },
        ],
      },
      {
        role: "toolResult",
        toolCallId: "ms-1",
        toolName: "memory",
        content: [{ type: "text", text: "Saved" }],
        isError: false,
      },
    ] as unknown as AgentMessage[];
    assert.equal(
      await runTurn("Fix worker failure and save memory", alreadySavedMsgs),
      0,
      "run with memory(save) must trigger 0 classifier calls in agent_settled",
    );

    assert.equal(readPendingLessons(repoRoot).length, 0, "none of the gated runs should stage lessons");

    // 5. stageOnSettle: false disables settle-time staging cleanly
    fs.mkdirSync(path.join(repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ stageOnSettle: false }, null, 2),
      "utf8",
    );
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    assert.equal(
      await runTurn("Fix worker failure with stageOnSettle disabled", verifiedFixMsgs),
      0,
      "stageOnSettle=false must trigger 0 classifier calls in agent_settled",
    );
    assert.equal(readPendingLessons(repoRoot).length, 0, "stageOnSettle=false must stage 0 lessons");
    assert.equal(harness.statuses.get("memrec"), undefined);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("MEMREC-ACTIVE-3: Review regressions - custom turns, /memory curate, nested memory(save), and shutdown during classify", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-a3-reg-");

    const srcFile = path.join(repoRoot, "src", "retry.ts");
    fs.mkdirSync(path.dirname(srcFile), { recursive: true });
    fs.writeFileSync(srcFile, "export const maxRetries = 3;\n", "utf8");

    const verifiedFixMsgs = [
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "rg-1", name: "bash", arguments: { command: "npm test -- retry" } },
        ],
      },
      {
        role: "toolResult",
        toolCallId: "rg-1",
        toolName: "bash",
        content: [{ type: "text", text: "Error: RETRY_FAIL\nCommand exited with code 1" }],
        isError: true,
      },
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "rg-2", name: "edit", arguments: { path: "src/retry.ts" } },
        ],
      },
      {
        role: "toolResult",
        toolCallId: "rg-2",
        toolName: "edit",
        content: [{ type: "text", text: "Edited src/retry.ts" }],
        isError: false,
      },
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "rg-3", name: "bash", arguments: { command: "npm test -- retry" } },
        ],
      },
      {
        role: "toolResult",
        toolCallId: "rg-3",
        toolName: "bash",
        content: [{ type: "text", text: "Passed" }],
        isError: false,
      },
    ] as unknown as AgentMessage[];

    const harness = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // 1. Interrupted user start followed by messageType: "custom" run -> 0 classifier calls, 0 pending lessons
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Stale aborted user goal",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsBeforeCustom = harness.getClassifyCalls();
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "custom",
      message: {
        role: "custom",
        customType: "other-ext",
        content: "Background extension task",
        display: true,
        timestamp: Date.now(),
      },
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", { type: "agent_end", messages: verifiedFixMsgs });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(harness.getClassifyCalls(), callsBeforeCustom, "custom turn must trigger 0 classifier calls on settle");
    assert.equal(readPendingLessons(repoRoot).length, 0, "custom turn must not stage pending lessons");

    // 2. /memory curate run -> drains curated lesson and triggers 0 settle classifier calls
    const seededLesson: PendingLessonRecord = {
      id: "curate-seed-1",
      timestamp: new Date().toISOString(),
      evidenceKind: "verified_fix",
      touchedFiles: ["src/retry.ts"],
      failedCommand: "npm test -- old",
      errorExcerpt: "old failure",
      passingCommand: "npm test -- old",
      userGoal: "Old fix to curate",
    };
    writePendingLessons(repoRoot, [seededLesson]);
    await harness.runMemoryCommand("curate 1");
    assert.equal(harness.sentUserMessages.length, 1);
    const curatePrompt = harness.sentUserMessages[0]!;
    const callsBeforeCurate = harness.getClassifyCalls();
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: curatePrompt,
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        { role: "user", content: curatePrompt, timestamp: Date.now() } as unknown as AgentMessage,
        ...verifiedFixMsgs,
      ],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(harness.getClassifyCalls(), callsBeforeCurate, "/memory curate must trigger 0 settle classifier calls");
    assert.equal(readPendingLessons(repoRoot).length, 0, "/memory curate settle must drain curated lesson without re-staging");

    // 3a. Nested tool_result memory(save) with details.ok=true -> 0 settle classifier calls
    const callsBeforeNestedOk = harness.getClassifyCalls();
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix retry via codemode and save memory",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "nested-save-ok",
      toolName: "memory",
      input: { action: "save", topicKey: "worker:nested" },
      content: [{ type: "text", text: "Saved" }],
      details: { ok: true },
      isError: false,
    } as unknown as ToolResultEvent);
    await harness.emit("agent_end", { type: "agent_end", messages: verifiedFixMsgs });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(harness.getClassifyCalls(), callsBeforeNestedOk, "nested memory(save) ok=true must skip settle classify");
    assert.equal(readPendingLessons(repoRoot).length, 0);

    // 3b. Nested tool_result memory(save) with details.ok=false (validation rejected) -> MUST still settle-classify
    const callsBeforeNestedFail = harness.getClassifyCalls();
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix retry via codemode with rejected memory save",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "nested-save-fail",
      toolName: "memory",
      input: { action: "save", topicKey: "worker:nested" },
      content: [{ type: "text", text: "Rejected memory save" }],
      details: { ok: false, reason: "validation_failed" },
      isError: false,
    } as unknown as ToolResultEvent);
    await harness.emit("agent_end", { type: "agent_end", messages: verifiedFixMsgs });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(
      harness.getClassifyCalls(),
      callsBeforeNestedFail + 1,
      "rejected memory(save) ok=false must not suppress settle classify",
    );
    assert.equal(readPendingLessons(repoRoot).length, 1);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // 4. session_shutdown while settle classify is in flight must not clobber status footer after await
    const shutdownWs = makeTempWorkspace("memrec-a3-shutdown-");
    const shutdownSrc = path.join(shutdownWs.repoRoot, "src", "retry.ts");
    fs.mkdirSync(path.dirname(shutdownSrc), { recursive: true });
    fs.writeFileSync(shutdownSrc, "export const maxRetries = 3;\n", "utf8");

    let resolveClassify: ((res: ClassifierResult) => void) | undefined;
    let classifyStarted!: () => void;
    const classifyStartedPromise = new Promise<void>((resolve) => {
      classifyStarted = resolve;
    });

    const slowHarness = createPiHarness({
      repoRoot: shutdownWs.repoRoot,
      globalMemoriesDir: shutdownWs.globalMemoriesDir,
      globalConfigPath: shutdownWs.globalConfigPath,
      classifyFn: () => {
        classifyStarted();
        return new Promise<ClassifierResult>((resolve) => {
          resolveClassify = resolve;
        });
      },
    });
    await slowHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await slowHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix retry before immediate quit",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await slowHarness.emit("agent_end", { type: "agent_end", messages: verifiedFixMsgs });

    const settlePromise = slowHarness.emit("agent_settled", {
      type: "agent_settled",
      aborted: false,
    });
    await classifyStartedPromise;
    assert.ok(resolveClassify, "expected in-flight classify call");

    slowHarness.statuses.clear();
    await slowHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    resolveClassify!({
      answers: { worth_staging: { type: "bool", probability: 0.95 } },
      api: TEST_CLASSIFIER_MODEL.api,
      provider: TEST_CLASSIFIER_MODEL.provider,
      model: TEST_CLASSIFIER_MODEL.id,
      usage: MOCK_USAGE,
      stopReason: "stop",
      timestamp: Date.now(),
    });
    await settlePromise;

    assert.equal(
      slowHarness.statuses.get("memrec"),
      undefined,
      "post-shutdown settle classify completion must not clobber status footer",
    );
  });

  it("before_agent_start prunes lexical tail before classify() while /memory search stays unpruned, and quotients duplicate singletons in enforce mode", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-prune-q-");
    const rocmPath = path.join(repoRoot, "src", "rocm.cpp");
    const dmaPath = path.join(repoRoot, "src", "dma.cpp");
    fs.mkdirSync(path.dirname(rocmPath), { recursive: true });
    fs.writeFileSync(rocmPath, "void* alloc() { return hipMalloc(64); }\n", "utf8");
    fs.writeFileSync(dmaPath, "void* allocDma() { return hipHostMalloc(64); }\n", "utf8");

    const cfgPath = path.join(repoRoot, ".pi", "memory-recommender.json");
    fs.mkdirSync(path.dirname(cfgPath), { recursive: true });
    fs.writeFileSync(cfgPath, JSON.stringify({ mode: "enforce", maxInject: 2 }, null, 2), "utf8");
    writeCalibrationFile(
      repoRoot,
      makeValidCalibration({ gateThreshold: 0.7, candidateThreshold: 0.75 }),
    );

    const dupHi = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "rocm:dup-hi",
      kind: "constraint",
      title: "ROCm hipMalloc allocator pipeline cap A",
      content:
        "When sizing ROCm hipMalloc allocator pipeline buffers: avoid exceeding 256MB -> instead chunk allocations cleanly.",
      symbols: ["hipMalloc"],
      citeFiles: [{ path: "src/rocm.cpp" }],
    });
    const dupLo = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "rocm:dup-lo",
      kind: "constraint",
      title: "ROCm hipMalloc allocator pipeline cap B",
      content:
        "When sizing ROCm hipMalloc allocator pipeline slabs: avoid oversized single chunks -> instead split buffers into slabs.",
      symbols: ["hipMalloc"],
      citeFiles: [{ path: "src/rocm.cpp" }],
    });
    const dmaThird = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "rocm:dma-third",
      kind: "constraint",
      title: "ROCm DMA allocator pipeline staging rule",
      content:
        "When staging ROCm allocator pipeline transfers in dma.cpp: avoid pageable memory -> instead use pinned hipHostMalloc rings.",
      symbols: ["hipHostMalloc"],
      citeFiles: [{ path: "src/dma.cpp" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "rocm:fourth-anchor",
      kind: "root_cause",
      title: "ROCm hipMalloc allocator pipeline sync stall",
      content:
        "When running ROCm hipMalloc allocator pipeline barriers: avoid mid-loop device sync -> instead synchronize once per batch.",
      symbols: ["hipStreamSynchronize"],
      citeFiles: [{ path: "src/rocm.cpp" }],
    });

    for (let i = 1; i <= 8; i += 1) {
      seedCard({
        repoRoot,
        globalMemoriesDir,
        topicKey: `tail:bm25-${i}`,
        kind: "constraint",
        title: `Unrelated reporting note #${i}`,
        content: `When exporting nightly CSV reports in pipeline step #${i}: avoid tabs -> instead emit RFC4180 commas.`,
      });
    }

    let capturedQuestions: Record<string, unknown> = {};
    const scoreByTopic: Record<string, number> = {
      "rocm:dup-hi": 0.94,
      "rocm:dup-lo": 0.91,
      "rocm:dma-third": 0.86,
    };

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn(context) {
        capturedQuestions = context.questions;
        const cands = (context.state as {
          candidates?: Record<string, { topic_key?: string }>;
        }).candidates ?? {};
        const answers: Record<string, { type: "bool"; probability: number }> = {
          needs_memory: { type: "bool", probability: 0.95 },
        };
        for (const [slot, card] of Object.entries(cands)) {
          answers[slot] = {
            type: "bool",
            probability: scoreByTopic[card.topic_key ?? ""] ?? 0.15,
          };
        }
        return {
          answers,
          api: TEST_CLASSIFIER_MODEL.api,
          provider: TEST_CLASSIFIER_MODEL.provider,
          model: TEST_CLASSIFIER_MODEL.id,
          usage: MOCK_USAGE,
          stopReason: "stop",
          timestamp: Date.now(),
        };
      },
    });

    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // 1. /memory search remains unpruned (limit=10 hits all returned)
    await harness.runMemoryCommand("search pipeline");
    const searchMsg = harness.notifications.at(-1)?.message ?? "";
    const searchHitLines = searchMsg.split("\n").filter((line) => line.startsWith("- "));
    assert.equal(searchHitLines.length, 10, "Expected /memory search to remain unpruned with 10 hits");

    // 2. before_agent_start prunes rank-5+ lexical tail before classify()
    const turnRes = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix ROCm hipMalloc allocator pipeline crash in src/rocm.cpp",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    assert.ok(
      Object.keys(capturedQuestions).length <= 7,
      `Expected needs_memory + <= 6 pruned candidates (<= 7 questions), got ${Object.keys(capturedQuestions).length}`,
    );

    // 3. Enforce-mode injection collapses duplicate singleton card so slot 2 goes to rocm:dma-third
    assert.ok(turnRes?.message);
    const content = String(turnRes.message.content);
    assert.ok(content.includes("rocm:dup-hi"), "Expected higher-scoring singleton winner to be injected");
    assert.ok(content.includes("rocm:dma-third"), "Expected distinct 3rd card to occupy slot 2");
    assert.ok(!content.includes("rocm:dup-lo"), "Expected colliding duplicate singleton card to be skipped");

    const details = turnRes.message.details as { memoryIds?: number[] };
    assert.deepEqual(details.memoryIds, [dupHi.id, dmaThird.id]);
    assert.ok(!details.memoryIds!.includes(dupLo.id));

    const decisionsPath = path.join(repoRoot, ".pi", "memrec-decisions.jsonl");
    const lastTrace = JSON.parse(
      fs.readFileSync(decisionsPath, "utf8").trim().split("\n").at(-1)!,
    ) as { injectedIds: number[]; wouldInjectIds: number[] };
    assert.deepEqual(lastTrace.injectedIds, [dupHi.id, dmaThird.id]);
    assert.deepEqual(lastTrace.wouldInjectIds, [dupHi.id, dmaThird.id]);
  });

  it("Adaptive worth_staging threshold: calibrated candidateThreshold=0.50 stages 0.55 verified_fix on agent_settled while uncalibrated and config-shifted modes keep 0.70 default", async () => {
    const makeVerifiedFixMsgs = (tag: string): AgentMessage[] =>
      [
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: `${tag}-1`, name: "bash", arguments: { command: `npm test -- ${tag}` } },
          ],
        },
        {
          role: "toolResult",
          toolCallId: `${tag}-1`,
          toolName: "bash",
          content: [{ type: "text", text: `Error: ${tag}_FAIL\nCommand exited with code 1` }],
          isError: true,
        },
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: `${tag}-2`, name: "edit", arguments: { path: "src/retry.ts" } },
          ],
        },
        {
          role: "toolResult",
          toolCallId: `${tag}-2`,
          toolName: "edit",
          content: [{ type: "text", text: "Edited src/retry.ts" }],
          isError: false,
        },
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: `${tag}-3`, name: "bash", arguments: { command: `npm test -- ${tag}` } },
          ],
        },
        {
          role: "toolResult",
          toolCallId: `${tag}-3`,
          toolName: "bash",
          content: [{ type: "text", text: "Passed" }],
          isError: false,
        },
      ] as unknown as AgentMessage[];

    const runSettleTurn = async (
      harness: ReturnType<typeof createPiHarness>,
      prompt: string,
      msgs: AgentMessage[],
    ) => {
      await harness.emit("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt,
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
      await harness.emit("agent_end", { type: "agent_end", messages: msgs });
      await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    };

    // 1. Uncalibrated workspace keeps 0.70 default: 0.55 is rejected, 0.75 is staged
    const uncalWs = makeTempWorkspace("memrec-adapt-uncal-");
    const uncalSrc = path.join(uncalWs.repoRoot, "src", "retry.ts");
    fs.mkdirSync(path.dirname(uncalSrc), { recursive: true });
    fs.writeFileSync(uncalSrc, "export const retries = 3;\n", "utf8");

    let worthProb = 0.55;
    const uncalHarness = createPiHarness({
      repoRoot: uncalWs.repoRoot,
      globalMemoriesDir: uncalWs.globalMemoriesDir,
      globalConfigPath: uncalWs.globalConfigPath,
      classifyFn() {
        return {
          answers: { worth_staging: { type: "bool", probability: worthProb } },
          api: TEST_CLASSIFIER_MODEL.api,
          provider: TEST_CLASSIFIER_MODEL.provider,
          model: TEST_CLASSIFIER_MODEL.id,
          usage: MOCK_USAGE,
          stopReason: "stop",
          timestamp: Date.now(),
        };
      },
    });
    await uncalHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await runSettleTurn(uncalHarness, "Fix retry timeout", makeVerifiedFixMsgs("uncal-low"));
    assert.equal(
      readPendingLessons(uncalWs.repoRoot).length,
      0,
      "Uncalibrated mode must keep 0.70 default and reject worth_staging=0.55",
    );

    worthProb = 0.75;
    await runSettleTurn(uncalHarness, "Fix retry timeout again", makeVerifiedFixMsgs("uncal-hi"));
    assert.equal(
      readPendingLessons(uncalWs.repoRoot).length,
      1,
      "Uncalibrated mode must stage worth_staging=0.75 (>= 0.70)",
    );
    await uncalHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // 2. Calibrated workspace with candidateThreshold=0.50 allows worth_staging=0.55
    const calWs = makeTempWorkspace("memrec-adapt-cal-");
    const calSrc = path.join(calWs.repoRoot, "src", "retry.ts");
    fs.mkdirSync(path.dirname(calSrc), { recursive: true });
    fs.writeFileSync(calSrc, "export const retries = 3;\n", "utf8");
    writeCalibrationFile(
      calWs.repoRoot,
      makeValidCalibration({
        api: TEST_CLASSIFIER_MODEL.api,
        temperature: 0,
        gateThreshold: 0.5,
        candidateThreshold: 0.5,
      }),
    );

    const calHarness = createPiHarness({
      repoRoot: calWs.repoRoot,
      globalMemoriesDir: calWs.globalMemoriesDir,
      globalConfigPath: calWs.globalConfigPath,
      classifyFn() {
        return {
          answers: { worth_staging: { type: "bool", probability: 0.55 } },
          api: TEST_CLASSIFIER_MODEL.api,
          provider: TEST_CLASSIFIER_MODEL.provider,
          model: TEST_CLASSIFIER_MODEL.id,
          usage: MOCK_USAGE,
          stopReason: "stop",
          timestamp: Date.now(),
        };
      },
    });
    await calHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await runSettleTurn(calHarness, "Fix compressed local model lesson", makeVerifiedFixMsgs("cal-55"));
    const staged = readPendingLessons(calWs.repoRoot);
    assert.equal(
      staged.length,
      1,
      "Active valid calibration (candidateThreshold=0.50) must allow worth_staging=0.55 staging",
    );
    assert.equal(staged[0]!.evidenceKind, "verified_fix");

    // session_before_compact also uses adaptive threshold for verified_dead_end
    const deadEndSlice = [
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "de-c1", name: "bash", arguments: { command: "npm run test:deadend" } },
        ],
      },
      {
        role: "toolResult",
        toolCallId: "de-c1",
        toolName: "bash",
        content: [{ type: "text", text: "Error: DEAD_END_BOOM\nCommand exited with code 1" }],
        isError: true,
      },
    ] as unknown as AgentMessage[];
    await calHarness.emit("session_before_compact", {
      type: "session_before_compact",
      preparation: {
        messagesToSummarize: deadEndSlice,
        turnPrefixMessages: [],
        firstKeptEntryId: "k1",
        tokensBefore: 1000,
        settings: { enabled: true, reserveTokens: 2048, keepRecentTokens: 4096 },
      },
      branchEntries: [],
      reason: "threshold",
      willRetry: false,
      signal: new AbortController().signal,
    } as unknown as SessionBeforeCompactEvent);
    const afterCompactStaged = readPendingLessons(calWs.repoRoot);
    assert.equal(
      afterCompactStaged.length,
      2,
      "session_before_compact must stage verified_dead_end at worth_staging=0.55 when calibrated at 0.50",
    );
    assert.ok(afterCompactStaged.some((item) => item.evidenceKind === "verified_dead_end"));

    // Mid-session model switch without touching calibration JSON must flip /memory status to observe
    await calHarness.runMemoryCommand("status");
    assert.match(
      calHarness.notifications.at(-1)?.message ?? "",
      /effective=enforce/,
      "Expected enforce mode before mid-session model swap",
    );
    calHarness.setActiveClassifierModel({
      ...TEST_CLASSIFIER_MODEL,
      api: "llama-cpp-classify",
    });
    await calHarness.runMemoryCommand("status");
    assert.match(
      calHarness.notifications.at(-1)?.message ?? "",
      /effective=observe/,
      "Mid-session classifier API swap must flip /memory status to observe without changing calibration mtime",
    );
    await calHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // Uncalibrated session_before_compact rejects verified_dead_end at worth_staging=0.55
    worthProb = 0.55;
    await uncalHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await uncalHarness.emit("session_before_compact", {
      type: "session_before_compact",
      preparation: {
        messagesToSummarize: deadEndSlice,
        turnPrefixMessages: [],
        firstKeptEntryId: "k1",
        tokensBefore: 1000,
        settings: { enabled: true, reserveTokens: 2048, keepRecentTokens: 4096 },
      },
      branchEntries: [],
      reason: "threshold",
      willRetry: false,
      signal: new AbortController().signal,
    } as unknown as SessionBeforeCompactEvent);
    assert.equal(
      readPendingLessons(uncalWs.repoRoot).length,
      1,
      "Uncalibrated session_before_compact must keep 0.70 default and reject worth_staging=0.55 dead_end",
    );
    await uncalHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // 3. Config-shifted calibration (api mismatch) reverts to observe AND 0.70 default threshold
    const shiftedWs = makeTempWorkspace("memrec-adapt-shift-");
    const shiftedSrc = path.join(shiftedWs.repoRoot, "src", "retry.ts");
    fs.mkdirSync(path.dirname(shiftedSrc), { recursive: true });
    fs.writeFileSync(shiftedSrc, "export const retries = 3;\n", "utf8");
    writeCalibrationFile(
      shiftedWs.repoRoot,
      makeValidCalibration({
        api: "llama-cpp-classify",
        temperature: 0,
        gateThreshold: 0.5,
        candidateThreshold: 0.5,
      }),
    );
    const loadedShifted = loadAndValidateCalibration({
      repoRoot: shiftedWs.repoRoot,
      config: loadMemrecConfig(shiftedWs.repoRoot, shiftedWs.globalConfigPath),
      model: TEST_CLASSIFIER_MODEL,
      globalConfigPath: shiftedWs.globalConfigPath,
    });
    assert.equal(
      loadedShifted.effectiveMode,
      "observe",
      "api mismatch in CalibrationRecord must fail closed to observe mode",
    );

    const shiftedHarness = createPiHarness({
      repoRoot: shiftedWs.repoRoot,
      globalMemoriesDir: shiftedWs.globalMemoriesDir,
      globalConfigPath: shiftedWs.globalConfigPath,
      classifyFn() {
        return {
          answers: { worth_staging: { type: "bool", probability: 0.55 } },
          api: TEST_CLASSIFIER_MODEL.api,
          provider: TEST_CLASSIFIER_MODEL.provider,
          model: TEST_CLASSIFIER_MODEL.id,
          usage: MOCK_USAGE,
          stopReason: "stop",
          timestamp: Date.now(),
        };
      },
    });
    await shiftedHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await runSettleTurn(shiftedHarness, "Fix under shifted api", makeVerifiedFixMsgs("shift-55"));
    assert.equal(
      readPendingLessons(shiftedWs.repoRoot).length,
      0,
      "Config-shifted calibration must fall back to 0.70 default and reject worth_staging=0.55",
    );
    await shiftedHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });
});
