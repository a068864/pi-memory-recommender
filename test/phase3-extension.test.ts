import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import type {
  ClassifierApi,
  ClassifierContext,
  ClassifierModel,
  ClassifierOptions,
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
  parseMemoryMarkdown,
  readMemoryDetails,
  resolveCanonicalRepo,
  saveMemory,
  type RecallCandidate,
} from "../src/db.ts";
import {
  appendPendingLessonDeduplicated,
  cancelHandoff,
  claimPendingHandoffOnce,
  detectMaskedShellExitCode,
  extractCompactionEvidence,
  getPendingLessonsPath,
  hasMemrecOptOut,
  isDeterministicVerifiedFixWorthStaging,
  isLikelyShellFileMutationCommand,
  isReadOnlyInspectionOrVcsCommand,
  isShellToolFailureResult,
  isSingleFileReadOnlyInspectionCommand,
  looksLikeUserCorrection,
  MANUAL_FIX_PLACEHOLDER,
  maybeWriteAutoShutdownHandoff,
  readPendingLessons,
  removeMatchingPendingLessons,
  resolveSafeRepoFile,
  stageCompactionLesson,
  stageUserCorrectionLesson,
  stripMaskedExitTrailer,
  stripShellExitLines,
  synthesizePendingCardDraft,
  tokenizeShellWords,
  updatePendingLessons,
  writeManualHandoff,
  writePendingLessons,
  type AgentMessage,
  type PendingLessonRecord,
} from "../src/handoff-compaction.ts";
import {
  ASTUTE_RAG_AUTHORITY_LINE,
  ASTUTE_RAG_IGNORE_LINE,
  createMemoryRecommenderExtension,
  DECISIONS_LOG_REL_PATH,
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
import { captureCitations, verifyCitations } from "../src/verify.ts";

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
  sessionId?: string;
  mode?: ExtensionMode;
  trusted?: boolean;
  hasUI?: boolean;
  now?: () => number;
  classifyFn?: (
    context: ClassifierContext,
    options?: ClassifierOptions,
  ) => Promise<ClassifierResult> | ClassifierResult;
}

function createPiHarness(opts: HarnessOptions) {
  const handlers = new Map<string, Array<(event: unknown, ctx: ExtensionContext) => unknown>>();
  const commands = new Map<string, { handler: (args: string, ctx: ExtensionCommandContext) => Promise<void> | void }>();
  const tools = new Map<string, { execute: (...args: unknown[]) => Promise<unknown> }>();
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
  let currentSessionId = opts.sessionId ?? "test-session-1";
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
    registerTool(def: { name: string; execute: (...args: unknown[]) => Promise<unknown> }) {
      tools.set(def.name, def);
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
      options?: ClassifierOptions,
    ): Promise<ClassifierResult> {
      classifyCalls += 1;
      if (opts.classifyFn) {
        return opts.classifyFn(context, options);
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
      getSessionId: () => currentSessionId,
      buildContextEntries: () => contextEntries.filter((e) => e.type !== "custom"),
      getBranch: () => [...contextEntries],
    },
  } as unknown as ExtensionContext;

  const factory = createMemoryRecommenderExtension({
    globalMemoriesDir: opts.globalMemoriesDir,
    globalConfigPath: opts.globalConfigPath,
    now: opts.now,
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
      await commands.get("memrec")?.handler(args, ctx as unknown as ExtensionCommandContext);
    },
    runTool: async (name: string, params: Record<string, unknown>) =>
      tools.get(name)!.execute("tc-tool", params, undefined, undefined, ctx),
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
    assert.ok(
      content.includes(
        "(live src/drifted.ts: export function renamedPipelineV2() { return 42; })",
      ),
      `drifted card must surface actionable liveExcerpt beside STALE WARNING: ${content}`,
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

  it("MEMREC-ACTIVE-2: Conformally gated cited-file + diagnostic stderr JIT recall, hub-manifest skip, unified maxInject budget, dedup, and /tree reset", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-a2-jit-");

    const fileA = path.join(repoRoot, "src", "billing.ts");
    const fileB = path.join(repoRoot, "src", "queue.ts");
    const fileC = path.join(repoRoot, "src", "uncited.ts");
    const fileNamed = path.join(repoRoot, "src", "named.ts");
    const tsconfigFile = path.join(repoRoot, "tsconfig.json");
    fs.mkdirSync(path.dirname(fileA), { recursive: true });
    fs.writeFileSync(fileA, "export function chargeInvoice() { return 1; }\n", "utf8");
    fs.writeFileSync(fileB, "export function enqueueJob() { return 2; }\n", "utf8");
    fs.writeFileSync(fileC, "export function plainHelper() { return 3; }\n", "utf8");
    fs.writeFileSync(fileNamed, "export function namedEntry() { return 4; }\n", "utf8");
    fs.writeFileSync(tsconfigFile, '{"compilerOptions":{"erasableSyntaxOnly":true}}\n', "utf8");

    // Explicit maxInject: 2 exercises multi-card unified budget alongside hub-manifest skip & stderr JIT
    fs.mkdirSync(path.join(repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ maxInject: 2 }, null, 2),
      "utf8",
    );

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
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "ts:hub-manifest-rule",
      kind: "constraint",
      title: "Keep erasableSyntaxOnly enabled in tsconfig.json",
      content:
        "When editing tsconfig.json: avoid disabling erasableSyntaxOnly -> instead keep strip-types compatibility intact.",
      symbols: ["erasableSyntaxOnly"],
      citeFiles: [{ path: "tsconfig.json", anchor: "erasableSyntaxOnly" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "sqlite:wal-busy-timeout",
      kind: "root_cause",
      title: "Set PRAGMA busy_timeout=5000 on SQLITE_BUSY WAL contention",
      content:
        "When concurrent WAL writes fail with SQLITE_BUSY: avoid zero-wait retries -> instead execute PRAGMA busy_timeout = 5000 after opening SQLite.",
      symbols: ["SQLITE_BUSY", "busy_timeout"],
    });

    // Give cardA2 higher used_count so deterministic Stage-1 order places cardA2 before cardA1
    const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    try {
      db.prepare(`UPDATE memories SET used_count = 5 WHERE id = ?`).run(cardA2.id);
      db.prepare(`UPDATE memories SET used_count = 2 WHERE id = ?`).run(cardA1.id);
      db.prepare(`UPDATE memories SET used_count = 0 WHERE id = ?`).run(cardA3.id);
    } finally {
      db.close();
    }

    writeCalibrationFile(repoRoot, makeValidCalibration());

    let failClassifier = false;
    let allowNamedScore = false;
    let allowTurn0Billing = false;
    let allowTurn0TwoCards = false;
    const seenClassifyContexts: Array<{ prompt: string; activeFiles: string[] }> = [];
    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: async (context) => {
        if (failClassifier) {
          throw new Error("simulated classifier failure");
        }
        const st = context.state as {
          prompt?: string;
          active_files?: string[];
          candidates?: Record<string, { topic_key?: string }>;
        };
        const activeFiles = Array.isArray(st.active_files) ? st.active_files : [];
        const cands = st.candidates ?? {};
        seenClassifyContexts.push({
          prompt: String(st.prompt ?? ""),
          activeFiles: [...activeFiles],
        });

        const answers: Record<string, { type: "bool"; probability: number }> = {};
        let maxCand = 0.05;
        for (const key of Object.keys(context.questions)) {
          if (key === "needs_memory") continue;
          const tk = cands[key]?.topic_key ?? "";
          let prob = 0.05;
          if (activeFiles.includes("src/billing.ts")) {
            if (tk === "billing:rounding") prob = 0.96;
            else if (tk === "billing:idempotency") prob = 0.94; // gap 0.02 <= 0.04
            else if (tk === "billing:third-overflow") prob = 0.10; // unrelated distractor
          } else if (activeFiles.includes("src/queue.ts")) {
            if (tk === "queue:backpressure") prob = 0.95;
          } else if (activeFiles.includes("tsconfig.json")) {
            if (tk === "ts:hub-manifest-rule") prob = 0.95;
          } else if (String(st.prompt ?? "").includes("SQLITE_BUSY")) {
            if (tk === "sqlite:wal-busy-timeout") prob = 0.96;
          } else if (activeFiles.includes("src/named.ts") && allowNamedScore) {
            if (tk === "named:guard") prob = 0.95;
          } else if (allowTurn0Billing) {
            if (tk === "named:guard") prob = 0.96;
            else if (allowTurn0TwoCards && tk === "queue:backpressure") prob = 0.94;
          }
          if (prob > maxCand) maxCand = prob;
          answers[key] = { type: "bool", probability: prob };
        }
        if ("needs_memory" in context.questions) {
          answers.needs_memory = {
            type: "bool",
            probability: maxCand >= 0.8 ? 0.96 : 0.05,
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

    // 2b. Exploratory read("tsconfig.json") hub manifest is skipped with 0 classifier calls
    const tsconfigRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-tsconfig-read",
      toolName: "read",
      input: { path: "tsconfig.json" },
      content: [{ type: "text", text: '{"compilerOptions":{"erasableSyntaxOnly":true}}\n' }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(tsconfigRead, undefined, "exploratory read(tsconfig.json) hub manifest must return undefined");
    assert.equal(harness.getClassifyCalls(), callsBeforeToolResults, "hub manifest read must make 0 classifier calls");

    // 3. Generic bash exit-1 (<12 diagnostic chars) and passing powershell return undefined with 0 classifier calls
    const bashRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-bash",
      toolName: "bash",
      input: { command: "cat src/billing.ts", path: "src/billing.ts" },
      content: [{ type: "text", text: "Command exited with code 1" }],
      details: undefined,
      isError: true,
    } as ToolResultEvent);
    assert.equal(bashRes, undefined, "generic bash exit-1 tool_result must return undefined with 0 RPCs");

    const psRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-ps",
      toolName: "powershell",
      input: { command: "Select-String -Pattern chargeInvoice -Path src/billing.ts" },
      content: [{ type: "text", text: "ok" }],
      details: undefined,
      isError: false,
    } as ToolResultEvent);
    assert.equal(psRes, undefined, "multi-file/search powershell tool_result must never trigger JIT recall");
    assert.equal(harness.getClassifyCalls(), callsBeforeToolResults);

    // 4. read of newly discovered cited file makes 1 conformal classifier call using state.lastUserGoal + active_files: ["src/billing.ts"]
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

    const billingRes = await harness.emit<ToolResultEventResult>("tool_result", readEvent);

    assert.equal(
      harness.getClassifyCalls(),
      callsBeforeToolResults + 1,
      "Newly opened cited file must run exactly 1 conformal Stage-2 classifier call",
    );
    const lastJitCtx = seenClassifyContexts[seenClassifyContexts.length - 1]!;
    assert.equal(
      lastJitCtx.prompt,
      "Investigate timeout starting from src/named.ts",
      "JIT classifier call must use in-distribution state.lastUserGoal",
    );
    assert.deepEqual(lastJitCtx.activeFiles, ["src/billing.ts"]);
    assert.ok(billingRes?.content, "must return patched content");
    assert.equal(billingRes.details, undefined, "must not return details patch");
    assert.deepEqual(readEvent.details, { lineCount: 1, truncated: false }, "must not mutate event.details");
    assert.equal(billingRes.content.length, 2, "must append one text block to existing content");

    const appendedText =
      billingRes.content[1]?.type === "text" ? billingRes.content[1].text : "";
    assert.ok(appendedText.includes('<recalled_memories origin="pi-memrec-jit">'));
    assert.ok(appendedText.includes(ASTUTE_RAG_AUTHORITY_LINE));
    assert.ok(appendedText.includes(ASTUTE_RAG_IGNORE_LINE));
    assert.ok(appendedText.includes("billing:rounding"), "higher-scoring card must be selected");
    assert.ok(appendedText.includes("billing:idempotency"), "co-winner within dominance margin must be selected");
    assert.ok(!appendedText.includes("billing:third-overflow"), "unrelated distractor (0.10) must be rejected");
    assert.ok(
      appendedText.indexOf("billing:rounding") < appendedText.indexOf("billing:idempotency"),
      "must sort deterministically by probability DESC",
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

    // 5. Remaining per-turn budget is now 0 -> reading another cited file returns undefined with 0 classifier calls
    const callsAtZeroBudget = harness.getClassifyCalls();
    const queueOverBudget = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-queue-1",
      toolName: "read",
      input: { path: "src/queue.ts" },
      content: [{ type: "text", text: "export function enqueueJob() { return 2; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(queueOverBudget, undefined, "must respect unified per-turn maxInject cap across tool_result calls");
    assert.equal(harness.getClassifyCalls(), callsAtZeroBudget, "remainingBudget === 0 must make 0 classifier calls");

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

    // 6. Turn 2: short "continue" hits Tier-0 skip while preserving state.lastUserGoal.
    // Prior-turn budget-skipped src/queue.ts must NOW fire conformal JIT recall (1 call),
    // while src/billing.ts deduplicates cardA2/cardA1 and conformally rejects unrelated cardA3 (0.10).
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
    assert.equal(harness.getClassifyCalls(), callsTurn2 + 1, "budget-deferred file fires 1 conformal JIT call on next turn");
    assert.equal(
      seenClassifyContexts[seenClassifyContexts.length - 1]!.prompt,
      "Investigate timeout starting from src/named.ts",
      "Tier-0 continue turn must keep real state.lastUserGoal for JIT scoring",
    );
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
    assert.equal(harness.getClassifyCalls(), callsTurn2 + 2);
    assert.equal(billingTurn2, undefined, "remaining low-probability distractor cardA3 (0.10) must be rejected by conformal gate");

    // Turn 3: queue:backpressure is already deduped -> read("src/queue.ts") returns undefined with 0 classifier calls
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "One more check on invoices",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsTurn3 = harness.getClassifyCalls();
    const queueTurn3 = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-queue-3",
      toolName: "read",
      input: { path: "src/queue.ts" },
      content: [{ type: "text", text: "export function enqueueJob() { return 2; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(queueTurn3, undefined, "deduped queue card must not re-fire");
    assert.equal(harness.getClassifyCalls(), callsTurn3, "fully deduped file must make 0 classifier calls");

    // 7. /tree navigation keeping branch custom entries restores dedup state
    const lastEntryId = harness.contextEntries[harness.contextEntries.length - 1]?.id ?? null;
    await harness.emit("session_tree", {
      type: "session_tree",
      newLeafId: lastEntryId,
      oldLeafId: lastEntryId,
    });
    const callsAfterKeepTree = harness.getClassifyCalls();
    const afterKeepTree = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-queue-keep",
      toolName: "read",
      input: { path: "src/queue.ts" },
      content: [{ type: "text", text: "export function enqueueJob() { return 2; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(afterKeepTree, undefined, "/tree on branch retaining memrec-jit-recall entries must keep dedup");
    assert.equal(harness.getClassifyCalls(), callsAfterKeepTree);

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
    // read("src/named.ts") rescues named:guard via conformal tool_result JIT recall.
    failClassifier = true;
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Investigate timeout starting from src/named.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    failClassifier = false;
    allowNamedScore = true;
    const namedRescue = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-named-rescue",
      toolName: "read",
      input: { path: "src/named.ts" },
      content: [{ type: "text", text: "export function namedEntry() { return 4; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    allowNamedScore = false;
    assert.ok(namedRescue?.content, "failed Turn-0 classifier must not block conformal tool_result fallback");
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

    // 11. Unified maxInject = 2 budget shared between Turn 0 and JIT:
    // (a) Turn 0 injects 1 card -> remainingBudget = 1 for JIT (caps billing.ts to 1 card instead of 2)
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", {
      type: "session_tree",
      newLeafId: null,
      oldLeafId: null,
    });
    allowTurn0Billing = true;
    allowTurn0TwoCards = false;
    const t0OneCard = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check namedEntry global state options",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(
      String(t0OneCard?.message?.content ?? "").includes("named:guard"),
      "Turn 0 must inject 1 card",
    );

    const jitOneLeft = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-billing-one-left",
      toolName: "read",
      input: { path: "src/billing.ts" },
      content: [{ type: "text", text: "export function chargeInvoice() { return 1; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(jitOneLeft?.content, "JIT must receive remainingBudget = 1");
    const jitOneLeftText =
      jitOneLeft.content[1]?.type === "text" ? jitOneLeft.content[1].text : "";
    assert.ok(jitOneLeftText.includes("billing:rounding"), "top-1 JIT card must fill remaining slot");
    assert.ok(!jitOneLeftText.includes("billing:idempotency"), "second JIT card must be capped by unified maxInject = 2");

    const callsAfterUnifiedCap = harness.getClassifyCalls();
    const queueBlocked = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-queue-unified-zero",
      toolName: "read",
      input: { path: "src/queue.ts" },
      content: [{ type: "text", text: "export function enqueueJob() { return 2; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(queueBlocked, undefined, "remainingBudget = 0 after Turn-0 (1) + JIT (1) must block further JIT");
    assert.equal(harness.getClassifyCalls(), callsAfterUnifiedCap, "remainingBudget = 0 must make 0 classifier calls");

    // (b) Turn 0 injects 2 cards -> remainingBudget = 0 for JIT (0 classifier calls, file remains eligible next turn)
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", {
      type: "session_tree",
      newLeafId: null,
      oldLeafId: null,
    });
    allowTurn0TwoCards = true;
    const t0TwoCards = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check namedEntry global state options and enqueueJob concurrency backpressure",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    allowTurn0Billing = false;
    allowTurn0TwoCards = false;
    assert.ok(String(t0TwoCards?.message?.content ?? "").includes("named:guard"));
    assert.ok(String(t0TwoCards?.message?.content ?? "").includes("queue:backpressure"));

    const callsAfterTurn0Two = harness.getClassifyCalls();
    const billingBlockedAfterTurn0Two = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-billing-t0-full",
      toolName: "read",
      input: { path: "src/billing.ts" },
      content: [{ type: "text", text: "export function chargeInvoice() { return 1; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(billingBlockedAfterTurn0Two, undefined, "Turn-0 injecting 2 cards must leave 0 budget for JIT");
    assert.equal(harness.getClassifyCalls(), callsAfterTurn0Two, "Turn-0 full budget must make 0 JIT classifier calls");

    // Next turn resets unified budget so previously budget-deferred src/billing.ts is eligible again
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "continue",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const billingNextTurn = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-billing-next-turn",
      toolName: "read",
      input: { path: "src/billing.ts" },
      content: [{ type: "text", text: "export function chargeInvoice() { return 1; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(billingNextTurn?.content, "budget-deferred file must stay eligible on subsequent turn");

    // 12. Diagnostic bash stderr JIT recall (1 conformal RPC -> tool_result_stderr) + error signature dedup + edit(tsconfig.json) eligibility
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "continue",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsBeforeStderrJit = harness.getClassifyCalls();
    const diagBashRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-bash-diag",
      toolName: "bash",
      input: { command: "node scripts/run-wal-test.mjs" },
      content: [
        {
          type: "text",
          text: "Error: SQLITE_BUSY: database is locked during concurrent WAL write without busy_timeout\nCommand exited with code 3",
        },
      ],
      details: undefined,
      isError: true,
    } as ToolResultEvent);
    assert.equal(
      harness.getClassifyCalls(),
      callsBeforeStderrJit + 1,
      "Diagnostic bash stderr failure must run exactly 1 conformal classifier call",
    );
    assert.ok(diagBashRes?.content, "Diagnostic bash stderr failure must inject pi-memrec-jit");
    const diagText =
      diagBashRes.content[1]?.type === "text" ? diagBashRes.content[1].text : "";
    assert.ok(diagText.includes('<recalled_memories origin="pi-memrec-jit">'));
    assert.ok(diagText.includes("sqlite:wal-busy-timeout"));

    // Identical diagnostic stderr retry must be deduped by seenErrorSignatures (0 classifier calls)
    const callsAfterStderrJit = harness.getClassifyCalls();
    const diagBashRetry = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-bash-diag-retry",
      toolName: "bash",
      input: { command: "node scripts/run-wal-test.mjs" },
      content: [
        {
          type: "text",
          text: "Error: SQLITE_BUSY: database is locked during concurrent WAL write without busy_timeout\nCommand exited with code 3",
        },
      ],
      details: undefined,
      isError: true,
    } as ToolResultEvent);
    assert.equal(diagBashRetry, undefined, "Identical diagnostic stderr retry must be deduped");
    assert.equal(harness.getClassifyCalls(), callsAfterStderrJit, "Deduped stderr retry must make 0 RPCs");

    // Verify tool_result_stderr decision trace entry was logged
    const decisionsLog = fs.readFileSync(
      path.join(repoRoot, ".pi", "memrec-decisions.jsonl"),
      "utf8",
    );
    assert.ok(
      decisionsLog.includes('"trigger":"tool_result_stderr"'),
      "Diagnostic stderr JIT must log trigger: tool_result_stderr",
    );

    // Unlike read("tsconfig.json"), edit("tsconfig.json") remains eligible for conformal JIT recall
    const tsconfigEditRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-tsconfig-edit",
      toolName: "edit",
      input: { path: "tsconfig.json" },
      content: [{ type: "text", text: "Edited tsconfig.json" }],
      details: { diff: "" },
      isError: false,
    } as ToolResultEvent);
    assert.ok(tsconfigEditRes?.content, "edit(tsconfig.json) must remain eligible for JIT recall");
    const tsconfigEditText =
      tsconfigEditRes.content[1]?.type === "text" ? tsconfigEditRes.content[1].text : "";
    assert.ok(tsconfigEditText.includes("ts:hub-manifest-rule"));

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
      "rocm:dup-lo": 0.92,
      "rocm:dma-third": 0.91,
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

    // Mid-session model switch without touching calibration JSON must flip /memrec status to OBSERVE
    await calHarness.runMemoryCommand("status");
    assert.match(
      calHarness.notifications.at(-1)?.message ?? "",
      /effective=ENFORCE/,
      "Expected ENFORCE mode before mid-session model swap",
    );
    calHarness.setActiveClassifierModel({
      ...TEST_CLASSIFIER_MODEL,
      api: "llama-cpp-classify",
    });
    await calHarness.runMemoryCommand("status");
    assert.match(
      calHarness.notifications.at(-1)?.message ?? "",
      /effective=OBSERVE/,
      "Mid-session classifier API swap must flip /memrec status to OBSERVE without changing calibration mtime",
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

  it("Gate 12: classifier.appendSessionUsage=false suppresses pi.appendUsage while logging classifier tokens in memrec-decisions.jsonl", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-no-usage-");
    const srcFile = path.join(repoRoot, "src", "allocator.ts");
    fs.mkdirSync(path.dirname(srcFile), { recursive: true });
    fs.writeFileSync(
      srcFile,
      "export function allocPinnedBuffer(bytes: number) { return bytes; }\n",
      "utf8",
    );

    fs.mkdirSync(path.join(repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      `${JSON.stringify({ classifier: { appendSessionUsage: false } }, null, 2)}\n`,
      "utf8",
    );

    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "rocm:wddm-cap-nousage",
      title: "WDDM pinned allocation cap",
      content:
        "When allocating ROCm DMA buffers in src/allocator.ts: avoid exceeding 256MB per WDDM allocation -> instead chunk via allocPinnedBuffer.",
      symbols: ["allocPinnedBuffer"],
      citeFiles: [{ path: "src/allocator.ts", anchor: "allocPinnedBuffer" }],
    });

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn(context) {
        const answers: Record<string, { type: "bool"; probability: number }> = {
          needs_memory: { type: "bool", probability: 0.2 },
        };
        for (const qId of Object.keys(context.questions)) {
          if (qId !== "needs_memory") {
            answers[qId] = { type: "bool", probability: 0.1 };
          }
        }
        return {
          answers,
          api: TEST_CLASSIFIER_MODEL.api,
          provider: TEST_CLASSIFIER_MODEL.provider,
          model: TEST_CLASSIFIER_MODEL.id,
          usage: {
            ...MOCK_USAGE,
            input: 120,
            cacheRead: 480,
            cacheWrite: 20,
            output: 4,
            totalTokens: 624,
          },
          stopReason: "stop",
          timestamp: Date.now(),
        };
      },
    });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix allocPinnedBuffer OOM failure in src/allocator.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    assert.equal(harness.getClassifyCalls(), 1, "classifier should still be invoked");
    assert.equal(
      harness.usageRecords.length,
      0,
      "classifier.appendSessionUsage=false must record 0 entries in pi.appendUsage",
    );

    const decisionsPath = path.join(repoRoot, ".pi", "memrec-decisions.jsonl");
    assert.ok(fs.existsSync(decisionsPath), "decision trace JSONL must be written");
    const trace = JSON.parse(fs.readFileSync(decisionsPath, "utf8").trim().split("\n")[0]!) as {
      classifierInputTokens?: number;
      classifierOutputTokens?: number;
    };
    assert.equal(
      trace.classifierInputTokens,
      620,
      "decision trace must sum input + cacheRead + cacheWrite into classifierInputTokens",
    );
    assert.equal(
      trace.classifierOutputTokens,
      4,
      "decision trace must log classifierOutputTokens",
    );

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("Gate 12: Masked shell exit detection (; echo EXIT:$?) stages verified_fix without false positives", () => {
    const repoRoot = fs.mkdtempSync(
      path.join(os.tmpdir(), "memrec-p3-masked-exit-"),
    );
    try {

    // 1. Unit checks for detectMaskedShellExitCode & stripMaskedExitTrailer
    assert.equal(
      detectMaskedShellExitCode(
        "node test/run-suite.mjs; echo EXIT:$?",
        "Error [HARNESS_EPOCH]: missing required flag --epoch=v2-strict\nEXIT:2\n",
      ),
      2,
    );
    assert.equal(
      detectMaskedShellExitCode(
        'node test/run-suite.mjs --epoch=v2-strict; echo "EXIT_CODE=$?"',
        "AssertionError: 350 !== 600\nEXIT_CODE=1\n",
      ),
      1,
    );
    assert.equal(
      detectMaskedShellExitCode("node test/run-suite.mjs; echo $?", "fail\n127\n"),
      127,
    );
    assert.equal(
      detectMaskedShellExitCode(
        'node test/run-suite.mjs; Write-Output "EXIT:$LASTEXITCODE"',
        "boom\nEXIT:2\n",
      ),
      2,
    );

    // Zero false positives: EXIT:0, no $? trailer, standalone echo, bare number with labeled trailer
    assert.equal(
      detectMaskedShellExitCode(
        "node test/run-suite.mjs --epoch=v2-strict; echo EXIT:$?",
        "harness-suite-ok:v2-strict\nEXIT:0\n",
      ),
      null,
    );
    assert.equal(
      detectMaskedShellExitCode("cat fixture.log", "EXIT:2\n"),
      null,
    );
    assert.equal(
      detectMaskedShellExitCode("echo EXIT:2", "EXIT:2\n"),
      null,
    );
    assert.equal(
      detectMaskedShellExitCode("node test/run-suite.mjs; echo EXIT:$?", "2\n"),
      null,
    );
    assert.equal(
      stripMaskedExitTrailer("node test/run-suite.mjs --epoch=v2-strict; echo EXIT:$?"),
      "node test/run-suite.mjs --epoch=v2-strict",
    );
    assert.equal(
      stripMaskedExitTrailer("node test/run-suite.mjs --epoch=v2-strict"),
      "node test/run-suite.mjs --epoch=v2-strict",
    );
    assert.equal(
      isShellToolFailureResult({
        isError: false,
        command: "node test/run-suite.mjs; echo EXIT:$?",
        resultOrContent: { content: [{ type: "text", text: "Error\nEXIT:2\n" }] },
      }),
      true,
    );
    assert.equal(
      isShellToolFailureResult({
        isError: false,
        command: "node test/run-suite.mjs --epoch=v2-strict; echo EXIT:$?",
        resultOrContent: { content: [{ type: "text", text: "ok\nEXIT:0\n" }] },
      }),
      false,
    );

    // 2. End-to-end extractCompactionEvidence stages verified_fix when glimmer-coder wraps bash with `; echo EXIT:$?`
    const maskedTrace = [
      { role: "user", content: "Fix checksum in src/checksum.mjs and verify via node test/run-suite.mjs", timestamp: 1 },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "b1", name: "bash", arguments: { command: "node test/run-suite.mjs; echo EXIT:$?" } }],
        timestamp: 2,
      },
      {
        role: "toolResult",
        toolCallId: "b1",
        toolName: "bash",
        content: [{ type: "text", text: "Error [HARNESS_EPOCH]: missing required flag --epoch=v2-strict for deterministic ledger replay\nEXIT:2\n" }],
        isError: false,
        timestamp: 3,
      },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "e1", name: "edit", arguments: { path: "src/checksum.mjs" } }],
        timestamp: 4,
      },
      {
        role: "toolResult",
        toolCallId: "e1",
        toolName: "edit",
        content: [{ type: "text", text: "Successfully replaced 1 block(s) in src/checksum.mjs." }],
        isError: false,
        timestamp: 5,
      },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "b2", name: "bash", arguments: { command: "node test/run-suite.mjs --epoch=v2-strict; echo EXIT:$?" } }],
        timestamp: 6,
      },
      {
        role: "toolResult",
        toolCallId: "b2",
        toolName: "bash",
        content: [{ type: "text", text: "harness-suite-ok:v2-strict\nEXIT:0\n" }],
        isError: false,
        timestamp: 7,
      },
    ] as unknown as AgentMessage[];

    const ev = extractCompactionEvidence(maskedTrace, repoRoot);
    assert.equal(ev.failedCommands.length, 1);
    assert.equal(ev.failedCommands[0]!.exitCode, 2);
    assert.equal(ev.failedCommands[0]!.command, "node test/run-suite.mjs");
    assert.equal(ev.passingCommands.length, 1);
    assert.equal(ev.passingCommands[0]!.command, "node test/run-suite.mjs --epoch=v2-strict");
    assert.equal(ev.lessonCandidate?.evidenceKind, "verified_fix");
    assert.equal(ev.lessonCandidate?.failedCommand, "node test/run-suite.mjs");
    assert.equal(ev.lessonCandidate?.passingCommand, "node test/run-suite.mjs --epoch=v2-strict");
    assert.deepEqual(ev.lessonCandidate?.touchedFiles, ["src/checksum.mjs"]);
    } finally {
      fs.rmSync(repoRoot, { recursive: true, force: true });
    }
  });

  it("Gate 13: Review regressions — recall stripping in compaction, linked-bundle maxInject cap, and truncated promptFiles eligibility", async () => {
    // (a) extractCompactionEvidence ignores appended <recalled_memories> blocks in failed bash output
    const repoRootA = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-p3-strip-"));
    try {
      const msgs = [
        { role: "user", content: "Run WAL concurrency check", timestamp: 1 },
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "b1", name: "bash", arguments: { command: "node scripts/wal.mjs" } }],
          timestamp: 2,
        },
        {
          role: "toolResult",
          toolCallId: "b1",
          toolName: "bash",
          content: [
            {
              type: "text",
              text: [
                "SQLITE_BUSY: database is locked",
                "Command exited with code 3",
                "",
                '<recalled_memories origin="pi-memrec-jit">',
                "Authority rule: Live repository files override historical memories.",
                "- [repo:root_cause] wal:busy — When writes fail with Error: avoid zero wait -> instead set timeout.",
                "</recalled_memories>",
              ].join("\n"),
            },
          ],
          isError: true,
          timestamp: 3,
        },
      ] as unknown as AgentMessage[];
      const ev = extractCompactionEvidence(msgs, repoRootA);
      assert.equal(ev.failedCommands.length, 1);
      assert.equal(ev.failedCommands[0]!.firstErrorLine, "SQLITE_BUSY: database is locked");
      assert.ok(
        !ev.failedCommands[0]!.errorExcerpt.includes("<recalled_memories"),
        `errorExcerpt must strip injected recall blocks: ${ev.failedCommands[0]!.errorExcerpt}`,
      );
      assert.ok(
        !ev.failedCommands[0]!.errorExcerpt.includes("wal:busy"),
        `errorExcerpt must not echo recalled card text: ${ev.failedCommands[0]!.errorExcerpt}`,
      );
    } finally {
      fs.rmSync(repoRootA, { recursive: true, force: true });
    }

    // (b) maxInject=2 with Turn-0 injecting 1 card caps linked JIT pair to 1 card (total 2, never 3)
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-p3-rev-");
    const alphaFile = path.join(repoRoot, "src", "alpha.ts");
    const betaFile = path.join(repoRoot, "src", "beta.ts");
    const linkedFile = path.join(repoRoot, "src", "linked.ts");
    fs.mkdirSync(path.dirname(alphaFile), { recursive: true });
    fs.writeFileSync(alphaFile, "export const alphaVal = 1;\n", "utf8");
    fs.writeFileSync(betaFile, "export const betaVal = 2;\n", "utf8");
    fs.writeFileSync(linkedFile, "export const linkedVal = 3;\n", "utf8");

    fs.mkdirSync(path.join(repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ maxInject: 2, stage1Limit: 2 }, null, 2),
      "utf8",
    );

    const alphaCard = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "alpha:one",
      kind: "constraint",
      title: "Alpha constraint one",
      content: "When updating alphaVal in src/alpha.ts: avoid float -> instead keep integer.",
      symbols: ["alphaVal"],
      citeFiles: [{ path: "src/alpha.ts", anchor: "alphaVal" }],
    });
    const alphaCard2 = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "alpha:two",
      kind: "constraint",
      title: "Alpha constraint two",
      content: "When updating alphaVal in src/alpha.ts: avoid mutation -> instead copy object.",
      symbols: ["alphaVal"],
      citeFiles: [{ path: "src/alpha.ts", anchor: "alphaVal" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "beta:guard",
      kind: "constraint",
      title: "Beta guard",
      content: "When updating betaVal in src/beta.ts: avoid sync I/O -> instead stream.",
      symbols: ["betaVal"],
      citeFiles: [{ path: "src/beta.ts", anchor: "betaVal" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "beta:extra",
      kind: "constraint",
      title: "Beta extra guard",
      content: "When reading betaVal in src/beta.ts: avoid unbounded buffering -> instead chunk lines.",
      symbols: ["betaVal"],
      citeFiles: [{ path: "src/beta.ts", anchor: "betaVal" }],
    });
    const linkA = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "link:first",
      kind: "constraint",
      title: "Linked card first",
      content: "When changing linkedVal in src/linked.ts: avoid races -> instead lock with [[link:second]].",
      symbols: ["linkedVal"],
      links: ["link:second"],
      citeFiles: [{ path: "src/linked.ts", anchor: "linkedVal" }],
    });
    const linkB = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "link:second",
      kind: "constraint",
      title: "Linked card second",
      content: "When changing linkedVal in src/linked.ts: avoid deadlocks -> instead order mutexes.",
      symbols: ["linkedVal"],
      citeFiles: [{ path: "src/linked.ts", anchor: "linkedVal" }],
    });

    const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    try {
      db.prepare("UPDATE memories SET used_count = 10 WHERE id = ?").run(alphaCard.id);
      db.prepare("UPDATE memories SET used_count = 9 WHERE id = ?").run(alphaCard2.id);
      db.prepare("UPDATE memories SET used_count = 8 WHERE id = ?").run(linkA.id);
      db.prepare("UPDATE memories SET used_count = 7 WHERE id = ?").run(linkB.id);
    } finally {
      db.close();
    }

    writeCalibrationFile(repoRoot, makeValidCalibration());

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn(context) {
        const st = context.state as {
          active_files?: string[];
          candidates?: Record<string, { topic_key?: string }>;
        };
        const activeFiles = Array.isArray(st.active_files) ? st.active_files : [];
        const cands = st.candidates ?? {};
        const answers: Record<string, { type: "bool"; probability: number }> = {};
        let maxCand = 0.05;
        for (const qId of Object.keys(context.questions)) {
          if (qId === "needs_memory") continue;
          const tk = cands[qId]?.topic_key ?? "";
          let prob = 0.05;
          if (activeFiles.includes("src/linked.ts")) {
            if (tk === "link:first") prob = 0.96;
            else if (tk === "link:second") prob = 0.72;
          } else if (activeFiles.includes("src/beta.ts") && !activeFiles.includes("src/alpha.ts")) {
            if (tk === "beta:guard") prob = 0.95;
          } else if (tk === "alpha:one") {
            prob = 0.96;
          }
          if (prob > maxCand) maxCand = prob;
          answers[qId] = { type: "bool", probability: prob };
        }
        if ("needs_memory" in context.questions) {
          answers.needs_memory = { type: "bool", probability: maxCand >= 0.8 ? 0.96 : 0.05 };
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

    // Turn 0 names src/alpha.ts & src/beta.ts; stage1Limit=2 returns only alpha:one + alpha:two,
    // injects only alpha:one (1 card -> remainingBudget=1).
    const t0 = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Update alphaVal in src/alpha.ts and check src/beta.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const t0Content = String(t0?.message?.content ?? "");
    assert.ok(t0Content.includes("alpha:one"));
    assert.ok(!t0Content.includes("alpha:two"));

    // (c) src/beta.ts was truncated out of Turn 0's Stage-1 slate, so read(src/beta.ts) must still fire JIT recall
    const betaRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-beta",
      toolName: "read",
      input: { path: "src/beta.ts" },
      content: [{ type: "text", text: "export const betaVal = 2;\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(betaRead?.content, "truncated promptFile src/beta.ts must remain eligible for JIT recall");
    const betaText = betaRead.content[1]?.type === "text" ? betaRead.content[1].text : "";
    assert.ok(betaText.includes("beta:guard"));

    // Reset branch so alpha:one is eligible again; Turn 0 injects alpha:one (1 card -> remainingBudget=1).
    // JIT on linked [[wikilink]] pair must inject ONLY link:first (1 + 1 = 2 <= maxInject).
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", {
      type: "session_tree",
      newLeafId: null,
      oldLeafId: null,
    });
    const t0b = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Update alphaVal in src/alpha.ts again",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(
      String(t0b?.message?.content ?? "").includes("alpha:one"),
      "second turn must inject alpha:one so remainingBudget is 1",
    );
    const linkedRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-linked",
      toolName: "read",
      input: { path: "src/linked.ts" },
      content: [{ type: "text", text: "export const linkedVal = 3;\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(linkedRead?.content, "linked.ts must fill the single remaining slot");
    const linkedText = linkedRead.content[1]?.type === "text" ? linkedRead.content[1].text : "";
    assert.ok(linkedText.includes("] link:first"));
    assert.ok(
      !linkedText.includes("] link:second"),
      `linked companion must NOT overflow maxInject=2 when Turn 0 already injected 1 card: ${linkedText}`,
    );

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("MEMREC-FIX-7: Turn-0 pre-filters orphaned_path citations before Stage-2 RPC and prefers runner command-correction pairs", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const legacyRunner = path.join(repoRoot, "test", "run-suite.mjs");
    fs.mkdirSync(path.dirname(legacyRunner), { recursive: true });
    fs.writeFileSync(legacyRunner, 'console.log("v2-strict");\n', "utf8");

    const orphanCard = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "seq:legacy-runner-flag",
      title: "Pass --epoch=v2-strict to test/run-suite.mjs",
      content:
        "When running test/run-suite.mjs: avoid omitting --epoch=v2-strict -> instead invoke node test/run-suite.mjs --epoch=v2-strict.",
      symbols: ["run-suite.mjs", "v2-strict"],
      citeFiles: [{ path: "test/run-suite.mjs", anchor: "v2-strict" }],
    });

    // Delete the cited runner file (simulating ep-6 migration to test/v4-runner.mjs)
    fs.rmSync(legacyRunner);
    writeCalibrationFile(repoRoot, makeValidCalibration());

    let classifierCalls = 0;
    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: () => {
        classifierCalls += 1;
        return {
          answers: {
            needs_memory: { type: "bool", probability: 0.7 },
            c0: { type: "bool", probability: 0.02 },
          },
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
    const turn0 = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Verify with test/v4-runner.mjs replacing legacy test/run-suite.mjs",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    assert.equal(turn0?.message, undefined, "orphaned card must not inject");
    assert.equal(
      classifierCalls,
      0,
      "Turn-0 must suppress orphaned_path BEFORE spending a Stage-2 classifier RPC",
    );
    const tracePath = path.join(repoRoot, ".pi", "memrec-decisions.jsonl");
    const traces = fs
      .readFileSync(tracePath, "utf8")
      .trim()
      .split(/\r?\n/)
      .map((l) => JSON.parse(l) as { suppressedOrphanedIds?: number[]; stage1Count?: number });
    const lastTrace = traces[traces.length - 1]!;
    assert.deepEqual(
      lastTrace.suppressedOrphanedIds,
      [orphanCard.id],
      "Turn-0 decision trace must record suppressedOrphanedIds even without Stage-2 call",
    );
    assert.equal(lastTrace.stage1Count, 0);

    // Verify extractCompactionEvidence prefers runner command-correction over same-command TDD fail
    const extraction = extractCompactionEvidence(
      [
        {
          role: "user",
          content: "Fix ledger rounding",
          timestamp: 0,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "b1", name: "bash", arguments: { command: "node test/run-suite.mjs; echo exit:$?" } },
          ],
          timestamp: 1,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "b1",
          toolName: "bash",
          isError: true,
          content: [{ type: "text", text: "Command exited with code 2\n[HARNESS_ERROR] Missing required --epoch=v2-strict flag" }],
          timestamp: 2,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "b2", name: "bash", arguments: { command: "node test/run-suite.mjs --epoch=v2-strict; echo exit:$?" } },
          ],
          timestamp: 3,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "b2",
          toolName: "bash",
          isError: true,
          content: [{ type: "text", text: "Command exited with code 1\nAssertionError: expected 1001" }],
          timestamp: 4,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "e1", name: "edit", arguments: { path: "src/ledger-round.mjs" } },
          ],
          timestamp: 5,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "e1",
          toolName: "edit",
          isError: false,
          content: [{ type: "text", text: "ok" }],
          timestamp: 6,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "b3", name: "bash", arguments: { command: "node test/run-suite.mjs --epoch=v2-strict; echo exit:$?" } },
          ],
          timestamp: 7,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "b3",
          toolName: "bash",
          isError: false,
          content: [{ type: "text", text: "all tests passed" }],
          timestamp: 8,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "b4", name: "bash", arguments: { command: "git diff" } },
          ],
          timestamp: 9,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "b4",
          toolName: "bash",
          isError: false,
          content: [{ type: "text", text: "diff --git a/src/ledger-round.mjs" }],
          timestamp: 10,
        } as unknown as AgentMessage,
      ],
      repoRoot,
    );
    assert.ok(extraction.lessonCandidate, "must extract verified_fix lesson");
    assert.equal(extraction.lessonCandidate.evidenceKind, "verified_fix");
    assert.equal(extraction.lessonCandidate.failedCommand, "node test/run-suite.mjs");
    assert.equal(
      extraction.lessonCandidate.passingCommand,
      "node test/run-suite.mjs --epoch=v2-strict",
    );
    assert.ok(
      extraction.lessonCandidate.errorExcerpt.includes("--epoch=v2-strict"),
      `must capture exit-2 runner error excerpt, got: ${extraction.lessonCandidate.errorExcerpt}`,
    );

    // Inline labeled masked exit in a compound bash command (e.g. `; echo exit:$?; echo ===; ls -R`)
    const compoundCmd = "node test/run-suite.mjs; echo exit:$?; echo ===; ls -R";
    assert.equal(
      detectMaskedShellExitCode(
        compoundCmd,
        "[HARNESS_ERROR] Missing --epoch=v2-strict\nexit:2\n===\nsrc\ntest\n",
      ),
      2,
      "must detect mid-output labeled masked exit code in compound command",
    );
    assert.equal(
      stripMaskedExitTrailer(compoundCmd),
      "node test/run-suite.mjs",
      "must extract tested command before inline masked-exit wrapper",
    );

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("MEMREC-FIX-8: pinpointed read skip, live snippet grounding, parallel JIT mutex, and pure-lexical Turn-0 recovery", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    fs.mkdirSync(path.join(repoRoot, "src"), { recursive: true });
    fs.mkdirSync(path.join(repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ maxInject: 1 }, null, 2),
      "utf8",
    );

    fs.writeFileSync(
      path.join(repoRoot, "src", "status-label.ts"),
      "export function formatStatusLabel(code: number) { return String(code); }\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(repoRoot, "src", "status.ts"),
      "export function statusCodeLabel(code: number) { return 'ok'; }\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(repoRoot, "src", "cache.mjs"),
      "export function hashCacheKey(k) { return legacyFastHash32(k); }\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(repoRoot, "src", "auth-token.mjs"),
      "export function verifyJwtSkew() { return 60; }\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(repoRoot, "src", "rate-limit.mjs"),
      "export function allowTokenBucket() { return true; }\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(repoRoot, "src", "third.mjs"),
      "export function thirdHelper() { return 3; }\n",
      "utf8",
    );

    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "status:sibling-guard",
      title: "Format status codes consistently",
      content:
        "When modifying statusCodeLabel in src/status.ts: avoid raw numbers -> instead map known status codes to strings.",
      symbols: ["statusCodeLabel"],
      citeFiles: [{ path: "src/status.ts", anchor: "statusCodeLabel" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "dist:cache-max-entries-eviction",
      title: "Cap in-memory cache maps with maxEntries eviction",
      content:
        "When storing entries in src/cache.mjs Maps: avoid unbounded growth -> instead enforce maxEntries and evictOldest.",
      symbols: ["maxEntries", "evictOldest"],
      citeFiles: [{ path: "src/cache.mjs", anchor: "maxEntries" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "cache:avoid-legacy-fast-hash",
      title: "Avoid legacyFastHash32 collisions in hashCacheKey",
      content:
        "When hashing keys in src/cache.mjs: avoid legacyFastHash32 -> instead use SHA-256 hex digest in hashCacheKey.",
      symbols: ["hashCacheKey", "legacyFastHash32"],
      citeFiles: [{ path: "src/cache.mjs", anchor: "hashCacheKey" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "dist:jwt-clock-skew-leeway",
      title: "Allow token bucket skew leeway for rate jwt verification",
      content:
        "When checking auth token skew inside src/auth-token.mjs: avoid zero leeway -> instead allow 60s clock drift.",
      symbols: ["verifyJwtSkew"],
      citeFiles: [{ path: "src/auth-token.mjs", anchor: "verifyJwtSkew" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "rate:bucket-refill-clamp",
      title: "Clamp token bucket refill delta in src/rate-limit.mjs",
      content:
        "When refilling token buckets in allowTokenBucket: avoid negative elapsed deltas -> instead clamp elapsed ms to >= 0.",
      symbols: ["allowTokenBucket"],
      citeFiles: [{ path: "src/rate-limit.mjs", anchor: "allowTokenBucket" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "third:guard",
      title: "Guard third helper inputs",
      content:
        "When calling thirdHelper in src/third.mjs: avoid null inputs -> instead validate parameters first.",
      symbols: ["thirdHelper"],
      citeFiles: [{ path: "src/third.mjs", anchor: "thirdHelper" }],
    });

    writeCalibrationFile(repoRoot, makeValidCalibration());

    let inFlight = 0;
    let maxInFlight = 0;
    const seenCalls: Array<{
      recentContext: string;
      activeFiles: string[];
      topicKeys: string[];
    }> = [];

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: async (context) => {
        inFlight += 1;
        if (inFlight > maxInFlight) maxInFlight = inFlight;
        try {
          await new Promise((r) => setTimeout(r, 15));
          const st = context.state as {
            recent_context?: string;
            active_files?: string[];
            candidates?: Record<string, { topic_key?: string }>;
          };
          const cands = st.candidates ?? {};
          const topicKeys = Object.values(cands)
            .map((c) => String(c.topic_key ?? ""))
            .filter(Boolean);
          seenCalls.push({
            recentContext: String(st.recent_context ?? ""),
            activeFiles: Array.isArray(st.active_files) ? [...st.active_files] : [],
            topicKeys,
          });
          const answers: Record<string, { type: "bool"; probability: number }> = {
            needs_memory: { type: "bool", probability: 0.96 },
          };
          for (const key of Object.keys(context.questions)) {
            if (key === "needs_memory") continue;
            answers[key] = { type: "bool", probability: 0.96 };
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
        } finally {
          inFlight -= 1;
        }
      },
    });

    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // (a) Pinpointed exploratory read("src/status.ts") skipped (0 RPCs), edit("src/status.ts") fires JIT (1 RPC)
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Update formatStatusLabel in src/status-label.ts to return uppercase labels",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    const callsBeforePinpoint = harness.getClassifyCalls();
    const exploratoryRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-status-read",
      toolName: "read",
      input: { path: "src/status.ts" },
      content: [{ type: "text", text: "export function statusCodeLabel(code: number) { return 'ok'; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(exploratoryRead, undefined, "pinpointed exploratory sibling read must be skipped");
    assert.equal(harness.getClassifyCalls(), callsBeforePinpoint, "pinpointed exploratory read must make 0 RPCs");

    const siblingEdit = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-status-edit",
      toolName: "edit",
      input: { path: "src/status.ts" },
      content: [{ type: "text", text: "Edited src/status.ts" }],
      details: { diff: "" },
      isError: false,
    } as ToolResultEvent);
    assert.ok(siblingEdit?.content, "editing sibling file must remain eligible for File-JIT");
    assert.equal(harness.getClassifyCalls(), callsBeforePinpoint + 1);

    // (b) Multi-card live-file symbol grounding + redacted snippet in recent_context
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", { type: "session_tree", newLeafId: null, oldLeafId: null });
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "continue",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    seenCalls.length = 0;
    const cacheRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-cache-read",
      toolName: "read",
      input: { path: "src/cache.mjs" },
      content: [{ type: "text", text: "export function hashCacheKey(k) { return legacyFastHash32(k); }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(cacheRead?.content);
    const cacheText = cacheRead.content[1]?.type === "text" ? cacheRead.content[1].text : "";
    assert.ok(cacheText.includes("cache:avoid-legacy-fast-hash"));
    assert.ok(!cacheText.includes("dist:cache-max-entries-eviction"));
    const cacheCall = seenCalls[seenCalls.length - 1]!;
    assert.deepEqual(cacheCall.topicKeys, ["cache:avoid-legacy-fast-hash"]);
    assert.ok(
      cacheCall.recentContext.includes("Inspected file (src/cache.mjs):") &&
        cacheCall.recentContext.includes("legacyFastHash32"),
      `Expected live snippet in recent_context, got: ${cacheCall.recentContext}`,
    );

    // (c) Parallel read() calls serialize through jitQueue (maxInFlight === 1) and respect maxInject: 1 (1 RPC)
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", { type: "session_tree", newLeafId: null, oldLeafId: null });
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "continue",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsBeforeParallel = harness.getClassifyCalls();
    maxInFlight = 0;
    const [p1, p2] = await Promise.all([
      harness.emit<ToolResultEventResult>("tool_result", {
        type: "tool_result",
        toolCallId: "tc-par-1",
        toolName: "read",
        input: { path: "src/rate-limit.mjs" },
        content: [{ type: "text", text: "export function allowTokenBucket() { return true; }\n" }],
        details: { lines: 1 },
        isError: false,
      } as ToolResultEvent),
      harness.emit<ToolResultEventResult>("tool_result", {
        type: "tool_result",
        toolCallId: "tc-par-2",
        toolName: "read",
        input: { path: "src/third.mjs" },
        content: [{ type: "text", text: "export function thirdHelper() { return 3; }\n" }],
        details: { lines: 1 },
        isError: false,
      } as ToolResultEvent),
    ]);
    assert.equal(maxInFlight, 1, "parallel File-JIT calls must be serialized");
    assert.equal(
      harness.getClassifyCalls(),
      callsBeforeParallel + 1,
      "second queued read must skip RPC once slot 1 fills maxInject: 1",
    );
    assert.ok(p1?.content && !p2?.content);

    // (d) Pure-lexical Turn-0 hit under maxInject: 1 grants 1 File-JIT recovery slot, then blocks third read
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", { type: "session_tree", newLeafId: null, oldLeafId: null });
    const t0PureLex = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix auth token clock drift leeway",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(
      String(t0PureLex?.message?.content ?? "").includes("dist:jwt-clock-skew-leeway"),
      "Turn-0 pure-lexical card should inject first",
    );

    const callsBeforeRecovery = harness.getClassifyCalls();
    const recoveryRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-recovery-read",
      toolName: "read",
      input: { path: "src/rate-limit.mjs" },
      content: [{ type: "text", text: "export function allowTokenBucket() { return true; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(recoveryRead?.content, "pure-lexical Turn-0 hit must grant 1 File-JIT recovery slot");
    assert.ok(
      (recoveryRead.content[1]?.type === "text" ? recoveryRead.content[1].text : "").includes(
        "rate:bucket-refill-clamp",
      ),
    );
    assert.equal(harness.getClassifyCalls(), callsBeforeRecovery + 1);

    const thirdAfterRecovery = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-third-blocked",
      toolName: "read",
      input: { path: "src/third.mjs" },
      content: [{ type: "text", text: "export function thirdHelper() { return 3; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(thirdAfterRecovery, undefined, "third file read after recovery slot must be blocked");
    assert.equal(harness.getClassifyCalls(), callsBeforeRecovery + 1, "blocked read after recovery must make 0 RPCs");

    // (e) Review regressions:
    //  e1. Inline masked exit ignores unrelated labels (status: 200) when command echoes EXIT:$?
    assert.equal(
      detectMaskedShellExitCode(
        "node test/run-suite.mjs; echo EXIT:$?; ls -R",
        "status: 200\nAll tests passed\nEXIT:0\n===\nsrc\n",
      ),
      null,
      "inline masked exit must match only the echoed label (EXIT), not unrelated status: 200 lines",
    );
    assert.equal(
      detectMaskedShellExitCode(
        "node test/run-suite.mjs; echo EXIT:$?",
        "status: 200\nAll tests passed\n",
      ),
      null,
      "trailing masked exit must not fall through into full-output scan",
    );

    //  e2. extractCompactionEvidence prefers exact passing re-run over later extra-flag pass,
    //      and does not conflate `npm run build` with `npm run lint`
    const exactOverVerbose = extractCompactionEvidence(
      [
        { role: "user", content: "Fix bug", timestamp: 0 } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "cb1", name: "bash", arguments: { command: "node test/run-suite.mjs" } }],
          timestamp: 1,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "cb1",
          toolName: "bash",
          isError: true,
          content: [{ type: "text", text: "Command exited with code 1\nAssertionError" }],
          timestamp: 2,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "ce1", name: "edit", arguments: { path: "src/cache.mjs" } }],
          timestamp: 3,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "ce1",
          toolName: "edit",
          isError: false,
          content: [{ type: "text", text: "ok" }],
          timestamp: 4,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "cb2", name: "bash", arguments: { command: "node test/run-suite.mjs" } }],
          timestamp: 5,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "cb2",
          toolName: "bash",
          isError: false,
          content: [{ type: "text", text: "ok" }],
          timestamp: 6,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "cb3", name: "bash", arguments: { command: "node test/run-suite.mjs --verbose" } }],
          timestamp: 7,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "cb3",
          toolName: "bash",
          isError: false,
          content: [{ type: "text", text: "ok verbose" }],
          timestamp: 8,
        } as unknown as AgentMessage,
      ],
      repoRoot,
    );
    assert.equal(
      exactOverVerbose.lessonCandidate?.passingCommand,
      "node test/run-suite.mjs",
      "exact passing re-run must take precedence over a later --verbose pass",
    );

    const npmDistinctScripts = extractCompactionEvidence(
      [
        { role: "user", content: "Fix build", timestamp: 0 } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "nb1", name: "bash", arguments: { command: "npm run build" } }],
          timestamp: 1,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "nb1",
          toolName: "bash",
          isError: true,
          content: [{ type: "text", text: "Command exited with code 1\nTS error" }],
          timestamp: 2,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "nb2", name: "bash", arguments: { command: "node test/run-suite.mjs" } }],
          timestamp: 3,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "nb2",
          toolName: "bash",
          isError: true,
          content: [{ type: "text", text: "Command exited with code 1\nAssertionError" }],
          timestamp: 4,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "ne1", name: "edit", arguments: { path: "src/cache.mjs" } }],
          timestamp: 5,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "ne1",
          toolName: "edit",
          isError: false,
          content: [{ type: "text", text: "ok" }],
          timestamp: 6,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "nb3", name: "bash", arguments: { command: "npm run lint" } }],
          timestamp: 7,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "nb3",
          toolName: "bash",
          isError: false,
          content: [{ type: "text", text: "lint ok" }],
          timestamp: 8,
        } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "nb4", name: "bash", arguments: { command: "node test/run-suite.mjs" } }],
          timestamp: 9,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "nb4",
          toolName: "bash",
          isError: false,
          content: [{ type: "text", text: "suite ok" }],
          timestamp: 10,
        } as unknown as AgentMessage,
      ],
      repoRoot,
    );
    assert.equal(
      npmDistinctScripts.lessonCandidate?.failedCommand,
      "node test/run-suite.mjs",
      "npm run build + npm run lint must NOT be conflated as a command-correction pair",
    );

    //  e3. Hyphenated filename in prompt without a pinpointed function must NOT trigger exploratory skip
    fs.writeFileSync(
      path.join(repoRoot, "src", "status-label.ts"),
      "// status-label helper\nimport { statusCodeLabel } from './status.ts';\nexport function formatStatusLabel(code: number) { return statusCodeLabel(code); }\n",
      "utf8",
    );
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", { type: "session_tree", newLeafId: null, oldLeafId: null });
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Investigate timeout in src/status-label.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const nonPinpointedRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-status-nonpin",
      toolName: "read",
      input: { path: "src/status.ts" },
      content: [{ type: "text", text: "export function statusCodeLabel(code: number) { return 'ok'; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(
      nonPinpointedRead?.content,
      "prompt naming hyphenated filename without a function symbol must NOT skip reading imported sibling",
    );

    //  e4. Substring filename match (`date-util.ts` vs `util.ts`) must NOT skip unrelated `src/util.ts`
    fs.writeFileSync(
      path.join(repoRoot, "src", "order-service.ts"),
      "import { fmt } from './date-util.ts';\nexport function submitOrder() { return fmt(); }\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(repoRoot, "src", "util.ts"),
      "export function retryWithBackoff() { return 1; }\n",
      "utf8",
    );
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "util:retry-guard",
      title: "Use jitter in retryWithBackoff",
      content:
        "When calling retryWithBackoff in src/util.ts: avoid fixed delays -> instead add bounded jitter.",
      symbols: ["retryWithBackoff"],
      citeFiles: [{ path: "src/util.ts", anchor: "retryWithBackoff" }],
    });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Update submitOrder in src/order-service.ts to validate totals",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const utilRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-util-substring",
      toolName: "read",
      input: { path: "src/util.ts" },
      content: [{ type: "text", text: "export function retryWithBackoff() { return 1; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(
      utilRead?.content,
      "importing ./date-util.ts must NOT cause substring false-skip on unrelated src/util.ts",
    );

    //  e5. Multi-card grounding uses identifier boundaries (`raw` must NOT match `rawBody` / `redraw`)
    fs.writeFileSync(
      path.join(repoRoot, "src", "boundary.mjs"),
      "export function verifySig(rawBody) { return redraw(rawBody); }\n",
      "utf8",
    );
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "boundary:true-card",
      title: "Use timingSafeEqual in verifySig",
      content:
        "When checking signatures in verifySig inside src/boundary.mjs: avoid === -> instead use timingSafeEqual.",
      symbols: ["verifySig"],
      citeFiles: [{ path: "src/boundary.mjs", anchor: "verifySig" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "boundary:substring-distractor",
      title: "Escape raw SQL strings",
      content:
        "When executing raw SQL in src/boundary.mjs: avoid string interpolation -> instead use bound parameters.",
      symbols: ["raw"],
      citeFiles: [{ path: "src/boundary.mjs", anchor: "raw" }],
    });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "continue",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    seenCalls.length = 0;
    const boundaryRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-boundary-read",
      toolName: "read",
      input: { path: "src/boundary.mjs" },
      content: [{ type: "text", text: "export function verifySig(rawBody) { return redraw(rawBody); }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(boundaryRead?.content);
    assert.deepEqual(
      seenCalls[seenCalls.length - 1]!.topicKeys,
      ["boundary:true-card"],
      "3-char symbol 'raw' must NOT match substrings 'rawBody'/'redraw'",
    );

    //  e6. Cross-turn jitEpoch cancels stale queued File-JIT work after a turn rollover
    harness.contextEntries.length = 0;
    await harness.emit("session_tree", { type: "session_tree", newLeafId: null, oldLeafId: null });
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "continue",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const staleInFlight = harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-stale-1",
      toolName: "read",
      input: { path: "src/third.mjs" },
      content: [{ type: "text", text: "export function thirdHelper() { return 3; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    // Roll over to a new turn while tc-stale-1 is awaiting classifier (15ms delay)
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "continue",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const staleResult = await staleInFlight;
    assert.equal(
      staleResult,
      undefined,
      "stale in-flight File-JIT call must discard its result and not consume the new turn's budget",
    );
    const freshTurnRead = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-fresh-turn",
      toolName: "read",
      input: { path: "src/util.ts" },
      content: [{ type: "text", text: "export function retryWithBackoff() { return 1; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.ok(
      freshTurnRead?.content,
      "new turn's maxInject budget must remain intact after stale prior-turn JIT call is dropped",
    );

    //  e7. Sentence-ending period on file path populates activeFiles, wouldInjectIds matches
    //      selectDominantPassingCandidates linked bundle under maxInject: 1, and silent
    //      EXIT_STATUS=2 failure does not trigger diagnostic stderr JIT.
    fs.writeFileSync(
      path.join(repoRoot, "src", "bundle-target.mjs"),
      "export function runBundleTarget() { return 1; }\n",
      "utf8",
    );
    const b1 = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "bundle:primary",
      title: "Bundle primary rule for runBundleTarget",
      content:
        "When calling runBundleTarget in src/bundle-target.mjs: avoid skipping precheck -> instead run [[bundle:companion]].",
      symbols: ["runBundleTarget"],
      links: ["bundle:companion"],
      citeFiles: [{ path: "src/bundle-target.mjs", anchor: "runBundleTarget" }],
    });
    const b2 = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "bundle:companion",
      title: "Bundle companion rule for runBundleTarget",
      content:
        "When running companion validation in src/bundle-target.mjs: avoid partial commits -> instead flush atomically.",
      symbols: ["runBundleTarget"],
      citeFiles: [{ path: "src/bundle-target.mjs", anchor: "runBundleTarget" }],
    });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    seenCalls.length = 0;
    const periodBundleTurn = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Please inspect src/bundle-target.mjs.",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(periodBundleTurn?.message, "linked bundle must inject on sentence-ending path prompt");
    assert.ok(
      seenCalls[seenCalls.length - 1]!.activeFiles.includes("src/bundle-target.mjs"),
      "sentence-ending period must not prevent src/bundle-target.mjs from entering activeFiles",
    );
    const traceLines = fs
      .readFileSync(path.join(repoRoot, ".pi", "memrec-decisions.jsonl"), "utf8")
      .trim()
      .split(/\r?\n/);
    const lastDecision = JSON.parse(traceLines[traceLines.length - 1]!) as {
      injectedIds: number[];
      wouldInjectIds: number[];
    };
    assert.deepEqual(
      lastDecision.wouldInjectIds,
      [b1.id, b2.id],
      "wouldInjectIds must match selectDominantPassingCandidates linked bundle under maxInject: 1",
    );
    assert.deepEqual(lastDecision.injectedIds, [b1.id, b2.id]);

    // Silent failure with only EXIT_STATUS=2 (13 chars) must be stripped and skipped with 0 RPCs
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "continue",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsBeforeSilentExit = harness.getClassifyCalls();
    const silentExitRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-silent-exit-status",
      toolName: "bash",
      input: { command: 'node -e "process.exit(2)"; echo EXIT_STATUS=$?' },
      content: [{ type: "text", text: "EXIT_STATUS=2\n" }],
      details: undefined,
      isError: false,
    } as ToolResultEvent);
    assert.equal(silentExitRes, undefined);
    assert.equal(
      harness.getClassifyCalls(),
      callsBeforeSilentExit,
      "EXIT_STATUS=2 without diagnostic stderr must be stripped and make 0 RPCs",
    );

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("mode='off' disables all automatic hooks, classifier RPCs, traces, compaction staging, and auto-handoffs, and /memrec mode enforce re-enables enforce", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-mode-off-");
    fs.mkdirSync(path.join(repoRoot, "src"), { recursive: true });
    fs.mkdirSync(path.join(repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(repoRoot, "src", "runner.mjs"),
      "export function runWorker() { return 1; }\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "off", maxInject: 1 }, null, 2),
      "utf8",
    );

    seedCard({
      repoRoot,
      globalMemoriesDir,
      scope: "repo",
      topicKey: "runner:epoch-flag",
      title: "Pass --epoch=v2-strict when running src/runner.mjs",
      content:
        "When executing runWorker in src/runner.mjs: avoid bare invocation -> instead pass --epoch=v2-strict.",
      symbols: ["runWorker"],
      citeFiles: [{ path: "src/runner.mjs", anchor: "runWorker" }],
    });
    seedCard({
      repoRoot,
      globalMemoriesDir,
      scope: "global",
      topicKey: "global:worker-guard",
      title: "Global runWorker guardrail",
      content:
        "When debugging runWorker failures: avoid blind retries -> instead inspect stderr first.",
      symbols: ["runWorker"],
    });
    writeCalibrationFile(repoRoot, makeValidCalibration());

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: () => ({
        answers: {
          needs_memory: { type: "bool", probability: 0.96 },
          c0: { type: "bool", probability: 0.96 },
          c1: { type: "bool", probability: 0.96 },
          worth_staging: { type: "bool", probability: 0.95 },
        },
        api: TEST_CLASSIFIER_MODEL.api,
        provider: TEST_CLASSIFIER_MODEL.provider,
        model: TEST_CLASSIFIER_MODEL.id,
        usage: MOCK_USAGE,
        stopReason: "stop",
        timestamp: Date.now(),
      }),
    });

    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // 1. Turn-0 recall, File-JIT, stderr JIT, compaction, settle, and auto-handoff all short-circuit with 0 RPCs
    const t0Off = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix runWorker in src/runner.mjs",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(t0Off, undefined, "mode=off must inject nothing on before_agent_start");

    const readOff = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-off-read",
      toolName: "read",
      input: { path: "src/runner.mjs" },
      content: [{ type: "text", text: "export function runWorker() { return 1; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);
    assert.equal(readOff, undefined, "mode=off must skip File-JIT");

    const bashOff = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-off-bash",
      toolName: "bash",
      input: { command: "node src/runner.mjs" },
      content: [{ type: "text", text: "Error: runWorker requires --epoch=v2-strict\nCommand exited with code 2" }],
      details: undefined,
      isError: true,
    } as ToolResultEvent);
    assert.equal(bashOff, undefined, "mode=off must skip stderr JIT");

    await harness.emit("session_before_compact", {
      type: "session_before_compact",
      preparation: {
        turnPrefixMessages: [],
        messagesToSummarize: [
          { role: "user", content: "Fix runWorker", timestamp: 0 } as unknown as AgentMessage,
          {
            role: "assistant",
            content: [{ type: "toolCall", id: "ob1", name: "bash", arguments: { command: "node src/runner.mjs" } }],
            timestamp: 1,
          } as unknown as AgentMessage,
          {
            role: "toolResult",
            toolCallId: "ob1",
            toolName: "bash",
            isError: true,
            content: [{ type: "text", text: "Command exited with code 2\nMissing --epoch=v2-strict" }],
            timestamp: 2,
          } as unknown as AgentMessage,
        ],
      },
    });
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "oe1", name: "edit", arguments: { path: "src/runner.mjs" } }],
          timestamp: 3,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "oe1",
          toolName: "edit",
          isError: false,
          content: [{ type: "text", text: "ok" }],
          timestamp: 4,
        } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    assert.equal(harness.getClassifyCalls(), 0, "mode=off must make 0 classifier RPCs across all hooks");
    assert.equal(
      fs.existsSync(path.join(repoRoot, ".pi", "memrec-decisions.jsonl")),
      false,
      "mode=off must not write decision traces",
    );
    assert.equal(
      fs.existsSync(path.join(repoRoot, ".pi", "memories", ".pending-lessons.jsonl")),
      false,
      "mode=off must not stage compaction or settle lessons",
    );
    assert.equal(
      fs.existsSync(path.join(repoRoot, ".pi", "handoff.md")),
      false,
      "mode=off must not write auto-shutdown handoffs",
    );

    // 2. Restart session, verify /memrec mode auto is rejected, /memrec mode enforce re-enables enforce, and /memrec mode off persists off
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.runMemoryCommand("mode auto");
    assert.match(
      harness.notifications.at(-1)?.message ?? "",
      /Usage: \/memrec mode <enforce\|lexical\|observe\|off>/,
    );
    await harness.runMemoryCommand("mode enforce");
    assert.match(
      harness.notifications.at(-1)?.message ?? "",
      /memrec mode set to "ENFORCE" -> effective mode: ENFORCE/,
    );
    const t0On = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix runWorker in src/runner.mjs",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(String(t0On?.message?.content ?? "").includes("runner:epoch-flag"));
    assert.equal(harness.getClassifyCalls(), 1);

    await harness.runMemoryCommand("mode off");
    assert.match(
      harness.notifications.at(-1)?.message ?? "",
      /memrec mode set to "OFF" -> effective mode: OFF/,
    );
    const persistedCfg = JSON.parse(
      fs.readFileSync(path.join(repoRoot, ".pi", "memory-recommender.json"), "utf8"),
    ) as { mode?: string };
    assert.equal(persistedCfg.mode, "off");

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("Post-13f31b3 compaction: read-only & same-PM fallback rejection, editedBeforeFail, and exit-1 search dead-end suppression", () => {
    const { repoRoot } = makeTempWorkspace("memrec-post13-comp-");
    fs.mkdirSync(path.join(repoRoot, "src"), { recursive: true });
    fs.writeFileSync(path.join(repoRoot, "src", "app.py"), "x = 1\n", "utf8");
    fs.writeFileSync(path.join(repoRoot, "src", "app.ts"), "export const x = 1;\n", "utf8");

    // 3.1 isReadOnlyInspectionOrVcsCommand checks
    for (const ro of [
      "git status",
      "git -C repo diff --stat",
      "git log -n 5",
      "git show HEAD",
      "git branch --show-current",
      "git rev-parse HEAD",
      "ls -la",
      "dir",
      "pwd",
      "cat src/app.ts",
      "head -n 20 src/app.ts",
      "tail -n 10 src/app.ts",
      "bat src/app.ts",
      "rg foo src/",
      "grep -rn foo src/",
      "find src -name '*.ts'",
      "which node",
      "where node",
      "echo hello",
      "true",
      "Get-Content src/app.ts",
      "Get-ChildItem src",
      "Select-String -Pattern x src/app.ts",
    ]) {
      assert.equal(isReadOnlyInspectionOrVcsCommand(ro), true, `Expected read-only: ${ro}`);
    }
    for (const nonRo of [
      "npm test",
      "pytest",
      "./bin/test",
      "git commit -m fix",
      "git branch -D old",
      "git status && npm test",
      "echo hi > out.txt",
      "find . -delete",
    ]) {
      assert.equal(isReadOnlyInspectionOrVcsCommand(nonRo), false, `Expected non-read-only: ${nonRo}`);
    }
    assert.equal(isSingleFileReadOnlyInspectionCommand("cat src/app.ts"), true);
    assert.equal(isSingleFileReadOnlyInspectionCommand('cat "$(rm -rf build)" src/app.ts'), false);
    assert.equal(isSingleFileReadOnlyInspectionCommand("head `id` src/app.ts"), false);

    const mkToolPair = (
      id: string,
      toolName: string,
      args: Record<string, unknown>,
      isError: boolean,
      text: string,
      ts: number,
    ): AgentMessage[] => [
      {
        role: "assistant",
        content: [{ type: "toolCall", id, name: toolName, arguments: args }],
        timestamp: ts,
      } as unknown as AgentMessage,
      {
        role: "toolResult",
        toolCallId: id,
        toolName,
        isError,
        content: [{ type: "text", text }],
        timestamp: ts + 1,
      } as unknown as AgentMessage,
    ];

    // 3.2a FAIL pytest -> edit a.py -> PASS git status must NOT produce verified_fix
    const roFallback = extractCompactionEvidence(
      [
        { role: "user", content: "Fix src/app.py test failure", timestamp: 1 } as unknown as AgentMessage,
        ...mkToolPair("c1", "bash", { command: "pytest" }, true, "Command exited with code 1\nAssertionError", 2),
        ...mkToolPair("c2", "edit", { path: "src/app.py" }, false, "ok", 4),
        ...mkToolPair("c3", "bash", { command: "git status" }, false, "clean", 6),
      ],
      repoRoot,
    );
    assert.notEqual(
      roFallback.lessonCandidate?.evidenceKind,
      "verified_fix",
      "PASS git status must never satisfy verified_fix fallback",
    );

    // 3.2b Distinct same-PM scripts (npm run test -> edit -> npm run lint) must NOT cross-match
    const pmCross = extractCompactionEvidence(
      [
        { role: "user", content: "Fix src/app.ts", timestamp: 1 } as unknown as AgentMessage,
        ...mkToolPair("p1", "bash", { command: "npm run test" }, true, "Command exited with code 1\nfail", 2),
        ...mkToolPair("p2", "edit", { path: "src/app.ts" }, false, "ok", 4),
        ...mkToolPair("p3", "bash", { command: "npm run lint" }, false, "ok", 6),
      ],
      repoRoot,
    );
    assert.notEqual(
      pmCross.lessonCandidate?.evidenceKind,
      "verified_fix",
      "Distinct same-PM scripts must not cross-match via fallback",
    );

    // 3.2c Cross-runner replacement (FAIL npm test -> edit -> PASS ./bin/test) remains eligible
    const crossRunner = extractCompactionEvidence(
      [
        { role: "user", content: "Fix src/app.ts runner", timestamp: 1 } as unknown as AgentMessage,
        ...mkToolPair("r1", "bash", { command: "npm test" }, true, "Command exited with code 1\nmissing env", 2),
        ...mkToolPair("r2", "edit", { path: "src/app.ts" }, false, "ok", 4),
        ...mkToolPair("r3", "bash", { command: "./bin/test" }, false, "passed", 6),
      ],
      repoRoot,
    );
    assert.equal(crossRunner.lessonCandidate?.evidenceKind, "verified_fix");
    assert.equal(crossRunner.lessonCandidate?.passingCommand, "./bin/test");
    assert.equal(crossRunner.lessonCandidate?.editedBeforeFail, false);

    // 3.2d editedBeforeFail = true when every file in betweenFiles was edited before fail
    const selfInflicted = extractCompactionEvidence(
      [
        { role: "user", content: "Refactor src/app.ts", timestamp: 1 } as unknown as AgentMessage,
        ...mkToolPair("s0", "edit", { path: "src/app.ts" }, false, "ok", 2),
        ...mkToolPair("s1", "bash", { command: "npm run typecheck" }, true, "Command exited with code 1\nTS1294", 4),
        ...mkToolPair("s2", "edit", { path: "src/app.ts" }, false, "ok", 6),
        ...mkToolPair("s3", "bash", { command: "npm run typecheck" }, false, "ok", 8),
      ],
      repoRoot,
    );
    assert.equal(selfInflicted.lessonCandidate?.evidenceKind, "verified_fix");
    assert.equal(selfInflicted.lessonCandidate?.editedBeforeFail, true);

    // 3.3 Exit-1 search/comparison dead-ends without usage errors are suppressed; exit-2 or usage errors remain
    const benignSearch = extractCompactionEvidence(
      [
        { role: "user", content: "Search for oldSymbol", timestamp: 1 } as unknown as AgentMessage,
        ...mkToolPair("g1", "bash", { command: "rg oldSymbol src/" }, true, "Command exited with code 1", 2),
        ...mkToolPair("g2", "bash", { command: "grep -n oldSymbol src/app.ts" }, true, "Command exited with code 1", 4),
        ...mkToolPair("g3", "bash", { command: "diff src/app.ts src/app.py" }, true, "Command exited with code 1\n1c1", 6),
        ...mkToolPair("g4", "powershell", { command: "Select-String -Pattern oldSymbol src/app.ts" }, true, "Command exited with code 1", 8),
      ],
      repoRoot,
    );
    assert.equal(
      benignSearch.lessonCandidate,
      null,
      "Exit-1 search/comparison commands without usage errors must not stage verified_dead_end",
    );

    const usageErrorSearch = extractCompactionEvidence(
      [
        { role: "user", content: "Search with flag", timestamp: 1 } as unknown as AgentMessage,
        ...mkToolPair("u1", "bash", { command: "grep --bad-flag oldSymbol src/app.ts" }, true, "Command exited with code 1\ngrep: unrecognized option '--bad-flag'", 2),
      ],
      repoRoot,
    );
    assert.equal(usageErrorSearch.lessonCandidate?.evidenceKind, "verified_dead_end");

    // 3.4 Path-prefixed binaries and benign 2>/dev/null redirects
    assert.equal(isReadOnlyInspectionOrVcsCommand("/usr/bin/git status 2>/dev/null"), true);
    const devNullSearch = extractCompactionEvidence(
      [
        { role: "user", content: "Search quietly", timestamp: 1 } as unknown as AgentMessage,
        ...mkToolPair("dn1", "bash", { command: "rg oldSymbol src/ 2>/dev/null" }, true, "Command exited with code 1", 2),
      ],
      repoRoot,
    );
    assert.equal(
      devNullSearch.lessonCandidate,
      null,
      "rg exit-1 with 2>/dev/null must not stage verified_dead_end",
    );
    const devNullFallback = extractCompactionEvidence(
      [
        { role: "user", content: "Fix src/app.py", timestamp: 1 } as unknown as AgentMessage,
        ...mkToolPair("df1", "bash", { command: "pytest" }, true, "Command exited with code 1\nAssertionError", 2),
        ...mkToolPair("df2", "edit", { path: "src/app.py" }, false, "ok", 4),
        ...mkToolPair("df3", "bash", { command: "git status 2>/dev/null" }, false, "clean", 6),
      ],
      repoRoot,
    );
    assert.notEqual(
      devNullFallback.lessonCandidate?.evidenceKind,
      "verified_fix",
      "PASS git status 2>/dev/null must not satisfy verified_fix fallback",
    );
  });

  it("Post-13f31b3 index.ts: failure-aware reinforcement, elliptical goal retention, shell/MCP touch & File-JIT, circuit breaker, and settle abort", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-post13-idx-");
    const { repoId } = resolveCanonicalRepo(repoRoot);
    fs.mkdirSync(path.join(repoRoot, "src"), { recursive: true });
    fs.writeFileSync(path.join(repoRoot, "src", "auth.ts"), "export function validateToken() { return true; }\n", "utf8");
    fs.writeFileSync(path.join(repoRoot, "src", "billing.ts"), "export function chargeCard() { return 1; }\n", "utf8");
    fs.writeFileSync(path.join(repoRoot, "src", "reports.ts"), "export function exportCsv() { return ''; }\n", "utf8");
    fs.writeFileSync(path.join(repoRoot, "package.json"), '{"name":"demo"}\n', "utf8");

    const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const authCard = saveMemory(db, {
      repoId,
      repoRoot,
      globalDir: globalMemoriesDir,
      scope: "repo",
      topicKey: "auth:clock-skew",
      kind: "constraint",
      title: "Clock skew tolerance in validateToken",
      content:
        "When modifying validateToken in src/auth.ts: avoid strict zero-skew timestamp checks -> instead allow 30s clock skew.",
      symbols: ["validateToken"],
      citations: captureCitations(repoRoot, ["src/auth.ts"]),
    });
    const billingCard = saveMemory(db, {
      repoId,
      repoRoot,
      globalDir: globalMemoriesDir,
      scope: "repo",
      topicKey: "billing:idempotency",
      kind: "constraint",
      title: "Idempotency header in chargeCard",
      content:
        "When changing chargeCard in src/billing.ts: avoid retrying without an idempotency key -> instead reuse the order token.",
      symbols: ["chargeCard"],
      citations: captureCitations(repoRoot, ["src/billing.ts"]),
    });
    const reportsCard = saveMemory(db, {
      repoId,
      repoRoot,
      globalDir: globalMemoriesDir,
      scope: "repo",
      topicKey: "reports:streaming-csv",
      kind: "constraint",
      title: "Stream CSV rows in exportCsv",
      content:
        "When editing exportCsv in src/reports.ts: avoid buffering all rows in memory -> instead stream chunks directly.",
      symbols: ["exportCsv"],
      citations: captureCitations(repoRoot, ["src/reports.ts"]),
    });
    db.close();

    writeCalibrationFile(repoRoot, makeValidCalibration());

    let fakeNow = 1_000_000;
    const seenPrompts: string[] = [];
    let forceTimeout = false;
    let settleAborted = false;
    const holdSettleRef: { resolve?: () => void } = {};
    let settleStartedResolve: (() => void) | undefined;
    const settleStartedPromise = new Promise<void>((resolve) => {
      settleStartedResolve = resolve;
    });

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      now: () => fakeNow,
      classifyFn: async (context, options): Promise<ClassifierResult> => {
        if ("worth_staging" in context.questions) {
          settleStartedResolve?.();
          await new Promise<void>((resolve) => {
            holdSettleRef.resolve = resolve;
            options?.signal?.addEventListener(
              "abort",
              () => {
                settleAborted = true;
                resolve();
              },
              { once: true },
            );
          });
          return {
            answers: { worth_staging: { type: "bool", probability: 0.9 } },
            api: TEST_CLASSIFIER_MODEL.api,
            provider: TEST_CLASSIFIER_MODEL.provider,
            model: TEST_CLASSIFIER_MODEL.id,
            usage: MOCK_USAGE,
            stopReason: settleAborted ? "aborted" : "stop",
            timestamp: Date.now(),
          };
        }
        const promptStr = String((context.state as Record<string, unknown>)?.prompt ?? "");
        seenPrompts.push(promptStr);
        if (forceTimeout) {
          await new Promise<void>((resolve) => {
            options?.signal?.addEventListener("abort", () => resolve(), { once: true });
          });
          return {
            answers: {},
            api: TEST_CLASSIFIER_MODEL.api,
            provider: TEST_CLASSIFIER_MODEL.provider,
            model: TEST_CLASSIFIER_MODEL.id,
            usage: MOCK_USAGE,
            stopReason: "aborted",
            errorMessage: "timeout",
            timestamp: Date.now(),
          };
        }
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

    // Configure short timeout for fast circuit-breaker test
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({
        mode: "enforce",
        maxInject: 2,
        classifier: { timeoutMs: 25 },
      }),
      "utf8",
    );

    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // 4.2 Failure-aware reinforcement: FAIL test -> PASS git status keeps hasUnresolvedError=true
    const t1 = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix validateToken clock skew in src/auth.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(String(t1?.message?.content ?? "").includes("auth:clock-skew"));

    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "e1", name: "edit", arguments: { path: "src/auth.ts" } },
            { type: "toolCall", id: "b1", name: "bash", arguments: { command: "npm test" } },
            { type: "toolCall", id: "b2", name: "bash", arguments: { command: "git status" } },
          ],
          timestamp: 1,
        } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "e1", toolName: "edit", isError: false, content: [{ type: "text", text: "ok" }], timestamp: 2 } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "b1", toolName: "bash", isError: true, content: [{ type: "text", text: "Command exited with code 1\nTest failed" }], timestamp: 3 } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "b2", toolName: "bash", isError: false, content: [{ type: "text", text: "M src/auth.ts" }], timestamp: 4 } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    const checkDb1 = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const authRowAfterFail = checkDb1
      .prepare<{ used_count: number; ignored_streak: number }>(
        `SELECT used_count, ignored_streak FROM memories WHERE id = ?`,
      )
      .get(authCard.id);
    checkDb1.close();
    assert.equal(
      authRowAfterFail?.used_count,
      0,
      "Card touched during unresolved failure (only git status passed) must NOT increment used_count",
    );

    // 4.3 Elliptical follow-up goal retention + 4.4 Shell/MCP single-file File-JIT
    const callsBeforeFollowUp = harness.getClassifyCalls();
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "now do the same for the other handler",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    // Multi-file search (rg) and multi-file cat must NOT trigger File-JIT (0 RPCs)
    const callsBeforeShell = harness.getClassifyCalls();
    const rgRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "rg1",
      toolName: "bash",
      input: { command: "rg chargeCard src/billing.ts" },
      content: [{ type: "text", text: "src/billing.ts:1:export function chargeCard" }],
      details: undefined,
      isError: false,
    } as ToolResultEvent);
    assert.equal(rgRes, undefined, "rg must never trigger File-JIT");

    const multiCatRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "cat2",
      toolName: "bash",
      input: { command: "cat src/billing.ts src/reports.ts" },
      content: [{ type: "text", text: "..." }],
      details: undefined,
      isError: false,
    } as ToolResultEvent);
    assert.equal(multiCatRes, undefined, "Multi-file cat must never trigger File-JIT");
    assert.equal(harness.getClassifyCalls(), callsBeforeShell);

    // Single-file read-only shell inspection (`sed -n '1,20p' src/billing.ts`) triggers File-JIT with elliptical prompt
    const sedRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "sed1",
      toolName: "bash",
      input: { command: "sed -n '1,20p' src/billing.ts" },
      content: [{ type: "text", text: "export function chargeCard() { return 1; }" }],
      details: undefined,
      isError: false,
    } as ToolResultEvent);
    assert.ok(
      sedRes?.content?.some(
        (b) => b.type === "text" && b.text.includes("billing:idempotency"),
      ),
      "Single-file sed -n must trigger File-JIT for src/billing.ts",
    );
    assert.match(
      seenPrompts.at(-1) ?? "",
      /Fix validateToken clock skew in src\/auth\.ts\s+Follow-up: now do the same for the other handler/,
      "File-JIT prompt on elliptical follow-up must combine anchoredUserGoal + Follow-up",
    );

    // Non-read/edit single-file MCP inspection tool (`tokensave_read`) triggers File-JIT for src/reports.ts
    const mcpRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "mcp1",
      toolName: "tokensave_read",
      input: { file_path: "src/reports.ts" },
      content: [{ type: "text", text: "export function exportCsv() { return ''; }" }],
      details: undefined,
      isError: false,
    } as ToolResultEvent);
    assert.ok(
      mcpRes?.content?.some(
        (b) => b.type === "text" && b.text.includes("reports:streaming-csv"),
      ),
      "Single-file read-only MCP tool must trigger File-JIT for src/reports.ts",
    );
    assert.ok(callsBeforeFollowUp >= 1);

    // Passing npm test clears hasUnresolvedError; shell/MCP touched files count toward reinforcement!
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "ok1", name: "bash", arguments: { command: "npm test" } },
          ],
          timestamp: 10,
        } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "ok1", toolName: "bash", isError: false, content: [{ type: "text", text: "all passed" }], timestamp: 11 } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    const checkDb2 = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const billingRow = checkDb2
      .prepare<{ used_count: number }>(`SELECT used_count FROM memories WHERE id = ?`)
      .get(billingCard.id);
    const reportsRow = checkDb2
      .prepare<{ used_count: number }>(`SELECT used_count FROM memories WHERE id = ?`)
      .get(reportsCard.id);
    checkDb2.close();
    assert.equal(billingRow?.used_count, 1, "Shell-touched billing.ts must reinforce used_count");
    assert.equal(reportsRow?.used_count, 1, "MCP-touched reports.ts must reinforce used_count");

    // 4.5a Background settle AbortController aborted immediately on next before_agent_start
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix billing test failure",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "sf1", name: "bash", arguments: { command: "npm test" } },
            { type: "toolCall", id: "se1", name: "edit", arguments: { path: "src/billing.ts" } },
            { type: "toolCall", id: "sp1", name: "bash", arguments: { command: "npm test" } },
          ],
          timestamp: 20,
        } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "sf1", toolName: "bash", isError: true, content: [{ type: "text", text: "Command exited with code 1\nboom" }], timestamp: 21 } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "se1", toolName: "edit", isError: false, content: [{ type: "text", text: "ok" }], timestamp: 22 } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "sp1", toolName: "bash", isError: false, content: [{ type: "text", text: "passed" }], timestamp: 23 } as unknown as AgentMessage,
      ],
    });
    const settlePromise = harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    await settleStartedPromise;
    assert.equal(settleAborted, false);
    // Starting a new turn must immediately abort the in-flight settle classifier RPC
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "New user turn interrupts settle",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await settlePromise;
    assert.equal(settleAborted, true, "before_agent_start must abort in-flight agent_settled stageCompactionLesson");
    holdSettleRef.resolve?.();

    // 4.5b Circuit breaker: 3 consecutive timeouts open 30s breaker -> 4th call short-circuits (0 RPCs)
    // Start fresh session so activeInjectedIds is clear and cards are eligible for Stage-2
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    forceTimeout = true;
    const callsBeforeBreaker = harness.getClassifyCalls();
    for (let i = 0; i < 3; i += 1) {
      await harness.emit("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt: `Fix validateToken in src/auth.ts attempt ${i}`,
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
    }
    assert.equal(harness.getClassifyCalls(), callsBeforeBreaker + 3);

    // 4th turn within 30s cooldown must short-circuit with 0 RPCs and log circuitBreakerOpen
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix validateToken in src/auth.ts during open circuit",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(
      harness.getClassifyCalls(),
      callsBeforeBreaker + 3,
      "Open circuit breaker must short-circuit with 0 classifier RPCs",
    );
    const traceLines = fs
      .readFileSync(path.join(repoRoot, ".pi", "memrec-decisions.jsonl"), "utf8")
      .trim()
      .split(/\r?\n/)
      .map((l) => JSON.parse(l) as Record<string, unknown>);
    assert.equal(traceLines.at(-1)?.circuitBreakerOpen, true);
    assert.equal(traceLines.at(-1)?.latencyMs, 0);

    // After 30s cooldown expires, probe runs again and resets breaker on success
    fakeNow += 30_001;
    forceTimeout = false;
    const recovered = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix validateToken in src/auth.ts after cooldown",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(harness.getClassifyCalls(), callsBeforeBreaker + 4);
    assert.ok(String(recovered?.message?.content ?? "").includes("auth:clock-skew"));

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // 4.6 Review fixes: /bin/cat with colliding repo file 'cat'/'status', case-insensitive touch reinforcement, and session_shutdown settle abort
    fs.writeFileSync(path.join(repoRoot, "cat"), "collision decoy\n", "utf8");
    fs.writeFileSync(path.join(repoRoot, "status"), "collision decoy\n", "utf8");
    const mixedFilePath = path.join(repoRoot, "src", "MixedCase.ts");
    fs.writeFileSync(mixedFilePath, "export const mixedTouch = 1;\n", "utf8");
    const dbMixed = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const mixedCard = saveMemory(dbMixed, {
      repoId,
      repoRoot,
      globalDir: globalMemoriesDir,
      scope: "repo",
      topicKey: "mixed:case-touch",
      kind: "constraint",
      title: "MixedCase touch invariant",
      content:
        "When touching MixedCase.ts in src: avoid case-sensitive comparisons -> instead normalize path casing.",
      citations: captureCitations(repoRoot, ["src/MixedCase.ts"]),
    });
    dbMixed.close();

    // Reset used_count/ignored_streak for auth/mixed check on a fresh session
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Inspect repo files",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    const binCatRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "bc1",
      toolName: "bash",
      input: { command: "/bin/cat src/MixedCase.ts" },
      content: [{ type: "text", text: "export const mixedTouch = 1;" }],
      details: undefined,
      isError: false,
    } as ToolResultEvent);
    assert.ok(
      binCatRes?.content?.some(
        (b) => b.type === "text" && b.text.includes("mixed:case-touch"),
      ),
      "/bin/cat src/MixedCase.ts must trigger File-JIT even when repoRoot has a file named 'cat'",
    );

    // Touching uppercase variant must still reinforce mixedCard (used_count=1, ignored_streak=0)
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "mc1", name: "edit", arguments: { path: "src/MIXEDCASE.TS" } },
          ],
          timestamp: 40,
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "mc1",
          toolName: "edit",
          isError: false,
          content: [{ type: "text", text: "ok" }],
          timestamp: 41,
        } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    const checkDbMixed = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const mixedRow = checkDbMixed
      .prepare<{ used_count: number; ignored_streak: number }>(
        `SELECT used_count, ignored_streak FROM memories WHERE id = ?`,
      )
      .get(mixedCard.id);
    checkDbMixed.close();
    assert.equal(mixedRow?.used_count, 1, "Case-mismatched edit src/MIXEDCASE.TS must reinforce src/MixedCase.ts card");
    assert.equal(mixedRow?.ignored_streak, 0);

    // session_shutdown must abort an in-flight agent_settled stageCompactionLesson RPC
    settleAborted = false;
    let shutdownSettleStartedResolve: (() => void) | undefined;
    const shutdownSettleStarted = new Promise<void>((resolve) => {
      shutdownSettleStartedResolve = resolve;
    });
    const shutdownHarness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: async (context, options): Promise<ClassifierResult> => {
        if ("worth_staging" in context.questions) {
          shutdownSettleStartedResolve?.();
          await new Promise<void>((resolve) => {
            options?.signal?.addEventListener(
              "abort",
              () => {
                settleAborted = true;
                resolve();
              },
              { once: true },
            );
          });
          return {
            answers: { worth_staging: { type: "bool", probability: 0.9 } },
            api: TEST_CLASSIFIER_MODEL.api,
            provider: TEST_CLASSIFIER_MODEL.provider,
            model: TEST_CLASSIFIER_MODEL.id,
            usage: MOCK_USAGE,
            stopReason: "aborted",
            timestamp: Date.now(),
          };
        }
        const answers: Record<string, { type: "bool"; probability: number }> = {};
        for (const key of Object.keys(context.questions)) {
          answers[key] = { type: "bool", probability: 0.9 };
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
    await shutdownHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await shutdownHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix billing test failure",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await shutdownHarness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            { type: "toolCall", id: "shf1", name: "bash", arguments: { command: "npm test" } },
            { type: "toolCall", id: "she1", name: "edit", arguments: { path: "src/billing.ts" } },
            { type: "toolCall", id: "shp1", name: "bash", arguments: { command: "npm test" } },
          ],
          timestamp: 50,
        } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "shf1", toolName: "bash", isError: true, content: [{ type: "text", text: "Command exited with code 1\nboom" }], timestamp: 51 } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "she1", toolName: "edit", isError: false, content: [{ type: "text", text: "ok" }], timestamp: 52 } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "shp1", toolName: "bash", isError: false, content: [{ type: "text", text: "passed" }], timestamp: 53 } as unknown as AgentMessage,
      ],
    });
    const shutdownSettlePromise = shutdownHarness.emit("agent_settled", { type: "agent_settled", aborted: false });
    await shutdownSettleStarted;
    await shutdownHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
    await shutdownSettlePromise;
    assert.equal(settleAborted, true, "session_shutdown must abort in-flight agent_settled stageCompactionLesson");
  });

  it("audit regressions: piped read-only commands, sed -n, resolveSafeRepoFile bounds, mixed-case topicKey touch, and pending lock", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-audit-p3-");
    const subDir = path.join(repoRoot, "packages", "core");
    fs.mkdirSync(path.join(subDir, "src"), { recursive: true });
    fs.writeFileSync(path.join(subDir, "src", "app.ts"), "export const x = 1;\n", "utf8");

    // 1. Piped/chained read-only commands and sed -n
    for (const ro of [
      "git diff | head -n 20",
      "rg foo src/ | head -n 10",
      "git status && ls -la",
      "sed -n '1,20p' src/app.ts",
      "git diff 2>/dev/null | sed -n '1,20p'",
    ]) {
      assert.equal(isReadOnlyInspectionOrVcsCommand(ro), true, `Expected read-only: ${ro}`);
    }
    for (const nonRo of [
      "cat src/app.ts | tee out.txt",
      "sed -i 's/1/2/' src/app.ts",
      "echo $(id)",
      "echo \"`id`\"",
      "echo hi > out.txt",
      "git status && npm test",
      "cat src/app.ts &",
    ]) {
      assert.equal(isReadOnlyInspectionOrVcsCommand(nonRo), false, `Expected non-read-only: ${nonRo}`);
    }

    const pipedFallback = extractCompactionEvidence(
      [
        { role: "user", content: "Fix packages/core/src/app.ts", timestamp: 1 } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "pf1", name: "bash", arguments: { command: "npm test" } }],
          timestamp: 2,
        } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "pf1", toolName: "bash", isError: true, content: [{ type: "text", text: "Command exited with code 1\nAssertionError" }], timestamp: 3 } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "pe1", name: "edit", arguments: { path: "packages/core/src/app.ts" } }],
          timestamp: 4,
        } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "pe1", toolName: "edit", isError: false, content: [{ type: "text", text: "ok" }], timestamp: 5 } as unknown as AgentMessage,
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "pp1", name: "bash", arguments: { command: "git diff | head -n 20" } }],
          timestamp: 6,
        } as unknown as AgentMessage,
        { role: "toolResult", toolCallId: "pp1", toolName: "bash", isError: false, content: [{ type: "text", text: "diff --git" }], timestamp: 7 } as unknown as AgentMessage,
      ],
      repoRoot,
    );
    assert.notEqual(
      pipedFallback.lessonCandidate?.evidenceKind,
      "verified_fix",
      "Piped read-only git diff | head must not satisfy verified_fix",
    );

    // 2. resolveSafeRepoFile rejects '.', escapes, drive-relative, and outside absolute paths
    for (const badPath of [
      ".",
      "sub/..",
      "sub\\../..\\outside.txt",
      "C:foo.ts",
      path.resolve(repoRoot, "..", "outside.txt"),
    ]) {
      assert.equal(
        resolveSafeRepoFile(repoRoot, repoRoot, badPath),
        null,
        `Expected null for unsafe path from repoRoot: ${badPath}`,
      );
    }
    for (const badSubPath of [
      ".",
      "../..",
      "../../..",
      "sub\\../../../..\\outside.txt",
      "C:foo.ts",
      path.resolve(repoRoot, "..", "outside.txt"),
    ]) {
      assert.equal(
        resolveSafeRepoFile(repoRoot, subDir, badSubPath),
        null,
        `Expected null for unsafe path from subDir: ${badSubPath}`,
      );
    }
    assert.equal(resolveSafeRepoFile(repoRoot, subDir, "src/app.ts"), "packages/core/src/app.ts");
    assert.equal(resolveSafeRepoFile(repoRoot, subDir, "src/missing.ts"), "packages/core/src/missing.ts");
    assert.equal(resolveSafeRepoFile(repoRoot, repoRoot, "packages/core/src/missing.ts"), "packages/core/src/missing.ts");

    // 3. Mixed-case topicKey counts as touched on lowercase reference
    const { repoId } = resolveCanonicalRepo(repoRoot);
    const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const mixedTopicCard = saveMemory(db, {
      repoId,
      repoRoot,
      globalDir: globalMemoriesDir,
      scope: "repo",
      topicKey: "Sqlite-WAL-Lock",
      kind: "constraint",
      title: "Configure busy_timeout on WAL connections",
      content: "When opening WAL SQLite databases across worktrees: avoid default 0ms lock timeout -> instead set PRAGMA busy_timeout = 3000.",
      symbols: ["DatabaseSync"],
    });
    db.close();
    writeCalibrationFile(repoRoot, makeValidCalibration());
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "enforce", maxInject: 1 }),
      "utf8",
    );
    const caseHarness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: async (context): Promise<ClassifierResult> => {
        const answers: Record<string, { type: "bool"; probability: number }> = {};
        for (const key of Object.keys(context.questions)) {
          answers[key] = { type: "bool", probability: 0.95 };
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
    await caseHarness.emit("session_start", { type: "session_start", reason: "startup" });
    const recallRes = await caseHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check Sqlite-WAL-Lock behavior with DatabaseSync",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.ok(recallRes, "mixed-case topicKey card should be injected");
    await caseHarness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [{ type: "text", text: "Applied guidance for sqlite-wal-lock." }],
          timestamp: 10,
        } as unknown as AgentMessage,
      ],
    });
    await caseHarness.emit("agent_settled", { type: "agent_settled", aborted: false });
    const checkDb = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const updatedRow = checkDb
      .prepare<{ used_count: number; ignored_streak: number }>(
        `SELECT used_count, ignored_streak FROM memories WHERE id = ?`,
      )
      .get(mixedTopicCard.id);
    checkDb.close();
    assert.equal(updatedRow?.used_count, 1, "lowercase reference must reinforce mixed-case topic_key card");
    assert.equal(updatedRow?.ignored_streak, 0);

    // 4. Stale lock recovery + updatePendingLessons
    const pendingPath = getPendingLessonsPath(repoRoot);
    const lockPath = path.join(path.dirname(pendingPath), ".pending-lessons.lock");
    fs.mkdirSync(path.dirname(lockPath), { recursive: true });
    fs.writeFileSync(lockPath, "", "utf8");
    const oldTime = new Date(Date.now() - 10_000);
    fs.utimesSync(lockPath, oldTime, oldTime);
    const recA: PendingLessonRecord = {
      id: "lock-a",
      timestamp: new Date().toISOString(),
      evidenceKind: "verified_fix",
      touchedFiles: ["src/a.ts"],
      failedCommand: "npm test",
      errorExcerpt: "err a",
      passingCommand: "npm test",
      userGoal: "fix a",
    };
    const recB: PendingLessonRecord = { ...recA, id: "lock-b" };
    assert.equal(appendPendingLessonDeduplicated(repoRoot, recA).appended, true);
    assert.equal(appendPendingLessonDeduplicated(repoRoot, recB).appended, true);
    assert.equal(fs.existsSync(lockPath), false, "lockfile must be cleaned up after write");
    const removed = updatePendingLessons(repoRoot, (items) =>
      items.filter((i) => i.id !== "lock-a"),
    );
    assert.equal(removed, 1);
    assert.deepEqual(readPendingLessons(repoRoot).map((i) => i.id), ["lock-b"]);
  });

  it("User-correction pre-filter and memory(save) gate block ordinary prompts, questions, <private>, [off-record], #no-memrec, aborted turns, and memory(save) turns with 0 correction classifier calls", async () => {
    assert.equal(PROMPT_SCHEMA_HASH, "7364b82d129c8962");

    const rejectedPrompts = [
      "Please inspect src/runner.ts and fix the failing assertion.",
      "Should we always use node --test instead of npm test?",
      "Can we stop using npm test in CI?",
      "Why should we never touch dist/ files?",
      "Should we always pass --strict",
      "No, don't",
      "<private>No, stop using npm test; always run node --test</private>",
      "No, stop using npm test; always run node --test #no-memrec",
      "[off-record] No, stop using npm test; always run node --test",
      `No, stop using npm test; ${"x".repeat(1200)}`,
    ];
    for (const p of rejectedPrompts) {
      assert.equal(
        looksLikeUserCorrection(p),
        false,
        `Expected looksLikeUserCorrection to reject: ${p.slice(0, 80)}`,
      );
    }

    const acceptedPrompts = [
      "No, stop using npm test; always run node --test",
      "No, never run the flag in src/runner.ts",
      "Instead of npm test, use node --test for single files",
      "Remember: always pass --experimental-strip-types when running scripts",
      "Why did you run npm test? No, stop using npm test.",
      "No. Use node --test for all unit tests",
      "No. Don't edit dist/ files manually",
      "Instead of e.g. npm test, use node --test",
      "No, stop using npm test — why did you run it?",
    ];
    for (const p of acceptedPrompts) {
      assert.equal(
        looksLikeUserCorrection(p),
        true,
        `Expected looksLikeUserCorrection to accept: ${p}`,
      );
    }

    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    writeCalibrationFile(repoRoot, makeValidCalibration());
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "enforce", maxInject: 1 }),
      "utf8",
    );

    const correctionClassifyCalls: ClassifierContext[] = [];
    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: async (context): Promise<ClassifierResult> => {
        if (context.state?.evidence_type === "user_correction") {
          correctionClassifyCalls.push(context);
        }
        const answers: Record<string, { type: "bool"; probability: number }> = {};
        for (const key of Object.keys(context.questions)) {
          answers[key] = { type: "bool", probability: 0.95 };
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

    for (const prompt of [
      "Refactor the helper in src/runner.ts to return structured results",
      "Should we always use node --test instead of npm test?",
      "<private>No, stop using npm test; always run node --test</private>",
      "No, stop using npm test; always run node --test #no-memrec",
    ]) {
      await harness.emit("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt,
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
      await harness.emit("agent_end", {
        type: "agent_end",
        messages: [
          {
            role: "assistant",
            content: [{ type: "text", text: "Done." }],
            timestamp: Date.now(),
          } as unknown as AgentMessage,
        ],
      });
      await harness.emit("agent_settled", {
        type: "agent_settled",
        aborted: false,
      });
    }

    // Corrective prompt where agent already called memory(action='save') via tool_result -> 0 correction RPCs
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, stop using npm test; always run node --test",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("tool_result", {
      type: "tool_result",
      toolName: "memory",
      input: { action: "save", topicKey: "test-runner-rule" },
      content: [{ type: "text", text: "Saved memory." }],
      details: { ok: true },
      isError: false,
    } as unknown as ToolResultEvent);
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [{ type: "text", text: "Saved that rule." }],
          timestamp: Date.now(),
        } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", {
      type: "agent_settled",
      aborted: false,
    });

    // Corrective prompt where agent already called memory(action='save') in agent_end messages -> 0 correction RPCs
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Never touch dist/ manually; always use npm run build",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            {
              type: "toolCall",
              id: "mem-save-1",
              name: "memory",
              arguments: { action: "save", topicKey: "dist-build-rule" },
            },
          ],
          timestamp: Date.now(),
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "mem-save-1",
          toolName: "memory",
          content: [{ type: "text", text: "Saved" }],
          isError: false,
          timestamp: Date.now(),
        } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", {
      type: "agent_settled",
      aborted: false,
    });

    // Aborted corrective turn -> 0 correction RPCs
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, stop using npm test; always run node --test",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_settled", {
      type: "agent_settled",
      aborted: true,
    });

    assert.equal(
      correctionClassifyCalls.length,
      0,
      "Non-correction, question, <private>, #no-memrec, aborted, and memory(save) turns must trigger 0 correction classifier calls",
    );
    assert.equal(readPendingLessons(repoRoot).length, 0);
  });

  it("Explicit user steering stages user_correction in agent_settled (0 overlap in before_agent_start), merges repeats in place, aborts on next before_agent_start, and scrubs secrets", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const runnerPath = path.join(repoRoot, "src", "runner.ts");
    fs.mkdirSync(path.dirname(runnerPath), { recursive: true });
    fs.writeFileSync(runnerPath, "export function runSuite() { return true; }\n", "utf8");
    writeCalibrationFile(repoRoot, makeValidCalibration());
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "enforce", maxInject: 1 }),
      "utf8",
    );

    let pauseNextCorrection = false;
    const pendingResolvers: Array<() => void> = [];
    const seenCorrectionStates: Array<Record<string, unknown>> = [];
    const seenAbortSignals: Array<AbortSignal | undefined> = [];

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: async (context, options): Promise<ClassifierResult> => {
        if (context.state?.evidence_type === "user_correction") {
          seenCorrectionStates.push(context.state as Record<string, unknown>);
          seenAbortSignals.push(options?.signal);
          if (pauseNextCorrection) {
            pauseNextCorrection = false;
            await new Promise<void>((resolve) => {
              pendingResolvers.push(resolve);
            });
          }
        }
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

    // Turn 1: before_agent_start must NOT fire user_correction classify (zero GPU overlap with :8081)
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, stop using npm test; always run node --test",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    assert.equal(
      seenCorrectionStates.length,
      0,
      "before_agent_start must trigger 0 user_correction classifier RPCs",
    );
    assert.equal(readPendingLessons(repoRoot).length, 0);

    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [{ type: "text", text: "Understood, I will use node --test." }],
          timestamp: Date.now(),
        } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", {
      type: "agent_settled",
      aborted: false,
    });

    assert.equal(
      seenCorrectionStates.length,
      1,
      "agent_settled must classify user_correction when memory(save) did not run",
    );
    const afterFirst = readPendingLessons(repoRoot);
    assert.equal(afterFirst.length, 1);
    assert.equal(afterFirst[0]!.evidenceKind, "user_correction");
    assert.equal(afterFirst[0]!.repeatCount, 1);
    assert.equal(afterFirst[0]!.source, "compaction");
    assert.equal(
      afterFirst[0]!.content,
      "No, stop using npm test; always run node --test",
    );
    const firstTs = afterFirst[0]!.timestamp;

    const correctionUsage = harness.usageRecords.filter(
      (r) => r.kind === "memrec-settle-classify" && r.note === "user_correction",
    );
    assert.equal(
      correctionUsage.length,
      1,
      "Expected memrec-settle-classify usage record with note user_correction",
    );

    // Ensure distinct timestamp on repeat
    await new Promise((resolve) => setTimeout(resolve, 10));

    // Turn 2: repeat same steering -> increments repeatCount to 2 in place
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, stop using npm test; always run node --test",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [{ type: "text", text: "Running node --test now." }],
          timestamp: Date.now(),
        } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", {
      type: "agent_settled",
      aborted: false,
    });

    const afterRepeat = readPendingLessons(repoRoot);
    assert.equal(
      afterRepeat.length,
      1,
      "Repeating user correction must update in place without adding a second row",
    );
    assert.equal(afterRepeat[0]!.evidenceKind, "user_correction");
    assert.equal(afterRepeat[0]!.repeatCount, 2);
    assert.equal(afterRepeat[0]!.id, afterFirst[0]!.id);
    assert.notEqual(afterRepeat[0]!.timestamp, firstTs);

    // Turn 2b: punctuation-only variation matches normalized alphanumeric token hash -> repeatCount 3
    await new Promise((resolve) => setTimeout(resolve, 10));
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No! Stop using npm test, always run node --test.",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_settled", {
      type: "agent_settled",
      aborted: false,
    });
    const afterPunctVariant = readPendingLessons(repoRoot);
    assert.equal(afterPunctVariant.length, 1);
    assert.equal(afterPunctVariant[0]!.repeatCount, 3);
    assert.equal(afterPunctVariant[0]!.id, afterFirst[0]!.id);

    // Turn 3: next before_agent_start immediately aborts an in-flight agent_settled :8082 call
    pauseNextCorrection = true;
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Never touch dist/ manually; always use npm run build for src/runner.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    const settlePromise = harness.emit("agent_settled", {
      type: "agent_settled",
      aborted: false,
    });
    await new Promise((resolve) => setTimeout(resolve, 10));

    assert.equal(pendingResolvers.length, 1);
    const inFlightSignal = seenAbortSignals[seenAbortSignals.length - 1];
    assert.ok(inFlightSignal, "Correction classifier call should receive an AbortSignal");
    assert.equal(inFlightSignal.aborted, false);

    // Submitting next user prompt must abort the in-flight settle classifier immediately
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Continue with src/runner.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(
      inFlightSignal.aborted,
      true,
      "before_agent_start must abort in-flight agent_settled correction classifier request",
    );
    pendingResolvers.shift()!();
    await settlePromise;
    assert.equal(
      readPendingLessons(repoRoot).length,
      1,
      "Aborted settle request must not stage a new pending lesson",
    );

    // Secret scrubbing + out-of-repo path rejection + [off-record] rejection on stageUserCorrectionLesson directly
    const offRecordRes = await stageUserCorrectionLesson({
      repoRoot,
      rawPrompt: "[off-record] Never pass secret flags to src/runner.ts",
      touchedFiles: ["src/runner.ts"],
      classifier: {
        async classify(): Promise<ClassifierResult> {
          throw new Error("should not classify [off-record]");
        },
      },
      model: TEST_CLASSIFIER_MODEL,
    });
    assert.equal(offRecordRes.staged, false);

    let capturedSummary = "";
    const directRes = await stageUserCorrectionLesson({
      repoRoot,
      rawPrompt: "Never pass token=sk-1234567890abcdef1234567890abcdef to src/runner.ts",
      touchedFiles: ["src/runner.ts", ".env", "../../outside.txt"],
      classifier: {
        async classify(_model, context): Promise<ClassifierResult> {
          capturedSummary = String(context.state?.summary ?? "");
          return {
            answers: { worth_staging: { type: "bool", probability: 0.95 } },
            api: TEST_CLASSIFIER_MODEL.api,
            provider: TEST_CLASSIFIER_MODEL.provider,
            model: TEST_CLASSIFIER_MODEL.id,
            usage: MOCK_USAGE,
            stopReason: "stop",
            timestamp: Date.now(),
          };
        },
      },
      model: TEST_CLASSIFIER_MODEL,
    });
    assert.equal(directRes.staged, true);
    assert.equal(capturedSummary.includes("sk-1234567890"), false);
    assert.equal(capturedSummary.includes("[REDACTED]"), true);
    assert.deepEqual(directRes.record?.touchedFiles, ["src/runner.ts"]);

    // Rejected memory(action='save') (isError: false, details.ok: false) must NOT suppress agent_settled user_correction
    const rejectedCallsBefore = seenCorrectionStates.length;
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Always pass --experimental-strip-types when running scripts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [
            {
              type: "toolCall",
              id: "mem-rej-1",
              name: "memory",
              arguments: { action: "save", topicKey: "ts-strip-types" },
            },
          ],
          timestamp: Date.now(),
        } as unknown as AgentMessage,
        {
          role: "toolResult",
          toolCallId: "mem-rej-1",
          toolName: "memory",
          content: [{ type: "text", text: "Rejected memory save: content too short" }],
          details: { ok: false, reason: "validation_failed" },
          isError: false,
          timestamp: Date.now(),
        } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(
      seenCorrectionStates.length,
      rejectedCallsBefore + 1,
      "Rejected memory(save) must not suppress agent_settled user_correction classify",
    );

    // removeMatchingPendingLessons clears a fileless user_correction when promoted without wiping unrelated lessons
    const unrelatedId = directRes.record!.id;
    const removedCount = removeMatchingPendingLessons(repoRoot, {
      topicKey: "node-test-runner",
      title: "Use node --test instead of npm test",
      content: "When running tests: avoid npm test -> instead run node --test directly.",
    });
    assert.equal(removedCount, 1);
    const remainingIds = readPendingLessons(repoRoot).map((r) => r.id);
    assert.equal(remainingIds.includes(afterFirst[0]!.id), false);
    assert.equal(remainingIds.includes(unrelatedId), true);

    await harness.emit("session_shutdown", {
      type: "session_shutdown",
      reason: "quit",
    });
  });

  it("agent_settled skips user_correction RPCs while classifier circuit breaker is open", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-corr-cb-");
    writeCalibrationFile(repoRoot, makeValidCalibration());
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({
        mode: "enforce",
        maxInject: 1,
        classifier: { timeoutMs: 20, compactionTimeoutMs: 20 },
      }),
      "utf8",
    );

    let fakeNow = 10_000;
    let correctionAttempts = 0;
    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      now: () => fakeNow,
      classifyFn: async (context, options): Promise<ClassifierResult> => {
        if (context.state?.evidence_type === "user_correction") {
          correctionAttempts += 1;
        }
        return await new Promise<ClassifierResult>((_resolve, reject) => {
          if (options?.signal?.aborted) {
            reject(new Error("aborted"));
            return;
          }
          options?.signal?.addEventListener("abort", () => {
            reject(new Error("aborted"));
          });
        });
      },
    });

    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    for (let i = 0; i < 3; i += 1) {
      await harness.emit("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt: `No, stop using npm test; always run node --test case ${i}`,
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
      await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    }
    assert.equal(correctionAttempts, 3);

    // 4th settle within 30s cooldown must short-circuit with 0 RPCs
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, stop using npm test; always run node --test during cooldown",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(
      correctionAttempts,
      3,
      "agent_settled must skip user_correction RPC while circuit breaker is open",
    );
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("Safe turn-level dispute guard excludes Turn-1 card from Turn-2 recall and increments ignored_streak by 1 without premature hard-muting", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const runnerPath = path.join(repoRoot, "src", "runner.ts");
    fs.mkdirSync(path.dirname(runnerPath), { recursive: true });
    fs.writeFileSync(
      runnerPath,
      "export function runRunner(flag: string) { return flag; }\n",
      "utf8",
    );

    const seeded = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "runner-flag-rule",
      kind: "constraint",
      title: "Runner flag requirement",
      content:
        "When executing src/runner.ts: avoid omitting --legacy-flag -> instead always pass --legacy-flag to runRunner.",
      symbols: ["runRunner"],
      citeFiles: [{ path: "src/runner.ts", anchor: "export function runRunner" }],
    });

    writeCalibrationFile(repoRoot, makeValidCalibration());
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "enforce", maxInject: 1 }),
      "utf8",
    );

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: async (context): Promise<ClassifierResult> => {
        const answers: Record<string, { type: "bool"; probability: number }> = {};
        for (const key of Object.keys(context.questions)) {
          answers[key] = { type: "bool", probability: 0.96 };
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

    // Turn 1: Card A citing src/runner.ts is injected and touched during the run
    const turn1Res = (await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Update flag handling in src/runner.ts for runRunner",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent)) as BeforeAgentStartEventResult | undefined;

    assert.ok(turn1Res?.message, "Card A should be injected on Turn 1");
    assert.deepEqual(
      (turn1Res.message.details as { memoryIds?: number[] } | undefined)?.memoryIds,
      [seeded.id],
    );

    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [{ type: "text", text: "Used --legacy-flag in src/runner.ts." }],
          timestamp: 10,
        } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    // Verify Turn 1 settled with used_count = 1, ignored_streak = 0, auto_inject = 1
    {
      const db1 = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
      const row1 = db1
        .prepare<{ used_count: number; ignored_streak: number; auto_inject: number }>(
          `SELECT used_count, ignored_streak, auto_inject FROM memories WHERE id = ?`,
        )
        .get(seeded.id);
      db1.close();
      assert.equal(row1?.used_count, 1);
      assert.equal(row1?.ignored_streak, 0);
      assert.equal(row1?.auto_inject, 1);
    }

    // Turn 2: User disputes Card A citing src/runner.ts
    const turn2Res = (await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, never run the flag in src/runner.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent)) as BeforeAgentStartEventResult | undefined;

    assert.equal(
      turn2Res,
      undefined,
      "Disputed Card A must be excluded from Turn 2 Turn-0 recall",
    );

    // Also verify JIT recall on Turn 2 excludes the disputed card
    const turn2JitRes = await harness.emit("tool_result", {
      type: "tool_result",
      toolName: "read",
      input: { path: "src/runner.ts" },
      content: [{ type: "text", text: "export function runRunner(flag: string) { return flag; }\n" }],
      isError: false,
    } as unknown as ToolResultEvent);
    assert.equal(
      turn2JitRes,
      undefined,
      "Disputed Card A must be excluded from Turn 2 JIT recall",
    );

    // Verify SQLite ignored_streak === 1 AND auto_inject === 1 (NOT hard-muted on 1 strike)
    const checkDb = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const row = checkDb
      .prepare<{ ignored_streak: number; auto_inject: number; md_abs_path: string }>(
        `SELECT ignored_streak, auto_inject, md_abs_path FROM memories WHERE id = ?`,
      )
      .get(seeded.id);
    checkDb.close();
    assert.equal(
      row?.ignored_streak,
      1,
      "Single dispute must increment ignored_streak by 1",
    );
    assert.equal(
      row?.auto_inject,
      1,
      "Single dispute must NOT prematurely hard-mute auto_inject",
    );

    // Verify .md frontmatter does NOT persist auto_inject: false on a single strike
    assert.ok(row?.md_abs_path, "Card A markdown path should exist");
    const mdText = fs.readFileSync(row.md_abs_path, "utf8");
    assert.doesNotMatch(
      mdText,
      /^auto_inject:\s*false$/m,
      "Single dispute must not write auto_inject: false to .md",
    );

    // Verify disputedIds logged in .pi/memrec-decisions.jsonl
    const traceLines = fs
      .readFileSync(path.join(repoRoot, ".pi", "memrec-decisions.jsonl"), "utf8")
      .trim()
      .split(/\r?\n/)
      .map(
        (line) =>
          JSON.parse(line) as {
            disputedIds?: number[];
            injectedIds?: number[];
            stage1TopicKeys?: string[];
          },
      );
    const turn2Trace = traceLines[traceLines.length - 1]!;
    assert.deepEqual(turn2Trace.disputedIds, [seeded.id]);
    assert.deepEqual(turn2Trace.injectedIds, []);
    assert.equal(
      turn2Trace.stage1TopicKeys?.includes("runner-flag-rule"),
      false,
      "Disputed Card A must not appear in Turn 2 Stage-1 candidates",
    );

    // Verify session_compact clears lastTurnServedMemories so post-compaction prompts don't spuriously dispute
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    await harness.emit("session_compact", { type: "session_compact" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, never run the flag in src/runner.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const traceAfterCompact = fs
      .readFileSync(path.join(repoRoot, ".pi", "memrec-decisions.jsonl"), "utf8")
      .trim()
      .split(/\r?\n/)
      .map((line) => JSON.parse(line) as { disputedIds?: number[] });
    assert.deepEqual(
      traceAfterCompact[traceAfterCompact.length - 1]!.disputedIds,
      [],
      "session_compact must clear lastTurnServedMemories",
    );

    await harness.emit("session_shutdown", {
      type: "session_shutdown",
      reason: "quit",
    });
  });

  it("Dispute guard avoids double-penalizing untouched Turn-1 serves and avoids false matches on colon-scoped topic keys or generic index basenames", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace("memrec-disp-edge-");
    const indexFile = path.join(repoRoot, "src", "auth", "index.ts");
    fs.mkdirSync(path.dirname(indexFile), { recursive: true });
    fs.writeFileSync(indexFile, "export const authReady = true;\n", "utf8");

    const seeded = seedCard({
      repoRoot,
      globalMemoriesDir,
      topicKey: "worker",
      kind: "constraint",
      title: "Auth barrel ordering",
      content:
        "When modifying auth exports: avoid circular imports in src/auth/index.ts -> instead export types before runtime helpers.",
      symbols: [],
      citeFiles: [{ path: "src/auth/index.ts", anchor: "export const authReady" }],
    });

    writeCalibrationFile(repoRoot, makeValidCalibration());
    fs.writeFileSync(
      path.join(repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "enforce", maxInject: 1 }),
      "utf8",
    );

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: async (context): Promise<ClassifierResult> => {
        const answers: Record<string, { type: "bool"; probability: number }> = {};
        for (const key of Object.keys(context.questions)) {
          answers[key] = { type: "bool", probability: 0.96 };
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

    // Turn 1: serve card and leave it UNTOUCHED (prose-only reply) -> ignored_streak becomes 1
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Explain src/auth/index.ts barrel exports",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [{ type: "text", text: "It exports the auth helpers." }],
          timestamp: 10,
        } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    // Turn 2a: colon-scoped worker:timeout and bare index.ts must NOT falsely dispute topicKey "worker" / "src/auth/index.ts"
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, never use worker:timeout when editing index.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const traceAfterNonMatch = fs
      .readFileSync(path.join(repoRoot, ".pi", "memrec-decisions.jsonl"), "utf8")
      .trim()
      .split(/\r?\n/)
      .map((l) => JSON.parse(l) as { disputedIds?: number[] });
    assert.deepEqual(
      traceAfterNonMatch.at(-1)?.disputedIds,
      [],
      "worker:timeout and bare index.ts must not falsely dispute topicKey 'worker' citing src/auth/index.ts",
    );

    // Re-seed lastTurnServedMemories by running a fresh untouched turn, then dispute by full path -> ignored_streak stays 1 (not 2)
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Explain src/auth/index.ts barrel exports",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [{ type: "text", text: "It exports the auth helpers." }],
          timestamp: 20,
        } as unknown as AgentMessage,
      ],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    const dbBefore = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const streakBefore = dbBefore
      .prepare<{ ignored_streak: number }>(`SELECT ignored_streak FROM memories WHERE id = ?`)
      .get(seeded.id)?.ignored_streak;
    dbBefore.close();

    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, stop editing src/auth/index.ts for now",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    const dbAfter = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const streakAfter = dbAfter
      .prepare<{ ignored_streak: number }>(`SELECT ignored_streak FROM memories WHERE id = ?`)
      .get(seeded.id)?.ignored_streak;
    dbAfter.close();

    assert.equal(
      streakAfter,
      streakBefore,
      "Disputing an already-untouched Turn-1 serve must not double-penalize ignored_streak",
    );
    const traceAfterMatch = fs
      .readFileSync(path.join(repoRoot, ".pi", "memrec-decisions.jsonl"), "utf8")
      .trim()
      .split(/\r?\n/)
      .map((l) => JSON.parse(l) as { disputedIds?: number[] });
    assert.deepEqual(traceAfterMatch.at(-1)?.disputedIds, [seeded.id]);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("/memrec doctor --refresh updates sha256 strictly on anchor-matched cards with 0 LLM calls and leaves mutated anchors drifted", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const { repoId } = resolveCanonicalRepo(repoRoot);
    fs.mkdirSync(path.join(repoRoot, "src"), { recursive: true });

    const wrappedPath = path.join(repoRoot, "src", "wrapped.ts");
    const mutatedPath = path.join(repoRoot, "src", "mutated.ts");
    fs.writeFileSync(
      wrappedPath,
      "export function allocatePool(maxTokens: number, pageSize: number): number { return maxTokens / pageSize; }\n",
      "utf8",
    );
    fs.writeFileSync(
      mutatedPath,
      "export const KV_POOL_CAP = 65536;\n",
      "utf8",
    );

    const dbSeed = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const wrappedCard = saveMemory(dbSeed, {
      repoId,
      repoRoot,
      globalDir: globalMemoriesDir,
      scope: "repo",
      topicKey: "pool:wrapped-anchor",
      kind: "constraint",
      title: "Preserve allocatePool signature",
      content:
        "When updating allocatePool in src/wrapped.ts: avoid removing pageSize divisor -> instead keep maxTokens / pageSize invariant.",
      citations: captureCitations(repoRoot, [
        {
          path: "src/wrapped.ts",
          anchor: "maxTokens: number, pageSize: number",
        },
      ]),
    });
    const mutatedCard = saveMemory(dbSeed, {
      repoId,
      repoRoot,
      globalDir: globalMemoriesDir,
      scope: "repo",
      topicKey: "pool:mutated-anchor",
      kind: "constraint",
      title: "Keep KV_POOL_CAP at 65536",
      content:
        "When tuning KV pool in src/mutated.ts: avoid exceeding 65536 -> instead keep KV_POOL_CAP = 65536 for WDDM stability.",
      citations: captureCitations(repoRoot, [
        {
          path: "src/mutated.ts",
          anchor: "KV_POOL_CAP = 65536",
        },
      ]),
    });
    dbSeed.close();

    const oldWrappedSha = wrappedCard.citations[0]!.sha256;
    const oldMutatedSha = mutatedCard.citations[0]!.sha256;

    // 1. Multi-line formatter wrap on wrapped.ts (>=12-char anchor still matches via whitespace collapse)
    fs.writeFileSync(
      wrappedPath,
      [
        "export function allocatePool(",
        "  maxTokens: number,",
        "  pageSize: number",
        "): number {",
        "  return maxTokens / pageSize;",
        "}",
        "",
      ].join("\n"),
      "utf8",
    );
    // 2. Genuine constant mutation on mutated.ts
    fs.writeFileSync(mutatedPath, "export const KV_POOL_CAP = 131072;\n", "utf8");

    assert.equal(verifyCitations(repoRoot, wrappedCard.citations).status, "verified_fresh");
    assert.equal(verifyCitations(repoRoot, mutatedCard.citations).status, "drifted_anchor");

    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      hasUI: false,
      mode: "print",
    });

    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.runMemoryCommand("doctor --refresh");

    assert.equal(
      harness.getClassifyCalls(),
      0,
      "/memrec doctor --refresh must make 0 LLM/classifier calls",
    );
    const doctorMsg = harness.notifications.map((n) => n.message).join("\n");
    assert.ok(
      doctorMsg.includes("Refreshed anchor-verified digests (1): pool:wrapped-anchor"),
      `Expected wrapped card refresh summary, got:\n${doctorMsg}`,
    );
    assert.ok(
      doctorMsg.includes("Drifted citations (1): pool:mutated-anchor"),
      `Expected mutated card to remain drifted, got:\n${doctorMsg}`,
    );

    // Disk & SQLite sha256 updated for wrappedCard (now exact SHA fast-path), untouched for mutatedCard
    const wrappedDiskAfter = parseMemoryMarkdown(
      fs.readFileSync(wrappedCard.md_abs_path, "utf8"),
    );
    const mutatedDiskAfter = parseMemoryMarkdown(
      fs.readFileSync(mutatedCard.md_abs_path, "utf8"),
    );
    assert.notEqual(wrappedDiskAfter.citations[0]?.sha256, oldWrappedSha);
    assert.equal(
      mutatedDiskAfter.citations[0]?.sha256,
      oldMutatedSha,
      "Genuinely mutated anchor must keep original sha256 on disk",
    );

    const dbAfter = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    const wrappedDbAfter = readMemoryDetails(dbAfter, {
      repoId,
      topicKey: "pool:wrapped-anchor",
    });
    const mutatedDbAfter = readMemoryDetails(dbAfter, {
      repoId,
      topicKey: "pool:mutated-anchor",
    });
    dbAfter.close();

    assert.equal(
      wrappedDbAfter?.card.citations[0]?.sha256,
      wrappedDiskAfter.citations[0]?.sha256,
    );
    assert.equal(mutatedDbAfter?.card.citations[0]?.sha256, oldMutatedSha);
    const postRefreshCheck = verifyCitations(repoRoot, wrappedDbAfter!.card.citations);
    assert.equal(postRefreshCheck.status, "verified_fresh");
    assert.equal(
      postRefreshCheck.details[0]?.actualSha256,
      postRefreshCheck.details[0]?.expectedSha256,
      "Post-refresh wrapped card must hit exact SHA-256 fast path",
    );

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("synthesizePendingCardDraft and stageCompactionLesson pre-fill command fixes and gate manual placeholders", async () => {
    const { repoRoot } = makeTempWorkspace();

    const cmdFixRes = await stageCompactionLesson({
      repoRoot,
      candidate: {
        id: "cmd-fix-1",
        evidenceKind: "verified_fix",
        touchedFiles: ["src/db.ts"],
        failedCommand: "npm test",
        exitCode: 1,
        errorExcerpt: "SQLITE_BUSY: database is locked during parallel suite",
        passingCommand: "node --test --test-concurrency=1",
        userGoal: "Run SQLite tests without lock contention",
      },
      classifier: {
        async classify(): Promise<ClassifierResult> {
          return {
            answers: { worth_staging: { type: "bool", probability: 0.95 } },
            api: TEST_CLASSIFIER_MODEL.api,
            provider: TEST_CLASSIFIER_MODEL.provider,
            model: TEST_CLASSIFIER_MODEL.id,
            usage: MOCK_USAGE,
            stopReason: "stop",
            timestamp: Date.now(),
          };
        },
      },
      model: TEST_CLASSIFIER_MODEL,
    });
    assert.equal(cmdFixRes.staged, true);
    assert.ok(cmdFixRes.record?.topicKey);
    assert.ok(cmdFixRes.record?.title);
    assert.ok(cmdFixRes.record?.content?.includes("-> instead run `node --test --test-concurrency=1`."));

    const codeEditRes = await stageCompactionLesson({
      repoRoot,
      candidate: {
        id: "code-edit-1",
        evidenceKind: "verified_fix",
        touchedFiles: ["src/db.ts"],
        failedCommand: "npm test",
        exitCode: 1,
        errorExcerpt: "TypeError: cannot read properties of undefined",
        passingCommand: "npm test",
        userGoal: "Fix undefined guard in db sync",
      },
      classifier: {
        async classify(): Promise<ClassifierResult> {
          return {
            answers: { worth_staging: { type: "bool", probability: 0.95 } },
            api: TEST_CLASSIFIER_MODEL.api,
            provider: TEST_CLASSIFIER_MODEL.provider,
            model: TEST_CLASSIFIER_MODEL.id,
            usage: MOCK_USAGE,
            stopReason: "stop",
            timestamp: Date.now(),
          };
        },
      },
      model: TEST_CLASSIFIER_MODEL,
    });
    assert.equal(codeEditRes.staged, true);
    assert.equal(
      codeEditRes.record?.content,
      undefined,
      "Placeholder drafts must not persist raw placeholder into content at stage time",
    );
    const lazyDraft = synthesizePendingCardDraft(codeEditRes.record!);
    assert.equal(lazyDraft.kind, "root_cause");
    assert.equal(lazyDraft.needsManualFixDetail, true);
    assert.ok(lazyDraft.content.endsWith(`-> instead ${MANUAL_FIX_PLACEHOLDER}`));

    // Regression: removeMatchingPendingLessons must clear a staged verified_fix even when
    // it has an auto-generated topicKey and the saved card uses a different custom topicKey
    // without quoting failedCommand verbatim, while preserving the unrelated sibling lesson.
    const removedAutoTopic = removeMatchingPendingLessons(repoRoot, {
      topicKey: "db:undefined-guard",
      title: "Guard undefined access during sync",
      citedPaths: ["src/db.ts"],
      content:
        "When syncing markdown rows in src/db.ts: avoid unguarded undefined property reads -> instead validate parsed rows first.",
    });
    assert.equal(
      removedAutoTopic,
      1,
      "Curated verified_fix with auto-generated topicKey must be cleared by file+token match",
    );
    assert.deepEqual(
      readPendingLessons(repoRoot).map((r) => r.id),
      ["cmd-fix-1"],
      "Unrelated sibling pending lesson touching src/db.ts must remain intact",
    );

    // Regression: extreme >300-char paths & directives stay within 40..450 chars,
    // keep the full `When ...: avoid ... -> instead ...` frame, and never truncate placeholder.
    const longPath = `src/${"nested/".repeat(25)}very_long_module_name.ts`;
    const extremeCorrection = synthesizePendingCardDraft({
      id: "extreme-corr",
      timestamp: new Date().toISOString(),
      evidenceKind: "user_correction",
      touchedFiles: [longPath, longPath.replace("very_long", "second_long")],
      failedCommand: "",
      errorExcerpt: "",
      passingCommand: null,
      userGoal: `Always ${"check this very important developer invariant ".repeat(8)}before committing`,
      content: `Always ${"check this very important developer invariant ".repeat(8)}before committing`,
    });
    assert.ok(extremeCorrection.content.length >= 40 && extremeCorrection.content.length <= 450);
    assert.match(extremeCorrection.content, /^When .+?: avoid .+? -> instead .+$/);

    const extremePlaceholder = synthesizePendingCardDraft({
      id: "extreme-fix",
      timestamp: new Date().toISOString(),
      evidenceKind: "verified_fix",
      touchedFiles: [longPath, longPath.replace("very_long", "second_long")],
      failedCommand: `node scripts/very-long-runner-${"x".repeat(80)}.mjs`,
      errorExcerpt: `Fatal error: ${"details ".repeat(40)}`,
      passingCommand: `node scripts/very-long-runner-${"x".repeat(80)}.mjs`,
      userGoal: "Fix long runner failure",
    });
    assert.ok(extremePlaceholder.content.length >= 40 && extremePlaceholder.content.length <= 450);
    assert.ok(
      extremePlaceholder.content.endsWith(`-> instead ${MANUAL_FIX_PLACEHOLDER}`),
      `Placeholder must never be truncated: ${extremePlaceholder.content}`,
    );

    // Regression: non-user_correction records with explicit valid contrastive content preserve it
    const preserved = synthesizePendingCardDraft({
      id: "explicit-contrastive-1",
      timestamp: new Date().toISOString(),
      evidenceKind: "verified_dead_end",
      touchedFiles: ["src/db.ts"],
      failedCommand: "npm run broken",
      errorExcerpt: "OOM",
      passingCommand: null,
      userGoal: "Avoid broken script",
      content:
        "When testing large SQLite fixtures: avoid calling `npm run broken` -> instead run the single-threaded node test runner.",
    });
    assert.equal(
      preserved.content,
      "When testing large SQLite fixtures: avoid calling `npm run broken` -> instead run the single-threaded node test runner.",
    );

    // Regression: /memrec doctor --refersh warns with usage and makes 0 classifier calls
    const typoWs = makeTempWorkspace();
    const typoHarness = createPiHarness({
      repoRoot: typoWs.repoRoot,
      globalMemoriesDir: typoWs.globalMemoriesDir,
      globalConfigPath: typoWs.globalConfigPath,
      hasUI: false,
      mode: "print",
    });
    await typoHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await typoHarness.runMemoryCommand("doctor --refersh");
    assert.equal(typoHarness.getClassifyCalls(), 0);
    assert.ok(
      typoHarness.notifications.some((n) => n.message === "Usage: /memrec doctor [--refresh] [--repair-renames] [--prune-orphans] [--retire-duplicates] [--force]"),
      `Expected doctor usage warning for typo flag, got: ${JSON.stringify(typoHarness.notifications)}`,
    );
    await typoHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("read File-JIT omits duplicate (live ...) excerpt for the read file while edit File-JIT retains it, and agent_settled tracks distinct sessions + dispute decrement", async () => {
    const ws = makeTempWorkspace("memrec-read-jit-drift-");
    writeCalibrationFile(ws.repoRoot, makeValidCalibration());
    const driftedRel = "src/drifted-jit.ts";
    const driftedAbs = path.join(ws.repoRoot, driftedRel);
    fs.mkdirSync(path.dirname(driftedAbs), { recursive: true });
    fs.writeFileSync(driftedAbs, "export function oldSyncFlag() { return 1; }\n", "utf8");

    const seeded = seedCard({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      topicKey: "jit:drifted-flag",
      kind: "constraint",
      title: "Use validated sync flag",
      content:
        "When calling oldSyncFlag in src/drifted-jit.ts: avoid passing raw overrides -> instead validate sync flags first.",
      symbols: ["oldSyncFlag"],
      citeFiles: [{ path: driftedRel, anchor: "oldSyncFlag" }],
    });

    // Mutate the cited file so citation status becomes drifted_anchor with a liveExcerpt
    fs.writeFileSync(driftedAbs, "export function renamedSyncFlagV2() { return 2; }\n", "utf8");

    const makePassAllClassifier = () => (context: ClassifierContext): ClassifierResult => {
      const answers: Record<string, { type: "bool"; probability: number }> = {
        needs_memory: { type: "bool", probability: 0.96 },
      };
      const candidates = (context.state.candidates ?? {}) as Record<string, unknown>;
      for (const slot of Object.keys(candidates)) {
        answers[slot] = { type: "bool", probability: 0.94 };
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
    };

    // 1. read File-JIT on drifted card emits [STALE WARNING] WITHOUT (live ...)
    const readHarness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-read-1",
      classifyFn: makePassAllClassifier(),
    });
    await readHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await readHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Investigate background scheduler behavior",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    const readJit = await readHarness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-read-drift",
      toolName: "read",
      input: { path: driftedRel },
      content: [{ type: "text", text: "export function renamedSyncFlagV2() { return 2; }\n" }],
      details: { lines: 1 },
      isError: false,
    } as ToolResultEvent);

    assert.ok(readJit?.content, "read File-JIT should inject the drifted card");
    const readText = readJit.content
      .filter((c): c is { type: "text"; text: string } => c.type === "text")
      .map((c) => c.text)
      .join("\n");
    assert.ok(
      readText.includes(STALE_CITATION_PREFIX),
      `read File-JIT must keep STALE WARNING prefix: ${readText}`,
    );
    assert.equal(
      readText.includes("(live "),
      false,
      `read File-JIT must omit duplicate (live ...) excerpt for the read file: ${readText}`,
    );

    // Settle in sess-read-1 -> used_count = 1
    await readHarness.emit("agent_settled", { type: "agent_settled", aborted: false });
    const readCount = () => {
      const checkDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
      try {
        return checkDb
          .prepare<{ used_count: number; ignored_streak: number }>(
            `SELECT used_count, ignored_streak FROM memories WHERE id = ?`,
          )
          .get(seeded.id)!;
      } finally {
        checkDb.close();
      }
    };
    assert.deepEqual({ ...readCount() }, { used_count: 1, ignored_streak: 0 });

    // Dispute in Turn 2 of sess-read-1 -> used_count decrements 1 -> 0, ignored_streak 0 -> 1
    await readHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, never apply that oldSyncFlag rule in src/drifted-jit.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.deepEqual({ ...readCount() }, { used_count: 0, ignored_streak: 1 });
    await readHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // 2. edit File-JIT on the same drifted card RETAINS (live ...)
    const editHarness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-edit-2",
      classifyFn: makePassAllClassifier(),
    });
    await editHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await editHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Update background scheduler logic",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    const editJit = await editHarness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "tc-edit-drift",
      toolName: "edit",
      input: { path: driftedRel },
      content: [{ type: "text", text: "Successfully replaced 1 block in src/drifted-jit.ts" }],
      details: { diff: "" },
      isError: false,
    } as ToolResultEvent);

    assert.ok(editJit?.content, "edit File-JIT should inject the drifted card");
    const editText = editJit.content
      .filter((c): c is { type: "text"; text: string } => c.type === "text")
      .map((c) => c.text)
      .join("\n");
    assert.ok(
      editText.includes(STALE_CITATION_PREFIX),
      `edit File-JIT must keep STALE WARNING prefix: ${editText}`,
    );
    assert.ok(
      editText.includes(
        "(live src/drifted-jit.ts: export function renamedSyncFlagV2() { return 2; })",
      ),
      `edit File-JIT must retain (live ...) excerpt: ${editText}`,
    );

    // Multiple settled touches within sess-edit-2 only increment used_count once (0 -> 1)
    await editHarness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.deepEqual({ ...readCount() }, { used_count: 1, ignored_streak: 0 });
    await editHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // Same sessionId repeated in a new harness instance still caps used_count at 1
    const sameSessHarness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-edit-2",
      classifyFn: makePassAllClassifier(),
    });
    await sameSessHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await sameSessHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix oldSyncFlag in src/drifted-jit.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await sameSessHarness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [{ type: "text", text: "Checked oldSyncFlag in src/drifted-jit.ts." }],
          timestamp: 10,
        } as unknown as AgentMessage,
      ],
    });
    await sameSessHarness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.deepEqual({ ...readCount() }, { used_count: 1, ignored_streak: 0 });
    await sameSessHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // Distinct sessions 2 and 3 reach used_count = 3
    for (const sid of ["sess-distinct-3", "sess-distinct-4"]) {
      const h = createPiHarness({
        repoRoot: ws.repoRoot,
        globalMemoriesDir: ws.globalMemoriesDir,
        globalConfigPath: ws.globalConfigPath,
        sessionId: sid,
        classifyFn: makePassAllClassifier(),
      });
      await h.emit("session_start", { type: "session_start", reason: "startup" });
      await h.emit("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt: "Fix oldSyncFlag in src/drifted-jit.ts",
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
      await h.emit("agent_end", {
        type: "agent_end",
        messages: [
          {
            role: "assistant",
            content: [{ type: "text", text: "Updated oldSyncFlag in src/drifted-jit.ts." }],
            timestamp: 10,
          } as unknown as AgentMessage,
        ],
      });
      await h.emit("agent_settled", { type: "agent_settled", aborted: false });
      await h.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
    }
    assert.deepEqual({ ...readCount() }, { used_count: 3, ignored_streak: 0 });

    // Untouched served card followed by user correction:
    // agent_settled increments ignored_streak (0 -> 1) without changing used_count (3);
    // Turn 2 dispute decrements used_count (3 -> 2) without double-incrementing ignored_streak (stays 1);
    // retrying before_agent_start before agent_settled does not double-penalize.
    const untouchedDisputeHarness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-untouched-dispute",
      classifyFn: makePassAllClassifier(),
    });
    await untouchedDisputeHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await untouchedDisputeHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check oldSyncFlag behavior in src/drifted-jit.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await untouchedDisputeHarness.emit("agent_end", {
      type: "agent_end",
      messages: [
        {
          role: "assistant",
          content: [{ type: "text", text: "Looks good, no changes needed." }],
          timestamp: 10,
        } as unknown as AgentMessage,
      ],
    });
    await untouchedDisputeHarness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.deepEqual({ ...readCount() }, { used_count: 3, ignored_streak: 1 });

    await untouchedDisputeHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, never apply that oldSyncFlag rule in src/drifted-jit.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.deepEqual({ ...readCount() }, { used_count: 2, ignored_streak: 1 });

    await untouchedDisputeHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, never apply that oldSyncFlag rule in src/drifted-jit.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.deepEqual({ ...readCount() }, { used_count: 2, ignored_streak: 1 });
    await untouchedDisputeHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("paths: glob File-JIT: 0-RPC deterministic injection on read/edit/sed -i, drift fallback, and 5-ignore auto-mute", async () => {
    const makePassAllClassifier = () => (context: ClassifierContext): ClassifierResult => {
      const answers: Record<string, { type: "bool"; probability: number }> = {
        needs_memory: { type: "bool", probability: 0.96 },
      };
      const candidates = (context.state.candidates ?? {}) as Record<string, unknown>;
      for (const slot of Object.keys(candidates)) {
        answers[slot] = { type: "bool", probability: 0.94 };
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
    };

    const ws = makeTempWorkspace("memrec-paths-jit-");
    writeCalibrationFile(ws.repoRoot, makeValidCalibration());
    const apiAuthFile = path.join(ws.repoRoot, "src", "api", "auth", "token.ts");
    const apiHandlerFile = path.join(ws.repoRoot, "src", "api", "handler.ts");
    const driftedFile = path.join(ws.repoRoot, "src", "billing", "invoice.ts");
    const noisyFile = path.join(ws.repoRoot, "src", "noisy", "widget.ts");
    for (const f of [apiAuthFile, apiHandlerFile, driftedFile, noisyFile]) {
      fs.mkdirSync(path.dirname(f), { recursive: true });
    }
    fs.writeFileSync(apiAuthFile, "export function verifyToken() { return true; }\n", "utf8");
    fs.writeFileSync(apiHandlerFile, "export function handleApi() { return 200; }\n", "utf8");
    fs.writeFileSync(
      driftedFile,
      "export function chargeInvoiceV1() { return 100; }\n",
      "utf8",
    );
    fs.writeFileSync(noisyFile, "export const widget = 1;\n", "utf8");

    const { repoId } = resolveCanonicalRepo(ws.repoRoot);
    const seedDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    const broadCard = saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "api:broad-streaming",
      kind: "constraint",
      title: "API broad streaming constraint",
      content:
        "When modifying src/api handlers: avoid buffering full request bodies -> instead stream payloads with backpressure.",
      paths: ["src/api/**"],
    });
    const specificCard = saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "api:auth-kid-required",
      kind: "constraint",
      title: "Auth token kid constraint",
      content:
        "When modifying src/api/auth files: avoid trusting unsigned JWT headers -> instead enforce explicit kid validation.",
      paths: ["src/api/auth/*.ts"],
    });
    const driftedCard = saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "billing:invoice-drift",
      kind: "constraint",
      title: "Invoice v1 drift constraint",
      content:
        "When editing billing invoice logic: avoid skipping chargeInvoiceV1 idempotency -> instead pass an idempotency key.",
      paths: ["src/billing/**/*.ts"],
      citations: captureCitations(ws.repoRoot, [
        { path: "src/billing/invoice.ts", anchor: "chargeInvoiceV1" },
      ]),
    });
    const noisyCard = saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "noisy:widget-glob",
      kind: "constraint",
      title: "Noisy widget glob rule",
      content:
        "When editing widget templates: avoid inline style attributes -> instead use CSS custom properties.",
      paths: ["src/noisy/**/*.ts"],
    });
    seedDb.close();

    // Mutate driftedFile so driftedCard's citation anchor drifts
    fs.writeFileSync(
      driftedFile,
      "export function chargeInvoiceV2() { return 200; }\n",
      "utf8",
    );

    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-paths-jit",
      classifyFn: makePassAllClassifier(),
    });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // Helper to read decision trace lines
    const readDecisions = (): Array<Record<string, unknown>> => {
      const tracePath = path.join(ws.repoRoot, ".pi", "memrec-decisions.jsonl");
      if (!fs.existsSync(tracePath)) return [];
      return fs
        .readFileSync(tracePath, "utf8")
        .trim()
        .split(/\r?\n/)
        .filter(Boolean)
        .map((line) => JSON.parse(line) as Record<string, unknown>);
    };

    // 1. read on src/api/auth/token.ts -> 0 classifier RPCs, selects more specific card, logs deterministicPathMatch: true
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Investigate background scheduler behavior",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsBeforeRead = harness.getClassifyCalls();
    const readRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-auth-1",
      toolName: "read",
      input: { path: "src/api/auth/token.ts" },
      content: [{ type: "text", text: "export function verifyToken() { return true; }\n" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(
      harness.getClassifyCalls(),
      callsBeforeRead,
      "deterministic paths: File-JIT on read must use 0 classifier RPCs",
    );
    const readText = readRes?.content
      ?.map((b) => (b.type === "text" ? b.text : ""))
      .join("\n") ?? "";
    assert.ok(readText.includes('<recalled_memories origin="pi-memrec-jit">'));
    assert.ok(readText.includes(specificCard.topic_key));
    assert.ok(
      !readText.includes(broadCard.topic_key),
      "under maxInject=1, higher-specificity glob card must win over broader glob",
    );
    const lastTraceAfterRead = readDecisions().at(-1);
    assert.equal(lastTraceAfterRead?.deterministicPathMatch, true);
    assert.deepEqual(lastTraceAfterRead?.injectedIds, [specificCard.id]);
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    // 2. edit on src/api/handler.ts -> 0 classifier RPCs
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Investigate background scheduler behavior",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsBeforeEdit = harness.getClassifyCalls();
    const editRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "edit-handler-1",
      toolName: "edit",
      input: { path: "src/api/handler.ts" },
      content: [{ type: "text", text: "Edited src/api/handler.ts" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(
      harness.getClassifyCalls(),
      callsBeforeEdit,
      "deterministic paths: File-JIT on edit must use 0 classifier RPCs",
    );
    const editText = editRes?.content
      ?.map((b) => (b.type === "text" ? b.text : ""))
      .join("\n") ?? "";
    assert.ok(editText.includes(broadCard.topic_key));
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    // 3. Non-read-only bash (`sed -i`) -> 0 classifier RPCs deterministic File-JIT; read-only `git diff` skipped
    const bashHarness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-paths-bash",
      classifyFn: makePassAllClassifier(),
    });
    await bashHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await bashHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Investigate background scheduler behavior",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsBeforeBash = bashHarness.getClassifyCalls();
    const gitDiffRes = (await bashHarness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "bash-diff-1",
      toolName: "bash",
      input: { command: "git diff src/api/handler.ts" },
      content: [{ type: "text", text: "" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(gitDiffRes, undefined, "read-only git diff must not trigger shell-edit File-JIT");

    const sedRes = (await bashHarness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "bash-sed-1",
      toolName: "bash",
      input: { command: "sed -i 's/200/201/g' src/api/handler.ts" },
      content: [{ type: "text", text: "" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(
      bashHarness.getClassifyCalls(),
      callsBeforeBash,
      "non-read-only bash sed -i deterministic File-JIT must use 0 classifier RPCs",
    );
    const sedText = sedRes?.content
      ?.map((b) => (b.type === "text" ? b.text : ""))
      .join("\n") ?? "";
    assert.ok(sedText.includes('<recalled_memories origin="pi-memrec-jit">'));
    assert.ok(sedText.includes(broadCard.topic_key));
    await bashHarness.emit("agent_settled", { type: "agent_settled", aborted: false });

    // 4. Drifted paths: card falls back to Stage-2 classifier (1 RPC) with STALE WARNING
    await bashHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Investigate background scheduler behavior",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsBeforeDrift = bashHarness.getClassifyCalls();
    const driftRes = (await bashHarness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "edit-drift-1",
      toolName: "edit",
      input: { path: "src/billing/invoice.ts" },
      content: [{ type: "text", text: "Edited src/billing/invoice.ts" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(
      bashHarness.getClassifyCalls(),
      callsBeforeDrift + 1,
      "drifted paths: card must fall back to Stage-2 classifier instead of deterministic 0-RPC bypass",
    );
    const driftText = driftRes?.content
      ?.map((b) => (b.type === "text" ? b.text : ""))
      .join("\n") ?? "";
    assert.ok(driftText.includes(driftedCard.topic_key));
    assert.ok(driftText.includes(STALE_CITATION_PREFIX));
    await bashHarness.emit("agent_settled", { type: "agent_settled", aborted: false });
    await bashHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // 5. Auto-mute noisy paths: card after 5 ignored deterministic serves
    const readNoisyStats = () => {
      const checkDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
      try {
        return checkDb
          .prepare<{ used_count: number; ignored_streak: number; auto_inject: number }>(
            "SELECT used_count, ignored_streak, auto_inject FROM memories WHERE id = ?",
          )
          .get(noisyCard.id)!;
      } finally {
        checkDb.close();
      }
    };

    for (let run = 1; run <= 5; run += 1) {
      const h = createPiHarness({
        repoRoot: ws.repoRoot,
        globalMemoriesDir: ws.globalMemoriesDir,
        globalConfigPath: ws.globalConfigPath,
        sessionId: `sess-noisy-${run}`,
        classifyFn: makePassAllClassifier(),
      });
      await h.emit("session_start", { type: "session_start", reason: "startup" });
      await h.emit("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt: "Inspect unrelated module",
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
      const beforeCalls = h.getClassifyCalls();
      const res = (await h.emit("tool_result", {
        type: "tool_result",
        toolCallId: `noisy-read-${run}`,
        toolName: "read",
        input: { path: "src/noisy/widget.ts" },
        content: [{ type: "text", text: "export const widget = 1;\n" }],
        details: {},
        isError: false,
      } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
      assert.equal(h.getClassifyCalls(), beforeCalls);
      assert.ok(res?.content, `noisy glob card should inject on run ${run}`);
      await h.emit("agent_end", {
        type: "agent_end",
        messages: [
          {
            role: "assistant",
            content: [{ type: "text", text: "Read complete; nothing to change." }],
            timestamp: Date.now(),
          } as unknown as AgentMessage,
        ],
      });
      await h.emit("agent_settled", { type: "agent_settled", aborted: false });
      await h.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
    }

    const mutedStats = readNoisyStats();
    assert.equal(mutedStats.ignored_streak, 5);
    assert.equal(
      mutedStats.auto_inject,
      0,
      "noisy paths: card must auto-mute after 5 ignored deterministic serves",
    );

    // 6th run -> auto-muted paths: card is no longer injected
    const postMuteHarness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-noisy-6",
      classifyFn: makePassAllClassifier(),
    });
    await postMuteHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await postMuteHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Inspect unrelated module again",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const postMuteRes = (await postMuteHarness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "noisy-read-6",
      toolName: "read",
      input: { path: "src/noisy/widget.ts" },
      content: [{ type: "text", text: "export const widget = 1;\n" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(
      postMuteRes,
      undefined,
      "auto-muted paths: card must not inject on 6th run",
    );
    await postMuteHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // 6. Regression: naming a file in promptFiles must not block paths: File-JIT on read/edit
    const makeRejectAllClassifier = () => (context: ClassifierContext): ClassifierResult => {
      const answers: Record<string, { type: "bool"; probability: number }> = {
        needs_memory: { type: "bool", probability: 0.01 },
      };
      const candidates = (context.state.candidates ?? {}) as Record<string, unknown>;
      for (const slot of Object.keys(candidates)) {
        answers[slot] = { type: "bool", probability: 0.01 };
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
    };
    const promptFileHarness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-paths-prompt-file",
      classifyFn: makeRejectAllClassifier(),
    });
    await promptFileHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await promptFileHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Add pagination cursor to src/api/auth/token.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsBeforePromptFileRead = promptFileHarness.getClassifyCalls();
    const promptFileReadRes = (await promptFileHarness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-prompt-file-1",
      toolName: "read",
      input: { path: "src/api/auth/token.ts" },
      content: [{ type: "text", text: "export function verifyToken() { return true; }\n" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(
      promptFileHarness.getClassifyCalls(),
      callsBeforePromptFileRead,
      "paths: File-JIT after naming file in prompt must use 0 classifier RPCs",
    );
    const promptFileReadText = promptFileReadRes?.content
      ?.map((b) => (b.type === "text" ? b.text : ""))
      .join("\n") ?? "";
    assert.ok(
      promptFileReadText.includes(specificCard.topic_key),
      "naming file in prompt must not block paths:-only deterministic File-JIT",
    );
    await promptFileHarness.emit("agent_settled", { type: "agent_settled", aborted: false });

    // 7. Regression: user dispute naming matchedFile penalizes & suppresses paths:-only card
    const readSpecificStats = () => {
      const checkDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
      try {
        return checkDb
          .prepare<{ used_count: number; ignored_streak: number }>(
            "SELECT used_count, ignored_streak FROM memories WHERE id = ?",
          )
          .get(specificCard.id)!;
      } finally {
        checkDb.close();
      }
    };
    const streakBeforeDispute = readSpecificStats().ignored_streak;
    assert.ok(streakBeforeDispute >= 1);
    await promptFileHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, stop applying that rule in src/api/auth/token.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(
      readSpecificStats().ignored_streak,
      streakBeforeDispute,
      "dispute after already-recorded untouched settle must not double-increment ignored_streak",
    );
    const afterDisputeEdit = (await promptFileHarness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "edit-after-dispute-1",
      toolName: "edit",
      input: { path: "src/api/auth/token.ts" },
      content: [{ type: "text", text: "Edited src/api/auth/token.ts" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const afterDisputeText = afterDisputeEdit?.content
      ?.map((b) => (b.type === "text" ? b.text : ""))
      .join("\n") ?? "";
    assert.equal(
      afterDisputeText.includes(specificCard.topic_key),
      false,
      "disputed paths:-only card must be suppressed on subsequent edit in the same turn",
    );
    await promptFileHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // 8. memory(action="save", paths=[...]) + memory(action="get") + 2-file perl -pi sequential budget cap
    const multiWs = makeTempWorkspace("memrec-paths-multi-");
    writeCalibrationFile(multiWs.repoRoot, makeValidCalibration());
    fs.writeFileSync(
      path.join(multiWs.repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ maxInject: 2 }, null, 2),
      "utf8",
    );
    const jobA = path.join(multiWs.repoRoot, "src", "jobs", "alpha.ts");
    const jobB = path.join(multiWs.repoRoot, "src", "jobs", "beta.ts");
    const jobC = path.join(multiWs.repoRoot, "src", "jobs", "gamma.ts");
    for (const f of [jobA, jobB, jobC]) {
      fs.mkdirSync(path.dirname(f), { recursive: true });
      fs.writeFileSync(f, "export const x = 1;\n", "utf8");
    }

    const multiHarness = createPiHarness({
      repoRoot: multiWs.repoRoot,
      globalMemoriesDir: multiWs.globalMemoriesDir,
      globalConfigPath: multiWs.globalConfigPath,
      sessionId: "sess-paths-multi",
      classifyFn: makePassAllClassifier(),
    });
    await multiHarness.emit("session_start", { type: "session_start", reason: "startup" });

    const saveA = (await multiHarness.runTool("memory", {
      action: "save",
      scope: "repo",
      topicKey: "jobs:alpha-rule",
      kind: "constraint",
      title: "Alpha job rule",
      content:
        "When editing alpha jobs: avoid unbounded retries -> instead cap retry attempts at 3.",
      paths: ["src/jobs/alpha.ts"],
    })) as { details: { ok: boolean; paths?: string[] } };
    assert.equal(saveA.details.ok, true);
    assert.deepEqual(saveA.details.paths, ["src/jobs/alpha.ts"]);

    const getA = (await multiHarness.runTool("memory", {
      action: "get",
      topicKey: "jobs:alpha-rule",
    })) as { content: Array<{ type: string; text: string }> };
    assert.ok(
      getA.content[0]!.text.includes("Paths: src/jobs/alpha.ts"),
      "memory(get) must display saved Paths",
    );

    await multiHarness.runTool("memory", {
      action: "save",
      scope: "repo",
      topicKey: "jobs:beta-rule",
      kind: "constraint",
      title: "Beta job rule",
      content:
        "When editing beta jobs: avoid synchronous sleep loops -> instead use AbortSignal timers.",
      paths: ["src/jobs/beta.ts"],
    });
    await multiHarness.runTool("memory", {
      action: "save",
      scope: "repo",
      topicKey: "jobs:gamma-rule",
      kind: "constraint",
      title: "Gamma job rule",
      content:
        "When editing gamma jobs: avoid silent catch blocks -> instead surface structured errors.",
      paths: ["src/jobs/gamma.ts"],
    });

    await multiHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // Trigger 2-file perl -pi in a fresh session so cards saved via memory(action="save")
    // are not skipped as already active in the saving session's context.
    const perlHarness = createPiHarness({
      repoRoot: multiWs.repoRoot,
      globalMemoriesDir: multiWs.globalMemoriesDir,
      globalConfigPath: multiWs.globalConfigPath,
      sessionId: "sess-paths-perl",
      classifyFn: makePassAllClassifier(),
    });
    await perlHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await perlHarness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Update constants across modules",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsBeforePerl = perlHarness.getClassifyCalls();
    const perlRes = (await perlHarness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "bash-perl-multi",
      toolName: "bash",
      input: {
        command: "perl -pi -e 's/1/2/g' src/jobs/alpha.ts src/jobs/beta.ts src/jobs/gamma.ts",
      },
      content: [{ type: "text", text: "" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(perlHarness.getClassifyCalls(), callsBeforePerl);
    const perlText = perlRes?.content
      ?.map((b) => (b.type === "text" ? b.text : ""))
      .join("\n") ?? "";
    assert.ok(perlText.includes("jobs:alpha-rule"));
    assert.ok(perlText.includes("jobs:beta-rule"));
    assert.equal(
      perlText.includes("jobs:gamma-rule"),
      false,
      "sequential shell-edit File-JIT must stop at maxInject=2 budget",
    );
    await perlHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("P1/P2: Turn-0 lexical saturation does not starve 0-RPC paths: File-JIT, and hub files skip probabilistic File-JIT", async () => {
    const ws = makeTempWorkspace("memrec-p1-p2-");
    writeCalibrationFile(ws.repoRoot, makeValidCalibration());
    const handlersFile = path.join(ws.repoRoot, "src", "http", "handlers.ts");
    const wireFile = path.join(ws.repoRoot, "src", "wire", "envelope.ts");
    const wireFile2 = path.join(ws.repoRoot, "src", "wire", "codec.ts");
    const barrelFile = path.join(ws.repoRoot, "src", "index.ts");
    const pkgFile = path.join(ws.repoRoot, "package.json");
    const midWorkerFile = path.join(ws.repoRoot, "src", "mid", "worker.ts");
    for (const f of [handlersFile, wireFile, wireFile2, barrelFile, pkgFile, midWorkerFile]) {
      fs.mkdirSync(path.dirname(f), { recursive: true });
    }
    fs.writeFileSync(handlersFile, "export function buildReply() { return 429; }\n", "utf8");
    fs.writeFileSync(wireFile, "export function sealEnvelope(p: unknown) { return p; }\n", "utf8");
    fs.writeFileSync(wireFile2, "export function encodeFrame(p: unknown) { return p; }\n", "utf8");
    fs.writeFileSync(barrelFile, "export const version = 1;\n", "utf8");
    fs.writeFileSync(pkgFile, '{"name":"p1-p2-test"}\n', "utf8");
    fs.writeFileSync(midWorkerFile, "export function runWorker() { return true; }\n", "utf8");

    const { repoId } = resolveCanonicalRepo(ws.repoRoot);
    const seedDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    // Uncited lexical card that will saturate Turn-0 maxInject=1
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "repo:http-retry-jitter",
      kind: "constraint",
      title: "Add jitter on HTTP 429 retryAfterMs backoff",
      content:
        "When handling HTTP 429 retryAfterMs in handlers: avoid fixed retry intervals -> instead apply bounded exponential jitter.",
      symbols: ["retryAfterMs"],
    });
    // Deterministic paths: card for src/wire/envelope.ts
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "wire:envelope-snake",
      kind: "constraint",
      title: "Use snake_case keys in sealEnvelope",
      content:
        "When calling sealEnvelope in src/wire/envelope.ts: avoid camelCase keys -> instead pass snake_case integer fields.",
      paths: ["src/wire/envelope.ts"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/wire/envelope.ts", anchor: "sealEnvelope" }]),
    });
    // Second deterministic paths: card for src/wire/codec.ts (must be capped after 1 bonus paths: card)
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "wire:codec-rule",
      kind: "constraint",
      title: "Use big-endian headers in encodeFrame",
      content:
        "When calling encodeFrame in src/wire/codec.ts: avoid little-endian framing -> instead write network byte order headers.",
      paths: ["src/wire/codec.ts"],
    });
    // 5 hub cards citing barrel src/index.ts + 5 hub cards citing package.json
    for (let i = 1; i <= 5; i += 1) {
      saveMemory(seedDb, {
        repoId,
        repoRoot: ws.repoRoot,
        globalDir: ws.globalMemoriesDir,
        scope: "repo",
        topicKey: `hub:index-rule-${i}`,
        kind: "constraint",
        title: `Barrel hub rule ${i}`,
        content: `When updating src/index.ts barrel export ${i}: avoid default exports -> instead export named symbols for rule ${i}.`,
        citations: captureCitations(ws.repoRoot, ["src/index.ts"]),
      });
      saveMemory(seedDb, {
        repoId,
        repoRoot: ws.repoRoot,
        globalDir: ws.globalMemoriesDir,
        scope: "repo",
        topicKey: `hub:pkg-rule-${i}`,
        kind: "constraint",
        title: `Manifest hub rule ${i}`,
        content: `When editing package.json script ${i}: avoid hardcoded local paths -> instead invoke workspace binary ${i} via npx.`,
        citations: captureCitations(ws.repoRoot, ["package.json"]),
      });
    }
    // Single cited card for Turn 3 mid-turn budget test (Finding 1)
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "mid:worker-rule",
      kind: "constraint",
      title: "Keep worker shutdown idempotent",
      content:
        "When modifying runWorker in src/mid/worker.ts: avoid throwing on repeated close calls -> instead guard shutdown with an idempotent flag.",
      citations: captureCitations(ws.repoRoot, [{ path: "src/mid/worker.ts", anchor: "runWorker" }]),
    });
    seedDb.close();

    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-p1-p2",
      classifyFn: (context: ClassifierContext): ClassifierResult => {
        const answers: Record<string, { type: "bool"; probability: number }> = {
          needs_memory: { type: "bool", probability: 0.96 },
        };
        const candidates = (context.state.candidates ?? {}) as Record<string, unknown>;
        for (const slot of Object.keys(candidates)) {
          answers[slot] = { type: "bool", probability: 0.94 };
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

    // Turn 1 (P1): Turn-0 injects uncited repo:http-retry-jitter (maxInject=1);
    // reading src/wire/envelope.ts still fires 0-RPC deterministic paths: File-JIT.
    const t0Res = (await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Expose retryAfterMs in src/http/handlers.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent)) as BeforeAgentStartEventResult | undefined;
    assert.ok(String(t0Res?.message?.content ?? "").includes("repo:http-retry-jitter"));

    const callsBeforeWireRead = harness.getClassifyCalls();
    const wireRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-wire-1",
      toolName: "read",
      input: { path: "src/wire/envelope.ts" },
      content: [{ type: "text", text: "export function sealEnvelope(p: unknown) { return p; }\n" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(harness.getClassifyCalls(), callsBeforeWireRead, "paths: bonus slot must use 0 RPCs");
    const wireText = wireRes?.content?.map((b) => (b.type === "text" ? b.text : "")).join("\n") ?? "";
    assert.ok(wireText.includes("wire:envelope-snake"), "paths: File-JIT must fire despite Turn-0 saturation");

    // Second paths: file read in the same turn must respect the 1-card bonus cap
    const wireRes2 = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-wire-2",
      toolName: "read",
      input: { path: "src/wire/codec.ts" },
      content: [{ type: "text", text: "export function encodeFrame(p: unknown) { return p; }\n" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(wireRes2, undefined, "bonus deterministic paths: slot must cap at 1 per turn");
    assert.equal(harness.getClassifyCalls(), callsBeforeWireRead);
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    // Turn 2 (P2): Fresh turn budget — read(src/index.ts) (>=5 citations) and edit(package.json) (manifest hub)
    // must fire 0 classifier RPCs.
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check unrelated formatting details",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const callsBeforeHub = harness.getClassifyCalls();
    const barrelRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-barrel-1",
      toolName: "read",
      input: { path: "src/index.ts" },
      content: [{ type: "text", text: "export const version = 1;\n" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const pkgEditRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "edit-pkg-1",
      toolName: "edit",
      input: { path: "package.json" },
      content: [{ type: "text", text: "Edited package.json" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(barrelRes, undefined);
    assert.equal(pkgEditRes, undefined);
    assert.equal(
      harness.getClassifyCalls(),
      callsBeforeHub,
      "high-degree barrel read (>=5 citations) and manifest hub edit must spend 0 classifier RPCs",
    );
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    // Turn 3 (Finding 1): Turn-0 injects 0 cards; mid-turn cited-file read fills maxInject=1;
    // subsequent paths: read in the same turn must NOT over-inject a 2nd card.
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Review unrelated formatting details",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const midReadRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-mid-worker",
      toolName: "read",
      input: { path: "src/mid/worker.ts" },
      content: [{ type: "text", text: "export function runWorker() { return true; }\n" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const midText = midReadRes?.content?.map((b) => (b.type === "text" ? b.text : "")).join("\n") ?? "";
    assert.ok(midText.includes("mid:worker-rule"), "mid-turn cited-file read should fill maxInject=1");

    const callsBeforeTurn3Path = harness.getClassifyCalls();
    const wireAfterMidRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-wire-after-mid",
      toolName: "read",
      input: { path: "src/wire/codec.ts" },
      content: [{ type: "text", text: "export function encodeFrame(p: unknown) { return p; }\n" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(
      wireAfterMidRes,
      undefined,
      "paths: bonus slot must stay closed when Turn 0 injected 0 cards and mid-turn JIT filled maxInject=1",
    );
    assert.equal(harness.getClassifyCalls(), callsBeforeTurn3Path);
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("F-01: passing non-mutating bash commands and 4-card manifest hubs spend 0 File-JIT RPCs", async () => {
    for (const nonMut of [
      "tsc --noEmit -p tsconfig.json",
      "tsc --noEmit -p tsconfig.json >/dev/null",
      "npx tsc -p tsconfig.json",
      "node --test test/health.test.ts",
      "node --test test/health.test.ts > /dev/null",
      "eslint src/index.ts",
      "cat package.json tsconfig.json",
      "git diff src/index.ts",
      "echo ok 1>&2",
      "sed -n -e '-i' src/a.ts src/b.ts",
      "perl -e 'print 1' -- -i",
    ]) {
      assert.equal(isLikelyShellFileMutationCommand(nonMut), false, `Expected non-mutating: ${nonMut}`);
    }
    for (const mut of [
      "sed -i 's/1/2/' src/index.ts",
      "perl -pi -e 's/1/2/' src/index.ts",
      "perl -p -e 's/1/2/' -i src/index.ts",
      "awk -i inplace '{print}' src/index.ts",
      "echo x > src/index.ts",
      "echo x >> src/index.ts",
      "cat a | tee src/index.ts",
      "git apply fix.patch",
      "prettier --write src/index.ts",
      "npx prettier --write src/index.ts",
      "eslint --fix src/index.ts",
      "npx eslint --fix src/index.ts",
    ]) {
      assert.equal(isLikelyShellFileMutationCommand(mut), true, `Expected mutating: ${mut}`);
    }

    const ws = makeTempWorkspace("memrec-f01-");
    writeCalibrationFile(ws.repoRoot, makeValidCalibration());
    fs.mkdirSync(path.join(ws.repoRoot, "src"), { recursive: true });
    fs.writeFileSync(path.join(ws.repoRoot, "tsconfig.json"), '{"compilerOptions":{"strict":true}}\n', "utf8");
    fs.writeFileSync(path.join(ws.repoRoot, "src", "app.ts"), "export function runApp() { return 1; }\n", "utf8");
    const { repoId } = resolveCanonicalRepo(ws.repoRoot);
    const seedDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    for (let i = 1; i <= 4; i += 1) {
      saveMemory(seedDb, {
        repoId,
        repoRoot: ws.repoRoot,
        globalDir: ws.globalMemoriesDir,
        scope: "repo",
        topicKey: `hub:tsconfig-rule-${i}`,
        kind: "constraint",
        title: `Tsconfig hub rule ${i}`,
        content: `When editing tsconfig.json option ${i}: avoid disabling strict checks -> instead preserve flag ${i}.`,
        citations: captureCitations(ws.repoRoot, ["tsconfig.json"]),
      });
    }
    // Single cited card on a non-hub source file so only isLikelyShellFileMutationCommand prevents bash File-JIT
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "app:single-rule",
      kind: "constraint",
      title: "App single-card rule",
      content:
        "When modifying runApp in src/app.ts: avoid synchronous file scans -> instead cache parsed config in memory.",
      citations: captureCitations(ws.repoRoot, [{ path: "src/app.ts", anchor: "runApp" }]),
    });
    seedDb.close();

    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-f01",
      classifyFn: (context: ClassifierContext): ClassifierResult => {
        const answers: Record<string, { type: "bool"; probability: number }> = {
          needs_memory: { type: "bool", probability: 0.96 },
        };
        const candidates = (context.state.candidates ?? {}) as Record<string, unknown>;
        for (const slot of Object.keys(candidates)) {
          answers[slot] = { type: "bool", probability: 0.94 };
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
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check unrelated formatting details",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    const callsBefore = harness.getClassifyCalls();
    const tscRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "bash-tsc-1",
      toolName: "bash",
      input: { command: "npx tsc --noEmit -p tsconfig.json" },
      content: [{ type: "text", text: "" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const appTestRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "bash-app-test-1",
      toolName: "bash",
      input: { command: "node --test src/app.ts" },
      content: [{ type: "text", text: "ok" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const appLintRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "bash-app-lint-1",
      toolName: "bash",
      input: { command: "npx eslint src/app.ts" },
      content: [{ type: "text", text: "" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const tsconfigEditRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "edit-tsconfig-1",
      toolName: "edit",
      input: { path: "tsconfig.json" },
      content: [{ type: "text", text: "Edited tsconfig.json" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(tscRes, undefined);
    assert.equal(appTestRes, undefined);
    assert.equal(appLintRes, undefined);
    assert.equal(tsconfigEditRes, undefined);
    assert.equal(
      harness.getClassifyCalls(),
      callsBefore,
      "passing non-mutating bash commands (even on 1-card non-hub files) and 4-card manifest hub edits must spend 0 classifier RPCs",
    );
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("paths: glob File-JIT runs with 0 RPCs under uncalibrated default enforce without leaking probabilistic recall", async () => {
    const ws = makeTempWorkspace("memrec-uncal-paths-jit-");
    const files = {
      api: path.join(ws.repoRoot, "src", "api", "handler.ts"),
      orphanCited: path.join(ws.repoRoot, "src", "orphan", "removed.ts"),
      orphanRead: path.join(ws.repoRoot, "src", "orphan", "active.ts"),
      drifted: path.join(ws.repoRoot, "src", "drifted", "billing.ts"),
      citedOnly: path.join(ws.repoRoot, "src", "cited-only", "worker.ts"),
    };
    for (const f of Object.values(files)) fs.mkdirSync(path.dirname(f), { recursive: true });
    fs.writeFileSync(files.api, "export function handleApiRequest() { return 200; }\n", "utf8");
    fs.writeFileSync(files.orphanCited, "export function legacyRemovedRoute() { return 404; }\n", "utf8");
    fs.writeFileSync(files.orphanRead, "export function activeRoute() { return 200; }\n", "utf8");
    fs.writeFileSync(files.drifted, "export function chargeV1() { return 100; }\n", "utf8");
    fs.writeFileSync(files.citedOnly, "export function runWorker() { return true; }\n", "utf8");

    const { repoId } = resolveCanonicalRepo(ws.repoRoot);
    const seedDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    const freshCard = saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "api:handler-streaming",
      kind: "constraint",
      title: "API handler streaming constraint",
      content: "When modifying src/api handlers: avoid buffering full request bodies -> instead stream payloads via handleApiRequest.",
      paths: ["src/api/**/*.ts"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/api/handler.ts", anchor: "handleApiRequest" }]),
    });
    const orphanCard = saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "orphan:removed-route",
      kind: "constraint",
      title: "Orphaned route constraint",
      content: "When editing orphan routes: avoid calling legacyRemovedRoute directly -> instead route through the v2 dispatcher.",
      paths: ["src/orphan/**/*.ts"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/orphan/removed.ts", anchor: "legacyRemovedRoute" }]),
    });
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "drifted:billing-v1",
      kind: "constraint",
      title: "Drifted billing constraint",
      content: "When updating billing code: avoid omitting idempotency keys in chargeV1 -> instead pass a request key.",
      paths: ["src/drifted/**/*.ts"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/drifted/billing.ts", anchor: "chargeV1" }]),
    });
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "worker:cited-only-rule",
      kind: "constraint",
      title: "Cited-only worker constraint",
      content: "When editing src/cited-only/worker.ts: avoid blocking the event loop in runWorker -> instead yield between batches.",
      citations: captureCitations(ws.repoRoot, [{ path: "src/cited-only/worker.ts", anchor: "runWorker" }]),
    });
    seedDb.close();

    fs.unlinkSync(files.orphanCited);
    fs.writeFileSync(files.drifted, "export function chargeV2() { return 200; }\n", "utf8");

    const passAllClassify = (context: ClassifierContext): ClassifierResult => {
      const answers: Record<string, { type: "bool"; probability: number }> = {
        needs_memory: { type: "bool", probability: 0.96 },
      };
      for (const slot of Object.keys((context.state.candidates ?? {}) as Record<string, unknown>)) {
        answers[slot] = { type: "bool", probability: 0.94 };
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
    };
    const emitTurn0 = (h: ReturnType<typeof createPiHarness>, prompt: string) =>
      h.emit<BeforeAgentStartEventResult>("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt,
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
    const emitFileTool = (
      h: ReturnType<typeof createPiHarness>,
      toolName: "read" | "edit",
      filePath: string,
      id: string,
    ) =>
      h.emit("tool_result", {
        type: "tool_result",
        toolCallId: id,
        toolName,
        input: { path: filePath },
        content: [{ type: "text", text: `${toolName} ${filePath}` }],
        details: {},
        isError: false,
      } as unknown as ToolResultEvent) as Promise<ToolResultEventResult | undefined>;
    const extractText = (res: ToolResultEventResult | undefined) =>
      (res?.content ?? [])
        .map((c) => ("text" in c && typeof c.text === "string" ? c.text : ""))
        .join("\n");
    const readDecisions = (): Array<Record<string, unknown>> => {
      const tracePath = path.join(ws.repoRoot, ".pi", "memrec-decisions.jsonl");
      if (!fs.existsSync(tracePath)) return [];
      return fs.readFileSync(tracePath, "utf8").trim().split(/\r?\n/).filter(Boolean).map((l) => JSON.parse(l) as Record<string, unknown>);
    };

    // (a1) No calibration file and no classifier model, default config.mode === "enforce"
    // auto-engages calibrated 0-RPC lexical mode (0 RPCs, fresh paths: injects, orphan suppressed).
    const harnessRead = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-uncal-paths-read",
    });
    harnessRead.setActiveClassifierModel(null);
    await harnessRead.emit("session_start", { type: "session_start", reason: "startup" });

    const turn0ApiRead = await emitTurn0(harnessRead, "Inspect handleApiRequest in src/api/handler.ts");
    assert.match(String(turn0ApiRead?.message?.content ?? ""), /api:handler-streaming/);
    assert.equal(readDecisions().at(-1)?.mode, "lexical");
    assert.equal(readDecisions().at(-1)?.deterministicPathMatch, true);
    assert.deepEqual(readDecisions().at(-1)?.injectedIds, [freshCard.id]);

    // Subsequent neutral Turn-0 leaves Turn-0 empty so File-JIT runs cleanly on read
    assert.equal(await emitTurn0(harnessRead, "Review repository modules"), undefined);
    const readFreshRes = await emitFileTool(harnessRead, "read", "src/api/handler.ts", "read-api-1");
    assert.equal(readFreshRes, undefined, "already-injected Turn-0 card must not double-inject on File-JIT");

    await emitTurn0(harnessRead, "Check src/orphan/active.ts");
    assert.equal(await emitFileTool(harnessRead, "read", "src/orphan/active.ts", "read-orphan-1"), undefined);
    assert.equal(readDecisions().at(-1)?.mode, "lexical");
    assert.deepEqual(readDecisions().at(-1)?.injectedIds, []);
    assert.deepEqual(readDecisions().at(-1)?.suppressedOrphanedIds, [orphanCard.id]);

    await emitTurn0(harnessRead, "Check src/drifted/billing.ts");
    assert.equal(await emitFileTool(harnessRead, "read", "src/drifted/billing.ts", "read-drifted-1"), undefined);

    await emitTurn0(harnessRead, "Check src/cited-only/worker.ts");
    assert.equal(await emitFileTool(harnessRead, "read", "src/cited-only/worker.ts", "read-cited-1"), undefined);
    assert.equal(await emitFileTool(harnessRead, "edit", "src/cited-only/worker.ts", "edit-cited-1"), undefined);
    assert.equal(harnessRead.getClassifyCalls(), 0);
    await harnessRead.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // Fresh session: explicit but missing classifier stays in safe observe mode with fresh paths: File-JIT only
    const explicitCfgPath = path.join(ws.repoRoot, ".pi", "memory-recommender.json");
    fs.mkdirSync(path.dirname(explicitCfgPath), { recursive: true });
    fs.writeFileSync(
      explicitCfgPath,
      JSON.stringify({ mode: "enforce", classifier: { provider: "mock", model: "missing" } }),
      "utf8",
    );
    const harnessEdit = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-uncal-paths-edit",
    });
    harnessEdit.setActiveClassifierModel(null);
    await harnessEdit.emit("session_start", { type: "session_start", reason: "startup" });
    assert.equal(await emitTurn0(harnessEdit, "Update handleApiRequest in src/api/handler.ts"), undefined);
    const editFreshRes = await emitFileTool(harnessEdit, "edit", "src/api/handler.ts", "edit-api-1");
    assert.match(extractText(editFreshRes), /api:handler-streaming/);
    assert.equal(harnessEdit.getClassifyCalls(), 0);
    assert.equal(readDecisions().at(-1)?.mode, "observe");
    assert.equal(readDecisions().at(-1)?.deterministicPathMatch, true);
    assert.deepEqual(readDecisions().at(-1)?.injectedIds, [freshCard.id]);
    await harnessEdit.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
    fs.unlinkSync(explicitCfgPath);

    // (a2) No calibration file WITH an active pass-all classifier: File-JIT must still spend 0 RPCs and inject 0 drifted/cited cards
    const harnessActive = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-uncal-active-cls",
      classifyFn: passAllClassify,
    });
    await harnessActive.emit("session_start", { type: "session_start", reason: "startup" });
    assert.equal(await emitTurn0(harnessActive, "Check src/drifted/billing.ts"), undefined);
    const callsAfterTurn0 = harnessActive.getClassifyCalls();
    assert.ok(callsAfterTurn0 >= 1, "active classifier must run shadow Turn-0 classification");
    assert.equal(await emitFileTool(harnessActive, "read", "src/drifted/billing.ts", "active-read-drifted"), undefined);
    assert.equal(await emitFileTool(harnessActive, "edit", "src/drifted/billing.ts", "active-edit-drifted"), undefined);
    assert.equal(await emitFileTool(harnessActive, "read", "src/cited-only/worker.ts", "active-read-cited"), undefined);
    assert.equal(await emitFileTool(harnessActive, "edit", "src/cited-only/worker.ts", "active-edit-cited"), undefined);
    assert.equal(harnessActive.getClassifyCalls(), callsAfterTurn0, "uncalibrated File-JIT must spend 0 Stage-2 RPCs");
    await harnessActive.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("explicit config.mode: observe blocks Turn-0/File-JIT and cancels in-flight Stage-2 File-JIT RPCs", async () => {
    const ws = makeTempWorkspace("memrec-explicit-observe-paths-");
    const apiHandlerFile = path.join(ws.repoRoot, "src", "api", "handler.ts");
    const citedOnlyFile = path.join(ws.repoRoot, "src", "cited-only", "worker.ts");
    fs.mkdirSync(path.dirname(apiHandlerFile), { recursive: true });
    fs.mkdirSync(path.dirname(citedOnlyFile), { recursive: true });
    fs.writeFileSync(apiHandlerFile, "export function handleApiRequest() { return 200; }\n", "utf8");
    fs.writeFileSync(citedOnlyFile, "export function runWorker() { return true; }\n", "utf8");

    const cfgPath = path.join(ws.repoRoot, ".pi", "memory-recommender.json");
    fs.mkdirSync(path.dirname(cfgPath), { recursive: true });
    fs.writeFileSync(cfgPath, JSON.stringify({ mode: "observe" }, null, 2), "utf8");
    writeCalibrationFile(ws.repoRoot, makeValidCalibration());

    const { repoId } = resolveCanonicalRepo(ws.repoRoot);
    const seedDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "api:handler-observe-guard",
      kind: "constraint",
      title: "API handler observe guard",
      content: "When modifying src/api handlers: avoid buffering full request bodies -> instead stream payloads via handleApiRequest.",
      paths: ["src/api/**/*.ts"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/api/handler.ts", anchor: "handleApiRequest" }]),
    });
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "worker:inflight-cancel",
      kind: "constraint",
      title: "Cited-only worker constraint",
      content: "When editing src/cited-only/worker.ts: avoid blocking the event loop in runWorker -> instead yield between batches.",
      citations: captureCitations(ws.repoRoot, [{ path: "src/cited-only/worker.ts", anchor: "runWorker" }]),
    });
    seedDb.close();

    const emitTurn0 = (h: ReturnType<typeof createPiHarness>, prompt: string) =>
      h.emit<BeforeAgentStartEventResult>("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt,
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
    const emitFileTool = (
      h: ReturnType<typeof createPiHarness>,
      toolName: "read" | "edit",
      filePath: string,
      id: string,
    ) =>
      h.emit("tool_result", {
        type: "tool_result",
        toolCallId: id,
        toolName,
        input: { path: filePath },
        content: [{ type: "text", text: `${toolName} ${filePath}` }],
        details: {},
        isError: false,
      } as unknown as ToolResultEvent) as Promise<ToolResultEventResult | undefined>;

    // Explicit config.mode: "observe" (even with valid calibration present)
    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-explicit-observe",
    });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    assert.equal(await emitTurn0(harness, "Inspect handleApiRequest in src/api/handler.ts"), undefined);
    assert.equal(await emitFileTool(harness, "read", "src/api/handler.ts", "read-api-obs-1"), undefined);
    assert.equal(await emitFileTool(harness, "edit", "src/api/handler.ts", "edit-api-obs-1"), undefined);
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // Switching /memrec mode observe while a calibrated Stage-2 File-JIT RPC is in flight cancels injection
    fs.unlinkSync(cfgPath);
    let markRpcStarted!: () => void;
    let resolveRpc!: () => void;
    const rpcStarted = new Promise<void>((resolve) => {
      markRpcStarted = resolve;
    });
    const rpcGate = new Promise<void>((resolve) => {
      resolveRpc = resolve;
    });
    const inflightHarness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-inflight-mode-observe",
      classifyFn: async (context: ClassifierContext): Promise<ClassifierResult> => {
        markRpcStarted();
        await rpcGate;
        const answers: Record<string, { type: "bool"; probability: number }> = {
          needs_memory: { type: "bool", probability: 0.96 },
        };
        for (const slot of Object.keys((context.state.candidates ?? {}) as Record<string, unknown>)) {
          answers[slot] = { type: "bool", probability: 0.94 };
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
    await inflightHarness.emit("session_start", { type: "session_start", reason: "startup" });
    await emitTurn0(inflightHarness, "Check unrelated formatting details");
    const editPromise = emitFileTool(inflightHarness, "edit", "src/cited-only/worker.ts", "edit-inflight-1");
    await rpcStarted;
    await inflightHarness.runMemoryCommand("mode observe");
    resolveRpc();
    assert.equal(await editPromise, undefined, "switching to observe must cancel in-flight Stage-2 File-JIT injection");
    await inflightHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("example config enables 0-RPC paths: File-JIT out of the box without calibration or classifier while keeping Stage-2 in observe", async () => {
    const ws = makeTempWorkspace("memrec-example-cfg-paths-");
    const exampleCfgPath = path.resolve(
      path.dirname(fileURLToPath(import.meta.url)),
      "..",
      "examples",
      "memory-recommender.example.json",
    );
    fs.copyFileSync(exampleCfgPath, ws.globalConfigPath);

    const apiHandlerFile = path.join(ws.repoRoot, "src", "api", "handler.ts");
    const workerFile = path.join(ws.repoRoot, "src", "worker", "job.ts");
    fs.mkdirSync(path.dirname(apiHandlerFile), { recursive: true });
    fs.mkdirSync(path.dirname(workerFile), { recursive: true });
    fs.writeFileSync(apiHandlerFile, "export function handleApiRequest() { return 200; }\n", "utf8");
    fs.writeFileSync(workerFile, "export function runBackgroundJob() { return true; }\n", "utf8");

    const { repoId } = resolveCanonicalRepo(ws.repoRoot);
    const seedDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    const pathsCard = saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "api:example-cfg-streaming",
      kind: "constraint",
      title: "API streaming guardrail",
      content: "When editing src/api handlers: avoid buffering full payloads -> instead stream responses via handleApiRequest.",
      paths: ["src/api/**/*.ts"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/api/handler.ts", anchor: "handleApiRequest" }]),
    });
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "worker:example-cfg-stage2",
      kind: "constraint",
      title: "Worker batch guardrail",
      content: "When modifying src/worker/job.ts: avoid blocking the event loop in runBackgroundJob -> instead yield between batches.",
      citations: captureCitations(ws.repoRoot, [{ path: "src/worker/job.ts", anchor: "runBackgroundJob" }]),
    });
    seedDb.close();

    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-example-cfg-paths",
    });
    harness.setActiveClassifierModel(null);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // With no classifier configured, example config auto-engages 0-RPC lexical mode (Turn-0 paths: injects directly)
    const turn0Api = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Inspect handleApiRequest in src/api/handler.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.match(String(turn0Api?.message?.content ?? ""), /api:example-cfg-streaming/);
    assert.equal(harness.getClassifyCalls(), 0);

    // Non-paths: card without context overlap stays suppressed by S_0rpc gate (0 injections on Turn 0 and on read)
    const turn0Worker = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check general repository formatting",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(turn0Worker, undefined);
    const readWorkerRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-worker-ex-1",
      toolName: "read",
      input: { path: "src/worker/job.ts" },
      content: [{ type: "text", text: "export function unrelatedHelper() { return true; }" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(readWorkerRes, undefined);
    assert.equal(harness.getClassifyCalls(), 0);

    const traceLines = fs
      .readFileSync(path.join(ws.repoRoot, ".pi", "memrec-decisions.jsonl"), "utf8")
      .trim()
      .split(/\r?\n/)
      .filter(Boolean)
      .map((l) => JSON.parse(l) as Record<string, unknown>);
    const pathTrace = traceLines.find((t) => t.deterministicPathMatch === true);
    assert.ok(pathTrace, "expected deterministic paths: trace entry");
    assert.equal(pathTrace.mode, "lexical");
    assert.deepEqual(pathTrace.injectedIds, [pathsCard.id]);
    assert.equal(traceLines.at(-1)?.mode, "lexical");
    assert.deepEqual(traceLines.at(-1)?.injectedIds, []);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // Explicit uncalibrated classifier configured in models.json stays in safe observe mode (fresh paths: File-JIT only)
    const harnessObs = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-example-cfg-obs",
    });
    await harnessObs.emit("session_start", { type: "session_start", reason: "startup" });
    assert.equal(
      await harnessObs.emit<BeforeAgentStartEventResult>("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt: "Inspect handleApiRequest in src/api/handler.ts",
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent),
      undefined,
    );
    const readPathsObs = (await harnessObs.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-api-obs-1",
      toolName: "read",
      input: { path: "src/api/handler.ts" },
      content: [{ type: "text", text: "export function handleApiRequest() { return 200; }" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const obsText = (readPathsObs?.content ?? [])
      .map((c) => ("text" in c && typeof c.text === "string" ? c.text : ""))
      .join("\n");
    assert.match(obsText, /api:example-cfg-streaming/);
    await harnessObs.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("circuit breaker opens after 3 ECONNREFUSED classifier failures and short-circuits turns 4 and 5", async () => {
    const ws = makeTempWorkspace("memrec-breaker-econnrefused-");
    const authFile = path.join(ws.repoRoot, "src", "auth.ts");
    fs.mkdirSync(path.dirname(authFile), { recursive: true });
    fs.writeFileSync(authFile, "export function validateToken(t: string) { return t.length > 0; }\n", "utf8");

    const { repoId } = resolveCanonicalRepo(ws.repoRoot);
    const seedDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "auth:offline-breaker-card",
      kind: "constraint",
      title: "Token validation invariant",
      content: "When editing validateToken in src/auth.ts: avoid skipping clock-skew leeway -> instead allow 30s skew.",
      citations: captureCitations(ws.repoRoot, [{ path: "src/auth.ts", anchor: "validateToken" }]),
    });
    seedDb.close();
    writeCalibrationFile(ws.repoRoot, makeValidCalibration());

    const fakeNow = 1_700_000_000_000;
    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-breaker-econnrefused",
      now: () => fakeNow,
      classifyFn: () => {
        throw new Error("fetch failed: ECONNREFUSED");
      },
    });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    for (let i = 1; i <= 5; i += 1) {
      await harness.emit("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt: `Fix validateToken in src/auth.ts attempt ${i}`,
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
    }

    assert.equal(
      harness.getClassifyCalls(),
      3,
      "3 consecutive ECONNREFUSED errors must open the circuit breaker and short-circuit turns 4 and 5",
    );

    const traceLines = fs
      .readFileSync(path.join(ws.repoRoot, ".pi", "memrec-decisions.jsonl"), "utf8")
      .trim()
      .split(/\r?\n/)
      .filter(Boolean)
      .map((l) => JSON.parse(l) as Record<string, unknown>);
    assert.equal(traceLines.length, 5);
    assert.equal(traceLines[0]?.circuitBreakerOpen, undefined);
    assert.equal(traceLines[1]?.circuitBreakerOpen, undefined);
    assert.equal(traceLines[2]?.circuitBreakerOpen, undefined);
    assert.equal(traceLines[3]?.circuitBreakerOpen, true);
    assert.equal(traceLines[3]?.latencyMs, 0);
    assert.equal(traceLines[4]?.circuitBreakerOpen, true);
    assert.equal(traceLines[4]?.latencyMs, 0);

    // session_before_compact must also short-circuit while circuit breaker is open
    await harness.emit("session_before_compact", {
      type: "session_before_compact",
      preparation: {
        firstKeptEntryId: "keep-breaker",
        messagesToSummarize: [
          { role: "user", content: "Fix src/auth.ts token skew failure", timestamp: 1 },
          {
            role: "assistant",
            content: [{ type: "toolCall", id: "br-1", name: "bash", arguments: { command: "npm test -- auth" } }],
            timestamp: 2,
          },
          {
            role: "toolResult",
            toolCallId: "br-1",
            toolName: "bash",
            content: [{ type: "text", text: "Error: clock skew\nCommand exited with code 1" }],
            isError: true,
            timestamp: 3,
          },
          {
            role: "assistant",
            content: [{ type: "toolCall", id: "br-2", name: "edit", arguments: { path: "src/auth.ts" } }],
            timestamp: 4,
          },
          {
            role: "toolResult",
            toolCallId: "br-2",
            toolName: "edit",
            content: [{ type: "text", text: "Edited src/auth.ts" }],
            isError: false,
            timestamp: 5,
          },
          {
            role: "assistant",
            content: [{ type: "toolCall", id: "br-3", name: "bash", arguments: { command: "npm test -- auth" } }],
            timestamp: 6,
          },
          {
            role: "toolResult",
            toolCallId: "br-3",
            toolName: "bash",
            content: [{ type: "text", text: "pass 1\nCommand exited with code 0" }],
            isError: false,
            timestamp: 7,
          },
        ] as unknown as AgentMessage[],
        turnPrefixMessages: [],
        isSplitTurn: false,
        tokensBefore: 12000,
        fileOps: { read: new Set(), written: new Set(), edited: new Set(["src/auth.ts"]) },
        settings: { enabled: true, reserveTokens: 2048, keepRecentTokens: 4096 },
      },
      branchEntries: [],
      reason: "threshold",
      willRetry: false,
      signal: new AbortController().signal,
    } as SessionBeforeCompactEvent);
    assert.equal(
      harness.getClassifyCalls(),
      3,
      "session_before_compact must respect the open classifier circuit breaker",
    );

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("tokenizeShellWords handles Windows trailing-backslash double-quoted paths while keeping POSIX escaping", () => {
    assert.deepEqual(
      tokenizeShellWords('node "C:\\repo\\src\\" "C:\\repo\\test\\a.test.ts"'),
      ["node", "C:\\repo\\src\\", "C:\\repo\\test\\a.test.ts"],
    );
    assert.deepEqual(
      tokenizeShellWords('echo "say \\"hi\\""'),
      ["echo", 'say "hi"'],
    );
    assert.deepEqual(
      tokenizeShellWords('node "\\\\\\\\server\\share\\dir\\" "C:\\repo\\a.ts"'),
      ["node", "\\\\server\\share\\dir\\", "C:\\repo\\a.ts"],
    );
    assert.deepEqual(
      tokenizeShellWords('node "\\\\server\\share\\dir\\" "C:\\repo\\a.ts"'),
      ["node", "\\\\server\\share\\dir\\", "C:\\repo\\a.ts"],
    );
    assert.deepEqual(
      tokenizeShellWords('node "\\\\server\\share\\a.ts"'),
      ["node", "\\\\server\\share\\a.ts"],
    );
    assert.deepEqual(
      tokenizeShellWords('tsc --outDir="C:\\repo\\dist\\" "C:\\repo\\a.ts"'),
      ["tsc", "--outDir=C:\\repo\\dist\\", "C:\\repo\\a.ts"],
    );
  });

  it("pending-lessons lock recovers stale locks atomically and verifies owner tokens before unlinking", () => {
    const ws = makeTempWorkspace("memrec-lock-hardening-");
    const pendingPath = getPendingLessonsPath(ws.repoRoot);
    const lockDir = path.dirname(pendingPath);
    const lockPath = path.join(lockDir, ".pending-lessons.lock");
    fs.mkdirSync(lockDir, { recursive: true });

    // 1. Stale lock is atomically renamed/removed and replaced with a closed owner-token lockfile
    fs.writeFileSync(lockPath, "999999:1:stale0", "utf8");
    const oldTime = new Date(Date.now() - 10_000);
    fs.utimesSync(lockPath, oldTime, oldTime);

    let observedToken = "";
    updatePendingLessons(ws.repoRoot, () => {
      assert.equal(fs.existsSync(lockPath), true, "lockfile must exist while callback runs");
      observedToken = fs.readFileSync(lockPath, "utf8");
      assert.match(observedToken, new RegExp(`^${process.pid}:\\d+:[a-z0-9]+$`));
      assert.notEqual(observedToken, "999999:1:stale0");
      const staleLeftovers = fs
        .readdirSync(lockDir)
        .filter((f) => f.startsWith(".pending-lessons.lock.stale."));
      assert.deepEqual(staleLeftovers, [], "stale temp lockfile must be cleaned up");
      return null;
    });
    assert.equal(fs.existsSync(lockPath), false, "owner must unlink its own lockfile on exit");

    // 2. If another holder takes over the lockfile with a new token, the original holder must NOT delete it
    const otherOwnerToken = "888888:9999999999999:other1";
    updatePendingLessons(ws.repoRoot, () => {
      fs.writeFileSync(lockPath, otherOwnerToken, "utf8");
      return null;
    });
    assert.equal(fs.existsSync(lockPath), true, "holder must not delete a lockfile owned by another token");
    assert.equal(fs.readFileSync(lockPath, "utf8"), otherOwnerToken);

    // 3. A late waiter that times out against a fresh foreign lockfile must NOT delete it
    const freshNow = new Date();
    fs.utimesSync(lockPath, freshNow, freshNow);
    let waiterRan = false;
    updatePendingLessons(ws.repoRoot, () => {
      waiterRan = true;
      return null;
    });
    assert.equal(waiterRan, true, "waiter should fail open after lock timeout");
    assert.equal(fs.existsSync(lockPath), true, "timed-out waiter must not delete another holder's fresh lock");
    assert.equal(fs.readFileSync(lockPath, "utf8"), otherOwnerToken);

    fs.unlinkSync(lockPath);
  });

  it("extractRunnerSignature handles quoted env vars, session_tree clears anchoredUserGoal, and custom runs reset per-turn recall state", async () => {
    const ws = makeTempWorkspace("memrec-audit-p3-");
    fs.mkdirSync(path.join(ws.repoRoot, "src"), { recursive: true });
    fs.writeFileSync(path.join(ws.repoRoot, "src", "auth.ts"), "export function validateToken() { return true; }\n", "utf8");
    fs.writeFileSync(path.join(ws.repoRoot, "src", "billing.ts"), "export function chargeCard() { return true; }\n", "utf8");
    fs.writeFileSync(path.join(ws.repoRoot, "src", "worker.ts"), "export const workers = 1;\n", "utf8");

    // 1. extractCompactionEvidence pairs quoted env-var commands as command-correction verified_fix
    const quotedFixMsgs: AgentMessage[] = [
      { role: "user", content: "Fix worker suite memory limit", timestamp: 1 } as unknown as AgentMessage,
      {
        role: "assistant",
        content: [
          {
            type: "toolCall",
            id: "sh-fail-1",
            name: "bash",
            arguments: { command: 'NODE_OPTIONS="--max-old-space-size=256 --expose-gc" node test/worker.mjs' },
          },
        ],
        timestamp: 2,
      } as unknown as AgentMessage,
      {
        role: "toolResult",
        toolCallId: "sh-fail-1",
        toolName: "bash",
        content: [{ type: "text", text: "ERR_MISSING_EPOCH_FLAG\nCommand exited with code 2" }],
        isError: true,
        timestamp: 3,
      } as unknown as AgentMessage,
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "ed-1", name: "edit", arguments: { path: "src/worker.ts" } },
        ],
        timestamp: 4,
      } as unknown as AgentMessage,
      {
        role: "toolResult",
        toolCallId: "ed-1",
        toolName: "edit",
        content: [{ type: "text", text: "edited" }],
        isError: false,
        timestamp: 5,
      } as unknown as AgentMessage,
      {
        role: "assistant",
        content: [
          {
            type: "toolCall",
            id: "sh-pass-1",
            name: "bash",
            arguments: { command: 'NODE_OPTIONS="--max-old-space-size=256 --expose-gc" node test/worker.mjs --epoch=v2' },
          },
        ],
        timestamp: 6,
      } as unknown as AgentMessage,
      {
        role: "toolResult",
        toolCallId: "sh-pass-1",
        toolName: "bash",
        content: [{ type: "text", text: "PASS" }],
        isError: false,
        timestamp: 7,
      } as unknown as AgentMessage,
      // Follow with a later same-command failure+pass to verify the quoted command-correction pair is preferred
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "sh-fail-2", name: "bash", arguments: { command: "npm test" } },
        ],
        timestamp: 8,
      } as unknown as AgentMessage,
      {
        role: "toolResult",
        toolCallId: "sh-fail-2",
        toolName: "bash",
        content: [{ type: "text", text: "assertion failed\nCommand exited with code 1" }],
        isError: true,
        timestamp: 9,
      } as unknown as AgentMessage,
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "ed-2", name: "edit", arguments: { path: "src/worker.ts" } },
        ],
        timestamp: 10,
      } as unknown as AgentMessage,
      {
        role: "toolResult",
        toolCallId: "ed-2",
        toolName: "edit",
        content: [{ type: "text", text: "edited" }],
        isError: false,
        timestamp: 11,
      } as unknown as AgentMessage,
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "sh-pass-2", name: "bash", arguments: { command: "npm test" } },
        ],
        timestamp: 12,
      } as unknown as AgentMessage,
      {
        role: "toolResult",
        toolCallId: "sh-pass-2",
        toolName: "bash",
        content: [{ type: "text", text: "ok" }],
        isError: false,
        timestamp: 13,
      } as unknown as AgentMessage,
    ];
    const quotedEv = extractCompactionEvidence(quotedFixMsgs, ws.repoRoot);
    assert.equal(quotedEv.lessonCandidate?.evidenceKind, "verified_fix");
    assert.match(
      quotedEv.lessonCandidate?.passingCommand ?? "",
      /--epoch=v2/,
      "quoted env-var command correction must be recognized and preferred over later same-command retry",
    );

    // 2. session_tree clears anchoredUserGoal so abandoned branch goals do not leak into File-JIT
    writeCalibrationFile(ws.repoRoot, makeValidCalibration());
    seedCard({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      topicKey: "billing:tree-guard",
      title: "Billing guard",
      content: "When changing src/billing.ts: avoid floating-point cents -> instead use integer minor units.",
      citeFiles: [{ path: "src/billing.ts", anchor: "chargeCard" }],
      symbols: ["chargeCard"],
    });
    seedCard({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      topicKey: "worker:path-rule",
      title: "Worker cited rule",
      content: "When changing src/worker.ts: avoid unbounded worker spawn -> instead cap concurrency at 4.",
      citeFiles: [{ path: "src/worker.ts", anchor: "workers" }],
      symbols: ["workers"],
    });

    const jitPrompts: string[] = [];
    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      classifyFn(context) {
        const promptText = String((context.state as { prompt?: unknown }).prompt ?? "");
        jitPrompts.push(promptText);
        const probs: Record<string, number> = { needs_memory: 0.94 };
        for (const q of Object.keys(context.questions)) {
          probs[q] = 0.94;
        }
        return {
          answers: Object.fromEntries(
            Object.entries(probs).map(([k, p]) => [k, { type: "bool" as const, probability: p }]),
          ),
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

    // Branch A sets anchoredUserGoal to src/auth.ts + validateToken
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix validateToken clock skew in src/auth.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    // Rewind via /tree -> anchoredUserGoal must be cleared
    await harness.emit("session_tree", { type: "session_tree" });
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check billing rounding logic",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "read-bill-tree",
      toolName: "read",
      input: { path: "src/billing.ts" },
      content: [{ type: "text", text: "export function chargeCard() { return true; }" }],
      details: undefined,
      isError: false,
    } as ToolResultEvent);
    assert.ok(
      !(jitPrompts.at(-1) ?? "").includes("validateToken"),
      `session_tree must clear stale anchoredUserGoal before File-JIT (got: ${jitPrompts.at(-1)})`,
    );

    // 3. Interrupted user turn that already consumed maxInject=1 followed by a custom run resets per-turn budget
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "custom",
      message: {
        role: "custom",
        customType: "other-ext",
        content: "Background custom check",
        display: true,
        timestamp: Date.now(),
      },
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const customPathRes = await harness.emit<ToolResultEventResult>("tool_result", {
      type: "tool_result",
      toolCallId: "read-worker-custom",
      toolName: "read",
      input: { path: "src/worker.ts" },
      content: [{ type: "text", text: "export const workers = 1;" }],
      details: undefined,
      isError: false,
    } as ToolResultEvent);
    assert.ok(
      customPathRes?.content?.some((b) => b.type === "text" && b.text.includes("worker:path-rule")),
      "custom run must reset stale per-turn recall budget from an interrupted user turn",
    );

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("extractCompactionEvidence captures redacted editExcerpt (<= 500 chars), supports strict flag refinement, and forwards diff into classifyCompactionLesson and /memrec curate", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace(
      "memrec-edit-excerpt-",
    );
    const encFile = path.join(repoRoot, "src", "codec", "telemetry-encoder.ts");
    const cfgFile = path.join(repoRoot, "src", "codec", "config.ts");
    fs.mkdirSync(path.dirname(encFile), { recursive: true });
    fs.writeFileSync(encFile, "export function encode() { return 1; }\n", "utf8");
    fs.writeFileSync(cfgFile, "export const key = '';\n", "utf8");

    const secretToken = "sk-1234567890abcdef1234567890";
    const failEditPassMsgs = [
      { role: "user", content: "Fix telemetry frame padding contract", timestamp: 1 },
      {
        role: "assistant",
        content: [
          {
            type: "toolCall",
            id: "f1",
            name: "bash",
            arguments: { command: "node scripts/verify-telemetry.mjs" },
          },
        ],
        timestamp: 2,
      },
      {
        role: "toolResult",
        toolCallId: "f1",
        toolName: "bash",
        content: [
          {
            type: "text",
            text: "ERR_FRAME_CONTRACT: expected body.length=8\nCommand exited with code 2",
          },
        ],
        isError: true,
        timestamp: 3,
      },
      {
        role: "assistant",
        content: [
          {
            type: "toolCall",
            id: "e1",
            name: "edit",
            arguments: {
              path: "src/codec/telemetry-encoder.ts",
              oldText:
                "export function encode(payload) {\n  return { len: payload.length, body: payload };\n}",
              newText:
                "export function encode(payload) {\n  const body = padTo8(payload);\n  return { len: payload.length, body };\n}",
            },
          },
          {
            type: "toolCall",
            id: "e2",
            name: "edit",
            arguments: {
              path: "src/codec/config.ts",
              edits: [
                {
                  oldText: "export const token = 'old';",
                  newText: `export const token = '${secretToken}'; <private>internal-secret</private> ${"x".repeat(420)}`,
                },
              ],
            },
          },
          {
            type: "toolCall",
            id: "e-env",
            name: "edit",
            arguments: {
              path: ".env",
              oldText: "A=1",
              newText: "A=2",
            },
          },
        ],
        timestamp: 4,
      },
      {
        role: "toolResult",
        toolCallId: "e1",
        toolName: "edit",
        content: [{ type: "text", text: "Edited telemetry-encoder.ts" }],
        isError: false,
        timestamp: 5,
      },
      {
        role: "toolResult",
        toolCallId: "e2",
        toolName: "edit",
        content: [{ type: "text", text: "Edited config.ts" }],
        isError: false,
        timestamp: 6,
      },
      {
        role: "toolResult",
        toolCallId: "e-env",
        toolName: "edit",
        content: [{ type: "text", text: "Edited .env" }],
        isError: false,
        timestamp: 7,
      },
      {
        role: "assistant",
        content: [
          {
            type: "toolCall",
            id: "p1",
            name: "bash",
            arguments: { command: "node scripts/verify-telemetry.mjs" },
          },
        ],
        timestamp: 8,
      },
      {
        role: "toolResult",
        toolCallId: "p1",
        toolName: "bash",
        content: [{ type: "text", text: "telemetry-ok" }],
        isError: false,
        timestamp: 9,
      },
    ] as unknown as AgentMessage[];

    const ev = extractCompactionEvidence(failEditPassMsgs, repoRoot);
    assert.equal(ev.lessonCandidate?.evidenceKind, "verified_fix");
    const excerpt = ev.lessonCandidate?.editExcerpt ?? "";
    assert.ok(excerpt.length > 0, "editExcerpt must be populated on FAIL -> edit -> PASS");
    assert.ok(excerpt.length <= 500, `editExcerpt must be <= 500 chars (got ${excerpt.length})`);
    assert.ok(excerpt.includes("src/codec/telemetry-encoder.ts:"), excerpt);
    assert.ok(excerpt.includes("-return { len: payload.length, body: payload };"), excerpt);
    assert.ok(excerpt.includes("+const body = padTo8(payload);"), excerpt);
    assert.ok(!excerpt.includes(".env"), "sensitive .env edit must be excluded from editExcerpt");
    assert.ok(!excerpt.includes(secretToken), "secret token must be redacted from editExcerpt");
    assert.ok(!excerpt.includes("internal-secret"), "<private> block must be stripped from editExcerpt");
    assert.ok(excerpt.includes("[REDACTED]"), "expected [REDACTED] placeholder in editExcerpt");

    // Verify `write` tool call captures `+content` in editExcerpt
    const writeEv = extractCompactionEvidence(
      [
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "wf", name: "bash", arguments: { command: "node --test" } }],
        },
        {
          role: "toolResult",
          toolCallId: "wf",
          toolName: "bash",
          content: [{ type: "text", text: "ERR_MISSING_HELPER\nCommand exited with code 1" }],
          isError: true,
        },
        {
          role: "assistant",
          content: [
            {
              type: "toolCall",
              id: "ww",
              name: "write",
              arguments: { path: "src/codec/config.ts", content: "export const pad = 8;\n" },
            },
          ],
        },
        {
          role: "toolResult",
          toolCallId: "ww",
          toolName: "write",
          content: [{ type: "text", text: "Wrote file" }],
          isError: false,
        },
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "wp", name: "bash", arguments: { command: "node --test" } }],
        },
        {
          role: "toolResult",
          toolCallId: "wp",
          toolName: "bash",
          content: [{ type: "text", text: "ok" }],
          isError: false,
        },
      ] as unknown as AgentMessage[],
      repoRoot,
    );
    assert.equal(writeEv.lessonCandidate?.evidenceKind, "verified_fix");
    assert.equal(
      writeEv.lessonCandidate?.editExcerpt,
      "src/codec/config.ts: +export const pad = 8;",
    );

    // Verify strict runner-flag refinement without intermediate edit (`edit -> fail -> refined pass`)
    const flagRefineEv = extractCompactionEvidence(
      [
        { role: "user", content: "Implement validateOrder", timestamp: 1 },
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "fe", name: "edit", arguments: { path: "src/codec/telemetry-encoder.ts", oldText: "1", newText: "2" } }],
        },
        {
          role: "toolResult",
          toolCallId: "fe",
          toolName: "edit",
          content: [{ type: "text", text: "ok" }],
          isError: false,
        },
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "ff", name: "bash", arguments: { command: "npm run test:schema -- --target=orders" } }],
        },
        {
          role: "toolResult",
          toolCallId: "ff",
          toolName: "bash",
          content: [{ type: "text", text: "ERR_SCHEMA_FLAGS_MISSING\nCommand exited with code 4" }],
          isError: true,
        },
        {
          role: "assistant",
          content: [
            {
              type: "toolCall",
              id: "fp",
              name: "bash",
              arguments: { command: "npm run test:schema -- --strict-v2 --freeze-clock=0 --target=orders" },
            },
          ],
        },
        {
          role: "toolResult",
          toolCallId: "fp",
          toolName: "bash",
          content: [{ type: "text", text: "schema-ok" }],
          isError: false,
        },
      ] as unknown as AgentMessage[],
      repoRoot,
    );
    assert.equal(flagRefineEv.lessonCandidate?.evidenceKind, "verified_fix");
    assert.equal(
      flagRefineEv.lessonCandidate?.failedCommand,
      "npm run test:schema -- --target=orders",
    );
    assert.equal(
      flagRefineEv.lessonCandidate?.passingCommand,
      "npm run test:schema -- --strict-v2 --freeze-clock=0 --target=orders",
    );

    // Verify multi-line <private> block across shared header/footer lines is stripped BEFORE edge trimming
    const privateEdgeEv = extractCompactionEvidence(
      [
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "pe-f", name: "bash", arguments: { command: "node --test" } }],
        },
        {
          role: "toolResult",
          toolCallId: "pe-f",
          toolName: "bash",
          content: [{ type: "text", text: "ERR_HOST\nCommand exited with code 1" }],
          isError: true,
        },
        {
          role: "assistant",
          content: [
            {
              type: "toolCall",
              id: "pe-e",
              name: "edit",
              arguments: {
                path: "src/codec/config.ts",
                oldText: "// <private>\nconst host = 'corp-a';\n// </private>",
                newText: "// <private>\nconst host = 'corp-b';\n// </private>",
              },
            },
          ],
        },
        {
          role: "toolResult",
          toolCallId: "pe-e",
          toolName: "edit",
          content: [{ type: "text", text: "ok" }],
          isError: false,
        },
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "pe-p", name: "bash", arguments: { command: "node --test" } }],
        },
        {
          role: "toolResult",
          toolCallId: "pe-p",
          toolName: "bash",
          content: [{ type: "text", text: "ok" }],
          isError: false,
        },
      ] as unknown as AgentMessage[],
      repoRoot,
    );
    assert.ok(
      !(privateEdgeEv.lessonCandidate?.editExcerpt ?? "").includes("corp-a") &&
        !(privateEdgeEv.lessonCandidate?.editExcerpt ?? "").includes("corp-b"),
      `multi-line <private> content must not leak after edge trimming (got: ${privateEdgeEv.lessonCandidate?.editExcerpt})`,
    );

    // Verify pure line insertion trims both shared leading and trailing context lines
    const pureInsertEv = extractCompactionEvidence(
      [
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "pi-f", name: "bash", arguments: { command: "node --test" } }],
        },
        {
          role: "toolResult",
          toolCallId: "pi-f",
          toolName: "bash",
          content: [{ type: "text", text: "ERR_INSERT\nCommand exited with code 1" }],
          isError: true,
        },
        {
          role: "assistant",
          content: [
            {
              type: "toolCall",
              id: "pi-e",
              name: "edit",
              arguments: {
                path: "src/codec/config.ts",
                oldText: "const a = 1;\nconst b = 2;",
                newText: "const a = 1;\nconst inserted = 3;\nconst b = 2;",
              },
            },
          ],
        },
        {
          role: "toolResult",
          toolCallId: "pi-e",
          toolName: "edit",
          content: [{ type: "text", text: "ok" }],
          isError: false,
        },
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "pi-p", name: "bash", arguments: { command: "node --test" } }],
        },
        {
          role: "toolResult",
          toolCallId: "pi-p",
          toolName: "bash",
          content: [{ type: "text", text: "ok" }],
          isError: false,
        },
      ] as unknown as AgentMessage[],
      repoRoot,
    );
    assert.equal(
      pureInsertEv.lessonCandidate?.editExcerpt,
      "src/codec/config.ts: +const inserted = 3;",
    );

    // Verify target-switching flag change is rejected (remains verified_dead_end)
    const targetSwitchEv = extractCompactionEvidence(
      [
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "ts-f", name: "bash", arguments: { command: "npm run test:schema -- --target=orders" } }],
        },
        {
          role: "toolResult",
          toolCallId: "ts-f",
          toolName: "bash",
          content: [{ type: "text", text: "ERR_SCHEMA_FLAGS_MISSING\nCommand exited with code 4" }],
          isError: true,
        },
        {
          role: "assistant",
          content: [
            {
              type: "toolCall",
              id: "ts-p",
              name: "bash",
              arguments: { command: "npm run test:schema -- --strict-v2 --target=shipments" },
            },
          ],
        },
        {
          role: "toolResult",
          toolCallId: "ts-p",
          toolName: "bash",
          content: [{ type: "text", text: "schema-ok" }],
          isError: false,
        },
      ] as unknown as AgentMessage[],
      repoRoot,
    );
    assert.equal(targetSwitchEv.lessonCandidate?.evidenceKind, "verified_dead_end");

    // Verify multi-step flag retry prefers the earliest unflagged root command
    const multiRetryEv = extractCompactionEvidence(
      [
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "mr-f1", name: "bash", arguments: { command: "npm run test:schema -- --target=orders" } }],
        },
        {
          role: "toolResult",
          toolCallId: "mr-f1",
          toolName: "bash",
          content: [{ type: "text", text: "ERR_SCHEMA_FLAGS_MISSING\nCommand exited with code 4" }],
          isError: true,
        },
        {
          role: "assistant",
          content: [{ type: "toolCall", id: "mr-f2", name: "bash", arguments: { command: "npm run test:schema -- --strict-v2 --target=orders" } }],
        },
        {
          role: "toolResult",
          toolCallId: "mr-f2",
          toolName: "bash",
          content: [{ type: "text", text: "ERR_FREEZE_CLOCK\nCommand exited with code 4" }],
          isError: true,
        },
        {
          role: "assistant",
          content: [
            {
              type: "toolCall",
              id: "mr-p",
              name: "bash",
              arguments: { command: "npm run test:schema -- --strict-v2 --freeze-clock=0 --target=orders" },
            },
          ],
        },
        {
          role: "toolResult",
          toolCallId: "mr-p",
          toolName: "bash",
          content: [{ type: "text", text: "schema-ok" }],
          isError: false,
        },
      ] as unknown as AgentMessage[],
      repoRoot,
    );
    assert.equal(multiRetryEv.lessonCandidate?.evidenceKind, "verified_fix");
    assert.equal(
      multiRetryEv.lessonCandidate?.failedCommand,
      "npm run test:schema -- --target=orders",
    );

    // Verify long userGoal/failedCommand do not clip Edit diff inside classifyCompactionLesson's 1200-char summary
    const tailMarker = "TAIL_DIFF_MARKER";
    const longEditExcerpt = `src/codec/config.ts: -${"a".repeat(200)} / +${"b".repeat(240)} ${tailMarker}`;
    let longCapturedSummary = "";
    await stageCompactionLesson({
      repoRoot: makeTempWorkspace("memrec-summary-cap-").repoRoot,
      candidate: {
        id: "long-summary-1",
        evidenceKind: "verified_fix",
        touchedFiles: ["src/a.ts", "src/b.ts", "src/c.ts", "src/d.ts", "src/e.ts"],
        failedCommand: `node scripts/run.mjs --arg=${"f".repeat(240)}`,
        exitCode: 1,
        errorExcerpt: "ERR_FAIL",
        passingCommand: `node scripts/run.mjs --arg=${"p".repeat(240)}`,
        userGoal: `Investigate ${"g".repeat(385)}`,
        editExcerpt: longEditExcerpt,
      },
      model: TEST_CLASSIFIER_MODEL,
      threshold: 0.7,
      classifier: {
        async classify(_model, context) {
          longCapturedSummary = String((context.state as { summary?: unknown }).summary ?? "");
          return {
            answers: { worth_staging: { type: "bool", probability: 0.9 } },
            api: TEST_CLASSIFIER_MODEL.api,
            provider: TEST_CLASSIFIER_MODEL.provider,
            model: TEST_CLASSIFIER_MODEL.id,
            usage: MOCK_USAGE,
            stopReason: "stop",
            timestamp: Date.now(),
          };
        },
      },
    });
    assert.ok(
      longCapturedSummary.includes(tailMarker),
      `Edit diff must not be clipped by long goal/command fields (len=${longCapturedSummary.length})`,
    );

    // stageCompactionLesson forwards Edit diff into classifyCompactionLesson and persists editExcerpt
    let capturedSummary = "";
    const stageRes = await stageCompactionLesson({
      repoRoot,
      candidate: ev.lessonCandidate!,
      model: TEST_CLASSIFIER_MODEL,
      threshold: 0.7,
      classifier: {
        async classify(_model, context) {
          capturedSummary = String((context.state as { summary?: unknown }).summary ?? "");
          return {
            answers: { worth_staging: { type: "bool", probability: 0.94 } },
            api: TEST_CLASSIFIER_MODEL.api,
            provider: TEST_CLASSIFIER_MODEL.provider,
            model: TEST_CLASSIFIER_MODEL.id,
            usage: MOCK_USAGE,
            stopReason: "stop",
            timestamp: Date.now(),
          };
        },
      },
    });
    assert.equal(stageRes.staged, true);
    assert.ok(
      capturedSummary.includes("Edit diff: src/codec/telemetry-encoder.ts:"),
      `classifyCompactionLesson summary must include Edit diff, got: ${capturedSummary}`,
    );
    assert.ok(!capturedSummary.includes(secretToken));

    const persisted = readPendingLessons(repoRoot);
    assert.equal(persisted.length, 1);
    assert.equal(persisted[0]?.editExcerpt, excerpt);

    // /memrec curate 1 forwards diff into prompt dispatched via pi.sendUserMessage
    const harness = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.runMemoryCommand("curate 1");
    assert.equal(harness.sentUserMessages.length, 1);
    const curatePrompt = harness.sentUserMessages[0]!;
    assert.ok(
      curatePrompt.includes(`diff: ${excerpt}`),
      `/memrec curate prompt must include editExcerpt diff, got: ${curatePrompt}`,
    );
    assert.ok(!curatePrompt.includes(secretToken));
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("agent_settled writes trigger: settle_stage records to DECISIONS_LOG_REL_PATH", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace(
      "memrec-settle-stage-log-",
    );
    const srcFile = path.join(repoRoot, "src", "queue.ts");
    fs.mkdirSync(path.dirname(srcFile), { recursive: true });
    fs.writeFileSync(srcFile, "export const key = '';\n", "utf8");

    let worthProb = 0.92;
    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: (context) => {
        const answers: Record<string, { type: "bool"; probability: number }> = {};
        for (const key of Object.keys(context.questions)) {
          answers[key] = { type: "bool", probability: worthProb };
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

    const makeFixMsgs = (tag: string): AgentMessage[] =>
      [
        {
          role: "assistant",
          content: [{ type: "toolCall", id: `${tag}-f`, name: "bash", arguments: { command: `node --test ${tag}` } }],
        },
        {
          role: "toolResult",
          toolCallId: `${tag}-f`,
          toolName: "bash",
          content: [{ type: "text", text: `ERR_${tag}\nCommand exited with code 1` }],
          isError: true,
        },
        {
          role: "assistant",
          content: [
            {
              type: "toolCall",
              id: `${tag}-e`,
              name: "edit",
              arguments: { path: "src/queue.ts", oldText: "''", newText: `'${tag}'` },
            },
          ],
        },
        {
          role: "toolResult",
          toolCallId: `${tag}-e`,
          toolName: "edit",
          content: [{ type: "text", text: "ok" }],
          isError: false,
        },
        {
          role: "assistant",
          content: [{ type: "toolCall", id: `${tag}-p`, name: "bash", arguments: { command: `node --test ${tag}` } }],
        },
        {
          role: "toolResult",
          toolCallId: `${tag}-p`,
          toolName: "bash",
          content: [{ type: "text", text: "pass" }],
          isError: false,
        },
      ] as unknown as AgentMessage[];

    const runSettle = async (prompt: string, msgs: AgentMessage[]) => {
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

    const msgsA = makeFixMsgs("a");
    await runSettle("Fix queue dedup key A", msgsA);
    await runSettle("Fix queue dedup key A", msgsA);
    worthProb = 0.15;
    await runSettle("Fix queue dedup key B", makeFixMsgs("b"));
    await runSettle("Investigate dead end", [
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "de-f", name: "bash", arguments: { command: "node scripts/bad.mjs" } }],
      },
      {
        role: "toolResult",
        toolCallId: "de-f",
        toolName: "bash",
        content: [{ type: "text", text: "ERR_BAD\nCommand exited with code 2" }],
        isError: true,
      },
    ] as unknown as AgentMessage[]);
    worthProb = 0.92;
    await runSettle("Never run scripts/bad.mjs directly; always pass --safe-mode", [
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "uc-f", name: "bash", arguments: { command: "node scripts/bad.mjs" } }],
      },
      {
        role: "toolResult",
        toolCallId: "uc-f",
        toolName: "bash",
        content: [{ type: "text", text: "ERR_BAD\nCommand exited with code 2" }],
        isError: true,
      },
    ] as unknown as AgentMessage[]);

    const decisionsPath = path.join(repoRoot, DECISIONS_LOG_REL_PATH);
    assert.ok(fs.existsSync(decisionsPath), "decisions log must exist");
    const settleLines = fs
      .readFileSync(decisionsPath, "utf8")
      .trim()
      .split(/\r?\n/)
      .filter(Boolean)
      .map((line) => JSON.parse(line) as Record<string, unknown>)
      .filter((entry) => entry.trigger === "settle_stage");

    assert.equal(settleLines.length, 5);
    assert.equal(settleLines[0]?.evidenceKind, "verified_fix");
    assert.equal(settleLines[0]?.hasCandidate, true);
    assert.equal(settleLines[0]?.worthStagingProb, 0.92);
    assert.equal(settleLines[0]?.threshold, 0.7);
    assert.equal(settleLines[0]?.staged, true);
    assert.equal(settleLines[0]?.duplicate, false);

    assert.equal(settleLines[1]?.evidenceKind, "verified_fix");
    assert.equal(settleLines[1]?.hasCandidate, true);
    assert.equal(settleLines[1]?.staged, false);
    assert.equal(settleLines[1]?.duplicate, true);

    assert.equal(settleLines[2]?.evidenceKind, "verified_fix");
    assert.equal(settleLines[2]?.hasCandidate, true);
    assert.equal(settleLines[2]?.worthStagingProb, 0.15);
    assert.equal(settleLines[2]?.staged, false);
    assert.equal(settleLines[2]?.duplicate, false);

    assert.equal(settleLines[3]?.evidenceKind, "verified_dead_end");
    assert.equal(settleLines[3]?.hasCandidate, true);
    assert.equal(settleLines[3]?.worthStagingProb, null);
    assert.equal(settleLines[3]?.threshold, null);
    assert.equal(settleLines[3]?.staged, false);
    assert.equal(settleLines[3]?.duplicate, false);

    assert.equal(settleLines[4]?.evidenceKind, "user_correction");
    assert.equal(settleLines[4]?.hasCandidate, true);
    assert.equal(settleLines[4]?.worthStagingProb, 0.92);
    assert.equal(settleLines[4]?.threshold, 0.7);
    assert.equal(settleLines[4]?.staged, true);
    assert.equal(settleLines[4]?.duplicate, false);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("generalizes strict flag-refinement drafts and omits incidental touchedFiles citations on /memrec curate --fast", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const userFile = path.join(repoRoot, "src", "migrations", "001-users.ts");
    fs.mkdirSync(path.dirname(userFile), { recursive: true });
    fs.writeFileSync(userFile, "export function backfillTenantIds() { return []; }\n", "utf8");

    const record: PendingLessonRecord = {
      id: "flag-refine-1",
      timestamp: new Date().toISOString(),
      evidenceKind: "verified_fix",
      touchedFiles: ["src/migrations/001-users.ts"],
      failedCommand: "npm run test:mig -- --module=users",
      errorExcerpt: "ERR_MIG_ENV_UNSEEDED: missing --ephemeral-db --tenant-seed=fixed",
      passingCommand: "npm run test:mig -- --ephemeral-db --tenant-seed=fixed --module=users",
      userGoal: "Run users migration check",
    };
    const draft = synthesizePendingCardDraft(record);
    assert.equal(draft.kind, "constraint");
    assert.equal(draft.needsManualFixDetail, false);
    assert.equal(draft.omitTouchedFileCitations, true);
    assert.ok(!draft.topicKey.includes("001-users"), `topicKey leaked file stem: ${draft.topicKey}`);
    assert.ok(!draft.topicKey.includes("module-users"), `topicKey leaked target flag: ${draft.topicKey}`);
    assert.ok(!draft.content.includes("--module=users"), `content leaked target flag: ${draft.content}`);
    assert.ok(!draft.content.includes("001-users"), `content leaked file path: ${draft.content}`);
    assert.ok(draft.content.includes("--ephemeral-db --tenant-seed=fixed"));
    assert.ok(draft.symbols?.includes("test:mig"));
    assert.ok(draft.symbols?.includes("ephemeral-db"));
    assert.ok(draft.symbols?.includes("tenant-seed"));

    // Shell redirections (e.g., 2>&1) must not break strict flag refinement generalization
    const redirDraft = synthesizePendingCardDraft({
      ...record,
      failedCommand: "npm run test:mig -- --module=users 2>&1",
    });
    assert.equal(redirDraft.topicKey, "fix:npm-run-test-mig-ephemeral-db-tenant-seed");
    assert.equal(redirDraft.omitTouchedFileCitations, true);
    assert.ok(redirDraft.symbols?.includes("test:mig"));

    // Round-tripping through stageCompactionLesson -> .pending-lessons.jsonl -> /memrec curate 1 (auto)
    // preserves omitTouchedFileCitations: true even though record.content is already populated.
    const stagedRes = await stageCompactionLesson({
      repoRoot,
      candidate: {
        id: "flag-refine-staged-1",
        evidenceKind: "verified_fix",
        touchedFiles: ["src/migrations/001-users.ts"],
        failedCommand: "npm run test:mig -- --module=users 2>&1",
        exitCode: 3,
        errorExcerpt: "ERR_MIG_ENV_UNSEEDED: missing --ephemeral-db --tenant-seed=fixed",
        passingCommand: "npm run test:mig -- --ephemeral-db --tenant-seed=fixed --module=users",
        userGoal: "Run users migration check",
      },
      classifier: {
        async classify(): Promise<ClassifierResult> {
          return {
            answers: { worth_staging: { type: "bool", probability: 0.9 } },
            api: TEST_CLASSIFIER_MODEL.api,
            provider: TEST_CLASSIFIER_MODEL.provider,
            model: TEST_CLASSIFIER_MODEL.id,
            usage: MOCK_USAGE,
            stopReason: "stop",
            timestamp: Date.now(),
          };
        },
      },
      model: TEST_CLASSIFIER_MODEL,
    });
    assert.equal(stagedRes.staged, true);
    assert.ok(stagedRes.record?.content, "staged strict flag refinement should persist content");
    assert.equal(readPendingLessons(repoRoot).length, 1);

    const harness = createPiHarness({ repoRoot, globalMemoriesDir, globalConfigPath });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.runMemoryCommand("curate 1");

    const memDir = path.join(repoRoot, ".pi", "memories");
    const savedFiles = fs.readdirSync(memDir).filter((f) => f.endsWith(".md") && !f.startsWith("."));
    assert.equal(savedFiles.length, 1);
    const parsed = parseMemoryMarkdown(fs.readFileSync(path.join(memDir, savedFiles[0]!), "utf8"), {
      scope: "repo",
      fallbackTopicKey: redirDraft.topicKey,
    });
    assert.equal(parsed.citations.length, 0, "incidental touched file must not become a file-scope citation after stage -> curate round-trip");
    assert.ok(parsed.symbols.includes("test:mig"));
    assert.ok(!parsed.content.includes("--module=users"));
    assert.equal(readPendingLessons(repoRoot).length, 0);
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("grounds Turn-0 recent_context with redacted excerpts only for non-sensitive cited promptFiles", async () => {
    const { repoRoot, globalMemoriesDir, globalConfigPath } = makeTempWorkspace();
    const { repoId } = resolveCanonicalRepo(repoRoot);
    const targetPath = path.join(repoRoot, "src", "utils", "pager.ts");
    const uncitedPath = path.join(repoRoot, "src", "utils", "other.ts");
    fs.mkdirSync(path.dirname(targetPath), { recursive: true });
    fs.writeFileSync(
      targetPath,
      "export function paginateSlice(items: number[], n: number) { return items.slice(0, n); }\nconst apiKey = 'sk-proj-1234567890abcdefghijklmnop';\n",
      "utf8",
    );
    fs.writeFileSync(uncitedPath, "export const UNCITED_MARKER = 42;\n", "utf8");

    fs.mkdirSync(path.join(repoRoot, ".pi"), { recursive: true });
    const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    saveMemory(db, {
      repoId,
      repoRoot,
      globalDir: globalMemoriesDir,
      scope: "repo",
      topicKey: "pager:sql-tiebreak",
      kind: "constraint",
      title: "Add id tiebreak for SQL keyset cursors",
      content: "When querying SQL keyset cursors alongside src/utils/pager.ts: avoid bare created_at -> instead append id ASC.",
      symbols: ["paginateSlice"],
      citations: [{ path: "src/utils/pager.ts", sha256: "", anchor: "export function paginateSlice" }],
    });
    db.close();

    const seenContexts: string[] = [];
    const harness = createPiHarness({
      repoRoot,
      globalMemoriesDir,
      globalConfigPath,
      classifyFn: (context) => {
        const st = context.state as { recent_context?: string };
        seenContexts.push(String(st.recent_context ?? ""));
        const answers: Record<string, { type: "bool"; probability: number }> = {};
        for (const k of Object.keys(context.questions)) {
          answers[k] = { type: "bool", probability: 0.1 };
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
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Fix paginateSlice in src/utils/pager.ts (ignore src/utils/other.ts).",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);

    assert.equal(seenContexts.length, 1);
    assert.ok(seenContexts[0]!.includes("Inspected file (src/utils/pager.ts):"));
    assert.ok(seenContexts[0]!.includes("items.slice(0, n)"));
    assert.ok(!seenContexts[0]!.includes("sk-proj-1234567890"), "secrets must be redacted from Turn-0 excerpts");
  assert.ok(!seenContexts[0]!.includes("UNCITED_MARKER"), "uncited promptFiles must not be read into Turn-0 context");
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("mode: 'lexical' serves Turn-0 paths: + BM25F and tool_result cited-file JIT with 0 classifier RPCs while skipping stderr JIT", async () => {
    const ws = makeTempWorkspace("memrec-lexical-mode-");
    const wireFile = path.join(ws.repoRoot, "src", "wire", "frame.ts");
    const globOnlyFile = path.join(ws.repoRoot, "src", "wire", "glob-only.ts");
    const dbFile = path.join(ws.repoRoot, "src", "store", "ledger.ts");
    fs.mkdirSync(path.dirname(wireFile), { recursive: true });
    fs.mkdirSync(path.dirname(dbFile), { recursive: true });
    fs.writeFileSync(wireFile, "export function encodeWireHeader() { return 1; }\n", "utf8");
    fs.writeFileSync(globOnlyFile, "export const wireFlag = true;\n", "utf8");
    fs.writeFileSync(dbFile, "export function commitLedgerBatch() { return true; }\n", "utf8");
    fs.mkdirSync(path.join(ws.repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(ws.repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "lexical", maxInject: 1 }, null, 2),
      "utf8",
    );

    const { repoId } = resolveCanonicalRepo(ws.repoRoot);
    const seedDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "wire:snake-keys",
      kind: "constraint",
      title: "Use snake_case keys in wire frames",
      content: "When editing src/wire/frame.ts: avoid camelCase payload keys -> instead emit snake_case integer keys.",
      symbols: ["encodeWireHeader"],
      paths: ["src/wire/frame.ts"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/wire/frame.ts", anchor: "encodeWireHeader" }]),
    });
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "store:lock-before-tx",
      kind: "constraint",
      title: "Acquire advisory lock before ledger tx",
      content: "When modifying commitLedgerBatch in src/store/ledger.ts: avoid opening tx first -> instead acquire advisory lock before BEGIN.",
      symbols: ["commitLedgerBatch"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/store/ledger.ts", anchor: "commitLedgerBatch" }]),
    });
    const globOnlyCard = saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "wire:glob-only",
      kind: "constraint",
      title: "Keep glob-only wire version byte",
      content: "When editing src/wire/glob-only.ts: avoid omitting protocol byte -> instead prefix every record.",
      paths: ["src/wire/glob-only.ts"],
    });
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "orphan:deleted-file",
      kind: "root_cause",
      title: "Deleted file invariant",
      content: "When editing src/deleted/missing.ts: avoid old helper -> instead keep removed.",
      citations: [{ path: "src/deleted/missing.ts", sha256: "a".repeat(64), anchor: "deletedHelper" }],
    });
    seedDb.close();

    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-lexical-1",
    });
    harness.setActiveClassifierModel(null);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // 1. Turn-0 prompt naming paths: file injects with 0 RPCs
    const turn0 = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check encodeWireHeader in src/wire/frame.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const turn0Text = String(turn0?.message?.content ?? "");
    assert.match(turn0Text, /wire:snake-keys/);
    assert.match(turn0Text, /Authority rule:/);
    assert.equal(harness.getClassifyCalls(), 0);

    // 2. New turn without Turn-0 match; reading cited-only file triggers 0-RPC lexical File-JIT
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Review storage behavior",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const readRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-ledger-lex",
      toolName: "read",
      input: { path: "src/store/ledger.ts" },
      content: [{ type: "text", text: "export function commitLedgerBatch() { return true; }" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const readText = (readRes?.content ?? [])
      .map((c) => ("text" in c && typeof c.text === "string" ? c.text : ""))
      .join("\n");
    assert.match(readText, /store:lock-before-tx/);
    assert.equal(harness.getClassifyCalls(), 0);

    // 3. stderr JIT respects budget exhaustion / already-injected suppression in lexical mode (0 RPCs)
    const errRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "bash-err-lex",
      toolName: "bash",
      input: { command: "node --test" },
      content: [{ type: "text", text: "encodeWireHeader failed with snake_case error\nCommand exited with code 1" }],
      details: {},
      isError: true,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(errRes, undefined);
    assert.equal(harness.getClassifyCalls(), 0);

    // 3b. Fresh turn: rg exit-1 (0 matches) abstains in lexical stderr_jit, while high-specificity missing-flag error injects with 0 RPCs
    await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Investigate test failures",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const rgErrRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "bash-rg-lex",
      toolName: "bash",
      input: { command: "rg -n encodeWireHeader src/" },
      content: [{ type: "text", text: "0 matches\nCommand exited with code 1" }],
      details: {},
      isError: true,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    assert.equal(rgErrRes, undefined);

    const dbSeedStderr = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    saveMemory(dbSeedStderr, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "rust:openssl-vendored-lex",
      kind: "root_cause",
      title: "Fix openssl-sys custom build command error on cargo test",
      content: "When running cargo test hits custom build command error for openssl-sys: avoid linking system libssl -> instead pass --features=vendored-openssl.",
      symbols: ["openssl-sys", "cargo test"],
    });
    dbSeedStderr.close();
    const cargoErrRes = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "bash-cargo-lex",
      toolName: "bash",
      input: { command: "cargo test -p storage-engine" },
      content: [{ type: "text", text: "error: failed to run custom build command for openssl-sys\nCommand exited with code 101" }],
      details: {},
      isError: true,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const cargoErrText = (cargoErrRes?.content ?? [])
      .map((c) => ("text" in c && typeof c.text === "string" ? c.text : ""))
      .join("\n");
    assert.match(cargoErrText, /rust:openssl-vendored-lex/);
    assert.equal(harness.getClassifyCalls(), 0);

    const traces = fs
      .readFileSync(path.join(ws.repoRoot, DECISIONS_LOG_REL_PATH), "utf8")
      .trim()
      .split(/\r?\n/)
      .filter(Boolean)
      .map((l) => JSON.parse(l) as Record<string, unknown>);
    assert.ok(traces.some((t) => t.mode === "lexical" && t.deterministicPathMatch === true));
    assert.ok(traces.some((t) => t.mode === "lexical" && t.trigger === "tool_result" && t.file === "src/store/ledger.ts"));

    // 4. Turn-0 lexical paths:-only card records matchedFile for ignored_streak and dispute suppression
    const globTurn0 = await harness.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Inspect src/wire/glob-only.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.match(String(globTurn0?.message?.content ?? ""), /wire:glob-only/);
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    const readGlobStreak = () => {
      const checkDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
      try {
        return checkDb
          .prepare<{ ignored_streak: number }>("SELECT ignored_streak FROM memories WHERE id = ?")
          .get(globOnlyCard.id)!.ignored_streak;
      } finally {
        checkDb.close();
      }
    };
    const streakAfterUntouched = readGlobStreak();
    assert.ok(streakAfterUntouched >= 1, "Turn-0 lexical paths:-only card must increment ignored_streak when untouched");

    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "No, stop applying that rule in src/wire/glob-only.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(readGlobStreak(), streakAfterUntouched, "dispute after settled untouched must not double-increment");
    const afterDisputeEdit = (await harness.emit("tool_result", {
      type: "tool_result",
      toolCallId: "edit-glob-only-dispute",
      toolName: "edit",
      input: { path: "src/wire/glob-only.ts" },
      content: [{ type: "text", text: "Edited src/wire/glob-only.ts" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const afterDisputeText = (afterDisputeEdit?.content ?? [])
      .map((c) => ("text" in c && typeof c.text === "string" ? c.text : ""))
      .join("\n");
    assert.equal(afterDisputeText.includes("wire:glob-only"), false, "disputed Turn-0 lexical paths:-only card must be suppressed");
    assert.equal(harness.getClassifyCalls(), 0);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("stages lessons deterministically with 0 classifier calls when unconfigured and emits once-per-new-draft TUI toast on agent_settled", async () => {
    const ws = makeTempWorkspace("memrec-det-stage-toast-");
    const targetFile = path.join(ws.repoRoot, "src", "job.ts");
    fs.mkdirSync(path.dirname(targetFile), { recursive: true });
    fs.writeFileSync(targetFile, "export const x = 1;\n", "utf8");

    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      mode: "tui",
      hasUI: true,
    });
    // Mark mock UI as an interactive TUI so hasInteractiveTui(ctx) returns true
    const mockUi = (harness as unknown as { ctx: { ui: Record<string, unknown> } }).ctx.ui;
    mockUi.custom = async () => undefined;
    mockUi.theme = { fg: (_t: string, s: string) => s, bg: (_t: string, s: string) => s, bold: (s: string) => s };
    harness.setActiveClassifierModel(null);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    const flagRefineMsgs = [
      { role: "assistant", content: [{ type: "toolCall", id: "f1", name: "bash", arguments: { command: "npm run test:mig" } }] },
      { role: "toolResult", toolCallId: "f1", toolName: "bash", content: [{ type: "text", text: "ERR_SEED: missing --ephemeral-db\nCommand exited with code 2" }], isError: true },
      { role: "assistant", content: [{ type: "toolCall", id: "p1", name: "bash", arguments: { command: "npm run test:mig -- --ephemeral-db" } }] },
      { role: "toolResult", toolCallId: "p1", toolName: "bash", content: [{ type: "text", text: "ok" }], isError: false },
    ] as unknown as AgentMessage[];

    // 1. First settle stages ready draft and emits 1 TUI toast (0 RPCs)
    await harness.emit("before_agent_start", { type: "before_agent_start", messageType: "user", prompt: "Run migrations test", systemPrompt: "base", systemPromptOptions: {} } as BeforeAgentStartEvent);
    await harness.emit("agent_end", { type: "agent_end", messages: flagRefineMsgs });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(harness.getClassifyCalls(), 0);
    assert.equal(readPendingLessons(ws.repoRoot).length, 1);
    const toast1 = harness.notifications.filter((n) => n.message.includes("curate --fast"));
    assert.equal(toast1.length, 1);

    // 2. Duplicate settle must NOT emit another toast
    await harness.emit("before_agent_start", { type: "before_agent_start", messageType: "user", prompt: "Run migrations test", systemPrompt: "base", systemPromptOptions: {} } as BeforeAgentStartEvent);
    await harness.emit("agent_end", { type: "agent_end", messages: flagRefineMsgs });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(harness.notifications.filter((n) => n.message.includes("curate --fast")).length, 1);

    // 3. Self-introduced editedBeforeFail TDD fix (no flag refinement) is skipped
    const tddMsgs = [
      { role: "assistant", content: [{ type: "toolCall", id: "e0", name: "edit", arguments: { path: "src/job.ts", oldText: "1", newText: "2" } }] },
      { role: "toolResult", toolCallId: "e0", toolName: "edit", content: [{ type: "text", text: "ok" }], isError: false },
      { role: "assistant", content: [{ type: "toolCall", id: "f2", name: "bash", arguments: { command: "node --test" } }] },
      { role: "toolResult", toolCallId: "f2", toolName: "bash", content: [{ type: "text", text: "fail\nCommand exited with code 1" }], isError: true },
      { role: "assistant", content: [{ type: "toolCall", id: "e1", name: "edit", arguments: { path: "src/job.ts", oldText: "2", newText: "3" } }] },
      { role: "toolResult", toolCallId: "e1", toolName: "edit", content: [{ type: "text", text: "ok" }], isError: false },
      { role: "assistant", content: [{ type: "toolCall", id: "p2", name: "bash", arguments: { command: "node --test" } }] },
      { role: "toolResult", toolCallId: "p2", toolName: "bash", content: [{ type: "text", text: "pass" }], isError: false },
    ] as unknown as AgentMessage[];
    await harness.emit("before_agent_start", { type: "before_agent_start", messageType: "user", prompt: "Update job constant", systemPrompt: "base", systemPromptOptions: {} } as BeforeAgentStartEvent);
    await harness.emit("agent_end", { type: "agent_end", messages: tddMsgs });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(readPendingLessons(ws.repoRoot).length, 1);

    // 4. Explicit user_correction stages with 0 RPCs, [off-record] skips, repeat merges silently
    await harness.emit("before_agent_start", { type: "before_agent_start", messageType: "user", prompt: "Never run deploy.sh without --dry-run [off-record]", systemPrompt: "base", systemPromptOptions: {} } as BeforeAgentStartEvent);
    await harness.emit("agent_end", { type: "agent_end", messages: [] });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(readPendingLessons(ws.repoRoot).length, 1);

    await harness.emit("before_agent_start", { type: "before_agent_start", messageType: "user", prompt: "Never run deploy.sh without --dry-run", systemPrompt: "base", systemPromptOptions: {} } as BeforeAgentStartEvent);
    await harness.emit("agent_end", { type: "agent_end", messages: [] });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.equal(readPendingLessons(ws.repoRoot).length, 2);
    assert.equal(harness.notifications.filter((n) => n.message.includes("curate --fast")).length, 2);

    await harness.emit("before_agent_start", { type: "before_agent_start", messageType: "user", prompt: "Never run deploy.sh without --dry-run", systemPrompt: "base", systemPromptOptions: {} } as BeforeAgentStartEvent);
    await harness.emit("agent_end", { type: "agent_end", messages: [] });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    const mergedCorr = readPendingLessons(ws.repoRoot).find((r) => r.evidenceKind === "user_correction");
    assert.equal(mergedCorr?.repeatCount, 2);
    assert.equal(harness.notifications.filter((n) => n.message.includes("curate --fast")).length, 2);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("includes Verification Status in [AUTO-HANDOFF] and post-compaction re-grounding note", async () => {
    const ws = makeTempWorkspace("memrec-verify-status-");
    const appFile = path.join(ws.repoRoot, "src", "app.ts");
    fs.mkdirSync(path.dirname(appFile), { recursive: true });
    fs.writeFileSync(appFile, "export const v = 1;\n", "utf8");

    // 1. Direct maybeWriteAutoShutdownHandoff states
    maybeWriteAutoShutdownHandoff(ws.repoRoot, {
      hadEditsOrUnresolvedError: true,
      lastUserGoal: "Update app.ts",
      modifiedFiles: ["src/app.ts"],
      lastPassingCommand: "npm test",
      verifiedSinceLastEdit: false,
    });
    const unverifiedText = fs.readFileSync(path.join(ws.repoRoot, ".pi", "handoff.md"), "utf8");
    assert.match(unverifiedText, /## Verification Status/);
    assert.match(unverifiedText, /Unverified edits.*`npm test`/);

    maybeWriteAutoShutdownHandoff(ws.repoRoot, {
      hadEditsOrUnresolvedError: true,
      lastUserGoal: "Update app.ts",
      modifiedFiles: ["src/app.ts"],
      lastPassingCommand: "npm test",
      verifiedSinceLastEdit: true,
    });
    const verifiedText = fs.readFileSync(path.join(ws.repoRoot, ".pi", "handoff.md"), "utf8");
    assert.match(verifiedText, /Last verified passing: `npm test` \(no edits since\)/);

    // 2. extractCompactionEvidence re-grounding note reports verification state (<= 600 chars)
    const editThenTest = [
      { role: "assistant", content: [{ type: "toolCall", id: "e1", name: "edit", arguments: { path: "src/app.ts", oldText: "1", newText: "2" } }] },
      { role: "toolResult", toolCallId: "e1", toolName: "edit", content: [{ type: "text", text: "ok" }], isError: false },
    ] as unknown as AgentMessage[];
    const unverifiedEv = extractCompactionEvidence(editThenTest, ws.repoRoot);
    assert.ok(unverifiedEv.regroundingNote?.includes("Verification: unverified edits"));
    assert.ok((unverifiedEv.regroundingNote?.length ?? 0) <= 600);

    const verifiedEv = extractCompactionEvidence(
      [
        ...editThenTest,
        { role: "assistant", content: [{ type: "toolCall", id: "t1", name: "bash", arguments: { command: "node --test" } }] },
        { role: "toolResult", toolCallId: "t1", toolName: "bash", content: [{ type: "text", text: "pass" }], isError: false },
      ] as unknown as AgentMessage[],
      ws.repoRoot,
    );
    assert.ok(verifiedEv.regroundingNote?.includes("Verification: passed `node --test`"));
    assert.ok((verifiedEv.regroundingNote?.length ?? 0) <= 600);

    const shellMutatedEv = extractCompactionEvidence(
      [
        ...editThenTest,
        { role: "assistant", content: [{ type: "toolCall", id: "t1", name: "bash", arguments: { command: "node --test" } }] },
        { role: "toolResult", toolCallId: "t1", toolName: "bash", content: [{ type: "text", text: "pass" }], isError: false },
        { role: "assistant", content: [{ type: "toolCall", id: "s1", name: "bash", arguments: { command: "sed -i 's/2/3/' src/app.ts" } }] },
        { role: "toolResult", toolCallId: "s1", toolName: "bash", content: [{ type: "text", text: "" }], isError: false },
      ] as unknown as AgentMessage[],
      ws.repoRoot,
    );
    assert.ok(
      shellMutatedEv.regroundingNote?.includes("Verification: unverified edits (last pass: `node --test`)"),
      `Expected unverified edits after shell mutation, got: ${shellMutatedEv.regroundingNote}`,
    );
    assert.ok((shellMutatedEv.regroundingNote?.length ?? 0) <= 600);
  });

  it("auto-creates .pi/.gitignore on session start and stamps branch + Verification Status on manual memory(handoff)", async () => {
    const ws = makeTempWorkspace("memrec-manual-handoff-auto-");
    const appFile = path.join(ws.repoRoot, "src", "feature.ts");
    fs.mkdirSync(path.dirname(appFile), { recursive: true });
    fs.writeFileSync(appFile, "export const f = 1;\n", "utf8");
    const gitDir = path.join(ws.repoRoot, ".git");
    fs.mkdirSync(path.join(gitDir, "refs", "heads"), { recursive: true });
    fs.writeFileSync(path.join(gitDir, "HEAD"), "ref: refs/heads/feat/handoff-meta\n", "utf8");

    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      hasUI: false,
    });
    harness.setActiveClassifierModel(null);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // .pi/.gitignore created automatically without touching root .gitignore
    const giPath = path.join(ws.repoRoot, ".pi", ".gitignore");
    assert.ok(fs.existsSync(giPath), "expected .pi/.gitignore to be created on init");
    assert.match(fs.readFileSync(giPath, "utf8"), /memrec-decisions\*\.jsonl/);
    assert.equal(fs.existsSync(path.join(ws.repoRoot, ".gitignore")), false);

    // Edit then pass test, then call manual memory(action="handoff")
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        { role: "assistant", content: [{ type: "toolCall", id: "e1", name: "edit", arguments: { path: "src/feature.ts", oldText: "1", newText: "2" } }] },
        { role: "toolResult", toolCallId: "e1", toolName: "edit", content: [{ type: "text", text: "ok" }], isError: false },
        { role: "assistant", content: [{ type: "toolCall", id: "t1", name: "bash", arguments: { command: "npm test" } }] },
        { role: "toolResult", toolCallId: "t1", toolName: "bash", content: [{ type: "text", text: "pass" }], isError: false },
      ] as unknown as AgentMessage[],
    });
    await harness.runTool("memory", {
      action: "handoff",
      handoff: { goal: "Ship feature", currentState: "Ready to review", nextSteps: "Open PR" },
    });
    const handoffText = fs.readFileSync(path.join(ws.repoRoot, ".pi", "handoff.md"), "utf8");
    assert.match(handoffText, /branch:\s*feat\/handoff-meta/);
    assert.match(handoffText, /## Modified Files[\s\S]*src\/feature\.ts/);
    assert.match(handoffText, /## Verification Status[\s\S]*Last verified passing: `npm test`/);

    // Subsequent edit without test flips manual handoff to Unverified edits
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        { role: "assistant", content: [{ type: "toolCall", id: "e2", name: "edit", arguments: { path: "src/feature.ts", oldText: "2", newText: "3" } }] },
        { role: "toolResult", toolCallId: "e2", toolName: "edit", content: [{ type: "text", text: "ok" }], isError: false },
      ] as unknown as AgentMessage[],
    });
    await harness.runTool("memory", {
      action: "handoff",
      handoff: { goal: "Ship feature", currentState: "Tweaked constant", nextSteps: "Re-run tests" },
    });
    const unverifiedText = fs.readFileSync(path.join(ws.repoRoot, ".pi", "handoff.md"), "utf8");
    assert.match(unverifiedText, /## Verification Status[\s\S]*Unverified edits.*`npm test`/);

    // Linked worktree handoff creates worktree-local .pi/.gitignore even without session_start init
    const wtRoot = path.join(path.dirname(ws.repoRoot), "wt-handoff");
    const wtGitDir = path.join(gitDir, "worktrees", "wt-handoff");
    fs.mkdirSync(wtRoot, { recursive: true });
    fs.mkdirSync(wtGitDir, { recursive: true });
    fs.writeFileSync(path.join(wtRoot, ".git"), `gitdir: ${wtGitDir}\n`, "utf8");
    fs.writeFileSync(path.join(wtGitDir, "commondir"), "../..\n", "utf8");
    fs.writeFileSync(path.join(wtGitDir, "HEAD"), "ref: refs/heads/wt/handoff\n", "utf8");
    writeManualHandoff(wtRoot, {
      goal: "WT goal",
      currentState: "WIP",
      nextSteps: "Continue",
    });
    assert.ok(fs.existsSync(path.join(wtRoot, ".pi", ".gitignore")));

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("bypasses active classifier fallback in lexical mode across agent_settled, session_before_compact, and /memrec doctor", async () => {
    const ws = makeTempWorkspace("memrec-lexical-no-cls-fallback-");
    fs.mkdirSync(path.join(ws.repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(ws.repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "lexical", maxInject: 1, stageOnSettle: true }, null, 2),
      "utf8",
    );

    const { repoId } = resolveCanonicalRepo(ws.repoRoot);
    const seedDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "mig:runner-flags-a",
      kind: "constraint",
      title: "Pass ephemeral flag to migration runner",
      content: "When running npm run test:mig: avoid omitting --ephemeral-db -> instead pass --ephemeral-db flag.",
    });
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "mig:runner-flags-b",
      kind: "constraint",
      title: "Pass ephemeral db flag to migration runner",
      content: "When running npm run test:mig: avoid skipping --ephemeral-db -> instead always pass --ephemeral-db flag.",
    });
    seedDb.close();

    // Intentionally leave an active classifier model in modelRegistry (simulating Pi's built-in fallback)
    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      hasUI: false,
    });
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // 1. agent_settled stages verified_fix deterministically with 0 classifier calls
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Run npm run test:mig and fix failing migration check",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    await harness.emit("agent_end", {
      type: "agent_end",
      messages: [
        { role: "assistant", content: [{ type: "toolCall", id: "b1", name: "bash", arguments: { command: "npm run test:mig" } }] },
        { role: "toolResult", toolCallId: "b1", toolName: "bash", content: [{ type: "text", text: "Error: missing --ephemeral-db\nCommand exited with code 2" }], isError: true },
        { role: "assistant", content: [{ type: "toolCall", id: "b2", name: "bash", arguments: { command: "npm run test:mig -- --ephemeral-db" } }] },
        { role: "toolResult", toolCallId: "b2", toolName: "bash", content: [{ type: "text", text: "all migrations ok" }], isError: false },
      ] as unknown as AgentMessage[],
    });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });

    const stagedAfterSettle = readPendingLessons(ws.repoRoot);
    assert.ok(
      stagedAfterSettle.some((l) => l.evidenceKind === "verified_fix"),
      `Expected deterministic verified_fix to be staged in lexical mode, got: ${JSON.stringify(stagedAfterSettle)}`,
    );

    const decisionLines = fs
      .readFileSync(path.join(ws.repoRoot, ".pi", "memrec-decisions.jsonl"), "utf8")
      .trim()
      .split(/\r?\n/)
      .map((line) => JSON.parse(line) as Record<string, unknown>);
    const settleLine = decisionLines.find((l) => l.trigger === "settle_stage");
    assert.ok(settleLine, "Expected settle_stage trace line");
    assert.equal(settleLine.mode, "lexical");
    assert.equal(settleLine.worthStagingProb, null);
    assert.equal(settleLine.threshold, null);
    assert.equal(settleLine.staged, true);

    // 2. Plain /memrec doctor skips conflict classify call in lexical mode
    await harness.runMemoryCommand("doctor");
    const doctorMsg = harness.notifications.at(-1)?.message ?? "";
    assert.match(doctorMsg, /skipped in LEXICAL 0-RPC mode/);

    // 3. session_before_compact stages verified_dead_end deterministically with 0 classifier calls
    await harness.emit("session_before_compact", {
      type: "session_before_compact",
      preparation: {
        turnPrefixMessages: [],
        messagesToSummarize: [
          { role: "user", content: "Investigate schema migration dead end" },
          { role: "assistant", content: [{ type: "toolCall", id: "d1", name: "bash", arguments: { command: "node scripts/dead-end-check.mjs" } }] },
          { role: "toolResult", toolCallId: "d1", toolName: "bash", content: [{ type: "text", text: "Fatal: unsupported dialect\nCommand exited with code 2" }], isError: true },
        ] as unknown as AgentMessage[],
      },
      branchEntries: [],
    });

    const stagedAfterCompact = readPendingLessons(ws.repoRoot);
    assert.ok(
      stagedAfterCompact.some((l) => l.evidenceKind === "verified_dead_end"),
      `Expected deterministic verified_dead_end to be staged on compact in lexical mode, got: ${JSON.stringify(stagedAfterCompact)}`,
    );

    assert.equal(harness.getClassifyCalls(), 0);
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("Audit regressions: Windows shell quoting/exit codes, opt-out leaks, sibling pending lessons, pre-edit flag refinement, calibrationFile guard, corrupt mode JSON & custom run curate safety", async () => {
    // 1. Windows quoted trailing backslash & PowerShell unquoted dir separator
    assert.equal(
      isReadOnlyInspectionOrVcsCommand('dir "C:\\repo\\src\\" && rm -rf src'),
      false,
    );
    assert.equal(
      isLikelyShellFileMutationCommand('dir "C:\\repo\\src\\" && rm -rf src'),
      true,
    );
    assert.equal(
      isReadOnlyInspectionOrVcsCommand("Get-ChildItem src\\; Set-Content a.ts b"),
      false,
    );

    // 2. Windows negative / >255 exit codes & PowerShell EXIT:False
    assert.equal(
      detectMaskedShellExitCode('missing_tool.exe; Write-Output "EXIT:$LASTEXITCODE"', "EXIT:9009"),
      9009,
    );
    assert.equal(
      detectMaskedShellExitCode('npm test; Write-Output "EXIT:$?"', "EXIT:False"),
      1,
    );
    assert.equal(
      stripShellExitLines("Command exited with code -1073741819\n"),
      "",
    );
    assert.equal(
      stripShellExitLines("Command exited with code -1\n"),
      "",
    );

    // 3. [off-record] / #no-memrec opt-out prevents userGoal and lessonCandidate capture
    assert.equal(hasMemrecOptOut("[off-record] secret task"), true);
    const ws = makeTempWorkspace("memrec-audit-p3-ext-");
    fs.mkdirSync(path.join(ws.repoRoot, "src"), { recursive: true });
    fs.writeFileSync(path.join(ws.repoRoot, "src", "db.ts"), "export const a = 1;\n", "utf8");
    fs.writeFileSync(path.join(ws.repoRoot, "src", "billing.ts"), "export const b = 2;\n", "utf8");

    const optOutEv = extractCompactionEvidence(
      [
        { role: "user", content: "[off-record] Fix checkout bug in src/billing.ts" },
        { role: "assistant", content: [{ type: "toolCall", id: "o1", name: "bash", arguments: { command: "node test.mjs" } }] },
        { role: "toolResult", toolCallId: "o1", toolName: "bash", content: [{ type: "text", text: "FAIL\nCommand exited with code 1" }], isError: true },
      ] as unknown as AgentMessage[],
      ws.repoRoot,
    );
    assert.equal(optOutEv.userGoal, "");
    assert.equal(optOutEv.lessonCandidate, null);

    // 4. Pre-edit strict flag refinement survives a later unrelated edit
    const flagEv = extractCompactionEvidence(
      [
        { role: "user", content: "Run test suite" },
        { role: "assistant", content: [{ type: "toolCall", id: "f1", name: "bash", arguments: { command: "node test/run-suite.mjs" } }] },
        { role: "toolResult", toolCallId: "f1", toolName: "bash", content: [{ type: "text", text: "Missing --epoch\nCommand exited with code 2" }], isError: true },
        { role: "assistant", content: [{ type: "toolCall", id: "f2", name: "bash", arguments: { command: "node test/run-suite.mjs --epoch=v2-strict" } }] },
        { role: "toolResult", toolCallId: "f2", toolName: "bash", content: [{ type: "text", text: "PASS" }], isError: false },
        { role: "assistant", content: [{ type: "toolCall", id: "e1", name: "edit", arguments: { path: "src/db.ts" } }] },
        { role: "toolResult", toolCallId: "e1", toolName: "edit", content: [{ type: "text", text: "ok" }], isError: false },
      ] as unknown as AgentMessage[],
      ws.repoRoot,
    );
    assert.equal(flagEv.lessonCandidate?.evidenceKind, "verified_fix");
    assert.equal(flagEv.lessonCandidate?.passingCommand, "node test/run-suite.mjs --epoch=v2-strict");
    assert.deepEqual(flagEv.lessonCandidate?.touchedFiles, []);

    // 5. removeMatchingPendingLessons keeps sibling "npm test" lesson on disjoint file
    writePendingLessons(ws.repoRoot, [
      {
        id: "sib-a",
        timestamp: new Date().toISOString(),
        evidenceKind: "verified_fix",
        touchedFiles: ["src/db.ts"],
        failedCommand: "npm test",
        errorExcerpt: "sqlite busy timeout",
        passingCommand: "npm test",
        userGoal: "Fix db lock",
        source: "compaction",
      },
      {
        id: "sib-b",
        timestamp: new Date().toISOString(),
        evidenceKind: "verified_fix",
        touchedFiles: ["src/billing.ts"],
        failedCommand: "npm test",
        errorExcerpt: "invoice rounding drift",
        passingCommand: "npm test",
        userGoal: "Fix billing cents",
        source: "compaction",
      },
    ]);
    const removed = removeMatchingPendingLessons(ws.repoRoot, {
      topicKey: "db:lock",
      title: "Fix db lock",
      content: "When running `npm test` (src/db.ts): avoid busy timeout -> instead set busy_timeout.",
      citedPaths: ["src/db.ts"],
    });
    assert.equal(removed, 1);
    assert.deepEqual(readPendingLessons(ws.repoRoot).map((r) => r.id), ["sib-b"]);

    // 6. Repo calibrationFile rejects path traversal & .git/ targets
    fs.mkdirSync(path.join(ws.repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(ws.repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "observe", calibrationFile: "../../outside.json" }),
      "utf8",
    );
    assert.equal(
      loadMemrecConfig(ws.repoRoot, ws.globalConfigPath).calibrationFile,
      ".pi/memory-calibration.json",
    );
    fs.writeFileSync(
      path.join(ws.repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "observe", calibrationFile: ".git/hooks/post-checkout" }),
      "utf8",
    );
    assert.equal(
      loadMemrecConfig(ws.repoRoot, ws.globalConfigPath).calibrationFile,
      ".pi/memory-calibration.json",
    );

    // 7. Corrupt .pi/memory-recommender.json is preserved by /memrec mode
    const corruptRaw = "{ invalid json,";
    const cfgPath = path.join(ws.repoRoot, ".pi", "memory-recommender.json");
    fs.writeFileSync(cfgPath, corruptRaw, "utf8");
    const harness = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
    });
    await harness.emit("session_start", { type: "session_start" });
    await harness.runMemoryCommand("mode lexical");
    assert.equal(fs.readFileSync(cfgPath, "utf8"), corruptRaw);

    // 8. Extension "custom" run settling must not drain lessons queued by /memrec curate --llm
    writePendingLessons(ws.repoRoot, [
      {
        id: "curate-keep-1",
        timestamp: new Date().toISOString(),
        evidenceKind: "verified_dead_end",
        touchedFiles: ["src/db.ts"],
        failedCommand: "node scripts/check.mjs",
        errorExcerpt: "dialect unsupported",
        passingCommand: null,
        userGoal: "Investigate dialect",
        source: "compaction",
      },
    ]);
    await harness.runMemoryCommand("curate --llm");
    await harness.emit("before_agent_start", { type: "before_agent_start", messageType: "custom", prompt: "bg", systemPrompt: "" });
    await harness.emit("agent_settled", { type: "agent_settled", aborted: false });
    assert.deepEqual(readPendingLessons(ws.repoRoot).map((r) => r.id), ["curate-keep-1"]);
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("lexical file_jit ranks by context over used_count, applies full-read symbol grounding, falls back on open circuit breaker, and synthesizes compact diffs for curate --fast", async () => {
    const ws = makeTempWorkspace("memrec-lex-upgrades-");
    const targetFile = path.join(ws.repoRoot, "src", "billing", "tax.ts");
    fs.mkdirSync(path.dirname(targetFile), { recursive: true });
    fs.writeFileSync(
      targetFile,
      "export function computeEuVat() { return 0.2; }\nexport function computeUsSalesTax() { return 0.08; }\n",
      "utf8",
    );
    fs.mkdirSync(path.join(ws.repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(ws.repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "lexical", maxInject: 1 }, null, 2),
      "utf8",
    );

    const { repoId } = resolveCanonicalRepo(ws.repoRoot);
    const seedDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    const popularDistractor = saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "billing:us-sales-tax",
      kind: "constraint",
      title: "Use state rate table for US sales tax",
      content: "When computing computeUsSalesTax nexus rates: avoid flat zip lookup -> instead use county table.",
      symbols: ["computeUsSalesTax"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/billing/tax.ts", anchor: "computeUsSalesTax" }]),
    });
    for (let i = 0; i < 6; i += 1) {
      seedDb.prepare("UPDATE memories SET used_count = ? WHERE id = ?").run(6, popularDistractor.id);
    }
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "billing:eu-vat-reverse",
      kind: "constraint",
      title: "Apply reverse charge for EU B2B VAT",
      content: "When computing computeEuVat reverse charge invoices: avoid adding local VAT -> instead emit zero-rated code.",
      symbols: ["computeEuVat"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/billing/tax.ts", anchor: "computeEuVat" }]),
    });
    for (let i = 1; i <= 8; i += 1) {
      saveMemory(seedDb, {
        repoId,
        repoRoot: ws.repoRoot,
        globalDir: ws.globalMemoriesDir,
        scope: "repo",
        topicKey: `ops:bg-note-${i}`,
        kind: "constraint",
        title: `Background CI runner guideline ${i}`,
        content: `When scheduling CI job batch ${i}: avoid unbounded parallelism -> instead cap concurrent workers.`,
      });
    }
    seedDb.close();

    const lexH = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-lex-rank-1",
    });
    lexH.setActiveClassifierModel(null);
    await lexH.emit("session_start", { type: "session_start", reason: "startup" });
    await lexH.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Review billing tax module",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    const readRes = (await lexH.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-tax-1",
      toolName: "read",
      input: { path: "src/billing/tax.ts" },
      content: [{ type: "text", text: "export function computeEuVat() { /* reverse charge B2B VAT */ return 0.2; }" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const readText = (readRes?.content ?? [])
      .map((c) => ("text" in c && typeof c.text === "string" ? c.text : ""))
      .join("\n");
    assert.match(readText, /billing:eu-vat-reverse/, "Context-ranked lexical file_jit must beat higher used_count distractor");
    assert.equal(lexH.getClassifyCalls(), 0);
    await lexH.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    // Compact editExcerpt synthesis + /memrec curate --fast 0-token save + no-op / bare-assertion rejection
    const compactFixDraft = synthesizePendingCardDraft({
      id: "compact-1",
      timestamp: new Date().toISOString(),
      evidenceKind: "verified_fix",
      touchedFiles: ["transport/grpc-frame.ts"],
      failedCommand: "npm run test:transport",
      errorExcerpt: "ERR_GRPC_FRAME_LEN: expected big-endian uint32",
      passingCommand: "npm run test:transport",
      userGoal: "Fix gRPC framing",
      editExcerpt: "transport/grpc-frame.ts: -header.writeUInt32LE(body.length, 1); / +header.writeUInt32BE(body.length, 1);",
    });
    assert.equal(compactFixDraft.needsManualFixDetail, false);
    assert.match(compactFixDraft.content, /writeUInt32BE/);
    assert.equal(
      isDeterministicVerifiedFixWorthStaging({
        evidenceKind: "verified_fix",
        failedCommand: "node scripts/ping-mock.mjs",
        passingCommand: "node scripts/ping-mock.mjs",
        errorExcerpt: "TypeError: fetch failed (ETIMEDOUT)",
        editExcerpt: "scripts/ping-mock.mjs: -const ok = true; / +const ok = true;",
        editedBeforeFail: false,
      }),
      false,
      "No-op diff must be rejected deterministically",
    );
    assert.equal(
      isDeterministicVerifiedFixWorthStaging({
        evidenceKind: "verified_fix",
        failedCommand: "node --test lib/chunk-list.test.ts",
        passingCommand: "node --test lib/chunk-list.test.ts",
        errorExcerpt: "AssertionError: Expected [1, 2] to equal [1, 2, 3]",
        editExcerpt: "lib/chunk-list.ts: -items.slice(i, i + size - 1) / +items.slice(i, i + size)",
        editedBeforeFail: false,
      }),
      false,
      "Bare assertion arithmetic tweak must be rejected deterministically",
    );

    // Circuit-breaker fallback stages deterministically with 0 extra RPCs
    const cbWs = makeTempWorkspace("memrec-cb-stage-fallback-");
    const cbDb = openSqlite(path.join(cbWs.repoRoot, ".pi", "memory.sqlite"));
    saveMemory(cbDb, {
      repoId: resolveCanonicalRepo(cbWs.repoRoot).repoId,
      repoRoot: cbWs.repoRoot,
      globalDir: cbWs.globalMemoriesDir,
      scope: "repo",
      topicKey: "sqlite:lock-retry-cb",
      kind: "constraint",
      title: "Retry sqlite lock contention safely",
      content: "When hitting sqlite lock retry errors: avoid bare retries -> instead configure busy_timeout.",
      symbols: ["sqlite_lock"],
    });
    cbDb.close();
    writeCalibrationFile(cbWs.repoRoot, makeValidCalibration());
    const cbHarness = createPiHarness({
      repoRoot: cbWs.repoRoot,
      globalMemoriesDir: cbWs.globalMemoriesDir,
      globalConfigPath: cbWs.globalConfigPath,
      classifyFn: () => {
        throw new Error("ECONNREFUSED");
      },
    });
    await cbHarness.emit("session_start", { type: "session_start", reason: "startup" });
    for (let i = 0; i < 3; i += 1) {
      await cbHarness.emit("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt: `Check sqlite lock retry ${i}`,
        systemPrompt: "base",
        systemPromptOptions: {},
      } as BeforeAgentStartEvent);
    }
    const callsBeforeCompact = cbHarness.getClassifyCalls();
    await cbHarness.emit("session_before_compact", {
      type: "session_before_compact",
      preparation: {
        firstKeptEntryId: "k-cb",
        messagesToSummarize: [
          { role: "user", content: "Run test suite cleanly", timestamp: 1 },
          { role: "assistant", content: [{ type: "toolCall", id: "c1", name: "bash", arguments: { command: "npm test" } }], timestamp: 2 },
          { role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "SQLITE_BUSY\nCommand exited with code 1" }], isError: true, timestamp: 3 },
          { role: "assistant", content: [{ type: "toolCall", id: "c2", name: "bash", arguments: { command: "npm test -- --test-concurrency=1" } }], timestamp: 4 },
          { role: "toolResult", toolCallId: "c2", toolName: "bash", content: [{ type: "text", text: "pass" }], isError: false, timestamp: 5 },
        ] as unknown as AgentMessage[],
        turnPrefixMessages: [],
        isSplitTurn: false,
        tokensBefore: 10000,
        fileOps: { read: new Set(), written: new Set(), edited: new Set() },
        settings: { enabled: true, reserveTokens: 2048, keepRecentTokens: 4096 },
      },
      branchEntries: [],
      reason: "threshold",
      willRetry: false,
      signal: new AbortController().signal,
    } as SessionBeforeCompactEvent);
    assert.equal(cbHarness.getClassifyCalls(), callsBeforeCompact, "Open circuit breaker must spend 0 RPCs");
    assert.equal(readPendingLessons(cbWs.repoRoot).length, 1, "Open circuit breaker must still stage deterministic lesson");
    await cbHarness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("lexical Turn-0 abstention preserves file_jit for prompt-named files and forbids linked-bundle expansion after Turn-0 injection", async () => {
    const ws = makeTempWorkspace("memrec-lex-t0-recovery-");
    const ledgerFile = path.join(ws.repoRoot, "src", "store", "ledger.ts");
    const netFile = path.join(ws.repoRoot, "src", "net", "client.ts");
    fs.mkdirSync(path.dirname(ledgerFile), { recursive: true });
    fs.mkdirSync(path.dirname(netFile), { recursive: true });
    fs.writeFileSync(ledgerFile, "export function commitLedgerBatch() { return true; }\n", "utf8");
    fs.writeFileSync(netFile, "export function sendRpcFrame() { return true; }\n", "utf8");
    fs.mkdirSync(path.join(ws.repoRoot, ".pi"), { recursive: true });
    fs.writeFileSync(
      path.join(ws.repoRoot, ".pi", "memory-recommender.json"),
      JSON.stringify({ mode: "lexical", maxInject: 1 }, null, 2),
      "utf8",
    );

    const { repoId } = resolveCanonicalRepo(ws.repoRoot);
    const seedDb = openSqlite(path.join(ws.repoRoot, ".pi", "memory.sqlite"));
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "store:lock-before-tx",
      kind: "constraint",
      title: "Acquire advisory lock before ledger tx",
      content: "When modifying commitLedgerBatch in src/store/ledger.ts: avoid opening tx first -> instead acquire advisory lock before BEGIN.",
      symbols: ["commitLedgerBatch"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/store/ledger.ts", anchor: "commitLedgerBatch" }]),
    });
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "bundle:turn0-seed",
      kind: "constraint",
      title: "Use monotonic deadlines for batch retries",
      content: "When scheduling backoff retry deadlines: avoid wall-clock Date.now -> instead use monotonic performance.now timers.",
      symbols: ["backoffDeadline"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/store/ledger.ts", anchor: "commitLedgerBatch" }]),
    });
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "net:frame-primary",
      kind: "constraint",
      title: "Prefix sendRpcFrame with uint32 length",
      content: "When encoding sendRpcFrame wire frames: avoid raw JSON payloads -> instead prefix big-endian uint32 byte length.",
      symbols: ["sendRpcFrame"],
      links: ["net:frame-companion"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/net/client.ts", anchor: "sendRpcFrame" }]),
    });
    saveMemory(seedDb, {
      repoId,
      repoRoot: ws.repoRoot,
      globalDir: ws.globalMemoriesDir,
      scope: "repo",
      topicKey: "net:frame-companion",
      kind: "constraint",
      title: "Validate sendRpcFrame trailing checksum byte",
      content: "When validating sendRpcFrame wire frames: avoid skipping frame crc -> instead verify trailing checksum byte.",
      symbols: ["sendRpcFrame"],
      links: ["net:frame-primary"],
      citations: captureCitations(ws.repoRoot, [{ path: "src/net/client.ts", anchor: "sendRpcFrame" }]),
    });
    for (let i = 1; i <= 8; i += 1) {
      saveMemory(seedDb, {
        repoId,
        repoRoot: ws.repoRoot,
        globalDir: ws.globalMemoriesDir,
        scope: "repo",
        topicKey: `filler:t0-rec-${i}`,
        kind: "constraint",
        title: `Static asset bundling note ${i}`,
        content: `When compiling frontend asset bundle ${i}: avoid unhashed filenames -> instead append content digest.`,
      });
    }
    seedDb.close();

    const h = createPiHarness({
      repoRoot: ws.repoRoot,
      globalMemoriesDir: ws.globalMemoriesDir,
      globalConfigPath: ws.globalConfigPath,
      sessionId: "sess-lex-t0-rec",
    });
    h.setActiveClassifierModel(null);
    await h.emit("session_start", { type: "session_start", reason: "startup" });

    // 1. Turn-0 mentions src/store/ledger.ts without naming commitLedgerBatch -> abstains AND leaves file eligible for file_jit
    const t0Res = await h.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Inspect src/store/ledger.ts",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.equal(t0Res, undefined);
    const readLedger = (await h.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-ledger-rec-1",
      toolName: "read",
      input: { path: "src/store/ledger.ts" },
      content: [{ type: "text", text: "export function commitLedgerBatch() { /* acquire advisory lock before BEGIN */ return true; }" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const ledgerText = (readLedger?.content ?? [])
      .map((c) => ("text" in c && typeof c.text === "string" ? c.text : ""))
      .join("\n");
    assert.match(ledgerText, /store:lock-before-tx/, "Abstained Turn-0 must not blacklist prompt-named file from file_jit");

    // 2. Turn-0 injects 1 pure-lexical card (currentTurnInjectedCount=1, recovery slot=1);
    // subsequent lexical JIT on linked net:frame-primary + net:frame-companion must inject at most 1 card (2 total, not 3).
    const t0Bundle = await h.emit<BeforeAgentStartEventResult>("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Adjust backoffDeadline batch retry scheduling",
      systemPrompt: "base",
      systemPromptOptions: {},
    } as BeforeAgentStartEvent);
    assert.match(String(t0Bundle?.message?.content ?? ""), /bundle:turn0-seed/);
    const readNet = (await h.emit("tool_result", {
      type: "tool_result",
      toolCallId: "read-net-bundle-cap",
      toolName: "read",
      input: { path: "src/net/client.ts" },
      content: [{ type: "text", text: "export function sendRpcFrame() { /* encoding wire frames json length crc checksum */ return true; }" }],
      details: {},
      isError: false,
    } as unknown as ToolResultEvent)) as ToolResultEventResult | undefined;
    const netText = (readNet?.content ?? [])
      .map((c) => ("text" in c && typeof c.text === "string" ? c.text : ""))
      .join("\n");
    const injectedNetMatches = [
      netText.includes("net:frame-primary"),
      netText.includes("net:frame-companion"),
    ].filter(Boolean).length;
    assert.ok(injectedNetMatches <= 1, `Expected <= 1 card from lexical JIT after Turn-0 injection, got ${injectedNetMatches}: ${netText}`);
    await h.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });
});
