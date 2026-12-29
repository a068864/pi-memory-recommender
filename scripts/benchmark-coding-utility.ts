#!/usr/bin/env node
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { SessionManager } from "@earendil-works/pi-coding-agent";
import type { ClassifierApi } from "@earendil-works/pi-ai";
import { HANDOFF_REL_PATH } from "../src/handoff-compaction.ts";
import { DECISIONS_LOG_REL_PATH } from "../src/index.ts";
import {
  DEFAULT_CALIBRATION_ALPHA,
  DEFAULT_MIN_AUROC,
  validateActiveCalibration,
  type CalibrationRecord,
  type GoldenStagingLessonSpec,
} from "../src/scorer.ts";
import {
  loadGoldenStagingLessons,
  loadGoldenTurns,
  parseCalibrateCliArgs,
  runLiveCalibration,
} from "./calibrate.ts";
import {
  buildTaskTemplate,
  gradeTaskWorkingTree,
  materializeArmRun,
  snapshotImmutablePaths,
  type TaskTemplateHandle,
} from "./bench/provisioner.ts";
import {
  assertDisjointFromGoldenTurns,
  attachSessionTelemetryCollector,
  buildPairedDeltaReports,
  finalizeSessionMetrics,
  renderUtilityBenchMarkdown,
} from "./bench/stats.ts";
import {
  B2_INJECTION_CHANNELS,
  BENCH_ARMS,
  BENCH_EXECUTION_MODES,
  BENCH_REGIMES,
  type B2InjectionChannel,
  type BenchArm,
  type BenchExecutionMode,
  type BenchRegime,
  type CorePairedArm,
  type SeedMemorySpec,
  type SessionExecutionMetrics,
  type TaskArmRunResult,
  type UtilityBenchReport,
  type UtilityBenchSuite,
  type UtilityBenchTask,
} from "./bench/types.ts";
import {
  assertIsolatedEndpoints,
  eraseLlamaCppSlots,
  startWireProxy,
  warmClassifierEndpoint,
} from "./bench/wire-proxy.ts";
import {
  disposeAllActiveRealPiSessions,
  GOLDEN_TURNS_PATH,
  openRealPiSession,
  PROJECT_ROOT,
  readSqliteAndClose,
} from "./verify-pi-harness-e2e.ts";

const DEFAULT_SUITE_PATH = path.join(PROJECT_ROOT, "eval", "utility-bench", "suite.json");

export interface BenchmarkCliOptions {
  mode: BenchExecutionMode;
  memrecMode: "enforce" | "lexical";
  suitePath: string;
  arms?: BenchArm[];
  b2Channel: B2InjectionChannel | "both";
  regimes?: BenchRegime[];
  taskIds?: string[];
  repeats: number;
  concurrency?: number;
  chatEndpoint?: string;
  chatModel: string;
  chatApiKey?: string;
  chatTemperature: number;
  classifierEndpoint?: string;
  classifierProvider: string;
  classifierModel: string;
  classifierApi: string;
  classifierApiKey?: string;
  calibrationFile?: string;
  clsCostRatio: number;
  llamaCppEraseSlots: boolean;
  allowSharedEndpoint: boolean;
  bootstrapSeed: number;
  sessionTimeoutMs: number;
  jsonOut?: string;
  mdOut?: string;
  help: boolean;
}

export function parseBenchmarkArgs(argv: readonly string[]): BenchmarkCliOptions {
  const opts: BenchmarkCliOptions = {
    mode: "deterministic",
    memrecMode: "enforce",
    suitePath: DEFAULT_SUITE_PATH,
    b2Channel: "custom_message",
    repeats: 1,
    chatModel: "bench-coder",
    chatTemperature: 0,
    classifierProvider: "bench-classifier",
    classifierModel: "bench-systemone-1",
    classifierApi: "typesafe-system-one",
    clsCostRatio: 0.05,
    llamaCppEraseSlots: false,
    allowSharedEndpoint: false,
    bootstrapSeed: 20261225,
    sessionTimeoutMs: 180_000,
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
    if (arg === "--help" || arg === "-h") opts.help = true;
    else if (arg === "--mode") opts.mode = next() as BenchExecutionMode;
    else if (arg === "--memrec-mode") opts.memrecMode = next() as "enforce" | "lexical";
    else if (arg === "--suite") opts.suitePath = path.resolve(next());
    else if (arg === "--arms") opts.arms = next().split(",").map((s) => s.trim()) as BenchArm[];
    else if (arg === "--b2-channel") opts.b2Channel = next() as B2InjectionChannel | "both";
    else if (arg === "--regimes") opts.regimes = next().split(",").map((s) => s.trim()) as BenchRegime[];
    else if (arg === "--tasks") opts.taskIds = next().split(",").map((s) => s.trim());
    else if (arg === "--repeats") opts.repeats = Number(next());
    else if (arg === "--concurrency") opts.concurrency = Number(next());
    else if (arg === "--chat-endpoint") opts.chatEndpoint = next();
    else if (arg === "--chat-model") opts.chatModel = next();
    else if (arg === "--chat-api-key") opts.chatApiKey = next();
    else if (arg === "--chat-temperature") opts.chatTemperature = Number(next());
    else if (arg === "--classifier-endpoint") opts.classifierEndpoint = next();
    else if (arg === "--classifier-provider") opts.classifierProvider = next();
    else if (arg === "--classifier-model") opts.classifierModel = next();
    else if (arg === "--classifier-api") opts.classifierApi = next();
    else if (arg === "--classifier-api-key") opts.classifierApiKey = next();
    else if (arg === "--calibration-file") opts.calibrationFile = path.resolve(next());
    else if (arg === "--cls-cost-ratio") opts.clsCostRatio = Number(next());
    else if (arg === "--llama-cpp-erase-slots") opts.llamaCppEraseSlots = true;
    else if (arg === "--allow-shared-endpoint") opts.allowSharedEndpoint = true;
    else if (arg === "--bootstrap-seed") opts.bootstrapSeed = Number(next());
    else if (arg === "--session-timeout-ms") opts.sessionTimeoutMs = Number(next());
    else if (arg === "--json-out") opts.jsonOut = path.resolve(next());
    else if (arg === "--md-out") opts.mdOut = path.resolve(next());
    else throw new Error(`Unknown CLI argument: ${arg}`);
  }

  if (!BENCH_EXECUTION_MODES.includes(opts.mode)) {
    throw new Error(`Invalid --mode: ${String(opts.mode)}`);
  }
  if (opts.memrecMode !== "enforce" && opts.memrecMode !== "lexical") {
    throw new Error(`Invalid --memrec-mode: ${String(opts.memrecMode)} (expected enforce or lexical)`);
  }
  if (
    opts.b2Channel !== "both" &&
    !B2_INJECTION_CHANNELS.includes(opts.b2Channel)
  ) {
    throw new Error(`Invalid --b2-channel: ${String(opts.b2Channel)}`);
  }
  if (!Number.isInteger(opts.repeats) || opts.repeats < 1) {
    throw new Error(`Invalid --repeats: ${String(opts.repeats)} (expected positive integer)`);
  }
  if (
    opts.concurrency !== undefined &&
    (!Number.isInteger(opts.concurrency) || opts.concurrency < 1)
  ) {
    throw new Error(`Invalid --concurrency: ${String(opts.concurrency)} (expected positive integer)`);
  }
  if (!Number.isFinite(opts.chatTemperature)) {
    throw new Error(`Invalid --chat-temperature: ${String(opts.chatTemperature)}`);
  }
  if (!Number.isFinite(opts.clsCostRatio) || opts.clsCostRatio < 0) {
    throw new Error(`Invalid --cls-cost-ratio: ${String(opts.clsCostRatio)} (expected >= 0)`);
  }
  if (!Number.isFinite(opts.bootstrapSeed)) {
    throw new Error(`Invalid --bootstrap-seed: ${String(opts.bootstrapSeed)}`);
  }
  if (!Number.isFinite(opts.sessionTimeoutMs) || opts.sessionTimeoutMs < 0) {
    throw new Error(`Invalid --session-timeout-ms: ${String(opts.sessionTimeoutMs)} (expected >= 0)`);
  }
  if (opts.arms?.some((a) => !BENCH_ARMS.includes(a))) {
    throw new Error(`Invalid arm in --arms: ${opts.arms.join(",")}`);
  }
  if (opts.regimes?.some((r) => !BENCH_REGIMES.includes(r))) {
    throw new Error(`Invalid regime in --regimes: ${opts.regimes.join(",")}`);
  }
  return opts;
}

function resolveArms(opts: BenchmarkCliOptions): BenchArm[] {
  if (opts.arms && opts.arms.length > 0) return opts.arms;
  const b2Arms: BenchArm[] =
    opts.b2Channel === "both"
      ? ["B2_naive_rag", "B2_naive_sysprompt", "B2b_strong_rag"]
      : opts.b2Channel === "system_prompt"
        ? ["B2_naive_sysprompt", "B2b_strong_rag"]
        : ["B2_naive_rag", "B2b_strong_rag"];
  return ["B0_cold", "B1_agents_md", ...b2Arms, "B3_memrec"];
}

function isRagBaselineArm(arm: BenchArm): boolean {
  return (
    arm === "B2_naive_rag" ||
    arm === "B2_naive_sysprompt" ||
    arm === "B2b_strong_rag"
  );
}

function resolveArmScript(task: UtilityBenchTask, arm: BenchArm) {
  if (arm === "B2b_strong_rag") {
    return task.deterministicScripts.B2b_strong_rag ?? task.deterministicScripts.B2_naive_rag;
  }
  const core: CorePairedArm = arm === "B2_naive_sysprompt" ? "B2_naive_rag" : arm;
  return task.deterministicScripts[core];
}

function readJsonLines(filePath: string): Record<string, unknown>[] {
  if (!fs.existsSync(filePath)) return [];
  return fs
    .readFileSync(filePath, "utf8")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .flatMap((line) => {
      try {
        return [JSON.parse(line) as Record<string, unknown>];
      } catch {
        return [];
      }
    });
}

function extractInjectedTopicKeys(
  repoRoot: string,
  arm: BenchArm,
  startLineIdx = 0,
): string[] {
  if (arm === "B0_cold" || arm === "B1_agents_md") return [];
  if (isRagBaselineArm(arm)) {
    const lines = readJsonLines(path.join(repoRoot, ".pi", "naive-rag-decisions.jsonl")).slice(startLineIdx);
    return Array.from(
      new Set(
        lines.flatMap((l) =>
          Array.isArray(l.injectedTopicKeys) ? l.injectedTopicKeys.map(String) : [],
        ),
      ),
    );
  }
  const lines = readJsonLines(path.join(repoRoot, DECISIONS_LOG_REL_PATH)).slice(startLineIdx);
  const injectedIds = Array.from(
    new Set(
      lines.flatMap((l) =>
        Array.isArray(l.injectedIds)
          ? l.injectedIds.filter((id): id is number => typeof id === "number" && Number.isInteger(id))
          : [],
      ),
    ),
  );
  if (injectedIds.length === 0) return [];
  const dbPath = path.join(repoRoot, ".pi", "memory.sqlite");
  if (fs.existsSync(dbPath)) {
    const placeholders = injectedIds.map(() => "?").join(", ");
    const rows = readSqliteAndClose(repoRoot, (db) =>
      db
        .prepare<{ topic_key: string }>(
          `SELECT DISTINCT topic_key FROM memories WHERE id IN (${placeholders}) ORDER BY topic_key ASC`,
        )
        .all(...injectedIds),
    );
    if (rows.length > 0) return rows.map((r) => r.topic_key);
  }
  const keys = new Set<string>();
  for (const l of lines) {
    const ids = Array.isArray(l.injectedIds) ? l.injectedIds : [];
    if (ids.length === 0 || !Array.isArray(l.stage1TopicKeys)) continue;
    const scores = (l.scoresByTopicKey ?? {}) as Record<string, number>;
    const ranked = [...l.stage1TopicKeys.map(String)].sort(
      (a, b) => (scores[b] ?? 0) - (scores[a] ?? 0),
    );
    for (const k of ranked.slice(0, ids.length)) keys.add(k);
  }
  return [...keys];
}

function listRepoMemoryFiles(repoRoot: string): string[] {
  const dir = path.join(repoRoot, ".pi", "memories");
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir)
    .filter((f) => f.endsWith(".md") && !f.startsWith("."))
    .sort();
}

async function runSingleArm(params: {
  suiteRoot: string;
  task: UtilityBenchTask;
  template: TaskTemplateHandle;
  arm: BenchArm;
  repeatIndex: number;
  opts: BenchmarkCliOptions;
  goldenTurns: ReturnType<typeof loadGoldenTurns>;
  goldenStagingLessons: readonly GoldenStagingLessonSpec[];
  calibration: CalibrationRecord | null;
  isolateEnvAgentDir?: boolean;
}): Promise<TaskArmRunResult> {
  const { task, arm, repeatIndex, opts } = params;
  const runRoot = fs.mkdtempSync(path.join(params.suiteRoot, `${task.id}-${arm}-`));
  const liveCfg =
    opts.mode === "live"
      ? {
          chatEndpoint: opts.chatEndpoint!,
          chatApiKey: opts.chatApiKey,
          chatTemperature: opts.chatTemperature,
          classifierEndpoint: opts.classifierEndpoint,
          classifierApiKey: opts.classifierApiKey,
          classifierApi: opts.classifierApi,
          allowSharedEndpoint: opts.allowSharedEndpoint,
        }
      : undefined;

  if (opts.mode === "live" && opts.llamaCppEraseSlots && opts.chatEndpoint) {
    await eraseLlamaCppSlots(opts.chatEndpoint);
  }
  if (
    opts.mode === "live" &&
    arm === "B3_memrec" &&
    opts.memrecMode === "enforce" &&
    opts.classifierEndpoint
  ) {
    await warmClassifierEndpoint({
      classifierEndpoint: opts.classifierEndpoint,
      classifierModel: opts.classifierModel,
      classifierApi: opts.classifierApi,
      classifierApiKey: opts.classifierApiKey,
    });
  }

  const proxy = await startWireProxy({
    mode: opts.mode,
    goldenTurns: params.goldenTurns,
    goldenStagingLessons: params.goldenStagingLessons,
    live: liveCfg,
  });

  try {
    const sandbox = materializeArmRun({
      runRoot,
      template: params.template,
      task,
      arm,
      proxyBaseUrl: proxy.baseUrl,
      chatModel: opts.chatModel,
      classifierProvider: opts.classifierProvider,
      classifierModel: opts.classifierModel,
      classifierApi: opts.classifierApi,
      calibration: params.calibration,
      memrecMode: opts.memrecMode,
      trustRoot: params.suiteRoot,
    });

    const script = resolveArmScript(task, arm);
    const prevEnvAgentDir = process.env.PI_CODING_AGENT_DIR;
    if (params.isolateEnvAgentDir) {
      process.env.PI_CODING_AGENT_DIR = sandbox.agentDir;
    }
    let primaryMetrics: SessionExecutionMetrics | undefined;
    let acquisitionMetrics: SessionExecutionMetrics | undefined;
    let decisionLogLines: Record<string, unknown>[] = [];
    let acquisitionDecisionLogLines: Record<string, unknown>[] | undefined;
    let acquiredRepoMemoryFiles: string[] = [];
    let acquiredNewCardCount = 0;
    const preRunRepoMemoryFiles = new Set(listRepoMemoryFiles(sandbox.repoRoot));
    let memrecLineCursor = 0;
    let naiveLineCursor = 0;

    try {
    for (let sIdx = 0; sIdx < task.sessions.length; sIdx += 1) {
      const sSpec = task.sessions[sIdx]!;
      for (const [rel, text] of Object.entries(sSpec.preSessionFiles ?? {})) {
        const abs = path.join(sandbox.repoRoot, rel);
        fs.mkdirSync(path.dirname(abs), { recursive: true });
        fs.writeFileSync(abs, text, "utf8");
      }

      proxy.beginSession(
        sIdx,
        opts.mode === "deterministic" ? (script.sessions[sSpec.id] ?? []) : undefined,
        opts.mode === "deterministic" ? (script.classifierOverrides ?? []) : undefined,
      );

      const snapshot = snapshotImmutablePaths(sandbox.repoRoot, task.verify.immutablePaths);
      const handle = await openRealPiSession({
        cwd: sandbox.repoRoot,
        agentDir: sandbox.agentDir,
        sessionManager: SessionManager.inMemory(sandbox.repoRoot),
        mode: "print",
        extensionPaths: sandbox.extensionPaths,
      });

      const collector = attachSessionTelemetryCollector({
        session: handle.session,
        repoRoot: sandbox.repoRoot,
        maxTurns: task.maxTurns,
        verifyCommandRegex: task.verify.verifyCommandRegex,
      });

      const t0 = performance.now();
      let sessionTimeoutTimer: ReturnType<typeof setTimeout> | undefined;
      let hardTimeoutTimer: ReturnType<typeof setTimeout> | undefined;
      try {
        const runSessionPrompts = async (): Promise<void> => {
          await handle.session.prompt(sSpec.prompt);
          await handle.session.waitForIdle();
          const postCmds = sSpec.postPromptCommands?.[arm] ?? [];
          if (postCmds.length > 0) {
            collector.allowExtraTurns(4);
            for (const cmd of postCmds) {
              await handle.session.prompt(cmd);
              await handle.session.waitForIdle();
            }
          }
        };
        if (opts.mode === "live" && opts.sessionTimeoutMs > 0) {
          sessionTimeoutTimer = setTimeout(() => {
            process.stderr.write(
              `[bench] timeout (${opts.sessionTimeoutMs}ms) on ${task.id}/${arm}/${sSpec.id}; aborting session\n`,
            );
            void handle.session.abort();
          }, opts.sessionTimeoutMs);
          await Promise.race([
            runSessionPrompts(),
            new Promise<void>((resolve) => {
              hardTimeoutTimer = setTimeout(() => {
                process.stderr.write(
                  `[bench] hard-timeout (${opts.sessionTimeoutMs + 10_000}ms) on ${task.id}/${arm}/${sSpec.id}; forcing dispose\n`,
                );
                resolve();
              }, opts.sessionTimeoutMs + 10_000);
            }),
          ]);
        } else {
          await runSessionPrompts();
        }
      } finally {
        if (sessionTimeoutTimer) clearTimeout(sessionTimeoutTimer);
        if (hardTimeoutTimer) clearTimeout(hardTimeoutTimer);
        collector.detach();
        await handle.dispose();
        if (
          task.regime === "R5_closed_loop_multisession" &&
          sSpec.id === "S1_acquire"
        ) {
          fs.rmSync(path.join(sandbox.repoRoot, HANDOFF_REL_PATH), { force: true });
        }
      }
      const wallClockMs = performance.now() - t0;

      const grade = sSpec.evaluatedForUtility
        ? await gradeTaskWorkingTree({ repoRoot: sandbox.repoRoot, task, snapshot })
        : { passed: true, tamperDetected: false, tamperedPaths: [], verifyExitCode: 0 };

      const wire = proxy.getSessionMetrics(sIdx);
      const isRag = isRagBaselineArm(arm);
      const allNaiveLines = isRag
        ? readJsonLines(path.join(sandbox.repoRoot, ".pi", "naive-rag-decisions.jsonl"))
        : [];
      const allMemrecLines =
        arm === "B3_memrec" ? readJsonLines(path.join(sandbox.repoRoot, DECISIONS_LOG_REL_PATH)) : [];
      const injectedKeys = extractInjectedTopicKeys(
        sandbox.repoRoot,
        arm,
        isRag ? naiveLineCursor : memrecLineCursor,
      );
      const memrecLines = arm === "B3_memrec" ? allMemrecLines.slice(memrecLineCursor) : [];
      naiveLineCursor = allNaiveLines.length;
      memrecLineCursor = allMemrecLines.length;
      const rawMode = memrecLines.find((l) => typeof l.mode === "string")?.mode;
      const effectiveMode =
        arm === "B3_memrec" && typeof rawMode === "string" ? rawMode : undefined;
      if (sSpec.id === "S1_acquire") {
        acquiredRepoMemoryFiles = listRepoMemoryFiles(sandbox.repoRoot);
        acquiredNewCardCount = acquiredRepoMemoryFiles.filter(
          (f) => !preRunRepoMemoryFiles.has(f),
        ).length;
      }

      const metrics = finalizeSessionMetrics({
        sessionIndex: sIdx,
        evaluatedForUtility: sSpec.evaluatedForUtility,
        passAtMaxTurns: grade.passed,
        tamperDetected: grade.tamperDetected,
        tamperedPaths: grade.tamperedPaths,
        collectorSnapshot: collector.snapshot({
          passAtMaxTurns: grade.passed,
          tamperDetected: grade.tamperDetected,
        }),
        injectedTopicKeys: injectedKeys,
        wallClockMs,
        chatTurns: wire.chatTurns,
        classifierRpcs: wire.classifierRpcs,
        clsCostRatio: opts.clsCostRatio,
        effectiveMode,
      });

      if (sSpec.evaluatedForUtility) {
        primaryMetrics = metrics;
        decisionLogLines = memrecLines;
      } else {
        acquisitionMetrics = metrics;
        acquisitionDecisionLogLines = memrecLines;
      }
    }
    } finally {
      if (params.isolateEnvAgentDir) {
        if (prevEnvAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
        else process.env.PI_CODING_AGENT_DIR = prevEnvAgentDir;
      }
    }

    if (!primaryMetrics) {
      throw new Error(`Task ${task.id} has no evaluatedForUtility session`);
    }

    if (arm === "B3_memrec") {
      const expectedMode = opts.memrecMode;
      const unexpectedModeLine = [
        ...decisionLogLines,
        ...(acquisitionDecisionLogLines ?? []),
      ].find((l) => l.mode !== expectedMode);
      if (decisionLogLines.length === 0 || unexpectedModeLine !== undefined) {
        throw new Error(
          `B3_memrec validity gate failed on ${task.id}: decisionLogLines=${decisionLogLines.length}, mode=${String(unexpectedModeLine?.mode ?? "missing")} (expected ${expectedMode})`,
        );
      }
      if (
        expectedMode === "lexical" &&
        (primaryMetrics.classifierRpcCount !== 0 ||
          (acquisitionMetrics?.classifierRpcCount ?? 0) !== 0)
      ) {
        throw new Error(
          `B3_memrec lexical validity gate failed on ${task.id}: expected 0 classifier RPCs, got primary=${primaryMetrics.classifierRpcCount} acq=${acquisitionMetrics?.classifierRpcCount ?? 0}`,
        );
      }
    }

    return {
      taskId: task.id,
      regime: task.regime,
      arm,
      repeatIndex,
      primary: primaryMetrics,
      acquisitionSession: acquisitionMetrics,
      amortizedTokensEffCompute:
        primaryMetrics.tokensEffCompute + (acquisitionMetrics?.tokensEffCompute ?? 0),
      amortizedTokensEffBilling:
        primaryMetrics.tokensEffBilling + (acquisitionMetrics?.tokensEffBilling ?? 0),
      amortizedTokensEffRawUncached:
        primaryMetrics.tokensEffRawUncached +
        (acquisitionMetrics?.tokensEffRawUncached ?? 0),
      decisionLogLines,
      ...(acquisitionDecisionLogLines ? { acquisitionDecisionLogLines } : {}),
      acquiredRepoMemoryFiles,
      acquiredNewCardCount,
    };
  } finally {
    await proxy.close().catch(() => {});
    try {
      fs.rmSync(runRoot, { recursive: true, force: true });
    } catch {
      // outer cleanup retries on Windows if transiently locked
    }
  }
}

export async function runCodingUtilityBenchmark(
  opts: BenchmarkCliOptions,
): Promise<UtilityBenchReport> {
  const startMs = performance.now();
  const arms = resolveArms(opts);
  const needsClassifier = opts.memrecMode === "enforce" && arms.includes("B3_memrec");
  if (opts.mode === "live") {
    if (!opts.chatEndpoint) {
      throw new Error("Live mode requires --chat-endpoint");
    }
    if (needsClassifier && !opts.classifierEndpoint) {
      throw new Error("Live mode with --memrec-mode enforce and B3_memrec requires --classifier-endpoint");
    }
    if (opts.classifierEndpoint) {
      assertIsolatedEndpoints({
        chatEndpoint: opts.chatEndpoint,
        classifierEndpoint: opts.classifierEndpoint,
        allowSharedEndpoint: opts.allowSharedEndpoint,
      });
    }
  }

  const suite = JSON.parse(fs.readFileSync(opts.suitePath, "utf8")) as UtilityBenchSuite;
  const distractorPath = path.resolve(path.dirname(opts.suitePath), suite.distractorBankPath);
  const distractors = JSON.parse(fs.readFileSync(distractorPath, "utf8")) as SeedMemorySpec[];
  const goldenTurns = loadGoldenTurns(GOLDEN_TURNS_PATH);
  const goldenStagingLessons = loadGoldenStagingLessons(GOLDEN_TURNS_PATH);
  assertDisjointFromGoldenTurns(goldenTurns, distractors, suite, goldenStagingLessons);

  const selectedTasks = suite.tasks.filter((t) => {
    if (opts.regimes && !opts.regimes.includes(t.regime)) return false;
    if (opts.taskIds && !opts.taskIds.includes(t.id)) return false;
    return true;
  });
  if (selectedTasks.length === 0) {
    throw new Error("No benchmark tasks matched the provided --regimes / --tasks filters");
  }
  const suiteRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-memrec-ubench-"));
  const savedEnv = {
    HOME: process.env.HOME,
    USERPROFILE: process.env.USERPROFILE,
    PI_CODING_AGENT_DIR: process.env.PI_CODING_AGENT_DIR,
    PI_SKIP_VERSION_CHECK: process.env.PI_SKIP_VERSION_CHECK,
    GIT_CONFIG_NOSYSTEM: process.env.GIT_CONFIG_NOSYSTEM,
    GIT_PAGER: process.env.GIT_PAGER,
    PAGER: process.env.PAGER,
    NODE_TEST_CONTEXT: process.env.NODE_TEST_CONTEXT,
  };
  const isolatedHome = path.join(suiteRoot, "empty-home");
  const emptyAgent = path.join(isolatedHome, ".pi", "agent");
  fs.mkdirSync(emptyAgent, { recursive: true });
  process.env.HOME = isolatedHome;
  process.env.USERPROFILE = isolatedHome;
  process.env.PI_CODING_AGENT_DIR = emptyAgent;
  process.env.PI_SKIP_VERSION_CHECK = "1";
  process.env.GIT_CONFIG_NOSYSTEM = "1";
  process.env.GIT_PAGER = "cat";
  process.env.PAGER = "cat";
  delete process.env.NODE_TEST_CONTEXT;

  try {
    // Obtain calibration record once per suite run (skipped in 0-RPC lexical mode).
    let calibration: CalibrationRecord | null = null;
    if (opts.memrecMode === "enforce") {
      if (opts.mode === "live" && opts.calibrationFile) {
        if (!fs.existsSync(opts.calibrationFile)) {
          throw new Error(`Calibration file not found: ${opts.calibrationFile}`);
        }
        calibration = JSON.parse(fs.readFileSync(opts.calibrationFile, "utf8")) as CalibrationRecord;
        const check = validateActiveCalibration({
          calibration,
          model: {
            id: opts.classifierModel,
            api: opts.classifierApi as ClassifierApi,
            provider: opts.classifierProvider,
          },
          explicitTemperature: calibration.temperature ?? 0,
          alpha: calibration.alpha ?? DEFAULT_CALIBRATION_ALPHA,
          minAuroc: DEFAULT_MIN_AUROC,
        });
        if (!check.ok) {
          throw new Error(`Invalid --calibration-file (${opts.calibrationFile}): ${check.reason}`);
        }
      } else {
        const calProxy = await startWireProxy({
          mode: opts.mode,
          goldenTurns,
          goldenStagingLessons,
          live:
            opts.mode === "live"
              ? {
                  chatEndpoint: opts.chatEndpoint!,
                  classifierEndpoint: opts.classifierEndpoint,
                  classifierApiKey: opts.classifierApiKey,
                  classifierApi: opts.classifierApi,
                  allowSharedEndpoint: opts.allowSharedEndpoint,
                }
              : undefined,
        });
        try {
          const calOpts = parseCalibrateCliArgs(
            [
              "--endpoint",
              calProxy.baseUrl,
              "--provider",
              opts.classifierProvider,
              "--model",
              opts.classifierModel,
              "--api",
              opts.classifierApi,
              "--golden",
              GOLDEN_TURNS_PATH,
              "--out",
              path.join(suiteRoot, "calibration.json"),
            ],
            PROJECT_ROOT,
          );
          const calRes = await runLiveCalibration({ options: calOpts });
          if (!calRes.passedGate) {
            throw new Error(
              `Startup calibration failed gate (AUROC=${calRes.record.auroc.toFixed(3)}, risk=${calRes.record.conformalTurnRiskBound.toFixed(3)})`,
            );
          }
          calibration = calRes.record;
        } finally {
          await calProxy.close().catch(() => {});
        }
      }
    }

    // Build each task's authentic git template ONCE.
    // Never copy template global memories into a shared PI_CODING_AGENT_DIR;
    // every arm run uses its own isolated per-run sandbox.globalMemDir.
    const templates = new Map<string, TaskTemplateHandle>();
    for (const task of selectedTasks) {
      templates.set(
        task.id,
        buildTaskTemplate({
          templateRoot: path.join(suiteRoot, "templates", task.id),
          task,
          distractors,
        }),
      );
    }

    // Build Latin-square rotated job list across arms.
    const jobs: Array<{ task: UtilityBenchTask; arm: BenchArm; repeatIndex: number }> = [];
    for (let r = 0; r < opts.repeats; r += 1) {
      for (let ti = 0; ti < selectedTasks.length; ti += 1) {
        const task = selectedTasks[ti]!;
        const offset = (ti + r) % arms.length;
        for (let ai = 0; ai < arms.length; ai += 1) {
          jobs.push({ task, arm: arms[(ai + offset) % arms.length]!, repeatIndex: r });
        }
      }
    }

    // Serial execution in live mode (local --parallel 1 safety); configurable in deterministic CI.
    const concurrency = opts.mode === "live" ? 1 : (opts.concurrency ?? 6);
    const runs: TaskArmRunResult[] = new Array(jobs.length);
    let cursor = 0;
    let completed = 0;
    const worker = async (): Promise<void> => {
      while (cursor < jobs.length) {
        const idx = cursor++;
        const job = jobs[idx]!;
        const res = await runSingleArm({
          suiteRoot,
          task: job.task,
          template: templates.get(job.task.id)!,
          arm: job.arm,
          repeatIndex: job.repeatIndex,
          opts,
          goldenTurns,
          goldenStagingLessons,
          calibration,
          isolateEnvAgentDir: concurrency === 1,
        });
        runs[idx] = res;
        completed += 1;
        if (opts.mode === "live") {
          const s1Suffix = res.acquisitionSession
            ? ` s1=${res.acquisitionSession.agentTurns}t${res.acquisitionSession.hitTurnCap ? "(cap)" : ""} acq=${res.acquiredNewCardCount}`
            : "";
          process.stderr.write(
            `[bench ${completed}/${jobs.length}] ${job.task.id} ${job.arm} r=${job.repeatIndex + 1} pass=${res.primary.passAtMaxTurns} fvpr=${res.primary.firstPostEditVerifyPassed} turns=${res.primary.agentTurns} inj=${res.primary.injectedCardCount} rpc=${res.primary.classifierRpcCount}${s1Suffix} wall=${(res.primary.wallClockMs / 1000).toFixed(1)}s\n`,
          );
        }
      }
    };
    await Promise.all(Array.from({ length: Math.min(concurrency, jobs.length) }, () => worker()));

    // Fail the validity gate if >5% of B3_memrec classifier RPCs timed out, aborted, or returned non-2xx.
    const b3Rpcs = runs
      .filter((r) => r.arm === "B3_memrec")
      .flatMap((r) => [
        ...r.primary.classifierRpcs,
        ...(r.acquisitionSession?.classifierRpcs ?? []),
      ]);
    const b3Failed = b3Rpcs.filter(
      (c) => c.timedOutOrAborted || c.httpStatus < 200 || c.httpStatus >= 300,
    ).length;
    if (b3Rpcs.length > 0 && b3Failed / b3Rpcs.length > 0.05) {
      throw new Error(
        `B3_memrec classifier failure rate ${(b3Failed / b3Rpcs.length * 100).toFixed(1)}% (${b3Failed}/${b3Rpcs.length}) exceeded 5% validity gate`,
      );
    }

    const report: UtilityBenchReport = {
      suiteId: suite.suiteId,
      mode: opts.mode,
      arms,
      clsCostRatio: opts.clsCostRatio,
      bootstrapSeed: opts.bootstrapSeed,
      elapsedMs: performance.now() - startMs,
      calibrationProvider: calibration?.provider ?? "none",
      calibrationModel:
        calibration?.model ??
        (opts.memrecMode === "lexical" ? "lexical-0-rpc" : "none"),
      runs,
      pairedDeltas: buildPairedDeltaReports(runs, arms, opts.bootstrapSeed),
    };

    if (opts.jsonOut) {
      fs.mkdirSync(path.dirname(opts.jsonOut), { recursive: true });
      fs.writeFileSync(opts.jsonOut, `${JSON.stringify(report, null, 2)}\n`, "utf8");
    }
    if (opts.mdOut) {
      fs.mkdirSync(path.dirname(opts.mdOut), { recursive: true });
      fs.writeFileSync(opts.mdOut, renderUtilityBenchMarkdown(report), "utf8");
    }
    return report;
  } finally {
    await disposeAllActiveRealPiSessions();
    for (const [k, v] of Object.entries(savedEnv)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
    for (let attempt = 0; attempt < 5; attempt += 1) {
      try {
        fs.rmSync(suiteRoot, { recursive: true, force: true });
        break;
      } catch {
        await new Promise((r) => setTimeout(r, 60));
      }
    }
  }
}

function printHelp(): void {
  console.log(`Usage: node scripts/benchmark-coding-utility.ts [options]
  --mode <deterministic|live>      Execution mode (default: deterministic)
  --memrec-mode <enforce|lexical>  B3_memrec mode (default: enforce; lexical = 0-RPC, no classifier)
  --suite <path>                   Suite JSON (default: eval/utility-bench/suite.json)
  --arms <csv>                     Subset of arms (B0_cold,B1_agents_md,B2_naive_rag,B2_naive_sysprompt,B2b_strong_rag,B3_memrec)
  --b2-channel <custom_message|system_prompt|both>  B2 injection channel (default: custom_message)
  --regimes <csv>                  Subset of regimes
  --tasks <csv>                    Subset of task IDs
  --repeats <int>                  Repeats per task/arm (default: 1)
  --concurrency <int>              Parallel workers in deterministic mode (default: 6)
  --chat-endpoint <url>            Live OpenAI-compatible chat base URL
  --chat-model <id>                Chat model ID
  --chat-api-key <key>             Chat API key
  --chat-temperature <float>       Chat temperature (default: 0)
  --classifier-endpoint <url>      Isolated live classifier base URL (INV-2)
  --classifier-provider <name>     Classifier provider
  --classifier-model <id>          Classifier model ID
  --classifier-api <name>          Classifier API (default: typesafe-system-one)
  --classifier-api-key <key>       Classifier API key
  --calibration-file <path>        Pre-calibrated JSON file for live mode
  --cls-cost-ratio <float>         Billing weight for classifier tokens (default: 0.05)
  --llama-cpp-erase-slots          POST /slots/0?action=erase before each live run
  --allow-shared-endpoint          Permit shared host:port for multi-tenant cloud routers
  --bootstrap-seed <int>           PRNG seed for paired bootstrap CIs (default: 20261225)
  --session-timeout-ms <ms>        Per-session live timeout in ms, 0 to disable (default: 180000)
  --json-out <path>                Write raw JSON report
  --md-out <path>                  Write Markdown report`);
}

async function main(): Promise<void> {
  const opts = parseBenchmarkArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    return;
  }
  const report = await runCodingUtilityBenchmark(opts);
  console.log(renderUtilityBenchMarkdown(report));
}

const isDirectEntry =
  typeof process.argv[1] === "string" &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isDirectEntry) {
  main().catch((err) => {
    console.error(err instanceof Error ? err.stack ?? err.message : String(err));
    process.exitCode = 1;
  });
}
