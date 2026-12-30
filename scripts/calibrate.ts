#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type {
  ClassifierAnswer,
  ClassifierApi,
  ClassifierContext,
  ClassifierModel,
  ClassifierOptions,
  ClassifierResult,
  Usage,
} from "@earendil-works/pi-ai";
import { classify as classifyLlamaCpp } from "@earendil-works/pi-ai/api/llama-cpp-classify";
import {
  getRepoCorpusStats,
  openSqlite,
  recallCandidates,
  resolveCanonicalRepo,
  tokenizeCodeAndText,
  writeFileAtomicSync,
} from "../src/db.ts";
import { loadMemrecConfig, resolveCalibrationFilePath } from "../src/index.ts";
import {
  computePairLevelAuroc,
  computeTieSafeConformalCutoff,
  DEFAULT_CALIBRATION_ALPHA,
  DEFAULT_MAX_INJECT,
  DEFAULT_MIN_AUROC,
  DEFAULT_SECOND_CARD_MAX_GAP,
  DEFAULT_SECOND_CARD_MIN_PROB,
  DEFAULT_ZERO_RPC_THRESHOLDS,
  evaluateGoldenTurnsForCalibration,
  parseGoldenStagingLessonsJson,
  parseGoldenTurnsJson,
  REGIME_DISPLAY_ORDER,
  resolveCalibrationThresholds,
  scoreZeroRpcCandidates,
  STAGE2_TEMPERATURE,
  type CalibrationRecord,
  type ClassifierClient,
  type GoldenStagingLessonSpec,
  type GoldenTurnRegime,
  type GoldenTurnSpec,
} from "../src/scorer.ts";

export { resolveCalibrationThresholds };

export interface GoldenTurnEntry extends GoldenTurnSpec {
  category?: string;
  hasPositive?: boolean;
}

export interface CalibrateCliOptions {
  endpoint: string;
  provider: string;
  model: string;
  api: ClassifierApi;
  apiKey?: string;
  goldenPath: string;
  outPath: string;
  alpha: number;
  minAuroc: number;
  timeoutMs: number;
  temperature: number;
  noHardNegatives?: boolean;
  lexical?: boolean;
  replayPath?: string;
  thresholdOverride?: number;
  help: boolean;
}

export interface LiveCalibrationRunResult {
  ok: boolean;
  passedGate: boolean;
  written: boolean;
  record: CalibrationRecord;
  outPath: string;
  turnsEvaluated: number;
  failedTurns: Array<{ id: string; error: string }>;
  stagingLessonsEvaluated?: number;
  failedStagingLessons?: Array<{ id: string; error: string }>;
}

export interface DecisionTraceEntry {
  timestamp?: string;
  mode?: string;
  trigger?: string;
  promptHash?: string;
  skippedTier0?: boolean;
  stage1Count?: number;
  stage1TopicKeys?: string[];
  gateScore?: number;
  gatePassed?: boolean;
  scoresByTopicKey?: Record<string, number>;
  wouldInjectIds?: number[];
  injectedIds?: number[];
  suppressedOrphanedIds?: number[];
  driftedIds?: number[];
  latencyMs?: number;
  timedOut?: boolean;
  error?: string;
}

export interface ReplaySummary {
  totalTurns: number;
  tier0Skipped: number;
  scoredTurns: number;
  observeTurns: number;
  enforceTurns: number;
  lexicalTurns: number;
  actualInjectedTurns: number;
  simulatedInjectedTurns: number;
  simulatedInjectionRate: number;
  gateThreshold: number;
  candidateThreshold: number;
  timeouts: number;
  errors: number;
  latencyP50Ms: number;
  latencyP95Ms: number;
  topTriggeredTopicKeys: Array<{ topicKey: string; count: number }>;
}

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_GOLDEN_PATH = path.resolve(SCRIPT_DIR, "..", "eval", "golden-turns.json");
const SUPPORTED_CALIBRATE_APIS = new Set<ClassifierApi>([
  "typesafe-system-one",
  "pi-decision",
  "llama-cpp-classify",
]);
const ZERO_USAGE: Usage = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

function asRecord(v: unknown): Record<string, unknown> | null {
  return v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : null;
}

export function parseCalibrateCliArgs(
  argv: readonly string[],
  cwd: string = process.cwd(),
): CalibrateCliOptions {
  const { repoRoot, commonRoot } = resolveCanonicalRepo(cwd);
  const cfg = loadMemrecConfig(repoRoot, undefined, commonRoot);

  const opts: CalibrateCliOptions = {
    endpoint:
      process.env.MEMREC_CLASSIFIER_URL ??
      "http://127.0.0.1:8082/v1",
    provider: cfg.classifier.provider ?? "typesafe",
    model: cfg.classifier.model ?? "jev-latest",
    api: "typesafe-system-one",
    apiKey:
      process.env.MEMREC_CLASSIFIER_API_KEY ??
      process.env.TYPESAFE_API_KEY ??
      process.env.OPENROUTER_API_KEY ??
      undefined,
    goldenPath: DEFAULT_GOLDEN_PATH,
    outPath: path.resolve(repoRoot, cfg.calibrationFile),
    alpha: cfg.alpha ?? DEFAULT_CALIBRATION_ALPHA,
    minAuroc: cfg.minAuroc ?? DEFAULT_MIN_AUROC,
    timeoutMs: 5000,
    temperature: cfg.classifier.temperature ?? STAGE2_TEMPERATURE,
    noHardNegatives: false,
    help: false,
  };

  let explicitOut = false;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!;
    const next = (): string => {
      const val = argv[i + 1];
      if (val === undefined) {
        throw new Error(`Missing value for ${arg}`);
      }
      i += 1;
      return val;
    };

    if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else if (arg === "--endpoint") {
      opts.endpoint = next();
    } else if (arg === "--provider") {
      opts.provider = next();
    } else if (arg === "--model") {
      opts.model = next();
    } else if (arg === "--api") {
      opts.api = next() as ClassifierApi;
    } else if (arg === "--api-key") {
      opts.apiKey = next();
    } else if (arg === "--golden") {
      opts.goldenPath = path.resolve(cwd, next());
    } else if (arg === "--out") {
      opts.outPath = path.resolve(cwd, next());
      explicitOut = true;
    } else if (arg === "--alpha") {
      opts.alpha = Number(next());
    } else if (arg === "--min-auroc") {
      opts.minAuroc = Number(next());
    } else if (arg === "--timeout-ms") {
      opts.timeoutMs = Number(next());
    } else if (arg === "--temperature") {
      opts.temperature = Number(next());
    } else if (arg === "--no-hard-negatives") {
      opts.noHardNegatives = true;
    } else if (arg === "--lexical") {
      opts.lexical = true;
    } else if (arg === "--replay") {
      opts.replayPath = path.resolve(cwd, next());
    } else if (arg === "--threshold") {
      opts.thresholdOverride = Number(next());
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`);
    }
  }

  if (opts.replayPath && !explicitOut) {
    opts.outPath = resolveCalibrationFilePath(repoRoot, cfg, commonRoot);
  }

  if (!SUPPORTED_CALIBRATE_APIS.has(opts.api)) {
    throw new Error(
      `Invalid --api value: ${String(opts.api)} (must be typesafe-system-one | pi-decision | llama-cpp-classify)`,
    );
  }
  if (!opts.replayPath && !opts.lexical) {
    let parsedEndpoint: URL;
    try {
      parsedEndpoint = new URL(opts.endpoint);
    } catch {
      throw new Error(`Invalid --endpoint URL: ${opts.endpoint}`);
    }
    if (parsedEndpoint.protocol !== "http:" && parsedEndpoint.protocol !== "https:") {
      throw new Error(
        `Invalid --endpoint protocol: ${parsedEndpoint.protocol} (must be http: or https:)`,
      );
    }
  }
  if (!Number.isFinite(opts.alpha) || opts.alpha <= 0 || opts.alpha >= 1) {
    throw new Error(`Invalid --alpha value: ${opts.alpha} (must be in (0, 1))`);
  }
  if (!Number.isFinite(opts.minAuroc) || opts.minAuroc < 0 || opts.minAuroc > 1) {
    throw new Error(`Invalid --min-auroc value: ${opts.minAuroc} (must be in [0, 1])`);
  }
  if (!Number.isFinite(opts.timeoutMs) || opts.timeoutMs <= 0) {
    throw new Error(`Invalid --timeout-ms value: ${opts.timeoutMs} (must be > 0)`);
  }
  if (!Number.isFinite(opts.temperature)) {
    throw new Error(`Invalid --temperature value: ${opts.temperature} (must be finite)`);
  }
  if (
    opts.thresholdOverride !== undefined &&
    (!Number.isFinite(opts.thresholdOverride) ||
      opts.thresholdOverride < 0 ||
      opts.thresholdOverride > 1)
  ) {
    throw new Error(
      `Invalid --threshold value: ${opts.thresholdOverride} (must be in [0, 1])`,
    );
  }

  return opts;
}

export function loadGoldenTurns(goldenPath: string): GoldenTurnEntry[] {
  return parseGoldenTurnsJson(
    fs.readFileSync(goldenPath, "utf8"),
    goldenPath,
  ) as GoldenTurnEntry[];
}

export function loadGoldenStagingLessons(goldenPath: string): GoldenStagingLessonSpec[] {
  return parseGoldenStagingLessonsJson(fs.readFileSync(goldenPath, "utf8"));
}

function parseWireAnswers(
  rawAnswers: unknown,
  context: ClassifierContext,
): Record<string, ClassifierAnswer> {
  const rec = asRecord(rawAnswers);
  if (!rec) {
    throw new Error("Classifier HTTP response missing `answers` object");
  }
  const out: Record<string, ClassifierAnswer> = {};
  for (const id of Object.keys(context.questions)) {
    const ans = asRecord(rec[id]);
    if (!ans) {
      throw new Error(`Classifier HTTP response missing answer for "${id}"`);
    }
    if (ans.type === "noul" && typeof ans.noul === "number") {
      out[id] = { type: "bool", probability: ans.noul };
    } else if (ans.type === "bool" && typeof ans.probability === "number") {
      out[id] = { type: "bool", probability: ans.probability };
    } else if (typeof ans.probability === "number") {
      out[id] = { type: "bool", probability: ans.probability };
    } else if (typeof ans.noul === "number") {
      out[id] = { type: "bool", probability: ans.noul };
    } else {
      throw new Error(`Classifier HTTP response invalid bool answer for "${id}"`);
    }
  }
  return out;
}

/**
 * Lightweight standalone HTTP classifier client supporting both
 * `typesafe-system-one` (`POST <baseUrl>/systemone`, wire `noul` <-> `bool`)
 * and `pi-decision` (`POST <baseUrl>/decision`).
 */
export function createHttpClassifierClient(options: {
  apiKey?: string;
  fetchImpl?: typeof fetch;
} = {}): ClassifierClient {
  const fetchFn = options.fetchImpl ?? globalThis.fetch;

  return {
    async classify(
      model: ClassifierModel<ClassifierApi>,
      context: ClassifierContext,
      classifyOpts?: ClassifierOptions,
    ): Promise<ClassifierResult> {
      if (model.api === "llama-cpp-classify") {
        return classifyLlamaCpp(model, context, {
          ...classifyOpts,
          ...(options.apiKey ? { apiKey: options.apiKey } : {}),
          ...(options.fetchImpl ? { fetch: options.fetchImpl } : {}),
        });
      }

      const base = model.baseUrl
        .replace(/\/+$/u, "")
        .replace(/\/(?:systemone|decision)$/iu, "");
      const isDecision = model.api === "pi-decision";
      const url = isDecision ? `${base}/decision` : `${base}/systemone`;

      const headers: Record<string, string> = {
        "content-type": "application/json",
      };
      if (options.apiKey) {
        headers.authorization = `Bearer ${options.apiKey}`;
      }

      const body = isDecision
        ? {
            model: model.id,
            context,
            options: classifyOpts?.sessionId
              ? { sessionId: classifyOpts.sessionId }
              : undefined,
          }
        : {
            model: model.id,
            state: context.state,
            questions: Object.fromEntries(
              Object.entries(context.questions).map(([id, q]) => [
                id,
                q.type === "bool" ? { ...q, type: "noul" } : q,
              ]),
            ),
            ...(typeof classifyOpts?.temperature === "number"
              ? { temperature: classifyOpts.temperature }
              : {}),
          };

      const res = await fetchFn(url, {
        method: "POST",
        headers,
        body: JSON.stringify(body),
        signal: classifyOpts?.signal,
      });

      if (!res.ok) {
        const errText = await res.text().catch(() => "");
        throw new Error(
          `Classifier endpoint ${url} returned HTTP ${res.status}${errText ? `: ${errText.slice(0, 200)}` : ""}`,
        );
      }

      const json = (await res.json()) as Record<string, unknown>;
      const answers = parseWireAnswers(json.answers ?? json, context);
      const usage = (asRecord(json.usage) as Usage | null) ?? ZERO_USAGE;

      return {
        answers,
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage,
        stopReason: "stop",
        timestamp: Date.now(),
      };
    },
  };
}

export async function runLiveCalibration(params: {
  options: CalibrateCliOptions;
  classifier?: ClassifierClient;
}): Promise<LiveCalibrationRunResult> {
  const { options } = params;
  const turns = loadGoldenTurns(options.goldenPath);
  const stagingLessons = loadGoldenStagingLessons(options.goldenPath);
  const classifier =
    params.classifier ??
    createHttpClassifierClient({ apiKey: options.apiKey });

  const model: ClassifierModel<ClassifierApi> = {
    type: "classifier",
    id: options.model,
    name: options.model,
    api: options.api,
    provider: options.provider,
    baseUrl: options.endpoint,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 16384,
  };

  const evalRes = await evaluateGoldenTurnsForCalibration({
    turns,
    stagingLessons,
    classifier,
    model,
    alpha: options.alpha,
    minAuroc: options.minAuroc,
    timeoutMs: options.timeoutMs,
    temperature: options.temperature,
    includePositiveTurnHardNegatives: !options.noHardNegatives,
  });

  const record = evalRes.record!;
  const passedGate = evalRes.passedGate;

  let written = false;
  if (passedGate) {
    writeFileAtomicSync(options.outPath, `${JSON.stringify(record, null, 2)}\n`);
    written = true;
  }

  return {
    ok: evalRes.ok,
    passedGate,
    written,
    record,
    outPath: options.outPath,
    turnsEvaluated: evalRes.turnsEvaluated,
    failedTurns: evalRes.failedTurns,
    stagingLessonsEvaluated: evalRes.stagingLessonsEvaluated,
    failedStagingLessons: evalRes.failedStagingLessons,
  };
}

function percentile(sortedAsc: readonly number[], p: number): number {
  if (sortedAsc.length === 0) return 0;
  const idx = Math.min(
    sortedAsc.length - 1,
    Math.max(0, Math.ceil((p / 100) * sortedAsc.length) - 1),
  );
  return sortedAsc[idx]!;
}

/**
 * Replays `.pi/memrec-decisions.jsonl` offline against calibrated (or
 * overridden) gate and candidate thresholds to audit firing rate, latency, and
 * top-triggered memory cards.
 */
export function replayDecisionLog(params: {
  replayPath: string;
  calibrationPath?: string;
  thresholdOverride?: number;
  maxInject?: number;
}): ReplaySummary {
  if (!fs.existsSync(params.replayPath)) {
    throw new Error(`Decision trace file not found: ${params.replayPath}`);
  }

  const maxInject =
    typeof params.maxInject === "number" &&
    Number.isFinite(params.maxInject) &&
    params.maxInject >= 0
      ? Math.floor(params.maxInject)
      : DEFAULT_MAX_INJECT;

  let gateThreshold = 0.5;
  let candidateThreshold = 0.5;
  let loadedCalibration: CalibrationRecord | null = null;
  const hasOverride =
    typeof params.thresholdOverride === "number" &&
    Number.isFinite(params.thresholdOverride);

  if (hasOverride) {
    gateThreshold = params.thresholdOverride!;
    candidateThreshold = params.thresholdOverride!;
  } else if (params.calibrationPath && fs.existsSync(params.calibrationPath)) {
    try {
      const parsed = JSON.parse(
        fs.readFileSync(params.calibrationPath, "utf8"),
      ) as unknown;
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        const cal = parsed as CalibrationRecord;
        loadedCalibration = cal;
        if (typeof cal.gateThreshold === "number" && Number.isFinite(cal.gateThreshold)) {
          gateThreshold = cal.gateThreshold;
        }
        if (
          typeof cal.candidateThreshold === "number" &&
          Number.isFinite(cal.candidateThreshold)
        ) {
          candidateThreshold = cal.candidateThreshold;
        }
      }
    } catch {
      // fall back to 0.5
    }
  }

  const lines = fs.readFileSync(params.replayPath, "utf8").split(/\r?\n/);
  let totalTurns = 0;
  let tier0Skipped = 0;
  let scoredTurns = 0;
  let observeTurns = 0;
  let enforceTurns = 0;
  let lexicalTurns = 0;
  let actualInjectedTurns = 0;
  let simulatedInjectedTurns = 0;
  let timeouts = 0;
  let errors = 0;
  const latencies: number[] = [];
  const topicTriggerCounts = new Map<string, number>();

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;
    let entry: DecisionTraceEntry;
    try {
      entry = JSON.parse(trimmed) as DecisionTraceEntry;
    } catch {
      continue;
    }
    if (entry.trigger === "settle_stage") {
      continue;
    }
    totalTurns += 1;
    if (entry.mode === "enforce") enforceTurns += 1;
    else if (entry.mode === "lexical") lexicalTurns += 1;
    else observeTurns += 1;

    if (entry.skippedTier0) {
      tier0Skipped += 1;
      continue;
    }

    if (entry.timedOut) timeouts += 1;
    if (entry.error) errors += 1;
    if (typeof entry.latencyMs === "number" && Number.isFinite(entry.latencyMs) && entry.latencyMs > 0) {
      latencies.push(entry.latencyMs);
    }

    if ((entry.stage1Count ?? 0) > 0) {
      scoredTurns += 1;
    }

    if (Array.isArray(entry.injectedIds) && entry.injectedIds.length > 0) {
      actualInjectedTurns += 1;
    }

    if (entry.mode === "lexical") {
      const entryRegime: GoldenTurnRegime =
        entry.trigger === "tool_result"
          ? "file_jit"
          : entry.trigger === "tool_result_stderr"
            ? "stderr_jit"
            : "turn0";
      const scores = entry.scoresByTopicKey ?? {};
      const scoreKeys = Object.keys(scores);
      if (
        !(entry as Record<string, unknown>).deterministicPathMatch &&
        scoreKeys.length > 0
      ) {
        const thr =
          hasOverride && typeof params.thresholdOverride === "number"
            ? params.thresholdOverride
            : DEFAULT_ZERO_RPC_THRESHOLDS[entryRegime];
        const sortedPassing = Object.entries(scores)
          .filter(
            (pair): pair is [string, number] =>
              typeof pair[1] === "number" && pair[1] >= thr - 1e-12,
          )
          .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
        const passing: Array<[string, number]> = [];
        if (sortedPassing.length > 0 && maxInject > 0) {
          const top1Score = sortedPassing[0]![1];
          const secondFloor = Math.max(
            thr,
            entryRegime === "stderr_jit"
              ? 0.8
              : entryRegime === "file_jit"
                ? 0.75
                : 0.72,
          );
          passing.push(sortedPassing[0]!);
          for (
            let idx = 1;
            idx < sortedPassing.length && passing.length < maxInject;
            idx += 1
          ) {
            const item = sortedPassing[idx]!;
            if (item[1] >= secondFloor && top1Score - item[1] <= 0.08 + 1e-9) {
              passing.push(item);
            }
          }
        }
        if (passing.length > 0) {
          simulatedInjectedTurns += 1;
          for (const [topicKey] of passing) {
            topicTriggerCounts.set(
              topicKey,
              (topicTriggerCounts.get(topicKey) ?? 0) + 1,
            );
          }
        }
      } else if (Array.isArray(entry.injectedIds) && entry.injectedIds.length > 0) {
        simulatedInjectedTurns += 1;
        const detKeys =
          scoreKeys.length > 0
            ? scoreKeys.filter((k) => (scores[k] ?? 0) >= 1 - 1e-9)
            : (entry.stage1TopicKeys ?? []).slice(0, entry.injectedIds.length);
        const countedKeys =
          detKeys.length > 0
            ? detKeys
            : (entry.stage1TopicKeys ?? []).slice(0, entry.injectedIds.length);
        for (const topicKey of countedKeys.slice(0, entry.injectedIds.length)) {
          topicTriggerCounts.set(
            topicKey,
            (topicTriggerCounts.get(topicKey) ?? 0) + 1,
          );
        }
      }
      continue;
    }

    const entryRegime: GoldenTurnRegime =
      entry.trigger === "tool_result"
        ? "file_jit"
        : entry.trigger === "tool_result_stderr"
          ? "stderr_jit"
          : "turn0";
    const entryThresholds =
      !hasOverride && loadedCalibration
        ? resolveCalibrationThresholds(loadedCalibration, entryRegime)
        : { gateThreshold, candidateThreshold };

    const gScore = typeof entry.gateScore === "number" ? entry.gateScore : 0;
    const scores = entry.scoresByTopicKey ?? {};
    if (gScore >= entryThresholds.gateThreshold && maxInject > 0) {
      const sortedPassing = Object.entries(scores)
        .filter((pair): pair is [string, number] =>
          typeof pair[1] === "number" && pair[1] >= entryThresholds.candidateThreshold,
        )
        .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
      // Mirror runtime selectDominantPassingCandidates slot-2+ dominance filter.
      // shortcut: decision logs omit [[wikilink]] edges, so linked companions below the
      // gap are not counted; log link edges if replay must match linked bundles exactly.
      const passing: Array<[string, number]> = [];
      if (sortedPassing.length > 0) {
        const top1Score = sortedPassing[0]![1];
        const secondFloor = Math.max(
          entryThresholds.candidateThreshold,
          DEFAULT_SECOND_CARD_MIN_PROB,
        );
        passing.push(sortedPassing[0]!);
        for (let idx = 1; idx < sortedPassing.length && passing.length < maxInject; idx += 1) {
          const item = sortedPassing[idx]!;
          if (
            item[1] >= secondFloor &&
            top1Score - item[1] <= DEFAULT_SECOND_CARD_MAX_GAP + 1e-9
          ) {
            passing.push(item);
          }
        }
      }
      if (passing.length > 0) {
        simulatedInjectedTurns += 1;
        for (const [topicKey] of passing) {
          topicTriggerCounts.set(
            topicKey,
            (topicTriggerCounts.get(topicKey) ?? 0) + 1,
          );
        }
      }
    }
  }

  latencies.sort((a, b) => a - b);
  const topTriggeredTopicKeys = [...topicTriggerCounts.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 10)
    .map(([topicKey, count]) => ({ topicKey, count }));

  return {
    totalTurns,
    tier0Skipped,
    scoredTurns,
    observeTurns,
    enforceTurns,
    lexicalTurns,
    actualInjectedTurns,
    simulatedInjectedTurns,
    simulatedInjectionRate:
      totalTurns > 0 ? simulatedInjectedTurns / totalTurns : 0,
    gateThreshold,
    candidateThreshold,
    timeouts,
    errors,
    latencyP50Ms: percentile(latencies, 50),
    latencyP95Ms: percentile(latencies, 95),
    topTriggeredTopicKeys,
  };
}

export interface LexicalRegimeMetrics {
  regime: GoldenTurnRegime;
  nPosTurns: number;
  nNegTurns: number;
  auroc: number;
  thresholdAtAlpha: number;
  empiricalFwerAtAlpha: number;
  top1RecallAtAlpha: number;
  thresholdAt10: number;
  empiricalFwerAt10: number;
  top1RecallAt10: number;
}

export interface LexicalCalibrationReport {
  turnsEvaluated: number;
  alpha: number;
  minAuroc: number;
  passedGate: boolean;
  regimes: Record<GoldenTurnRegime, LexicalRegimeMetrics>;
}

/**
 * Evaluates the 0-RPC `scoreZeroRpcCandidates` gate offline over `eval/golden-turns.json`
 * with zero HTTP calls and zero classifier dependencies.
 */
export function runLexicalCalibration(params: {
  goldenPath?: string;
  alpha?: number;
  minAuroc?: number;
} = {}): LexicalCalibrationReport {
  const goldenPath = params.goldenPath ?? DEFAULT_GOLDEN_PATH;
  const alpha = params.alpha ?? DEFAULT_CALIBRATION_ALPHA;
  const minAuroc = params.minAuroc ?? DEFAULT_MIN_AUROC;
  const turns = loadGoldenTurns(goldenPath);

  const buckets: Record<
    GoldenTurnRegime,
    Array<{ hasPos: boolean; expected: Set<string>; topKey: string | null; topScore: number }>
  > = { turn0: [], file_jit: [], stderr_jit: [] };

  for (const turn of turns) {
    const regime: GoldenTurnRegime = turn.regime ?? "turn0";
    const db = openSqlite(":memory:");
    try {
      let id = 1;
      for (const cand of Object.values(turn.candidates)) {
        const citations = (cand.citedPaths ?? []).map((p) => ({
          path: p,
          sha256: "0".repeat(64),
        }));
        const scopeId = cand.scope === "global" ? "global" : "repo_eval";
        db.prepare(
          `INSERT INTO memories (id, scope_id, topic_key, md_abs_path, md_rel_display, md_mtime_ms, kind, title, content, has_details, symbols_json, links_json, citations_json, paths_json, auto_inject, updated_at)
           VALUES (?, ?, ?, ?, ?, 1000, ?, ?, ?, 0, ?, ?, ?, '[]', 1, 1000)`,
        ).run(
          id,
          scopeId,
          cand.topic_key,
          `/tmp/${id}.md`,
          `${cand.topic_key}.md`,
          cand.kind,
          cand.title,
          cand.content,
          JSON.stringify(cand.symbols ?? []),
          JSON.stringify(cand.links ?? []),
          JSON.stringify(citations),
        );
        db.prepare(
          `INSERT INTO memories_fts(rowid, title_tok, symbols_tok, body_tok) VALUES (?, ?, ?, ?)`,
        ).run(
          id,
          tokenizeCodeAndText(`${cand.topic_key} ${cand.title}`),
          tokenizeCodeAndText(
            `${(cand.symbols ?? []).join(" ")} ${(cand.citedPaths ?? []).join(" ")}`,
          ),
          tokenizeCodeAndText(cand.content),
        );
        id += 1;
      }
      db.bumpMutationVersion();
      const queryText =
        regime === "turn0"
          ? turn.prompt
          : `${turn.prompt}\n${turn.recentContext ?? ""}`;
      const stage1 = recallCandidates(db, {
        repoId: "repo_eval",
        prompt: queryText,
        activeFiles: turn.activeFiles ?? [],
        limit: 12,
        pruneLexicalTail: true,
      });
      const stats = getRepoCorpusStats(db, "repo_eval");
      const activeFileLower = turn.activeFiles?.[0]?.toLowerCase();
      const fileCitingCount =
        regime === "file_jit" && activeFileLower
          ? Object.values(turn.candidates).filter((c) =>
              (c.citedPaths ?? []).some(
                (p) => p.toLowerCase() === activeFileLower,
              ),
            ).length
          : undefined;
      const res = scoreZeroRpcCandidates({
        prompt: turn.prompt,
        context: regime === "turn0" ? "" : (turn.recentContext ?? ""),
        regime,
        candidates: stage1,
        corpusNumCards: stats.numCards,
        tokenDocFreq: stats.tokenDocFreq,
        symbolDocFreq: stats.symbolDocFreq,
        ...(fileCitingCount !== undefined ? { fileCitingCount } : {}),
      });
      const top = res.scored[0];
      buckets[regime].push({
        hasPos: Boolean(turn.expectedPositiveKeys && turn.expectedPositiveKeys.length > 0),
        expected: new Set(turn.expectedPositiveKeys ?? []),
        topKey: top?.candidate.topic_key ?? null,
        topScore: top?.probability ?? 0,
      });
    } finally {
      db.close();
    }
  }

  const regimes = {} as Record<GoldenTurnRegime, LexicalRegimeMetrics>;
  let passedGate = true;
  for (const regime of REGIME_DISPLAY_ORDER) {
    const items = buckets[regime];
    const pos = items.filter((i) => i.hasPos);
    const neg = items.filter((i) => !i.hasPos);
    const auroc = computePairLevelAuroc(
      pos.map((i) => i.topScore),
      neg.map((i) => i.topScore),
    );
    const thrAlpha = computeTieSafeConformalCutoff(
      neg.map((i) => i.topScore),
      alpha,
    );
    const thr10 = computeTieSafeConformalCutoff(
      neg.map((i) => i.topScore),
      0.1,
    );
    const fpAlpha = neg.filter((i) => i.topScore >= thrAlpha).length;
    const tpAlpha = pos.filter(
      (i) => i.topScore >= thrAlpha && i.topKey !== null && i.expected.has(i.topKey),
    ).length;
    const fp10 = neg.filter((i) => i.topScore >= thr10).length;
    const tp10 = pos.filter(
      (i) => i.topScore >= thr10 && i.topKey !== null && i.expected.has(i.topKey),
    ).length;
    if (auroc < minAuroc) passedGate = false;
    regimes[regime] = {
      regime,
      nPosTurns: pos.length,
      nNegTurns: neg.length,
      auroc,
      thresholdAtAlpha: thrAlpha,
      empiricalFwerAtAlpha: neg.length > 0 ? fpAlpha / neg.length : 0,
      top1RecallAtAlpha: pos.length > 0 ? tpAlpha / pos.length : 0,
      thresholdAt10: thr10,
      empiricalFwerAt10: neg.length > 0 ? fp10 / neg.length : 0,
      top1RecallAt10: pos.length > 0 ? tp10 / pos.length : 0,
    };
  }

  return {
    turnsEvaluated: turns.length,
    alpha,
    minAuroc,
    passedGate,
    regimes,
  };
}

function printUsage(): void {
  console.log(`Usage: node scripts/calibrate.ts [options]

Options:
  --endpoint <url>        Classifier base URL (default: http://127.0.0.1:8082/v1)
  --provider <name>       Provider name bound into calibration file
  --model <id>            Model ID bound into calibration file
  --api <name>            Classifier API (typesafe-system-one | pi-decision | llama-cpp-classify)
  --api-key <key>         Bearer API key (or env MEMREC_CLASSIFIER_API_KEY)
  --golden <path>         Path to golden-turns.json (default: eval/golden-turns.json)
  --out <path>            Output calibration JSON (default: .pi/memory-calibration.json)
  --alpha <float>         Max conformal turn FWER risk bound (default: 0.05)
  --min-auroc <float>     Minimum required pair-level AUROC (default: 0.75)
  --timeout-ms <int>      Per-turn HTTP timeout in ms (default: 5000)
  --temperature <float>   Classifier temperature bound into calibration file
  --no-hard-negatives     Disable positive-turn hard-negative candidate threshold lift
  --lexical               Evaluate 0-RPC lexical scorer offline (0 HTTP calls)
  --replay <jsonl>        Replay a .pi/memrec-decisions.jsonl log instead of live calibration
  --threshold <float>     Optional threshold override for --replay
  -h, --help              Show this help text`);
}

async function main(): Promise<void> {
  const options = parseCalibrateCliArgs(process.argv.slice(2));
  if (options.help) {
    printUsage();
    return;
  }

  if (options.lexical) {
    const report = runLexicalCalibration({
      goldenPath: options.goldenPath,
      alpha: options.alpha,
      minAuroc: options.minAuroc,
    });
    console.log("=== 0-RPC Lexical Calibration Report ===");
    console.log(`Golden Slates:     ${report.turnsEvaluated} evaluated (0 HTTP calls)`);
    for (const regime of REGIME_DISPLAY_ORDER) {
      const m = report.regimes[regime];
      console.log(
        `  - ${regime.padEnd(10)} n_pos=${String(m.nPosTurns).padStart(2)}, n_neg=${String(m.nNegTurns).padStart(2)}, AUROC=${m.auroc.toFixed(4)}, thr@${report.alpha}=${m.thresholdAtAlpha.toFixed(3)} (FWER=${m.empiricalFwerAtAlpha.toFixed(4)}, top1Rec=${m.top1RecallAtAlpha.toFixed(4)}), thr@0.10=${m.thresholdAt10.toFixed(3)} (FWER=${m.empiricalFwerAt10.toFixed(4)}, top1Rec=${m.top1RecallAt10.toFixed(4)})`,
      );
    }
    console.log(
      `Gate Verdict:      ${report.passedGate ? "PASS (all regimes AUROC >= minAuroc)" : "FAIL"}`,
    );
    if (!report.passedGate) {
      process.exitCode = 1;
    }
    return;
  }

  if (options.replayPath) {
    const { repoRoot, commonRoot } = resolveCanonicalRepo(process.cwd());
    const replayCfg = loadMemrecConfig(repoRoot, undefined, commonRoot);
    const summary = replayDecisionLog({
      replayPath: options.replayPath,
      calibrationPath: options.outPath,
      thresholdOverride: options.thresholdOverride,
      maxInject: replayCfg.maxInject,
    });
    console.log("=== Memrec Decision Trace Replay ===");
    console.log(`Trace file:        ${options.replayPath}`);
    console.log(
      `Turns:             ${summary.totalTurns} total (${summary.tier0Skipped} tier-0 skipped, ${summary.scoredTurns} scored, ${summary.observeTurns} observe / ${summary.enforceTurns} enforce / ${summary.lexicalTurns} lexical)`,
    );
    console.log(
      `Thresholds:        gate >= ${summary.gateThreshold.toFixed(4)}, candidate >= ${summary.candidateThreshold.toFixed(4)}`,
    );
    console.log(
      `Injections:        actual=${summary.actualInjectedTurns}, simulated=${summary.simulatedInjectedTurns} (${(summary.simulatedInjectionRate * 100).toFixed(1)}%)`,
    );
    console.log(
      `Latency / Health:  p50=${summary.latencyP50Ms.toFixed(1)}ms, p95=${summary.latencyP95Ms.toFixed(1)}ms, timeouts=${summary.timeouts}, errors=${summary.errors}`,
    );
    if (summary.topTriggeredTopicKeys.length > 0) {
      console.log("Top triggered cards:");
      for (const item of summary.topTriggeredTopicKeys) {
        console.log(`  - ${item.topicKey}: ${item.count}`);
      }
    }
    return;
  }

  const res = await runLiveCalibration({ options });
  const r = res.record;
  console.log("=== Turn-Level Conformal Calibration Report ===");
  console.log(`Provider / Model:  ${r.provider} / ${r.model}`);
  console.log(
    `Endpoint:          ${options.endpoint} (${options.api}, temp=${r.temperature ?? options.temperature})`,
  );
  console.log(`Prompt Schema:     ${r.promptSchemaHash}`);
  console.log(
    `Golden Slates:     ${res.turnsEvaluated} evaluated (${r.nPosTurns} positive, ${r.nNegTurns} negative, ${res.failedTurns.length} failed)`,
  );
  console.log(
    `Thresholds:        gate >= ${r.gateThreshold.toFixed(6)}, candidate >= ${r.candidateThreshold.toFixed(6)}`,
  );
  if (
    typeof r.marginalGateThreshold === "number" &&
    typeof r.marginalCandidateThreshold === "number"
  ) {
    console.log(
      `Marginal Cutoffs:  gate >= ${r.marginalGateThreshold.toFixed(6)}, candidate >= ${r.marginalCandidateThreshold.toFixed(6)}`,
    );
  }
  const cpUpperText =
    typeof r.clopperPearsonUpper95Fwer === "number"
      ? `, cpUpper95FWER=${r.clopperPearsonUpper95Fwer.toFixed(4)}`
      : "";
  const top1RecallText =
    typeof r.top1PositiveRecall === "number"
      ? `, top1Recall=${r.top1PositiveRecall.toFixed(4)}`
      : "";
  const allTurnFwerText =
    typeof r.allTurnEmpiricalFwer === "number"
      ? `, allTurnFWER=${r.allTurnEmpiricalFwer.toFixed(4)}`
      : "";
  console.log(
    `Metrics:           AUROC=${r.auroc.toFixed(4)} (min ${options.minAuroc}), riskBound=${r.conformalTurnRiskBound.toFixed(4)} (alpha ${options.alpha}), empiricalFWER=${r.empiricalTurnFwer.toFixed(4)}${cpUpperText}${allTurnFwerText}, turnRecall=${r.turnRecallAtThreshold.toFixed(4)}${top1RecallText}`,
  );
  if (
    typeof r.oofEmpiricalFwer === "number" &&
    typeof r.oofTop1Recall === "number"
  ) {
    const oofAllText =
      typeof r.oofAllTurnEmpiricalFwer === "number"
        ? `, oofAllTurnFWER=${r.oofAllTurnEmpiricalFwer.toFixed(4)}`
        : "";
    console.log(
      `5-Fold OOF:        oofEmpiricalFWER=${r.oofEmpiricalFwer.toFixed(4)}${oofAllText}, oofTop1Recall=${r.oofTop1Recall.toFixed(4)}`,
    );
  }
  if (r.regimeBreakdown && Object.keys(r.regimeBreakdown).length > 0) {
    console.log("Regime Breakdown (Mondrian per-regime / pooled fallback):");
    for (const regime of REGIME_DISPLAY_ORDER) {
      const diag = r.regimeBreakdown[regime];
      if (!diag) continue;
      const thresholdText =
        typeof diag.gateThreshold === "number" &&
        typeof diag.candidateThreshold === "number"
          ? `, gate>=${diag.gateThreshold.toFixed(4)}, cand>=${diag.candidateThreshold.toFixed(4)}${typeof diag.conformalRiskBound === "number" ? `, riskBound=${diag.conformalRiskBound.toFixed(4)}` : ""}`
          : " [pooled fallback]";
      const flag =
        (regime === "file_jit" || regime === "stderr_jit") &&
        diag.nNegTurns > 0 &&
        diag.empiricalFwer > 0.1
          ? "  [WARNING: subgroup FWER > 0.10]"
          : "";
      console.log(
        `  - ${regime.padEnd(10)} n_pos=${String(diag.nPosTurns).padStart(2)}, n_neg=${String(diag.nNegTurns).padStart(2)}, empiricalFWER=${diag.empiricalFwer.toFixed(4)}, turnRecall=${diag.turnRecall.toFixed(4)}${thresholdText}${flag}`,
      );
    }
  }
  if (
    typeof r.compactionThreshold === "number" &&
    typeof r.stagingAuroc === "number"
  ) {
    console.log(
      `Staging Calib.:    ${res.stagingLessonsEvaluated ?? 0} evaluated (${res.failedStagingLessons?.length ?? 0} failed), compactionThreshold>=${r.compactionThreshold.toFixed(4)} (alpha=${(r.stagingAlpha ?? 0.15).toFixed(2)}), stagingAUROC=${r.stagingAuroc.toFixed(4)}, stagingFPR=${(r.stagingEmpiricalFpr ?? 0).toFixed(4)}, stagingRecall=${(r.stagingRecall ?? 0).toFixed(4)}`,
    );
  } else if (
    (res.stagingLessonsEvaluated ?? 0) > 0 ||
    (res.failedStagingLessons?.length ?? 0) > 0
  ) {
    console.log(
      `Staging Calib.:    FAILED/OMITTED (${res.stagingLessonsEvaluated ?? 0} evaluated, ${res.failedStagingLessons?.length ?? 0} failed; compactionThreshold not written)`,
    );
    for (const sf of (res.failedStagingLessons ?? []).slice(0, 5)) {
      console.error(`  failed staging lesson ${sf.id}: ${sf.error}`);
    }
  }
  console.log(
    `Output written:    ${res.written ? res.outPath : "skipped (gate failed; existing calibration preserved)"}`,
  );
  console.log(`Gate Verdict:      ${res.passedGate ? "PASS (enforce eligible)" : "FAIL (observe only)"}`);

  if (res.failedTurns.length > 0) {
    for (const f of res.failedTurns.slice(0, 5)) {
      console.error(`  failed turn ${f.id}: ${f.error}`);
    }
  }

  if (!res.passedGate) {
    process.exitCode = 1;
  }
}

const isDirectEntry =
  typeof process.argv[1] === "string" &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isDirectEntry) {
  main().catch((err) => {
    console.error(err instanceof Error ? err.message : String(err));
    process.exitCode = 1;
  });
}
