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
  resolveCanonicalRepo,
  writeFileAtomicSync,
  type MemoryKind,
  type MemoryScope,
} from "../src/db.ts";
import { loadMemrecConfig } from "../src/index.ts";
import {
  calibrateTurnLevelConformal,
  DEFAULT_CALIBRATION_ALPHA,
  DEFAULT_MAX_INJECT,
  DEFAULT_MIN_AUROC,
  finiteProbability,
  PROMPT_SCHEMA_HASH,
  resolveClassifierTemperature,
  scoreCandidatesSinglePass,
  STAGE2_TEMPERATURE,
  type CalibrationRecord,
  type CalibrationTurnInput,
  type ClassifierClient,
  type GoldenTurnRegime,
  type RegimeCalibrationDiagnostic,
  type ScorableCandidate,
} from "../src/scorer.ts";

export interface GoldenTurnCandidate {
  topic_key: string;
  scope: MemoryScope;
  kind: MemoryKind;
  title: string;
  content: string;
  symbols?: string[];
  links?: string[];
  citedPaths?: string[];
}

export interface GoldenTurnEntry {
  id: string;
  regime?: GoldenTurnRegime;
  category?: string;
  hasPositive?: boolean;
  prompt: string;
  recentContext?: string;
  activeFiles?: string[];
  candidates: Record<string, GoldenTurnCandidate>;
  expectedPositiveKeys: string[];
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
}

export interface DecisionTraceEntry {
  timestamp?: string;
  mode?: string;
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
    } else if (arg === "--replay") {
      opts.replayPath = path.resolve(cwd, next());
    } else if (arg === "--threshold") {
      opts.thresholdOverride = Number(next());
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`);
    }
  }

  if (!SUPPORTED_CALIBRATE_APIS.has(opts.api)) {
    throw new Error(
      `Invalid --api value: ${String(opts.api)} (must be typesafe-system-one | pi-decision | llama-cpp-classify)`,
    );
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

const REGIME_DISPLAY_ORDER: readonly GoldenTurnRegime[] = [
  "turn0",
  "file_jit",
  "stderr_jit",
];
const ALLOWED_REGIME_SET = new Set<string>(REGIME_DISPLAY_ORDER);

export function loadGoldenTurns(goldenPath: string): GoldenTurnEntry[] {
  const raw = JSON.parse(fs.readFileSync(goldenPath, "utf8")) as {
    turns?: GoldenTurnEntry[];
  };
  if (!raw || !Array.isArray(raw.turns) || raw.turns.length === 0) {
    throw new Error(`Golden turns file ${goldenPath} contains no turns`);
  }
  for (const turn of raw.turns) {
    if (
      turn.regime !== undefined &&
      (typeof turn.regime !== "string" || !ALLOWED_REGIME_SET.has(turn.regime))
    ) {
      throw new Error(
        `Golden turn ${String(turn.id)} has invalid regime "${String(turn.regime)}" (expected turn0 | file_jit | stderr_jit)`,
      );
    }
  }
  return raw.turns;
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

      const base = model.baseUrl.replace(/\/+$/u, "");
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

function binomialCdfLeq(k: number, n: number, p: number): number {
  if (p <= 0) return 1;
  if (p >= 1) return k >= n ? 1 : 0;
  const logP = Math.log(p);
  const logQ = Math.log(1 - p);
  let logChoose = 0;
  let sum = 0;
  for (let j = 0; j <= k; j += 1) {
    if (j > 0) {
      logChoose += Math.log(n - j + 1) - Math.log(j);
    }
    sum += Math.exp(logChoose + j * logP + (n - j) * logQ);
  }
  return sum;
}

/**
 * Exact one-sided Clopper-Pearson upper confidence bound for a binomial
 * proportion `k / n` at confidence level `confidence` (default 0.95).
 * Solves `P(Binomial(n, p_U) <= k) = 1 - confidence`.
 */
export function computeClopperPearsonUpperBound(
  k: number,
  n: number,
  confidence: number = 0.95,
): number {
  if (!Number.isFinite(confidence) || confidence <= 0 || confidence >= 1) {
    throw new Error(`Invalid confidence level: ${confidence} (must be in (0, 1))`);
  }
  const nInt = Math.floor(n);
  if (!Number.isFinite(k) || !Number.isFinite(n) || nInt <= 0) return 1;
  const kInt = Math.max(0, Math.min(nInt, Math.round(k)));
  if (kInt >= nInt) return 1;
  const tailProb = 1 - confidence;
  if (kInt === 0) {
    return 1 - Math.pow(tailProb, 1 / nInt);
  }
  let lo = 0;
  let hi = 1;
  for (let iter = 0; iter < 80; iter += 1) {
    const mid = 0.5 * (lo + hi);
    if (binomialCdfLeq(kInt, nInt, mid) > tailProb) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

/**
 * Computes per-regime (`turn0`, `file_jit`, `stderr_jit`) empirical FWER and
 * turn recall evaluated at the single joint calibrated `(gateThreshold, candidateThreshold)`.
 */
export function computeRegimeCalibrationBreakdown(
  turns: ReadonlyArray<CalibrationTurnInput & { regime?: GoldenTurnRegime }>,
  gateThreshold: number,
  candidateThreshold: number,
): Partial<Record<GoldenTurnRegime, RegimeCalibrationDiagnostic>> {
  const buckets = new Map<
    GoldenTurnRegime,
    {
      nPosTurns: number;
      nNegTurns: number;
      negFalseInjects: number;
      recalledPosTurns: number;
    }
  >();

  for (const turn of turns) {
    const regime: GoldenTurnRegime = turn.regime ?? "turn0";
    let bucket = buckets.get(regime);
    if (!bucket) {
      bucket = {
        nPosTurns: 0,
        nNegTurns: 0,
        negFalseInjects: 0,
        recalledPosTurns: 0,
      };
      buckets.set(regime, bucket);
    }

    const gateScore = finiteProbability(turn.gateScore);
    if (turn.expectedPositiveKeys.length === 0) {
      bucket.nNegTurns += 1;
      let maxCand = 0;
      for (const score of Object.values(turn.candidateScores)) {
        const s = finiteProbability(score);
        if (s > maxCand) maxCand = s;
      }
      if (gateScore >= gateThreshold && maxCand >= candidateThreshold) {
        bucket.negFalseInjects += 1;
      }
    } else {
      bucket.nPosTurns += 1;
      if (gateScore >= gateThreshold) {
        const anyPosPasses = turn.expectedPositiveKeys.some(
          (key) => finiteProbability(turn.candidateScores[key]) >= candidateThreshold,
        );
        if (anyPosPasses) {
          bucket.recalledPosTurns += 1;
        }
      }
    }
  }

  const out: Partial<Record<GoldenTurnRegime, RegimeCalibrationDiagnostic>> = {};
  for (const regime of REGIME_DISPLAY_ORDER) {
    const bucket = buckets.get(regime);
    if (!bucket) continue;
    out[regime] = {
      nPosTurns: bucket.nPosTurns,
      nNegTurns: bucket.nNegTurns,
      empiricalFwer:
        bucket.nNegTurns > 0 ? bucket.negFalseInjects / bucket.nNegTurns : 0,
      turnRecall:
        bucket.nPosTurns > 0 ? bucket.recalledPosTurns / bucket.nPosTurns : 0,
    };
  }
  return out;
}

export async function runLiveCalibration(params: {
  options: CalibrateCliOptions;
  classifier?: ClassifierClient;
}): Promise<LiveCalibrationRunResult> {
  const { options } = params;
  const turns = loadGoldenTurns(options.goldenPath);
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

  const turnInputs: Array<CalibrationTurnInput & { regime: GoldenTurnRegime }> = [];
  const failedTurns: Array<{ id: string; error: string }> = [];

  for (const turn of turns) {
    const cands: ScorableCandidate[] = Object.values(turn.candidates).map((c) => ({
      topic_key: c.topic_key,
      scope: c.scope,
      kind: c.kind,
      title: c.title,
      content: c.content,
      symbols: c.symbols,
      links: c.links,
      citedPaths: c.citedPaths,
    }));

    const scoreRes = await scoreCandidatesSinglePass({
      classifier,
      model,
      prompt: turn.prompt,
      recentContext: turn.recentContext,
      activeFiles: turn.activeFiles,
      candidates: cands,
      gateThreshold: 0.5,
      candidateThreshold: 0.5,
      timeoutMs: options.timeoutMs,
      temperature: options.temperature,
      observeOnly: true,
    });

    if (!scoreRes.ok) {
      failedTurns.push({
        id: turn.id,
        error: scoreRes.errorMessage ?? "classification failed",
      });
      continue;
    }

    turnInputs.push({
      regime: turn.regime ?? "turn0",
      gateScore: scoreRes.gateScore,
      candidateScores: scoreRes.scoresByTopicKey,
      expectedPositiveKeys: turn.expectedPositiveKeys,
    });
  }

  const resolvedTemperature = resolveClassifierTemperature(
    model,
    options.temperature,
  );
  const baseRecord = calibrateTurnLevelConformal(turnInputs, options.alpha, {
    provider: options.provider,
    model: options.model,
    api: options.api,
    temperature: resolvedTemperature,
    promptSchemaHash: PROMPT_SCHEMA_HASH,
    includePositiveTurnHardNegatives: !options.noHardNegatives,
  });

  const regimeBreakdown = computeRegimeCalibrationBreakdown(
    turnInputs,
    baseRecord.gateThreshold,
    baseRecord.candidateThreshold,
  );
  const totalNegFalseInjects = Math.round(
    baseRecord.empiricalTurnFwer * baseRecord.nNegTurns,
  );
  const clopperPearsonUpper95Fwer = computeClopperPearsonUpperBound(
    totalNegFalseInjects,
    baseRecord.nNegTurns,
    0.95,
  );

  const record: CalibrationRecord = {
    ...baseRecord,
    clopperPearsonUpper95Fwer,
    regimeBreakdown,
  };

  const passedGate =
    failedTurns.length === 0 &&
    record.auroc >= options.minAuroc &&
    record.conformalTurnRiskBound <= options.alpha + 1e-12;

  let written = false;
  if (passedGate) {
    writeFileAtomicSync(options.outPath, `${JSON.stringify(record, null, 2)}\n`);
    written = true;
  }

  return {
    ok: failedTurns.length === 0,
    passedGate,
    written,
    record,
    outPath: options.outPath,
    turnsEvaluated: turnInputs.length,
    failedTurns,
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

  if (
    typeof params.thresholdOverride === "number" &&
    Number.isFinite(params.thresholdOverride)
  ) {
    gateThreshold = params.thresholdOverride;
    candidateThreshold = params.thresholdOverride;
  } else if (params.calibrationPath && fs.existsSync(params.calibrationPath)) {
    try {
      const cal = JSON.parse(
        fs.readFileSync(params.calibrationPath, "utf8"),
      ) as Partial<CalibrationRecord>;
      if (typeof cal.gateThreshold === "number" && Number.isFinite(cal.gateThreshold)) {
        gateThreshold = cal.gateThreshold;
      }
      if (
        typeof cal.candidateThreshold === "number" &&
        Number.isFinite(cal.candidateThreshold)
      ) {
        candidateThreshold = cal.candidateThreshold;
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
    totalTurns += 1;
    if (entry.mode === "enforce") enforceTurns += 1;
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

    const gScore = typeof entry.gateScore === "number" ? entry.gateScore : 0;
    const scores = entry.scoresByTopicKey ?? {};
    if (gScore >= gateThreshold && maxInject > 0) {
      const passing = Object.entries(scores)
        .filter((pair): pair is [string, number] =>
          typeof pair[1] === "number" && pair[1] >= candidateThreshold,
        )
        .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
        .slice(0, maxInject);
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

  if (options.replayPath) {
    const summary = replayDecisionLog({
      replayPath: options.replayPath,
      calibrationPath: options.outPath,
      thresholdOverride: options.thresholdOverride,
    });
    console.log("=== Memrec Decision Trace Replay ===");
    console.log(`Trace file:        ${options.replayPath}`);
    console.log(
      `Turns:             ${summary.totalTurns} total (${summary.tier0Skipped} tier-0 skipped, ${summary.scoredTurns} scored, ${summary.observeTurns} observe / ${summary.enforceTurns} enforce)`,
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
  console.log(
    `Metrics:           AUROC=${r.auroc.toFixed(4)} (min ${options.minAuroc}), riskBound=${r.conformalTurnRiskBound.toFixed(4)} (alpha ${options.alpha}), empiricalFWER=${r.empiricalTurnFwer.toFixed(4)}${cpUpperText}, turnRecall=${r.turnRecallAtThreshold.toFixed(4)}`,
  );
  if (r.regimeBreakdown && Object.keys(r.regimeBreakdown).length > 0) {
    console.log("Regime Breakdown (at pooled thresholds):");
    for (const regime of REGIME_DISPLAY_ORDER) {
      const diag = r.regimeBreakdown[regime];
      if (!diag) continue;
      const flag =
        (regime === "file_jit" || regime === "stderr_jit") &&
        diag.nNegTurns > 0 &&
        diag.empiricalFwer > 0.1
          ? "  [WARNING: subgroup FWER > 0.10]"
          : "";
      console.log(
        `  - ${regime.padEnd(10)} n_pos=${String(diag.nPosTurns).padStart(2)}, n_neg=${String(diag.nNegTurns).padStart(2)}, empiricalFWER=${diag.empiricalFwer.toFixed(4)}, turnRecall=${diag.turnRecall.toFixed(4)}${flag}`,
      );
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
