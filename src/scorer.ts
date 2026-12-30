import crypto from "node:crypto";
import { performance } from "node:perf_hooks";
import type {
  ClassifierApi,
  ClassifierBoolQuestion,
  ClassifierContext,
  ClassifierModel,
  ClassifierOptions,
  ClassifierResult,
  JsonObject,
  Usage,
} from "@earendil-works/pi-ai";
import {
  extractWikiLinks,
  redactSecretsAndPrivate,
  type MemoryKind,
  type MemoryScope,
} from "./db.ts";
import {
  isSensitiveFilePath,
  normalizePosixPath,
  PRIVATE_BLOCK_OR_UNCLOSED_RE,
  scrubSensitiveInlinePaths,
} from "./verify.ts";

export const DEFAULT_MAX_INJECT = 1;
export const DEFAULT_STAGE1_LIMIT = 4;
export const MAX_STAGE2_CANDIDATES = 12;
export const MAX_CONFLICT_PAIRS = 16;
export const DEFAULT_CLASSIFY_TIMEOUT_MS = 1800;
export const DEFAULT_CONFLICT_TIMEOUT_MS = 2500;
export const DEFAULT_COMPACTION_TIMEOUT_MS = 1200;
export const DEFAULT_CALIBRATION_ALPHA = 0.05;
export const DEFAULT_STAGING_ALPHA = 0.15;
export const DEFAULT_MIN_AUROC = 0.75;
const DEFAULT_CONFLICT_THRESHOLD = 0.7;
const DEFAULT_DUPLICATE_THRESHOLD = 0.75;
export const DEFAULT_COMPACTION_THRESHOLD = 0.7;
const MIN_ADAPTIVE_COMPACTION_THRESHOLD = 0.35;
const MAX_EXPLICIT_COMPACTION_THRESHOLD = 0.95;
export const STAGE2_TEMPERATURE = 0;

export function clampCompactionThreshold(value: number): number {
  return Math.max(
    MIN_ADAPTIVE_COMPACTION_THRESHOLD,
    Math.min(MAX_EXPLICIT_COMPACTION_THRESHOLD, value),
  );
}

const CONFORMAL_TIE_EPSILON = 1e-9;

interface Stage2PromptTemplate {
  readonly version: number;
  readonly temperature: number;
  readonly needs_memory: ClassifierBoolQuestion;
  readonly candidate: {
    readonly type: "bool";
    readonly instructionsTemplate: string;
    readonly criteria: {
      readonly true: string;
      readonly false: string;
    };
  };
}

export const STAGE2_PROMPT_TEMPLATE: Stage2PromptTemplate = {
  version: 2,
  temperature: STAGE2_TEMPERATURE,
  needs_memory: {
    type: "bool",
    instructions:
      "Does any memory card in `candidates` provide a non-discoverable repository or developer constraint, causal root cause, or verified dead-end that is genuinely needed to handle `prompt` safely and accurately without already being stated in `recent_context`?",
    criteria: {
      true: "At least one card in `candidates` supplies a directly actionable constraint, root cause, or verified dead-end needed for `prompt` (given `active_files`) that is NOT already present in `recent_context`.",
      false:
        "`prompt` is self-contained, generic, a pure local refactor, targets different repository files than every file-scoped card in `candidates`, or every relevant card is already stated in `recent_context` or unrelated to `prompt`.",
    },
  },
  candidate: {
    type: "bool",
    instructionsTemplate:
      "Does memory card `candidates.{{slot}}` provide a directly applicable, non-redundant constraint, causal root cause, or verified dead-end that the coding agent needs for `prompt` given `active_files` and `recent_context`?",
    criteria: {
      true: "`candidates.{{slot}}` directly prevents a concrete bug or dead-end, or supplies a non-discoverable command, limit, or coupled rule needed for `prompt` and NOT already covered in `recent_context`.",
      false:
        "`candidates.{{slot}}` is a lexical or graph lookalike, has a non-empty `candidates.{{slot}}.files` list targeting different repository file(s) than the file(s) targeted by `prompt` or `active_files`, is already stated in `recent_context`, or is unnecessary for `prompt`.",
    },
  },
};

export function computePromptSchemaHash(
  template: Stage2PromptTemplate = STAGE2_PROMPT_TEMPLATE,
  temperature: number = template.temperature,
): string {
  return crypto
    .createHash("sha256")
    .update(JSON.stringify({ ...template, temperature }))
    .digest("hex")
    .slice(0, 16);
}

/**
 * 16-char SHA-256 hex digest of the canonical Stage-2 question instructions,
 * criteria template, and temperature=0 setting. Any edit invalidates saved
 * CalibrationRecord thresholds (arXiv:2608.01460 configuration-shift guard).
 */
export const PROMPT_SCHEMA_HASH: string = computePromptSchemaHash(
  STAGE2_PROMPT_TEMPLATE,
);

export type GoldenTurnRegime = "turn0" | "file_jit" | "stderr_jit";

export interface RegimeCalibrationDiagnostic {
  nPosTurns: number;
  nNegTurns: number;
  empiricalFwer: number;
  turnRecall: number;
  top1PositiveRecall?: number;
  allTurnEmpiricalFwer?: number;
  positiveTurnDistractorFwer?: number;
  gateThreshold?: number;
  candidateThreshold?: number;
  conformalRiskBound?: number;
}

export interface CalibrationRecord {
  provider: string;
  model: string;
  api?: string;
  temperature?: number;
  promptSchemaHash: string;
  alpha: number;
  nNegTurns: number;
  nPosTurns: number;
  gateThreshold: number;
  candidateThreshold: number;
  marginalGateThreshold?: number;
  marginalCandidateThreshold?: number;
  auroc: number;
  empiricalTurnFwer: number;
  conformalTurnRiskBound: number;
  turnRecallAtThreshold: number;
  top1PositiveRecall?: number;
  allTurnEmpiricalFwer?: number;
  positiveTurnDistractorFwer?: number;
  oofEmpiricalFwer?: number;
  oofTop1Recall?: number;
  oofAllTurnEmpiricalFwer?: number;
  clopperPearsonUpper95Fwer?: number;
  compactionThreshold?: number;
  stagingAlpha?: number;
  stagingAuroc?: number;
  stagingEmpiricalFpr?: number;
  stagingRecall?: number;
  regimeBreakdown?: Partial<
    Record<GoldenTurnRegime, RegimeCalibrationDiagnostic>
  >;
  calibratedAt: string;
}

interface EnforceGateContext {
  api?: string;
  temperature?: number;
}

export interface CalibrationTurnInput {
  regime?: GoldenTurnRegime;
  gateScore: number;
  candidateScores: Record<string, number>;
  expectedPositiveKeys: readonly string[];
}

interface CalibrateTurnOptions {
  provider?: string;
  model?: string;
  api?: string;
  temperature?: number;
  promptSchemaHash?: string;
  calibratedAt?: string;
  includePositiveTurnHardNegatives?: boolean;
  skipOof?: boolean;
}

export interface ClassifierClient {
  classify(
    model: ClassifierModel<ClassifierApi>,
    context: ClassifierContext,
    options?: ClassifierOptions,
  ): Promise<ClassifierResult>;
}

export interface ScorableCandidate {
  id?: number;
  scope?: MemoryScope;
  topic_key: string;
  kind: MemoryKind;
  title: string;
  content: string;
  symbols?: readonly string[];
  links?: readonly string[];
  citedPaths?: readonly string[];
  citations?: ReadonlyArray<{ path: string }>;
  score?: number;
  rrfScore?: number;
  bm25Score?: number;
}

interface ScoreCandidatesParams<
  TCandidate extends ScorableCandidate = ScorableCandidate,
> {
  classifier: ClassifierClient;
  model: ClassifierModel<ClassifierApi>;
  prompt: string;
  recentContext?: string;
  activeFiles?: readonly string[];
  candidates: readonly TCandidate[];
  gateThreshold: number;
  candidateThreshold: number;
  maxInject?: number;
  maxCandidates?: number;
  timeoutMs?: number;
  parentSignal?: AbortSignal;
  temperature?: number;
  sessionId?: string;
  observeOnly?: boolean;
}

export interface ScoredCandidate<
  TCandidate extends ScorableCandidate = ScorableCandidate,
> {
  slot: string;
  index: number;
  candidate: TCandidate;
  probability: number;
  passedThreshold: boolean;
}

interface ScoreCandidatesResult<
  TCandidate extends ScorableCandidate = ScorableCandidate,
> {
  ok: boolean;
  skipped: boolean;
  timedOut: boolean;
  aborted: boolean;
  gateScore: number;
  gatePassed: boolean;
  scored: ScoredCandidate<TCandidate>[];
  scoresByTopicKey: Record<string, number>;
  scoresBySlot: Record<string, number>;
  selected: ScoredCandidate<TCandidate>[];
  wouldSelect: ScoredCandidate<TCandidate>[];
  usage?: Usage;
  errorMessage?: string;
  latencyMs: number;
}

export interface ConflictPairInput {
  id?: string;
  a: Pick<ScorableCandidate, "topic_key" | "kind" | "title" | "content" | "scope">;
  b: Pick<ScorableCandidate, "topic_key" | "kind" | "title" | "content" | "scope">;
}

interface ClassifyPairwiseConflictsParams {
  classifier: ClassifierClient;
  model: ClassifierModel<ClassifierApi>;
  pairs: readonly ConflictPairInput[];
  contradictionThreshold?: number;
  duplicateThreshold?: number;
  timeoutMs?: number;
  parentSignal?: AbortSignal;
  temperature?: number;
  sessionId?: string;
}

export interface ConflictPairResult {
  slot: string;
  index: number;
  pair: ConflictPairInput;
  contradictsProbability: number;
  duplicatesProbability: number;
  isContradiction: boolean;
  isDuplicate: boolean;
}

interface ClassifyPairwiseConflictsResult {
  ok: boolean;
  skipped: boolean;
  timedOut: boolean;
  aborted: boolean;
  results: ConflictPairResult[];
  flaggedContradictions: ConflictPairResult[];
  flaggedDuplicates: ConflictPairResult[];
  usage?: Usage;
  errorMessage?: string;
  latencyMs: number;
}

interface CompactionLessonCandidate {
  evidenceType: "fail_edit_pass" | "verified_dead_end" | "user_correction";
  summary: string;
  failedCommand?: string;
  exitCode?: number | null;
  errorExcerpt?: string;
  passedCommand?: string;
  touchedFiles?: readonly string[];
  proposedTopicKey?: string;
  editedBeforeFail?: boolean;
}

interface ClassifyCompactionLessonParams {
  classifier: ClassifierClient;
  model: ClassifierModel<ClassifierApi>;
  lesson: CompactionLessonCandidate;
  threshold?: number;
  timeoutMs?: number;
  parentSignal?: AbortSignal;
  temperature?: number;
  sessionId?: string;
}

export interface ClassifyCompactionLessonResult {
  ok: boolean;
  timedOut: boolean;
  aborted: boolean;
  probability: number;
  worthStaging: boolean;
  usage?: Usage;
  errorMessage?: string;
  latencyMs: number;
}

function finiteProbability(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return 0;
  }
  if (value < 0) return 0;
  if (value > 1) return 1;
  return value;
}

function normalizeBoundedInt(
  value: number | undefined,
  fallback: number,
  min: number,
  max: number,
): number {
  if (value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  const floored = Math.floor(value);
  if (floored < min) return min;
  if (floored > max) return max;
  return floored;
}

function maxArrayValue(values: readonly number[]): number {
  let max = 0;
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i]!;
    if (i === 0 || v > max) {
      max = v;
    }
  }
  return max;
}

export function computePairLevelAuroc(
  posScores: readonly number[],
  negScores: readonly number[],
): number {
  const nPos = posScores.length;
  const nNeg = negScores.length;
  if (nPos === 0 || nNeg === 0) {
    return 0;
  }

  const combined: Array<{ score: number; isPos: boolean }> = [];
  for (let i = 0; i < nPos; i += 1) {
    combined.push({ score: posScores[i]!, isPos: true });
  }
  for (let i = 0; i < nNeg; i += 1) {
    combined.push({ score: negScores[i]!, isPos: false });
  }

  combined.sort((a, b) => a.score - b.score);

  let rankSumPos = 0;
  let i = 0;
  while (i < combined.length) {
    let j = i;
    while (j + 1 < combined.length && combined[j + 1]!.score === combined[i]!.score) {
      j += 1;
    }
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k += 1) {
      if (combined[k]!.isPos) {
        rankSumPos += avgRank;
      }
    }
    i = j + 1;
  }

  const uStat = rankSumPos - (nPos * (nPos + 1)) / 2;
  return uStat / (nPos * nNeg);
}

/**
 * Computes the tie-safe finite-sample conformal cutoff on an ascending sample
 * of negative-turn maxima M_(1) <= ... <= M_(n).
 *
 * With k_allow = floor(alpha * (n + 1)) - 1, selecting threshold = pivot + 1e-9
 * where pivot = M_(n - k_allow) (0-based index n - 1 - k_allow) guarantees that
 * at most k_allow values satisfy M_i >= threshold even under heavy tie clusters,
 * so (1 + #{M_i >= threshold}) / (n + 1) <= alpha always holds in finite samples.
 */
export function computeTieSafeConformalCutoff(
  values: readonly number[],
  alpha: number,
): number {
  const n = values.length;
  if (n === 0) {
    return 1 + CONFORMAL_TIE_EPSILON;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const kAllow = Math.floor(alpha * (n + 1)) - 1;
  if (kAllow < 0) {
    return 1 + CONFORMAL_TIE_EPSILON;
  }
  const pivotIdx = Math.max(0, Math.min(n - 1, n - 1 - kAllow));
  const pivot = sorted[pivotIdx]!;
  return pivot + CONFORMAL_TIE_EPSILON;
}

/**
 * Finite-sample Turn-Level Conformal Risk Control (CRC / Max-Null FWER;
 * Bates et al., Annals of Statistics 2023; Angelopoulos et al., ICLR 2024).
 */
export const REGIME_DISPLAY_ORDER: readonly GoldenTurnRegime[] = [
  "turn0",
  "file_jit",
  "stderr_jit",
];
const ALLOWED_REGIME_SET: ReadonlySet<string> = new Set<string>(
  REGIME_DISPLAY_ORDER,
);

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

interface ComputeRegimeBreakdownOptions {
  alpha?: number;
  includePositiveTurnHardNegatives?: boolean;
}

interface JointConformalStats {
  gateThreshold: number;
  candidateThreshold: number;
  marginalGateThreshold: number;
  marginalCandidateThreshold: number;
  empiricalTurnFwer: number;
  conformalTurnRiskBound: number;
  turnRecallAtThreshold: number;
  top1PositiveRecall: number;
  allTurnEmpiricalFwer: number;
  positiveTurnDistractorFwer: number;
}

interface TurnTop1Outcome {
  injected: boolean;
  top1Key: string | null;
  isTop1Positive: boolean;
  isTop1Distractor: boolean;
}

function evaluateTurnTop1Outcome(
  turn: CalibrationTurnInput,
  gateThreshold: number,
  candidateThreshold: number,
): TurnTop1Outcome {
  const gateScore = finiteProbability(turn.gateScore);
  if (gateScore < gateThreshold) {
    return {
      injected: false,
      top1Key: null,
      isTop1Positive: false,
      isTop1Distractor: false,
    };
  }
  const posSet = new Set(turn.expectedPositiveKeys);
  const passing: Array<{ key: string; score: number }> = [];
  for (const [key, rawScore] of Object.entries(turn.candidateScores)) {
    const score = finiteProbability(rawScore);
    if (score >= candidateThreshold) {
      passing.push({ key, score });
    }
  }
  if (passing.length === 0) {
    return {
      injected: false,
      top1Key: null,
      isTop1Positive: false,
      isTop1Distractor: false,
    };
  }
  // Exact top-K (DEFAULT_MAX_INJECT = 1) ranking; on exact score ties, treat a
  // distractor conservatively as winning so a tied distractor is never a recall hit.
  passing.sort(
    (a, b) =>
      b.score - a.score ||
      (posSet.has(a.key) ? 1 : 0) - (posSet.has(b.key) ? 1 : 0) ||
      a.key.localeCompare(b.key),
  );
  const selected = passing.slice(0, DEFAULT_MAX_INJECT);
  const top1 = selected[0]!;
  const anySelectedDistractor = selected.some((s) => !posSet.has(s.key));
  return {
    injected: true,
    top1Key: top1.key,
    isTop1Positive: posSet.has(top1.key) && !anySelectedDistractor,
    isTop1Distractor: anySelectedDistractor,
  };
}

function computeJointConformalStats(
  negTurns: readonly CalibrationTurnInput[],
  posTurns: readonly CalibrationTurnInput[],
  alpha: number,
  includePositiveTurnHardNegatives: boolean,
): JointConformalStats {
  const nNegTurns = negTurns.length;
  const nPosTurns = posTurns.length;

  const negMaxCandidateScores: number[] = [];
  const negGateScores: number[] = [];
  const jointNegMaxima: number[] = [];

  for (const turn of negTurns) {
    const scores = Object.values(turn.candidateScores).map(finiteProbability);
    const turnMax = maxArrayValue(scores);
    const gateScore = finiteProbability(turn.gateScore);
    negMaxCandidateScores.push(turnMax);
    negGateScores.push(gateScore);
    jointNegMaxima.push(Math.min(gateScore, turnMax));
  }

  const marginalGateThreshold = computeTieSafeConformalCutoff(
    negGateScores,
    alpha,
  );
  const marginalCandidateThreshold = computeTieSafeConformalCutoff(
    negMaxCandidateScores,
    alpha,
  );
  const jointCutoff = computeTieSafeConformalCutoff(jointNegMaxima, alpha);

  const gateThreshold = jointCutoff;
  let candidateThreshold = jointCutoff;
  if (includePositiveTurnHardNegatives) {
    // Conditional hard-negative cutoff over gated positive/ambiguous turns
    // (gateScore >= gateThreshold) at alpha_cond = min(0.5, 2 * alpha) so
    // positive-turn distractors are not diluted 5:1 by low-gate negative turns.
    const gatedPosDistractorMaxima: number[] = [];
    const pooledNullMaxima = [...jointNegMaxima];
    for (const turn of posTurns) {
      const posSet = new Set(turn.expectedPositiveKeys);
      let bestPosScore = 0;
      const hardNegScores: number[] = [];
      for (const [key, rawScore] of Object.entries(turn.candidateScores)) {
        const score = finiteProbability(rawScore);
        if (posSet.has(key)) {
          if (score > bestPosScore) bestPosScore = score;
        } else {
          hardNegScores.push(score);
        }
      }
      if (hardNegScores.length > 0) {
        const turnGate = finiteProbability(turn.gateScore);
        const maxHardNeg = maxArrayValue(hardNegScores);
        const outranksAllPositives =
          bestPosScore <= 0 || maxHardNeg >= bestPosScore - 1e-12;
        if (outranksAllPositives) {
          pooledNullMaxima.push(
            turnGate >= gateThreshold ? maxHardNeg : Math.min(turnGate, maxHardNeg),
          );
        }
        if (turnGate >= gateThreshold) {
          gatedPosDistractorMaxima.push(outranksAllPositives ? maxHardNeg : 0);
        }
      }
    }
    const alphaCond = Math.min(0.5, 2 * alpha);
    if (
      gatedPosDistractorMaxima.length > 0 &&
      1 / (gatedPosDistractorMaxima.length + 1) <= alphaCond + 1e-12
    ) {
      const posHardNegCutoff = computeTieSafeConformalCutoff(
        gatedPosDistractorMaxima,
        alphaCond,
      );
      candidateThreshold = Math.max(jointCutoff, posHardNegCutoff);
    } else if (pooledNullMaxima.length > jointNegMaxima.length) {
      const hardNegCutoff = computeTieSafeConformalCutoff(
        pooledNullMaxima,
        alpha,
      );
      candidateThreshold = Math.max(jointCutoff, hardNegCutoff);
    }
  }

  let negJointCutoffExceedCount = 0;
  let negJointFalseInjectCount = 0;
  for (let i = 0; i < nNegTurns; i += 1) {
    if (jointNegMaxima[i]! >= jointCutoff) {
      negJointCutoffExceedCount += 1;
    }
    const outcome = evaluateTurnTop1Outcome(
      negTurns[i]!,
      gateThreshold,
      candidateThreshold,
    );
    if (outcome.isTop1Distractor) {
      negJointFalseInjectCount += 1;
    }
  }

  const conformalTurnRiskBound =
    (1 + negJointCutoffExceedCount) / (nNegTurns + 1);
  const empiricalTurnFwer = negJointFalseInjectCount / nNegTurns;

  let top1RecalledPosTurns = 0;
  let posTop1DistractorInjects = 0;
  for (const turn of posTurns) {
    const outcome = evaluateTurnTop1Outcome(
      turn,
      gateThreshold,
      candidateThreshold,
    );
    if (outcome.isTop1Positive) {
      top1RecalledPosTurns += 1;
    } else if (outcome.isTop1Distractor) {
      posTop1DistractorInjects += 1;
    }
  }

  const top1PositiveRecall =
    nPosTurns > 0 ? top1RecalledPosTurns / nPosTurns : 0;
  const positiveTurnDistractorFwer =
    nPosTurns > 0 ? posTop1DistractorInjects / nPosTurns : 0;
  const totalTurns = nNegTurns + nPosTurns;
  const allTurnEmpiricalFwer =
    totalTurns > 0
      ? (negJointFalseInjectCount + posTop1DistractorInjects) / totalTurns
      : 0;

  return {
    gateThreshold,
    candidateThreshold,
    marginalGateThreshold,
    marginalCandidateThreshold,
    empiricalTurnFwer,
    conformalTurnRiskBound,
    turnRecallAtThreshold: top1PositiveRecall,
    top1PositiveRecall,
    allTurnEmpiricalFwer,
    positiveTurnDistractorFwer,
  };
}

function deterministicShuffleInPlace(indices: number[], seed: number): void {
  let state = seed >>> 0;
  for (let i = indices.length - 1; i > 0; i -= 1) {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    const j = ((t ^ (t >>> 14)) >>> 0) % (i + 1);
    const tmp = indices[i]!;
    indices[i] = indices[j]!;
    indices[j] = tmp;
  }
}

function computeStratifiedOofDiagnostics(
  turns: readonly CalibrationTurnInput[],
  alpha: number,
  includePositiveTurnHardNegatives: boolean,
  folds: number = 5,
): {
  oofEmpiricalFwer: number;
  oofTop1Recall: number;
  oofAllTurnEmpiricalFwer: number;
} | null {
  if (turns.length < folds) return null;
  const foldAssignment = new Int32Array(turns.length);
  const strata = new Map<string, number[]>();
  let totalNeg = 0;
  let totalPos = 0;
  for (let i = 0; i < turns.length; i += 1) {
    const t = turns[i]!;
    const isPos = t.expectedPositiveKeys.length > 0;
    if (isPos) totalPos += 1;
    else totalNeg += 1;
    const stratum = `${t.regime ?? "turn0"}:${isPos ? "pos" : "neg"}`;
    const list = strata.get(stratum) ?? [];
    list.push(i);
    strata.set(stratum, list);
  }
  if (totalNeg === 0) return null;

  let stratumSeed = 0x517cc1b7;
  for (const [, indices] of [...strata.entries()].sort((a, b) =>
    a[0].localeCompare(b[0]),
  )) {
    deterministicShuffleInPlace(indices, stratumSeed);
    stratumSeed = (stratumSeed + 0x9e3779b9) >>> 0;
    for (let k = 0; k < indices.length; k += 1) {
      foldAssignment[indices[k]!] = k % folds;
    }
  }

  let oofNegFalse = 0;
  let oofPosTop1Hits = 0;
  let oofPosDistractorFalse = 0;

  for (let f = 0; f < folds; f += 1) {
    const train: CalibrationTurnInput[] = [];
    const val: CalibrationTurnInput[] = [];
    let trainNegCount = 0;
    for (let i = 0; i < turns.length; i += 1) {
      if (foldAssignment[i] === f) {
        val.push(turns[i]!);
      } else {
        train.push(turns[i]!);
        if (turns[i]!.expectedPositiveKeys.length === 0) {
          trainNegCount += 1;
        }
      }
    }
    if (trainNegCount === 0 || 1 / (trainNegCount + 1) > alpha + 1e-12) {
      return null;
    }
    const foldCal = calibrateTurnLevelConformal(train, alpha, {
      includePositiveTurnHardNegatives,
      skipOof: true,
    });
    for (const turn of val) {
      const { gateThreshold, candidateThreshold } = resolveCalibrationThresholds(
        foldCal,
        turn.regime ?? "turn0",
      );
      const outcome = evaluateTurnTop1Outcome(
        turn,
        gateThreshold,
        candidateThreshold,
      );
      if (turn.expectedPositiveKeys.length === 0) {
        if (outcome.isTop1Distractor) oofNegFalse += 1;
      } else if (outcome.isTop1Positive) {
        oofPosTop1Hits += 1;
      } else if (outcome.isTop1Distractor) {
        oofPosDistractorFalse += 1;
      }
    }
  }

  return {
    oofEmpiricalFwer: oofNegFalse / totalNeg,
    oofTop1Recall: totalPos > 0 ? oofPosTop1Hits / totalPos : 0,
    oofAllTurnEmpiricalFwer:
      (oofNegFalse + oofPosDistractorFalse) / (totalNeg + totalPos),
  };
}

/**
 * Computes per-regime (`turn0`, `file_jit`, `stderr_jit`) diagnostics and, when
 * `options.alpha` is provided and a regime has sufficient negative turns
 * (`nNegTurns >= Math.ceil(1 / alpha - 1)` and `1 / (nNegTurns + 1) <= alpha`),
 * Mondrian regime-specific 1D joint conformal `(gateThreshold, candidateThreshold, conformalRiskBound)`.
 * Regimes with fewer negative turns omit per-regime thresholds so callers fall back
 * to pooled thresholds.
 */
export function computeRegimeCalibrationBreakdown(
  turns: ReadonlyArray<CalibrationTurnInput>,
  gateThreshold: number,
  candidateThreshold: number,
  options?: ComputeRegimeBreakdownOptions,
): Partial<Record<GoldenTurnRegime, RegimeCalibrationDiagnostic>> {
  const buckets = new Map<
    GoldenTurnRegime,
    {
      posTurns: CalibrationTurnInput[];
      negTurns: CalibrationTurnInput[];
    }
  >();

  for (const turn of turns) {
    const regime: GoldenTurnRegime = turn.regime ?? "turn0";
    let bucket = buckets.get(regime);
    if (!bucket) {
      bucket = { posTurns: [], negTurns: [] };
      buckets.set(regime, bucket);
    }
    if (turn.expectedPositiveKeys.length === 0) {
      bucket.negTurns.push(turn);
    } else {
      bucket.posTurns.push(turn);
    }
  }

  const alpha = options?.alpha;
  const validAlpha =
    typeof alpha === "number" && Number.isFinite(alpha) && alpha > 0 && alpha < 1;
  const minNegTurns = validAlpha
    ? Math.ceil(1 / alpha - 1)
    : Number.POSITIVE_INFINITY;
  const includeHardNegs = Boolean(options?.includePositiveTurnHardNegatives);

  const out: Partial<Record<GoldenTurnRegime, RegimeCalibrationDiagnostic>> = {};
  for (const regime of REGIME_DISPLAY_ORDER) {
    const bucket = buckets.get(regime);
    if (!bucket) continue;
    const { posTurns, negTurns } = bucket;
    const nPosTurns = posTurns.length;
    const nNegTurns = negTurns.length;

    if (
      validAlpha &&
      nNegTurns >= minNegTurns &&
      1 / (nNegTurns + 1) <= alpha
    ) {
      const stats = computeJointConformalStats(
        negTurns,
        posTurns,
        alpha,
        includeHardNegs,
      );
      out[regime] = {
        nPosTurns,
        nNegTurns,
        empiricalFwer: stats.empiricalTurnFwer,
        turnRecall: stats.turnRecallAtThreshold,
        top1PositiveRecall: stats.top1PositiveRecall,
        allTurnEmpiricalFwer: stats.allTurnEmpiricalFwer,
        positiveTurnDistractorFwer: stats.positiveTurnDistractorFwer,
        gateThreshold: stats.gateThreshold,
        candidateThreshold: stats.candidateThreshold,
        conformalRiskBound: stats.conformalTurnRiskBound,
      };
      continue;
    }

    let negFalseInjects = 0;
    for (const turn of negTurns) {
      const outcome = evaluateTurnTop1Outcome(
        turn,
        gateThreshold,
        candidateThreshold,
      );
      if (outcome.isTop1Distractor) {
        negFalseInjects += 1;
      }
    }

    let top1RecalledPosTurns = 0;
    let posDistractorInjects = 0;
    for (const turn of posTurns) {
      const outcome = evaluateTurnTop1Outcome(
        turn,
        gateThreshold,
        candidateThreshold,
      );
      if (outcome.isTop1Positive) {
        top1RecalledPosTurns += 1;
      } else if (outcome.isTop1Distractor) {
        posDistractorInjects += 1;
      }
    }

    const top1PositiveRecall =
      nPosTurns > 0 ? top1RecalledPosTurns / nPosTurns : 0;
    const totalRegimeTurns = nNegTurns + nPosTurns;
    out[regime] = {
      nPosTurns,
      nNegTurns,
      empiricalFwer: nNegTurns > 0 ? negFalseInjects / nNegTurns : 0,
      turnRecall: top1PositiveRecall,
      top1PositiveRecall,
      allTurnEmpiricalFwer:
        totalRegimeTurns > 0
          ? (negFalseInjects + posDistractorInjects) / totalRegimeTurns
          : 0,
      positiveTurnDistractorFwer:
        nPosTurns > 0 ? posDistractorInjects / nPosTurns : 0,
    };
  }
  return out;
}

export function calibrateTurnLevelConformal(
  turns: readonly CalibrationTurnInput[],
  alpha: number = DEFAULT_CALIBRATION_ALPHA,
  meta: CalibrateTurnOptions = {},
): CalibrationRecord {
  const provider = meta.provider ?? "unassigned";
  const model = meta.model ?? "unassigned";
  const api =
    typeof meta.api === "string" && meta.api.trim().length > 0
      ? meta.api.trim()
      : undefined;
  const temperature =
    typeof meta.temperature === "number" && Number.isFinite(meta.temperature)
      ? meta.temperature
      : undefined;
  const promptSchemaHash = meta.promptSchemaHash ?? PROMPT_SCHEMA_HASH;
  const calibratedAt = meta.calibratedAt ?? new Date().toISOString();

  const negTurns: CalibrationTurnInput[] = [];
  const posTurns: CalibrationTurnInput[] = [];

  for (const turn of turns) {
    if (turn.expectedPositiveKeys.length === 0) {
      negTurns.push(turn);
    } else {
      posTurns.push(turn);
    }
  }

  const nNegTurns = negTurns.length;
  const nPosTurns = posTurns.length;

  // Pair-level AUROC across all labeled candidate scores (positives vs all nulls)
  const posPairScores: number[] = [];
  const negPairScores: number[] = [];

  for (const turn of negTurns) {
    for (const score of Object.values(turn.candidateScores)) {
      negPairScores.push(finiteProbability(score));
    }
  }

  for (const turn of posTurns) {
    const posSet = new Set(turn.expectedPositiveKeys);
    for (const key of posSet) {
      posPairScores.push(finiteProbability(turn.candidateScores[key]));
    }
    for (const [key, score] of Object.entries(turn.candidateScores)) {
      if (!posSet.has(key)) {
        negPairScores.push(finiteProbability(score));
      }
    }
  }

  const auroc = computePairLevelAuroc(posPairScores, negPairScores);

  // Finite-sample feasibility check: 1 / (n_neg_turns + 1) must be <= alpha
  const validAlpha = Number.isFinite(alpha) && alpha > 0 && alpha < 1;
  if (!validAlpha || nNegTurns === 0 || 1 / (nNegTurns + 1) > alpha) {
    const underPoweredCutoff = 1 + CONFORMAL_TIE_EPSILON;
    const regimeBreakdown = computeRegimeCalibrationBreakdown(
      turns,
      underPoweredCutoff,
      underPoweredCutoff,
    );
    return {
      provider,
      model,
      ...(api !== undefined ? { api } : {}),
      ...(temperature !== undefined ? { temperature } : {}),
      promptSchemaHash,
      alpha,
      nNegTurns,
      nPosTurns,
      gateThreshold: underPoweredCutoff,
      candidateThreshold: underPoweredCutoff,
      auroc,
      empiricalTurnFwer: 0,
      conformalTurnRiskBound: 1,
      turnRecallAtThreshold: 0,
      ...(Object.keys(regimeBreakdown).length > 0 ? { regimeBreakdown } : {}),
      calibratedAt,
    };
  }

  const stats = computeJointConformalStats(
    negTurns,
    posTurns,
    alpha,
    Boolean(meta.includePositiveTurnHardNegatives),
  );
  const regimeBreakdown = computeRegimeCalibrationBreakdown(
    turns,
    stats.gateThreshold,
    stats.candidateThreshold,
    {
      alpha,
      includePositiveTurnHardNegatives: meta.includePositiveTurnHardNegatives,
    },
  );
  const oof = meta.skipOof
    ? null
    : computeStratifiedOofDiagnostics(
        turns,
        alpha,
        Boolean(meta.includePositiveTurnHardNegatives),
      );

  return {
    provider,
    model,
    ...(api !== undefined ? { api } : {}),
    ...(temperature !== undefined ? { temperature } : {}),
    promptSchemaHash,
    alpha,
    nNegTurns,
    nPosTurns,
    gateThreshold: stats.gateThreshold,
    candidateThreshold: stats.candidateThreshold,
    marginalGateThreshold: stats.marginalGateThreshold,
    marginalCandidateThreshold: stats.marginalCandidateThreshold,
    auroc,
    empiricalTurnFwer: stats.empiricalTurnFwer,
    conformalTurnRiskBound: stats.conformalTurnRiskBound,
    turnRecallAtThreshold: stats.turnRecallAtThreshold,
    top1PositiveRecall: stats.top1PositiveRecall,
    allTurnEmpiricalFwer: stats.allTurnEmpiricalFwer,
    positiveTurnDistractorFwer: stats.positiveTurnDistractorFwer,
    ...(oof
      ? {
          oofEmpiricalFwer: oof.oofEmpiricalFwer,
          oofTop1Recall: oof.oofTop1Recall,
          oofAllTurnEmpiricalFwer: oof.oofAllTurnEmpiricalFwer,
        }
      : {}),
    ...(Object.keys(regimeBreakdown).length > 0 ? { regimeBreakdown } : {}),
    calibratedAt,
  };
}

function findInvalidRegimeReason(
  rec: CalibrationRecord,
  alphaLimit: number,
): string | undefined {
  const breakdown = rec.regimeBreakdown;
  if (breakdown === undefined) {
    return undefined;
  }
  if (!breakdown || typeof breakdown !== "object" || Array.isArray(breakdown)) {
    return "invalid regimeBreakdown structure";
  }
  for (const [regime, diag] of Object.entries(breakdown)) {
    if (diag === undefined) continue;
    if (!ALLOWED_REGIME_SET.has(regime)) {
      return `unknown regime ${regime} in regimeBreakdown`;
    }
    if (!diag || typeof diag !== "object" || Array.isArray(diag)) {
      return `regime ${regime} invalid diagnostic entry`;
    }
    const hasExplicitThresholds =
      diag.gateThreshold !== undefined ||
      diag.candidateThreshold !== undefined ||
      diag.conformalRiskBound !== undefined;
    if (!hasExplicitThresholds) {
      continue;
    }
    if (
      typeof diag.nNegTurns !== "number" ||
      !Number.isFinite(diag.nNegTurns) ||
      !Number.isInteger(diag.nNegTurns) ||
      diag.nNegTurns < 1 ||
      1 / (diag.nNegTurns + 1) > alphaLimit + 1e-12
    ) {
      return `regime ${regime} under-powered (nNegTurns=${String(diag.nNegTurns)}, alpha=${alphaLimit})`;
    }
    if (
      typeof diag.gateThreshold !== "number" ||
      !Number.isFinite(diag.gateThreshold) ||
      diag.gateThreshold <= 0 ||
      diag.gateThreshold > 1 ||
      typeof diag.candidateThreshold !== "number" ||
      !Number.isFinite(diag.candidateThreshold) ||
      diag.candidateThreshold <= 0 ||
      diag.candidateThreshold > 1
    ) {
      return `regime ${regime} invalid thresholds (gate=${String(diag.gateThreshold)}, cand=${String(diag.candidateThreshold)})`;
    }
    if (
      typeof diag.conformalRiskBound !== "number" ||
      !Number.isFinite(diag.conformalRiskBound) ||
      diag.conformalRiskBound > alphaLimit + 1e-12 ||
      diag.conformalRiskBound < 1 / (diag.nNegTurns + 1) - 1e-12
    ) {
      return `regime ${regime} conformalRiskBound=${String(diag.conformalRiskBound)} exceeds alpha=${alphaLimit}`;
    }
  }
  return undefined;
}

/**
 * Resolves Mondrian per-regime `(gateThreshold, candidateThreshold)` when
 * `calibration.regimeBreakdown[regime]` carries valid calibrated thresholds,
 * falling back to the top-level pooled thresholds (or `0.5` in observe mode).
 */
export function resolveCalibrationThresholds(
  calibration: CalibrationRecord | null | undefined,
  regime: GoldenTurnRegime,
): { gateThreshold: number; candidateThreshold: number } {
  if (!calibration) {
    return { gateThreshold: 0.5, candidateThreshold: 0.5 };
  }
  const pooledGate =
    typeof calibration.gateThreshold === "number" &&
    Number.isFinite(calibration.gateThreshold) &&
    calibration.gateThreshold > 0
      ? calibration.gateThreshold
      : 0.5;
  const pooledCandidate =
    typeof calibration.candidateThreshold === "number" &&
    Number.isFinite(calibration.candidateThreshold) &&
    calibration.candidateThreshold > 0
      ? calibration.candidateThreshold
      : 0.5;

  const diag = calibration.regimeBreakdown?.[regime];
  const hasValidAlpha =
    typeof calibration.alpha === "number" &&
    Number.isFinite(calibration.alpha) &&
    calibration.alpha > 0 &&
    calibration.alpha < 1;
  const maxThreshold = 1 + CONFORMAL_TIE_EPSILON * 10;
  if (
    hasValidAlpha &&
    diag &&
    typeof diag === "object" &&
    !Array.isArray(diag) &&
    typeof diag.gateThreshold === "number" &&
    Number.isFinite(diag.gateThreshold) &&
    diag.gateThreshold > 0 &&
    diag.gateThreshold <= maxThreshold &&
    typeof diag.candidateThreshold === "number" &&
    Number.isFinite(diag.candidateThreshold) &&
    diag.candidateThreshold > 0 &&
    diag.candidateThreshold <= maxThreshold &&
    typeof diag.nNegTurns === "number" &&
    Number.isFinite(diag.nNegTurns) &&
    Number.isInteger(diag.nNegTurns) &&
    diag.nNegTurns >= 1 &&
    1 / (diag.nNegTurns + 1) <= calibration.alpha + 1e-12 &&
    typeof diag.conformalRiskBound === "number" &&
    Number.isFinite(diag.conformalRiskBound) &&
    diag.conformalRiskBound <= calibration.alpha + 1e-12 &&
    diag.conformalRiskBound >= 1 / (diag.nNegTurns + 1) - 1e-12
  ) {
    return {
      gateThreshold: diag.gateThreshold,
      candidateThreshold: diag.candidateThreshold,
    };
  }

  return {
    gateThreshold: pooledGate,
    candidateThreshold: pooledCandidate,
  };
}

interface ActiveCalibrationCheckResult {
  ok: boolean;
  resolvedTemperature?: number;
  reason?: string;
}

function checkCalibrationGate(params: {
  calibration: CalibrationRecord | null | undefined;
  hasModel?: boolean;
  provider?: string;
  modelId?: string;
  api?: string;
  requireApiMatch?: boolean;
  resolvedTemperature?: number;
  alpha?: number;
  minAuroc?: number;
  promptSchemaHash?: string;
}): ActiveCalibrationCheckResult {
  const { calibration, resolvedTemperature } = params;
  const tempField = resolvedTemperature !== undefined ? { resolvedTemperature } : {};
  const fail = (reason: string): ActiveCalibrationCheckResult => ({ ok: false, ...tempField, reason });
  if (!calibration) return { ok: false, reason: "missing calibration file" };
  const expectedHash = params.promptSchemaHash ?? PROMPT_SCHEMA_HASH;
  if (!expectedHash) return fail("missing promptSchemaHash");
  if (calibration.promptSchemaHash !== expectedHash) {
    return fail(`promptSchemaHash mismatch (calibrated=${String(calibration.promptSchemaHash).slice(0, 12)}, current=${expectedHash.slice(0, 12)})`);
  }
  if (!params.hasModel) return { ok: false, reason: "no classifier model configured" };
  if (calibration.provider !== params.provider || calibration.model !== params.modelId) {
    return fail(`model mismatch (calibrated=${calibration.provider}/${calibration.model}, active=${String(params.provider)}/${String(params.modelId)})`);
  }
  if (
    calibration.api !== undefined &&
    (typeof calibration.api !== "string" ||
      calibration.api.trim().length === 0 ||
      ((params.requireApiMatch || params.api !== undefined) && calibration.api !== params.api))
  ) {
    return fail(`api mismatch (calibrated=${String(calibration.api)}, active=${String(params.api)})`);
  }
  if (
    calibration.temperature !== undefined &&
    (typeof calibration.temperature !== "number" ||
      !Number.isFinite(calibration.temperature) ||
      (resolvedTemperature !== undefined && (!Number.isFinite(resolvedTemperature) || Math.abs(calibration.temperature - resolvedTemperature) > 1e-6)))
  ) {
    return fail(`temperature mismatch (calibrated=${String(calibration.temperature)}, active=${String(resolvedTemperature)})`);
  }
  if (
    calibration.temperature === undefined &&
    resolvedTemperature !== undefined &&
    (!Number.isFinite(resolvedTemperature) || Math.abs(resolvedTemperature - STAGE2_PROMPT_TEMPLATE.temperature) > 1e-6)
  ) {
    return fail(`temperature mismatch (calibrated=unspecified, active=${resolvedTemperature})`);
  }

  const effectiveAlpha =
    params.alpha !== undefined && Number.isFinite(params.alpha) && Number.isFinite(calibration.alpha)
      ? Math.min(calibration.alpha, params.alpha)
      : (params.alpha ?? calibration.alpha);
  const regimeFailureReason =
    Number.isFinite(effectiveAlpha) && effectiveAlpha > 0 && effectiveAlpha < 1
      ? findInvalidRegimeReason(calibration, effectiveAlpha)
      : undefined;
  if (regimeFailureReason !== undefined) return fail(regimeFailureReason);

  const minAuroc = params.minAuroc ?? DEFAULT_MIN_AUROC;
  const alphaOk =
    params.alpha === undefined ||
    (typeof params.alpha === "number" &&
      Number.isFinite(params.alpha) &&
      params.alpha > 0 &&
      params.alpha < 1 &&
      typeof calibration.conformalTurnRiskBound === "number" &&
      Number.isFinite(calibration.conformalTurnRiskBound) &&
      calibration.conformalTurnRiskBound <= params.alpha + 1e-12);
  const minRisk = 1 / (calibration.nNegTurns + 1);
  const gateOk =
    alphaOk &&
    Boolean(calibration.provider && calibration.model) &&
    Number.isFinite(calibration.alpha) && calibration.alpha > 0 && calibration.alpha < 1 &&
    Number.isInteger(calibration.nNegTurns) && calibration.nNegTurns >= 1 && minRisk <= calibration.alpha + 1e-12 &&
    Number.isFinite(calibration.auroc) && calibration.auroc >= minAuroc &&
    Number.isFinite(calibration.conformalTurnRiskBound) &&
    calibration.conformalTurnRiskBound <= calibration.alpha + 1e-12 &&
    calibration.conformalTurnRiskBound >= minRisk - 1e-12 &&
    Number.isFinite(calibration.gateThreshold) && calibration.gateThreshold > 0 && calibration.gateThreshold <= 1 &&
    Number.isFinite(calibration.candidateThreshold) && calibration.candidateThreshold > 0 && calibration.candidateThreshold <= 1;

  if (!gateOk) {
    return fail(`gate failed (AUROC=${Number(calibration.auroc).toFixed(3)}, riskBound=${Number(calibration.conformalTurnRiskBound).toFixed(4)})`);
  }
  return { ok: true, ...tempField };
}

/**
 * Configuration-shift lock (arXiv:2608.01460) + finite-sample conformal risk
 * and AUROC enforce gate. Any mismatch reverts runtime to shadow "observe".
 */
export function passesEnforceGate(
  rec: CalibrationRecord | null | undefined,
  currentProvider: string,
  currentModel: string,
  currentHash: string = PROMPT_SCHEMA_HASH,
  minAuroc: number = DEFAULT_MIN_AUROC,
  context?: EnforceGateContext,
): boolean {
  if (!currentProvider || !currentModel || !currentHash) return false;
  return checkCalibrationGate({
    calibration: rec,
    hasModel: true,
    provider: currentProvider,
    modelId: currentModel,
    api: context?.api,
    requireApiMatch: context?.api !== undefined,
    resolvedTemperature: context?.temperature,
    minAuroc,
    promptSchemaHash: currentHash,
  }).ok;
}

export function validateActiveCalibration(params: {
  calibration: CalibrationRecord | null | undefined;
  model: Pick<ClassifierModel<ClassifierApi>, "provider" | "id" | "api"> | null | undefined;
  explicitTemperature?: number;
  alpha?: number;
  minAuroc?: number;
  promptSchemaHash?: string;
}): ActiveCalibrationCheckResult {
  const { calibration, model } = params;
  return checkCalibrationGate({
    calibration,
    hasModel: Boolean(model),
    provider: model?.provider,
    modelId: model?.id,
    api: model?.api,
    requireApiMatch: Boolean(model),
    resolvedTemperature: model ? resolveClassifierTemperature(model, params.explicitTemperature) : undefined,
    alpha: params.alpha,
    minAuroc: params.minAuroc,
    promptSchemaHash: params.promptSchemaHash,
  });
}

export interface GoldenTurnSpec {
  id: string;
  regime?: GoldenTurnRegime;
  prompt: string;
  recentContext?: string;
  activeFiles?: string[];
  candidates: Record<string, ScorableCandidate>;
  expectedPositiveKeys: string[];
}

function validateGoldenTurnRegime(turn: GoldenTurnSpec): string | undefined {
  if (
    turn.regime !== undefined &&
    (typeof turn.regime !== "string" || !ALLOWED_REGIME_SET.has(turn.regime))
  ) {
    return `Golden turn ${String(turn.id)} has invalid regime "${String(turn.regime)}" (expected turn0 | file_jit | stderr_jit)`;
  }
  return undefined;
}

export function parseGoldenTurnsJson(
  rawJson: string,
  sourcePath: string,
): GoldenTurnSpec[] {
  const raw = JSON.parse(rawJson) as { turns?: GoldenTurnSpec[] };
  if (!raw || !Array.isArray(raw.turns) || raw.turns.length === 0) {
    throw new Error(`Golden turns file ${sourcePath} contains no turns`);
  }
  for (const turn of raw.turns) {
    const regimeError = validateGoldenTurnRegime(turn);
    if (regimeError) {
      throw new Error(regimeError);
    }
  }
  return raw.turns;
}

export interface GoldenStagingLessonSpec {
  id: string;
  worthStaging: boolean;
  lesson: CompactionLessonCandidate;
}

export function parseGoldenStagingLessonsJson(
  rawJson: string,
): GoldenStagingLessonSpec[] {
  const raw = JSON.parse(rawJson) as { stagingLessons?: unknown };
  if (!raw || !Array.isArray(raw.stagingLessons)) {
    return [];
  }
  return raw.stagingLessons.filter(
    (entry): entry is GoldenStagingLessonSpec =>
      Boolean(entry) &&
      typeof entry === "object" &&
      typeof (entry as GoldenStagingLessonSpec).id === "string" &&
      typeof (entry as GoldenStagingLessonSpec).worthStaging === "boolean" &&
      Boolean((entry as GoldenStagingLessonSpec).lesson) &&
      typeof (entry as GoldenStagingLessonSpec).lesson.summary === "string",
  );
}

export function calibrateCompactionStagingConformal(
  samples: ReadonlyArray<{ probability: number; worthStaging: boolean }>,
  alpha: number = DEFAULT_STAGING_ALPHA,
  minAuroc: number = DEFAULT_MIN_AUROC,
): {
  compactionThreshold: number;
  stagingAlpha: number;
  stagingAuroc: number;
  stagingEmpiricalFpr: number;
  stagingRecall: number;
  passedStagingGate: boolean;
} {
  const posScores: number[] = [];
  const negScores: number[] = [];
  for (const sample of samples) {
    const p = finiteProbability(sample.probability);
    if (sample.worthStaging) posScores.push(p);
    else negScores.push(p);
  }
  const minNegRequired = Math.ceil(1 / alpha - 1);
  if (negScores.length < minNegRequired || posScores.length < 5) {
    throw new Error(
      `Insufficient staging calibration samples (pos=${posScores.length} min=5, neg=${negScores.length} min=${minNegRequired} for alpha=${alpha})`,
    );
  }

  const stagingAuroc = computePairLevelAuroc(posScores, negScores);
  const candidateSet = new Set<number>([
    MIN_ADAPTIVE_COMPACTION_THRESHOLD,
    DEFAULT_COMPACTION_THRESHOLD,
    MAX_EXPLICIT_COMPACTION_THRESHOLD,
  ]);
  for (const score of negScores) {
    const clamped = Math.max(
      MIN_ADAPTIVE_COMPACTION_THRESHOLD,
      Math.min(MAX_EXPLICIT_COMPACTION_THRESHOLD, score + CONFORMAL_TIE_EPSILON),
    );
    candidateSet.add(clamped);
  }
  const candidates = [...candidateSet].sort((a, b) => a - b);
  let compactionThreshold = 1 + CONFORMAL_TIE_EPSILON;
  let riskOk = false;
  for (const lambda of candidates) {
    const negAtOrAbove = negScores.filter((s) => s >= lambda).length;
    const riskBound = (1 + negAtOrAbove) / (negScores.length + 1);
    if (riskBound <= alpha + 1e-12) {
      compactionThreshold = lambda;
      riskOk = true;
      break;
    }
  }

  const stagingEmpiricalFpr =
    negScores.filter((s) => s >= compactionThreshold).length / negScores.length;
  const stagingRecall =
    posScores.filter((s) => s >= compactionThreshold).length / posScores.length;

  return {
    compactionThreshold,
    stagingAlpha: alpha,
    stagingAuroc,
    stagingEmpiricalFpr,
    stagingRecall,
    passedStagingGate: riskOk && stagingAuroc >= minAuroc,
  };
}

export async function evaluateGoldenTurnsForCalibration(params: {
  turns: readonly GoldenTurnSpec[];
  stagingLessons?: readonly GoldenStagingLessonSpec[];
  stagingAlpha?: number;
  classifier: ClassifierClient;
  model: ClassifierModel<ClassifierApi>;
  alpha: number;
  minAuroc: number;
  timeoutMs: number;
  temperature?: number;
  parentSignal?: AbortSignal;
  includePositiveTurnHardNegatives?: boolean;
  abortOnFirstError?: boolean;
  onTurnScored?: (turn: GoldenTurnSpec, res: ScoreCandidatesResult<ScorableCandidate>) => void;
}) {
  for (const turn of params.turns) {
    const regimeError = validateGoldenTurnRegime(turn);
    if (regimeError) {
      return {
        ok: false,
        passedGate: false,
        gateCheck: { ok: false, reason: regimeError } as ActiveCalibrationCheckResult,
        record: undefined as CalibrationRecord | undefined,
        turnsEvaluated: 0,
        failedTurns: [{ id: String(turn.id), error: regimeError }],
      };
    }
  }

  const turnInputs: Array<CalibrationTurnInput & { regime: GoldenTurnRegime }> = [];
  const failedTurns: Array<{ id: string; error: string }> = [];

  for (const turn of params.turns) {
    const scoreRes = await scoreCandidatesSinglePass({
      classifier: params.classifier,
      model: params.model,
      prompt: turn.prompt,
      recentContext: turn.recentContext,
      activeFiles: turn.activeFiles,
      candidates: Object.values(turn.candidates),
      gateThreshold: 0.5,
      candidateThreshold: 0.5,
      timeoutMs: params.timeoutMs,
      parentSignal: params.parentSignal,
      temperature: params.temperature,
      observeOnly: true,
    });
    params.onTurnScored?.(turn, scoreRes);
    if (!scoreRes.ok) {
      const error = scoreRes.errorMessage ?? "classification failed";
      failedTurns.push({ id: turn.id, error });
      if (params.abortOnFirstError) {
        return { ok: false, passedGate: false, gateCheck: { ok: false, reason: error } as ActiveCalibrationCheckResult, record: undefined as CalibrationRecord | undefined, turnsEvaluated: turnInputs.length, failedTurns };
      }
      continue;
    }
    turnInputs.push({
      regime: turn.regime ?? "turn0",
      gateScore: scoreRes.gateScore,
      candidateScores: scoreRes.scoresByTopicKey,
      expectedPositiveKeys: turn.expectedPositiveKeys,
    });
  }

  const baseRecord = calibrateTurnLevelConformal(turnInputs, params.alpha, {
    provider: params.model.provider,
    model: params.model.id,
    api: params.model.api,
    temperature: resolveClassifierTemperature(params.model, params.temperature),
    promptSchemaHash: PROMPT_SCHEMA_HASH,
    includePositiveTurnHardNegatives: params.includePositiveTurnHardNegatives ?? true,
  });
  const record: CalibrationRecord = {
    ...baseRecord,
    clopperPearsonUpper95Fwer: computeClopperPearsonUpperBound(
      Math.round(baseRecord.empiricalTurnFwer * baseRecord.nNegTurns),
      baseRecord.nNegTurns,
      0.95,
    ),
  };
  let stagingLessonsEvaluated = 0;
  const failedStagingLessons: Array<{ id: string; error: string }> = [];
  let finalRecord: CalibrationRecord = record;

  if (params.stagingLessons && params.stagingLessons.length > 0 && failedTurns.length === 0) {
    const stagingSamples: Array<{ probability: number; worthStaging: boolean }> = [];
    for (const entry of params.stagingLessons) {
      const res = await classifyCompactionLesson({
        classifier: params.classifier,
        model: params.model,
        lesson: entry.lesson,
        threshold: DEFAULT_COMPACTION_THRESHOLD,
        timeoutMs: params.timeoutMs,
        parentSignal: params.parentSignal,
        temperature: params.temperature,
      });
      if (!res.ok) {
        failedStagingLessons.push({
          id: entry.id,
          error: res.errorMessage ?? "staging classification failed",
        });
        continue;
      }
      stagingLessonsEvaluated += 1;
      stagingSamples.push({
        probability: res.probability,
        worthStaging: entry.worthStaging,
      });
    }
    if (failedStagingLessons.length === 0) {
      try {
        const stagingCal = calibrateCompactionStagingConformal(
          stagingSamples,
          params.stagingAlpha ?? DEFAULT_STAGING_ALPHA,
          params.minAuroc,
        );
        if (stagingCal.passedStagingGate) {
          finalRecord = {
            ...record,
            compactionThreshold: stagingCal.compactionThreshold,
            stagingAlpha: stagingCal.stagingAlpha,
            stagingAuroc: stagingCal.stagingAuroc,
            stagingEmpiricalFpr: stagingCal.stagingEmpiricalFpr,
            stagingRecall: stagingCal.stagingRecall,
          };
        }
      } catch (err) {
        failedStagingLessons.push({
          id: "staging-calibration",
          error: err instanceof Error ? err.message : String(err),
        });
      }
    }
  }

  const gateCheck = validateActiveCalibration({
    calibration: finalRecord,
    model: params.model,
    explicitTemperature: params.temperature,
    alpha: params.alpha,
    minAuroc: params.minAuroc,
  });

  return {
    ok: failedTurns.length === 0,
    passedGate: failedTurns.length === 0 && gateCheck.ok,
    gateCheck,
    record: finalRecord as CalibrationRecord | undefined,
    turnsEvaluated: turnInputs.length,
    failedTurns,
    stagingLessonsEvaluated,
    failedStagingLessons,
  };
}

/**
 * Resolves the `worth_staging` threshold for compaction/settle lesson staging.
 * When an explicit `compactionThreshold` is configured, it decouples staging
 * from retrieval `candidateThreshold` and clamps into `[0.35, 0.95]`.
 * Otherwise falls back to `DEFAULT_COMPACTION_THRESHOLD` (`0.7`) unless an
 * active `CalibrationRecord` passes `validateActiveCalibration` for the
 * current classifier model, in which case it clamps `candidateThreshold` into
 * `[0.35, 0.7]`.
 */
export function resolveCompactionLessonThreshold(params: {
  calibration: CalibrationRecord | null | undefined;
  model: Pick<ClassifierModel<ClassifierApi>, "provider" | "id" | "api">;
  explicitTemperature?: number;
  compactionThreshold?: number;
  alpha?: number;
  minAuroc?: number;
  promptSchemaHash?: string;
}): number {
  if (
    typeof params.compactionThreshold === "number" &&
    Number.isFinite(params.compactionThreshold)
  ) {
    return clampCompactionThreshold(params.compactionThreshold);
  }
  if (!validateActiveCalibration(params).ok || !params.calibration) {
    return DEFAULT_COMPACTION_THRESHOLD;
  }
  if (
    typeof params.calibration.compactionThreshold === "number" &&
    Number.isFinite(params.calibration.compactionThreshold)
  ) {
    return clampCompactionThreshold(params.calibration.compactionThreshold);
  }
  return Math.max(
    MIN_ADAPTIVE_COMPACTION_THRESHOLD,
    Math.min(DEFAULT_COMPACTION_THRESHOLD, params.calibration.candidateThreshold),
  );
}

const TRIVIAL_ACK_SET = new Set([
  "ok",
  "okay",
  "k",
  "kk",
  "thanks",
  "thank you",
  "thx",
  "ty",
  "yes",
  "yeah",
  "yep",
  "yup",
  "no",
  "nope",
  "nah",
  "sure",
  "sounds good",
  "lgtm",
  "looks good",
  "got it",
  "great",
  "cool",
  "nice",
  "awesome",
  "perfect",
  "done",
  "continue",
  "go ahead",
  "proceed",
  "do it",
  "please continue",
  "ship it",
  "hi",
  "hello",
  "hey",
  "bye",
  "goodbye",
]);

const TECHNICAL_SIGNAL_RE = /[\/\\._:`-]|[0-9]|[a-z][A-Z]/;

/**
 * Tier-0 <0.05 ms skip filter for empty turns, slash commands, and pure
 * conversational acknowledgements. Deliberately conservative so technical
 * prompts always proceed to Stage 1/2.
 */
export function shouldSkipRecall(
  prompt: string,
  activeFiles: readonly string[] = [],
): boolean {
  const trimmed = prompt.trim();
  if (trimmed.length === 0) {
    return true;
  }
  if (trimmed.startsWith("/")) {
    return true;
  }

  if (trimmed.length <= 48) {
    const clauses = trimmed
      .toLowerCase()
      .split(/[,;.!?]+/)
      .map((part) => part.replace(/\s+/g, " ").trim())
      .filter((part) => part.length > 0);
    if (clauses.length === 0) {
      return true;
    }
    if (clauses.every((clause) => TRIVIAL_ACK_SET.has(clause))) {
      return true;
    }
  }

  if (
    trimmed.length < 4 &&
    activeFiles.length === 0 &&
    !TECHNICAL_SIGNAL_RE.test(trimmed)
  ) {
    return true;
  }

  return false;
}

const RECALLED_MEMORIES_BLOCK_RE =
  /<recalled_memories\b[^>]*>[\s\S]*?<\/recalled_memories>/gi;
const SESSION_HANDOFF_BLOCK_RE =
  /<session_handoff\b[^>]*>[\s\S]*?<\/session_handoff>/gi;
const POST_COMPACTION_BLOCK_RE =
  /<post_compaction_regrounding\b[^>]*>[\s\S]*?<\/post_compaction_regrounding>/gi;
const UNCLOSED_RECALL_OR_HANDOFF_RE =
  /<(?:recalled_memories|session_handoff|post_compaction_regrounding)\b[^>]*>[\s\S]*$/gi;
const ROLE_AND_CONTROL_TAG_RE =
  /<\/?(?:system|assistant|user|developer|tool|tool_call|tool_result|instructions?|prompt|thinking|thought|recalled_memories|session_handoff|post_compaction_regrounding|private)(?:\s[^>]*)?>/gi;
const SPECIAL_TOKEN_TAG_RE =
  /<\|(?:im_start|im_end|system|user|assistant|endoftext|eot_id|start_header_id|end_header_id)[^|]*\|>|\[\/?(?:INST|SYS)\]/gi;

/**
 * Strips `<private>` blocks (closed or truncated) with `""` so split tags and
 * secrets collapse for downstream scrubbing, strips injected recall/handoff
 * blocks (anti-echo), scrubs secrets and sensitive file paths, strips
 * role/prompt-injection tags, collapses whitespace, and caps length before
 * building classifier JSON `state`.
 */
export function sanitizeForState(text: string, maxChars = 4000): string {
  if (!text) return "";

  let out = text
    .replace(PRIVATE_BLOCK_OR_UNCLOSED_RE, "")
    .replace(RECALLED_MEMORIES_BLOCK_RE, " ")
    .replace(SESSION_HANDOFF_BLOCK_RE, " ")
    .replace(POST_COMPACTION_BLOCK_RE, " ")
    .replace(UNCLOSED_RECALL_OR_HANDOFF_RE, " ");

  out = scrubSensitiveInlinePaths(redactSecretsAndPrivate(out));

  out = out
    .replace(ROLE_AND_CONTROL_TAG_RE, " ")
    .replace(SPECIAL_TOKEN_TAG_RE, " ")
    .replace(/\s+/g, " ")
    .trim();

  if (maxChars > 0 && out.length > maxChars) {
    out = out.slice(0, maxChars).trimEnd();
  }

  return out;
}

function sanitizePathList(
  paths: readonly string[] | undefined,
  limit: number,
): string[] {
  if (!paths || paths.length === 0) return [];
  const out: string[] = [];
  for (const raw of paths) {
    if (!raw || isSensitiveFilePath(raw)) continue;
    out.push(sanitizeForState(raw, 160));
    if (out.length >= limit) break;
  }
  return out;
}

function normalizeUniqueStrings(
  values: readonly string[] | undefined,
  normalize: (value: string) => string,
): string[] {
  if (!values || values.length === 0) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of values) {
    if (typeof raw !== "string") continue;
    const normalized = normalize(raw).toLowerCase();
    if (!normalized || seen.has(normalized)) continue;
    seen.add(normalized);
    out.push(normalized);
  }
  return out;
}

function computeSingletonTargetKey(
  candidate: Pick<
    ScorableCandidate,
    "kind" | "symbols" | "citedPaths" | "citations"
  >,
): string | null {
  const kind =
    typeof candidate.kind === "string" ? candidate.kind.trim().toLowerCase() : "";
  if (!kind) return null;

  const rawPaths =
    candidate.citedPaths ?? candidate.citations?.map((c) => c.path) ?? [];
  const files = normalizeUniqueStrings(rawPaths, (raw) => {
    const norm = normalizePosixPath(raw);
    return isSensitiveFilePath(norm) ? "" : norm;
  });
  if (files.length !== 1) return null;

  const symbols = normalizeUniqueStrings(candidate.symbols, (s) => s.trim());
  if (symbols.length > 1) return null;

  return `${kind}|${files[0]!}|${symbols[0] ?? ""}`;
}

function normalizeTopicLinkKey(raw: string): string {
  const trimmed = raw.trim();
  const unbracketed =
    trimmed.startsWith("[[") && trimmed.endsWith("]]")
      ? trimmed.slice(2, -2).trim()
      : trimmed;
  return unbracketed.toLowerCase();
}

function referencesTopicKey(
  source: Pick<ScorableCandidate, "links"> & { content?: string },
  targetKeyLower: string,
): boolean {
  if (!targetKeyLower) return false;
  if (source.links?.some((link) => normalizeTopicLinkKey(link) === targetKeyLower)) {
    return true;
  }
  if (
    typeof source.content === "string" &&
    source.content.includes("[[") &&
    extractWikiLinks(source.content).some((link) => link.toLowerCase() === targetKeyLower)
  ) {
    return true;
  }
  return false;
}

function hasExplicitTopicLink(
  a: Pick<ScorableCandidate, "topic_key" | "links"> & { content?: string },
  b: Pick<ScorableCandidate, "topic_key" | "links"> & { content?: string },
): boolean {
  const keyA = normalizeTopicLinkKey(a.topic_key);
  const keyB = normalizeTopicLinkKey(b.topic_key);
  return referencesTopicKey(a, keyB) || referencesTopicKey(b, keyA);
}

function hasSingletonTargetCollision(
  accepted: ReadonlyArray<
    Pick<
      ScorableCandidate,
      "topic_key" | "kind" | "symbols" | "links" | "citedPaths" | "citations"
    > & { content?: string }
  >,
  candidate: Pick<
    ScorableCandidate,
    "topic_key" | "kind" | "symbols" | "links" | "citedPaths" | "citations"
  > & { content?: string },
): boolean {
  const candKey = computeSingletonTargetKey(candidate);
  if (candKey === null) return false;

  for (const prev of accepted) {
    if (computeSingletonTargetKey(prev) !== candKey) continue;
    if (!hasExplicitTopicLink(prev, candidate)) {
      return true;
    }
  }
  return false;
}

export const DEFAULT_SECOND_CARD_MIN_PROB = 0.90;
export const DEFAULT_SECOND_CARD_MAX_GAP = 0.04;

function rankPassingCandidates<
  TCandidate extends ScorableCandidate = ScorableCandidate,
>(
  scored: readonly ScoredCandidate<TCandidate>[],
): ScoredCandidate<TCandidate>[] {
  return scored
    .filter((item) => item.passedThreshold)
    .sort((a, b) => {
      if (b.probability !== a.probability) {
        return b.probability - a.probability;
      }
      return a.index - b.index;
    });
}

/**
 * Deterministic Slot-2+ dominance margin filter: once rank-1 passes the
 * Turn-Level Conformal gate, admit secondary passing cards only if they have an
 * explicit `[[wikilink]]` / `links` edge with rank-1 OR clear both the
 * high-confidence floor and narrow gap to rank-1.
 */
export function selectDominantPassingCandidates<
  TCandidate extends ScorableCandidate = ScorableCandidate,
>(
  scored: readonly ScoredCandidate<TCandidate>[],
  options?: {
    maxInject?: number;
    allowLinkedBundle?: boolean;
    candidateThreshold?: number;
    secondCardMinProb?: number;
    secondCardMaxGap?: number;
  },
): ScoredCandidate<TCandidate>[] {
  const configuredCap =
    typeof options?.maxInject === "number" && Number.isFinite(options.maxInject)
      ? Math.max(0, Math.floor(options.maxInject))
      : DEFAULT_MAX_INJECT;
  if (configuredCap <= 0) {
    return [];
  }

  const ranked = rankPassingCandidates(scored);
  if (ranked.length === 0) {
    return [];
  }

  const top1 = ranked[0]!;
  if (configuredCap <= 1) {
    if (options?.allowLinkedBundle !== false) {
      for (let i = 1; i < ranked.length; i += 1) {
        const cand = ranked[i]!;
        if (
          hasExplicitTopicLink(top1.candidate, cand.candidate) &&
          !hasSingletonTargetCollision([top1.candidate], cand.candidate)
        ) {
          return [top1, cand];
        }
      }
    }
    return [top1];
  }

  const secondCardMinProb =
    typeof options?.secondCardMinProb === "number" &&
    Number.isFinite(options.secondCardMinProb)
      ? options.secondCardMinProb
      : DEFAULT_SECOND_CARD_MIN_PROB;
  const secondCardMaxGap =
    typeof options?.secondCardMaxGap === "number" &&
    Number.isFinite(options.secondCardMaxGap)
      ? options.secondCardMaxGap
      : DEFAULT_SECOND_CARD_MAX_GAP;
  const effectiveFloor = Math.max(
    options?.candidateThreshold ?? 0,
    secondCardMinProb,
  );

  const out: ScoredCandidate<TCandidate>[] = [top1];
  const accepted: TCandidate[] = [top1.candidate];
  for (let i = 1; i < ranked.length; i += 1) {
    if (out.length >= configuredCap) {
      break;
    }
    const cand = ranked[i]!;
    if (hasSingletonTargetCollision(accepted, cand.candidate)) {
      continue;
    }
    if (
      hasExplicitTopicLink(top1.candidate, cand.candidate) ||
      (cand.probability >= effectiveFloor &&
        top1.probability - cand.probability <= secondCardMaxGap + 1e-9)
    ) {
      out.push(cand);
      accepted.push(cand.candidate);
    }
  }
  return out;
}

/**
 * Orders descending-ranked cards into Liu et al. (TACL 2024) U-shaped
 * primacy/recency edge order (`[c1, c3, ..., c2]`) so the top-2 winners always
 * occupy the outer prompt edges when injecting 3+ cards.
 */
export function orderEdgePriority<T>(rankedDesc: readonly T[]): T[] {
  if (rankedDesc.length <= 2) {
    return [...rankedDesc];
  }
  return [rankedDesc[0]!, ...rankedDesc.slice(2), rankedDesc[1]!];
}

function buildStage2CandidateQuestion(slot: string): ClassifierBoolQuestion {
  const tmpl = STAGE2_PROMPT_TEMPLATE.candidate;
  return {
    type: "bool",
    instructions: tmpl.instructionsTemplate.replaceAll("{{slot}}", slot),
    criteria: {
      true: tmpl.criteria.true.replaceAll("{{slot}}", slot),
      false: tmpl.criteria.false.replaceAll("{{slot}}", slot),
    },
  };
}

function buildStage2ClassifierContext(params: {
  prompt: string;
  recentContext?: string;
  activeFiles?: readonly string[];
  candidates: readonly ScorableCandidate[];
}): ClassifierContext {
  const bounded = params.candidates.slice(0, MAX_STAGE2_CANDIDATES);
  const stateCandidates: Record<string, JsonObject> = {};
  const questions: Record<string, ClassifierBoolQuestion> = {
    needs_memory: {
      type: "bool",
      instructions: STAGE2_PROMPT_TEMPLATE.needs_memory.instructions,
      criteria: {
        true: STAGE2_PROMPT_TEMPLATE.needs_memory.criteria.true,
        false: STAGE2_PROMPT_TEMPLATE.needs_memory.criteria.false,
      },
    },
  };

  for (let i = 0; i < bounded.length; i += 1) {
    const card = bounded[i]!;
    const slot = `c${i}`;
    const paths = card.citedPaths ?? card.citations?.map((c) => c.path) ?? [];

    stateCandidates[slot] = {
      topic_key: sanitizeForState(card.topic_key, 120),
      scope: card.scope ?? "repo",
      kind: card.kind,
      title: sanitizeForState(card.title, 160),
      content: sanitizeForState(card.content, 480),
      symbols: (card.symbols ?? []).slice(0, 12).map((s) => sanitizeForState(s, 80)),
      links: (card.links ?? []).slice(0, 8).map((l) => sanitizeForState(l, 120)),
      files: sanitizePathList(paths, 8),
    };

    questions[slot] = buildStage2CandidateQuestion(slot);
  }

  const state: JsonObject = {
    prompt: sanitizeForState(params.prompt, 2000),
    recent_context: sanitizeForState(params.recentContext ?? "", 2500),
    active_files: sanitizePathList(params.activeFiles, 20),
    candidates: stateCandidates,
  };

  return { state, questions };
}

interface ClassifyCallOutcome {
  ok: boolean;
  timedOut: boolean;
  aborted: boolean;
  result?: ClassifierResult;
  errorMessage?: string;
  latencyMs: number;
}

export function resolveClassifierTemperature(
  model: Pick<ClassifierModel<ClassifierApi>, "api">,
  explicitTemperature?: number,
): number {
  if (model.api === "llama-cpp-classify") {
    return explicitTemperature !== undefined &&
      Number.isFinite(explicitTemperature) &&
      explicitTemperature > 0
      ? explicitTemperature
      : 1;
  }
  return explicitTemperature !== undefined && Number.isFinite(explicitTemperature)
    ? explicitTemperature
    : STAGE2_TEMPERATURE;
}

async function runClassifyFailOpen(params: {
  classifier: ClassifierClient;
  model: ClassifierModel<ClassifierApi>;
  context: ClassifierContext;
  timeoutMs: number;
  parentSignal?: AbortSignal;
  temperature?: number;
  sessionId?: string;
}): Promise<ClassifyCallOutcome> {
  const startedAt = performance.now();
  const effectiveTimeoutMs = normalizeBoundedInt(
    params.timeoutMs,
    DEFAULT_CLASSIFY_TIMEOUT_MS,
    1,
    60_000,
  );

  if (params.parentSignal?.aborted) {
    return {
      ok: false,
      timedOut: false,
      aborted: true,
      errorMessage: "Aborted before classifier dispatch",
      latencyMs: performance.now() - startedAt,
    };
  }

  const timeoutController = new AbortController();
  let didTimeout = false;
  const timer = setTimeout(() => {
    didTimeout = true;
    timeoutController.abort(
      new DOMException(
        `Classifier request timed out after ${effectiveTimeoutMs}ms`,
        "TimeoutError",
      ),
    );
  }, effectiveTimeoutMs);

  const combinedSignal = params.parentSignal
    ? AbortSignal.any([timeoutController.signal, params.parentSignal])
    : timeoutController.signal;

  const options: ClassifierOptions = {
    signal: combinedSignal,
    temperature: resolveClassifierTemperature(params.model, params.temperature),
    maxRetries: 0,
    ...(params.sessionId ? { sessionId: params.sessionId } : {}),
  };

  let abortCleanup: (() => void) | undefined;
  const abortPromise = new Promise<ClassifyCallOutcome>((resolve) => {
    const onAbort = () => {
      const timedOut = didTimeout || timeoutController.signal.aborted;
      resolve({
        ok: false,
        timedOut,
        aborted: !timedOut,
        errorMessage: timedOut
          ? `Classifier timed out after ${effectiveTimeoutMs}ms`
          : "Classifier request aborted",
        latencyMs: performance.now() - startedAt,
      });
    };
    if (combinedSignal.aborted) {
      onAbort();
      return;
    }
    combinedSignal.addEventListener("abort", onAbort, { once: true });
    abortCleanup = () => combinedSignal.removeEventListener("abort", onAbort);
  });

  const classifyPromise: Promise<ClassifyCallOutcome> = Promise.resolve()
    .then(() => params.classifier.classify(params.model, params.context, options))
    .then((result): ClassifyCallOutcome => {
      const latencyMs = performance.now() - startedAt;
      if (!result || result.stopReason !== "stop") {
        const timedOut = didTimeout || timeoutController.signal.aborted;
        const aborted = !timedOut && result?.stopReason === "aborted";
        return {
          ok: false,
          timedOut,
          aborted,
          result,
          errorMessage:
            result?.errorMessage ??
            `Classifier stopped with reason: ${result?.stopReason ?? "unknown"}`,
          latencyMs,
        };
      }
      return {
        ok: true,
        timedOut: false,
        aborted: false,
        result,
        latencyMs,
      };
    })
    .catch((err: unknown): ClassifyCallOutcome => {
      const latencyMs = performance.now() - startedAt;
      const timedOut = didTimeout || timeoutController.signal.aborted;
      const aborted = !timedOut && Boolean(params.parentSignal?.aborted);
      return {
        ok: false,
        timedOut,
        aborted,
        errorMessage: err instanceof Error ? err.message : String(err),
        latencyMs,
      };
    });

  try {
    return await Promise.race([classifyPromise, abortPromise]);
  } finally {
    clearTimeout(timer);
    abortCleanup?.();
  }
}

function readStrictBoolProbability(
  result: ClassifierResult,
  questionId: string,
): { ok: true; value: number } | { ok: false; error: string } {
  const answer = result.answers?.[questionId];
  if (!answer) {
    return {
      ok: false,
      error: `Classifier response omitted required bool answer "${questionId}"`,
    };
  }
  if (answer.type !== "bool") {
    return {
      ok: false,
      error: `Classifier response for "${questionId}" had non-bool type "${String((answer as { type?: unknown }).type)}"`,
    };
  }
  const p = answer.probability;
  if (typeof p !== "number" || !Number.isFinite(p) || p < 0 || p > 1) {
    return {
      ok: false,
      error: `Classifier response for "${questionId}" had invalid probability ${String(p)}`,
    };
  }
  return { ok: true, value: p };
}

/**
 * Single-pass Stage-2 bool classifier gate.
 * Evaluates <= 12 Stage-1 L1 candidates plus `needs_memory` in ONE `classify()`
 * call, applies Turn-Level Conformal thresholds, defaults `maxInject` to 1,
 * and applies Liu et al. (TACL 2024) U-shaped edge ordering when `maxInject > 2`
 * yields >= 3 winners. Fails open (`selected: []`) on timeout or error.
 */
export async function scoreCandidatesSinglePass<
  TCandidate extends ScorableCandidate = ScorableCandidate,
>(
  params: ScoreCandidatesParams<TCandidate>,
): Promise<ScoreCandidatesResult<TCandidate>> {
  const maxCandidates = normalizeBoundedInt(
    params.maxCandidates,
    MAX_STAGE2_CANDIDATES,
    0,
    MAX_STAGE2_CANDIDATES,
  );
  const bounded = params.candidates.slice(0, maxCandidates);

  if (bounded.length === 0) {
    return {
      ok: true,
      skipped: true,
      timedOut: false,
      aborted: false,
      gateScore: 0,
      gatePassed: false,
      scored: [],
      scoresByTopicKey: {},
      scoresBySlot: {},
      selected: [],
      wouldSelect: [],
      latencyMs: 0,
    };
  }

  const context = buildStage2ClassifierContext({
    prompt: params.prompt,
    recentContext: params.recentContext,
    activeFiles: params.activeFiles,
    candidates: bounded,
  });

  const outcome = await runClassifyFailOpen({
    classifier: params.classifier,
    model: params.model,
    context,
    timeoutMs: params.timeoutMs ?? DEFAULT_CLASSIFY_TIMEOUT_MS,
    parentSignal: params.parentSignal,
    temperature: params.temperature,
    sessionId: params.sessionId,
  });

  const failScore = (
    errorMessage: string | undefined,
    timedOut = false,
    aborted = false,
  ): ScoreCandidatesResult<TCandidate> => ({
    ok: false,
    skipped: false,
    timedOut,
    aborted,
    gateScore: 0,
    gatePassed: false,
    scored: [],
    scoresByTopicKey: {},
    scoresBySlot: {},
    selected: [],
    wouldSelect: [],
    usage: outcome.result?.usage,
    errorMessage,
    latencyMs: outcome.latencyMs,
  });

  if (!outcome.ok || !outcome.result) {
    return failScore(outcome.errorMessage, outcome.timedOut, outcome.aborted);
  }

  const gateRead = readStrictBoolProbability(outcome.result, "needs_memory");
  if (!gateRead.ok) {
    return failScore(gateRead.error);
  }
  const gateScore = gateRead.value;
  const gatePassed = gateScore >= params.gateThreshold;

  const scored: ScoredCandidate<TCandidate>[] = [];
  const scoresByTopicKey: Record<string, number> = {};
  const scoresBySlot: Record<string, number> = {};

  for (let i = 0; i < bounded.length; i += 1) {
    const candidate = bounded[i]!;
    const slot = `c${i}`;
    const slotRead = readStrictBoolProbability(outcome.result, slot);
    if (!slotRead.ok) {
      return failScore(slotRead.error);
    }
    const probability = slotRead.value;
    const passedThreshold = probability >= params.candidateThreshold;

    scored.push({
      slot,
      index: i,
      candidate,
      probability,
      passedThreshold,
    });
    scoresBySlot[slot] = probability;
    const prevTopicScore = Object.hasOwn(scoresByTopicKey, candidate.topic_key)
      ? scoresByTopicKey[candidate.topic_key]!
      : 0;
    scoresByTopicKey[candidate.topic_key] = Math.max(
      prevTopicScore,
      probability,
    );
  }

  const maxInject = normalizeBoundedInt(
    params.maxInject,
    DEFAULT_MAX_INJECT,
    0,
    MAX_STAGE2_CANDIDATES,
  );

  let wouldSelect: ScoredCandidate<TCandidate>[] = [];
  if (gatePassed && maxInject > 0) {
    const dominantDesc = selectDominantPassingCandidates(scored, {
      maxInject,
      allowLinkedBundle: true,
      candidateThreshold: params.candidateThreshold,
    });
    wouldSelect = orderEdgePriority(dominantDesc);
  }

  return {
    ok: true,
    skipped: false,
    timedOut: false,
    aborted: false,
    gateScore,
    gatePassed,
    scored,
    scoresByTopicKey,
    scoresBySlot,
    selected: params.observeOnly ? [] : wouldSelect,
    wouldSelect,
    usage: outcome.result.usage,
    latencyMs: outcome.latencyMs,
  };
}

/**
 * Batched pairwise contradiction & duplicate audit for `/memory doctor`
 * (arXiv:2611.27112). Scores up to 16 candidate pairs in a single `classify()`
 * call using strictly `type: "bool"` questions `p<K>_contradicts` and
 * `p<K>_duplicates` referencing `pairs.p<K>.a` and `pairs.p<K>.b`.
 */
export async function classifyPairwiseConflicts(
  params: ClassifyPairwiseConflictsParams,
): Promise<ClassifyPairwiseConflictsResult> {
  const bounded = params.pairs.slice(0, MAX_CONFLICT_PAIRS);
  if (bounded.length === 0) {
    return {
      ok: true,
      skipped: true,
      timedOut: false,
      aborted: false,
      results: [],
      flaggedContradictions: [],
      flaggedDuplicates: [],
      latencyMs: 0,
    };
  }

  const statePairs: Record<string, JsonObject> = {};
  const questions: Record<string, ClassifierBoolQuestion> = {};

  for (let k = 0; k < bounded.length; k += 1) {
    const pair = bounded[k]!;
    const slot = `p${k}`;
    statePairs[slot] = {
      a: {
        topic_key: sanitizeForState(pair.a.topic_key, 120),
        scope: pair.a.scope ?? "repo",
        kind: pair.a.kind,
        title: sanitizeForState(pair.a.title, 160),
        content: sanitizeForState(pair.a.content, 480),
      },
      b: {
        topic_key: sanitizeForState(pair.b.topic_key, 120),
        scope: pair.b.scope ?? "repo",
        kind: pair.b.kind,
        title: sanitizeForState(pair.b.title, 160),
        content: sanitizeForState(pair.b.content, 480),
      },
    };

    questions[`${slot}_contradicts`] = {
      type: "bool",
      instructions: `Do memory cards \`pairs.${slot}.a\` and \`pairs.${slot}.b\` state contradictory constraints, incompatible numeric limits/flags, or opposing operational rules for the same scope or workflow?`,
      criteria: {
        true: `\`pairs.${slot}.a\` and \`pairs.${slot}.b\` directly conflict (for example mutually exclusive flags, caps, or opposite prescriptions) so both cannot be followed together.`,
        false: `\`pairs.${slot}.a\` and \`pairs.${slot}.b\` are compatible, apply to different contexts/scopes, or are complementary rather than contradictory.`,
      },
    };

    questions[`${slot}_duplicates`] = {
      type: "bool",
      instructions: `Are memory cards \`pairs.${slot}.a\` and \`pairs.${slot}.b\` near-duplicates that express essentially the same rule, root cause, or dead-end without adding distinct constraints?`,
      criteria: {
        true: `\`pairs.${slot}.a\` and \`pairs.${slot}.b\` capture the same underlying guardrail and can safely be merged into one card.`,
        false: `\`pairs.${slot}.a\` and \`pairs.${slot}.b\` express distinct constraints, scopes, or failure modes (including when they contradict each other).`,
      },
    };
  }

  const outcome = await runClassifyFailOpen({
    classifier: params.classifier,
    model: params.model,
    context: { state: { pairs: statePairs }, questions },
    timeoutMs: params.timeoutMs ?? DEFAULT_CONFLICT_TIMEOUT_MS,
    parentSignal: params.parentSignal,
    temperature: params.temperature,
    sessionId: params.sessionId,
  });

  if (!outcome.ok || !outcome.result) {
    return {
      ok: false,
      skipped: false,
      timedOut: outcome.timedOut,
      aborted: outcome.aborted,
      results: [],
      flaggedContradictions: [],
      flaggedDuplicates: [],
      usage: outcome.result?.usage,
      errorMessage: outcome.errorMessage,
      latencyMs: outcome.latencyMs,
    };
  }

  const contradictionThreshold =
    params.contradictionThreshold ?? DEFAULT_CONFLICT_THRESHOLD;
  const duplicateThreshold =
    params.duplicateThreshold ?? DEFAULT_DUPLICATE_THRESHOLD;

  const results: ConflictPairResult[] = [];
  const flaggedContradictions: ConflictPairResult[] = [];
  const flaggedDuplicates: ConflictPairResult[] = [];

  for (let k = 0; k < bounded.length; k += 1) {
    const slot = `p${k}`;
    const contradictsRead = readStrictBoolProbability(
      outcome.result,
      `${slot}_contradicts`,
    );
    if (!contradictsRead.ok) {
      return {
        ok: false,
        skipped: false,
        timedOut: false,
        aborted: false,
        results: [],
        flaggedContradictions: [],
        flaggedDuplicates: [],
        usage: outcome.result.usage,
        errorMessage: contradictsRead.error,
        latencyMs: outcome.latencyMs,
      };
    }
    const duplicatesRead = readStrictBoolProbability(
      outcome.result,
      `${slot}_duplicates`,
    );
    if (!duplicatesRead.ok) {
      return {
        ok: false,
        skipped: false,
        timedOut: false,
        aborted: false,
        results: [],
        flaggedContradictions: [],
        flaggedDuplicates: [],
        usage: outcome.result.usage,
        errorMessage: duplicatesRead.error,
        latencyMs: outcome.latencyMs,
      };
    }
    const contradictsProbability = contradictsRead.value;
    const duplicatesProbability = duplicatesRead.value;
    const isContradiction = contradictsProbability >= contradictionThreshold;
    const isDuplicate = !isContradiction && duplicatesProbability >= duplicateThreshold;

    const item: ConflictPairResult = {
      slot,
      index: k,
      pair: bounded[k]!,
      contradictsProbability,
      duplicatesProbability,
      isContradiction,
      isDuplicate,
    };
    results.push(item);
    if (isContradiction) flaggedContradictions.push(item);
    if (isDuplicate) flaggedDuplicates.push(item);
  }

  return {
    ok: true,
    skipped: false,
    timedOut: false,
    aborted: false,
    results,
    flaggedContradictions,
    flaggedDuplicates,
    usage: outcome.result.usage,
    latencyMs: outcome.latencyMs,
  };
}

/**
 * Single-pass `bool` gate (`worth_staging`) for execution-verified
 * `session_before_compact` lessons (`FAIL -> edit -> PASS` or verified
 * non-zero `dead_end` deltas). Fails open (`worthStaging: false`) on timeout
 * or error.
 */
export async function classifyCompactionLesson(
  params: ClassifyCompactionLessonParams,
): Promise<ClassifyCompactionLessonResult> {
  const state: JsonObject = {
    evidence_type: params.lesson.evidenceType,
    proposed_topic_key: sanitizeForState(
      params.lesson.proposedTopicKey ?? "",
      120,
    ),
    summary: sanitizeForState(params.lesson.summary, 1200),
    failed_command: sanitizeForState(params.lesson.failedCommand ?? "", 400),
    exit_code: params.lesson.exitCode ?? null,
    error_excerpt: sanitizeForState(params.lesson.errorExcerpt ?? "", 1200),
    passed_command: sanitizeForState(params.lesson.passedCommand ?? "", 400),
    touched_files: sanitizePathList(params.lesson.touchedFiles, 16),
    edited_before_fail: Boolean(params.lesson.editedBeforeFail),
  };

  const isUserCorrection = params.lesson.evidenceType === "user_correction";
  const questions: Record<string, ClassifierBoolQuestion> = {
    worth_staging: isUserCorrection
      ? {
          type: "bool",
          instructions:
            "Does the explicit user correction or standing rule in `summary` (with `evidence_type` = \"user_correction\" and `touched_files`) express a reusable repository, tooling, or workflow guardrail worth staging into long-term memory?",
          criteria: {
            true: "The user explicitly instructs to avoid an anti-pattern or follow a reusable command, flag, convention, or environment constraint across future turns or sessions.",
            false:
              "The correction is a one-off typo fix, purely local phrasing tweak, transient conversational remark, or lacks a reusable rule.",
          },
        }
      : {
          type: "bool",
          instructions:
            "Does the execution-verified event in `summary` (supported by `evidence_type`, `failed_command`, `error_excerpt`, and `passed_command`) reveal a reusable, non-obvious repository or environment guardrail worth staging into long-term memory?",
          criteria: {
            true: "The failure/fix or dead-end uncovers a reusable non-discoverable constraint, subtle causal root cause, or environment pitfall that prevents future regressions.",
            false:
              "The failure was a trivial typo, transient flake, one-off syntax error, or already obvious from standard tooling output.",
          },
        },
  };

  const outcome = await runClassifyFailOpen({
    classifier: params.classifier,
    model: params.model,
    context: { state, questions },
    timeoutMs: params.timeoutMs ?? DEFAULT_COMPACTION_TIMEOUT_MS,
    parentSignal: params.parentSignal,
    temperature: params.temperature,
    sessionId: params.sessionId,
  });

  if (!outcome.ok || !outcome.result) {
    return {
      ok: false,
      timedOut: outcome.timedOut,
      aborted: outcome.aborted,
      probability: 0,
      worthStaging: false,
      usage: outcome.result?.usage,
      errorMessage: outcome.errorMessage,
      latencyMs: outcome.latencyMs,
    };
  }

  const stagingRead = readStrictBoolProbability(outcome.result, "worth_staging");
  if (!stagingRead.ok) {
    return {
      ok: false,
      timedOut: false,
      aborted: false,
      probability: 0,
      worthStaging: false,
      usage: outcome.result.usage,
      errorMessage: stagingRead.error,
      latencyMs: outcome.latencyMs,
    };
  }
  const probability = stagingRead.value;
  const threshold = params.threshold ?? DEFAULT_COMPACTION_THRESHOLD;

  return {
    ok: true,
    timedOut: false,
    aborted: false,
    probability,
    worthStaging: probability >= threshold,
    usage: outcome.result.usage,
    latencyMs: outcome.latencyMs,
  };
}

/**
 * Pre-calibrated 0-RPC Mondrian thresholds derived on `eval/golden-turns.json` (202 turns):
 * - `turn0`: alpha = 0.05 (0.9337 AUROC, 3.80% FWER, 66.7% recall, blocks 7/7 R3 distractors)
 * - `file_jit`: 0.8077 AUROC; admits unique-file anchor-grounded hits while filtering lookalikes
 * - `stderr_jit`: 0.8558 AUROC, 2.56% FWER, 66.7% recall
 */
export const DEFAULT_ZERO_RPC_THRESHOLDS: Readonly<Record<GoldenTurnRegime, number>> = {
  turn0: 0.398,
  file_jit: 0.55,
  stderr_jit: 0.704,
};

const ZERO_RPC_GENERIC_TOOLS: ReadonlySet<string> = new Set([
  "tsc",
  "eslint",
  "pytest",
  "vitest",
  "cargo",
  "cargo test",
  "node",
  "node --test",
  "npm",
  "pnpm",
  "rg",
  "git",
  "bash",
  "powershell",
]);

const ZERO_RPC_COSMETIC_REFACTOR_RE =
  /\b(rename (?:the )?local variable|add (?:a )?(?:concise )?jsdoc|without changing (?:any )?(?:runtime )?(?:behavior|calculation|logic)|sort (?:the )?exported .* alphabetically|for doc formatting only|fix spelling typo|reformat with prettier)\b/i;

const ZERO_RPC_FORMATTING_SYMBOL_RE =
  /\b(prettier|eslint|ruff|biome|jsdoc|typedoc|markdown|fmt|format|lint)\b/i;

const ZERO_RPC_ZERO_MATCH_SEARCH_RE =
  /\b(?:rg|ripgrep|grep)\b[\s\S]*?(?:\b0 matches\b|no matches)/i;

const ZERO_RPC_PRECOND_STOPWORDS: ReadonlySet<string> = new Set([
  "when",
  "while",
  "after",
  "before",
  "inside",
  "during",
  "editing",
  "updating",
  "modifying",
  "adding",
  "changing",
  "running",
  "executing",
  "using",
  "working",
  "with",
  "from",
  "into",
  "this",
  "repo",
  "repository",
  "file",
  "files",
  "module",
  "modules",
  "function",
  "component",
  "code",
  "test",
  "tests",
  "the",
  "and",
  "for",
  "avoid",
  "instead",
  "always",
  "never",
  "check",
  "verify",
  "ensure",
  "make",
  "handle",
  "support",
  "keep",
  "set",
  "use",
  "run",
  "fix",
  "call",
  "calling",
  "pass",
  "passing",
  "return",
  "returning",
  "read",
  "write",
  "create",
  "build",
  "must",
  "should",
  "that",
  "only",
  "each",
  "every",
  "over",
  "under",
]);

function splitCamelTokens(input: string): string {
  return input
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2");
}

function isWordCode(ch: number): boolean {
  return (ch >= 48 && ch <= 57) || (ch >= 97 && ch <= 122) || ch === 95;
}

function containsBoundedLower(haystack: string, needle: string): boolean {
  if (!needle) return false;
  let pos = 0;
  while ((pos = haystack.indexOf(needle, pos)) !== -1) {
    const beforeOk = pos === 0 || !isWordCode(haystack.charCodeAt(pos - 1));
    const afterIdx = pos + needle.length;
    const afterOk =
      afterIdx >= haystack.length || !isWordCode(haystack.charCodeAt(afterIdx));
    if (beforeOk && afterOk) return true;
    pos += 1;
  }
  return false;
}

function extractZeroRpcTokens(input: string): string[] {
  const expanded = `${input} ${splitCamelTokens(input)}`.toLowerCase();
  const matches = expanded.match(/[a-z0-9_-]{3,}/g);
  if (!matches) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  const pushTok = (tok: string): void => {
    if (tok.length < 3 || ZERO_RPC_PRECOND_STOPWORDS.has(tok) || seen.has(tok)) {
      return;
    }
    seen.add(tok);
    out.push(tok);
  };
  for (const tok of matches) {
    pushTok(tok);
    if (tok.includes("_") || tok.includes("-")) {
      for (const sub of tok.split(/[_-]+/)) {
        pushTok(sub);
      }
    }
  }
  return out;
}

/**
 * Deterministic 0-RPC scoring gate combining INV-6 contrastive `When`-clause
 * residual IDF coverage, saturated BM25F magnitude, top-1 dominance margin (NQC),
 * unique symbol hits, `already_in_context` novelty damping, and Tier-0.5 cosmetic /
 * zero-match-search filters.
 */
export function scoreZeroRpcCandidates<
  TCandidate extends ScorableCandidate = ScorableCandidate,
>(params: {
  prompt: string;
  context?: string;
  regime: GoldenTurnRegime;
  candidates: readonly TCandidate[];
  corpusNumCards: number;
  tokenDocFreq: ReadonlyMap<string, number>;
  symbolDocFreq: ReadonlyMap<string, number>;
  fileCitingCount?: number;
  threshold?: number;
}): {
  gateScore: number;
  gatePassed: boolean;
  threshold: number;
  scored: ScoredCandidate<TCandidate>[];
} {
  const threshold =
    typeof params.threshold === "number" && Number.isFinite(params.threshold)
      ? params.threshold
      : DEFAULT_ZERO_RPC_THRESHOLDS[params.regime];

  if (params.candidates.length === 0) {
    return { gateScore: 0, gatePassed: false, threshold, scored: [] };
  }

  const promptText = params.prompt ?? "";
  const contextText = params.context ?? "";
  const qText = contextText ? `${promptText}\n${contextText}` : promptText;
  const qLower = qText.toLowerCase();
  const qTokSet = new Set(extractZeroRpcTokens(qText));
  const isCosmetic =
    (params.regime === "turn0" || params.regime === "file_jit") &&
    ZERO_RPC_COSMETIC_REFACTOR_RE.test(promptText);
  const isZeroMatchSearch =
    params.regime === "stderr_jit" &&
    ZERO_RPC_ZERO_MATCH_SEARCH_RE.test(contextText || promptText);

  if (isZeroMatchSearch) {
    const zeroed = params.candidates.map((candidate, index) => ({
      slot: `c${index}`,
      index,
      candidate,
      probability: 0,
      passedThreshold: false,
    }));
    return { gateScore: 0, gatePassed: false, threshold, scored: zeroed };
  }

  const smoothedN = Math.max(params.corpusNumCards, 6);
  const idf = (tok: string): number =>
    Math.max(0.15, Math.log((smoothedN + 1) / ((params.tokenDocFreq.get(tok) ?? 0) + 0.5)));

  const computeCoverage = (toks: readonly string[]): { cov: number; matchedIdf: number } => {
    let matchedIdf = 0;
    let totalIdf = 0;
    for (const w of toks) {
      const wi = idf(w);
      totalIdf += wi;
      if (qTokSet.has(w)) {
        matchedIdf += wi;
      }
    }
    return { cov: totalIdf > 0 ? matchedIdf / totalIdf : 0, matchedIdf };
  };

  const bm25List = params.candidates.map((c) =>
    typeof c.bm25Score === "number" && Number.isFinite(c.bm25Score) && c.bm25Score > 0
      ? c.bm25Score
      : 0,
  );

  const scored: ScoredCandidate<TCandidate>[] = params.candidates.map((cand, index) => {
    const syms = cand.symbols ?? [];
    if (isCosmetic) {
      const matchesFormatTool = syms.some((s) => {
        const st = s.trim();
        return (
          st.length >= 3 &&
          ZERO_RPC_FORMATTING_SYMBOL_RE.test(st) &&
          containsBoundedLower(qLower, st.toLowerCase())
        );
      });
      if (!matchesFormatTool) {
        return {
          slot: `c${index}`,
          index,
          candidate: cand,
          probability: 0,
          passedThreshold: false,
        };
      }
    }

    const content = cand.content ?? "";
    const colonIdx = content.indexOf(":");
    const whenPart =
      colonIdx > 0 && colonIdx < 180 ? content.slice(0, colonIdx) : content.slice(0, 140);
    const insteadIdx = content.search(/(?:->|→)\s*instead\b/i);
    const avoidPart =
      colonIdx > 0
        ? content.slice(colonIdx + 1, insteadIdx > colonIdx ? insteadIdx : undefined)
        : "";
    const insteadPart = insteadIdx >= 0 ? content.slice(insteadIdx) : "";

    const pathAndSymExcl = new Set<string>();
    for (const ci of cand.citations ?? []) {
      for (const tok of extractZeroRpcTokens(ci.path)) pathAndSymExcl.add(tok);
    }
    for (const p of cand.citedPaths ?? []) {
      for (const tok of extractZeroRpcTokens(p)) pathAndSymExcl.add(tok);
    }
    for (const s of syms) {
      for (const tok of extractZeroRpcTokens(s)) pathAndSymExcl.add(tok);
    }

    const preToks = extractZeroRpcTokens(`${cand.title} ${whenPart}`).filter(
      (w) => !pathAndSymExcl.has(w),
    );
    const trigToks = extractZeroRpcTokens(`${cand.title} ${whenPart} ${avoidPart}`).filter(
      (w) => !pathAndSymExcl.has(w),
    );
    const preAndAvoidSet = new Set<string>([...preToks, ...trigToks, ...pathAndSymExcl]);
    const insteadOnlyToks = extractZeroRpcTokens(insteadPart).filter(
      (w) => !preAndAvoidSet.has(w),
    );

    const { cov: preCov } = computeCoverage(preToks);
    const { cov: trigCov, matchedIdf: trigMatchIdf } = computeCoverage(trigToks);
    const { cov: insteadCov } = computeCoverage(insteadOnlyToks);

    const specSyms = syms.filter((s) => {
      const trimmed = s.trim();
      return trimmed.length >= 3 && !ZERO_RPC_GENERIC_TOOLS.has(trimmed.toLowerCase());
    });
    let symHit = 0;
    let uniqueSymHit = 0;
    for (const s of specSyms) {
      const sl = s.trim().toLowerCase();
      if (containsBoundedLower(qLower, sl)) {
        symHit = 1;
        if ((params.symbolDocFreq.get(sl) ?? 0) <= 1) {
          uniqueSymHit = 1;
        }
      }
    }

    let missingFlagBonus = 0;
    if (params.regime === "stderr_jit") {
      const flags = [...new Set(insteadPart.match(/--[a-z0-9][a-z0-9_=-]{2,}/gi) ?? [])];
      if (
        flags.length > 0 &&
        flags.some((fl) => !containsBoundedLower(qLower, fl.toLowerCase())) &&
        (symHit === 1 || trigMatchIdf >= 1.5)
      ) {
        missingFlagBonus = 0.15;
      }
    }

    const uniqueFileBoost =
      params.regime === "file_jit" &&
      params.fileCitingCount === 1 &&
      (symHit === 1 || preCov >= 0.2 || trigCov >= 0.24)
        ? 0.15
        : 0;

    const bm25 = bm25List[index] ?? 0;
    const bm25Norm = bm25 / (bm25 + 4.0);
    let otherMaxBm25 = 0;
    for (let j = 0; j < bm25List.length; j += 1) {
      if (j !== index && bm25List[j]! > otherMaxBm25) {
        otherMaxBm25 = bm25List[j]!;
      }
    }
    const dom = bm25 > 0 ? Math.max(0, (bm25 - otherMaxBm25) / (bm25 + 1.0)) : 0;

    const effCov = Math.max(preCov, 0.85 * trigCov);
    let score =
      0.42 * effCov +
      0.22 * bm25Norm +
      0.2 * dom +
      0.16 * uniqueSymHit +
      missingFlagBonus +
      uniqueFileBoost;

    if (insteadOnlyToks.length >= 2 && insteadCov >= 0.45) {
      score *= Math.max(0.25, 1 - 0.85 * insteadCov);
    }
    if (
      effCov < 0.12 &&
      missingFlagBonus === 0 &&
      uniqueFileBoost === 0 &&
      !(params.regime === "file_jit" && uniqueSymHit === 1)
    ) {
      score *= 0.45;
    }
    if (params.regime === "file_jit" && specSyms.length > 0 && symHit === 0 && effCov < 0.25) {
      score *= 0.3;
    }
    if (params.regime === "stderr_jit" && uniqueSymHit === 0 && trigMatchIdf < 1.2) {
      score *= 0.3;
    }

    const probability = Math.max(0, Math.min(1, score));
    return {
      slot: `c${index}`,
      index,
      candidate: cand,
      probability,
      passedThreshold: probability >= threshold - 1e-12,
    };
  });

  scored.sort((a, b) => {
    if (b.probability !== a.probability) {
      return b.probability - a.probability;
    }
    return a.index - b.index;
  });

  const gateScore = scored[0]?.probability ?? 0;
  return {
    gateScore,
    gatePassed: gateScore >= threshold - 1e-12,
    threshold,
    scored,
  };
}
