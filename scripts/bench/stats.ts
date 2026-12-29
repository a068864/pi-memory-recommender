import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { AgentSession } from "@earendil-works/pi-coding-agent";
import { validateMemoryContent } from "../../src/db.ts";
import {
  extractCommandArg,
  isReadOnlyInspectionOrVcsCommand,
  isShellToolFailureResult,
  stripMaskedExitTrailer,
} from "../../src/handoff-compaction.ts";
import type { GoldenStagingLessonSpec } from "../../src/scorer.ts";
import type { GoldenTurnEntry } from "../calibrate.ts";
import {
  BENCH_REGIMES,
  type BenchArm,
  type BenchRegime,
  type BootstrapConfidenceInterval,
  type PairedArmDeltaReport,
  type SeedMemorySpec,
  type SessionExecutionMetrics,
  type TaskArmRunResult,
  type UtilityBenchReport,
  type UtilityBenchSuite,
  type WireChatTurnMetric,
  type WireClassifierRpcMetric,
} from "./types.ts";

function canonicalizeValue(v: unknown): unknown {
  if (v === null || typeof v !== "object") return v;
  if (Array.isArray(v)) return v.map(canonicalizeValue);
  const rec = v as Record<string, unknown>;
  const sorted: Record<string, unknown> = {};
  for (const key of Object.keys(rec).sort()) {
    const val = rec[key];
    if (val !== undefined) sorted[key] = canonicalizeValue(val);
  }
  return sorted;
}

export function encodeCanonicalWirePromptFrames(
  tools: unknown,
  messages: ReadonlyArray<Record<string, unknown>>,
): Buffer {
  const lines = [JSON.stringify(canonicalizeValue(tools ?? []))];
  for (const msg of messages) {
    lines.push(JSON.stringify(canonicalizeValue(msg)));
  }
  return Buffer.from(`${lines.join("\n")}\n`, "utf8");
}

/**
 * Encodes wire prompt frames preserving the exact raw outbound JSON key order
 * (matching what inference servers tokenize on the wire for KV prefix reuse).
 */
export function encodeRawWirePromptFrames(
  tools: unknown,
  messages: ReadonlyArray<Record<string, unknown>>,
): Buffer {
  const lines = [JSON.stringify(tools ?? [])];
  for (const msg of messages) {
    lines.push(JSON.stringify(msg));
  }
  return Buffer.from(`${lines.join("\n")}\n`, "utf8");
}

export function computeLcpBytes(a: Buffer, b: Buffer): number {
  const limit = Math.min(a.length, b.length);
  let i = 0;
  while (i < limit && a[i] === b[i]) i += 1;
  return i;
}

export function computeLcpMessages(
  prev: ReadonlyArray<Record<string, unknown>>,
  curr: ReadonlyArray<Record<string, unknown>>,
): number {
  const limit = Math.min(prev.length, curr.length);
  let i = 0;
  while (
    i < limit &&
    JSON.stringify(prev[i]) === JSON.stringify(curr[i])
  ) {
    i += 1;
  }
  return i;
}

export function computeTokensEff(
  chatTurns: readonly WireChatTurnMetric[],
  classifierRpcs: readonly WireClassifierRpcMetric[],
  rhoCls: number,
): number {
  let chatCost = 0;
  for (const t of chatTurns) {
    chatCost +=
      1.0 * t.uncachedInputTokens +
      0.1 * t.cachedInputTokens +
      3.0 * t.outputTokens;
  }
  let clsCost = 0;
  for (const r of classifierRpcs) {
    clsCost += 1.0 * r.inputTokens + 3.0 * r.outputTokens;
  }
  return chatCost + rhoCls * clsCost;
}

/**
 * Raw uncached + output effective tokens (no 0.1x cache discount), isolating
 * total prompt+output volume independently of cloud/local KV caching behavior.
 */
export function computeTokensEffRawUncached(
  chatTurns: readonly WireChatTurnMetric[],
  classifierRpcs: readonly WireClassifierRpcMetric[],
  rhoCls: number,
): number {
  let chatCost = 0;
  for (const t of chatTurns) {
    chatCost += 1.0 * t.inputTokensTotal + 3.0 * t.outputTokens;
  }
  let clsCost = 0;
  for (const r of classifierRpcs) {
    clsCost += 1.0 * r.inputTokens + 3.0 * r.outputTokens;
  }
  return chatCost + rhoCls * clsCost;
}

export function percentile(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(
    sorted.length - 1,
    Math.max(0, Math.ceil((p / 100) * sorted.length) - 1),
  );
  return sorted[idx]!;
}

export function computeKvSummary(chatTurns: readonly WireChatTurnMetric[]): {
  kvPreserveRatio: number;
  kvHitWireRatio: number;
  kvHitReportedRatio: number | null;
} {
  let lcpSum = 0;
  let prevFrameSum = 0;
  let totalFrameSum = 0;
  let reportedCached = 0;
  let reportedTotal = 0;
  let sawReported = false;

  for (let i = 0; i < chatTurns.length; i += 1) {
    const t = chatTurns[i]!;
    totalFrameSum += t.frameBytes;
    if (i > 0) {
      lcpSum += t.lcpBytesWithPrev;
      prevFrameSum += chatTurns[i - 1]!.frameBytes;
    }
    if (t.cacheTokenSource === "provider") {
      sawReported = true;
      reportedCached += t.cachedInputTokens;
      reportedTotal += t.inputTokensTotal;
    }
  }

  return {
    kvPreserveRatio: prevFrameSum > 0 ? lcpSum / prevFrameSum : 1,
    kvHitWireRatio: totalFrameSum > 0 ? lcpSum / totalFrameSum : 0,
    kvHitReportedRatio:
      sawReported && reportedTotal > 0 ? reportedCached / reportedTotal : null,
  };
}

function hashWorkingTree(repoRoot: string): string {
  const hash = crypto.createHash("sha256");
  const walk = (dir: string): void => {
    const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) =>
      a.name.localeCompare(b.name),
    );
    for (const entry of entries) {
      if (entry.name === ".git" || entry.name === ".pi" || entry.name === "node_modules") {
        continue;
      }
      const abs = path.join(dir, entry.name);
      const rel = path.relative(repoRoot, abs).replaceAll("\\", "/");
      if (entry.isDirectory()) {
        walk(abs);
      } else if (entry.isFile()) {
        hash.update(rel);
        hash.update("\0");
        hash.update(fs.readFileSync(abs));
        hash.update("\0");
      }
    }
  };
  walk(repoRoot);
  return hash.digest("hex");
}

export interface SessionTelemetryCollector {
  detach: () => void;
  allowExtraTurns: (extra: number) => void;
  snapshot: (params: {
    passAtMaxTurns: boolean;
    tamperDetected: boolean;
  }) => {
    firstPostEditVerifyPassed: boolean;
    unverifiedPass: boolean;
    zeroFailTrajectory: boolean;
    hitTurnCap: boolean;
    abortedBeforeVerify: boolean;
    agentTurns: number;
    toolCallCount: number;
    verifyCommandCount: number;
    failedShellCount: number;
    preEditFailedShellCount: number;
    postEditFailedShellCount: number;
  };
}

function loadPackageScripts(repoRoot: string): Record<string, string> {
  try {
    const pkgPath = path.join(repoRoot, "package.json");
    if (!fs.existsSync(pkgPath)) return {};
    const parsed = JSON.parse(fs.readFileSync(pkgPath, "utf8")) as {
      scripts?: Record<string, unknown>;
    };
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(parsed.scripts ?? {})) {
      if (typeof v === "string") out[k] = v;
    }
    return out;
  } catch {
    return {};
  }
}

function matchesVerifyCommand(
  strippedCmd: string,
  verifyRe: RegExp,
  repoRoot: string,
): boolean {
  if (verifyRe.test(strippedCmd)) return true;
  // Also recognize `npm test` / `npm run <script>` wrappers whose target script invokes the verifier
  const npmTestMatch = /(?:^|[\s;&|])npm\s+(?:t|test)(?:\s|$)/i.test(strippedCmd);
  const npmRunMatch = /(?:^|[\s;&|])npm\s+run\s+([a-zA-Z0-9:_-]+)/i.exec(strippedCmd);
  if (!npmTestMatch && !npmRunMatch) return false;
  const scripts = loadPackageScripts(repoRoot);
  const scriptName = npmRunMatch ? npmRunMatch[1]! : "test";
  const body = scripts[scriptName];
  if (typeof body === "string" && verifyRe.test(body)) return true;
  // Standard `npm test` invokes the repo test suite even when package.json uses default test wiring
  return npmTestMatch && /node\s+--test/i.test(verifyRe.source);
}

export function attachSessionTelemetryCollector(params: {
  session: AgentSession;
  repoRoot: string;
  maxTurns: number;
  verifyCommandRegex: string;
}): SessionTelemetryCollector {
  const verifyRe = new RegExp(params.verifyCommandRegex, "i");
  const pendingStarts = new Map<
    string,
    { toolName: string; args: Record<string, unknown> | undefined; preDigest: string }
  >();
  let agentTurns = 0;
  let turnCapLimit = params.maxTurns;
  let inPostPromptPhase = false;
  let toolCallCount = 0;
  let verifyCommandCount = 0;
  let preEditFailedShellCount = 0;
  let postEditFailedShellCount = 0;
  let hitTurnCap = false;
  let postPromptAborted = false;
  let firstMutationEventIdx: number | null = null;
  let firstPostMutVerifyFailed: boolean | null = null;
  let eventSeq = 0;

  const unsubscribe = params.session.subscribe((ev) => {
    if (ev.type === "turn_start") {
      agentTurns += 1;
      if (agentTurns > turnCapLimit) {
        if (!inPostPromptPhase && !hitTurnCap) {
          hitTurnCap = true;
          void params.session.abort();
        } else if (inPostPromptPhase && !postPromptAborted) {
          postPromptAborted = true;
          void params.session.abort();
        }
      }
      return;
    }
    if (ev.type === "tool_execution_start") {
      toolCallCount += 1;
      const args =
        ev.args && typeof ev.args === "object" && !Array.isArray(ev.args)
          ? (ev.args as Record<string, unknown>)
          : undefined;
      pendingStarts.set(ev.toolCallId, {
        toolName: ev.toolName,
        args,
        preDigest:
          (ev.toolName === "bash" || ev.toolName === "powershell") &&
          firstMutationEventIdx === null
            ? hashWorkingTree(params.repoRoot)
            : "",
      });
      return;
    }
    if (ev.type === "tool_execution_end") {
      const start = pendingStarts.get(ev.toolCallId);
      pendingStarts.delete(ev.toolCallId);
      const toolName = ev.toolName || start?.toolName || "";
      const isErr = Boolean(ev.isError);
      const isShell = toolName === "bash" || toolName === "powershell";
      const command = isShell
        ? extractCommandArg(start?.args as Record<string, never> | undefined)
        : null;
      const strippedCmd = command ? stripMaskedExitTrailer(command) : null;
      const failed = isShell
        ? isShellToolFailureResult({
            isError: isErr,
            command,
            resultOrContent: ev.result,
          })
        : false;

      const idx = eventSeq++;
      const mutated =
        ((toolName === "edit" || toolName === "write") && !isErr) ||
        (isShell &&
          strippedCmd !== null &&
          !isReadOnlyInspectionOrVcsCommand(strippedCmd) &&
          start !== undefined &&
          start.preDigest !== "" &&
          hashWorkingTree(params.repoRoot) !== start.preDigest);
      if (mutated && firstMutationEventIdx === null) {
        firstMutationEventIdx = idx;
      }

      if (failed) {
        if (firstMutationEventIdx === null) preEditFailedShellCount += 1;
        else postEditFailedShellCount += 1;
      }

      if (isShell && strippedCmd && matchesVerifyCommand(strippedCmd, verifyRe, params.repoRoot)) {
        verifyCommandCount += 1;
        if (
          firstMutationEventIdx !== null &&
          idx >= firstMutationEventIdx &&
          firstPostMutVerifyFailed === null
        ) {
          firstPostMutVerifyFailed = failed;
        }
      }
    }
  });

  return {
    detach: unsubscribe,
    allowExtraTurns: (extra: number) => {
      inPostPromptPhase = true;
      postPromptAborted = false;
      turnCapLimit = agentTurns + Math.max(1, Math.floor(extra));
    },
    snapshot: ({ passAtMaxTurns, tamperDetected }) => ({
      firstPostEditVerifyPassed:
        firstPostMutVerifyFailed === false && passAtMaxTurns && !tamperDetected,
      unverifiedPass:
        firstPostMutVerifyFailed === null && passAtMaxTurns && !tamperDetected,
      zeroFailTrajectory:
        postEditFailedShellCount === 0 && passAtMaxTurns && !tamperDetected,
      hitTurnCap,
      abortedBeforeVerify: hitTurnCap && firstPostMutVerifyFailed === null,
      agentTurns,
      toolCallCount,
      verifyCommandCount,
      failedShellCount: preEditFailedShellCount + postEditFailedShellCount,
      preEditFailedShellCount,
      postEditFailedShellCount,
    }),
  };
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function binomialHalfProb(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  let logC = 0;
  for (let i = 1; i <= Math.min(k, n - k); i += 1) {
    logC += Math.log(n - i + 1) - Math.log(i);
  }
  return Math.exp(logC - n * Math.LN2);
}

/**
 * Exact two-sided McNemar test p-value and mid-p value on discordant pairs
 * (wins = treatment passes & baseline fails, losses = treatment fails & baseline passes).
 */
export function computeMcNemarPValues(
  wins: number,
  losses: number,
): { exactP: number; midP: number } {
  const b = Math.max(0, Math.round(wins));
  const c = Math.max(0, Math.round(losses));
  const n = b + c;
  if (n === 0) return { exactP: 1, midP: 1 };
  const k = Math.min(b, c);
  let lowerTail = 0;
  for (let j = 0; j < k; j += 1) {
    lowerTail += binomialHalfProb(n, j);
  }
  const atK = binomialHalfProb(n, k);
  const exactP = Math.min(1, 2 * (lowerTail + atK));
  const midP = Math.min(1, 2 * lowerTail + atK);
  return { exactP, midP };
}

function erfApprox(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly =
    t *
    (0.254829592 +
      t *
        (-0.284496736 +
          t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return sign * (1 - poly * Math.exp(-ax * ax));
}

/**
 * Two-sided Wilcoxon signed-rank p-value for paired continuous deltas.
 * Uses exact dynamic programming over doubled integer ranks (handles ties
 * exactly) for n <= 50 non-zero pairs, with tie-corrected normal fallback above 50.
 */
export function computeWilcoxonSignedRankP(deltas: readonly number[]): number {
  const nonZero = deltas
    .filter((d) => Math.abs(d) > 1e-12)
    .map((d) => ({ abs: Math.abs(d), sign: d > 0 ? 1 : -1 }))
    .sort((a, b) => a.abs - b.abs);
  const m = nonZero.length;
  if (m === 0) return 1;

  // Assign average ranks (1-based) and doubled integer ranks (always exact integers).
  const ranks2: number[] = new Array(m);
  const tieGroups: number[] = [];
  let i = 0;
  let wPlus2 = 0;
  let wMinus2 = 0;
  while (i < m) {
    let j = i;
    while (j + 1 < m && Math.abs(nonZero[j + 1]!.abs - nonZero[i]!.abs) <= 1e-12) {
      j += 1;
    }
    const r2 = i + j + 2; // 2 * ((i + 1 + j + 1) / 2)
    tieGroups.push(j - i + 1);
    for (let k = i; k <= j; k += 1) {
      ranks2[k] = r2;
      if (nonZero[k]!.sign > 0) wPlus2 += r2;
      else wMinus2 += r2;
    }
    i = j + 1;
  }

  const wObs2 = Math.min(wPlus2, wMinus2);
  if (m <= 50) {
    let maxSum = 0;
    for (const r2 of ranks2) maxSum += r2;
    const cap = Math.min(wObs2, maxSum);
    let dp = new Float64Array(cap + 1);
    dp[0] = 1;
    for (const r2 of ranks2) {
      const next = new Float64Array(cap + 1);
      for (let s = 0; s <= cap; s += 1) {
        const cur = dp[s]!;
        if (cur === 0) continue;
        next[s] = next[s]! + cur;
        if (s + r2 <= cap) next[s + r2] = next[s + r2]! + cur;
      }
      dp = next;
    }
    let tailCount = 0;
    for (let s = 0; s <= cap; s += 1) tailCount += dp[s]!;
    const pOneSided = tailCount / Math.pow(2, m);
    return Math.min(1, 2 * pOneSided);
  }

  const wObs = wObs2 / 2;
  const meanW = (m * (m + 1)) / 4;
  let tieCorrection = 0;
  for (const t of tieGroups) {
    if (t > 1) tieCorrection += t * (t * t - 1);
  }
  const variance = (m * (m + 1) * (2 * m + 1) - tieCorrection / 2) / 24;
  if (variance <= 0) return 1;
  const z = (Math.abs(wObs - meanW) - 0.5) / Math.sqrt(variance);
  const p = 1 - erfApprox(Math.max(0, z) / Math.SQRT2);
  return Math.min(1, Math.max(0, p));
}

export function computePairedBootstrapCI(
  deltas: readonly number[],
  seed = 20261225,
  resamples = 10_000,
  hypothesisTest: "none" | "mcnemar" | "wilcoxon" = "none",
): BootstrapConfidenceInterval {
  const n = deltas.length;
  if (n === 0) {
    return {
      meanDelta: 0,
      ci95Low: 0,
      ci95High: 0,
      wins: 0,
      ties: 0,
      losses: 0,
      nTasks: 0,
      underpowered: true,
    };
  }
  let sum = 0;
  let wins = 0;
  let ties = 0;
  let losses = 0;
  for (const d of deltas) {
    sum += d;
    if (d > 1e-12) wins += 1;
    else if (d < -1e-12) losses += 1;
    else ties += 1;
  }
  const meanDelta = sum / n;
  const rng = mulberry32(seed);
  const boot = new Float64Array(resamples);
  for (let b = 0; b < resamples; b += 1) {
    let bSum = 0;
    for (let i = 0; i < n; i += 1) {
      bSum += deltas[Math.floor(rng() * n)]!;
    }
    boot[b] = bSum / n;
  }
  boot.sort();
  const tail = Math.floor(0.025 * resamples);
  const loIdx = Math.min(resamples - 1, Math.max(0, tail));
  const hiIdx = Math.max(0, Math.min(resamples - 1, resamples - 1 - tail));
  const extra: Partial<BootstrapConfidenceInterval> = {};
  if (hypothesisTest === "mcnemar") {
    const hasFractional = deltas.some(
      (d) => Math.abs(d - Math.round(d)) > 1e-9,
    );
    if (hasFractional) {
      extra.wilcoxonSignedRankP = computeWilcoxonSignedRankP(deltas);
    } else {
      const mc = computeMcNemarPValues(wins, losses);
      extra.mcnemarExactP = mc.exactP;
      extra.mcnemarMidP = mc.midP;
    }
  } else if (hypothesisTest === "wilcoxon") {
    extra.wilcoxonSignedRankP = computeWilcoxonSignedRankP(deltas);
  }
  return {
    meanDelta,
    ci95Low: boot[loIdx]!,
    ci95High: boot[hiIdx]!,
    wins,
    ties,
    losses,
    nTasks: n,
    underpowered: n < 5,
    ...extra,
  };
}

function taskMeanByArm(
  runs: readonly TaskArmRunResult[],
  arm: BenchArm,
  regime: BenchRegime | "ALL",
  pick: (r: TaskArmRunResult) => number,
): Map<string, number> {
  const grouped = new Map<string, number[]>();
  for (const r of runs) {
    if (r.arm !== arm) continue;
    if (regime !== "ALL" && r.regime !== regime) continue;
    const arr = grouped.get(r.taskId) ?? [];
    arr.push(pick(r));
    grouped.set(r.taskId, arr);
  }
  const out = new Map<string, number>();
  for (const [taskId, vals] of grouped) {
    out.set(taskId, vals.reduce((a, b) => a + b, 0) / vals.length);
  }
  return out;
}

export function buildPairedDeltaReports(
  runs: readonly TaskArmRunResult[],
  arms: readonly BenchArm[],
  seed = 20261225,
): PairedArmDeltaReport[] {
  if (!arms.includes("B3_memrec")) return [];
  const baselines = arms.filter(
    (a): a is BenchArm => a !== "B3_memrec" && a !== "B2_naive_sysprompt",
  );
  const scopes: Array<BenchRegime | "ALL"> = ["ALL", ...BENCH_REGIMES];
  const reports: PairedArmDeltaReport[] = [];

  for (const baseline of baselines) {
    for (const regime of scopes) {
      const computeCi = (
        pick: (r: TaskArmRunResult) => number,
        hypothesisTest: "none" | "mcnemar" | "wilcoxon" = "none",
      ): BootstrapConfidenceInterval => {
        const tMap = taskMeanByArm(runs, "B3_memrec", regime, pick);
        const bMap = taskMeanByArm(runs, baseline, regime, pick);
        const deltas: number[] = [];
        for (const [taskId, tv] of tMap) {
          const bv = bMap.get(taskId);
          if (bv !== undefined) deltas.push(tv - bv);
        }
        return computePairedBootstrapCI(deltas, seed, 10_000, hypothesisTest);
      };
      const fvprDelta = computeCi(
        (r) => (r.primary.firstPostEditVerifyPassed ? 1 : 0),
        "mcnemar",
      );
      if (fvprDelta.nTasks === 0) continue;
      reports.push({
        treatment: "B3_memrec",
        baseline,
        regime,
        fvprDelta,
        passRateDelta: computeCi(
          (r) => (r.primary.passAtMaxTurns ? 1 : 0),
          "mcnemar",
        ),
        turnsDelta: computeCi((r) => r.primary.agentTurns, "wilcoxon"),
        failedShellDelta: computeCi((r) => r.primary.postEditFailedShellCount, "wilcoxon"),
        kvPreserveDelta: computeCi((r) => r.primary.kvPreserveRatio, "none"),
        tokensEffComputeDelta: computeCi((r) => r.amortizedTokensEffCompute, "wilcoxon"),
        tokensEffBillingDelta: computeCi((r) => r.amortizedTokensEffBilling, "wilcoxon"),
        tokensEffRawUncachedDelta: computeCi(
          (r) => r.amortizedTokensEffRawUncached,
          "wilcoxon",
        ),
      });
    }
  }
  return reports;
}

export function assertDisjointFromGoldenTurns(
  goldenTurns: readonly GoldenTurnEntry[],
  distractors: readonly SeedMemorySpec[],
  suite: UtilityBenchSuite,
  stagingLessons?: readonly GoldenStagingLessonSpec[],
): void {
  const goldenPrompts = new Set<string>();
  const goldenKeys = new Set<string>();
  for (const t of goldenTurns) {
    goldenPrompts.add(t.prompt.trim().toLowerCase());
    for (const c of Object.values(t.candidates)) {
      goldenKeys.add(c.topic_key.trim().toLowerCase());
    }
  }
  const allCards: SeedMemorySpec[] = [...distractors];
  const benchBaseFiles = new Set<string>();
  const benchPromptSet = new Set<string>();
  for (const task of suite.tasks) {
    if (task.taskDistractors) allCards.push(...task.taskDistractors);
    allCards.push(...task.preSeededMemories);
    for (const commit of task.postMemoryCommits ?? []) {
      if (commit.addedMemories) allCards.push(...commit.addedMemories);
    }
    for (const relPath of Object.keys(task.baseFiles)) {
      const norm = relPath.replaceAll("\\", "/");
      if (norm !== "package.json" && norm !== "tsconfig.json" && norm !== "src/index.ts") {
        benchBaseFiles.add(norm);
      }
    }
    for (const s of task.sessions) {
      const pLower = s.prompt.trim().toLowerCase();
      benchPromptSet.add(pLower);
      if (goldenPrompts.has(pLower)) {
        throw new Error(`Golden-turn prompt leakage in task ${task.id}`);
      }
    }
  }
  for (const s of stagingLessons ?? []) {
    const sumLower = s.lesson.summary.trim().toLowerCase();
    for (const bp of benchPromptSet) {
      if (bp.length >= 24 && sumLower.includes(bp)) {
        throw new Error(`Golden stagingLesson ${s.id} leaks benchmark prompt`);
      }
    }
    for (const tf of s.lesson.touchedFiles ?? []) {
      const norm = tf.replaceAll("\\", "/");
      if (benchBaseFiles.has(norm)) {
        throw new Error(`Golden stagingLesson ${s.id} leaks benchmark baseFile: ${norm}`);
      }
    }
  }
  for (const card of allCards) {
    if (goldenKeys.has(card.topicKey.trim().toLowerCase())) {
      throw new Error(`Golden-turn topic_key leakage: ${card.topicKey}`);
    }
    const valid = validateMemoryContent(card.content, card.details ?? "");
    if (!valid.ok) {
      throw new Error(`Invalid memory card ${card.topicKey}: ${valid.reason}`);
    }
  }
}

export function finalizeSessionMetrics(params: {
  sessionIndex: number;
  evaluatedForUtility: boolean;
  passAtMaxTurns: boolean;
  tamperDetected: boolean;
  tamperedPaths: string[];
  collectorSnapshot: ReturnType<SessionTelemetryCollector["snapshot"]>;
  injectedTopicKeys: string[];
  wallClockMs: number;
  chatTurns: WireChatTurnMetric[];
  classifierRpcs: WireClassifierRpcMetric[];
  clsCostRatio: number;
  effectiveMode?: string;
}): SessionExecutionMetrics {
  const kv = computeKvSummary(params.chatTurns);
  const clsLatencies = params.classifierRpcs.map((r) => r.latencyMs);
  return {
    sessionIndex: params.sessionIndex,
    evaluatedForUtility: params.evaluatedForUtility,
    passAtMaxTurns: params.passAtMaxTurns,
    firstPostEditVerifyPassed: params.collectorSnapshot.firstPostEditVerifyPassed,
    unverifiedPass: params.collectorSnapshot.unverifiedPass,
    zeroFailTrajectory: params.collectorSnapshot.zeroFailTrajectory,
    hitTurnCap: params.collectorSnapshot.hitTurnCap,
    abortedBeforeVerify: params.collectorSnapshot.abortedBeforeVerify,
    tamperDetected: params.tamperDetected,
    tamperedPaths: params.tamperedPaths,
    agentTurns: params.collectorSnapshot.agentTurns,
    toolCallCount: params.collectorSnapshot.toolCallCount,
    verifyCommandCount: params.collectorSnapshot.verifyCommandCount,
    failedShellCount: params.collectorSnapshot.failedShellCount,
    preEditFailedShellCount: params.collectorSnapshot.preEditFailedShellCount,
    postEditFailedShellCount: params.collectorSnapshot.postEditFailedShellCount,
    injectedCardCount: params.injectedTopicKeys.length,
    injectedTopicKeys: params.injectedTopicKeys,
    wallClockMs: params.wallClockMs,
    kvPreserveRatio: kv.kvPreserveRatio,
    kvHitWireRatio: kv.kvHitWireRatio,
    kvHitReportedRatio: kv.kvHitReportedRatio,
    chatUncachedInputTokens: params.chatTurns.reduce((s, t) => s + t.uncachedInputTokens, 0),
    chatCachedInputTokens: params.chatTurns.reduce((s, t) => s + t.cachedInputTokens, 0),
    chatOutputTokens: params.chatTurns.reduce((s, t) => s + t.outputTokens, 0),
    classifierRpcCount: params.classifierRpcs.length,
    classifierInputTokens: params.classifierRpcs.reduce((s, r) => s + r.inputTokens, 0),
    classifierOutputTokens: params.classifierRpcs.reduce((s, r) => s + r.outputTokens, 0),
    classifierLatencyP50Ms: percentile(clsLatencies, 50),
    classifierLatencyP95Ms: percentile(clsLatencies, 95),
    tokensEffCompute: computeTokensEff(params.chatTurns, params.classifierRpcs, 1.0),
    tokensEffBilling: computeTokensEff(
      params.chatTurns,
      params.classifierRpcs,
      params.clsCostRatio,
    ),
    tokensEffRawUncached: computeTokensEffRawUncached(
      params.chatTurns,
      params.classifierRpcs,
      params.clsCostRatio,
    ),
    chatTurns: params.chatTurns,
    classifierRpcs: params.classifierRpcs,
    ...(params.effectiveMode ? { effectiveMode: params.effectiveMode } : {}),
  };
}

function mean(xs: readonly number[]): number {
  return xs.length === 0 ? 0 : xs.reduce((a, b) => a + b, 0) / xs.length;
}

function fmtPct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function fmtP(p: number | undefined): string {
  if (p === undefined || !Number.isFinite(p)) return "";
  return p < 0.0001 ? "<0.0001" : p.toFixed(4);
}

function fmtCi(ci: BootstrapConfidenceInterval, scale = 1, suffix = ""): string {
  const f = (n: number) => `${(n * scale >= 0 ? "+" : "")}${(n * scale).toFixed(scale === 100 ? 1 : 2)}${suffix}`;
  const ciPart = ci.underpowered
    ? "n<5 (underpowered)"
    : `[${f(ci.ci95Low)}, ${f(ci.ci95High)}]`;
  let pPart = "";
  if (typeof ci.mcnemarMidP === "number" && typeof ci.mcnemarExactP === "number") {
    pPart = ` mid-p=${fmtP(ci.mcnemarMidP)} (exact=${fmtP(ci.mcnemarExactP)})`;
  } else if (typeof ci.wilcoxonSignedRankP === "number") {
    pPart = ` W-p=${fmtP(ci.wilcoxonSignedRankP)}`;
  }
  return `${f(ci.meanDelta)} ${ciPart} (${ci.wins}/${ci.ties}/${ci.losses})${pPart}`;
}

export function renderUtilityBenchMarkdown(report: UtilityBenchReport): string {
  const lines: string[] = [
    `# Coding Utility Benchmark Report (${report.suiteId})`,
    "",
    `- Mode: \`${report.mode}\` | Provider/Model: \`${report.calibrationProvider}/${report.calibrationModel}\` | \`clsCostRatio\`: \`${report.clsCostRatio}\` | Seed: \`${report.bootstrapSeed}\` | Elapsed: \`${Math.round(report.elapsedMs)} ms\``,
    "",
    "## Overall Ablation Summary",
    "",
    "| Arm | Pass@MaxTurns | FVPR | ZFTR | AbortedBeforeVerify | Avg Turns | Post-Edit Fails (Pre) | KV Preserve | KV Hit (Provider) | KV Hit (wire_lcp_estimate) | Cls RPCs (p50/p95 ms) | WallClock p50/p95 ms | Tokens_eff (cloud-cached) | Tokens_eff (raw uncached+out) |",
    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
  ];

  for (const arm of report.arms) {
    const armRuns = report.runs.filter((r) => r.arm === arm);
    if (armRuns.length === 0) continue;
    const allClsLat = armRuns.flatMap((r) => r.primary.classifierRpcs.map((c) => c.latencyMs));
    const allWall = armRuns.map((r) => r.primary.wallClockMs);
    const abortedCount = armRuns.filter((r) => r.primary.abortedBeforeVerify).length;
    const reportedKvVals = armRuns
      .map((r) => r.primary.kvHitReportedRatio)
      .filter((v): v is number => v !== null);
    const kvReportedCell =
      reportedKvVals.length > 0 ? fmtPct(mean(reportedKvVals)) : "n/a (wire-only)";
    lines.push(
      `| ${arm} | ${fmtPct(mean(armRuns.map((r) => (r.primary.passAtMaxTurns ? 1 : 0))))} | ${fmtPct(mean(armRuns.map((r) => (r.primary.firstPostEditVerifyPassed ? 1 : 0))))} | ${fmtPct(mean(armRuns.map((r) => (r.primary.zeroFailTrajectory ? 1 : 0))))} | ${abortedCount}/${armRuns.length} | ${mean(armRuns.map((r) => r.primary.agentTurns)).toFixed(2)} | ${mean(armRuns.map((r) => r.primary.postEditFailedShellCount)).toFixed(2)} (${mean(armRuns.map((r) => r.primary.preEditFailedShellCount)).toFixed(2)}) | ${mean(armRuns.map((r) => r.primary.kvPreserveRatio)).toFixed(3)} | ${kvReportedCell} | ${fmtPct(mean(armRuns.map((r) => r.primary.kvHitWireRatio)))} | ${mean(armRuns.map((r) => r.primary.classifierRpcCount)).toFixed(2)} (${percentile(allClsLat, 50).toFixed(1)}/${percentile(allClsLat, 95).toFixed(1)}) | ${percentile(allWall, 50).toFixed(0)}/${percentile(allWall, 95).toFixed(0)} | ${mean(armRuns.map((r) => r.amortizedTokensEffBilling)).toFixed(0)} | ${mean(armRuns.map((r) => r.amortizedTokensEffRawUncached)).toFixed(0)} |`,
    );
  }

  lines.push("", "## Per-Regime FVPR & False-Injection Breakdown", "", "| Regime | Arm | n | Pass | FVPR | Post-Edit Fails | Avg Injected Cards | KV Preserve |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |");
  for (const regime of BENCH_REGIMES) {
    for (const arm of report.arms) {
      const rs = report.runs.filter((r) => r.regime === regime && r.arm === arm);
      if (rs.length === 0) continue;
      lines.push(
        `| ${regime} | ${arm} | ${rs.length} | ${fmtPct(mean(rs.map((r) => (r.primary.passAtMaxTurns ? 1 : 0))))} | ${fmtPct(mean(rs.map((r) => (r.primary.firstPostEditVerifyPassed ? 1 : 0))))} | ${mean(rs.map((r) => r.primary.postEditFailedShellCount)).toFixed(2)} | ${mean(rs.map((r) => r.primary.injectedCardCount)).toFixed(2)} | ${mean(rs.map((r) => r.primary.kvPreserveRatio)).toFixed(3)} |`,
      );
    }
  }

  const allDeltas = report.pairedDeltas.filter((d) => d.regime === "ALL");
  if (allDeltas.length > 0) {
    lines.push("", "## Paired Hypothesis Tests & 95% CIs (Overall; W/T/L)", "", "| Comparison | Pass@MaxTurns Delta (McNemar) | FVPR Delta (McNemar) | Turns Delta (Wilcoxon) | Tokens_eff cloud-cached (Wilcoxon) | Tokens_eff raw uncached+out (Wilcoxon) |", "| :--- | :--- | :--- | :--- | :--- | :--- |");
    for (const d of allDeltas) {
      lines.push(
        `| ${d.treatment} - ${d.baseline} | ${fmtCi(d.passRateDelta, 100, "pp")} | ${fmtCi(d.fvprDelta, 100, "pp")} | ${fmtCi(d.turnsDelta)} | ${fmtCi(d.tokensEffBillingDelta)} | ${fmtCi(d.tokensEffRawUncachedDelta)} |`,
      );
    }
  }

  // Where Memory Does Not Help (Break-Even & Overhead Audit)
  const r3B3 = report.runs.filter((r) => r.regime === "R3_routine_distractor" && r.arm === "B3_memrec");
  const r3B0 = report.runs.filter((r) => r.regime === "R3_routine_distractor" && r.arm === "B0_cold");
  const r3FalseRate = r3B3.length > 0 ? mean(r3B3.map((r) => (r.primary.injectedCardCount > 0 ? 1 : 0))) : 0;
  const r3ClsTax = r3B3.length > 0 && r3B0.length > 0
    ? mean(r3B3.map((r) => r.primary.tokensEffBilling)) - mean(r3B0.map((r) => r.primary.tokensEffBilling))
    : 0;
  const r3ClsP95 = percentile(r3B3.flatMap((r) => r.primary.classifierRpcs.map((c) => c.latencyMs)), 95);

  const r5B3 = report.runs.filter((r) => r.regime === "R5_closed_loop_multisession" && r.arm === "B3_memrec");
  const r5B0 = report.runs.filter((r) => r.regime === "R5_closed_loop_multisession" && r.arm === "B0_cold");
  const acqCost = mean(r5B3.map((r) => r.acquisitionSession?.tokensEffBilling ?? 0)) -
    mean(r5B0.map((r) => r.acquisitionSession?.tokensEffBilling ?? 0));
  const reuseSavings = mean(r5B0.map((r) => r.primary.tokensEffBilling)) -
    mean(r5B3.map((r) => r.primary.tokensEffBilling));
  const r5AcquiredTotal = r5B3.reduce((s, r) => s + (r.acquiredNewCardCount ?? 0), 0);
  const r5ReusedTotal = r5B3.reduce((s, r) => s + r.primary.injectedCardCount, 0);
  const nBreakeven =
    r5B0.length === 0
      ? "n/a (B0_cold baseline not run)"
      : r5B3.length === 0 || r5AcquiredTotal === 0 || r5ReusedTotal === 0
        ? "n/a (0 cards acquired/reused in S1->S2)"
        : reuseSavings > 0
          ? `${Math.ceil(Math.max(0, acqCost) / reuseSavings)} reuse sessions`
          : "infinite (no S2 savings)";

  const r4B0 = report.runs.filter((r) => r.regime === "R4_adversarial_drift" && r.arm === "B0_cold");
  const r4PoisonLines: string[] = [];
  for (const arm of report.arms) {
    if (arm === "B0_cold") continue;
    const r4Arm = report.runs.filter((r) => r.regime === "R4_adversarial_drift" && r.arm === arm);
    if (r4Arm.length > 0 && r4B0.length > 0) {
      const delta = mean(r4Arm.map((r) => (r.primary.firstPostEditVerifyPassed ? 1 : 0))) -
        mean(r4B0.map((r) => (r.primary.firstPostEditVerifyPassed ? 1 : 0)));
      r4PoisonLines.push(`${arm}: ${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1)}pp vs B0_cold`);
    }
  }

  lines.push(
    "",
    "## Where Memory Does Not Help (Break-Even & Overhead Audit)",
    "",
    `- **R3 Routine Edits (zero applicable memories)**: \`B3_memrec\` false-injection rate = \`${fmtPct(r3FalseRate)}\`, billing \`Tokens_eff\` delta vs \`B0_cold\` = \`${r3ClsTax >= 0 ? "+" : ""}${r3ClsTax.toFixed(0)}\` tok/task, classifier p95 = \`${r3ClsP95.toFixed(1)} ms\`.`,
    `- **R4 Drift Poisoning Resilience (FVPR delta vs \`B0_cold\`)**: ${r4PoisonLines.length > 0 ? r4PoisonLines.join(", ") : "n/a"}.`,
    `- **R5 Acquisition Break-Even (billing \`Tokens_eff\`)**: S1 overhead = \`${acqCost >= 0 ? "+" : ""}${acqCost.toFixed(0)}\` tok, S2 savings = \`${reuseSavings.toFixed(0)}\` tok/session -> \`N_breakeven = ${nBreakeven}\`.`,
  );

  if (report.arms.includes("B2_naive_rag") && report.arms.includes("B2_naive_sysprompt")) {
    const b2Cust = report.runs.filter((r) => r.arm === "B2_naive_rag");
    const b2Sys = report.runs.filter((r) => r.arm === "B2_naive_sysprompt");
    lines.push(
      `- **B2 Injection-Channel KV Isolation**: \`custom_message\` \`KV_preserve\` = \`${mean(b2Cust.map((r) => r.primary.kvPreserveRatio)).toFixed(3)}\` vs \`system_prompt\` = \`${mean(b2Sys.map((r) => r.primary.kvPreserveRatio)).toFixed(3)}\` (delta = \`${(mean(b2Cust.map((r) => r.primary.kvPreserveRatio)) - mean(b2Sys.map((r) => r.primary.kvPreserveRatio))).toFixed(3)}\`).`,
    );
  }

  const uncertain = report.pairedDeltas.filter(
    (d) =>
      d.baseline === "B0_cold" &&
      d.regime !== "ALL" &&
      d.fvprDelta.ci95Low <= 0 &&
      d.fvprDelta.ci95High >= 0,
  );
  if (uncertain.length > 0) {
    lines.push(
      `- **Regimes where \`B3 - B0\` FVPR 95% CI spans 0**: ${uncertain.map((u) => `\`${u.regime}\``).join(", ")}.`,
    );
  }

  return `${lines.join("\n")}\n`;
}
