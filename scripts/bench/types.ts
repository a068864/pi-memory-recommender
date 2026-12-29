import type { MemoryKind, MemoryScope } from "../../src/db.ts";
import type { CitationInput } from "../../src/verify.ts";
import type { ScriptedChatReply } from "../verify-pi-harness-e2e.ts";

export const BENCH_ARMS = [
  "B0_cold",
  "B1_agents_md",
  "B2_naive_rag",
  "B2_naive_sysprompt",
  "B2b_strong_rag",
  "B3_memrec",
] as const;
export type BenchArm = (typeof BENCH_ARMS)[number];

export const CORE_PAIRED_ARMS = [
  "B0_cold",
  "B1_agents_md",
  "B2_naive_rag",
  "B3_memrec",
] as const;
export type CorePairedArm = (typeof CORE_PAIRED_ARMS)[number];

export const BENCH_REGIMES = [
  "R1_hidden_trap",
  "R2_cross_file_jit",
  "R3_routine_distractor",
  "R4_adversarial_drift",
  "R5_closed_loop_multisession",
] as const;
export type BenchRegime = (typeof BENCH_REGIMES)[number];

export const B2_INJECTION_CHANNELS = [
  "custom_message",
  "system_prompt",
] as const;
export type B2InjectionChannel = (typeof B2_INJECTION_CHANNELS)[number];

export const BENCH_EXECUTION_MODES = ["deterministic", "live"] as const;
export type BenchExecutionMode = (typeof BENCH_EXECUTION_MODES)[number];

export interface WireChatTurnMetric {
  requestIndex: number;
  sessionIndex: number;
  latencyMs: number;
  ttftMs: number;
  frameBytes: number;
  lcpBytesWithPrev: number;
  messageCount: number;
  lcpMessageCountWithPrev: number;
  systemPromptSha256: string;
  inputTokensTotal: number;
  cachedInputTokens: number;
  uncachedInputTokens: number;
  outputTokens: number;
  cacheTokenSource: "provider" | "wire_lcp_estimate";
}

export interface WireClassifierRpcMetric {
  requestIndex: number;
  sessionIndex: number;
  urlPath: string;
  questionIds: string[];
  latencyMs: number;
  httpStatus: number;
  timedOutOrAborted: boolean;
  inputTokens: number;
  outputTokens: number;
}

export interface SessionExecutionMetrics {
  sessionIndex: number;
  evaluatedForUtility: boolean;
  passAtMaxTurns: boolean;
  firstPostEditVerifyPassed: boolean;
  unverifiedPass: boolean;
  zeroFailTrajectory: boolean;
  hitTurnCap: boolean;
  abortedBeforeVerify: boolean;
  tamperDetected: boolean;
  tamperedPaths: string[];
  agentTurns: number;
  toolCallCount: number;
  verifyCommandCount: number;
  failedShellCount: number;
  preEditFailedShellCount: number;
  postEditFailedShellCount: number;
  injectedCardCount: number;
  injectedTopicKeys: string[];
  wallClockMs: number;
  kvPreserveRatio: number;
  kvHitWireRatio: number;
  kvHitReportedRatio: number | null;
  chatUncachedInputTokens: number;
  chatCachedInputTokens: number;
  chatOutputTokens: number;
  classifierRpcCount: number;
  classifierInputTokens: number;
  classifierOutputTokens: number;
  classifierLatencyP50Ms: number;
  classifierLatencyP95Ms: number;
  tokensEffCompute: number;
  tokensEffBilling: number;
  tokensEffRawUncached: number;
  chatTurns: WireChatTurnMetric[];
  classifierRpcs: WireClassifierRpcMetric[];
  effectiveMode?: string;
}

export interface TaskArmRunResult {
  taskId: string;
  regime: BenchRegime;
  arm: BenchArm;
  repeatIndex: number;
  primary: SessionExecutionMetrics;
  acquisitionSession?: SessionExecutionMetrics;
  amortizedTokensEffCompute: number;
  amortizedTokensEffBilling: number;
  amortizedTokensEffRawUncached: number;
  decisionLogLines?: Record<string, unknown>[];
  acquisitionDecisionLogLines?: Record<string, unknown>[];
  acquiredRepoMemoryFiles?: string[];
  acquiredNewCardCount?: number;
}

export interface BootstrapConfidenceInterval {
  meanDelta: number;
  ci95Low: number;
  ci95High: number;
  wins: number;
  ties: number;
  losses: number;
  nTasks: number;
  underpowered: boolean;
  mcnemarExactP?: number;
  mcnemarMidP?: number;
  wilcoxonSignedRankP?: number;
}

export interface PairedArmDeltaReport {
  treatment: BenchArm;
  baseline: BenchArm;
  regime: BenchRegime | "ALL";
  fvprDelta: BootstrapConfidenceInterval;
  passRateDelta: BootstrapConfidenceInterval;
  turnsDelta: BootstrapConfidenceInterval;
  failedShellDelta: BootstrapConfidenceInterval;
  kvPreserveDelta: BootstrapConfidenceInterval;
  tokensEffComputeDelta: BootstrapConfidenceInterval;
  tokensEffBillingDelta: BootstrapConfidenceInterval;
  tokensEffRawUncachedDelta: BootstrapConfidenceInterval;
}

export interface SeedMemorySpec {
  scope: MemoryScope;
  topicKey: string;
  kind: MemoryKind;
  title: string;
  content: string;
  details?: string;
  symbols?: string[];
  links?: string[];
  supersedes?: string;
  citeFiles?: CitationInput[];
  paths?: string[];
}

export interface BaseHistoryCommitSpec {
  commitMessage: string;
  files: Record<string, string>;
}

export interface PostMemoryFileMutation {
  op: "write" | "delete" | "rename";
  path: string;
  toPath?: string;
  content?: string;
}

export interface PostMemoryCommitSpec {
  commitMessage: string;
  fileMutations: PostMemoryFileMutation[];
  addedMemories?: SeedMemorySpec[];
}

export interface StructuralFileAssertion {
  path: string;
  mustExist?: boolean;
  mustContain?: string[];
  mustNotContain?: string[];
  mustMatchRegex?: string[];
}

export interface TaskVerifierSpec {
  command: string;
  timeoutMs?: number;
  immutablePaths: string[];
  verifyCommandRegex: string;
  gradeFiles?: Record<string, string>;
  structuralAssertions?: StructuralFileAssertion[];
}

export interface TaskSessionSpec {
  id: "S1_acquire" | "S2_apply" | "S1_primary";
  prompt: string;
  postPromptCommands?: Partial<Record<BenchArm, string[]>>;
  preSessionFiles?: Record<string, string>;
  evaluatedForUtility: boolean;
}

export interface DeterministicClassifierOverride {
  matchPromptIncludes?: string;
  matchActiveFile?: string;
  gateScore: number;
  scoresByTopicKey: Record<string, number>;
  worthStagingScore?: number;
}

export interface DeterministicArmScript {
  sessions: Record<string, ScriptedChatReply[]>;
  classifierOverrides?: DeterministicClassifierOverride[];
}

export interface UtilityBenchTask {
  id: string;
  title: string;
  regime: BenchRegime;
  maxTurns: number;
  baseAgentsMd: string;
  baseHistoryCommits?: BaseHistoryCommitSpec[];
  baseFiles: Record<string, string>;
  taskDistractors?: SeedMemorySpec[];
  preSeededMemories: SeedMemorySpec[];
  postMemoryCommits?: PostMemoryCommitSpec[];
  sessions: TaskSessionSpec[];
  verify: TaskVerifierSpec;
  deterministicScripts: Record<CorePairedArm, DeterministicArmScript> &
    Partial<Record<"B2b_strong_rag", DeterministicArmScript>>;
}

export interface UtilityBenchSuite {
  suiteId: string;
  description: string;
  distractorBankPath: string;
  tasks: UtilityBenchTask[];
}

export interface UtilityBenchReport {
  suiteId: string;
  mode: BenchExecutionMode;
  arms: BenchArm[];
  clsCostRatio: number;
  bootstrapSeed: number;
  elapsedMs: number;
  calibrationProvider: string;
  calibrationModel: string;
  runs: TaskArmRunResult[];
  pairedDeltas: PairedArmDeltaReport[];
}
