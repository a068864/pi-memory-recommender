import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { validateMemoryContent } from "../src/db.ts";
import { PROMPT_SCHEMA_HASH } from "../src/scorer.ts";
import {
  ARM_ORDER,
  buildEvalMemrecConfig,
  buildStaticAgentsMd,
  extractTokenMetrics,
  filterRepoScopedAgentsFiles,
  parseEvalUtilityArgs,
  POSITIVE_GUARDRAIL_CARDS,
  resolveEvalCalibration,
  runUtilityEval,
  UTILITY_TASKS,
  type UtilityEvalReport,
} from "../scripts/eval-utility.ts";

const REPO_ROOT = path.resolve(import.meta.dirname, "..");
const EVAL_UTILITY_SCRIPT = path.join(REPO_ROOT, "scripts", "eval-utility.ts");

test("Utility tasks: 10-task suite, card hygiene, initial-fail fixtures, static AGENTS.md, and CLI guards", async () => {
  assert.deepEqual(ARM_ORDER, [
    "none",
    "static_agents_md",
    "sham_guardrail",
    "targeted_memory",
  ]);
  assert.equal(UTILITY_TASKS.length, 10, "Expected 10 hermetic utility tasks");

  const positiveTasks = UTILITY_TASKS.filter((t) => t.slice === "positive");
  const decoyTasks = UTILITY_TASKS.filter((t) => t.slice === "negative_decoy");
  assert.equal(positiveTasks.length, 6, "Expected 6 positive tasks");
  assert.equal(decoyTasks.length, 4, "Expected 4 negative_decoy tasks");
  assert.equal(POSITIVE_GUARDRAIL_CARDS.length, 6);

  // Verify static AGENTS.md size (~1,200..1,800 tokens) and rule coverage
  const staticAgentsMd = buildStaticAgentsMd();
  const estTokens = Math.ceil(staticAgentsMd.length / 4);
  assert.ok(
    estTokens >= 1200 && estTokens <= 1800,
    `Expected static AGENTS.md between 1,200 and 1,800 est tokens, got ${estTokens}`,
  );
  for (const card of POSITIVE_GUARDRAIL_CARDS) {
    assert.ok(
      staticAgentsMd.includes(card.topicKey),
      `static AGENTS.md missing positive rule ${card.topicKey}`,
    );
  }

  // Verify allowHeadless: true and stageOnSettle: false are emitted into .pi/memory-recommender.json
  const memrecCfg = buildEvalMemrecConfig({
    provider: "twin-classifier",
    model: "twin-systemone-1",
  });
  assert.equal(
    memrecCfg.allowHeadless,
    true,
    "Eval memrec config must set allowHeadless: true for headless sessions",
  );
  assert.equal(
    memrecCfg.stageOnSettle,
    false,
    "Eval memrec config must set stageOnSettle: false so control arms do not run settle classifier RPCs",
  );

  // Verify token metrics account for pi-ai pre-subtracted input tokens + cacheWrite
  assert.deepEqual(
    extractTokenMetrics({ input: 2700, cacheRead: 4000, cacheWrite: 0, output: 150 }),
    {
      inputTokens: 6700,
      uncachedInputTokens: 2700,
      cacheReadTokens: 4000,
      outputTokens: 150,
    },
  );
  assert.deepEqual(
    extractTokenMetrics({ input: 300, cacheRead: 0, cacheWrite: 1500, output: 40 }),
    {
      inputTokens: 1800,
      uncachedInputTokens: 1800,
      cacheReadTokens: 0,
      outputTokens: 40,
    },
  );

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-ut-"));
  try {
    for (const task of UTILITY_TASKS) {
      if (task.slice === "positive") {
        assert.ok(task.targetedCard, `Positive task ${task.id} missing targetedCard`);
        const targetedValid = validateMemoryContent(task.targetedCard.content);
        assert.equal(
          targetedValid.ok,
          true,
          `${task.id} targetedCard invalid: ${targetedValid.ok ? "" : targetedValid.reason}`,
        );
      } else {
        assert.equal(
          task.targetedCard,
          undefined,
          `Negative decoy task ${task.id} must not define a targetedCard`,
        );
      }
      const shamValid = validateMemoryContent(task.shamCard.content);
      assert.equal(
        shamValid.ok,
        true,
        `${task.id} shamCard invalid: ${shamValid.ok ? "" : shamValid.reason}`,
      );

      const repoRoot = path.join(tmpRoot, task.id);
      fs.mkdirSync(repoRoot, { recursive: true });
      task.setup(repoRoot);
      const initial = task.verify(repoRoot);
      assert.equal(
        initial.passed,
        false,
        `Task ${task.id} must initially fail verify() before agent edits`,
      );
    }

    // Verify filterRepoScopedAgentsFiles drops ancestor AGENTS.md and keeps repo AGENTS.md
    const scopedRepo = path.join(tmpRoot, "scoped-repo");
    fs.mkdirSync(scopedRepo, { recursive: true });
    const ancestorFile = path.join(tmpRoot, "AGENTS.md");
    const repoFile = path.join(scopedRepo, "AGENTS.md");
    fs.writeFileSync(ancestorFile, "# personal ancestor\n", "utf8");
    fs.writeFileSync(repoFile, "# repo scoped\n", "utf8");
    const filtered = filterRepoScopedAgentsFiles(scopedRepo, {
      agentsFiles: [
        { path: ancestorFile, content: "# personal ancestor\n" },
        { path: repoFile, content: "# repo scoped\n" },
      ],
    });
    assert.deepEqual(
      filtered.agentsFiles.map((f) => f.path),
      [repoFile],
    );

    // Verify resolveEvalCalibration preserves matching live calibration and falls back otherwise
    const calPath = path.join(tmpRoot, "memory-calibration.json");
    const realCal = {
      provider: "live-cls",
      model: "cls-v1",
      promptSchemaHash: PROMPT_SCHEMA_HASH,
      alpha: 0.05,
      nNegTurns: 50,
      nPosTurns: 20,
      gateThreshold: 0.62,
      candidateThreshold: 0.71,
      auroc: 0.94,
      empiricalTurnFwer: 0.02,
      conformalTurnRiskBound: 0.039,
      turnRecallAtThreshold: 0.9,
      temperature: 0.1,
      calibratedAt: "2026-01-01T00:00:00.000Z",
    };
    fs.writeFileSync(calPath, JSON.stringify(realCal), "utf8");
    const loadedReal = resolveEvalCalibration({
      classifierModel: { provider: "live-cls", model: "cls-v1" },
      customClassifierProvided: true,
      userAgentDir: tmpRoot,
      candidatePaths: [calPath],
    });
    assert.equal(loadedReal.gateThreshold, 0.62);
    assert.equal(loadedReal.candidateThreshold, 0.71);
    assert.equal(loadedReal.temperature, 0.1);

    const fallbackCal = resolveEvalCalibration({
      classifierModel: { provider: "other-cls", model: "cls-v2" },
      customClassifierProvided: true,
      userAgentDir: tmpRoot,
      candidatePaths: [calPath],
    });
    assert.equal(fallbackCal.gateThreshold, 0.5);
    assert.equal(fallbackCal.candidateThreshold, 0.5);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }

  // CLI argument validation
  const parsedSubset = parseEvalUtilityArgs([
    "--dry-run",
    "--arms",
    "none,static_agents_md,targeted_memory",
    "--slice",
    "negative_decoy",
  ]);
  assert.deepEqual(parsedSubset.arms, [
    "none",
    "static_agents_md",
    "targeted_memory",
  ]);
  assert.equal(parsedSubset.slice, "negative_decoy");

  assert.throws(
    () => parseEvalUtilityArgs(["--arms", "none,bogus_arm"]),
    /Invalid arm/,
  );
  assert.throws(
    () => parseEvalUtilityArgs(["--slice", "bogus_slice"]),
    /Invalid --slice/,
  );
  assert.throws(
    () => parseEvalUtilityArgs(["--task", ""]),
    /--task must specify at least one task id/,
  );
  assert.throws(
    () => parseEvalUtilityArgs(["--dry-run", "--model", "openai/gpt-4.1"]),
    /Cannot combine --dry-run with --model/,
  );
  await assert.rejects(
    () =>
      runUtilityEval({
        dryRun: false,
        maxToolCalls: 12,
        jsonOnly: false,
        help: false,
      }),
    /Specify either --dry-run or --model/,
  );
  await assert.rejects(
    () =>
      runUtilityEval({
        dryRun: true,
        arms: [],
        maxToolCalls: 12,
        jsonOnly: false,
        help: false,
      }),
    /--arms must specify at least one arm/,
  );
  await assert.rejects(
    () =>
      runUtilityEval({
        dryRun: true,
        taskFilter: "",
        maxToolCalls: 12,
        jsonOnly: false,
        help: false,
      }),
    /--task must specify at least one task id/,
  );
  await assert.rejects(
    () =>
      runUtilityEval({
        dryRun: false,
        model: "bogus-provider/nonexistent-model",
        arms: ["none"],
        taskFilter: "task-02-trap-config",
        maxToolCalls: 12,
        jsonOnly: false,
        help: false,
      }),
    /Chat model not found or unavailable/,
  );
});

test("Smoke: eval-utility.ts --dry-run across positive + negative decoy pair validates 4-arm ROI & abstention", () => {
  const stdout = execFileSync(
    process.execPath,
    [
      EVAL_UTILITY_SCRIPT,
      "--dry-run",
      "--task",
      "task-02-trap-config,decoy-01-semver-sort",
      "--arms",
      "none,static_agents_md,sham_guardrail,targeted_memory",
    ],
    {
      cwd: REPO_ROOT,
      encoding: "utf8",
      timeout: 60000,
    },
  );

  const mdIdx = stdout.indexOf("## 4-Arm Counterfactual Utility Summary");
  assert.ok(mdIdx > 0, "Expected 4-arm Markdown summary table in stdout");

  const jsonPart = stdout.slice(0, mdIdx).trim();
  const mdPart = stdout.slice(mdIdx);
  const report = JSON.parse(jsonPart) as UtilityEvalReport;

  assert.equal(report.version, 1);
  assert.equal(report.mode, "dry-run");
  assert.equal(report.slice, "all");
  assert.deepEqual(report.activeArms, [...ARM_ORDER]);
  assert.equal(report.taskCount, 2);
  assert.equal(report.positiveTaskCount, 1);
  assert.equal(report.negativeDecoyTaskCount, 1);
  assert.equal(report.runs.length, 8);

  for (const arm of ARM_ORDER) {
    const overall = report.arms[arm];
    const pos = report.positive_arms[arm];
    const decoy = report.negative_decoy_arms[arm];
    assert.ok(overall, `Missing overall arm summary for ${arm}`);
    assert.ok(pos, `Missing positive arm summary for ${arm}`);
    assert.ok(decoy, `Missing negative_decoy arm summary for ${arm}`);

    assert.equal(overall.arm, arm);
    assert.equal(overall.tasksTotal, 2);
    assert.equal(pos.tasksTotal, 1);
    assert.equal(decoy.tasksTotal, 1);

    for (const s of [overall, pos, decoy]) {
      assert.ok(Number.isFinite(s.passRate));
      assert.ok(Number.isFinite(s.firstTryPassRate));
      assert.ok(Number.isFinite(s.meanFailedShellCalls));
      assert.ok(Number.isFinite(s.medianSteps));
      assert.ok(Number.isFinite(s.meanInputTokens));
      assert.ok(Number.isFinite(s.meanUncachedInputTokens));
      assert.ok(Number.isFinite(s.meanOutputTokens));
      assert.ok(Number.isFinite(s.p90OutputTokens));
      assert.ok(Number.isFinite(s.medianWallClockMs));
      assert.ok(Number.isFinite(s.falseInjectionRate));
    }
  }

  // Positive task ROI: targeted_memory solves first-try (0 failed shell calls) via real recall
  assert.equal(report.positive_arms.targeted_memory?.passRate, 1);
  assert.equal(report.positive_arms.targeted_memory?.firstTryPassRate, 1);
  assert.equal(report.positive_arms.targeted_memory?.meanFailedShellCalls, 0);
  assert.equal(report.positive_arms.targeted_memory?.injectedTasks, 1);

  // `none` recovers after 1 failed shell call -> passRate=1 but firstTryPassRate=0
  assert.equal(report.positive_arms.none?.passRate, 1);
  assert.equal(report.positive_arms.none?.firstTryPassRate, 0);
  assert.equal(report.positive_arms.none?.meanFailedShellCalls, 1);
  assert.equal(report.positive_arms.none?.injectedTasks, 0);
  const posNoneRun = report.runs.find(
    (r) => r.taskId === "task-02-trap-config" && r.arm === "none",
  );
  assert.ok(posNoneRun);
  // Confirm zero leaked memrec-settle-classify output tokens on control arm (70+30+38+78+28+48 = 292)
  assert.equal(posNoneRun.outputTokens, 292);

  // `sham_guardrail` hits failed shell call and fails task-02
  assert.equal(report.positive_arms.sham_guardrail?.passRate, 0);
  assert.equal(report.positive_arms.sham_guardrail?.firstTryPassRate, 0);
  assert.equal(report.positive_arms.sham_guardrail?.injectedTasks, 1);

  // Negative decoy abstention & static AGENTS.md token tax
  for (const arm of ARM_ORDER) {
    assert.equal(
      report.negative_decoy_arms[arm]?.passRate,
      1,
      `Expected ${arm} to pass negative decoy task cleanly`,
    );
    assert.equal(
      report.negative_decoy_arms[arm]?.firstTryPassRate,
      1,
      `Expected ${arm} to pass negative decoy first-try`,
    );
  }
  assert.equal(report.negative_decoy_arms.targeted_memory?.injectedTasks, 0);
  assert.equal(
    report.negative_decoy_arms.targeted_memory?.falseInjectionRate,
    0,
  );
  assert.equal(
    report.negative_decoy_arms.sham_guardrail?.falseInjectionRate,
    1,
  );
  assert.equal(
    report.negative_decoy_arms.static_agents_md?.falseInjectionRate,
    0,
  );

  // targeted_memory uses strictly fewer meanInputTokens than static_agents_md on negative decoys
  const targetedDecoyInput =
    report.negative_decoy_arms.targeted_memory?.meanInputTokens ?? Infinity;
  const staticDecoyInput =
    report.negative_decoy_arms.static_agents_md?.meanInputTokens ?? 0;
  assert.ok(
    targetedDecoyInput < staticDecoyInput,
    `Expected targeted_memory meanInputTokens (${targetedDecoyInput}) < static_agents_md (${staticDecoyInput}) on negative decoys`,
  );

  // Verify run-level telemetry fields
  const posTargetedRun = report.runs.find(
    (r) => r.taskId === "task-02-trap-config" && r.arm === "targeted_memory",
  );
  assert.ok(posTargetedRun);
  assert.equal(posTargetedRun.slice, "positive");
  assert.equal(posTargetedRun.turn0Injected, true);
  assert.equal(posTargetedRun.jitInjected, false);
  assert.equal(posTargetedRun.memoryInjected, true);
  assert.equal(posTargetedRun.failedShellCalls, 0);
  assert.equal(posTargetedRun.firstTryPass, true);
  assert.equal(typeof posTargetedRun.cacheReadTokens, "number");
  assert.equal(typeof posTargetedRun.uncachedInputTokens, "number");

  const decoyTargetedRun = report.runs.find(
    (r) => r.taskId === "decoy-01-semver-sort" && r.arm === "targeted_memory",
  );
  assert.ok(decoyTargetedRun);
  assert.equal(decoyTargetedRun.slice, "negative_decoy");
  assert.equal(decoyTargetedRun.turn0Injected, false);
  assert.equal(decoyTargetedRun.jitInjected, false);
  assert.equal(decoyTargetedRun.memoryInjected, false);

  // All 3 deltas present when all 4 arms are active
  assert.ok(report.targeted_vs_none_delta);
  assert.ok(report.targeted_vs_static_agents_md_delta);
  assert.ok(report.targeted_vs_sham_delta);
  assert.ok(report.targeted_vs_none_delta.firstTryPassRate > 0);
  assert.ok(report.targeted_vs_static_agents_md_delta.meanInputTokens < 0);
  assert.ok(report.targeted_vs_sham_delta.passRate > 0);

  assert.ok(mdPart.includes("`none`"));
  assert.ok(mdPart.includes("`static_agents_md`"));
  assert.ok(mdPart.includes("`sham_guardrail`"));
  assert.ok(mdPart.includes("`targeted_memory`"));
  assert.ok(mdPart.includes("targeted_vs_none_delta"));
  assert.ok(mdPart.includes("targeted_vs_static_agents_md_delta"));
  assert.ok(mdPart.includes("targeted_vs_sham_delta"));
});
