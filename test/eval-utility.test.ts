import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { validateMemoryContent } from "../src/db.ts";
import {
  ARM_ORDER,
  parseEvalUtilityArgs,
  runUtilityEval,
  UTILITY_TASKS,
  type UtilityEvalReport,
} from "../scripts/eval-utility.ts";

const REPO_ROOT = path.resolve(import.meta.dirname, "..");
const EVAL_UTILITY_SCRIPT = path.join(REPO_ROOT, "scripts", "eval-utility.ts");

test("Utility tasks: card hygiene, initial-fail fixtures, and CLI flag guards", async () => {
  assert.equal(UTILITY_TASKS.length, 6, "Expected 6 hermetic utility tasks");

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-ut-"));
  try {
    for (const task of UTILITY_TASKS) {
      const targetedValid = validateMemoryContent(task.targetedCard.content);
      assert.equal(
        targetedValid.ok,
        true,
        `${task.id} targetedCard invalid: ${targetedValid.ok ? "" : targetedValid.reason}`,
      );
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
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }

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
});

test("Smoke: eval-utility.ts --dry-run --task task-02-trap-config exits 0 with valid 3-arm schema", () => {
  const stdout = execFileSync(
    process.execPath,
    [EVAL_UTILITY_SCRIPT, "--dry-run", "--task", "task-02-trap-config"],
    {
      cwd: REPO_ROOT,
      encoding: "utf8",
      timeout: 30000,
    },
  );

  const mdIdx = stdout.indexOf("## 3-Arm Counterfactual Utility Summary");
  assert.ok(mdIdx > 0, "Expected Markdown summary table in stdout");

  const jsonPart = stdout.slice(0, mdIdx).trim();
  const mdPart = stdout.slice(mdIdx);
  const report = JSON.parse(jsonPart) as UtilityEvalReport;

  assert.equal(report.version, 1);
  assert.equal(report.mode, "dry-run");
  assert.equal(report.taskCount, 1);
  assert.equal(report.runs.length, 3);

  for (const arm of ARM_ORDER) {
    const summary = report.arms[arm];
    assert.ok(summary, `Missing arm summary for ${arm}`);
    assert.equal(summary.arm, arm);
    assert.equal(summary.tasksTotal, 1);
    assert.ok(Number.isFinite(summary.passRate));
    assert.ok(Number.isFinite(summary.medianSteps));
    assert.ok(Number.isFinite(summary.meanOutputTokens));
    assert.ok(Number.isFinite(summary.p90OutputTokens));
    assert.ok(Number.isFinite(summary.medianWallClockMs));
  }

  assert.equal(report.arms.none.injectedTasks, 0);
  assert.equal(report.arms.sham_guardrail.injectedTasks, 1);
  assert.equal(report.arms.targeted_memory.injectedTasks, 1);
  assert.equal(report.arms.targeted_memory.passRate, 1);
  assert.equal(report.arms.sham_guardrail.passRate, 0);
  assert.equal(report.targeted_vs_sham_delta.passRate, 1);

  assert.ok(mdPart.includes("`none`"));
  assert.ok(mdPart.includes("`sham_guardrail`"));
  assert.ok(mdPart.includes("`targeted_memory`"));
  assert.ok(mdPart.includes("targeted_vs_sham_delta"));
});
