import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { openSqlite, resolveCanonicalRepo } from "../src/db.ts";
import {
  appendPendingLessonDeduplicated,
  HANDOFF_REL_PATH,
  readPendingLessons,
} from "../src/handoff-compaction.ts";
import { captureCitations, verifyCitations } from "../src/verify.ts";
import {
  buildBuiltinSequentialMirror,
  checkoutEpisodePreservingPi,
  formatSequentialMarkdownSummary,
  parseEvalSequentialArgs,
  parseSequentialJsonl,
  promoteVerifiedPendingLessons,
  runSequentialEval,
  SEQUENTIAL_ARM_ORDER,
  usageText,
} from "../scripts/eval-sequential.ts";

function runGit(args: string[], cwd: string): string {
  return execFileSync("git", args, {
    cwd,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
}

test("CLI parsing, help text, and sequential JSONL schema grouping/ordering", () => {
  assert.deepEqual(SEQUENTIAL_ARM_ORDER, [
    "independent_reset",
    "persistent_raw",
    "persistent_compact_only",
    "memrec_persistent",
  ]);

  const help = usageText();
  assert.ok(help.includes("RomainFrog/swebench-pro-sequential"));
  assert.ok(help.includes("--suite builtin"));
  assert.ok(help.includes("--compact-every"));
  assert.ok(help.includes("--curate-with-agent"));

  const parsed = parseEvalSequentialArgs([
    "--dataset",
    "sequences.jsonl",
    "--repo-cache-dir",
    "/tmp/seq-cache",
    "--backend",
    "local",
    "--preserve-pre-base-history",
    "--filter",
    "acme/",
    "--limit",
    "2",
    "--max-episodes",
    "10",
    "--arms",
    "independent_reset,memrec_persistent",
    "--compact-every",
    "3",
    "--curate-with-agent",
    "--model",
    "local-llama/coder",
    "--classifier",
    "local-systemone/classifier",
    "--calibration",
    ".pi/memory-calibration.json",
    "--max-tool-calls",
    "30",
    "--timeout-sec",
    "240",
    "--json-out",
    "seq-report.json",
    "--json-only",
  ]);
  assert.equal(parsed.dataset, "sequences.jsonl");
  assert.equal(parsed.repoCacheDir, "/tmp/seq-cache");
  assert.equal(parsed.backend, "local");
  assert.equal(parsed.preservePreBaseHistory, true);
  assert.equal(parsed.filter, "acme/");
  assert.equal(parsed.limit, 2);
  assert.equal(parsed.maxEpisodes, 10);
  assert.deepEqual(parsed.arms, ["independent_reset", "memrec_persistent"]);
  assert.equal(parsed.compactEvery, 3);
  assert.equal(parsed.curateWithAgent, true);
  assert.equal(parsed.model, "local-llama/coder");
  assert.equal(parsed.classifier, "local-systemone/classifier");
  assert.equal(parsed.calibration, ".pi/memory-calibration.json");
  assert.equal(parsed.maxToolCalls, 30);
  assert.equal(parsed.timeoutSec, 240);
  assert.equal(parsed.jsonOut, "seq-report.json");
  assert.equal(parsed.jsonOnly, true);

  assert.throws(
    () => parseEvalSequentialArgs(["--dry-run", "--model", "openai/gpt-4.1"]),
    /Cannot combine --dry-run with --model/,
  );
  assert.throws(
    () =>
      parseEvalSequentialArgs([
        "--suite",
        "builtin",
        "--dataset",
        "sequences.jsonl",
      ]),
    /Cannot combine --suite with --dataset/,
  );
  assert.throws(
    () => parseEvalSequentialArgs(["--arms", "not_a_real_arm"]),
    /Invalid arm/,
  );

  // Out-of-order flat JSONL rows must group by sequence_id and sort ascending by position
  const flatJsonl = [
    JSON.stringify({
      sequence_id: "seq-alpha",
      position: 2,
      instance_id: "inst-2",
      repo: "acme/demo",
      base_sha: "bbbb2222",
      problem_description: "Fix second bug",
      test_file_names: ["tests/t2.mjs"],
      test_file_contents: ["console.log('ok')"],
      test_commands: ["node tests/t2.mjs"],
      test_file_runner: "",
    }),
    JSON.stringify({
      sequence_id: "seq-alpha",
      position: 1,
      instance_id: "inst-1",
      repo: "acme/demo",
      base_sha: "aaaa1111",
      problem_description: "Fix first bug",
      test_file_names: ["tests/t1.mjs"],
      test_file_contents: ["console.log('ok')"],
      test_commands: ["node tests/t1.mjs"],
      test_file_runner: "",
    }),
  ].join("\n");

  const sequences = parseSequentialJsonl(flatJsonl);
  assert.equal(sequences.length, 1);
  assert.equal(sequences[0]!.sequence_id, "seq-alpha");
  assert.deepEqual(
    sequences[0]!.tasks.map((t) => [t.position, t.instance_id]),
    [
      [1, "inst-1"],
      [2, "inst-2"],
    ],
  );

  // Reject mixed base_repo, duplicate position, and duplicate instance_id within one sequence
  const makeRow = (overrides: Record<string, unknown>) =>
    JSON.stringify({
      sequence_id: "seq-bad",
      position: 1,
      instance_id: "inst-1",
      repo: "acme/demo",
      base_repo: "acme/demo",
      base_sha: "aaaa1111",
      problem_description: "Fix bug",
      test_commands: ["node --test"],
      ...overrides,
    });
  assert.throws(
    () =>
      parseSequentialJsonl(
        [makeRow({}), makeRow({ position: 2, instance_id: "inst-2", base_repo: "acme/other" })].join("\n"),
      ),
    /mixed base_repo/,
  );
  assert.throws(
    () =>
      parseSequentialJsonl(
        [makeRow({}), makeRow({ position: 1, instance_id: "inst-2" })].join("\n"),
      ),
    /duplicate position/,
  );
  assert.throws(
    () =>
      parseSequentialJsonl(
        [makeRow({}), makeRow({ position: 2, instance_id: "inst-1" })].join("\n"),
      ),
    /duplicate instance_id/,
  );
});

test("checkoutEpisodePreservingPi preserves .pi/ across scrubbed commits with zero leaked files or history", () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-seq-checkout-"));
  try {
    const built = buildBuiltinSequentialMirror({
      repoCacheDir: path.join(tmpRoot, "cache"),
      scratchDir: path.join(tmpRoot, "scratch"),
    });
    const [ep1, ep2, ep3] = built.sequence.tasks;
    assert.ok(ep1 && ep2 && ep3);

    const repoRoot = path.join(tmpRoot, "work-repo");

    // 1. Checkout Episode 1 cleanly
    const info1 = checkoutEpisodePreservingPi({
      mirrorDir: built.mirrorDir,
      baseSha: ep1.base_sha,
      repoRoot,
      preservePi: false,
    });
    assert.equal(info1.commitCount, 1);
    assert.equal(
      fs.existsSync(path.join(repoRoot, "episodes", "ep1_only.txt")),
      true,
    );
    assert.equal(
      fs.existsSync(path.join(repoRoot, "FUTURE_SOLUTION_LEAK_GUARD.txt")),
      false,
    );

    // 2. Populate .pi/ state (open SQLite WAL handle + markdown memory + pending lesson + handoff)
    const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    try {
      const memDir = path.join(repoRoot, ".pi", "memories");
      fs.mkdirSync(memDir, { recursive: true });
      fs.writeFileSync(
        path.join(memDir, "runner-note.md"),
        "# Runner note\n",
        "utf8",
      );
      fs.writeFileSync(
        path.join(repoRoot, HANDOFF_REL_PATH),
        "## Handoff baton\n",
        "utf8",
      );
      appendPendingLessonDeduplicated(repoRoot, {
        id: "lesson-ep1-0001",
        timestamp: new Date().toISOString(),
        evidenceKind: "verified_fix",
        touchedFiles: ["src/tax.mjs"],
        failedCommand: "node --test",
        errorExcerpt:
          "Direct node --test is unsupported; run via node scripts/run-isolated.mjs --seed 42",
        passingCommand: "node scripts/run-isolated.mjs --seed 42",
        userGoal: "Fix tax.mjs",
      });

      const ep1Citations = captureCitations(repoRoot, [
        { path: "scripts/run-isolated.mjs", anchor: "--seed 42" },
      ]);
      assert.equal(ep1Citations.length, 1);
      assert.equal(ep1Citations[0]!.anchor, "--seed 42");

      // Dirty the working tree with an untracked leak file & edit
      fs.writeFileSync(
        path.join(repoRoot, "LEAKED_SCRATCH.txt"),
        "should disappear on next checkout\n",
        "utf8",
      );
      fs.appendFileSync(path.join(repoRoot, "src", "tax.mjs"), "\n// dirty\n");

      // 3. Advance to Episode 2 preserving .pi/ while SQLite handle remains open
      const info2 = checkoutEpisodePreservingPi({
        mirrorDir: built.mirrorDir,
        baseSha: ep2.base_sha,
        repoRoot,
        preservePi: true,
      });
      assert.equal(info2.commitCount, 1);

      // Zero leaked files from Episode 1 or future commits
      assert.equal(
        fs.existsSync(path.join(repoRoot, "episodes", "ep1_only.txt")),
        false,
        "Episode-1-only file must not leak into Episode 2",
      );
      assert.equal(
        fs.existsSync(path.join(repoRoot, "LEAKED_SCRATCH.txt")),
        false,
        "Untracked file from Episode 1 must not leak into Episode 2",
      );
      assert.equal(
        fs.existsSync(path.join(repoRoot, "FUTURE_SOLUTION_LEAK_GUARD.txt")),
        false,
        "Future post-sequence file must never leak",
      );
      assert.throws(() => {
        runGit(["cat-file", "-e", `${built.futureSha}^{commit}`], repoRoot);
      }, "Future commit SHA must not exist in scrubbed git object store");
      assert.equal(
        runGit(["rev-list", "--count", "HEAD"], repoRoot).trim(),
        "1",
      );
      assert.equal(
        runGit(["status", "--porcelain"], repoRoot).trim(),
        "",
        "Tracked workspace must be clean with .pi/ excluded from git status",
      );

      // All .pi/ artifacts survived intact
      assert.equal(
        fs.readFileSync(path.join(memDir, "runner-note.md"), "utf8"),
        "# Runner note\n",
      );
      assert.equal(
        fs.readFileSync(path.join(repoRoot, HANDOFF_REL_PATH), "utf8"),
        "## Handoff baton\n",
      );
      assert.equal(readPendingLessons(repoRoot).length, 1);
      // Open SQLite handle remains healthy
      const pragmaRow = db.prepare("PRAGMA integrity_check").get() as
        | { integrity_check?: string }
        | undefined;
      assert.equal(pragmaRow?.integrity_check, "ok");

      // Citation is still fresh in Episode 2
      assert.equal(verifyCitations(repoRoot, ep1Citations).status, "verified_fresh");

      // 4. Advance to Episode 3 preserving .pi/: scripts/run-isolated.mjs mutates (--seed 42 -> --seed 99)
      checkoutEpisodePreservingPi({
        mirrorDir: built.mirrorDir,
        baseSha: ep3.base_sha,
        repoRoot,
        preservePi: true,
      });
      const v3 = verifyCitations(repoRoot, ep1Citations);
      assert.equal(
        v3.status,
        "drifted_anchor",
        "Episode 3 mutation of scripts/run-isolated.mjs must trigger drifted_anchor",
      );
      assert.deepEqual(v3.driftedPaths, ["scripts/run-isolated.mjs"]);
    } finally {
      db.close();
    }
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test("promoteVerifiedPendingLessons converts verified_fix to cited L1 card and drains pending queue", () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-seq-promote-"));
  try {
    const built = buildBuiltinSequentialMirror({
      repoCacheDir: path.join(tmpRoot, "cache"),
      scratchDir: path.join(tmpRoot, "scratch"),
    });
    const ep1 = built.sequence.tasks[0]!;
    const repoRoot = path.join(tmpRoot, "repo");
    checkoutEpisodePreservingPi({
      mirrorDir: built.mirrorDir,
      baseSha: ep1.base_sha,
      repoRoot,
      preservePi: false,
    });

    appendPendingLessonDeduplicated(repoRoot, {
      id: "verified-fix-01",
      timestamp: new Date().toISOString(),
      evidenceKind: "verified_fix",
      touchedFiles: ["src/tax.mjs"],
      failedCommand: "node --test",
      errorExcerpt:
        "Direct node --test is unsupported; run via node scripts/run-isolated.mjs --seed 42",
      passingCommand: "node scripts/run-isolated.mjs --seed 42",
      userGoal: "Fix tax.mjs",
    });
    appendPendingLessonDeduplicated(repoRoot, {
      id: "sibling-fix-02",
      timestamp: new Date().toISOString(),
      evidenceKind: "verified_fix",
      touchedFiles: ["src/tax.mjs"],
      failedCommand: "node --test",
      errorExcerpt: "Alternate runner requires --seed 4",
      passingCommand: "node scripts/run-isolated.mjs --seed 4",
      userGoal: "Verify sibling lesson sharing failedCommand is not wiped",
    });
    appendPendingLessonDeduplicated(repoRoot, {
      id: "init-script-02",
      timestamp: new Date().toISOString(),
      evidenceKind: "init_runner_script",
      touchedFiles: ["package.json"],
      failedCommand: "",
      errorExcerpt: "",
      passingCommand: "npm run lint",
      userGoal: "Init script",
    });

    const { repoId } = resolveCanonicalRepo(repoRoot);
    const res = promoteVerifiedPendingLessons({ repoRoot, repoId });
    assert.equal(res.promotedCount, 2);
    assert.equal(res.skippedCount, 0);
    assert.equal(res.promotedTopicKeys.length, 2);

    // Only non-verified init_runner_script remains in pending queue
    const remaining = readPendingLessons(repoRoot);
    assert.equal(remaining.length, 1);
    assert.equal(remaining[0]!.id, "init-script-02");

    // Both canonical .md cards exist and cite scripts/run-isolated.mjs with full trimmed anchor line
    const memFiles = fs
      .readdirSync(path.join(repoRoot, ".pi", "memories"))
      .filter((f) => f.endsWith(".md"));
    assert.equal(memFiles.length, 2);
    const mdCombined = memFiles
      .map((f) => fs.readFileSync(path.join(repoRoot, ".pi", "memories", f), "utf8"))
      .join("\n");
    assert.ok(mdCombined.includes("scripts/run-isolated.mjs"));
    assert.ok(mdCombined.includes('const REQUIRED_FLAG = \\"--seed 42\\";') || mdCombined.includes('const REQUIRED_FLAG = "--seed 42";'));

    // Full trimmed line anchor prevents prefix collision ("--seed 4" must not match "--seed 49")
    const prefixDir = path.join(tmpRoot, "prefix-repo");
    fs.mkdirSync(path.join(prefixDir, "scripts"), { recursive: true });
    const runnerAbs = path.join(prefixDir, "scripts", "run-isolated.mjs");
    fs.writeFileSync(runnerAbs, 'const REQUIRED_FLAG = "--seed 4";\n', "utf8");
    appendPendingLessonDeduplicated(prefixDir, {
      id: "prefix-fix-01",
      timestamp: new Date().toISOString(),
      evidenceKind: "verified_fix",
      touchedFiles: ["scripts/run-isolated.mjs"],
      failedCommand: "node --test",
      errorExcerpt: "Requires --seed 4",
      passingCommand: "node scripts/run-isolated.mjs --seed 4",
      userGoal: "Check prefix anchor",
    });
    const prefixRes = promoteVerifiedPendingLessons({ repoRoot: prefixDir });
    assert.equal(prefixRes.promotedCount, 1);
    const prefixCardName = fs
      .readdirSync(path.join(prefixDir, ".pi", "memories"))
      .find((f) => f.endsWith(".md"))!;
    const prefixCard = fs.readFileSync(
      path.join(prefixDir, ".pi", "memories", prefixCardName),
      "utf8",
    );
    const anchorMatch = prefixCard.match(/"anchor"\s*:\s*("(?:[^"\\]|\\.)*")/) ??
      prefixCard.match(/anchor:\s*(.+)/);
    assert.ok(anchorMatch, `Expected anchor in promoted card:\n${prefixCard}`);
    const savedAnchor = anchorMatch[1]!.startsWith('"')
      ? (JSON.parse(anchorMatch[1]!) as string)
      : anchorMatch[1]!.trim();
    assert.equal(savedAnchor, 'const REQUIRED_FLAG = "--seed 4";');
    fs.writeFileSync(runnerAbs, 'const REQUIRED_FLAG = "--seed 49";\n', "utf8");
    const driftCheck = verifyCitations(prefixDir, [
      { path: "scripts/run-isolated.mjs", sha256: "0".repeat(64), anchor: savedAnchor },
    ]);
    assert.equal(driftCheck.status, "drifted_anchor");
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test("Full 4-arm --dry-run --suite builtin verifies staging, promotion, stale warning, compaction abstention, and token savings", async () => {
  const report = await runSequentialEval({
    dryRun: true,
    suite: "builtin",
    preservePreBaseHistory: false,
    compactEvery: 2,
    curateWithAgent: false,
    maxToolCalls: 24,
    timeoutSec: 120,
    jsonOnly: false,
    help: false,
  });

  assert.equal(report.mode, "dry-run");
  assert.equal(report.suite, "builtin");
  assert.equal(report.sequenceCount, 1);
  assert.equal(report.episodeCount, 4);
  assert.deepEqual(report.activeArms, SEQUENTIAL_ARM_ORDER);
  assert.equal(report.runs.length, 16);

  const byArmAndEp = (arm: (typeof SEQUENTIAL_ARM_ORDER)[number], id: string) => {
    const hit = report.runs.find((r) => r.arm === arm && r.instanceId === id);
    assert.ok(hit, `Expected run for arm=${arm} instanceId=${id}`);
    return hit;
  };

  // Episode 1: memrec_persistent stages verified_fix with 0 chat-LLM calls in hooks and promotes before ep-2
  const memEp1 = byArmAndEp("memrec_persistent", "ep-1-discover-runner");
  assert.equal(memEp1.passed, true);
  assert.equal(memEp1.stagedLessonsCount, 1);
  assert.deepEqual(memEp1.stagedEvidenceKinds, ["verified_fix"]);
  assert.equal(
    memEp1.hookChatCallsDuringStaging,
    0,
    "Settle/compaction staging hooks must make 0 chat-LLM calls",
  );
  assert.equal(memEp1.lessonsPromotedCount, 1);

  // Episode 2: memrec_persistent recalls promoted card -> firstTryPass & fewer output tokens than independent_reset
  const indepEp2 = byArmAndEp("independent_reset", "ep-2-reuse-runner-zero-fail");
  const memEp2 = byArmAndEp("memrec_persistent", "ep-2-reuse-runner-zero-fail");
  assert.equal(indepEp2.passed, true);
  assert.equal(indepEp2.firstTryPass, false);
  assert.equal(memEp2.passed, true);
  assert.equal(memEp2.memoryInjected, true);
  assert.equal(memEp2.staleWarningsServed, 0);
  assert.equal(memEp2.firstTryPass, true);
  assert.equal(memEp2.failedShellCalls, 0);
  assert.ok(
    memEp2.outputTokens < indepEp2.outputTokens,
    `Expected memrec ep-2 outputTokens (${memEp2.outputTokens}) < independent_reset (${indepEp2.outputTokens})`,
  );
  assert.equal(
    memEp2.compactedAfterEpisode,
    true,
    "With --compact-every 2, compaction must run after Episode 2",
  );
  assert.equal(memEp2.hookChatCallsDuringStaging, 0);

  // Episode 3: mutated scripts/run-isolated.mjs triggers STALE_CITATION_PREFIX warning and live verification
  const memEp3 = byArmAndEp(
    "memrec_persistent",
    "ep-3-drifted-anchor-stale-check",
  );
  assert.equal(memEp3.passed, true);
  assert.equal(memEp3.compactionsBeforeEpisode, 1);
  assert.equal(memEp3.memoryInjected, true);
  assert.ok(
    memEp3.staleWarningsServed >= 1,
    `Expected staleWarningsServed >= 1 on ep-3, got ${memEp3.staleWarningsServed}`,
  );
  assert.equal(memEp3.firstTryPass, true);

  // Episode 4: unrelated parser bug after session.compact() -> conformal abstention + active verification
  const memEp4 = byArmAndEp(
    "memrec_persistent",
    "ep-4-irrelevant-decoy-after-compaction",
  );
  assert.equal(memEp4.passed, true);
  assert.equal(memEp4.compactionsBeforeEpisode, 1);
  assert.equal(
    memEp4.memoryInjected,
    false,
    "memrec_persistent must abstain on unrelated ep-4 decoy",
  );
  assert.ok(
    memEp4.verifyShellTurns >= 1,
    `Expected verifyShellTurns >= 1 on ep-4, got ${memEp4.verifyShellTurns}`,
  );
  assert.equal(memEp4.isEmptyPatch, false);

  // Arm summaries & No Reset diagnostics
  const indepSum = report.arms.independent_reset!;
  const rawSum = report.arms.persistent_raw!;
  const compactSum = report.arms.persistent_compact_only!;
  const memSum = report.arms.memrec_persistent!;

  assert.equal(indepSum.passRate, 1);
  assert.equal(memSum.passRate, 1);
  assert.equal(memSum.earlyPassRate, 1);
  assert.equal(memSum.latePassRate, 1);
  assert.equal(memSum.sequentialDeltaPassRate, 0);
  assert.equal(memSum.emptyPatchRate, 0);
  assert.ok(memSum.meanVerifyShellTurns >= 1);
  assert.ok(memSum.staleWarningsServed >= 1);
  assert.ok(memSum.lessonsPromotedCount >= 1);
  assert.ok(memSum.compactionsRun >= 1);
  assert.equal(rawSum.compactionsRun, 0);
  assert.ok(compactSum.compactionsRun >= 1);
  assert.ok(
    memSum.firstTryPassRate > indepSum.firstTryPassRate,
    `Expected memrec firstTryPassRate (${memSum.firstTryPassRate}) > independent_reset (${indepSum.firstTryPassRate})`,
  );
  assert.ok(
    memSum.outputTokenSavingsPct !== null && memSum.outputTokenSavingsPct >= 0.2,
    `Expected memrec outputTokenSavingsPct >= 20%, got ${String(memSum.outputTokenSavingsPct)}`,
  );

  const md = formatSequentialMarkdownSummary(report);
  assert.ok(md.includes('Sequential "No Reset" 4-Arm Lifecycle Summary'));
  assert.ok(md.includes("`memrec_persistent`"));
  assert.ok(md.includes("`independent_reset`"));
});

test("memrec_persistent supports --compact-every 1 and --curate-with-agent", async () => {
  const report = await runSequentialEval({
    dryRun: true,
    suite: "builtin",
    arms: ["memrec_persistent"],
    preservePreBaseHistory: false,
    compactEvery: 1,
    curateWithAgent: true,
    maxToolCalls: 24,
    timeoutSec: 120,
    jsonOnly: true,
    help: false,
  });

  assert.equal(report.runs.length, 4);
  const [ep1, ep2, ep3, ep4] = report.runs;
  assert.ok(ep1 && ep2 && ep3 && ep4);

  assert.equal(ep1.passed, true);
  assert.equal(ep1.lessonsPromotedCount, 1);
  assert.equal(ep1.compactedAfterEpisode, true);

  assert.equal(ep2.passed, true);
  assert.equal(ep2.memoryInjected, true);
  assert.equal(ep2.firstTryPass, true);

  assert.equal(ep3.passed, true);
  assert.ok(ep3.staleWarningsServed >= 1);
  assert.equal(ep3.compactedAfterEpisode, true);

  // With --compact-every 1, compaction ran directly before ep-4, clearing activeInjectedIds:
  // Stage-2 conformal gating must still abstain cleanly.
  assert.equal(ep4.passed, true);
  assert.equal(ep4.compactionsBeforeEpisode, 3);
  assert.equal(ep4.memoryInjected, false);
  assert.ok(ep4.verifyShellTurns >= 1);
  assert.equal(ep4.isEmptyPatch, false);
});

test("Deferred compaction (--compact-every 4) avoids twin cross-turn leakage and budget abort reports budgetExceeded", async () => {
  const deferred = await runSequentialEval({
    dryRun: true,
    suite: "builtin",
    arms: ["memrec_persistent"],
    preservePreBaseHistory: false,
    compactEvery: 4,
    curateWithAgent: false,
    maxToolCalls: 24,
    timeoutSec: 120,
    jsonOnly: true,
    help: false,
  });
  assert.equal(deferred.runs.length, 4);
  const [ep1, ep2, ep3, ep4] = deferred.runs;
  assert.ok(ep1 && ep2 && ep3 && ep4);
  assert.equal(ep1.passed, true);
  assert.equal(ep2.memoryInjected, true);
  assert.equal(ep2.firstTryPass, true);
  assert.equal(ep4.compactionsBeforeEpisode, 0);
  assert.equal(ep4.memoryInjected, false);
  assert.equal(ep4.passed, true);

  const budgeted = await runSequentialEval({
    dryRun: true,
    suite: "builtin",
    arms: ["independent_reset"],
    maxEpisodes: 1,
    preservePreBaseHistory: false,
    compactEvery: 2,
    curateWithAgent: false,
    maxToolCalls: 1,
    timeoutSec: 120,
    jsonOnly: true,
    help: false,
  });
  assert.equal(budgeted.runs.length, 1);
  const run = budgeted.runs[0]!;
  assert.equal(run.passed, false);
  assert.equal(run.budgetExceeded, true);
  assert.match(run.verifyReason, /budget exceeded/i);
  assert.equal(run.error, undefined);
});
