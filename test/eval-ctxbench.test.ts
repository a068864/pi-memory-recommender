import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  openSqlite,
  resolveCanonicalRepo,
  saveMemory,
  validateMemoryContent,
} from "../src/db.ts";
import { PROMPT_SCHEMA_HASH } from "../src/scorer.ts";
import { captureCitations, verifyCitations } from "../src/verify.ts";
import {
  CTXBENCH_ARM_ORDER,
  decomposeContextFilesToCards,
  discoverContextFiles,
  ensureBareMirror,
  loadExplicitCalibration,
  materializeLeakFreeCheckout,
  measureGitPatch,
  parseCtxBenchJsonl,
  parseEvalCtxBenchArgs,
  prepareArmWorkspaceContext,
  resolveBaseRepoRemoteUrl,
  resolveLiveClassifierModelSpec,
  runCtxBenchEval,
  runHeldOutVerification,
  usageText,
  type CtxBenchEvalReport,
  type CtxBenchInstance,
} from "../scripts/eval-ctxbench.ts";

const REPO_ROOT = path.resolve(import.meta.dirname, "..");
const EVAL_CTXBENCH_SCRIPT = path.join(REPO_ROOT, "scripts", "eval-ctxbench.ts");

function runGit(args: string[], cwd: string): string {
  return execFileSync("git", args, {
    cwd,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
}

test("CLI parsing, help export 1-liner, and CTXbench JSONL schema validation", async () => {
  assert.deepEqual(CTXBENCH_ARM_ORDER, [
    "none",
    "static_context_file",
    "sham_guardrail",
    "targeted_memory",
  ]);

  const help = usageText();
  assert.ok(
    help.includes("uv run --with datasets python -c"),
    "Help text must include copy-pasteable uv datasets JSONL export 1-liner",
  );
  assert.ok(help.includes("eth-sri/agentbench"));

  const parsed = parseEvalCtxBenchArgs([
    "--dataset",
    "ctxbench.jsonl",
    "--repo-cache-dir",
    "/tmp/repos",
    "--backend",
    "local",
    "--preserve-pre-base-history",
    "--filter",
    "^acme/",
    "--limit",
    "5",
    "--arms",
    "none,static_context_file,targeted_memory",
    "--model",
    "openai/gpt-4.1",
    "--classifier",
    "local/sys1",
    "--calibration",
    ".pi/memory-calibration.json",
    "--max-tool-calls",
    "20",
    "--timeout-sec",
    "180",
    "--json-out",
    "out.json",
    "--json-only",
  ]);
  assert.equal(parsed.dataset, "ctxbench.jsonl");
  assert.equal(parsed.repoCacheDir, "/tmp/repos");
  assert.equal(parsed.backend, "local");
  assert.equal(parsed.preservePreBaseHistory, true);
  assert.equal(parsed.filter, "^acme/");
  assert.equal(parsed.limit, 5);
  assert.deepEqual(parsed.arms, [
    "none",
    "static_context_file",
    "targeted_memory",
  ]);
  assert.equal(parsed.model, "openai/gpt-4.1");
  assert.equal(parsed.classifier, "local/sys1");
  assert.equal(parsed.calibration, ".pi/memory-calibration.json");
  assert.equal(parsed.maxToolCalls, 20);
  assert.equal(parsed.timeoutSec, 180);
  assert.equal(parsed.jsonOut, "out.json");
  assert.equal(parsed.jsonOnly, true);

  assert.throws(
    () => parseEvalCtxBenchArgs(["--dry-run", "--model", "openai/gpt-4.1"]),
    /Cannot combine --dry-run with --model/,
  );
  assert.throws(
    () => parseEvalCtxBenchArgs(["--arms", "none,invalid_arm"]),
    /Invalid arm/,
  );
  assert.throws(
    () => parseEvalCtxBenchArgs(["--backend", "podman"]),
    /Invalid --backend/,
  );
  assert.throws(
    () => parseEvalCtxBenchArgs(["--limit", "0"]),
    /--limit must be a positive integer/,
  );

  await assert.rejects(
    () =>
      runCtxBenchEval({
        dryRun: false,
        preservePreBaseHistory: false,
        maxToolCalls: 30,
        timeoutSec: 300,
        jsonOnly: false,
        help: false,
      }),
    /Specify either --dry-run or --model/,
  );
  await assert.rejects(
    () =>
      runCtxBenchEval({
        dryRun: false,
        model: "openai/gpt-4.1",
        preservePreBaseHistory: false,
        maxToolCalls: 30,
        timeoutSec: 300,
        jsonOnly: false,
        help: false,
      }),
    /--dataset <jsonl-path> is required/,
  );

  // JSONL validation strips ground-truth patch fields and catches mismatches
  const validJsonl = JSON.stringify({
    instance_id: "org__repo-1",
    repo: "org/repo",
    base_repo: "org/repo",
    base_sha: "abc1234",
    docker_image: "ghcr.io/eth-sri/org-repo:latest",
    problem_description: "Fix edge case in parser.",
    setup_commands: [],
    repo_test_commands: ["pytest -q"],
    test_file_names: ["tests/test_pr.py"],
    test_file_contents: ["def test_ok(): assert True\n"],
    test_commands: ["python run_pr_tests.py"],
    test_file_runner: "print('ok')\n",
    key_files: ["src/parser.py"],
    pr_test_patch: "SHOULD_BE_STRIPPED",
    clean_pr_patch: "SHOULD_BE_STRIPPED",
  });
  const rows = parseCtxBenchJsonl(`${validJsonl}\n\n`);
  assert.equal(rows.length, 1);
  assert.equal(rows[0]!.instance_id, "org__repo-1");
  assert.equal(
    "clean_pr_patch" in (rows[0] as unknown as Record<string, unknown>),
    false,
  );
  assert.equal(
    "pr_test_patch" in (rows[0] as unknown as Record<string, unknown>),
    false,
  );

  const mismatchedJsonl = JSON.stringify({
    instance_id: "org__repo-2",
    repo: "org/repo",
    base_repo: "org/repo",
    base_sha: "abc1234",
    docker_image: "",
    problem_description: "Fix bug",
    setup_commands: [],
    test_file_names: ["a.py", "b.py"],
    test_file_contents: ["only-one"],
    test_commands: ["pytest"],
    test_file_runner: "",
  });
  assert.throws(
    () => parseCtxBenchJsonl(mismatchedJsonl),
    /test_file_names length/,
  );
});

test("Leak-free workspace preparation scrubs post-base commits and isolates held-out tests", () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-ctx-leak-"));
  try {
    const srcRepo = path.join(tmpRoot, "origin-repo");
    const cacheDir = path.join(tmpRoot, "cache");
    fs.mkdirSync(path.join(srcRepo, "src"), { recursive: true });

    runGit(["-c", "init.defaultBranch=main", "init"], srcRepo);
    fs.writeFileSync(
      path.join(srcRepo, "src", "app.mjs"),
      "export const add = (a, b) => a + b;\n",
      "utf8",
    );
    runGit(["add", "-A"], srcRepo);
    runGit(
      [
        "-c",
        "user.name=dev",
        "-c",
        "user.email=dev@local",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "fix: handle empty input edge case in src/app.mjs",
      ],
      srcRepo,
    );
    const preBaseSha = runGit(["rev-parse", "HEAD"], srcRepo).trim();

    // Commit 2: base_sha
    fs.writeFileSync(
      path.join(srcRepo, "src", "app.mjs"),
      "export const add = (a, b) => a - b; // bug introduced at base_sha\n",
      "utf8",
    );
    runGit(["add", "-A"], srcRepo);
    runGit(
      [
        "-c",
        "user.name=dev",
        "-c",
        "user.email=dev@local",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "base commit before PR fix",
      ],
      srcRepo,
    );
    const baseSha = runGit(["rev-parse", "HEAD"], srcRepo).trim();

    // Commit 3: future PR fix commit + tag + separate branch (must NEVER leak)
    fs.writeFileSync(
      path.join(srcRepo, "src", "app.mjs"),
      "export const add = (a, b) => a + b; // SECRET_PR_FIX_SOLUTION\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(srcRepo, "FUTURE_LEAK.txt"),
      "SECRET_FUTURE_COMMIT_CONTENT\n",
      "utf8",
    );
    runGit(["add", "-A"], srcRepo);
    runGit(
      [
        "-c",
        "user.name=dev",
        "-c",
        "user.email=dev@local",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "PR solution commit with secret fix",
      ],
      srcRepo,
    );
    const futureSha = runGit(["rev-parse", "HEAD"], srcRepo).trim();
    runGit(["tag", "v-future-leak", futureSha], srcRepo);
    runGit(["branch", "pr-solution-branch", futureSha], srcRepo);

    const mirrorDir = ensureBareMirror({
      baseRepo: "acme/leak-test",
      baseSha,
      repoCacheDir: cacheDir,
      sourceUrlOverride: srcRepo,
    });

    // 1. Default single-commit checkout
    const singleDir = path.join(tmpRoot, "checkout-single");
    const singleInfo = materializeLeakFreeCheckout({
      mirrorDir,
      baseSha,
      targetDir: singleDir,
      preservePreBaseHistory: false,
    });
    assert.equal(singleInfo.commitCount, 1);
    assert.equal(
      Number.parseInt(
        runGit(["rev-list", "--count", "HEAD"], singleDir).trim(),
        10,
      ),
      1,
    );
    assert.equal(fs.existsSync(path.join(singleDir, "FUTURE_LEAK.txt")), false);
    assert.equal(fs.existsSync(path.join(singleDir, "run_pr_tests.py")), false);
    assert.equal(
      fs.existsSync(path.join(singleDir, "tests", "heldout.mjs")),
      false,
    );
    const singleLogAll = runGit(["log", "--all", "--format=%H %s"], singleDir);
    assert.equal(singleLogAll.includes(futureSha), false);
    assert.equal(singleLogAll.includes("PR solution"), false);
    assert.throws(() => runGit(["cat-file", "-e", futureSha], singleDir));

    // 2. History-preserving checkout (pre-base history kept, post-base scrubbed)
    const histDir = path.join(tmpRoot, "checkout-history");
    const histInfo = materializeLeakFreeCheckout({
      mirrorDir,
      baseSha,
      targetDir: histDir,
      preservePreBaseHistory: true,
    });
    assert.equal(histInfo.headSha, baseSha);
    assert.equal(histInfo.commitCount, 2);
    assert.equal(fs.existsSync(path.join(histDir, "FUTURE_LEAK.txt")), false);
    const histLogAll = runGit(["log", "--all", "--format=%H"], histDir);
    assert.ok(histLogAll.includes(preBaseSha));
    assert.ok(histLogAll.includes(baseSha));
    assert.equal(histLogAll.includes(futureSha), false);
    assert.equal(runGit(["tag", "-l"], histDir).trim(), "");
    assert.equal(runGit(["remote"], histDir).trim(), "");
    assert.throws(() => runGit(["cat-file", "-e", futureSha], histDir));

    // 3. Post-solve held-out verification writes held-out files ONLY into verify-workspace
    const instance: CtxBenchInstance = {
      instance_id: "acme__leak-001",
      repo: "acme/leak-test",
      base_repo: "acme/leak-test",
      base_sha: baseSha,
      docker_image: "",
      problem_description: "Fix add()",
      setup_commands: [],
      test_file_names: ["tests/heldout.mjs"],
      test_file_contents: [
        'import assert from "node:assert/strict"; import { add } from "../src/app.mjs"; assert.equal(add(2, 3), 5);\n',
      ],
      test_commands: ["node tests/heldout.mjs"],
      test_file_runner: "# heldout runner\n",
    };

    const verifyDir = path.join(tmpRoot, "verify-ws");
    const failRes = runHeldOutVerification({
      repoRoot: singleDir,
      verifyWorkspace: verifyDir,
      instance,
      backend: "local",
      timeoutSec: 30,
    });
    assert.equal(failRes.passed, false);
    // Held-out files exist in verifyDir but NEVER in singleDir
    assert.equal(fs.existsSync(path.join(verifyDir, "tests", "heldout.mjs")), true);
    assert.equal(fs.existsSync(path.join(verifyDir, "run_pr_tests.py")), true);
    assert.equal(fs.existsSync(path.join(singleDir, "tests", "heldout.mjs")), false);
    assert.equal(fs.existsSync(path.join(singleDir, "run_pr_tests.py")), false);

    // Apply fix in singleDir and re-verify
    fs.writeFileSync(
      path.join(singleDir, "src", "app.mjs"),
      "export const add = (a, b) => a + b;\n",
      "utf8",
    );
    const passRes = runHeldOutVerification({
      repoRoot: singleDir,
      verifyWorkspace: verifyDir,
      instance,
      backend: "local",
      timeoutSec: 30,
    });
    assert.equal(passRes.passed, true);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test("Deterministic decomposition of multi-section AGENTS.md & CLAUDE.md into valid cited memory cards", () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-ctx-decomp-"));
  try {
    fs.mkdirSync(path.join(tmpRoot, ".git"), { recursive: true });
    fs.writeFileSync(
      path.join(tmpRoot, ".git", "HEAD"),
      "ref: refs/heads/main\n",
      "utf8",
    );
    fs.mkdirSync(path.join(tmpRoot, "src"), { recursive: true });
    fs.mkdirSync(path.join(tmpRoot, "scripts"), { recursive: true });
    fs.writeFileSync(
      path.join(tmpRoot, "src", "engine.ts"),
      "export const MODE = 'strict';\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(tmpRoot, "scripts", "check.mjs"),
      "console.log('ok');\n",
      "utf8",
    );

    const longRuleTail =
      " Detailed rationale: passing legacy flags disables schema validation across nested manifest fragments, causes silent drift in generated fixture locks, and masks Windows path separator mismatches during CI packaging runs. Always inspect `scripts/check.mjs` exit diagnostics and confirm strict schema assertions execute end-to-end before committing edits to `src/engine.ts`. ".repeat(
        2,
      );

    fs.writeFileSync(
      path.join(tmpRoot, "AGENTS.md"),
      [
        "# AGENTS.md",
        "",
        "## Directory Layout",
        "```",
        "repo/",
        "├── src/",
        "│   └── engine.ts",
        "└── scripts/",
        "    └── check.mjs",
        "```",
        "",
        "## Style",
        "- Write clean and readable code.",
        "- Follow best practices.",
        "",
        "## Runner Guardrails",
        "- Never invoke `node --test` directly on `src/engine.ts`; run `node scripts/check.mjs --strict` so manifest invariants execute.",
        `- When modifying \`src/engine.ts\`: avoid bypassing \`scripts/check.mjs --strict\` because the lightweight smoke path skips lockfile verification -> instead always run the full strict suite.${longRuleTail}`,
      ].join("\n"),
      "utf8",
    );
    fs.writeFileSync(
      path.join(tmpRoot, "CLAUDE.md"),
      [
        "# CLAUDE.md",
        "",
        "## Packaging",
        "- When releasing builds touching `src/engine.ts`: avoid bundling `node_modules/` -> instead verify zero runtime dependencies in `package.json`.",
      ].join("\n"),
      "utf8",
    );

    const discovered = discoverContextFiles(tmpRoot);
    assert.deepEqual(discovered.files, ["AGENTS.md", "CLAUDE.md"]);
    assert.equal(discovered.primaryFile, "AGENTS.md");
    assert.ok(discovered.totalBytes > 0);
    assert.ok(discovered.estimatedTokens > 0);

    const cards = decomposeContextFilesToCards(
      tmpRoot,
      discovered.contentsByPath,
    );
    assert.ok(
      cards.length >= 3,
      `Expected >= 3 decomposed cards, got ${cards.length}`,
    );

    // Every card must pass validateMemoryContent, skip directory trees & platitudes
    for (const card of cards) {
      const check = validateMemoryContent(card.content, card.details);
      assert.equal(
        check.ok,
        true,
        `Card ${card.topicKey} failed validation: ${check.ok ? "" : check.reason}`,
      );
      assert.equal(card.content.includes("├──"), false);
      assert.equal(
        /write clean and readable code/i.test(card.content),
        false,
        "Generic platitudes must be filtered out",
      );
    }

    // Long rule should overflow cleanly into L2 details (<= 3000 chars)
    const overflowCard = cards.find((c) => c.details && c.details.length > 450);
    assert.ok(
      overflowCard,
      "Expected long rule to overflow full prose into L2 details",
    );
    assert.ok(overflowCard.details!.length <= 3000);

    // Save decomposed cards to SQLite/.pi/memories and verify fresh disk citations
    const { repoId } = resolveCanonicalRepo(tmpRoot);
    const db = openSqlite(path.join(tmpRoot, ".pi", "memory.sqlite"));
    const globalDir = path.join(tmpRoot, "global-mem");
    try {
      let citedCount = 0;
      for (const card of cards) {
        const citations = captureCitations(tmpRoot, card.citedPaths);
        if (citations.length > 0) {
          citedCount += 1;
          const verified = verifyCitations(tmpRoot, citations);
          assert.equal(verified.status, "verified_fresh");
        }
        const saved = saveMemory(db, {
          repoId,
          repoRoot: tmpRoot,
          globalDir,
          scope: "repo",
          topicKey: card.topicKey,
          kind: card.kind,
          title: card.title,
          content: card.content,
          ...(card.details ? { details: card.details } : {}),
          symbols: card.symbols,
          citations,
        });
        assert.equal(fs.existsSync(saved.md_abs_path), true);
      }
      assert.ok(
        citedCount >= 2,
        `Expected >= 2 cards with verified disk citations, got ${citedCount}`,
      );
    } finally {
      db.close();
    }
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test("Smoke: eval-ctxbench.ts --dry-run 4-arm benchmark beats static_context_file on meanInputTokens with passRate === 1", () => {
  const stdout = execFileSync(
    process.execPath,
    [EVAL_CTXBENCH_SCRIPT, "--dry-run"],
    {
      cwd: REPO_ROOT,
      encoding: "utf8",
      timeout: 90000,
    },
  );

  const mdIdx = stdout.indexOf("## 4-Arm CTXbench Cost & Guardrail Summary");
  assert.ok(mdIdx > 0, "Expected 4-arm CTXbench Markdown summary in stdout");

  const jsonPart = stdout.slice(0, mdIdx).trim();
  const mdPart = stdout.slice(mdIdx);
  const report = JSON.parse(jsonPart) as CtxBenchEvalReport;

  assert.equal(report.version, 1);
  assert.equal(report.mode, "dry-run");
  assert.equal(report.backend, "local");
  assert.deepEqual(report.activeArms, [...CTXBENCH_ARM_ORDER]);
  assert.equal(report.instanceCount, 2);
  assert.equal(report.runs.length, 8);

  for (const arm of CTXBENCH_ARM_ORDER) {
    const s = report.arms[arm];
    assert.ok(s, `Missing summary for arm ${arm}`);
    assert.equal(s.instancesTotal, 2);
    assert.ok(Number.isFinite(s.passRate));
    assert.ok(Number.isFinite(s.firstTryPassRate));
    assert.ok(Number.isFinite(s.emptyPatchRate));
    assert.ok(Number.isFinite(s.medianSteps));
    assert.ok(Number.isFinite(s.meanFailedShellCalls));
    assert.ok(Number.isFinite(s.meanInputTokens));
    assert.ok(Number.isFinite(s.meanUncachedInputTokens));
    assert.ok(Number.isFinite(s.meanOutputTokens));
    assert.ok(Number.isFinite(s.p90OutputTokens));
    assert.ok(Number.isFinite(s.injectionRate));
  }

  // Primary ROI assertions
  const targeted = report.arms.targeted_memory!;
  const staticArm = report.arms.static_context_file!;
  const noneArm = report.arms.none!;
  const shamArm = report.arms.sham_guardrail!;

  assert.equal(targeted.passRate, 1, "targeted_memory must achieve passRate === 1");
  assert.equal(
    targeted.firstTryPassRate,
    1,
    "targeted_memory must achieve firstTryPassRate === 1",
  );
  assert.equal(targeted.emptyPatchRate, 0);
  assert.equal(
    targeted.injectionRate,
    0.5,
    "targeted_memory must inject on guardrail instance and abstain on ordinary fix",
  );
  assert.ok(
    targeted.meanInputTokens < staticArm.meanInputTokens,
    `Expected targeted_memory meanInputTokens (${targeted.meanInputTokens}) < static_context_file (${staticArm.meanInputTokens})`,
  );

  // `none` hits a failed shell call on Instance 1 (firstTryPassRate < 1)
  assert.equal(noneArm.passRate, 1);
  assert.equal(noneArm.firstTryPassRate, 0.5);
  assert.ok(noneArm.meanFailedShellCalls > 0);

  // `sham_guardrail` fails Instance 1 with an empty patch
  assert.equal(shamArm.passRate, 0.5);
  assert.equal(shamArm.emptyPatchRate, 0.5);

  // Verify per-instance injection & abstention behavior
  const inst1Targeted = report.runs.find(
    (r) =>
      r.instanceId === "synthetic__acme-config-001" &&
      r.arm === "targeted_memory",
  );
  const inst2Targeted = report.runs.find(
    (r) =>
      r.instanceId === "synthetic__acme-clamp-002" &&
      r.arm === "targeted_memory",
  );
  assert.ok(inst1Targeted);
  assert.ok(inst2Targeted);
  assert.equal(inst1Targeted.turn0Injected, true);
  assert.equal(inst1Targeted.passed, true);
  assert.equal(inst1Targeted.firstTryPass, true);
  assert.equal(inst1Targeted.isEmptyPatch, false);
  assert.ok(inst1Targeted.patchLinesChanged > 0);
  assert.ok(inst1Targeted.seededCardsCount >= 5);

  assert.equal(inst2Targeted.turn0Injected, false);
  assert.equal(inst2Targeted.jitInjected, false);
  assert.equal(inst2Targeted.memoryInjected, false);
  assert.equal(inst2Targeted.passed, true);
  assert.equal(inst2Targeted.firstTryPass, true);

  // Paired deltas
  assert.ok(report.targeted_vs_static_context_delta);
  assert.ok(report.targeted_vs_none_delta);
  assert.ok(report.targeted_vs_sham_delta);
  assert.ok(report.targeted_vs_static_context_delta.meanInputTokens < 0);
  assert.ok(report.targeted_vs_none_delta.firstTryPassRate > 0);
  assert.ok(report.targeted_vs_sham_delta.passRate > 0);

  // Markdown summary contains all 4 arms and all 3 deltas
  assert.ok(mdPart.includes("`none`"));
  assert.ok(mdPart.includes("`static_context_file`"));
  assert.ok(mdPart.includes("`sham_guardrail`"));
  assert.ok(mdPart.includes("`targeted_memory`"));
  assert.ok(mdPart.includes("targeted_vs_static_context_delta"));
  assert.ok(mdPart.includes("targeted_vs_none_delta"));
  assert.ok(mdPart.includes("targeted_vs_sham_delta"));
});

test("Regressions: clean HEAD after context removal, .cursorrules promotion, multi-hunk patch, fenced block, URL norm & live classifier/calibration guards", async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-ctx-reg-"));
  try {
    // 1. Zero HEAD:AGENTS.md / git diff leakage & .cursorrules promotion
    const originAgents = path.join(tmpRoot, "origin-agents");
    fs.mkdirSync(path.join(originAgents, "src"), { recursive: true });
    runGit(["-c", "init.defaultBranch=main", "init"], originAgents);
    fs.writeFileSync(
      path.join(originAgents, "AGENTS.md"),
      "# AGENTS.md\n\n## Strict Checks\n- Always run `node scripts/check.mjs --strict` before committing edits to `src/index.mjs`.\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(originAgents, "src", "index.mjs"),
      "export const ok = true;\n",
      "utf8",
    );
    runGit(["add", "-A"], originAgents);
    runGit(
      [
        "-c",
        "user.name=dev",
        "-c",
        "user.email=dev@local",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "fix: add strict check guidance for src/index.mjs",
      ],
      originAgents,
    );
    const agentsBaseSha = runGit(["rev-parse", "HEAD"], originAgents).trim();
    const agentsMirror = ensureBareMirror({
      baseRepo: "acme/agents-leak",
      baseSha: agentsBaseSha,
      repoCacheDir: path.join(tmpRoot, "cache"),
      sourceUrlOverride: originAgents,
    });

    for (const preserve of [false, true]) {
      for (const arm of ["none", "targeted_memory"] as const) {
        const dir = path.join(tmpRoot, `agents-${arm}-${preserve}`);
        materializeLeakFreeCheckout({
          mirrorDir: agentsMirror,
          baseSha: agentsBaseSha,
          targetDir: dir,
          preservePreBaseHistory: preserve,
        });
        const discovered = discoverContextFiles(dir);
        assert.deepEqual(discovered.files, ["AGENTS.md"]);
        const prep = prepareArmWorkspaceContext({
          repoRoot: dir,
          arm,
          discovered,
          preservePreBaseHistory: preserve,
        });
        if (arm === "targeted_memory" && preserve) {
          assert.ok(prep.preBaseGitLog.includes("strict check guidance"));
        }
        assert.equal(fs.existsSync(path.join(dir, "AGENTS.md")), false);
        assert.equal(runGit(["status", "--porcelain"], dir).trim(), "");
        assert.equal(runGit(["diff", "HEAD"], dir).trim(), "");
        assert.throws(() => runGit(["show", "HEAD:AGENTS.md"], dir));
      }
    }

    // .cursorrules promotion on static_context_file arm
    const originCursor = path.join(tmpRoot, "origin-cursor");
    fs.mkdirSync(originCursor, { recursive: true });
    runGit(["-c", "init.defaultBranch=main", "init"], originCursor);
    const cursorContent =
      "When modifying `app.py`: run `pytest -q` instead of bare `pytest`.\n";
    fs.writeFileSync(path.join(originCursor, ".cursorrules"), cursorContent, "utf8");
    runGit(["add", "-A"], originCursor);
    runGit(
      [
        "-c",
        "user.name=dev",
        "-c",
        "user.email=dev@local",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "add cursorrules",
      ],
      originCursor,
    );
    const cursorSha = runGit(["rev-parse", "HEAD"], originCursor).trim();
    const cursorMirror = ensureBareMirror({
      baseRepo: "acme/cursor-repo",
      baseSha: cursorSha,
      repoCacheDir: path.join(tmpRoot, "cache"),
      sourceUrlOverride: originCursor,
    });
    const cursorCheckout = path.join(tmpRoot, "cursor-static");
    materializeLeakFreeCheckout({
      mirrorDir: cursorMirror,
      baseSha: cursorSha,
      targetDir: cursorCheckout,
      preservePreBaseHistory: false,
    });
    const cursorDiscovered = discoverContextFiles(cursorCheckout);
    assert.deepEqual(cursorDiscovered.files, [".cursorrules"]);
    prepareArmWorkspaceContext({
      repoRoot: cursorCheckout,
      arm: "static_context_file",
      discovered: cursorDiscovered,
      preservePreBaseHistory: false,
    });
    assert.equal(
      fs
        .readFileSync(path.join(cursorCheckout, "AGENTS.md"), "utf8")
        .replaceAll("\r\n", "\n"),
      cursorContent,
    );
    assert.equal(runGit(["status", "--porcelain"], cursorCheckout).trim(), "");

    // 2. Accurate multi-hunk measureGitPatch
    const patchRepo = path.join(tmpRoot, "patch-repo");
    fs.mkdirSync(patchRepo, { recursive: true });
    runGit(["-c", "init.defaultBranch=main", "init"], patchRepo);
    const originalLines = Array.from(
      { length: 200 },
      (_, idx) => `export const line_${idx + 1} = ${idx + 1};`,
    );
    const bigFile = path.join(patchRepo, "big.mjs");
    fs.writeFileSync(bigFile, `${originalLines.join("\n")}\n`, "utf8");
    runGit(["add", "-A"], patchRepo);
    runGit(
      [
        "-c",
        "user.name=dev",
        "-c",
        "user.email=dev@local",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "initial 200-line file",
      ],
      patchRepo,
    );
    assert.deepEqual(measureGitPatch(patchRepo), {
      patchLinesChanged: 0,
      isEmptyPatch: true,
    });
    const editedLines = [...originalLines];
    editedLines[4] = "export const line_5 = 500;";
    editedLines[194] = "export const line_195 = 19500;";
    fs.writeFileSync(bigFile, `${editedLines.join("\n")}\n`, "utf8");
    assert.deepEqual(measureGitPatch(patchRepo), {
      patchLinesChanged: 4,
      isEmptyPatch: false,
    });
    fs.writeFileSync(
      path.join(patchRepo, "extra.mjs"),
      "export const a = 1;\nexport const b = 2;\nexport const c = 3;\n",
      "utf8",
    );
    assert.deepEqual(measureGitPatch(patchRepo), {
      patchLinesChanged: 7,
      isEmptyPatch: false,
    });

    // 3. Prose intro + blank line + fenced code block stays in one card
    const fenceRepo = path.join(tmpRoot, "fence-repo");
    fs.mkdirSync(path.join(fenceRepo, "scripts"), { recursive: true });
    fs.writeFileSync(
      path.join(fenceRepo, "scripts", "check.mjs"),
      "console.log('ok');\n",
      "utf8",
    );
    const fenceCards = decomposeContextFilesToCards(fenceRepo, {
      "AGENTS.md": [
        "# AGENTS.md",
        "",
        "## Release Gate",
        "Always run strict migrations check before release:",
        "",
        "```bash",
        "node scripts/check.mjs --migrations",
        "```",
      ].join("\n"),
    });
    assert.equal(fenceCards.length, 1);
    assert.ok(fenceCards[0]!.content.includes("Always run strict migrations check before release:"));
    assert.ok(fenceCards[0]!.content.includes("scripts/check.mjs --migrations"));
    assert.equal(validateMemoryContent(fenceCards[0]!.content, fenceCards[0]!.details).ok, true);

    // 4. resolveBaseRepoRemoteUrl normalization
    assert.equal(
      resolveBaseRepoRemoteUrl("pallets/flask"),
      "https://github.com/pallets/flask.git",
    );
    assert.equal(
      resolveBaseRepoRemoteUrl("pallets/flask.git"),
      "https://github.com/pallets/flask.git",
    );
    assert.equal(
      resolveBaseRepoRemoteUrl("https://github.com/pallets/flask.git"),
      "https://github.com/pallets/flask.git",
    );
    assert.throws(() => resolveBaseRepoRemoteUrl("not-a-repo"), /Invalid base_repo/);

    // 5. Live classifier guard & explicit --calibration validation
    const emptyAgentDir = path.join(tmpRoot, "empty-agent");
    fs.mkdirSync(emptyAgentDir, { recursive: true });
    assert.throws(
      () =>
        resolveLiveClassifierModelSpec({
          dryRun: false,
          userAgentDir: emptyAgentDir,
          needsTargetedArm: true,
        }),
      /Live targeted_memory arm requires --classifier/,
    );

    const missingCalPath = path.join(tmpRoot, "does-not-exist.json");
    assert.throws(
      () => loadExplicitCalibration(missingCalPath, null),
      /Calibration file not found/,
    );

    const badCalPath = path.join(tmpRoot, "bad-cal.json");
    fs.writeFileSync(
      badCalPath,
      JSON.stringify({
        provider: "live-cls",
        model: "cls-1",
        promptSchemaHash: "wrong-hash",
        gateThreshold: 0.5,
        candidateThreshold: 0.5,
        auroc: 0.9,
        conformalTurnRiskBound: 0.02,
      }),
      "utf8",
    );
    assert.throws(
      () => loadExplicitCalibration(badCalPath, null),
      /promptSchemaHash mismatch/,
    );

    const validCalPath = path.join(tmpRoot, "valid-cal.json");
    fs.writeFileSync(
      validCalPath,
      JSON.stringify({
        provider: "live-cls",
        model: "cls-1",
        promptSchemaHash: PROMPT_SCHEMA_HASH,
        alpha: 0.05,
        nNegTurns: 50,
        nPosTurns: 20,
        gateThreshold: 0.61,
        candidateThreshold: 0.68,
        auroc: 0.92,
        empiricalTurnFwer: 0.02,
        conformalTurnRiskBound: 0.039,
        turnRecallAtThreshold: 0.9,
        calibratedAt: "2026-01-01T00:00:00.000Z",
      }),
      "utf8",
    );
    assert.throws(
      () =>
        loadExplicitCalibration(validCalPath, {
          provider: "other-cls",
          id: "cls-2",
          api: "typesafe-system-one",
        }),
      /model mismatch/,
    );

    const dummyDataset = path.join(tmpRoot, "dataset.jsonl");
    fs.writeFileSync(
      dummyDataset,
      JSON.stringify({
        instance_id: "org__repo-1",
        repo: "org/repo",
        base_repo: "org/repo",
        base_sha: "abc1234",
        docker_image: "",
        problem_description: "Fix bug",
        setup_commands: [],
        test_file_names: [],
        test_file_contents: [],
        test_commands: ["echo ok"],
        test_file_runner: "",
      }) + "\n",
      "utf8",
    );
    await assert.rejects(
      () =>
        runCtxBenchEval({
          dryRun: false,
          dataset: dummyDataset,
          model: "openai/gpt-4.1",
          calibration: badCalPath,
          arms: ["targeted_memory"],
          preservePreBaseHistory: false,
          maxToolCalls: 10,
          timeoutSec: 30,
          jsonOnly: false,
          help: false,
        }),
      /promptSchemaHash mismatch/,
    );
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
