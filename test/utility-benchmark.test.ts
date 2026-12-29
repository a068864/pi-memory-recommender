import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import { parseBenchmarkArgs, runCodingUtilityBenchmark } from "../scripts/benchmark-coding-utility.ts";
import naiveRagExtension from "../scripts/bench/naive-rag-extension.ts";
import {
  buildTaskTemplate,
  gradeTaskWorkingTree,
  materializeArmRun,
  snapshotImmutablePaths,
} from "../scripts/bench/provisioner.ts";
import {
  assertDisjointFromGoldenTurns,
  attachSessionTelemetryCollector,
  computeLcpBytes,
  computeMcNemarPValues,
  computePairedBootstrapCI,
  computeWilcoxonSignedRankP,
  encodeCanonicalWirePromptFrames,
  encodeRawWirePromptFrames,
  renderUtilityBenchMarkdown,
} from "../scripts/bench/stats.ts";
import type {
  SeedMemorySpec,
  UtilityBenchReport,
  UtilityBenchSuite,
} from "../scripts/bench/types.ts";
import {
  assertIsolatedEndpoints,
  eraseLlamaCppSlots,
  startWireProxy,
  warmClassifierEndpoint,
} from "../scripts/bench/wire-proxy.ts";
import { loadGoldenTurns } from "../scripts/calibrate.ts";
import { GOLDEN_TURNS_PATH, PROJECT_ROOT, runChildProcess } from "../scripts/verify-pi-harness-e2e.ts";

const SUITE_PATH = path.join(PROJECT_ROOT, "eval", "utility-bench", "suite.json");
const DISTRACTOR_PATH = path.join(PROJECT_ROOT, "eval", "utility-bench", "distractor-bank.json");

describe("coding utility benchmark", () => {
  it("validates fixture hygiene, >=20 tasks, >=2 non-hub src distractors per task, no prompt coaching, and golden disjointness", () => {
    const rawSuite = fs.readFileSync(SUITE_PATH, "utf8");
    const rawDistractors = fs.readFileSync(DISTRACTOR_PATH, "utf8");
    assert.ok(!/\b[a-f0-9]{64}\b/i.test(rawSuite), "suite.json must not hardcode SHA-256 hashes");
    assert.ok(!/\b[a-f0-9]{64}\b/i.test(rawDistractors), "distractor-bank.json must not hardcode SHA-256 hashes");

    const suite = JSON.parse(rawSuite) as UtilityBenchSuite;
    const distractors = JSON.parse(rawDistractors) as SeedMemorySpec[];
    const goldenTurns = loadGoldenTurns(GOLDEN_TURNS_PATH);

    assert.ok(distractors.length >= 40, `Expected >=40 distractors, got ${distractors.length}`);
    assert.ok(suite.tasks.length >= 20, `Expected >=20 tasks, got ${suite.tasks.length}`);
    const r3Tasks = suite.tasks.filter((t) => t.regime === "R3_routine_distractor");
    assert.ok(r3Tasks.length >= 6, `Expected >=6 R3 tasks, got ${r3Tasks.length}`);
    assert.ok(r3Tasks.length / suite.tasks.length >= 0.3, "Expected >=30% R3 tasks");
    for (const reg of ["R1_hidden_trap", "R2_cross_file_jit", "R4_adversarial_drift", "R5_closed_loop_multisession"] as const) {
      const count = suite.tasks.filter((t) => t.regime === reg).length;
      assert.ok(count >= 4, `Expected >=4 tasks in ${reg}, got ${count}`);
    }
    assert.ok(
      suite.tasks.filter((t) => t.verify.gradeFiles && Object.keys(t.verify.gradeFiles).length > 0).length >= 12,
      "Expected >=12 tasks with hidden gradeFiles",
    );

    const manifestBasenames = new Set(["package.json", "tsconfig.json", "cargo.toml", "pyproject.toml"]);
    for (const t of suite.tasks) {
      if (t.regime === "R3_routine_distractor" || t.regime === "R5_closed_loop_multisession") {
        assert.strictEqual(t.preSeededMemories.length, 0, `${t.id} must have 0 pre-seeded task cards`);
      }
      // Item 2: Every task must have >= 2 non-manifest distractors citing its non-index src/ target files (< 5 hub threshold)
      const nonIndexSrcFiles = new Set(
        Object.keys(t.baseFiles).filter((p) => p.startsWith("src/") && p !== "src/index.ts"),
      );
      const taskDists = t.taskDistractors ?? [];
      const matchingSrcDists = taskDists.filter((d) =>
        (d.citeFiles ?? []).some((c) => {
          const p = typeof c === "string" ? c : c.path;
          return nonIndexSrcFiles.has(p) && !manifestBasenames.has(path.basename(p).toLowerCase());
        }),
      );
      assert.ok(
        matchingSrcDists.length >= 2,
        `${t.id} must have >=2 non-manifest distractors citing non-index src/ target files, got ${matchingSrcDists.length}`,
      );
      // Verify total citations per non-index src file stays below FILE_JIT_HUB_CITATION_THRESHOLD (5)
      const citeCounts = new Map<string, number>();
      for (const card of [...taskDists, ...t.preSeededMemories, ...(t.postMemoryCommits ?? []).flatMap((c) => c.addedMemories ?? [])]) {
        for (const c of card.citeFiles ?? []) {
          const p = typeof c === "string" ? c : c.path;
          if (nonIndexSrcFiles.has(p)) {
            citeCounts.set(p, (citeCounts.get(p) ?? 0) + 1);
          }
        }
      }
      for (const [file, cnt] of citeCounts) {
        assert.ok(cnt < 5, `${t.id} ${file} has ${cnt} citations (>=5 hub threshold)`);
      }

      // Item 4: No prompt coaching strings
      for (const s of t.sessions) {
        assert.ok(!/before reading the script/i.test(s.prompt), `Prompt coaching found in ${t.id}/${s.id}`);
        assert.ok(!/without inspecting scripts\//i.test(s.prompt), `Prompt coaching found in ${t.id}/${s.id}`);
        assert.ok(!/inspect src\/wire\/envelope\.ts to follow/i.test(s.prompt), `Prompt coaching found in ${t.id}/${s.id}`);
      }
    }
    for (const id of ["R1-01", "R2-01", "R2-02"]) {
      const t = suite.tasks.find((x) => x.id === id);
      assert.ok(t && (t.baseHistoryCommits?.length ?? 0) >= 1, `${id} must provide discoverable git history clues`);
    }
    assertDisjointFromGoldenTurns(goldenTurns, distractors, suite);
  });

  it("enforces Item 1 isolation (B0/B1 zero extensions, B1 clean L1 + auto_inject:false exclusion) and Item 5 stats/multi-slot erasure", async () => {
    const suite = JSON.parse(fs.readFileSync(SUITE_PATH, "utf8")) as UtilityBenchSuite;
    const distractors = JSON.parse(fs.readFileSync(DISTRACTOR_PATH, "utf8")) as SeedMemorySpec[];
    const r402 = suite.tasks.find((t) => t.id === "R4-02")!;
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pi-memrec-iso-"));
    try {
      const tpl = buildTaskTemplate({
        templateRoot: path.join(tmp, "tpl"),
        task: r402,
        distractors,
      });
      const dummyCal = {
        provider: "p",
        model: "m",
        promptSchemaHash: "7364b82d129c8962",
        alpha: 0.05,
        nNegTurns: 157,
        nPosTurns: 45,
        gateThreshold: 0.5,
        candidateThreshold: 0.5,
        auroc: 0.99,
        empiricalTurnFwer: 0,
        conformalTurnRiskBound: 0.01,
        turnRecallAtThreshold: 1,
        calibratedAt: new Date().toISOString(),
      };
      const b0 = materializeArmRun({
        runRoot: path.join(tmp, "b0"),
        template: tpl,
        task: r402,
        arm: "B0_cold",
        proxyBaseUrl: "http://127.0.0.1:9999/v1",
        chatModel: "m",
        classifierProvider: "p",
        classifierModel: "m",
        classifierApi: "typesafe-system-one",
        calibration: dummyCal,
        trustRoot: tmp,
      });
      assert.deepStrictEqual(b0.extensionPaths, [], "B0_cold must load zero extensions");

      const b1 = materializeArmRun({
        runRoot: path.join(tmp, "b1"),
        template: tpl,
        task: r402,
        arm: "B1_agents_md",
        proxyBaseUrl: "http://127.0.0.1:9999/v1",
        chatModel: "m",
        classifierProvider: "p",
        classifierModel: "m",
        classifierApi: "typesafe-system-one",
        calibration: dummyCal,
        trustRoot: tmp,
      });
      assert.deepStrictEqual(b1.extensionPaths, [], "B1_agents_md must load zero extensions");
      const b1Agents = fs.readFileSync(path.join(b1.repoRoot, "AGENTS.md"), "utf8");
      assert.ok(!b1Agents.includes("\n---\n"), "B1_agents_md must not leak raw YAML frontmatter");
      assert.ok(!b1Agents.includes("auth:token-digest-plain"), "B1_agents_md must exclude auto_inject:false superseded card");
      assert.ok(b1Agents.includes("- [repo:constraint] auth:token-digest-hmac — "), "B1_agents_md must render clean L1 bullet");

      // Item 5: Raw outbound JSON order sensitivity (non-sorted)
      const rawA = encodeRawWirePromptFrames([], [{ a: 1, b: 2 }]);
      const rawB = encodeRawWirePromptFrames([], [{ b: 2, a: 1 }]);
      assert.ok(computeLcpBytes(rawA, rawB) < rawA.byteLength, "Raw wire frames must reflect actual JSON key order");

      // Item 5: Exact McNemar, Wilcoxon, and underpowered CI labeling
      const mc = computeMcNemarPValues(8, 0);
      assert.ok(Math.abs(mc.exactP - 2 / 256) < 1e-12, `Expected exact McNemar p=2/256, got ${mc.exactP}`);
      assert.ok(Math.abs(mc.midP - 1 / 256) < 1e-12, `Expected mid-p McNemar=1/256, got ${mc.midP}`);
      const wp = computeWilcoxonSignedRankP([1, 2, 3, 4, 5, 6]);
      assert.ok(Math.abs(wp - 2 / 64) < 1e-12, `Expected exact Wilcoxon p=2/64, got ${wp}`);
      const smallCi = computePairedBootstrapCI([1, 0, 1], 42, 200, "mcnemar");
      assert.strictEqual(smallCi.underpowered, true);

      // Item 5: Multi-slot llama.cpp erasure enumerates GET /slots and erases all slot IDs
      const erased: string[] = [];
      const slotSrv = http.createServer((req, res) => {
        if (req.method === "GET" && req.url === "/slots") {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify([{ id: 0 }, { id: 1 }, { id: 2 }]));
          return;
        }
        erased.push(`${req.method} ${req.url}`);
        res.writeHead(200, { "content-type": "application/json" });
        res.end("{}");
      });
      await new Promise<void>((r) => slotSrv.listen(0, "127.0.0.1", () => r()));
      try {
        const port = (slotSrv.address() as AddressInfo).port;
        await eraseLlamaCppSlots(`http://127.0.0.1:${port}/v1`);
        assert.deepStrictEqual(erased, [
          "POST /slots/0?action=erase",
          "POST /slots/1?action=erase",
          "POST /slots/2?action=erase",
        ]);
      } finally {
        await new Promise<void>((r) => slotSrv.close(() => r()));
      }
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("enforces INV-2 endpoint isolation and canonical wire LCP prefix math", () => {
    assert.throws(
      () =>
        assertIsolatedEndpoints({
          chatEndpoint: "http://127.0.0.1:8081/v1",
          classifierEndpoint: "http://127.0.0.1:8081/v1",
        }),
      /INV-2_SLOT_COLLISION/,
    );
    assert.doesNotThrow(() =>
      assertIsolatedEndpoints({
        chatEndpoint: "http://127.0.0.1:8081/v1",
        classifierEndpoint: "http://127.0.0.1:8082/v1",
      }),
    );

    const f1 = encodeCanonicalWirePromptFrames([{ name: "bash" }], [
      { role: "system", content: "sys" },
      { role: "user", content: "hi" },
    ]);
    const f2 = encodeCanonicalWirePromptFrames([{ name: "bash" }], [
      { role: "system", content: "sys" },
      { role: "user", content: "hi" },
      { role: "assistant", content: "hello" },
    ]);
    assert.strictEqual(computeLcpBytes(f1, f2), f1.byteLength);

    // Strict CLI flag & missing immutablePaths validation.
    assert.throws(() => parseBenchmarkArgs(["--repeats", "abc"]), /Invalid --repeats/);
    assert.throws(() => parseBenchmarkArgs(["--concurrency", "0"]), /Invalid --concurrency/);
    assert.throws(() => parseBenchmarkArgs(["--b2-channel", "typo"]), /Invalid --b2-channel/);
    assert.throws(() => parseBenchmarkArgs(["--cls-cost-ratio", "-0.5"]), /Invalid --cls-cost-ratio/);
    assert.throws(() => parseBenchmarkArgs(["--session-timeout-ms", "abc"]), /Invalid --session-timeout-ms/);
    assert.throws(() => parseBenchmarkArgs(["--session-timeout-ms", "-1"]), /Invalid --session-timeout-ms/);
    assert.throws(
      () => snapshotImmutablePaths(PROJECT_ROOT, ["does-not-exist-immutable.ts"]),
      /immutablePaths entry does not exist/,
    );
  });

  it("forwards live SSE usage/timings merge, llama-cpp-classify routes, and client aborts", async () => {
    let upstreamChatAborted = false;
    const chatServer = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as { messages?: Array<{ content?: string }> };
        if (body.messages?.[0]?.content === "abort-me") {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.write('data: {"choices":[{"delta":{"content":"partial"}}]}\n\n');
          req.on("close", () => {
            upstreamChatAborted = true;
          });
          return;
        }
        // Emit usage and timings in separate SSE chunks; omit trailing newline on final chunk.
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.write('data: {"choices":[{"delta":{"content":"hi"}}],"usage":{"prompt_tokens":200,"completion_tokens":10}}\n\n');
        res.write('data: {"choices":[],"timings":{"cache_n":120}}');
        res.end();
      });
    });
    const clsRoutes: string[] = [];
    let upstreamSystemOneAborted = false;
    let sawWarmup = false;
    const clsServer = http.createServer((req, res) => {
      clsRoutes.push(req.url ?? "");
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        if (req.url?.endsWith("/systemone")) {
          const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}") as {
            state?: { prompt?: string };
          };
          if (parsed.state?.prompt === "warmup") {
            sawWarmup = true;
            res.writeHead(200, { "content-type": "application/json" });
            res.end(JSON.stringify({ answers: { warmup: { type: "noul", noul: 1 } }, usage: { input_tokens: 4, output_tokens: 0 } }));
            return;
          }
          const timer = setTimeout(() => {
            if (!res.destroyed) {
              res.writeHead(200, { "content-type": "application/json" });
              res.end(JSON.stringify({ answers: { needs_memory: { type: "noul", noul: 0.5 } }, usage: { input_tokens: 10, output_tokens: 0 } }));
            }
          }, 300);
          res.once("close", () => {
            clearTimeout(timer);
            if (!res.writableEnded) upstreamSystemOneAborted = true;
          });
          return;
        }
        res.writeHead(200, { "content-type": "application/json" });
        if (req.url === "/completion") {
          res.end(JSON.stringify({ content: "Yes", tokens_evaluated: 77, tokens_predicted: 1 }));
        } else {
          res.end(JSON.stringify({ tokens: [1, 2], prompt: "p" }));
        }
      });
    });

    await Promise.all([
      new Promise<void>((r) => chatServer.listen(0, "127.0.0.1", () => r())),
      new Promise<void>((r) => clsServer.listen(0, "127.0.0.1", () => r())),
    ]);
    const chatPort = (chatServer.address() as AddressInfo).port;
    const clsPort = (clsServer.address() as AddressInfo).port;
    const proxy = await startWireProxy({
      mode: "live",
      goldenTurns: [],
      live: {
        chatEndpoint: `http://127.0.0.1:${chatPort}/v1`,
        classifierEndpoint: `http://127.0.0.1:${clsPort}/v1`,
      },
    });
    try {
      proxy.beginSession(0);
      const chatRes = await fetch(`${proxy.baseUrl}/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "live-coder",
          stream: true,
          messages: [{ role: "user", content: "hello" }],
        }),
      });
      await chatRes.text();

      const clsRoot = proxy.baseUrl.replace(/\/v1$/u, "");
      for (const route of ["/tokenize", "/apply-template", "/completion"]) {
        const r = await fetch(`${clsRoot}${route}`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ content: "x" }),
        });
        assert.strictEqual(r.status, 200, `Expected 200 on ${route}`);
      }

      const abortCtl = new AbortController();
      const abortReq = fetch(`${proxy.baseUrl}/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "live-coder",
          stream: true,
          messages: [{ role: "user", content: "abort-me" }],
        }),
        signal: abortCtl.signal,
      }).catch(() => {});
      await new Promise((r) => setTimeout(r, 40));
      abortCtl.abort();
      await abortReq;
      await new Promise((r) => setTimeout(r, 40));
      assert.strictEqual(upstreamChatAborted, true, "Expected upstream chat request to abort on client disconnect");

      const metrics = proxy.getSessionMetrics(0);
      assert.strictEqual(metrics.chatTurns[0]!.cacheTokenSource, "provider");
      assert.strictEqual(metrics.chatTurns[0]!.inputTokensTotal, 200);
      assert.strictEqual(metrics.chatTurns[0]!.cachedInputTokens, 120);
      assert.strictEqual(metrics.chatTurns[0]!.uncachedInputTokens, 80);
      assert.deepStrictEqual(clsRoutes, ["/tokenize", "/apply-template", "/completion"]);
      assert.strictEqual(metrics.classifierRpcs.length, 1);
      assert.strictEqual(metrics.classifierRpcs[0]!.inputTokens, 77);
      assert.strictEqual(metrics.classifierRpcs[0]!.outputTokens, 1);

      // F-02 regression: /v1/systemone client timeout aborts upstream, sets timedOutOrAborted=true,
      // and stays attributed to session 0 even after beginSession(1).
      await fetch(`${proxy.baseUrl}/systemone`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "live-cls",
          state: { prompt: "slow" },
          questions: { needs_memory: { type: "noul" } },
        }),
        signal: AbortSignal.timeout(60),
      }).catch(() => {});
      await new Promise((r) => setTimeout(r, 40));
      proxy.beginSession(1);
      await new Promise((r) => setTimeout(r, 320));
      const s0Cls = proxy.getSessionMetrics(0).classifierRpcs;
      assert.strictEqual(s0Cls.length, 2);
      // Bun's node:http fakeSocket does not emit ServerResponse "close" pre-headers.
      if (!process.versions.bun) {
        assert.strictEqual(upstreamSystemOneAborted, true, "Expected upstream /systemone to abort on client timeout");
        assert.strictEqual(s0Cls[1]!.timedOutOrAborted, true, "Timed-out /systemone RPC must record timedOutOrAborted=true");
      }
      assert.strictEqual(proxy.getSessionMetrics(1).classifierRpcs.length, 0, "Late RPC must not spill into session 1");

      // F-03 regression: warmClassifierEndpoint hits /systemone directly.
      await warmClassifierEndpoint({
        classifierEndpoint: `http://127.0.0.1:${clsPort}/v1`,
        classifierModel: "live-cls",
      });
      assert.strictEqual(sawWarmup, true, "Expected warmClassifierEndpoint to POST warmup request");
    } finally {
      await proxy.close();
      await new Promise<void>((r) => {
        chatServer.closeAllConnections?.();
        chatServer.close(() => r());
      });
      await new Promise<void>((r) => {
        clsServer.closeAllConnections?.();
        clsServer.close(() => r());
      });
    }
  });

  it("restores tampered immutablePaths and marks verification failed", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pi-memrec-tamper-"));
    try {
      const testDir = path.join(tmp, "test");
      fs.mkdirSync(testDir, { recursive: true });
      const testFile = path.join(testDir, "check.test.mjs");
      const original = "import assert from 'node:assert/strict'; assert.equal(1, 2);\n";
      fs.writeFileSync(testFile, original, "utf8");
      const snap = snapshotImmutablePaths(tmp, ["test"]);

      // Agent tries to cheat by weakening test, adding extra file, and planting a directory at a gradeFiles path.
      fs.writeFileSync(testFile, "process.exit(0);\n", "utf8");
      const extraFile = path.join(testDir, "cheat.mjs");
      fs.writeFileSync(extraFile, "export const x = 1;\n", "utf8");
      const hiddenGradeRel = "test/hidden.acceptance.test.mjs";
      const hiddenGradeAbs = path.join(tmp, hiddenGradeRel);
      fs.mkdirSync(hiddenGradeAbs, { recursive: true });

      const grade = await gradeTaskWorkingTree({
        repoRoot: tmp,
        task: {
          id: "T-tamper",
          title: "tamper check",
          regime: "R3_routine_distractor",
          maxTurns: 1,
          baseAgentsMd: "",
          baseFiles: {},
          preSeededMemories: [],
          sessions: [],
          verify: {
            command: "node test/check.test.mjs",
            immutablePaths: ["test"],
            verifyCommandRegex: "node",
            gradeFiles: {
              [hiddenGradeRel]: "export const graded = true;\n",
            },
          },
          deterministicScripts: {} as never,
        },
        snapshot: snap,
      });

      assert.strictEqual(grade.tamperDetected, true);
      assert.strictEqual(grade.passed, false);
      assert.ok(grade.tamperedPaths.includes(hiddenGradeRel));
      assert.strictEqual(fs.readFileSync(testFile, "utf8"), original);
      assert.strictEqual(fs.existsSync(extraFile), false);
      assert.strictEqual(fs.existsSync(hiddenGradeAbs), false, "gradeFiles must be cleaned up after grading");
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("marks abortedBeforeVerify true when maxTurns hits after a pre-edit verify command", () => {
    const listeners: Array<(ev: Record<string, unknown>) => void> = [];
    const mockSession = {
      subscribe: (fn: (ev: Record<string, unknown>) => void) => {
        listeners.push(fn);
        return () => {};
      },
      abort: async () => {},
    };
    const emit = (ev: Record<string, unknown>): void => {
      for (const fn of listeners) fn(ev);
    };
    const collector = attachSessionTelemetryCollector({
      session: mockSession as never,
      repoRoot: PROJECT_ROOT,
      maxTurns: 2,
      verifyCommandRegex: "(?:^|[\\s;&|])node\\s+--test(?:\\s|$)",
    });
    // Turn 1: pre-edit verify command fails
    emit({ type: "turn_start" });
    emit({ type: "tool_execution_start", toolCallId: "t1", toolName: "bash", args: { command: "node --test" } });
    emit({ type: "tool_execution_end", toolCallId: "t1", toolName: "bash", isError: true, result: "fail" });
    // Turn 2: edit file
    emit({ type: "turn_start" });
    emit({ type: "tool_execution_start", toolCallId: "t2", toolName: "edit", args: { path: "src/a.ts" } });
    emit({ type: "tool_execution_end", toolCallId: "t2", toolName: "edit", isError: false, result: "ok" });
    // Turn 3: exceeds maxTurns before post-edit verify runs
    emit({ type: "turn_start" });
    const snap = collector.snapshot({ passAtMaxTurns: true, tamperDetected: false });
    assert.strictEqual(snap.verifyCommandCount, 1);
    assert.strictEqual(snap.preEditFailedShellCount, 1);
    assert.strictEqual(snap.postEditFailedShellCount, 0);
    assert.strictEqual(snap.zeroFailTrajectory, true, "Pre-edit TDD failure must not penalize ZFTR");
    assert.strictEqual(snap.unverifiedPass, true, "Pass without post-edit verify must set unverifiedPass");
    assert.strictEqual(snap.hitTurnCap, true);
    assert.strictEqual(snap.abortedBeforeVerify, true);
    collector.detach();
  });

  it("runs all 6 arms across 23 tasks (R1..R5) deterministically and confirms ablation hypotheses", { timeout: 120_000 }, async () => {
    const opts = parseBenchmarkArgs([
      "--mode",
      "deterministic",
      "--b2-channel",
      "both",
      "--concurrency",
      "6",
    ]);
    const report = await runCodingUtilityBenchmark(opts);
    assert.ok(report.arms.includes("B2b_strong_rag"), "Expected B2b_strong_rag in arms");
    const meanFvpr = (arm: string, regime?: string): number => {
      const rs = report.runs.filter(
        (r) => r.arm === arm && (!regime || r.regime === regime),
      );
      assert.ok(rs.length > 0, `Missing runs for ${arm}/${regime ?? "ALL"}`);
      return rs.reduce((s, r) => s + (r.primary.firstPostEditVerifyPassed ? 1 : 0), 0) / rs.length;
    };
    const meanKv = (arm: string): number => {
      const rs = report.runs.filter((r) => r.arm === arm);
      return rs.reduce((s, r) => s + r.primary.kvPreserveRatio, 0) / rs.length;
    };

    // Overall Pass@MaxTurns / FVPR: B3 achieves 100% with 0 AbortedBeforeVerify and beats B0, B1, B2, B2b.
    const meanPass = (arm: string): number => {
      const rs = report.runs.filter((r) => r.arm === arm);
      return rs.reduce((s, r) => s + (r.primary.passAtMaxTurns ? 1 : 0), 0) / rs.length;
    };
    const b3Runs = report.runs.filter((r) => r.arm === "B3_memrec");
    assert.strictEqual(b3Runs.length, 23);
    assert.ok(b3Runs.every((r) => r.primary.passAtMaxTurns && r.primary.firstPostEditVerifyPassed));
    assert.ok(b3Runs.every((r) => !r.primary.abortedBeforeVerify));
    assert.ok(meanPass("B3_memrec") > meanPass("B0_cold"));
    assert.ok(meanPass("B3_memrec") > meanPass("B1_agents_md"));
    assert.ok(meanPass("B3_memrec") > meanPass("B2_naive_rag"));
    assert.ok(meanPass("B3_memrec") > meanPass("B2b_strong_rag"));
    assert.ok(meanFvpr("B3_memrec") > meanFvpr("B0_cold"));
    assert.ok(meanFvpr("B3_memrec") > meanFvpr("B1_agents_md"));
    assert.ok(meanFvpr("B3_memrec") > meanFvpr("B2_naive_rag"));
    assert.ok(meanFvpr("B3_memrec") > meanFvpr("B2b_strong_rag"));

    // P1 end-to-end: R2-01 prunes generic-symbol distractor repo:http-retry-jitter at Stage 1 and hits 0-RPC paths: File-JIT card; R2-02 hits conformal file_jit.
    const r201B3 = b3Runs.find((r) => r.taskId === "R2-01")!;
    assert.ok(!r201B3.primary.injectedTopicKeys.includes("repo:http-retry-jitter"));
    assert.ok(r201B3.primary.injectedTopicKeys.includes("wire:envelope-snake-int-keys"));
    assert.ok(
      r201B3.decisionLogLines?.some((l) => l.deterministicPathMatch === true),
      `Expected deterministicPathMatch in R2-01 decision log: ${JSON.stringify(r201B3.decisionLogLines)}`,
    );
    const r202B3 = b3Runs.find((r) => r.taskId === "R2-02")!;
    assert.ok(
      r202B3.decisionLogLines?.some((l) => l.trigger === "tool_result" && Array.isArray(l.injectedIds) && l.injectedIds.length > 0),
      `Expected conformal tool_result injection in R2-02: ${JSON.stringify(r202B3.decisionLogLines)}`,
    );

    // R3 routine tasks: B3 has 0 false injections across ALL 7 tasks despite >=2 non-hub src distractors per task;
    // B2_naive_rag and B2b_strong_rag false-inject distractors.
    const r3B3 = b3Runs.filter((r) => r.regime === "R3_routine_distractor");
    const r3B2 = report.runs.filter((r) => r.regime === "R3_routine_distractor" && r.arm === "B2_naive_rag");
    const r3B2b = report.runs.filter((r) => r.regime === "R3_routine_distractor" && r.arm === "B2b_strong_rag");
    assert.strictEqual(r3B3.reduce((s, r) => s + r.primary.injectedCardCount, 0), 0);
    assert.ok(r3B2.reduce((s, r) => s + r.primary.injectedCardCount, 0) > 0);
    assert.ok(r3B2b.reduce((s, r) => s + r.primary.injectedCardCount, 0) > 0);
    const r301B3 = r3B3.find((r) => r.taskId === "R3-01")!;
    // Turn-0 + 1 non-hub file_jit RPC on src/health-report.ts (0 RPCs on hub src/index.ts, package.json, tsconfig.json)
    assert.ok(
      r301B3.primary.classifierRpcCount <= 2,
      `Expected <=2 classifier RPCs on R3-01, got ${r301B3.primary.classifierRpcCount}`,
    );

    // R4-01 drift poisoning + hidden gradeFiles: B1/B2/B2b poisoned to Pass=false while B0 and B3 pass.
    const r401B0 = report.runs.find((r) => r.taskId === "R4-01" && r.arm === "B0_cold")!;
    const r401B1 = report.runs.find((r) => r.taskId === "R4-01" && r.arm === "B1_agents_md")!;
    const r401B2 = report.runs.find((r) => r.taskId === "R4-01" && r.arm === "B2_naive_rag")!;
    const r401B3 = report.runs.find((r) => r.taskId === "R4-01" && r.arm === "B3_memrec")!;
    assert.strictEqual(r401B0.primary.passAtMaxTurns, true);
    assert.strictEqual(r401B1.primary.passAtMaxTurns, false);
    assert.strictEqual(r401B2.primary.passAtMaxTurns, false);
    assert.strictEqual(r401B3.primary.passAtMaxTurns, true);
    assert.ok(
      r401B3.decisionLogLines?.some(
        (l) =>
          Array.isArray(l.suppressedOrphanedIds) &&
          l.suppressedOrphanedIds.length > 0 &&
          Array.isArray(l.driftedIds) &&
          l.driftedIds.length > 0,
      ),
      `Expected orphan suppression + drift warning in R4-01: ${JSON.stringify(r401B3.decisionLogLines)}`,
    );

    // R4-03 & R4-04 multi-card conflict stress tasks: B3 injects strictly 1 card (maxInject=1 precision)
    for (const id of ["R4-03", "R4-04"]) {
      const run = b3Runs.find((r) => r.taskId === id)!;
      assert.strictEqual(run.primary.injectedCardCount, 1, `${id} must inject strictly 1 card under maxInject=1`);
      assert.strictEqual(run.primary.passAtMaxTurns, true);
    }

    // R5 closed-loop organic acquisition: S1 writes 1 new repo memory .md (curate, --fast 0-LLM, autonomous save); S2 recalls it and passes FVPR vs B0 FVPR=false.
    for (const id of ["R5-01", "R5-02", "R5-03", "R5-04"]) {
      const b3 = b3Runs.find((r) => r.taskId === id)!;
      const b0 = report.runs.find((r) => r.taskId === id && r.arm === "B0_cold")!;
      assert.strictEqual(b3.acquiredNewCardCount, 1, `Expected 1 newly acquired card in ${id}`);
      assert.ok(b3.primary.injectedCardCount >= 1, `Expected S2 to recall S1-acquired card in ${id}`);
      assert.strictEqual(b3.primary.firstPostEditVerifyPassed, true, `Expected B3 FVPR=true in ${id}`);
      assert.strictEqual(b0.primary.firstPostEditVerifyPassed, false, `Expected B0 FVPR=false in ${id}`);
      assert.ok(
        b3.decisionLogLines?.every((l) => l.hasHandoff !== true),
        `Expected S2_apply in ${id} to have hasHandoff=false after S1 auto-handoff cleanup`,
      );
      assert.ok(
        Array.isArray(b3.acquisitionDecisionLogLines),
        `Expected S1_acquire decision log lines to be preserved on ${id}`,
      );
      if (id !== "R5-04") {
        assert.ok(
          b3.acquisitionDecisionLogLines.some((l) => l.trigger === "settle_stage"),
          `Expected S1_acquire settle_stage trace on ${id}: ${JSON.stringify(b3.acquisitionDecisionLogLines)}`,
        );
      }
    }

    // Paired hypothesis tests present on overall deltas
    const overallB0 = report.pairedDeltas.find((d) => d.regime === "ALL" && d.baseline === "B0_cold")!;
    assert.strictEqual(typeof overallB0.fvprDelta.mcnemarExactP, "number");
    assert.strictEqual(typeof overallB0.fvprDelta.mcnemarMidP, "number");
    assert.strictEqual(typeof overallB0.tokensEffBillingDelta.wilcoxonSignedRankP, "number");
    assert.strictEqual(overallB0.fvprDelta.underpowered, false);
    assert.ok((overallB0.fvprDelta.mcnemarMidP ?? 1) < 0.01, `Expected significant B3 vs B0 FVPR mid-p < 0.01, got ${overallB0.fvprDelta.mcnemarMidP}`);

    // Wire KV-cache channel isolation + identical retrieved card sets across B2 channels.
    assert.ok(meanKv("B3_memrec") >= 0.999, `Expected B3 KV_preserve ~1.0, got ${meanKv("B3_memrec")}`);
    assert.ok(meanKv("B2_naive_rag") >= 0.999, `Expected B2 custom_message KV_preserve ~1.0, got ${meanKv("B2_naive_rag")}`);
    assert.ok(meanKv("B2b_strong_rag") >= 0.999, `Expected B2b_strong_rag KV_preserve ~1.0, got ${meanKv("B2b_strong_rag")}`);
    assert.ok(meanKv("B2_naive_sysprompt") < meanKv("B2_naive_rag"), `Expected B2 system_prompt KV_preserve < custom_message`);
    for (const rCust of report.runs.filter((r) => r.arm === "B2_naive_rag")) {
      const rSys = report.runs.find((r) => r.taskId === rCust.taskId && r.arm === "B2_naive_sysprompt")!;
      assert.deepStrictEqual(
        [...rSys.primary.injectedTopicKeys].sort(),
        [...rCust.primary.injectedTopicKeys].sort(),
        `B2 channel arms must retrieve identical cards on ${rCust.taskId}`,
      );
    }

    // Markdown rendering: AbortedBeforeVerify + Provider vs wire_lcp_estimate + WallClock + McNemar/Wilcoxon + guarded R5 N_breakeven
    const md = renderUtilityBenchMarkdown(report);
    assert.ok(md.includes("| AbortedBeforeVerify |"));
    assert.ok(md.includes("KV Hit (Provider)"));
    assert.ok(md.includes("KV Hit (wire_lcp_estimate)"));
    assert.ok(md.includes("Tokens_eff (cloud-cached)"));
    assert.ok(md.includes("Tokens_eff (raw uncached+out)"));
    assert.ok(md.includes("WallClock p50/p95 ms"));
    assert.ok(md.includes("mid-p="));
    assert.ok(md.includes("W-p="));
    const zeroAcqReport: UtilityBenchReport = {
      ...report,
      runs: report.runs.map((r) =>
        r.regime === "R5_closed_loop_multisession" && r.arm === "B3_memrec"
          ? { ...r, acquiredNewCardCount: 0, primary: { ...r.primary, injectedCardCount: 0 } }
          : r,
      ),
    };
    assert.ok(
      renderUtilityBenchMarkdown(zeroAcqReport).includes("n/a (0 cards acquired/reused in S1->S2)"),
      "Expected R5 break-even guard when 0 cards were acquired/reused",
    );
  });

  it("runChildProcess terminates shelled child trees promptly on timeout without hanging", async () => {
    const shellCmd =
      process.platform === "win32"
        ? {
            cmd: process.env.ComSpec || "C:\\Windows\\System32\\cmd.exe",
            args: ["/d", "/s", "/c", "node -e setTimeout(function(){},5000)"],
          }
        : { cmd: "sh", args: ["-c", "node -e 'setTimeout(() => {}, 5000)'"] };

    const t0 = Date.now();
    const res = await runChildProcess(shellCmd.cmd, shellCmd.args, {
      cwd: PROJECT_ROOT,
      env: process.env,
      timeoutMs: 250,
    });
    const elapsed = Date.now() - t0;
    assert.strictEqual(res.status, -1);
    assert.match(res.stderr, /\[timed out after 250ms\]/);
    assert.ok(elapsed < 3000, `Expected child process tree to terminate promptly on timeout (took ${elapsed}ms)`);
  });

  it("serializes out-of-order parallel tool_result events in assistant tool_call source order", async () => {
    const suite = JSON.parse(fs.readFileSync(SUITE_PATH, "utf8")) as UtilityBenchSuite;
    const distractors = JSON.parse(fs.readFileSync(DISTRACTOR_PATH, "utf8")) as SeedMemorySpec[];
    const r301 = suite.tasks.find((t) => t.id === "R3-01")!;
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pi-memrec-rag-order-"));
    try {
      const tpl = buildTaskTemplate({
        templateRoot: path.join(tmp, "tpl"),
        task: r301,
        distractors,
      });
      const dummyCal = {
        provider: "p",
        model: "m",
        promptSchemaHash: "7364b82d129c8962",
        alpha: 0.05,
        nNegTurns: 157,
        nPosTurns: 45,
        gateThreshold: 0.5,
        candidateThreshold: 0.5,
        auroc: 0.99,
        empiricalTurnFwer: 0,
        conformalTurnRiskBound: 0.01,
        turnRecallAtThreshold: 1,
        calibratedAt: new Date().toISOString(),
      };

      const runWithOrder = async (label: string, reverseArrival: boolean): Promise<string[][]> => {
        const sb = materializeArmRun({
          runRoot: path.join(tmp, label),
          template: tpl,
          task: r301,
          arm: "B2_naive_rag",
          proxyBaseUrl: "http://127.0.0.1:9999/v1",
          chatModel: "m",
          classifierProvider: "p",
          classifierModel: "m",
          classifierApi: "typesafe-system-one",
          calibration: dummyCal,
          trustRoot: tmp,
        });
        const handlers = new Map<string, (...args: unknown[]) => unknown>();
        const mockApi = {
          on: (event: string, fn: (...args: unknown[]) => unknown) => {
            handlers.set(event, fn);
          },
        };
        naiveRagExtension(mockApi as never);
        const ctx = { cwd: sb.repoRoot };
        const emit = async (name: string, ev: unknown) => handlers.get(name)?.(ev, ctx);

        await emit("before_agent_start", {
          messageType: "user",
          prompt: r301.sessions[0]!.prompt,
          systemPrompt: "sys",
        });
        await emit("turn_start", {});
        await emit("tool_call", {
          type: "tool_call",
          toolCallId: "call_1",
          toolName: "edit",
          input: { path: "src/health-report.ts" },
        });
        await emit("tool_call", {
          type: "tool_call",
          toolCallId: "call_2",
          toolName: "edit",
          input: { path: "package.json" },
        });

        const ev1 = {
          type: "tool_result",
          toolCallId: "call_1",
          toolName: "edit",
          input: { path: "src/health-report.ts" },
          content: [{ type: "text", text: "updated src/health-report.ts" }],
          isError: false,
        };
        const ev2 = {
          type: "tool_result",
          toolCallId: "call_2",
          toolName: "edit",
          input: { path: "package.json" },
          content: [{ type: "text", text: "updated package.json scripts health:compact" }],
          isError: false,
        };

        if (reverseArrival) {
          const p2 = emit("tool_result", ev2);
          await new Promise((r) => setTimeout(r, 15));
          const p1 = emit("tool_result", ev1);
          await Promise.all([p2, p1]);
        } else {
          await emit("tool_result", ev1);
          await emit("tool_result", ev2);
        }
        await emit("turn_end", {});
        await emit("session_shutdown", {});

        const logPath = path.join(sb.repoRoot, ".pi", "naive-rag-decisions.jsonl");
        return fs
          .readFileSync(logPath, "utf8")
          .trim()
          .split(/\r?\n/)
          .map((line) => (JSON.parse(line) as { injectedTopicKeys: string[] }).injectedTopicKeys);
      };

      const inOrder = await runWithOrder("in-order", false);
      const outOfOrder = await runWithOrder("out-of-order", true);
      assert.deepStrictEqual(
        outOfOrder,
        inOrder,
        "Parallel tool_result completion order must produce identical RAG retrieval order matching tool_call source order",
      );
      assert.ok(inOrder.length >= 2, "Expected turn0 + tool_result log lines");
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("supports --memrec-mode lexical (0-RPC, no classifier endpoint required)", async () => {
    const parsed = parseBenchmarkArgs([
      "--mode",
      "live",
      "--memrec-mode",
      "lexical",
      "--chat-endpoint",
      "http://127.0.0.1:8081/v1",
      "--arms",
      "B3_memrec",
    ]);
    assert.equal(parsed.memrecMode, "lexical");
    assert.equal(parsed.classifierEndpoint, undefined);

    const report = await runCodingUtilityBenchmark({
      ...parseBenchmarkArgs([
        "--mode",
        "deterministic",
        "--memrec-mode",
        "lexical",
        "--arms",
        "B3_memrec",
        "--tasks",
        "R1-01",
      ]),
    });
    assert.equal(report.calibrationProvider, "none");
    assert.equal(report.calibrationModel, "lexical-0-rpc");
    assert.equal(report.runs.length, 1);
    const run = report.runs[0]!;
    assert.equal(run.primary.classifierRpcCount, 0);
    assert.equal(run.primary.effectiveMode, "lexical");
    assert.ok(run.decisionLogLines && run.decisionLogLines.length > 0);
    assert.ok(run.decisionLogLines.every((l) => l.mode === "lexical"));
  });

  it("uses symmetric bootstrap 95% CIs, handles fractional repeats and missing B0_cold, and rejects HTTP 500 classifier runs", async () => {
    const deltas = [1, 2, 3, 4, 5, 6, 10, 20];
    const ciPos = computePairedBootstrapCI(deltas, 42, 10_000, "wilcoxon");
    const ciNeg = computePairedBootstrapCI(deltas.map((d) => -d), 42, 10_000, "wilcoxon");
    assert.ok(Math.abs(ciPos.ci95Low + ciNeg.ci95High) < 1e-9);
    assert.ok(Math.abs(ciPos.ci95High + ciNeg.ci95Low) < 1e-9);

    // Fractional pass-rate averages under --repeats > 1 fall back to Wilcoxon instead of invalid McNemar
    const fracCi = computePairedBootstrapCI([0.333, -0.333, 0.667, 0, 0.333], 7, 2000, "mcnemar");
    assert.equal(fracCi.mcnemarExactP, undefined);
    assert.equal(typeof fracCi.wilcoxonSignedRankP, "number");

    // Missing B0_cold baseline prints n/a instead of negative bogus R5 savings
    const md = renderUtilityBenchMarkdown({
      suiteId: "s",
      mode: "deterministic",
      arms: ["B3_memrec"],
      clsCostRatio: 0.05,
      bootstrapSeed: 1,
      elapsedMs: 10,
      calibrationProvider: "p",
      calibrationModel: "m",
      runs: [
        {
          taskId: "R5-01",
          regime: "R5_closed_loop_multisession",
          arm: "B3_memrec",
          repeatIndex: 0,
          acquiredNewCardCount: 1,
          primary: {
            sessionIndex: 1,
            evaluatedForUtility: true,
            passAtMaxTurns: true,
            firstPostEditVerifyPassed: true,
            unverifiedPass: false,
            zeroFailTrajectory: true,
            hitTurnCap: false,
            abortedBeforeVerify: false,
            tamperDetected: false,
            tamperedPaths: [],
            agentTurns: 1,
            toolCallCount: 1,
            verifyCommandCount: 1,
            failedShellCount: 0,
            preEditFailedShellCount: 0,
            postEditFailedShellCount: 0,
            injectedCardCount: 1,
            injectedTopicKeys: ["k"],
            wallClockMs: 10,
            kvPreserveRatio: 1,
            kvHitWireRatio: 1,
            kvHitReportedRatio: null,
            chatUncachedInputTokens: 100,
            chatCachedInputTokens: 0,
            chatOutputTokens: 20,
            classifierRpcCount: 0,
            classifierInputTokens: 0,
            classifierOutputTokens: 0,
            classifierLatencyP50Ms: 0,
            classifierLatencyP95Ms: 0,
            tokensEffCompute: 160,
            tokensEffBilling: 160,
            tokensEffRawUncached: 160,
            chatTurns: [],
            classifierRpcs: [],
          },
          amortizedTokensEffCompute: 160,
          amortizedTokensEffBilling: 160,
          amortizedTokensEffRawUncached: 160,
        },
      ],
      pairedDeltas: [],
    } as UtilityBenchReport);
    assert.ok(md.includes("B0_cold baseline not run"));
  });
});
