import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import { parseBenchmarkArgs, runCodingUtilityBenchmark } from "../scripts/benchmark-coding-utility.ts";
import {
  gradeTaskWorkingTree,
  snapshotImmutablePaths,
} from "../scripts/bench/provisioner.ts";
import {
  assertDisjointFromGoldenTurns,
  attachSessionTelemetryCollector,
  computeLcpBytes,
  encodeCanonicalWirePromptFrames,
  renderUtilityBenchMarkdown,
} from "../scripts/bench/stats.ts";
import type {
  SeedMemorySpec,
  UtilityBenchReport,
  UtilityBenchSuite,
} from "../scripts/bench/types.ts";
import {
  assertIsolatedEndpoints,
  startWireProxy,
  warmClassifierEndpoint,
} from "../scripts/bench/wire-proxy.ts";
import { loadGoldenTurns } from "../scripts/calibrate.ts";
import { GOLDEN_TURNS_PATH, PROJECT_ROOT, runChildProcess } from "../scripts/verify-pi-harness-e2e.ts";

const SUITE_PATH = path.join(PROJECT_ROOT, "eval", "utility-bench", "suite.json");
const DISTRACTOR_PATH = path.join(PROJECT_ROOT, "eval", "utility-bench", "distractor-bank.json");

describe("coding utility benchmark", () => {
  it("validates fixture hygiene, >=40 distractors, >=30% R3, zero hardcoded sha256, and golden disjointness", () => {
    const rawSuite = fs.readFileSync(SUITE_PATH, "utf8");
    const rawDistractors = fs.readFileSync(DISTRACTOR_PATH, "utf8");
    assert.ok(!/\b[a-f0-9]{64}\b/i.test(rawSuite), "suite.json must not hardcode SHA-256 hashes");
    assert.ok(!/\b[a-f0-9]{64}\b/i.test(rawDistractors), "distractor-bank.json must not hardcode SHA-256 hashes");

    const suite = JSON.parse(rawSuite) as UtilityBenchSuite;
    const distractors = JSON.parse(rawDistractors) as SeedMemorySpec[];
    const goldenTurns = loadGoldenTurns(GOLDEN_TURNS_PATH);

    assert.ok(distractors.length >= 40, `Expected >=40 distractors, got ${distractors.length}`);
    assert.ok(suite.tasks.length >= 10, `Expected >=10 tasks, got ${suite.tasks.length}`);
    const r3Tasks = suite.tasks.filter((t) => t.regime === "R3_routine_distractor");
    assert.ok(r3Tasks.length / suite.tasks.length >= 0.3, "Expected >=30% R3 tasks");
    assert.ok(
      suite.tasks.filter((t) => t.verify.gradeFiles && Object.keys(t.verify.gradeFiles).length > 0).length >= 6,
      "Expected >=6 tasks with hidden gradeFiles",
    );
    for (const t of suite.tasks) {
      if (t.regime === "R3_routine_distractor" || t.regime === "R5_closed_loop_multisession") {
        assert.strictEqual(t.preSeededMemories.length, 0, `${t.id} must have 0 pre-seeded task cards`);
      }
    }
    assertDisjointFromGoldenTurns(goldenTurns, distractors, suite);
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
    assert.strictEqual(snap.hitTurnCap, true);
    assert.strictEqual(snap.abortedBeforeVerify, true);
    collector.detach();
  });

  it("runs all 5 arms across R1..R5 deterministically and confirms ablation hypotheses", { timeout: 60_000 }, async () => {
    const opts = parseBenchmarkArgs([
      "--mode",
      "deterministic",
      "--b2-channel",
      "both",
      "--concurrency",
      "4",
    ]);
    const report = await runCodingUtilityBenchmark(opts);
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

    // Overall Pass@MaxTurns / FVPR: B3 achieves 100% with 0 AbortedBeforeVerify and beats B0, B1, B2.
    const meanPass = (arm: string): number => {
      const rs = report.runs.filter((r) => r.arm === arm);
      return rs.reduce((s, r) => s + (r.primary.passAtMaxTurns ? 1 : 0), 0) / rs.length;
    };
    const b3Runs = report.runs.filter((r) => r.arm === "B3_memrec");
    assert.ok(b3Runs.every((r) => r.primary.passAtMaxTurns && r.primary.firstPostEditVerifyPassed));
    assert.ok(b3Runs.every((r) => !r.primary.abortedBeforeVerify));
    assert.ok(meanPass("B3_memrec") > meanPass("B0_cold"));
    assert.ok(meanPass("B3_memrec") > meanPass("B1_agents_md"));
    assert.ok(meanPass("B3_memrec") > meanPass("B2_naive_rag"));
    assert.ok(meanFvpr("B3_memrec") > meanFvpr("B0_cold"));
    assert.ok(meanFvpr("B3_memrec") > meanFvpr("B1_agents_md"));
    assert.ok(meanFvpr("B3_memrec") > meanFvpr("B2_naive_rag"));

    // P1 end-to-end: R2-01 hits both Turn-0 lexical card and 0-RPC paths: File-JIT card; R2-02 hits conformal file_jit.
    const r201B3 = b3Runs.find((r) => r.taskId === "R2-01")!;
    assert.ok(r201B3.primary.injectedTopicKeys.includes("repo:http-retry-jitter"));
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

    // R3 routine tasks: B3 has 0 false injections and <=1 RPC on R3-01 (despite passing bash referencing tsconfig.json).
    const r3B3 = b3Runs.filter((r) => r.regime === "R3_routine_distractor");
    const r3B2 = report.runs.filter((r) => r.regime === "R3_routine_distractor" && r.arm === "B2_naive_rag");
    assert.strictEqual(r3B3.reduce((s, r) => s + r.primary.injectedCardCount, 0), 0);
    assert.ok(r3B2.reduce((s, r) => s + r.primary.injectedCardCount, 0) > 0);
    const r301B3 = r3B3.find((r) => r.taskId === "R3-01")!;
    assert.ok(
      r301B3.primary.classifierRpcCount <= 1,
      `Expected <=1 classifier RPC on R3-01 after F-01/P2 guards, got ${r301B3.primary.classifierRpcCount}`,
    );

    // R4-01 drift poisoning + hidden gradeFiles: B1/B2 poisoned to Pass=false while B0 and B3 pass.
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

    // R5 closed-loop organic acquisition: S1 writes 1 new repo memory .md; S2 passes FVPR vs B0 FVPR=false.
    for (const id of ["R5-01", "R5-02"]) {
      const b3 = b3Runs.find((r) => r.taskId === id)!;
      const b0 = report.runs.find((r) => r.taskId === id && r.arm === "B0_cold")!;
      assert.strictEqual(b3.acquiredNewCardCount, 1, `Expected 1 newly acquired card in ${id}`);
      assert.ok(
        b3.acquiredRepoMemoryFiles?.some((f) => f.includes("mig-") || f.includes("codec-")),
        `Expected S1 acquired card in ${id}: ${JSON.stringify(b3.acquiredRepoMemoryFiles)}`,
      );
      assert.strictEqual(b3.primary.firstPostEditVerifyPassed, true);
      assert.strictEqual(b0.primary.firstPostEditVerifyPassed, false);
    }

    // Wire KV-cache channel isolation + identical retrieved card sets across B2 channels.
    assert.ok(meanKv("B3_memrec") >= 0.999, `Expected B3 KV_preserve ~1.0, got ${meanKv("B3_memrec")}`);
    assert.ok(meanKv("B2_naive_rag") >= 0.999, `Expected B2 custom_message KV_preserve ~1.0, got ${meanKv("B2_naive_rag")}`);
    assert.ok(meanKv("B2_naive_sysprompt") < meanKv("B2_naive_rag"), `Expected B2 system_prompt KV_preserve < custom_message`);
    for (const rCust of report.runs.filter((r) => r.arm === "B2_naive_rag")) {
      const rSys = report.runs.find((r) => r.taskId === rCust.taskId && r.arm === "B2_naive_sysprompt")!;
      assert.deepStrictEqual(
        [...rSys.primary.injectedTopicKeys].sort(),
        [...rCust.primary.injectedTopicKeys].sort(),
        `B2 channel arms must retrieve identical cards on ${rCust.taskId}`,
      );
    }

    // Markdown rendering: AbortedBeforeVerify column + guarded R5 N_breakeven when 0 acquired.
    const md = renderUtilityBenchMarkdown(report);
    assert.ok(md.includes("| AbortedBeforeVerify |"));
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
});
