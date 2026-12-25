import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import type {
  ExtensionAPI,
  ExtensionCommandContext,
  ExtensionContext,
  Theme,
} from "@earendil-works/pi-coding-agent";
import {
  countEffectiveMemories,
  listEffectiveMemories,
  openSqlite,
  parseMemoryMarkdown,
  readMemoryDetails,
  resolveCanonicalRepo,
  saveMemory,
} from "../src/db.ts";
import {
  readPendingLessons,
  writePendingLessons,
  type PendingLessonRecord,
} from "../src/handoff-compaction.ts";
import { createMemoryRecommenderExtension } from "../src/index.ts";
import {
  createMemoryPanelComponent,
  formatMemrecFooterStatus,
  renderMemoryToolCall,
  renderMemoryToolResult,
  runMemoryPanelSession,
  stripAnsi,
  truncateAnsi,
  visibleWidth,
  type MemoryPanelActionResult,
} from "../src/ui.ts";
import { captureCitations, STALE_CITATION_PREFIX } from "../src/verify.ts";

function createFakeTheme(): Theme {
  return {
    fg: (_token: string, text: string) => `\x1b[36m${text}\x1b[0m`,
    bg: (_token: string, text: string) => `\x1b[44m${text}\x1b[0m`,
    bold: (text: string) => `\x1b[1m${text}\x1b[0m`,
  } as unknown as Theme;
}

function createTempRepo(): { repoRoot: string; globalDir: string; cleanup: () => void } {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-ui-test-"));
  const repoRoot = path.join(base, "repo");
  const globalDir = path.join(base, "global-memories");
  fs.mkdirSync(path.join(repoRoot, "src"), { recursive: true });
  fs.mkdirSync(globalDir, { recursive: true });
  fs.writeFileSync(
    path.join(repoRoot, "src", "allocator.ts"),
    "export const MAX_CONTEXT_TOKENS = 65536;\n",
    "utf8",
  );
  return {
    repoRoot,
    globalDir,
    cleanup: () => fs.rmSync(base, { recursive: true, force: true }),
  };
}

describe("pi-memrec TUI components, footer badge, tool renderers & autocomplete", () => {
  it("formats always-on themed badge in interactive TUI and preserves legacy format in non-TUI mocks", () => {
    const fgCalls: Array<{ token: string; text: string }> = [];
    const theme = {
      fg: (token: string, text: string) => {
        fgCalls.push({ token, text });
        return `\x1b[36m${text}\x1b[0m`;
      },
      bg: (_token: string, text: string) => `\x1b[44m${text}\x1b[0m`,
      bold: (text: string) => `\x1b[1m${text}\x1b[0m`,
    } as unknown as Theme;
    const tuiBadge = formatMemrecFooterStatus({
      effectiveMode: "enforce",
      cardCount: 4,
      pendingCount: 2,
      lastRecalledCount: 1,
      theme,
      interactiveTui: true,
    });
    assert.ok(tuiBadge);
    const plain = stripAnsi(tuiBadge);
    assert.equal(plain, "● 🧠 memrec: ENFORCE · 4 cards · 2 pending · +1 recalled");
    assert.ok(
      tuiBadge.includes("\x1b[1m\x1b[36mENFORCE\x1b[0m\x1b[0m"),
      "ENFORCE mode must be rendered bold and uppercase in footer badge",
    );
    assert.ok(
      fgCalls.some((c) => c.token === "muted" && c.text === "memrec:"),
      "label must use muted token so it does not blend into adjacent accent badges like MCP",
    );
    assert.ok(fgCalls.some((c) => c.token === "success" && c.text === "●"));

    const quietTui = formatMemrecFooterStatus({
      effectiveMode: "observe",
      cardCount: 1,
      pendingCount: 0,
      lastRecalledCount: 0,
      theme,
      interactiveTui: true,
    });
    assert.equal(stripAnsi(quietTui ?? ""), "○ 🧠 memrec: OBSERVE · 1 card");
    assert.ok(
      (quietTui ?? "").includes("\x1b[1m\x1b[36mOBSERVE\x1b[0m\x1b[0m"),
      "OBSERVE mode must be rendered bold and uppercase in footer badge",
    );

    // Non-TUI / test harness mock preserves exact legacy contract
    assert.equal(
      formatMemrecFooterStatus({
        effectiveMode: "observe",
        cardCount: 3,
        pendingCount: 1,
        lastRecalledCount: 0,
        interactiveTui: false,
      }),
      "memrec: 1 pending lesson",
    );
    assert.equal(
      formatMemrecFooterStatus({
        effectiveMode: "observe",
        cardCount: 3,
        pendingCount: 0,
        lastRecalledCount: 0,
        interactiveTui: false,
      }),
      undefined,
    );
  });

  it("renders memory tool calls and results cleanly (collapsed, expanded, stale, error)", () => {
    const theme = createFakeTheme();

    const saveCall = renderMemoryToolCall(
      {
        action: "save",
        scope: "repo",
        kind: "constraint",
        topicKey: "gpu:wddm-cap",
        title: "Cap WDDM KV pool at 65536",
      },
      theme,
    );
    const saveLines = saveCall.render(80);
    assert.equal(saveLines.length, 1);
    assert.ok(visibleWidth(saveLines[0]!) <= 80);
    assert.ok(stripAnsi(saveLines[0]!).includes("memory save [repo:constraint] gpu:wddm-cap"));

    const staleRes = renderMemoryToolResult(
      {
        content: [
          {
            type: "text",
            text: `${STALE_CITATION_PREFIX} Drifted paths: src/allocator.ts\n[repo:constraint] gpu:wddm-cap\nLine 3\nLine 4\n## Details\nExtra L2 detail`,
          },
        ],
        details: { ok: true, drifted: true },
      },
      { expanded: false, isPartial: false },
      theme,
    );
    const collapsed = staleRes.render(72);
    assert.ok(collapsed.every((l) => visibleWidth(l) <= 72));
    assert.ok(stripAnsi(collapsed[0]!).includes("⚠"));
    assert.ok(collapsed.some((l) => stripAnsi(l).includes("Ctrl+O")));

    const expanded = renderMemoryToolResult(
      {
        content: [
          {
            type: "text",
            text: `${STALE_CITATION_PREFIX} Drifted paths: src/allocator.ts\n## Details\nExtra L2 detail`,
          },
        ],
        details: { ok: true },
      },
      { expanded: true, isPartial: false },
      theme,
    ).render(72);
    assert.ok(expanded.some((l) => stripAnsi(l).includes("Extra L2 detail")));

    const errRes = renderMemoryToolResult(
      {
        content: [{ type: "text", text: "Memory not found." }],
        details: { ok: false },
      },
      { expanded: false, isPartial: false },
      theme,
    ).render(60);
    assert.ok(stripAnsi(errRes[0]!).includes("✗ Memory not found."));
  });

  it("interactive panel navigates tabs, filters cards, toggles mute to disk+SQLite, triages pending, and respects terminal widths", () => {
    const env = createTempRepo();
    const dbPath = path.join(env.repoRoot, ".pi", "memory.sqlite");
    const db = openSqlite(dbPath);
    try {
      const { repoId } = resolveCanonicalRepo(env.repoRoot);
      const saved1 = saveMemory(db, {
        repoId,
        repoRoot: env.repoRoot,
        globalDir: env.globalDir,
        scope: "repo",
        topicKey: "gpu:wddm-cap",
        kind: "constraint",
        title: "Cap WDDM KV pool at 65536",
        content:
          "When sizing ROCm KV cache on Windows WDDM: avoid exceeding 65536 tokens -> instead cap allocateKvPool at 65536 to avoid silent PCIe spillover.",
        details: "Benchmarked 9x slowdown at 131072 tokens.",
        symbols: ["MAX_CONTEXT_TOKENS"],
        citations: captureCitations(env.repoRoot, [{ path: "src/allocator.ts" }]),
      });
      saveMemory(db, {
        repoId,
        repoRoot: env.repoRoot,
        globalDir: env.globalDir,
        scope: "global",
        topicKey: "shell:utf8-bom",
        kind: "root_cause",
        title: "Avoid PowerShell 5.1 Set-Content UTF8 BOM",
        content:
          "When writing JSON files from Windows PowerShell 5.1: avoid Set-Content -Encoding UTF8 which writes a BOM -> instead write via Node fs.writeFileSync.",
      });

      const pendingSeed: PendingLessonRecord[] = [
        {
          id: "lesson-1",
          timestamp: new Date().toISOString(),
          evidenceKind: "verified_fix",
          userGoal: "Fix WAL busy timeout lock failure",
          touchedFiles: ["src/db.ts"],
          failedCommand: "npm test",
          passingCommand: "npm test",
          errorExcerpt: "SQLITE_BUSY: database is locked",
        },
        {
          id: "lesson-2",
          timestamp: new Date().toISOString(),
          evidenceKind: "init_runner_script",
          userGoal: "Run GPU benchmark script",
          touchedFiles: ["package.json"],
          failedCommand: "",
          passingCommand: "npm run bench:gpu",
          errorExcerpt: "Custom script bench:gpu",
        },
        {
          id: "lesson-3",
          timestamp: new Date().toISOString(),
          evidenceKind: "user_correction",
          userGoal: "No, stop using npm test; always run node --test",
          content:
            "No, stop using npm test; always run node --test when verifying individual test suites.",
          touchedFiles: [],
          failedCommand: "",
          passingCommand: null,
          errorExcerpt: "",
          repeatCount: 2,
        },
      ];
      writePendingLessons(env.repoRoot, pendingSeed);

      let renderCount = 0;
      let panelResult: MemoryPanelActionResult | undefined;
      let statusUpdates = 0;
      let modeValue: "enforce" | "observe" | "off" = "enforce";
      let effectiveModeValue: "enforce" | "observe" | "off" = "observe";

      const comp = createMemoryPanelComponent({
        tui: { requestRender: () => { renderCount += 1; } },
        theme: createFakeTheme(),
        done: (res) => { panelResult = res; },
        handlers: {
          getSnapshot: () => ({
            repoId,
            repoRoot: env.repoRoot,
            storeRoot: env.repoRoot,
            db,
            config: {
              mode: modeValue,
              maxInject: 2,
              alpha: 0.05,
              minAuroc: 0.75,
              stage1Limit: 12,
              allowHeadless: false,
              jitCitedFileRecall: true,
              stageOnSettle: true,
              classifier: {
                timeoutMs: 800,
                conflictTimeoutMs: 1200,
                compactionTimeoutMs: 600,
                temperature: 0,
                appendSessionUsage: true,
              },
              retrieval: { rrfK: 60, pprAlpha: 0.5, pprIters: 10 },
              hygiene: { autoMuteIgnoredStreak: 5 },
              calibrationFile: ".pi/memory-calibration.json",
            },
            calibration: null,
            effectiveMode: effectiveModeValue,
            activeInjectedIds: new Set(),
            sessionModifiedFiles: new Set(),
            currentRunTopicKeysAccessed: new Set(),
          }),
          getGlobalMemoriesDir: () => env.globalDir,
          setMode: (m) => {
            modeValue = m;
            effectiveModeValue =
              m === "enforce" ? "enforce" : m === "off" ? "off" : "observe";
            return {
              effectiveMode: effectiveModeValue,
              reason:
                m === "enforce" || m === "off" ? undefined : "missing calibration",
            };
          },
          updateStatus: () => { statusUpdates += 1; },
          runInit: async () => "init ok",
          runDoctor: async () => ({
            report: {
              syncedUpserted: 0,
              syncedDeleted: 0,
              syncErrors: [],
              totalCards: 2,
              activeCards: 2,
              orphanedCards: [],
              driftedCards: [],
              candidateConflictPairs: 0,
              contradictions: [],
              duplicates: [],
              calibrationHealthy: false,
              calibrationStatus: "uncalibrated",
              mutedCards: [],
              graduationCandidates: [],
              pendingLessonsCount: 2,
            },
            formatted: "Doctor clean",
          }),
          runCalibrate: async () => "Calibrated",
          runReindex: async () => "Reindexed",
          promoteCard: () => ({ ok: true, skillRelPath: ".pi/skills/test/SKILL.md" }),
          saveEditedCard: async () => ({
            ok: true,
            savedId: saved1.id,
            topicKey: saved1.topic_key,
          }),
        },
      });

      // Wide & narrow renders must never exceed width + header uses memrec & bold OBSERVE
      for (const width of [110, 68]) {
        const lines = comp.render(width);
        assert.ok(lines.length > 10);
        assert.ok(stripAnsi(lines[0]!).includes("memrec · ◐ OBSERVE"));
        assert.ok(lines[0]!.includes("\x1b[1m\x1b[36m◐ OBSERVE\x1b[0m\x1b[0m"));
        for (const line of lines) {
          assert.ok(
            visibleWidth(line) <= width,
            `Rendered line exceeded width ${width}: ${visibleWidth(line)}`,
          );
        }
      }

      // Health & Mode tab bolds active ENFORCE even when cursor is on another row, and Runtime Status bolds OBSERVE/ENFORCE
      comp.handleInput!("3");
      comp.handleInput!("j");
      const healthRaw = comp.render(100).join("\n");
      const healthPlain = stripAnsi(healthRaw);
      assert.ok(healthPlain.includes("Mode: ENFORCE (current)"));
      assert.ok(healthPlain.includes("Mode: observe"));
      assert.ok(healthPlain.includes("Mode: off"));
      assert.ok(!healthPlain.includes("Mode: auto"));
      assert.ok(healthRaw.includes("\x1b[1mMode: ENFORCE (current)\x1b[0m"));
      assert.ok(healthRaw.includes("\x1b[1m\x1b[36mOBSERVE\x1b[0m\x1b[0m"));
      assert.ok(healthRaw.includes("\x1b[1m\x1b[36mENFORCE\x1b[0m\x1b[0m"));
      assert.ok(healthPlain.includes("OBSERVE (configured: ENFORCE)"));

      // Activate ENFORCE (move up to mode_enforce, press Enter, move cursor off row) and verify bold ENFORCE everywhere
      comp.handleInput!("k");
      comp.handleInput!("\r");
      comp.handleInput!("j");
      const enforceLines = comp.render(100);
      const enforceRaw = enforceLines.join("\n");
      assert.ok(enforceLines[0]!.includes("\x1b[1m\x1b[36m● ENFORCE\x1b[0m\x1b[0m"));
      assert.ok(enforceRaw.includes("\x1b[1mMode: ENFORCE (current)\x1b[0m"));
      assert.ok(stripAnsi(enforceRaw).includes("ENFORCE (configured: ENFORCE)"));
      comp.handleInput!("1");

      // Filter with `/` -> "wddm" -> Enter -> toggle mute (`m`)
      comp.handleInput!("/");
      for (const ch of "wddm") comp.handleInput!(ch);
      comp.handleInput!("\r");
      comp.handleInput!("m");

      const afterMute = listEffectiveMemories(db, repoId, {
        includeMuted: true,
      }).find((c) => c.id === saved1.id);
      assert.equal(afterMute?.auto_inject, 0, "m key must mute card in SQLite");
      const parsedMd = parseMemoryMarkdown(fs.readFileSync(saved1.md_abs_path, "utf8"));
      assert.equal(parsedMd.auto_inject, false, "m key must persist auto_inject: false to .md");
      assert.ok(statusUpdates >= 1);

      // Toggle back to active
      comp.handleInput!("m");
      const afterUnmute = listEffectiveMemories(db, repoId, {
        includeMuted: true,
      }).find((c) => c.id === saved1.id);
      assert.equal(afterUnmute?.auto_inject, 1, "second m key must unmute card");

      // Switch to Pending tab (`2`), verify user_correction renders [USER] + ×2 + full content,
      // then dismiss first item (`x`) and curate remaining (`c`)
      comp.handleInput!("2");
      const pendingFrame = comp.render(100).map(stripAnsi).join("\n");
      assert.ok(pendingFrame.includes("Fix WAL busy timeout lock failure"));
      assert.ok(pendingFrame.includes("[USER]"), "user_correction must render [USER] badge, not [GIT]");
      assert.ok(pendingFrame.includes("(×2)"), "repeatCount=2 must render (×2) in Pending list");

      // Move down to lesson-3 (user_correction) and check detail pane
      comp.handleInput!("\x1b[B");
      comp.handleInput!("\x1b[B");
      const detailFrame = comp.render(100).map(stripAnsi).join("\n");
      assert.ok(detailFrame.includes("[user_correction] ×2"));
      assert.ok(detailFrame.includes("individual test suites."));

      // Return to lesson-1, dismiss (`x`), and curate remaining (`c`)
      comp.handleInput!("\x1b[A");
      comp.handleInput!("\x1b[A");
      comp.handleInput!("x");
      assert.equal(readPendingLessons(env.repoRoot).length, 2);

      comp.handleInput!("c");
      assert.deepEqual(panelResult, { type: "curate_lessons", ids: ["lesson-2"] });
      assert.ok(renderCount > 0);
    } finally {
      db.close();
      env.cleanup();
    }
  });

  it("provides 1st-arg descriptions and 2nd-arg completions for forget, promote, mode, review", async () => {
    const env = createTempRepo();
    const handlers = new Map<string, Array<(ev: unknown, ctx: ExtensionContext) => unknown>>();
    let ctx: ExtensionCommandContext | undefined;
    try {
      let registeredCmd:
        | {
            getArgumentCompletions?: (prefix: string) => Array<{ value: string; label: string; description?: string }> | null;
            handler: (args: string, ctx: ExtensionCommandContext) => Promise<void>;
          }
        | undefined;
      let registeredTool:
        | {
            renderCall?: unknown;
            renderResult?: unknown;
          }
        | undefined;

      const registeredCommandNames: string[] = [];
      const pi = {
        on(name: string, fn: (ev: unknown, ctx: ExtensionContext) => unknown) {
          const arr = handlers.get(name) ?? [];
          arr.push(fn);
          handlers.set(name, arr);
        },
        registerTool(def: Record<string, unknown>) {
          registeredTool = def;
        },
        registerCommand(name: string, cmd: typeof registeredCmd) {
          registeredCommandNames.push(name);
          if (name === "memrec") registeredCmd = cmd;
        },
      } as unknown as ExtensionAPI;

      const factory = createMemoryRecommenderExtension({
        globalMemoriesDir: env.globalDir,
      });
      factory(pi);

      assert.ok(registeredTool?.renderCall, "memory tool must define renderCall");
      assert.ok(registeredTool?.renderResult, "memory tool must define renderResult");
      assert.deepEqual(registeredCommandNames, ["memrec"], "only /memrec command must be registered (no /memory alias)");
      assert.ok(registeredCmd?.getArgumentCompletions, "/memrec must define getArgumentCompletions");

      // Initialize DB via /memrec status
      const notifications: string[] = [];
      ctx = {
        cwd: env.repoRoot,
        mode: "tui",
        hasUI: true,
        isProjectTrusted: () => true,
        ui: {
          notify: (m: string) => notifications.push(m),
          setStatus: () => {},
        },
        modelRegistry: { getAll: () => [] },
        sessionManager: {
          getSessionId: () => "s1",
          buildContextEntries: () => [],
          getBranch: () => [],
        },
      } as unknown as ExtensionCommandContext;

      await registeredCmd!.handler("status", ctx);

      // Save a card directly to test topicKey completions
      const db = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
      const { repoId } = resolveCanonicalRepo(env.repoRoot);
      saveMemory(db, {
        repoId,
        repoRoot: env.repoRoot,
        globalDir: env.globalDir,
        scope: "repo",
        topicKey: "gpu:wddm-cap",
        kind: "constraint",
        title: "Cap WDDM KV pool",
        content:
          "When sizing ROCm KV cache on Windows WDDM: avoid exceeding 65536 tokens -> instead cap allocateKvPool at 65536.",
      });
      db.close();
      await registeredCmd!.handler("sync", ctx);

      // 1st-arg completions include `ui` and descriptions (mode omits removed `auto`)
      const top = registeredCmd!.getArgumentCompletions!("");
      assert.ok(top && top.some((c) => c.value === "ui" && Boolean(c.description)));
      const modeTop = top?.find((c) => c.value === "mode");
      assert.equal(modeTop?.description, "Switch mode (enforce | observe | off)");

      // 2nd-arg completions
      const modes = registeredCmd!.getArgumentCompletions!("mode o");
      assert.deepEqual(
        modes?.map((m) => m.value),
        ["mode observe", "mode off"],
      );
      const offMode = registeredCmd!.getArgumentCompletions!("mode of");
      assert.deepEqual(
        offMode?.map((m) => m.value),
        ["mode off"],
      );
      const noAuto = registeredCmd!.getArgumentCompletions!("mode a");
      assert.deepEqual(noAuto, []);

      // Footer badge renders compact OFF status in interactive TUI and undefined in non-TUI
      const offBadge = formatMemrecFooterStatus({
        effectiveMode: "off",
        cardCount: 3,
        pendingCount: 2,
        lastRecalledCount: 1,
        theme: createFakeTheme(),
        interactiveTui: true,
      });
      assert.ok(offBadge && stripAnsi(offBadge).includes("memrec: OFF"));
      assert.ok(!stripAnsi(offBadge).includes("pending"));
      assert.equal(
        formatMemrecFooterStatus({
          effectiveMode: "off",
          cardCount: 3,
          pendingCount: 2,
          lastRecalledCount: 1,
          interactiveTui: false,
        }),
        undefined,
      );

      const forgetHits = registeredCmd!.getArgumentCompletions!("forget gpu:");
      assert.deepEqual(
        forgetHits?.map((f) => f.value),
        ["forget gpu:wddm-cap"],
      );

      const promoteHits = registeredCmd!.getArgumentCompletions!("promote ");
      assert.ok(promoteHits?.some((p) => p.value === "promote gpu:wddm-cap"));

      const reviewHits = registeredCmd!.getArgumentCompletions!("review ");
      assert.ok(reviewHits?.some((r) => r.value === "review clear"));

      // Interactive `/memrec mode` selector normalizes uppercase current mode option ("ENFORCE (current) — ...")
      let modeSelectOptions: string[] = [];
      const interactiveCtx = {
        ...ctx,
        ui: {
          ...ctx.ui,
          theme: createFakeTheme(),
          custom: async () => ({ type: "close" }),
          select: async (_title: string, opts: string[]) => {
            modeSelectOptions = opts;
            return opts[0];
          },
        },
      } as unknown as ExtensionCommandContext;
      await registeredCmd!.handler("mode", interactiveCtx);
      assert.ok(modeSelectOptions[0]?.startsWith("ENFORCE (current)"));
      assert.equal(modeSelectOptions.length, 3);
      assert.match(
        notifications.at(-1) ?? "",
        /memrec mode set to "ENFORCE" -> effective mode: OBSERVE/,
      );

      // 3rd+ tokens return null without running card searches
      assert.equal(registeredCmd!.getArgumentCompletions!("forget gpu:wddm-cap extra"), null);
      assert.equal(registeredCmd!.getArgumentCompletions!("promote gpu:wddm-cap --force"), null);
      assert.equal(registeredCmd!.getArgumentCompletions!("mode observe extra"), null);
      assert.equal(registeredCmd!.getArgumentCompletions!("reindex extra"), null);
    } finally {
      if (ctx) {
        for (const fn of handlers.get("session_shutdown") ?? []) {
          await fn({ type: "session_shutdown", reason: "quit" }, ctx);
        }
      }
      env.cleanup();
    }
  });

  it("truncateAnsi handles non-m CSI escapes and preserves outer bg on fg-only text", () => {
    const withClearLine = "\x1b[2Kmemory-card-title";
    const clippedCsi = truncateAnsi(withClearLine, 8);
    assert.ok(clippedCsi.startsWith("\x1b[2Kmemory"), `expected non-m CSI preserved, got ${JSON.stringify(clippedCsi)}`);
    assert.ok(visibleWidth(clippedCsi) <= 8);

    const fgOnly = "\x1b[36m\x1b[1mvery-long-topic-key";
    const clippedFg = truncateAnsi(fgOnly, 10);
    assert.ok(!clippedFg.includes("\x1b[0m"), "fg-only truncation must not emit full SGR reset");
    assert.ok(clippedFg.endsWith("\x1b[22;23;24;27;29;39m"));

    const withBg = "\x1b[44m\x1b[36mvery-long-topic-key";
    const clippedBg = truncateAnsi(withBg, 10);
    assert.ok(clippedBg.endsWith("\x1b[0m"), "bg-opening truncation should emit full reset");
  });

  it("allows Esc cancel while async action is busy and ignores late settlement renders", async () => {
    const env = createTempRepo();
    const db = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
    try {
      const { repoId } = resolveCanonicalRepo(env.repoRoot);
      let resolveDoctor!: (val: { report: never; formatted: string }) => void;
      const doctorPromise = new Promise<{ report: never; formatted: string }>((res) => {
        resolveDoctor = res;
      });
      let renders = 0;
      let closedWith: MemoryPanelActionResult | undefined;

      const comp = createMemoryPanelComponent({
        tui: { requestRender: () => { renders += 1; } },
        theme: createFakeTheme(),
        initialTab: "health",
        done: (res) => { closedWith = res; },
        handlers: {
          getSnapshot: () => ({
            repoId,
            repoRoot: env.repoRoot,
            storeRoot: env.repoRoot,
            db,
            config: {
              mode: "observe",
              maxInject: 2,
              alpha: 0.05,
              minAuroc: 0.75,
              stage1Limit: 12,
              allowHeadless: false,
              jitCitedFileRecall: true,
              stageOnSettle: true,
              classifier: { timeoutMs: 800, conflictTimeoutMs: 1200, compactionTimeoutMs: 600, temperature: 0, appendSessionUsage: true },
              retrieval: { rrfK: 60, pprAlpha: 0.5, pprIters: 10 },
              hygiene: { autoMuteIgnoredStreak: 5 },
              calibrationFile: ".pi/memory-calibration.json",
            },
            calibration: null,
            effectiveMode: "observe",
            activeInjectedIds: new Set(),
            sessionModifiedFiles: new Set(),
            currentRunTopicKeysAccessed: new Set(),
          }),
          getGlobalMemoriesDir: () => env.globalDir,
          setMode: () => ({ effectiveMode: "observe" }),
          updateStatus: () => {},
          runInit: async () => "ok",
          runDoctor: () => doctorPromise,
          runCalibrate: async () => "ok",
          runReindex: async () => "ok",
          promoteCard: () => ({ ok: true }),
          saveEditedCard: async () => ({ ok: false, error: "noop" }),
        },
      });

      // Move to "Run Doctor audit" (index 3) and start it
      comp.handleInput!("j");
      comp.handleInput!("j");
      comp.handleInput!("j");
      comp.handleInput!("\r");
      assert.equal(closedWith, undefined);

      // Esc closes immediately while busy
      comp.handleInput!("\x1b");
      assert.deepEqual(closedWith, { type: "close" });

      const rendersAtClose = renders;
      resolveDoctor({ report: {} as never, formatted: "late" });
      await new Promise((r) => setImmediate(r));
      assert.equal(renders, rendersAtClose, "late async settle must not call requestRender after close");
    } finally {
      db.close();
      env.cleanup();
    }
  });

  it("runMemoryPanelSession validates & redacts edited cards without corrupting disk files", async () => {
    const env = createTempRepo();
    const db = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
    try {
      const { repoId } = resolveCanonicalRepo(env.repoRoot);
      const saved = saveMemory(db, {
        repoId,
        repoRoot: env.repoRoot,
        globalDir: env.globalDir,
        scope: "repo",
        topicKey: "gpu:wddm-cap",
        kind: "constraint",
        title: "Cap WDDM KV pool at 65536",
        content:
          "When sizing ROCm KV cache on Windows WDDM: avoid exceeding 65536 tokens -> instead cap allocateKvPool at 65536 to avoid silent PCIe spillover.",
      });
      assert.equal(countEffectiveMemories(db, repoId), 1);

      const originalMd = fs.readFileSync(saved.md_abs_path, "utf8");
      const noticesSeen: string[] = [];
      let customCallCount = 0;
      const editorDrafts = [
        // 1) Invalid edit (< 40 chars) — must NOT touch disk
        "---\ntopic_key: \"gpu:wddm-cap\"\nscope: \"repo\"\nkind: \"constraint\"\ntitle: \"Short\"\n---\ntoo short\n",
        // 2) Valid edit with <private> secret — must scrub before writing disk
        originalMd.replace(
          "to avoid silent PCIe spillover.",
          "to stay in VRAM. <private>SECRET_TOKEN=xyz</private>",
        ),
      ];
      let editorIdx = 0;

      const ctx = {
        cwd: env.repoRoot,
        mode: "tui",
        hasUI: true,
        ui: {
          theme: createFakeTheme(),
          custom: async (
            factory: (
              tui: { requestRender(): void },
              theme: Theme,
              kb: undefined,
              done: (r: MemoryPanelActionResult) => void,
            ) => { render(w: number): string[]; handleInput?(d: string): void },
          ) => {
            customCallCount += 1;
            let resolved!: MemoryPanelActionResult;
            const comp = factory(
              { requestRender: () => {} },
              createFakeTheme(),
              undefined,
              (r) => { resolved = r; },
            );
            const rendered = comp.render(100).map(stripAnsi).join("\n");
            noticesSeen.push(rendered);
            if (customCallCount <= 2) {
              // On call 1: assert original untouched; press 'e' for invalid edit
              // On call 2: assert error banner shown (not [object Object]); press 'e' for redacted edit
              comp.handleInput!("e");
            } else {
              comp.handleInput!("q");
            }
            return resolved;
          },
          editor: async () => editorDrafts[editorIdx++],
          confirm: async () => false, // don't retry after invalid edit; return to panel
        },
      } as unknown as ExtensionCommandContext;

      await runMemoryPanelSession({
        ctx,
        handlers: {
          getSnapshot: () => ({
            repoId,
            repoRoot: env.repoRoot,
            storeRoot: env.repoRoot,
            db,
            config: {
              mode: "observe",
              maxInject: 2,
              alpha: 0.05,
              minAuroc: 0.75,
              stage1Limit: 12,
              allowHeadless: false,
              jitCitedFileRecall: true,
              stageOnSettle: true,
              classifier: { timeoutMs: 800, conflictTimeoutMs: 1200, compactionTimeoutMs: 600, temperature: 0, appendSessionUsage: true },
              retrieval: { rrfK: 60, pprAlpha: 0.5, pprIters: 10 },
              hygiene: { autoMuteIgnoredStreak: 5 },
              calibrationFile: ".pi/memory-calibration.json",
            },
            calibration: null,
            effectiveMode: "observe",
            activeInjectedIds: new Set(),
            sessionModifiedFiles: new Set(),
            currentRunTopicKeysAccessed: new Set(),
          }),
          getGlobalMemoriesDir: () => env.globalDir,
          setMode: () => ({ effectiveMode: "observe" }),
          updateStatus: () => {},
          runInit: async () => "ok",
          runDoctor: async () => ({ report: {} as never, formatted: "ok" }),
          runCalibrate: async () => "ok",
          runReindex: async () => "ok",
          promoteCard: () => ({ ok: true }),
          saveEditedCard: async (input) => {
            try {
              const parsed = parseMemoryMarkdown(input.editedText, {
                scope: input.scope,
                fallbackTopicKey: input.topicKey,
              });
              const updated = saveMemory(db, {
                repoId,
                repoRoot: env.repoRoot,
                globalDir: env.globalDir,
                scope: input.scope,
                topicKey: parsed.topic_key,
                kind: parsed.kind,
                title: parsed.title,
                content: parsed.content,
                details: parsed.details,
                symbols: parsed.symbols,
                links: parsed.links,
                citations: parsed.citations,
                autoInject: parsed.auto_inject,
              });
              return { ok: true, savedId: updated.id, topicKey: updated.topic_key };
            } catch (err) {
              return { ok: false, error: err instanceof Error ? err.message : String(err) };
            }
          },
        },
      });

      // Second panel render must show the validation error cleanly (not [object Object])
      assert.ok(noticesSeen[1]!.includes("Edit rejected:"));
      assert.ok(!noticesSeen[1]!.includes("[object Object]"));
      // Third panel render must show success and redacted content on disk
      assert.ok(noticesSeen[2]!.includes('Saved & synced "gpu:wddm-cap"'));
      const diskAfter = fs.readFileSync(saved.md_abs_path, "utf8");
      assert.ok(!diskAfter.includes("SECRET_TOKEN"));
      assert.ok(!diskAfter.includes("<private>"));
      assert.ok(diskAfter.includes("to stay in VRAM."));
    } finally {
      db.close();
      env.cleanup();
    }
  });

  it("real saveEditedCard handles scope edits, case-only topic_key updates, and slug-colliding renames", async () => {
    const env = createTempRepo();
    const handlers = new Map<string, Array<(ev: unknown, ctx: ExtensionContext) => unknown>>();
    let registeredCmd:
      | { handler: (args: string, ctx: ExtensionCommandContext) => Promise<void> }
      | undefined;
    let ctx: ExtensionCommandContext | undefined;

    try {
      const pi = {
        on(name: string, fn: (ev: unknown, ctx: ExtensionContext) => unknown) {
          const arr = handlers.get(name) ?? [];
          arr.push(fn);
          handlers.set(name, arr);
        },
        registerTool() {},
        registerCommand(name: string, cmd: typeof registeredCmd) {
          if (name === "memrec") registeredCmd = cmd;
        },
      } as unknown as ExtensionAPI;

      createMemoryRecommenderExtension({ globalMemoriesDir: env.globalDir })(pi);

      const { repoId } = resolveCanonicalRepo(env.repoRoot);
      const db = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
      const initial = saveMemory(db, {
        repoId,
        repoRoot: env.repoRoot,
        globalDir: env.globalDir,
        scope: "repo",
        topicKey: "api/auth",
        kind: "constraint",
        title: "Verify auth header",
        content:
          "When validating bearer tokens in auth middleware: avoid trusting unparsed headers -> instead verify HMAC signature first.",
      });
      db.prepare(`UPDATE memories SET used_count = 4, ignored_streak = 1 WHERE id = ?`).run(initial.id);
      db.close();

      const notices: string[] = [];
      let editStep = 0;
      const customResults: Array<{
        type: "edit_card" | "close";
        cardId?: number;
        topicKey?: string;
        scope?: "repo" | "global";
        mdAbsPath?: string;
      }> = [];
      const editorDrafts: string[] = [];

      const runEditCycle = async (
        target: { id: number; topicKey: string; scope: "repo" | "global"; mdAbsPath: string },
        transform: (text: string) => string,
      ) => {
        editStep = 0;
        customResults.length = 0;
        customResults.push(
          { type: "edit_card", cardId: target.id, topicKey: target.topicKey, scope: target.scope, mdAbsPath: target.mdAbsPath },
          { type: "close" },
        );
        editorDrafts.length = 0;
        ctx = {
          cwd: env.repoRoot,
          mode: "tui",
          hasUI: true,
          isProjectTrusted: () => true,
          ui: {
            theme: createFakeTheme(),
            notify: (m: string) => notices.push(m),
            setStatus: () => {},
            confirm: async () => false,
            custom: async () => customResults[editStep++] ?? { type: "close" },
            editor: async (_title: string, initialText: string) => {
              editorDrafts.push(initialText);
              return transform(initialText);
            },
          },
          modelRegistry: { getAll: () => [] },
          sessionManager: { getSessionId: () => "s-edit", buildContextEntries: () => [], getBranch: () => [] },
        } as unknown as ExtensionCommandContext;
        await registeredCmd!.handler("ui", ctx);
      };

      // 1. Slug-colliding rename "api/auth" -> "api-auth" preserves used_count without creating -<hash6>.md
      await runEditCycle(
        { id: initial.id, topicKey: "api/auth", scope: "repo", mdAbsPath: initial.md_abs_path },
        (text) => text.replace('topic_key: "api/auth"', 'topic_key: "api-auth"'),
      );
      const repoMemFiles = fs.readdirSync(path.join(env.repoRoot, ".pi", "memories")).filter((f) => f.endsWith(".md"));
      assert.deepEqual(repoMemFiles, ["api-auth.md"]);
      const db1 = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
      const renamed = readMemoryDetails(db1, { repoId, topicKey: "api-auth", scope: "repo" });
      db1.close();
      assert.equal(renamed?.card.topic_key, "api-auth");
      assert.equal(renamed?.card.used_count, 4);
      assert.equal(renamed?.card.ignored_streak, 1);

      // 2. Case-only topic_key edit "api-auth" -> "API-Auth" updates SQLite
      await runEditCycle(
        { id: renamed!.card.id, topicKey: "api-auth", scope: "repo", mdAbsPath: renamed!.card.md_abs_path },
        (text) => text.replace('topic_key: "api-auth"', 'topic_key: "API-Auth"'),
      );
      const db2 = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
      const recased = readMemoryDetails(db2, { repoId, topicKey: "api-auth", scope: "repo" });
      db2.close();
      assert.equal(recased?.card.topic_key, "API-Auth");

      // 3. Scope edit repo -> global moves card cleanly and preserves used_count
      await runEditCycle(
        { id: recased!.card.id, topicKey: "API-Auth", scope: "repo", mdAbsPath: recased!.card.md_abs_path },
        (text) => text.replace('scope: "repo"', 'scope: "global"'),
      );
      const db3 = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
      const movedGlobal = readMemoryDetails(db3, { repoId, topicKey: "API-Auth", scope: "global" });
      const oldRepo = readMemoryDetails(db3, { repoId, topicKey: "API-Auth", scope: "repo" });
      db3.close();
      assert.equal(oldRepo, null);
      assert.equal(movedGlobal?.card.scope, "global");
      assert.equal(movedGlobal?.card.used_count, 4);
    } finally {
      if (ctx) {
        for (const fn of handlers.get("session_shutdown") ?? []) {
          await fn({ type: "session_shutdown", reason: "quit" }, ctx);
        }
      }
      env.cleanup();
    }
  });
});
