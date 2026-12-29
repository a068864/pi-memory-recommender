import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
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
import {
  createMemoryRecommenderExtension,
  type MemrecConfiguredMode,
  type MemrecEffectiveMode,
} from "../src/index.ts";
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
import { captureCitations, STALE_CITATION_PREFIX, verifyCitations } from "../src/verify.ts";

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
      let modeValue: MemrecConfiguredMode = "enforce";
      let effectiveModeValue: MemrecEffectiveMode = "observe";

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
              m === "enforce"
                ? "enforce"
                : m === "lexical"
                  ? "lexical"
                  : m === "off"
                    ? "off"
                    : "observe";
            return {
              effectiveMode: effectiveModeValue,
              reason:
                m === "enforce" || m === "lexical" || m === "off"
                  ? undefined
                  : "missing calibration",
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
              unanchoredRepoCards: [],
              staleUnusedCards: [],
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
          promotePendingDraft: async () => ({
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

      // 1st-arg completions include `ui`, `why`, and descriptions (mode omits removed `auto`)
      const top = registeredCmd!.getArgumentCompletions!("");
      assert.ok(top && top.some((c) => c.value === "ui" && Boolean(c.description)));
      assert.ok(top && top.some((c) => c.value === "why" && Boolean(c.description)));
      const modeTop = top?.find((c) => c.value === "mode");
      assert.equal(modeTop?.description, "Switch mode (enforce | lexical | observe | off)");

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

      // Multi-flag `/memrec doctor` completions preserve prior flags and skip used ones
      const doctorPartial = registeredCmd!.getArgumentCompletions!("doctor --refresh --p");
      assert.deepEqual(
        doctorPartial?.map((d) => d.value),
        ["doctor --refresh --prune-orphans"],
      );
      const doctorRemaining = registeredCmd!.getArgumentCompletions!("doctor --refresh ");
      assert.deepEqual(
        doctorRemaining?.map((d) => d.value),
        [
          "doctor --refresh --repair-renames",
          "doctor --refresh --prune-orphans",
          "doctor --refresh --retire-duplicates",
        ],
      );
      const doctorForce = registeredCmd!.getArgumentCompletions!("doctor --prune-orphans --f");
      assert.deepEqual(
        doctorForce?.map((d) => d.value),
        ["doctor --prune-orphans --force"],
      );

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
      assert.equal(modeSelectOptions.length, 4);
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
          promotePendingDraft: async () => ({ ok: false, error: "noop" }),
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
          promotePendingDraft: async () => ({ ok: false, error: "noop" }),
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
        paths: ["src/api/**/*.ts"],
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
      assert.deepEqual(renamed?.card.paths, ["src/api/**/*.ts"]);

      // 2. Case-only topic_key edit "api-auth" -> "API-Auth" updates SQLite
      await runEditCycle(
        { id: renamed!.card.id, topicKey: "api-auth", scope: "repo", mdAbsPath: renamed!.card.md_abs_path },
        (text) => text.replace('topic_key: "api-auth"', 'topic_key: "API-Auth"'),
      );
      const db2 = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
      const recased = readMemoryDetails(db2, { repoId, topicKey: "api-auth", scope: "repo" });
      db2.close();
      assert.equal(recased?.card.topic_key, "API-Auth");
      assert.deepEqual(recased?.card.paths, ["src/api/**/*.ts"]);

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
      assert.deepEqual(movedGlobal?.card.paths, []);

      // 4. Rejected rename restores original card in SQLite and preserves .md content and mtime
      const beforeDisk = fs.readFileSync(movedGlobal!.card.md_abs_path, "utf8");
      const beforeStat = fs.statSync(movedGlobal!.card.md_abs_path);
      await runEditCycle(
        { id: movedGlobal!.card.id, topicKey: "API-Auth", scope: "global", mdAbsPath: movedGlobal!.card.md_abs_path },
        (text) =>
          text
            .replace('topic_key: "API-Auth"', 'topic_key: "API-Auth-Bad"')
            .replace(/^When validating bearer .*$/m, "too short"),
      );
      const db4 = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
      const keptGlobal = readMemoryDetails(db4, { repoId, topicKey: "API-Auth", scope: "global" });
      const badRename = readMemoryDetails(db4, { repoId, topicKey: "API-Auth-Bad", scope: "global" });
      db4.close();
      assert.equal(badRename, null);
      assert.equal(keptGlobal?.card.used_count, 4);
      assert.equal(fs.readFileSync(movedGlobal!.card.md_abs_path, "utf8"), beforeDisk);
      assert.equal(
        Math.trunc(fs.statSync(movedGlobal!.card.md_abs_path).mtimeMs),
        Math.trunc(beforeStat.mtimeMs),
      );
    } finally {
      if (ctx) {
        for (const fn of handlers.get("session_shutdown") ?? []) {
          await fn({ type: "session_shutdown", reason: "quit" }, ctx);
        }
      }
      env.cleanup();
    }
  });

  it("1-key e in Pending tab promotes command-correction drafts with 0 sendUserMessage calls and rejects unedited same-command placeholders", async () => {
    const env = createTempRepo();
    const handlers = new Map<string, Array<(ev: unknown, ctx: ExtensionContext) => unknown>>();
    let registeredCmd:
      | { handler: (args: string, ctx: ExtensionCommandContext) => Promise<void> }
      | undefined;
    const sentUserMessages: string[] = [];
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
        sendUserMessage(msg: string) {
          sentUserMessages.push(msg);
        },
      } as unknown as ExtensionAPI;

      createMemoryRecommenderExtension({ globalMemoriesDir: env.globalDir })(pi);

      writePendingLessons(env.repoRoot, [
        {
          id: "pending-cmd-fix",
          timestamp: new Date().toISOString(),
          evidenceKind: "verified_fix",
          touchedFiles: ["src/allocator.ts"],
          failedCommand: "npm test",
          passingCommand: "node --test --test-concurrency=1",
          errorExcerpt: "SQLITE_BUSY: database is locked",
          userGoal: "Avoid SQLITE_BUSY during parallel tests",
        },
        {
          id: "pending-same-cmd",
          timestamp: new Date().toISOString(),
          evidenceKind: "verified_fix",
          touchedFiles: ["src/allocator.ts"],
          failedCommand: "npm test",
          passingCommand: "npm test",
          errorExcerpt: "RangeError: pool size overflow in allocator",
          userGoal: "Fix pool size overflow in allocator",
        },
      ]);

      const renderedFrames: string[] = [];
      const editorInitialDrafts: string[] = [];
      let customCall = 0;
      let editorStep = 0;

      ctx = {
        cwd: env.repoRoot,
        mode: "tui",
        hasUI: true,
        isProjectTrusted: () => true,
        ui: {
          theme: createFakeTheme(),
          notify: () => {},
          setStatus: () => {},
          confirm: async () => false,
          custom: async (
            factory: (
              tui: { requestRender(): void },
              theme: Theme,
              kb: undefined,
              done: (r: MemoryPanelActionResult) => void,
            ) => { render(w: number): string[]; handleInput?(d: string): void },
          ) => {
            customCall += 1;
            let resolved!: MemoryPanelActionResult;
            const comp = factory(
              { requestRender: () => {} },
              createFakeTheme(),
              undefined,
              (r) => {
                resolved = r;
              },
            );
            const frame = comp.render(110).map(stripAnsi).join("\n");
            renderedFrames.push(frame);
            if (customCall === 1) {
              // Auto-opens on Pending tab because 0 cards & 2 pending lessons; press 'e' on cmd-fix
              comp.handleInput!("e");
            } else if (customCall === 2) {
              // Back on Pending tab with cmd-fix promoted & removed; press 'e' on same-cmd (unedited -> rejected)
              comp.handleInput!("e");
            } else if (customCall === 3) {
              // Still on Pending tab with rejection notice; press 'e' again and replace placeholder -> succeeds
              comp.handleInput!("e");
            } else {
              comp.handleInput!("q");
            }
            return resolved;
          },
          editor: async (_title: string, initialText: string) => {
            editorStep += 1;
            editorInitialDrafts.push(initialText);
            if (editorStep === 1) {
              // Save pre-filled command-correction draft directly without edits
              return initialText;
            }
            if (editorStep === 2) {
              // Leave <describe verified code fix> unedited -> must be rejected
              return initialText;
            }
            // Step 3: replace placeholder with concrete verified fix
            return initialText.replace(
              "<describe verified code fix>",
              "clamp requested pool size to MAX_CONTEXT_TOKENS before allocation.",
            );
          },
        },
        modelRegistry: { getAll: () => [] },
        sessionManager: {
          getSessionId: () => "s-promote-pending",
          buildContextEntries: () => [],
          getBranch: () => [],
        },
      } as unknown as ExtensionCommandContext;

      await registeredCmd!.handler("ui", ctx);

      assert.equal(
        sentUserMessages.length,
        0,
        "1-key e editor promotion must trigger 0 pi.sendUserMessage calls",
      );
      assert.equal(editorInitialDrafts.length, 3);
      assert.ok(
        editorInitialDrafts[0]!.includes("src/allocator.ts"),
        "Pre-filled editor draft must include touchedFiles in citations",
      );
      assert.ok(
        editorInitialDrafts[0]!.includes("-> instead run `node --test --test-concurrency=1`."),
      );
      assert.ok(
        editorInitialDrafts[1]!.includes("-> instead <describe verified code fix>"),
      );

      // Frame 2 confirms command-correction saved and looped straight back to Pending tab
      assert.ok(renderedFrames[1]!.includes("Promoted & saved"));
      // Frame 3 confirms unedited placeholder was explicitly rejected
      assert.ok(renderedFrames[2]!.includes("Promotion rejected:"));
      assert.ok(renderedFrames[2]!.includes("<describe verified code fix>"));
      // Frame 4 confirms edited placeholder saved cleanly
      assert.ok(renderedFrames[3]!.includes("Promoted & saved"));

      assert.equal(
        readPendingLessons(env.repoRoot).length,
        0,
        "Both promoted pending lessons must be deleted from .pending-lessons.jsonl",
      );

      const { repoId } = resolveCanonicalRepo(env.repoRoot);
      const db = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
      const cards = listEffectiveMemories(db, repoId, { includeMuted: true });
      db.close();
      assert.equal(cards.length, 2);
      assert.ok(cards.every((c) => fs.existsSync(c.md_abs_path)));
      assert.ok(
        cards.some(
          (c) =>
            c.kind === "constraint" &&
            c.content.includes("node --test --test-concurrency=1") &&
            c.citations.some((cit) => cit.path === "src/allocator.ts"),
        ),
      );
      assert.ok(
        cards.some(
          (c) =>
            c.kind === "root_cause" &&
            c.content.includes("clamp requested pool size to MAX_CONTEXT_TOKENS"),
        ),
      );
    } finally {
      if (ctx) {
        for (const fn of handlers.get("session_shutdown") ?? []) {
          await fn({ type: "session_shutdown", reason: "quit" }, ctx);
        }
      }
      env.cleanup();
    }
  });

  it("supports Cards stale/ready filters, citation path search, Pending f filter, and Health refresh digests action", async () => {
    const env = createTempRepo();
    const db = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
    try {
      const { repoId } = resolveCanonicalRepo(env.repoRoot);
      const staleCard = saveMemory(db, {
        repoId,
        repoRoot: env.repoRoot,
        globalDir: env.globalDir,
        scope: "repo",
        topicKey: "stale:allocator-cap",
        kind: "constraint",
        title: "Stale allocator card",
        content:
          "When sizing allocator in src/allocator.ts: avoid exceeding 65536 -> instead keep MAX_CONTEXT_TOKENS = 65536.",
        citations: captureCitations(env.repoRoot, [
          { path: "src/allocator.ts", anchor: "MAX_CONTEXT_TOKENS = 65536" },
        ]),
      });
      const readyCard = saveMemory(db, {
        repoId,
        repoRoot: env.repoRoot,
        globalDir: env.globalDir,
        scope: "repo",
        topicKey: "ready:proven-rule",
        kind: "constraint",
        title: "Proven ready rule",
        content:
          "When running verification checks: avoid skipping typecheck -> instead run npm run typecheck before tests.",
      });
      db.prepare(`UPDATE memories SET used_count = 4 WHERE id = ?`).run(readyCard.id);

      // Mutate anchor so staleCard is drifted
      fs.writeFileSync(
        path.join(env.repoRoot, "src", "allocator.ts"),
        "export const MAX_CONTEXT_TOKENS = 131072;\n",
        "utf8",
      );

      writePendingLessons(env.repoRoot, [
        {
          id: "p-ver",
          timestamp: new Date().toISOString(),
          evidenceKind: "verified_fix",
          touchedFiles: ["src/allocator.ts"],
          failedCommand: "npm test",
          passingCommand: "npm run test:fast",
          errorExcerpt: "timeout",
          userGoal: "Verified fix lesson",
        },
        {
          id: "p-corr",
          timestamp: new Date().toISOString(),
          evidenceKind: "user_correction",
          touchedFiles: [],
          failedCommand: "",
          passingCommand: null,
          errorExcerpt: "",
          userGoal: "Stop using yarn; always use npm",
          content: "Stop using yarn; always use npm",
          repeatCount: 3,
        },
        {
          id: "p-init",
          timestamp: new Date().toISOString(),
          evidenceKind: "init_runner_script",
          touchedFiles: ["package.json"],
          failedCommand: "",
          passingCommand: "npm run bench",
          errorExcerpt: "bench script",
          userGoal: "Init runner script",
        },
      ]);

      let refreshedCalls = 0;
      const comp = createMemoryPanelComponent({
        tui: { requestRender: () => {} },
        theme: createFakeTheme(),
        done: () => {},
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
          refreshDigests: async () => {
            refreshedCalls += 1;
            return "Refreshed 1 anchor-verified card(s)";
          },
          promoteCard: () => ({ ok: true }),
          saveEditedCard: async () => ({ ok: true, savedId: staleCard.id, topicKey: staleCard.topic_key }),
          promotePendingDraft: async () => ({ ok: true, savedId: staleCard.id, topicKey: staleCard.topic_key }),
        },
      });

      // Cycle Cards filter: all -> active -> muted -> stale -> ready
      comp.handleInput!("f"); // active
      comp.handleInput!("f"); // muted
      comp.handleInput!("f"); // stale
      const staleFrame = comp.render(100).map(stripAnsi).join("\n");
      assert.ok(staleFrame.includes("Scope: STALE"));
      assert.ok(staleFrame.includes("stale:allocator-cap"));
      assert.equal(staleFrame.includes("ready:proven-rule"), false);

      comp.handleInput!("f"); // ready
      const readyFrame = comp.render(100).map(stripAnsi).join("\n");
      assert.ok(readyFrame.includes("Scope: READY"));
      assert.ok(readyFrame.includes("ready:proven-rule"));
      assert.equal(readyFrame.includes("stale:allocator-cap"), false);

      // Cycle back to all and search by cited path "allocator.ts"
      comp.handleInput!("f"); // repo
      comp.handleInput!("f"); // global
      comp.handleInput!("f"); // all
      comp.handleInput!("/");
      for (const ch of "allocator.ts") comp.handleInput!(ch);
      comp.handleInput!("\r");
      const searchFrame = comp.render(100).map(stripAnsi).join("\n");
      assert.ok(searchFrame.includes("stale:allocator-cap"));
      assert.equal(searchFrame.includes("ready:proven-rule"), false);

      // Switch to Pending tab and cycle f: all -> verified -> corrections -> init
      comp.handleInput!("2");
      comp.handleInput!("f"); // verified
      const pVerFrame = comp.render(100).map(stripAnsi).join("\n");
      assert.ok(pVerFrame.includes("Filter: VERIFIED"));
      assert.ok(pVerFrame.includes("Verified fix lesson"));
      assert.equal(pVerFrame.includes("Init runner script"), false);

      comp.handleInput!("f"); // corrections
      const pCorrFrame = comp.render(100).map(stripAnsi).join("\n");
      assert.ok(pCorrFrame.includes("Filter: CORRECTIONS"));
      assert.ok(pCorrFrame.includes("(×3)"));
      assert.equal(pCorrFrame.includes("Verified fix lesson"), false);

      // Regression: pressing `a` while filtered on Pending emits only the visible filtered ids
      let filteredCurateResult: MemoryPanelActionResult | undefined;
      const filteredComp = createMemoryPanelComponent({
        tui: { requestRender: () => {} },
        theme: createFakeTheme(),
        initialTab: "pending",
        initialPendingFilter: "corrections",
        done: (res) => {
          filteredCurateResult = res;
        },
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
          saveEditedCard: async () => ({ ok: true, savedId: staleCard.id, topicKey: staleCard.topic_key }),
          promotePendingDraft: async () => ({ ok: true, savedId: staleCard.id, topicKey: staleCard.topic_key }),
        },
      });
      filteredComp.handleInput!("a");
      assert.deepEqual(filteredCurateResult, {
        type: "curate_lessons",
        ids: ["p-corr"],
      });

      comp.handleInput!("f"); // init
      const pInitFrame = comp.render(100).map(stripAnsi).join("\n");
      assert.ok(pInitFrame.includes("Filter: INIT"));
      assert.ok(pInitFrame.includes("Init runner script"));
      assert.equal(pInitFrame.includes("(×3)"), false);

      // Switch to Health & Mode tab and trigger "Refresh anchor-verified digests" (index 7)
      comp.handleInput!("3");
      comp.handleInput!("j"); // 1: mode_lexical
      comp.handleInput!("j"); // 2: mode_observe
      comp.handleInput!("j"); // 3: mode_off
      comp.handleInput!("j"); // 4: doctor
      comp.handleInput!("j"); // 5: explain_why
      comp.handleInput!("j"); // 6: repair_renames
      comp.handleInput!("j"); // 7: refresh_digests
      const healthFrame = comp.render(100).map(stripAnsi).join("\n");
      assert.ok(healthFrame.includes("Mode: lexical"));
      assert.ok(healthFrame.includes("Refresh anchor-verified digests"));
      assert.ok(healthFrame.includes("Prune orphaned cards"));
      comp.handleInput!("\r");
      await new Promise((r) => setImmediate(r));
      assert.equal(refreshedCalls, 1);
    } finally {
      db.close();
      env.cleanup();
    }
  });

  it("editor round-trips capture sha256-less citations, refresh unanchored stale cards, keep drifted anchors visible, and preserve TUI filters", async () => {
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

      // 1. Seed one unanchored stale card and one anchored stale card
      const allocPath = path.join(env.repoRoot, "src", "allocator.ts");
      const otherPath = path.join(env.repoRoot, "src", "unanchored.ts");
      fs.writeFileSync(otherPath, "export const TIMEOUT_MS = 1000;\n", "utf8");

      const { repoId } = resolveCanonicalRepo(env.repoRoot);
      const dbSeed = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
      const unanchoredCard = saveMemory(dbSeed, {
        repoId,
        repoRoot: env.repoRoot,
        globalDir: env.globalDir,
        scope: "repo",
        topicKey: "stale:unanchored",
        kind: "constraint",
        title: "Old unanchored title",
        content:
          "When changing TIMEOUT_MS in src/unanchored.ts: avoid 0ms -> instead keep a positive timeout.",
        citations: captureCitations(env.repoRoot, [{ path: "src/unanchored.ts" }]),
      });
      const anchoredCard = saveMemory(dbSeed, {
        repoId,
        repoRoot: env.repoRoot,
        globalDir: env.globalDir,
        scope: "repo",
        topicKey: "stale:anchored",
        kind: "constraint",
        title: "Old anchored title",
        content:
          "When sizing allocator in src/allocator.ts: avoid exceeding 65536 -> instead keep MAX_CONTEXT_TOKENS = 65536.",
        citations: captureCitations(env.repoRoot, [
          { path: "src/allocator.ts", anchor: "MAX_CONTEXT_TOKENS = 65536" },
        ]),
      });
      dbSeed.close();

      // Drift both cited files
      fs.writeFileSync(otherPath, "export const TIMEOUT_MS = 2000;\n", "utf8");
      fs.writeFileSync(allocPath, "export const MAX_CONTEXT_TOKENS = 131072;\n", "utf8");

      // Also stage a pending lesson with NO touchedFiles to test adding sha256-less citation in editor
      writePendingLessons(env.repoRoot, [
        {
          id: "pending-add-cite",
          timestamp: new Date().toISOString(),
          evidenceKind: "verified_fix",
          touchedFiles: [],
          failedCommand: "npm test",
          passingCommand: "npm run test:fast",
          errorExcerpt: "timeout",
          userGoal: "Run fast tests",
        },
      ]);

      const frames: string[] = [];
      let step = 0;
      let editorStep = 0;

      ctx = {
        cwd: env.repoRoot,
        mode: "tui",
        hasUI: true,
        isProjectTrusted: () => true,
        ui: {
          theme: createFakeTheme(),
          notify: () => {},
          setStatus: () => {},
          confirm: async () => false,
          custom: async (
            factory: (
              tui: { requestRender(): void },
              theme: Theme,
              kb: undefined,
              done: (r: MemoryPanelActionResult) => void,
            ) => { render(w: number): string[]; handleInput?(d: string): void },
          ) => {
            step += 1;
            let resolved!: MemoryPanelActionResult;
            const comp = factory(
              { requestRender: () => {} },
              createFakeTheme(),
              undefined,
              (r) => {
                resolved = r;
              },
            );
            frames.push(comp.render(110).map(stripAnsi).join("\n"));
            if (step === 1) {
              // Filter Cards -> STALE (f x3) and edit first visible stale card (anchored)
              comp.handleInput!("f"); // active
              comp.handleInput!("f"); // muted
              comp.handleInput!("f"); // stale
              comp.handleInput!("e");
            } else if (step === 2) {
              // Must STILL be on Scope: STALE after edit; edit unanchored card (move down if needed)
              if (frames[1]!.includes("stale:unanchored")) {
                comp.handleInput!("j");
              }
              comp.handleInput!("e");
            } else if (step === 3) {
              // Switch to Pending tab, filter VERIFIED, promote with sha256-less citation
              comp.handleInput!("2");
              comp.handleInput!("f"); // verified
              comp.handleInput!("e");
            } else {
              comp.handleInput!("q");
            }
            return resolved;
          },
          editor: async (_title: string, initialText: string) => {
            editorStep += 1;
            if (editorStep === 1 || editorStep === 2) {
              // Title-only edit on existing stale cards
              return initialText.replace(/title: "Old (.*?) title"/, 'title: "New $1 title"');
            }
            // Pending promotion: add citation JSON WITHOUT sha256
            return initialText.replace(
              "citations: []",
              'citations: [{"path":"src/unanchored.ts","anchor":"TIMEOUT_MS = 2000"}]',
            );
          },
        },
        modelRegistry: { getAll: () => [] },
        sessionManager: {
          getSessionId: () => "s-cite-roundtrip",
          buildContextEntries: () => [],
          getBranch: () => [],
        },
      } as unknown as ExtensionCommandContext;

      await registeredCmd!.handler("ui", ctx);

      // Frame 2 must preserve Scope: STALE across edit round-trip
      assert.ok(frames[1]!.includes("Scope: STALE"), "Cards filter must persist across editor loop-back");
      // Frame 4 must preserve Filter: VERIFIED on Pending tab across edit round-trip
      assert.ok(frames[3]!.includes("Filter: VERIFIED"), "Pending filter must persist across editor loop-back");

      const dbAfter = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
      const anchoredAfter = readMemoryDetails(dbAfter, { repoId, topicKey: "stale:anchored" });
      const unanchoredAfter = readMemoryDetails(dbAfter, { repoId, topicKey: "stale:unanchored" });
      const promotedList = listEffectiveMemories(dbAfter, repoId, { includeMuted: true });
      dbAfter.close();

      // Anchored card with unfixed anchor MUST remain drifted (old sha256 + anchor preserved)
      assert.equal(anchoredAfter?.card.citations[0]?.sha256, anchoredCard.citations[0]?.sha256);
      assert.equal(anchoredAfter?.card.citations[0]?.anchor, "MAX_CONTEXT_TOKENS = 65536");

      // Unanchored card reviewed & saved MUST have its sha256 refreshed to live disk
      assert.notEqual(unanchoredAfter?.card.citations[0]?.sha256, unanchoredCard.citations[0]?.sha256);
      assert.equal(
        verifyCitations(env.repoRoot, unanchoredAfter!.card.citations).status,
        "verified_fresh",
      );

      // Pending promotion with sha256-less citation MUST capture live sha256 + anchor
      const promoted = promotedList.find((c) => c.topic_key !== "stale:anchored" && c.topic_key !== "stale:unanchored");
      assert.ok(promoted, "Promoted pending card must exist");
      assert.equal(promoted.citations.length, 1);
      assert.equal(promoted.citations[0]?.path, "src/unanchored.ts");
      assert.equal(promoted.citations[0]?.anchor, "TIMEOUT_MS = 2000");
      assert.equal(promoted.citations[0]?.sha256.length, 64);
    } finally {
      if (ctx) {
        for (const fn of handlers.get("session_shutdown") ?? []) {
          await fn({ type: "session_shutdown", reason: "quit" }, ctx);
        }
      }
      env.cleanup();
    }
  });

  it("renders LEXICAL footer/header badges, supports prune_orphans health action, and pre-fills paths: on Pending e promotion", async () => {
    const lexicalBadge = stripAnsi(
      formatMemrecFooterStatus({
        effectiveMode: "lexical",
        cardCount: 3,
        pendingCount: 1,
        lastRecalledCount: 1,
        theme: createFakeTheme(),
        interactiveTui: true,
      }) ?? "",
    );
    assert.ok(lexicalBadge.includes("◆") && lexicalBadge.includes("LEXICAL"));
    assert.ok(lexicalBadge.includes("3 cards") && lexicalBadge.includes("1 pending"));
    assert.equal(
      formatMemrecFooterStatus({
        effectiveMode: "lexical",
        cardCount: 3,
        pendingCount: 0,
        lastRecalledCount: 0,
        interactiveTui: false,
      }),
      undefined,
    );

    const env = createTempRepo();
    const srcFile = path.join(env.repoRoot, "src", "codec.ts");
    fs.mkdirSync(path.dirname(srcFile), { recursive: true });
    fs.writeFileSync(srcFile, "export const CODEC_VER = 2;\n", "utf8");
    const db = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
    const { repoId } = resolveCanonicalRepo(env.repoRoot);
    let prunedCalls = 0;
    let modeValue: MemrecConfiguredMode = "lexical";
    let effectiveModeValue: MemrecEffectiveMode = "lexical";
    try {
      const comp = createMemoryPanelComponent({
        tui: { requestRender: () => {} },
        theme: createFakeTheme(),
        done: () => {},
        initialTab: "health",
        handlers: {
          getSnapshot: () => ({
            repoId,
            repoRoot: env.repoRoot,
            storeRoot: env.repoRoot,
            db,
            config: {
              mode: modeValue,
              maxInject: 1,
              alpha: 0.05,
              minAuroc: 0.75,
              stage1Limit: 4,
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
            effectiveModeValue = m === "enforce" ? "observe" : m;
            return { effectiveMode: effectiveModeValue };
          },
          updateStatus: () => {},
          runInit: async () => "ok",
          runDoctor: async () => ({ report: {} as never, formatted: "ok" }),
          explainWhy: () => "memrec why — last 1 decision(s)",
          repairRenames: async () => "Repaired 1 card(s): billing:invoice-total.",
          runCalibrate: async () => "ok",
          runReindex: async () => "ok",
          pruneOrphans: async () => {
            prunedCalls += 1;
            return "Pruned (muted) 1 orphaned card(s): old:dead.";
          },
          promoteCard: () => ({ ok: true }),
          saveEditedCard: async () => ({ ok: true, savedId: 1, topicKey: "x" }),
          promotePendingDraft: async () => ({ ok: true, savedId: 1, topicKey: "x" }),
        },
      });
      const frame = comp.render(100).map(stripAnsi).join("\n");
      assert.ok(frame.includes("◆ LEXICAL"));
      assert.ok(frame.includes("LEXICAL 0-RPC mode"));
      assert.ok(frame.includes("Mode: LEXICAL (current)"));
      assert.ok(frame.includes("Explain recent recall (/memrec why)"));
      assert.ok(frame.includes("Repair renamed citations"));
      // Trigger explain_why (index 5)
      for (let i = 0; i < 5; i += 1) comp.handleInput!("j");
      comp.handleInput!("\r");
      const whyFrame = comp.render(100).map(stripAnsi).join("\n");
      assert.ok(whyFrame.includes("Recent Recall Trace"));
      assert.ok(whyFrame.includes("memrec why — last 1 decision(s)"));
      // Trigger repair_renames (index 6) clears prior trace text
      comp.handleInput!("j");
      comp.handleInput!("\r");
      await new Promise((r) => setImmediate(r));
      // Navigate from index 6 -> prune_orphans (index 8)
      comp.handleInput!("j");
      comp.handleInput!("j");
      comp.handleInput!("\r");
      await new Promise((r) => setImmediate(r));
      assert.equal(prunedCalls, 1);

      // Pending `e` editor pre-fills `paths: ["src/codec.ts"]` for single-file verified_fix and renders [RULE] + L2 details for init_claude_rule
      writePendingLessons(env.repoRoot, [
        {
          id: "prefill-paths-1",
          timestamp: new Date().toISOString(),
          evidenceKind: "verified_fix",
          touchedFiles: ["src/codec.ts"],
          failedCommand: "npm test",
          errorExcerpt: "bad header byte",
          passingCommand: "npm test",
          userGoal: "Fix codec header",
          source: "compaction",
        },
        {
          id: "init-claude-rule-test1",
          timestamp: new Date().toISOString(),
          evidenceKind: "init_claude_rule",
          touchedFiles: [],
          failedCommand: "",
          errorExcerpt: ".claude/rules/api/auth.md",
          passingCommand: null,
          userGoal: "Strict JWT issuer check",
          topicKey: "rule:api-auth",
          title: "Strict JWT issuer check",
          paths: ["src/api/**/*.ts"],
          details: "Always validate iss and aud before trusting scopes.",
          source: "init",
        },
      ]);
      const rulePendingComp = createMemoryPanelComponent({
        tui: { requestRender: () => {} },
        theme: createFakeTheme(),
        done: () => {},
        initialTab: "pending",
        handlers: {
          getSnapshot: () => ({
            repoId,
            repoRoot: env.repoRoot,
            storeRoot: env.repoRoot,
            db,
            config: {
              mode: "lexical",
              maxInject: 1,
              alpha: 0.05,
              minAuroc: 0.75,
              stage1Limit: 4,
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
            effectiveMode: "lexical",
            activeInjectedIds: new Set(),
            sessionModifiedFiles: new Set(),
            currentRunTopicKeysAccessed: new Set(),
          }),
          getGlobalMemoriesDir: () => env.globalDir,
          setMode: () => ({ effectiveMode: "lexical" }),
          updateStatus: () => {},
          runInit: async () => "ok",
          runDoctor: async () => ({ report: {} as never, formatted: "ok" }),
          runCalibrate: async () => "ok",
          runReindex: async () => "ok",
          promoteCard: () => ({ ok: true }),
          saveEditedCard: async () => ({ ok: true, savedId: 1, topicKey: "x" }),
          promotePendingDraft: async () => ({ ok: true, savedId: 1, topicKey: "x" }),
        },
      });
      const pendingFrame = rulePendingComp.render(100).map(stripAnsi).join("\n");
      assert.ok(pendingFrame.includes("[RULE]"), `Expected [RULE] badge in Pending tab:\n${pendingFrame}`);
      // Also verify `e` promotion passes lesson.details into serializeMemoryMarkdown
      let ruleDraft = "";
      const ruleCtx = {
        ui: {
          custom: async (factory: (tui: { requestRender(): void }, theme: Theme, kb: undefined, done: (res: MemoryPanelActionResult) => void) => { handleInput?(d: string): void }) => {
            let resolveFn!: (res: MemoryPanelActionResult) => void;
            const p = new Promise<MemoryPanelActionResult>((r) => { resolveFn = r; });
            const c = factory({ requestRender: () => {} }, createFakeTheme(), undefined, resolveFn);
            if (!ruleDraft) {
              c.handleInput!("j");
              c.handleInput!("e");
            } else {
              c.handleInput!("q");
            }
            return p;
          },
          editor: async (_title: string, initialText: string) => {
            ruleDraft = initialText;
            return undefined;
          },
          confirm: async () => false,
        },
      } as unknown as ExtensionCommandContext;
      await runMemoryPanelSession({
        ctx: ruleCtx,
        initialTab: "pending",
        handlers: {
          getSnapshot: () => ({
            repoId,
            repoRoot: env.repoRoot,
            storeRoot: env.repoRoot,
            db,
            config: {
              mode: "lexical",
              maxInject: 1,
              alpha: 0.05,
              minAuroc: 0.75,
              stage1Limit: 4,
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
            effectiveMode: "lexical",
            activeInjectedIds: new Set(),
            sessionModifiedFiles: new Set(),
            currentRunTopicKeysAccessed: new Set(),
          }),
          getGlobalMemoriesDir: () => env.globalDir,
          setMode: () => ({ effectiveMode: "lexical" }),
          updateStatus: () => {},
          runInit: async () => "ok",
          runDoctor: async () => ({ report: {} as never, formatted: "ok" }),
          runCalibrate: async () => "ok",
          runReindex: async () => "ok",
          promoteCard: () => ({ ok: true }),
          saveEditedCard: async () => ({ ok: true, savedId: 1, topicKey: "x" }),
          promotePendingDraft: async () => ({ ok: true, savedId: 1, topicKey: "x" }),
        },
      });
      assert.ok(ruleDraft.includes('paths: ["src/api/**/*.ts"]'), `Expected rule paths in editor:\n${ruleDraft}`);
      assert.ok(ruleDraft.includes("Always validate iss and aud"), `Expected rule details in editor:\n${ruleDraft}`);
      let capturedDraft = "";
      let savedText = "";
      const fakeCtx = {
        ui: {
          custom: async (factory: (tui: { requestRender(): void }, theme: Theme, kb: undefined, done: (res: MemoryPanelActionResult) => void) => { handleInput?(d: string): void }) => {
            let resolveFn!: (res: MemoryPanelActionResult) => void;
            const p = new Promise<MemoryPanelActionResult>((r) => { resolveFn = r; });
            const c = factory({ requestRender: () => {} }, createFakeTheme(), undefined, resolveFn);
            if (!savedText) {
              c.handleInput!("e");
            } else {
              c.handleInput!("q");
            }
            return p;
          },
          editor: async (_title: string, initialText: string) => {
            capturedDraft = initialText;
            savedText = initialText.replace(
              "<describe verified code fix>",
              "use big-endian header byte.",
            );
            return savedText;
          },
          confirm: async () => false,
        },
      } as unknown as ExtensionCommandContext;

      await runMemoryPanelSession({
        ctx: fakeCtx,
        initialTab: "pending",
        handlers: {
          getSnapshot: () => ({
            repoId,
            repoRoot: env.repoRoot,
            storeRoot: env.repoRoot,
            db,
            config: {
              mode: "lexical",
              maxInject: 1,
              alpha: 0.05,
              minAuroc: 0.75,
              stage1Limit: 4,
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
            effectiveMode: "lexical",
            activeInjectedIds: new Set(),
            sessionModifiedFiles: new Set(),
            currentRunTopicKeysAccessed: new Set(),
          }),
          getGlobalMemoriesDir: () => env.globalDir,
          setMode: () => ({ effectiveMode: "lexical" }),
          updateStatus: () => {},
          runInit: async () => "ok",
          runDoctor: async () => ({ report: {} as never, formatted: "ok" }),
          runCalibrate: async () => "ok",
          runReindex: async () => "ok",
          promoteCard: () => ({ ok: true }),
          saveEditedCard: async () => ({ ok: true, savedId: 1, topicKey: "x" }),
          promotePendingDraft: async ({ editedText }) => {
            const parsed = parseMemoryMarkdown(editedText, { scope: "repo" });
            assert.deepEqual(parsed.paths, ["src/codec.ts"]);
            return { ok: true, savedId: 9, topicKey: parsed.topic_key };
          },
        },
      });
      assert.ok(capturedDraft.includes('paths: ["src/codec.ts"]'), `Expected paths pre-fill in draft:\n${capturedDraft}`);
    } finally {
      db.close();
      env.cleanup();
    }
  });

  it("matches @earendil-works/pi-tui visibleWidth on busy emoji, tabs, RGI emoji, colon-SGR, OSC-8, narrow widths, astral Backspace, paths search & pending details", async () => {
    const piTuiUtilsUrl = pathToFileURL(
      path.resolve(import.meta.dirname, "../node_modules/@earendil-works/pi-tui/dist/utils.js"),
    ).href;
    const { visibleWidth: piTuiVisibleWidth } = (await import(piTuiUtilsUrl)) as {
      visibleWidth: (s: string) => number;
    };

    const samples = [
      "⏳ Running Doctor audit...",
      "a\tb\tc",
      "✅ passed ❌ failed ⚡ fast",
      "\x1b[4:3m\x1b[38:2:255:0:0mcolon-sgr\x1b[0m",
      "\x1b]8;;https://example.com\x07link\x1b]8;;\x07",
    ];
    for (const s of samples) {
      assert.equal(visibleWidth(s), piTuiVisibleWidth(s), `visibleWidth mismatch for ${JSON.stringify(s)}`);
    }

    const clippedOsc = truncateAnsi("\x1b]8;;https://example.com\x07abcdefghij\x1b]8;;\x07", 5);
    assert.ok(piTuiVisibleWidth(clippedOsc) <= 5);
    assert.ok(clippedOsc.includes("\x1b]8;;\x07"));

    const env = createTempRepo();
    const { repoId } = resolveCanonicalRepo(env.repoRoot);
    const db = openSqlite(path.join(env.repoRoot, ".pi", "memory.sqlite"));
    try {
      saveMemory(db, {
        repoId,
        repoRoot: env.repoRoot,
        globalDir: env.globalDir,
        scope: "repo",
        topicKey: "ui:paths-rule",
        kind: "constraint",
        title: "UI paths rule",
        content: "When editing widget files: avoid raw slicing -> instead respect grapheme cluster width.",
        paths: ["src/widgets/**/*.ts"],
      });
      writePendingLessons(env.repoRoot, [
        {
          id: "pending-ui-detail",
          timestamp: new Date().toISOString(),
          evidenceKind: "verified_fix",
          touchedFiles: ["src/widgets/box.ts"],
          failedCommand: "npm test",
          errorExcerpt: "width mismatch",
          passingCommand: "npm test -- --watch=false",
          userGoal: "Fix narrow frame width",
          editExcerpt: "- slice(0, -1)\n+ Array.from(q).slice(0, -1)",
          details: "Full L2 pending rule details body for preview.",
          source: "compaction",
        },
      ]);

      const panel = createMemoryPanelComponent({
        tui: { requestRender() {} },
        theme: createFakeTheme(),
        initialTab: "cards",
        done: () => {},
        handlers: {
          getSnapshot: () => ({
            repoId,
            repoRoot: env.repoRoot,
            storeRoot: env.repoRoot,
            db,
            config: {
              mode: "observe",
              maxInject: 1,
              alpha: 0.05,
              minAuroc: 0.75,
              stage1Limit: 4,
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
          saveEditedCard: async () => ({ ok: true, savedId: 1, topicKey: "x" }),
          promotePendingDraft: async () => ({ ok: true, savedId: 1, topicKey: "x" }),
        },
      });

      // Narrow width clamp (< 44 cols)
      for (const line of panel.render(30)) {
        assert.ok(piTuiVisibleWidth(line) <= 30, `Line exceeded width 30: ${piTuiVisibleWidth(line)} (${JSON.stringify(line)})`);
      }

      // Paths shown and searchable on Cards tab
      const cardsWide = panel.render(100).map((l) => stripAnsi(l)).join("\n");
      assert.ok(cardsWide.includes("Paths:"));
      assert.ok(cardsWide.includes("src/widgets/**/*.ts"));
      panel.handleInput!("/");
      panel.handleInput!("widgets");
      panel.handleInput!("🧠");
      panel.handleInput!("\x7f");
      panel.handleInput!("\r");
      const filteredCards = panel.render(100).map((l) => stripAnsi(l)).join("\n");
      assert.ok(filteredCards.includes("ui:paths-rule"), "Expected astral Backspace to cleanly restore widgets filter");

      // Pending tab displays Edit Diff and Details
      panel.handleInput!("2");
      const pendingWide = panel.render(100).map((l) => stripAnsi(l)).join("\n");
      assert.ok(pendingWide.includes("Edit Diff:"));
      let seenDetails = pendingWide.includes("Full L2 pending rule details body");
      for (let i = 0; i < 30 && !seenDetails; i += 1) {
        panel.handleInput!("J");
        seenDetails = panel.render(100).map((l) => stripAnsi(l)).join("\n").includes("Full L2 pending rule details body");
      }
      assert.ok(seenDetails, "Expected pending L2 details preview in detail pane");
    } finally {
      db.close();
      env.cleanup();
    }
  });
});
