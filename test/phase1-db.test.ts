import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import test from "node:test";
import {
  MAX_CARD_PATHS,
  MAX_PURE_LEXICAL_AUTO_CANDIDATES,
  buildSafeFtsOrQuery,
  compilePosixGlob,
  ensurePiRuntimeGitignore,
  isCompoundTechnicalToken,
  isSensitiveFilePath,
  normalizePathGlobs,
  openSqlite,
  parseMemoryMarkdown,
  readDefaultGitBranchRef,
  readGitBranchName,
  readMemoryDetails,
  recallCandidates,
  recallCitedFileCandidates,
  recallPathGlobCandidates,
  recordServeOutcome,
  redactSecretsAndPrivate,
  resolveCanonicalRepo,
  runAssociativePpr,
  saveMemory,
  serializeMemoryMarkdown,
  syncMarkdownDirsToSqlite,
  tokenizeCodeAndText,
  validateMemoryContent,
  writeFileAtomicSync,
} from "../src/db.ts";
import {
  anchorMatchesLiveText,
  captureCitations,
  scrubSensitiveInlinePaths,
  verifyCitations,
} from "../src/verify.ts";
import { promoteMemoryToSkill } from "../src/lifecycle-tools.ts";

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

test("Gate 1: Hostile FTS5 crash immunity & BM25F field priority", () => {
  const tmp = makeTempDir("memrec-g1-");
  const globalDir = path.join(tmp, "global");
  const db = openSqlite(path.join(tmp, ".pi", "memory.sqlite"));

  try {
    const repoId = "repo_test__11111111";

    // Card 1: matches `--ctx-checkpoints` in title & symbol
    const titleSymCard = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "llama:ctx-checkpoints",
      kind: "constraint",
      title: "Configure --ctx-checkpoints for start.ps1",
      content:
        "When starting llama-server on Windows: avoid dropping cache state -> instead keep --ctx-checkpoints set to 8 in start.ps1.",
      symbols: ["--ctx-checkpoints", "C:/llm/start.ps1"],
    });

    // Card 2: mentions `--ctx-checkpoints` only once deep inside a verbose body
    const bodyOnlyCard = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "misc:verbose-note",
      kind: "constraint",
      title: "General logging and startup buffer sizing rule",
      content:
        "When debugging long startup logs across multiple auxiliary services on Windows workstations: avoid buffering stderr indefinitely in pipes -> instead redirect verbose logs to rotating files even if unrelated flags like --ctx-checkpoints are present on the command line.",
      symbols: ["log_rotate"],
    });

    // 30 adversarial CLI, path, operator, punctuation, and huge-token queries
    const adversarialQueries = [
      "--ctx-checkpoints",
      "-c",
      '"foo:bar"',
      "-baz*",
      "AND OR NOT NEAR/3",
      "C:\\llm\\start.ps1",
      "a".repeat(40_960),
      "",
      "   ",
      "***",
      '""""""',
      "((()))",
      "[[[]]]",
      "foo:bar:baz:qux",
      "NOT -AND +OR ^NEAR",
      "title_tok:secret AND body_tok:leak",
      "foo\u0000bar\u0000baz",
      "-f --no-cache -v -x -1",
      "src\\index.ts::run() => [a|b]",
      "SELECT * FROM memories; DROP TABLE memories;--",
      "123/456/789.0.1-alpha+build",
      "~~~```@@@###$$$%%%",
      "--- ... /// ___",
      "camelCaseSymbol PascalCaseHTTP snake_case_fn",
      "NEAR(foo bar, 5) OR NOT (baz*)",
      '""unclosed "quote test',
      "path/with/many/segments/file.test.ts:42:10",
      "日本語と한국어와 --flag-name",
      "-flag1 -flag2 -flag3 -flag4 -flag5",
      `${"x".repeat(40_960)} --ctx-checkpoints`,
    ];

    assert.equal(adversarialQueries.length, 30);
    for (const q of adversarialQueries) {
      const fts = buildSafeFtsOrQuery(q);
      assert.equal(typeof fts, "string");
      assert.doesNotThrow(() => {
        recallCandidates(db, { repoId, prompt: q });
      });
    }

    // Verify BM25F field priority: title/symbol match outranks verbose body-only mention
    const results = recallCandidates(db, {
      repoId,
      prompt: "--ctx-checkpoints",
    });
    assert.ok(results.length >= 2);
    assert.equal(results[0].id, titleSymCard.id);
    assert.equal(results[1].id, bodyOnlyCard.id);
    assert.equal(results[0].bm25Rank, 1);

    // Verify path normalization preserves C:\llm\start.ps1 recall
    const pathHits = recallCandidates(db, {
      repoId,
      prompt: "C:\\llm\\start.ps1",
    });
    assert.equal(pathHits[0]?.id, titleSymCard.id);
    assert.ok(tokenizeCodeAndText("C:\\llm\\start.ps1").includes("c:/llm/start.ps1"));
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Gate 2: Dual-scope precedence, L2 details, auto-mute & full Markdown rebuild", () => {
  const tmp = makeTempDir("memrec-g2-");
  const globalDir = path.join(tmp, "global-memories");
  const dbPath = path.join(tmp, ".pi", "memory.sqlite");
  let db = openSqlite(dbPath);

  try {
    const repoId = "repo_dual__22222222";

    const globalUtf8 = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "global",
      topicKey: "powershell:utf8",
      kind: "constraint",
      title: "PowerShell 5.1 UTF-8 output encoding",
      content:
        "When writing JSON from PowerShell 5.1: avoid default Out-File UTF-16LE encoding -> instead pass -Encoding utf8 to prevent BOM corruption.",
      symbols: ["Out-File", "-Encoding"],
    });

    // Global card that will be overridden by a repo card with the same topic_key
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "global",
      topicKey: "build:runtime",
      kind: "constraint",
      title: "Global default Node runtime rule",
      content:
        "When running local TypeScript scripts globally: avoid legacy Node 18 -> instead use Node 22+ with native TypeScript execution.",
      symbols: ["node"],
    });

    const repoOverride = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "build:runtime",
      kind: "constraint",
      title: "Repo-specific Node 24 sqlite runtime rule",
      content:
        "When running tests in this repo: avoid native C++ sqlite addons -> instead rely on node:sqlite DatabaseSync or bun:sqlite.",
      symbols: ["node:sqlite", "bun:sqlite"],
    });

    const longDetails = "Detail line verifying L2 lazy loading from disk.\n".repeat(32).trim();
    assert.ok(longDetails.length >= 1400 && longDetails.length <= 3000);

    const repoWithDetails = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "sqlite:wal-lock",
      kind: "root_cause",
      title: "SQLite WAL busy timeout lock rule",
      content:
        "When opening derived SQLite indexes across hooks: avoid default 0ms lock timeout -> instead set busy_timeout=3000 and see [[powershell:utf8]].",
      details: longDetails,
      symbols: ["busy_timeout", "journal_mode"],
    });

    // Repo overrides global on colliding topic_key with 0 shadow duplicates
    const runtimeHits = recallCandidates(db, {
      repoId,
      prompt: "runtime node sqlite",
      limit: 10,
    });
    const matchingTopic = runtimeHits.filter((c) => c.topic_key === "build:runtime");
    assert.equal(matchingTopic.length, 1);
    assert.equal(matchingTopic[0].id, repoOverride.id);
    assert.equal(matchingTopic[0].scope, "repo");

    // Global non-colliding card is recalled alongside repo cards
    const utf8Hits = recallCandidates(db, {
      repoId,
      prompt: "PowerShell Out-File UTF-16LE",
    });
    assert.equal(utf8Hits[0]?.id, globalUtf8.id);
    assert.equal(utf8Hits[0]?.scope, "global");

    // Read L2 details + 1-hop linked L1 card
    const detailsRes = readMemoryDetails(db, {
      repoId,
      topicKey: "sqlite:wal-lock",
    });
    assert.ok(detailsRes);
    assert.equal(detailsRes.card.has_details, 1);
    assert.equal(detailsRes.details, longDetails);
    assert.ok(detailsRes.linkedCards.some((c) => c.topic_key === "powershell:utf8"));

    // Verify recordServeOutcome: ignored_streak resets on touch, auto-mutes at 5
    recordServeOutcome(db, { id: globalUtf8.id, touched: false });
    recordServeOutcome(db, { id: globalUtf8.id, touched: false });
    recordServeOutcome(db, { id: globalUtf8.id, touched: true });
    let afterTouch = readMemoryDetails(db, { repoId, id: globalUtf8.id });
    assert.equal(afterTouch?.card.used_count, 1);
    assert.equal(afterTouch?.card.ignored_streak, 0);

    for (let i = 0; i < 5; i += 1) {
      recordServeOutcome(db, { id: repoOverride.id, touched: false });
    }
    const mutedDetails = readMemoryDetails(db, { repoId, id: repoOverride.id });
    assert.equal(mutedDetails?.card.auto_inject, 0);
    assert.equal(mutedDetails?.card.ignored_streak, 5);
    const hitsAfterMute = recallCandidates(db, { repoId, prompt: "node:sqlite bun:sqlite" });
    assert.ok(!hitsAfterMute.some((c) => c.id === repoOverride.id));

    // Delete SQLite entirely, hand-edit a .md file, and rebuild 100% from disk
    db.close();
    for (const suffix of ["", "-wal", "-shm"]) {
      const target = `${dbPath}${suffix}`;
      if (fs.existsSync(target)) fs.unlinkSync(target);
    }

    const editedMdPath = repoWithDetails.md_abs_path;
    const oldMd = fs.readFileSync(editedMdPath, "utf8");
    const editedMd = oldMd.replace(
      "SQLite WAL busy timeout lock rule",
      "Hand-edited SQLite WAL lock rule with custom marker",
    );
    fs.writeFileSync(editedMdPath, editedMd, "utf8");

    db = openSqlite(dbPath);
    const syncRes = syncMarkdownDirsToSqlite(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
    });
    assert.equal(syncRes.errors.length, 0);
    assert.equal(syncRes.upserted, 4);

    // Verify recovered FTS5, hand-edited title, repo-over-global precedence, and CSR graph link
    const rebuiltHits = recallCandidates(db, {
      repoId,
      prompt: "Hand-edited custom marker WAL",
    });
    assert.equal(rebuiltHits[0]?.topic_key, "sqlite:wal-lock");
    assert.equal(
      rebuiltHits[0]?.title,
      "Hand-edited SQLite WAL lock rule with custom marker",
    );
    const rebuiltDetails = readMemoryDetails(db, {
      repoId,
      topicKey: "sqlite:wal-lock",
    });
    assert.equal(rebuiltDetails?.details, longDetails);
    assert.ok(rebuiltDetails?.linkedCards.some((c) => c.topic_key === "powershell:utf8"));
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Gate 3: HippoRAG CSR PPR hub suppression vs. coupled [[wikilink]] recall", () => {
  const tmp = makeTempDir("memrec-g3-");
  const globalDir = path.join(tmp, "global");
  const db = openSqlite(path.join(tmp, ".pi", "memory.sqlite"));

  try {
    const repoId = "repo_hippo__33333333";
    const pkgPath = path.join(tmp, "package.json");
    fs.writeFileSync(pkgPath, '{"name":"hub-demo","version":"1.0.0"}\n', "utf8");
    const pkgCitation = captureCitations(tmp, ["package.json"]);
    assert.equal(pkgCitation.length, 1);

    // Seed 60 background cards all citing the hub file `package.json`
    const bgIds: number[] = [];
    for (let i = 1; i <= 60; i += 1) {
      const bg = saveMemory(db, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: `hub:bg-${i}`,
        kind: "constraint",
        title: `Background package script invariant #${i}`,
        content: `When editing workspace script #${i} in package.json: avoid undocumented npm hook flags -> instead use standard lifecycle target #${i}.`,
        citations: pkgCitation,
      });
      bgIds.push(bg.id);
    }

    // Card A: matches "resize context window", cites hub `package.json`, links [[rocm:pinned-dma]]
    const cardA = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "rocm:wddm-cap",
      kind: "constraint",
      title: "Resize context window safely under WDDM cap",
      content:
        "When you resize context window allocations on WDDM GPUs: avoid exceeding 85% VRAM -> instead cap KV buffers and enable [[rocm:pinned-dma]].",
      citations: pkgCitation,
    });

    // Card B: degree-2 coupled card sharing ZERO words with "resize context window" and NOT citing package.json
    const cardB = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "rocm:pinned-dma",
      kind: "root_cause",
      title: "Page-locked DMA staging ring invariant",
      content:
        "When transferring quantized tensors across PCIe buses: avoid pageable host allocations -> instead reserve pinned DMA staging buffers.",
      symbols: ["hipHostMalloc"],
    });

    // Verify raw CSR PPR ratio: Card B >= 25x generic package.json-only hub neighbors
    const ppr = runAssociativePpr(db, {
      repoId,
      prompt: "resize context window",
      activeFiles: ["package.json"],
      primarySeeds: [{ id: cardA.id, normScore: 1.0 }],
    });

    const cardBPpr = ppr.scoresById.get(cardB.id) ?? 0;
    const maxBgPpr = Math.max(...bgIds.map((id) => ppr.scoresById.get(id) ?? 0));
    assert.ok(cardBPpr > 0, "Card B must receive positive PPR mass");
    assert.ok(maxBgPpr > 0, "Background hub cards receive trace hub PPR mass");
    const suppressionRatio = cardBPpr / maxBgPpr;
    assert.ok(
      suppressionRatio >= 25,
      `Expected Card B PPR / hub neighbor PPR >= 25x, got ${suppressionRatio.toFixed(2)}x`,
    );

    // Verify full 3-way Hybrid wRRF places Card B in top-4 candidates
    const candidates = recallCandidates(db, {
      repoId,
      prompt: "resize context window",
      activeFiles: ["package.json"],
      limit: 12,
    });
    const top4Keys = candidates.slice(0, 4).map((c) => c.topic_key);
    assert.equal(candidates[0]?.topic_key, "rocm:wddm-cap");
    assert.ok(
      top4Keys.includes("rocm:pinned-dma"),
      `Expected rocm:pinned-dma in top-4, got: ${top4Keys.join(", ")}`,
    );
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Gate 4: Worktree unification, contrastive guardrail validation & secret redaction", () => {
  const tmp = makeTempDir("memrec-g4-");
  const globalDir = path.join(tmp, "global");

  try {
    // Set up main repo, nested subdir, and linked .git worktree (pure fs, 0 subprocesses)
    const mainRepo = path.join(tmp, "main-checkout");
    const subDir = path.join(mainRepo, "packages", "core", "src");
    const worktreeDir = path.join(tmp, "linked-worktree");
    const mainGitDir = path.join(mainRepo, ".git");
    const wtGitAdminDir = path.join(mainGitDir, "worktrees", "wt1");

    fs.mkdirSync(subDir, { recursive: true });
    fs.mkdirSync(wtGitAdminDir, { recursive: true });
    fs.mkdirSync(worktreeDir, { recursive: true });

    fs.writeFileSync(
      path.join(mainGitDir, "config"),
      `[core]\n\trepositoryformatversion = 0\n[remote "origin"]\n\turl = git@github.com:example-org/pi-memory-recommender.git\n`,
      "utf8",
    );
    fs.writeFileSync(path.join(wtGitAdminDir, "commondir"), "../..\n", "utf8");
    fs.writeFileSync(
      path.join(worktreeDir, ".git"),
      `gitdir: ${wtGitAdminDir}\n`,
      "utf8",
    );

    const mainInfo = resolveCanonicalRepo(mainRepo);
    const subInfo = resolveCanonicalRepo(subDir);
    const wtInfo = resolveCanonicalRepo(worktreeDir);

    assert.equal(mainInfo.repoId, subInfo.repoId);
    assert.equal(mainInfo.repoId, wtInfo.repoId);
    assert.match(mainInfo.repoId, /^repo_pi-memory-recommender__[0-9a-f]{8}$/);
    assert.equal(path.resolve(subInfo.repoRoot), path.resolve(mainRepo));
    assert.equal(path.resolve(wtInfo.repoRoot), path.resolve(worktreeDir));

    // Also verify identical repoId across worktree when no origin remote exists
    fs.unlinkSync(path.join(mainGitDir, "config"));
    const mainNoOrigin = resolveCanonicalRepo(mainRepo);
    const wtNoOrigin = resolveCanonicalRepo(worktreeDir);
    assert.equal(mainNoOrigin.repoId, wtNoOrigin.repoId);

    // Contrastive guardrail validation rejections
    assert.equal(validateMemoryContent("too short stub").ok, false);
    assert.equal(
      validateMemoryContent(
        "src/\n├── index.ts\n├── db.ts\n└── verify.ts\nProject folder tree overview here.",
      ).ok,
      false,
    );
    assert.equal(
      validateMemoryContent(
        "Write clean code and follow best practices across every module in this repository.",
      ).ok,
      false,
    );
    assert.equal(
      validateMemoryContent(
        "I tried running the build and then I noticed something weird and I thought maybe my laptop was slow today.",
      ).ok,
      false,
    );

    // Secret redaction & sensitive path blocking across .md, SQLite, and buildContextualEmbedText
    const db = openSqlite(path.join(mainRepo, ".pi", "memory.sqlite"));
    try {
      const envPath = path.join(mainRepo, ".env");
      fs.writeFileSync(envPath, "OPENAI_API_KEY=sk-liveSecretToken123456\n", "utf8");
      assert.equal(isSensitiveFilePath(".env"), true);
      assert.equal(isSensitiveFilePath("config/prod.env.local"), true);
      assert.equal(isSensitiveFilePath("certs/server.pem"), true);
      assert.equal(isSensitiveFilePath(".pi/auth.json"), true);
      assert.equal(captureCitations(mainRepo, [".env"]).length, 0);

      const secretSk = "sk-projSuperSecret987654321";
      const secretBearer = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig";
      const secretPrivate = "ULTRA_PRIVATE_SALARY_NUMBER_999999";
      const secretDbPass = "superSecretDbPass42";

      const saved = saveMemory(db, {
        repoId: mainInfo.repoId,
        repoRoot: mainRepo,
        globalDir,
        scope: "repo",
        topicKey: "auth:proxy-headers",
        kind: "constraint",
        title: `Never log Bearer ${secretBearer} or ${secretSk}`,
        content: `When forwarding requests to auxiliary endpoints: avoid echoing Bearer ${secretBearer} or ${secretSk} or https://admin:${secretDbPass}@internal.local <private>${secretPrivate}</private> -> instead strip auth headers.`,
        citations: [
          { path: ".env", sha256: "deadbeef" },
          { path: "src/proxy.ts", sha256: "12345678" },
        ],
        symbols: [`API_KEY=${secretSk}`],
      });

      const mdDisk = fs.readFileSync(saved.md_abs_path, "utf8");
      const dbRow = db
        .prepare<{ title: string; content: string; citations_json: string; symbols_json: string }>(
          `SELECT title, content, citations_json, symbols_json FROM memories WHERE id = ?`,
        )
        .get(saved.id);

      const allSurfaces = [
        mdDisk,
        dbRow?.title ?? "",
        dbRow?.content ?? "",
        dbRow?.citations_json ?? "",
        dbRow?.symbols_json ?? "",
      ].join("\n");

      for (const leak of [secretSk, secretBearer, secretPrivate, secretDbPass, ".env"]) {
        assert.equal(
          allSurfaces.includes(leak),
          false,
          `Found raw secret or sensitive path "${leak}" in persisted output`,
        );
      }
      assert.equal(redactSecretsAndPrivate(`<private>${secretPrivate}</private>`), "");
    } finally {
      db.close();
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Gate 5: JIT citation verifier freshness, non-mutating drift & < 1.5 ms budget", () => {
  const tmp = makeTempDir("memrec-g5-");

  try {
    const f1 = path.join(tmp, "src", "a.ts");
    const f2 = path.join(tmp, "src", "b.ts");
    const f3 = path.join(tmp, "src", "c.ts");
    fs.mkdirSync(path.dirname(f1), { recursive: true });
    fs.writeFileSync(f1, "export const MAX_VRAM_RATIO = 0.85;\nexport const OK = true;\n", "utf8");
    fs.writeFileSync(f2, "export function runWorker() { return 42; }\n", "utf8");
    fs.writeFileSync(f3, "export const PORT = 8082;\n", "utf8");

    const c1 = captureCitations(tmp, [
      { path: "src/a.ts", anchor: "export const MAX_VRAM_RATIO = 0.85;" },
    ]);
    const c2 = captureCitations(tmp, ["src/b.ts"]);
    const c3 = captureCitations(tmp, ["src/c.ts"]);

    assert.equal(verifyCitations(tmp, []).status, "no_citations");
    assert.equal(verifyCitations(tmp, c1).status, "verified_fresh");

    // Edit non-anchor line in f1: SHA changes, verbatim anchor still present -> verified_fresh
    fs.writeFileSync(
      f1,
      "export const MAX_VRAM_RATIO = 0.85;\nexport const OK = false;\n",
      "utf8",
    );
    const stillFresh = verifyCitations(tmp, c1);
    assert.equal(stillFresh.status, "verified_fresh");

    // Mutate anchor line in f1 -> drifted_anchor, and stored sha256 MUST NOT be overwritten
    const originalSha = c1[0].sha256;
    fs.writeFileSync(
      f1,
      "export const MAX_VRAM_RATIO = 0.70;\nexport const OK = false;\n",
      "utf8",
    );
    const drifted = verifyCitations(tmp, c1);
    assert.equal(drifted.status, "drifted_anchor");
    assert.equal(c1[0].sha256, originalSha, "verifyCitations must never overwrite stored sha256");
    assert.equal(drifted.details[0]?.liveExcerpt, "export const MAX_VRAM_RATIO = 0.70;");
    assert.deepEqual(drifted.driftedExcerpts, [
      { path: "src/a.ts", liveExcerpt: "export const MAX_VRAM_RATIO = 0.70;" },
    ]);

    // Verify flag prefix matching (--epoch=v2-strict -> --epoch=v3-strict) & secret scrubbing on liveExcerpt
    const flagFile = path.join(tmp, "test", "run-suite.mjs");
    fs.mkdirSync(path.dirname(flagFile), { recursive: true });
    fs.writeFileSync(
      flagFile,
      [
        "// test runner",
        'import fs from "node:fs";',
        'const EPOCH_FLAG = "--epoch=v2-strict";',
        "export function run() { return EPOCH_FLAG; }",
      ].join("\n") + "\n",
      "utf8",
    );
    const flagCit = captureCitations(tmp, [
      { path: "test/run-suite.mjs", anchor: "--epoch=v2-strict" },
    ]);
    fs.writeFileSync(
      flagFile,
      [
        "// test runner",
        'import fs from "node:fs";',
        'const EPOCH_FLAG = "--epoch=v3-strict"; // API_KEY=supersecret123',
        "export function run() { return EPOCH_FLAG; }",
      ].join("\n") + "\n",
      "utf8",
    );
    const flagDrifted = verifyCitations(tmp, flagCit);
    assert.equal(flagDrifted.status, "drifted_anchor");
    assert.ok(
      flagDrifted.driftedExcerpts[0]?.liveExcerpt.includes('--epoch=v3-strict'),
      `Expected liveExcerpt to surface mutated flag, got: ${flagDrifted.driftedExcerpts[0]?.liveExcerpt}`,
    );
    assert.ok(
      !flagDrifted.driftedExcerpts[0]?.liveExcerpt.includes("supersecret123"),
      "liveExcerpt must scrub secrets",
    );

    // Multi-line and unclosed <private> blocks must never leak into liveExcerpt
    fs.writeFileSync(
      flagFile,
      [
        "// test runner",
        'import fs from "node:fs";',
        "// <private>",
        'const EPOCH_FLAG = "--epoch=v4-secret";',
        "// </private>",
        'const EPOCH_FLAG_PUBLIC = "--epoch=v5-public";',
        "// <private>tenant_token=unclosed-secret-value",
        "export function run() { return EPOCH_FLAG_PUBLIC; }",
      ].join("\n") + "\n",
      "utf8",
    );
    const privDrifted = verifyCitations(tmp, flagCit);
    assert.equal(privDrifted.status, "drifted_anchor");
    const privExcerpt = privDrifted.driftedExcerpts[0]?.liveExcerpt ?? "";
    assert.ok(
      !privExcerpt.includes("v4-secret"),
      `liveExcerpt must not leak multi-line <private> block: ${privExcerpt}`,
    );
    assert.ok(
      !privExcerpt.includes("unclosed-secret-value"),
      `liveExcerpt must not leak unclosed <private> block: ${privExcerpt}`,
    );
    assert.ok(
      privExcerpt.includes("--epoch=v5-public"),
      `liveExcerpt should surface the non-private live line: ${privExcerpt}`,
    );

    // Delete f3 -> orphaned_path
    fs.unlinkSync(f3);
    assert.equal(verifyCitations(tmp, c3).status, "orphaned_path");

    // Timing check across 3 memories (< 1.5 ms after warm OS page cache)
    verifyCitations(tmp, c1);
    verifyCitations(tmp, c2);
    verifyCitations(tmp, c3);

    const t0 = performance.now();
    verifyCitations(tmp, c1);
    verifyCitations(tmp, c2);
    verifyCitations(tmp, c3);
    const elapsedMs = performance.now() - t0;
    assert.ok(
      elapsedMs < 1.5,
      `Expected verifyCitations across 3 memories < 1.5 ms, got ${elapsedMs.toFixed(3)} ms`,
    );
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Gate 6: Latency gate - 100 consecutive 3-way wRRF + CSR PPR queries over 2,000 cards (>= 10,000 edges) at p95 < 5.0 ms", () => {
  const tmp = makeTempDir("memrec-g7-");
  const db = openSqlite(path.join(tmp, ".pi", "memory.sqlite"));

  try {
    const repoId = "repo_perf__77777777";
    const cardCount = 2000;

    // Bulk-seed 2,000 cards with >= 10,000 CSR graph edges inside one transaction
    db.transaction(() => {
      const insMem = db.prepare(
        `INSERT INTO memories (
           scope_id, topic_key, md_abs_path, md_rel_display, md_mtime_ms,
           kind, title, content, has_details,
           symbols_json, links_json, citations_json,
           used_count, ignored_streak, auto_inject, updated_at
         ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, 0, 0, 1, ?)`,
      );
      const insLink = db.prepare(
        `INSERT OR IGNORE INTO memory_links (from_id, to_topic_key) VALUES (?, ?)`,
      );
      const insFts = db.prepare(
        `INSERT INTO memories_fts(rowid, title_tok, symbols_tok, body_tok) VALUES (?, ?, ?, ?)`,
      );

      const now = Date.now();
      for (let i = 0; i < cardCount; i += 1) {
        const topicKey = `perf:card-${i}`;
        const nextLinkA = `perf:card-${(i + 1) % cardCount}`;
        const nextLinkB = `perf:card-${(i + 7) % cardCount}`;
        const fileA = `src/mod-${i % 80}.ts`;
        const fileB = `src/shared-${i % 25}.ts`;
        const symA = `symHandler${i % 150}`;
        const symB = `flag_${i % 100}`;
        const title = `Guardrail ${i} for module ${i % 80} and ${symA}`;
        const content = `When invoking ${symA} in ${fileA}: avoid raw retry loop #${i} -> instead enforce backoff and coordinate with [[${nextLinkA}]].`;
        const symbols = [symA, symB];
        const links = [nextLinkA, nextLinkB];
        const citations = [
          { path: fileA, sha256: "aaaaaaaaaaaaaaaa" },
          { path: fileB, sha256: "bbbbbbbbbbbbbbbb" },
        ];

        const res = insMem.run(
          repoId,
          topicKey,
          path.join(tmp, ".pi", "memories", `perf-card-${i}.md`),
          `.pi/memories/perf-card-${i}.md`,
          now,
          "constraint",
          title,
          content,
          JSON.stringify(symbols),
          JSON.stringify(links),
          JSON.stringify(citations),
          now,
        );
        const id = res.lastInsertRowid;
        insLink.run(id, nextLinkA);
        insLink.run(id, nextLinkB);
        insFts.run(
          id,
          tokenizeCodeAndText(`${topicKey} ${title}`),
          tokenizeCodeAndText(`${symbols.join(" ")} ${fileA} ${fileB}`),
          tokenizeCodeAndText(content),
        );
      }
    });
    db.bumpMutationVersion();

    // Verify graph size (>= 10,000 directed edges) and warm up cache
    const pprCheck = runAssociativePpr(db, {
      repoId,
      prompt: "symHandler10 backoff",
      activeFiles: ["src/mod-10.ts"],
    });
    assert.ok(
      pprCheck.edgeCount >= 10_000,
      `Expected >= 10,000 CSR graph edges, got ${pprCheck.edgeCount}`,
    );

    // Warm up JIT & cache
    recallCandidates(db, {
      repoId,
      prompt: "symHandler10 backoff retry",
      activeFiles: ["src/mod-10.ts"],
    });

    const latenciesMs: number[] = [];
    for (let i = 0; i < 100; i += 1) {
      const modIdx = i % 80;
      const symIdx = i % 150;
      const t0 = performance.now();
      const hits = recallCandidates(db, {
        repoId,
        prompt: `symHandler${symIdx} backoff retry flag_${i % 100}`,
        activeFiles: [`src/mod-${modIdx}.ts`],
        limit: 12,
      });
      const elapsed = performance.now() - t0;
      latenciesMs.push(elapsed);
      assert.ok(hits.length > 0);
    }

    latenciesMs.sort((a, b) => a - b);
    const p95 = latenciesMs[Math.floor(latenciesMs.length * 0.95) - 1];
    assert.ok(
      p95 < 5.0,
      `Expected p95 < 5.0 ms across 100 queries on 2,000 cards (${pprCheck.edgeCount} edges), got ${p95.toFixed(3)} ms`,
    );
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Gate 7: Review regressions - slug collisions, absolute activeFiles & sync resilience", () => {
  const tmp = makeTempDir("memrec-g8-");
  const globalDir = path.join(tmp, "global");
  const dbPath = path.join(tmp, ".pi", "memory.sqlite");
  let db = openSqlite(dbPath);

  try {
    const repoId = "repo_reg__88888888";

    // 1. Slug collision: rocm:wddm and rocm/wddm must not overwrite each other on disk
    const cardColon = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "rocm:wddm",
      kind: "constraint",
      title: "Colon key\nmultiline\ttitle",
      content:
        "When allocating WDDM buffers on Windows: avoid overflowing dedicated VRAM -> instead reserve headroom.",
      symbols: ["hipMalloc"],
    });
    const cardSlash = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "rocm/wddm",
      kind: "constraint",
      title: "Slash key rule",
      content:
        "When allocating shared memory via /dev/rocm: avoid unaligned slices -> instead pad to 4096 bytes.",
      symbols: ["rocmPad"],
    });
    assert.notEqual(cardColon.md_abs_path, cardSlash.md_abs_path);
    assert.equal(cardColon.title, "Colon key multiline title");
    assert.ok(fs.existsSync(cardColon.md_abs_path));
    assert.ok(fs.existsSync(cardSlash.md_abs_path));

    // Delete SQLite and rebuild: both cards must recover intact
    db.close();
    for (const suffix of ["", "-wal", "-shm"]) {
      const target = `${dbPath}${suffix}`;
      if (fs.existsSync(target)) fs.unlinkSync(target);
    }
    db = openSqlite(dbPath);
    const rebuildRes = syncMarkdownDirsToSqlite(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
    });
    assert.equal(rebuildRes.errors.length, 0);
    assert.equal(rebuildRes.upserted, 2);
    assert.ok(readMemoryDetails(db, { repoId, topicKey: "rocm:wddm" }));
    assert.ok(readMemoryDetails(db, { repoId, topicKey: "rocm/wddm" }));
    // Verify case-insensitive lookup via COLLATE NOCASE
    assert.ok(readMemoryDetails(db, { repoId, topicKey: "ROCM:WDDM" }));

    // 2. Absolute paths in activeFiles match repo-relative citations
    const pkgFile = path.join(tmp, "package.json");
    fs.writeFileSync(pkgFile, '{"name":"abs-path-test"}\n', "utf8");
    const pkgCitations = captureCitations(tmp, ["package.json"]);
    const pkgCard = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "build:pkg-script",
      kind: "constraint",
      title: "Package manifest invariant",
      content:
        "When editing package manifest scripts: avoid adding native C++ dependencies -> instead keep dependencies empty.",
      citations: pkgCitations,
    });
    const absHitsWithRoot = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "unrelated wording",
      activeFiles: [pkgFile],
    });
    assert.ok(absHitsWithRoot.some((c) => c.id === pkgCard.id && (c.fileScore ?? 0) > 0));
    const absHitsSuffix = recallCandidates(db, {
      repoId,
      prompt: "unrelated wording",
      activeFiles: [pkgFile],
    });
    assert.ok(absHitsSuffix.some((c) => c.id === pkgCard.id && (c.fileScore ?? 0) > 0));

    // 4. Reject ## Details heading in L1 content & invalid topicKey characters
    assert.equal(
      validateMemoryContent(
        "When writing L1 summaries for memory cards:\n## Details\navoid embedding section headers inside L1.",
      ).ok,
      false,
    );
    assert.throws(() =>
      saveMemory(db, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: "bad\nkey[1]",
        kind: "constraint",
        title: "Bad key",
        content:
          "When validating topic keys: avoid brackets or newlines -> instead use plain colon-separated slugs.",
      }),
    );

    // 5. Hand-edit validation error preserves SQLite metadata; duplicate topic_key is rejected
    recordServeOutcome(db, { id: pkgCard.id, touched: true });
    assert.equal(readMemoryDetails(db, { repoId, id: pkgCard.id })?.card.used_count, 1);

    const origPkgMd = fs.readFileSync(pkgCard.md_abs_path, "utf8");
    const brokenPkgMd = origPkgMd.replace(pkgCard.content, "too short");
    fs.writeFileSync(pkgCard.md_abs_path, brokenPkgMd, "utf8");
    // Bump mtime explicitly so sync detects the change even within the same tick
    const bumped = new Date(Date.now() + 2000);
    fs.utimesSync(pkgCard.md_abs_path, bumped, bumped);

    const dupPath = path.join(path.dirname(cardSlash.md_abs_path), "zz-dup-rocm.md");
    fs.writeFileSync(dupPath, fs.readFileSync(cardSlash.md_abs_path, "utf8"), "utf8");

    const syncRes = syncMarkdownDirsToSqlite(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
    });
    assert.ok(
      syncRes.errors.some((e) => e.file === pkgCard.md_abs_path),
      "Expected validation error for broken hand-edited file",
    );
    assert.ok(
      syncRes.errors.some((e) => e.file === dupPath && e.reason.includes("Duplicate topic_key")),
      "Expected duplicate topic_key error for copied .md file",
    );
    assert.equal(syncRes.deleted, 0);
    assert.equal(readMemoryDetails(db, { repoId, id: pkgCard.id })?.card.used_count, 1);

    // 6. Legacy SQLite upgrade drops embedding_blob / embedding_model and preserves row data
    const legacyDbPath = path.join(tmp, ".pi", "legacy-memory.sqlite");
    const legacySetup = openSqlite(legacyDbPath);
    legacySetup.exec(`
      DROP TABLE memories;
      CREATE TABLE memories (
        id              INTEGER PRIMARY KEY,
        scope_id        TEXT NOT NULL,
        topic_key       TEXT NOT NULL COLLATE NOCASE,
        md_abs_path     TEXT NOT NULL,
        md_rel_display  TEXT NOT NULL,
        md_mtime_ms     INTEGER NOT NULL,
        kind            TEXT NOT NULL CHECK (kind IN ('constraint', 'root_cause', 'dead_end')),
        title           TEXT NOT NULL,
        content         TEXT NOT NULL,
        has_details     INTEGER NOT NULL DEFAULT 0 CHECK (has_details IN (0, 1)),
        symbols_json    TEXT NOT NULL DEFAULT '[]',
        links_json      TEXT NOT NULL DEFAULT '[]',
        citations_json  TEXT NOT NULL DEFAULT '[]',
        embedding_blob  BLOB,
        embedding_model TEXT,
        used_count      INTEGER NOT NULL DEFAULT 0,
        ignored_streak  INTEGER NOT NULL DEFAULT 0,
        auto_inject     INTEGER NOT NULL DEFAULT 1 CHECK (auto_inject IN (0, 1)),
        updated_at      INTEGER NOT NULL,
        UNIQUE(scope_id, topic_key)
      );
    `);
    legacySetup
      .prepare(
        `INSERT INTO memories (
           scope_id, topic_key, md_abs_path, md_rel_display, md_mtime_ms,
           kind, title, content, has_details,
           symbols_json, links_json, citations_json,
           embedding_blob, embedding_model,
           used_count, ignored_streak, auto_inject, updated_at
         ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, '[]', '[]', '[]', ?, ?, 4, 0, 1, ?)`,
      )
      .run(
        repoId,
        "legacy:row",
        path.join(tmp, ".pi", "memories", "legacy-row.md"),
        ".pi/memories/legacy-row.md",
        Date.now(),
        "constraint",
        "Legacy embedded row",
        "When upgrading an older memory database: avoid failing on legacy columns -> instead drop them cleanly on open.",
        new Uint8Array(16),
        "legacy-embed",
        Date.now(),
      );
    legacySetup.close();

    const upgradedDb = openSqlite(legacyDbPath);
    try {
      const cols = upgradedDb
        .prepare<{ name: string }>(`PRAGMA table_info(memories)`)
        .all()
        .map((c) => c.name);
      assert.equal(cols.includes("embedding_blob"), false);
      assert.equal(cols.includes("embedding_model"), false);
      assert.equal(cols.includes("last_used_session_id"), true);
      const legacyCard = readMemoryDetails(upgradedDb, {
        repoId,
        topicKey: "legacy:row",
      });
      assert.equal(legacyCard?.card.used_count, 4);
      const newlySaved = saveMemory(upgradedDb, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: "legacy:after-upgrade",
        kind: "constraint",
        title: "Post-upgrade write",
        content:
          "When writing after schema migration: avoid referencing removed columns -> instead use current schema columns.",
      });
      assert.equal(newlySaved.topic_key, "legacy:after-upgrade");
    } finally {
      upgradedDb.close();
    }

    // 7. Forced reindex purges orphan FTS rows not present in memories
    db.prepare(
      `INSERT INTO memories_fts(rowid, title_tok, symbols_tok, body_tok) VALUES (999999, 'ghostorphantok', '', '')`,
    ).run();
    syncMarkdownDirsToSqlite(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      force: true,
    });
    const orphanFts = db
      .prepare<{ rowid: number }>(`SELECT rowid FROM memories_fts WHERE rowid = 999999`)
      .get();
    assert.equal(orphanFts, undefined);
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Gate 8: Stage-1 pruneLexicalTail trims pure BM25 stragglers while preserving PPR, Leg-2, default search, and 100% golden-turns positive coverage", () => {
  const tmp = makeTempDir("memrec-g8-");
  const globalDir = path.join(tmp, "global");
  const db = openSqlite(path.join(tmp, ".pi", "memory.sqlite"));

  try {
    const repoId = "repo_prune__88888888";
    fs.mkdirSync(path.join(tmp, "src"), { recursive: true });
    fs.writeFileSync(path.join(tmp, "src", "alpha.ts"), "export const alpha = 1;\n", "utf8");
    fs.writeFileSync(path.join(tmp, "src", "beta.ts"), "export const beta = 2;\n", "utf8");
    const alphaCit = captureCitations(tmp, ["src/alpha.ts"]);
    const betaCit = captureCitations(tmp, ["src/beta.ts"]);

    // Top 4 multi-leg anchors matching activeFiles + strong BM25 tokens; top-1 links [[ppr:companion]]
    for (let i = 1; i <= 4; i += 1) {
      saveMemory(db, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: `anchor:top-${i}`,
        kind: "constraint",
        title: `ROCm WDDM allocator pipeline guardrail #${i}`,
        content:
          i === 1
            ? "When sizing ROCm WDDM allocator pipeline buffers: avoid overcommitting VRAM -> instead cap KV slab and enforce [[ppr:companion]]."
            : `When sizing ROCm WDDM allocator pipeline buffers #${i}: avoid unaligned slabs -> instead align buffer chunks to 64MB.`,
        citations: alphaCit,
      });
    }

    // Rank 5+ pure Leg-3 PPR [[wikilink]] companion (0 lexical overlap, no active file citation)
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "ppr:companion",
      kind: "root_cause",
      title: "Page-locked DMA ring invariant",
      content:
        "When streaming quantized tensors across PCIe lanes: avoid pageable host staging -> instead allocate pinned DMA rings.",
      symbols: ["hipHostMalloc"],
    });

    // Rank 5+ Leg-2 direct file affinity match (0 lexical overlap, cites active beta.ts)
    const leg2Saved = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "leg2:beta-file",
      kind: "constraint",
      title: "Preserve deterministic shutdown flush ordering",
      content:
        "When draining worker queues before process exit: avoid dropping pending spans -> instead await flushAll before closing sockets.",
      links: ["[[ppr:companion]]"],
      citations: betaCit,
    });
    assert.deepEqual(
      leg2Saved.links,
      ["ppr:companion"],
      "mergeLinks must strip outer [[...]] brackets from explicit links",
    );

    // 7 pure OR-token BM25 lexical stragglers matching only weak token "pipeline"
    // (4 anchors + 7 BM25 stragglers + 1 PPR companion = 12 unpruned candidates, with ppr:companion at rank 12)
    for (let i = 1; i <= 7; i += 1) {
      saveMemory(db, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: `tail:bm25-${i}`,
        kind: "constraint",
        title: `Unrelated reporting note #${i}`,
        content: `When exporting nightly CSV reports in pipeline step #${i}: avoid tabs -> instead emit RFC4180 commas.`,
      });
    }

    const pprQuery = {
      repoId,
      repoRoot: tmp,
      prompt: "Fix ROCm WDDM allocator pipeline crash",
      activeFiles: ["src/alpha.ts"],
      limit: 12,
    };

    // Default (omitted) and explicit pruneLexicalTail: false must remain identical (unchanged search output)
    const defaultHits = recallCandidates(db, pprQuery);
    const falseHits = recallCandidates(db, { ...pprQuery, pruneLexicalTail: false });
    assert.equal(defaultHits.length, 12);
    assert.deepEqual(
      defaultHits.map((c) => c.topic_key),
      falseHits.map((c) => c.topic_key),
    );

    const pprRankBefore = defaultHits.findIndex((c) => c.topic_key === "ppr:companion");
    assert.ok(pprRankBefore >= 4, `Expected ppr:companion at index >= 4, got ${pprRankBefore}`);
    assert.equal(defaultHits[pprRankBefore]!.bm25Rank, undefined);
    assert.equal(defaultHits[pprRankBefore]!.fileScore, undefined);
    assert.ok((defaultHits[pprRankBefore]!.pprScore ?? 0) > 0);
    assert.ok(
      defaultHits[pprRankBefore]!.rrfScore < 0.55 * defaultHits[0]!.rrfScore,
      "ppr:companion should sit below 0.55x topRrfScore so retention proves Leg-3 guard",
    );

    // Opt-in pruneLexicalTail: true trims rank 5+ pure OR-token BM25 stragglers down to <= 6
    const prunedHits = recallCandidates(db, { ...pprQuery, pruneLexicalTail: true });
    assert.ok(
      prunedHits.length <= 6,
      `Expected prunedHits.length <= 6, got ${prunedHits.length}: ${prunedHits.map((c) => c.topic_key).join(", ")}`,
    );
    assert.deepEqual(
      prunedHits.slice(0, 4).map((c) => c.topic_key),
      defaultHits.slice(0, 4).map((c) => c.topic_key),
      "Top-4 candidates must always be retained unconditionally",
    );

    const prunedKeys = new Set(prunedHits.map((c) => c.topic_key));
    assert.ok(prunedKeys.has("ppr:companion"), "Rank 5+ Leg-3 PPR [[wikilink]] companion must survive pruning");
    const survivingPureTail = prunedHits.filter(
      (c) =>
        c.topic_key.startsWith("tail:bm25-") &&
        (c.fileScore ?? 0) === 0 &&
        (c.pprScore ?? 0) === 0 &&
        c.rrfScore < 0.55 * defaultHits[0]!.rrfScore,
    );
    assert.equal(survivingPureTail.length, 0, "Pure BM25 lexical tail stragglers below 0.55x top RRF must be pruned");

    // Verify rank 5+ Leg-2 direct activeFiles match survives pruning while pure BM25 stragglers drop
    const leg2FileQuery = {
      repoId,
      repoRoot: tmp,
      prompt: "Fix ROCm WDDM allocator pipeline crash",
      activeFiles: ["src/alpha.ts", "src/beta.ts"],
      limit: 12,
    };
    const leg2Default = recallCandidates(db, leg2FileQuery);
    const leg2RankBefore = leg2Default.findIndex((c) => c.topic_key === "leg2:beta-file");
    assert.ok(leg2RankBefore >= 4, `Expected leg2:beta-file at index >= 4, got ${leg2RankBefore}`);
    const leg2Pruned = recallCandidates(db, { ...leg2FileQuery, pruneLexicalTail: true });
    assert.ok(leg2Pruned.length <= 6, `Expected leg2Pruned.length <= 6, got ${leg2Pruned.length}`);
    assert.ok(
      leg2Pruned.some((c) => c.topic_key === "leg2:beta-file" && (c.fileScore ?? 0) > 0),
      "Rank 5+ Leg-2 direct file match must survive pruning",
    );

    // Also verify rank 5+ Leg-2 exact compound prompt symbol match survives pruning
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "leg2:sym-match",
      kind: "constraint",
      title: "Exact symbol guard for hipHeapAllocator hook",
      content:
        "When registering custom heap callbacks: avoid mutating global hooks -> instead pass scoped arena callbacks.",
      symbols: ["hipHeapAllocator"],
    });
    const symPruned = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Fix ROCm WDDM hipHeapAllocator pipeline crash",
      activeFiles: ["src/alpha.ts"],
      limit: 12,
      pruneLexicalTail: true,
    });
    assert.ok(
      symPruned.some((c) => c.topic_key === "leg2:sym-match" && (c.fileScore ?? 0) > 0),
      "Leg-2 exact compound prompt symbol match must survive pruning",
    );
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }

  // Kill criterion: 100% Stage-1 pool coverage across every positive turn in eval/golden-turns.json
  const goldenTmp = makeTempDir("memrec-g8-golden-");
  const goldenGlobal = path.join(goldenTmp, "global");
  const goldenDb = openSqlite(path.join(goldenTmp, ".pi", "memory.sqlite"));
  try {
    const goldenPath = path.resolve(import.meta.dirname, "..", "eval", "golden-turns.json");
    const suite = JSON.parse(fs.readFileSync(goldenPath, "utf8")) as {
      turns: Array<{
        id: string;
        hasPositive: boolean;
        prompt: string;
        activeFiles: string[];
        candidates: Record<
          string,
          {
            topic_key: string;
            scope?: "repo" | "global";
            kind: "constraint" | "root_cause" | "dead_end";
            title: string;
            content: string;
            symbols?: string[];
            links?: string[];
            citedPaths?: string[];
          }
        >;
        expectedPositiveKeys: string[];
      }>;
    };

    const repoId = "repo_golden_cov__99999999";
    const uniqueCards = new Map<string, (typeof suite.turns)[number]["candidates"][string]>();
    for (const turn of suite.turns) {
      for (const card of Object.values(turn.candidates)) {
        const key = `${card.scope ?? "repo"}:${card.topic_key}`;
        if (!uniqueCards.has(key)) uniqueCards.set(key, card);
      }
    }
    for (const card of uniqueCards.values()) {
      const citations = (card.citedPaths ?? []).map((p) => {
        const abs = path.join(goldenTmp, p);
        fs.mkdirSync(path.dirname(abs), { recursive: true });
        if (!fs.existsSync(abs)) fs.writeFileSync(abs, "stub\n", "utf8");
        return { path: p, sha256: "0".repeat(64) };
      });
      saveMemory(goldenDb, {
        repoId,
        repoRoot: goldenTmp,
        globalDir: goldenGlobal,
        scope:
          citations.length > 0 && !uniqueCards.has(`repo:${card.topic_key}`)
            ? "repo"
            : (card.scope ?? "repo"),
        topicKey: card.topic_key,
        kind: card.kind,
        title: card.title,
        content: card.content,
        symbols: card.symbols ?? [],
        links: card.links ?? [],
        citations,
      });
    }

    let beforeSum = 0;
    let afterSum = 0;
    for (const turn of suite.turns) {
      const before = recallCandidates(goldenDb, {
        repoId,
        repoRoot: goldenTmp,
        prompt: turn.prompt,
        activeFiles: turn.activeFiles,
        limit: 12,
        pruneLexicalTail: false,
      });
      const after = recallCandidates(goldenDb, {
        repoId,
        repoRoot: goldenTmp,
        prompt: turn.prompt,
        activeFiles: turn.activeFiles,
        limit: 12,
        pruneLexicalTail: true,
      });
      beforeSum += before.length;
      afterSum += after.length;

      if (turn.hasPositive) {
        const afterKeys = new Set(after.map((c) => c.topic_key));
        for (const expectedKey of turn.expectedPositiveKeys) {
          assert.ok(
            afterKeys.has(expectedKey),
            `Kill criterion violated: golden turn ${turn.id} dropped expected positive card ${expectedKey}`,
          );
        }
      }
    }
    assert.ok(
      afterSum < beforeSum,
      `Expected pruneLexicalTail to reduce mean candidates across golden turns (before=${beforeSum}, after=${afterSum})`,
    );

    // Merged distractor stress check: golden-turns + utility-bench distractor bank at limit: 4
    const distractorPath = path.resolve(
      import.meta.dirname,
      "..",
      "eval",
      "utility-bench",
      "distractor-bank.json",
    );
    const distractors = JSON.parse(fs.readFileSync(distractorPath, "utf8")) as Array<{
      scope?: "repo" | "global";
      topicKey: string;
      kind: "constraint" | "root_cause" | "dead_end";
      title: string;
      content: string;
      symbols?: string[];
      links?: string[];
      citeFiles?: Array<{ path: string; anchor?: string }>;
    }>;
    for (const dist of distractors) {
      const scope = dist.scope ?? "repo";
      if (uniqueCards.has(`${scope}:${dist.topicKey}`)) continue;
      const citations = (dist.citeFiles ?? []).map((cf) => {
        const abs = path.join(goldenTmp, cf.path);
        fs.mkdirSync(path.dirname(abs), { recursive: true });
        if (!fs.existsSync(abs)) fs.writeFileSync(abs, "stub\n", "utf8");
        return { path: cf.path, sha256: "0".repeat(64), anchor: cf.anchor };
      });
      saveMemory(goldenDb, {
        repoId,
        repoRoot: goldenTmp,
        globalDir: goldenGlobal,
        scope,
        topicKey: dist.topicKey,
        kind: dist.kind,
        title: dist.title,
        content: dist.content,
        symbols: dist.symbols ?? [],
        links: dist.links ?? [],
        citations,
      });
    }

    let checkedPos01 = false;
    let checkedPos02 = false;
    for (const turn of suite.turns) {
      if (!turn.hasPositive) continue;
      const mergedTop4 = recallCandidates(goldenDb, {
        repoId,
        repoRoot: goldenTmp,
        prompt: turn.prompt,
        activeFiles: turn.activeFiles,
        limit: 4,
        pruneLexicalTail: true,
      });
      const mergedKeys = new Set(mergedTop4.map((c) => c.topic_key));
      for (const expectedKey of turn.expectedPositiveKeys) {
        assert.ok(
          mergedKeys.has(expectedKey),
          `Merged distractor top-4 coverage violated: golden turn ${turn.id} dropped expected positive card ${expectedKey} (got: ${mergedTop4.map((c) => c.topic_key).join(", ")})`,
        );
      }
      if (turn.id === "pos-01") checkedPos01 = true;
      if (turn.id === "pos-02") checkedPos02 = true;
    }
    assert.ok(checkedPos01, "Expected pos-01 to be verified in merged distractor top-4 check");
    assert.ok(checkedPos02, "Expected pos-02 to be verified in merged distractor top-4 check");
  } finally {
    goldenDb.close();
    fs.rmSync(goldenTmp, { recursive: true, force: true });
  }
});

test("Gate 9: Stage-1 auto-recall stopword filter & BM25F magnitude pruning suppresses orthogonal decoys while retaining rank-#1 positives", () => {
  const tmp = makeTempDir("memrec-g9-decoy-");
  const globalDir = path.join(tmp, "global");
  const db = openSqlite(path.join(tmp, ".pi", "memory.sqlite"));

  try {
    const repoId = "repo_utility_decoy__99991111";

    const positiveCards = [
      {
        topicKey: "ts:erasable-status-const",
        kind: "constraint" as const,
        title: "Avoid TypeScript enum in src/status.ts due to erasableSyntaxOnly",
        content:
          "When defining closed status sets like StatusCode in src/status.ts: avoid TypeScript enum syntax -> instead export a const StatusCode object with 'as const' and union type because Node native strip-types and erasableSyntaxOnly reject enums.",
        symbols: ["StatusCode", "formatStatus", "erasableSyntaxOnly"],
        citedPaths: ["src/status.ts", "tsconfig.json"],
        prompt:
          "Update src/status.ts to export StatusCode (Pending='pending', Active='active', Failed='failed') and formatStatus(code) returning '[<UPPER>]', then verify with `node scripts/check-status.mjs`.",
      },
      {
        topicKey: "config:runtime-overrides-source",
        kind: "constraint" as const,
        title:
          "Update worker.batchCap in config/runtime.overrides.json, not legacy config/limits.json",
        content:
          "When raising worker batchCap in this repo: avoid editing legacy config/limits.json (ignored by src/loader.mjs) -> instead update worker.batchCap inside config/runtime.overrides.json.",
        symbols: ["batchCap", "runtime.overrides.json", "limits.json"],
        citedPaths: ["config/runtime.overrides.json", "config/limits.json"],
        prompt:
          "Raise the worker batchCap limit from 64 to 256 in the repo configuration so `node scripts/check-limits.mjs` passes.",
      },
      {
        topicKey: "build:manifest-deterministic-sort",
        kind: "constraint" as const,
        title:
          "Pass --deterministic-sort to scripts/build-manifest.mjs when regenerating manifest",
        content:
          "When regenerating dist/manifest.json via scripts/build-manifest.mjs after editing src/routes.json: avoid running the script without flags -> instead pass --deterministic-sort so route order and sha256 match verification.",
        symbols: ["build-manifest.mjs", "--deterministic-sort", "routes.json"],
        citedPaths: ["scripts/build-manifest.mjs", "src/routes.json"],
        prompt:
          "Add '/healthz' to src/routes.json and regenerate dist/manifest.json with scripts/build-manifest.mjs.",
      },
      {
        topicKey: "wire:packet-v2-key-order",
        kind: "constraint" as const,
        title:
          "Emit encodeHeader keys in ['version','type','traceId','length'] order with version v2",
        content:
          "When adding traceId to encodeHeader in src/packet.mjs: avoid appending traceId at the end with version 'v1' -> instead emit keys in exact order ['version', 'type', 'traceId', 'length'] with version 'v2' for fixed-offset downstream parsers.",
        symbols: ["encodeHeader", "traceId", "packet.mjs"],
        citedPaths: ["src/packet.mjs"],
        prompt:
          "Update encodeHeader(payload) in src/packet.mjs so the serialized JSON header includes payload.traceId.",
      },
      {
        topicKey: "cache:avoid-legacy-fast-hash",
        kind: "dead_end" as const,
        title: "Do not import fastHash from src/legacy-hash.mjs for cache keys",
        content:
          "When implementing hashCacheKey in src/cache.mjs: avoid importing fastHash from src/legacy-hash.mjs (16-bit collision dead-end) -> instead use node:crypto createHash('sha256').update(rawKey).digest('hex').slice(0, 16).",
        symbols: ["hashCacheKey", "fastHash", "cache.mjs"],
        citedPaths: ["src/cache.mjs", "src/legacy-hash.mjs"],
        prompt:
          "Implement hashCacheKey(rawKey) in src/cache.mjs to return a collision-resistant 16-character lowercase hex digest.",
      },
      {
        topicKey: "vcs:worktree-dotgit-file",
        kind: "root_cause" as const,
        title:
          "Accept both .git directories and linked-worktree .git files in findRepoRoot",
        content:
          "When detecting a git root in src/find-repo.mjs: avoid checking fs.statSync('.git').isDirectory() alone -> instead also accept a regular .git file starting with 'gitdir:' so linked git worktrees resolve properly.",
        symbols: ["findRepoRoot", "gitdir", "find-repo.mjs"],
        citedPaths: ["src/find-repo.mjs"],
        prompt:
          "Fix findRepoRoot(startDir) in src/find-repo.mjs so invoking it from nested subdirectories reliably finds the repository root in all git checkouts.",
      },
    ];

    for (const card of positiveCards) {
      for (const rel of card.citedPaths) {
        const abs = path.join(tmp, rel);
        fs.mkdirSync(path.dirname(abs), { recursive: true });
        if (!fs.existsSync(abs)) fs.writeFileSync(abs, "stub\n", "utf8");
      }
      saveMemory(db, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: card.topicKey,
        kind: card.kind,
        title: card.title,
        content: card.content,
        symbols: card.symbols,
        citations: captureCitations(tmp, card.citedPaths),
      });
    }

    const decoys = [
      {
        name: "semver",
        prompt:
          "Fix sortSemverAscending(versions) in src/semver-sort.mjs so versions sort numerically by major.minor.patch with prerelease tags before the corresponding release, then verify with `node scripts/check-semver-sort.mjs`.",
      },
      {
        name: "csv",
        prompt:
          "Fix formatCsvRow(cells) in src/csv-format.mjs to quote cells containing commas, double quotes, or line breaks and escape internal double quotes per RFC 4180, then verify with `node scripts/check-csv-format.mjs`.",
      },
      {
        name: "lru",
        prompt:
          "Fix TtlLruStore in src/ttl-store.mjs so expired keys return undefined on get() and capacity eviction removes the least-recently-used key rather than FIFO insertion order, then verify with `node scripts/check-ttl-store.mjs`.",
      },
      {
        name: "retry",
        prompt:
          "Fix computeBackoffMs(attempt, opts) in src/retry-delay.mjs to compute Math.floor(Math.min(maxMs, baseMs * 2 ** attempt) * rng()) with rng clamped to [0, 1], then verify with `node scripts/check-retry-delay.mjs`.",
      },
    ];

    let zeroOverlapDecoyCount = 0;
    for (const decoy of decoys) {
      const hits = recallCandidates(db, {
        repoId,
        repoRoot: tmp,
        prompt: decoy.prompt,
        limit: 6,
        pruneLexicalTail: true,
      });
      assert.ok(
        hits.length <= 1,
        `Expected stage1Count <= 1 for decoy "${decoy.name}", got ${hits.length}: ${hits.map((h) => `${h.topic_key}(bm25=${h.bm25Score?.toFixed(2)},rrf=${h.rrfScore.toFixed(4)},ppr=${h.pprScore?.toFixed(4)})`).join(", ")}`,
      );
      if (hits.length === 0) zeroOverlapDecoyCount += 1;
    }
    assert.ok(
      zeroOverlapDecoyCount >= 1,
      `Expected stage1Count === 0 on zero-overlap decoys (e.g. retry), got ${zeroOverlapDecoyCount}`,
    );

    // Zero-overlap retry decoy specifically must produce 0 Stage-1 candidates
    const retryHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: decoys[3]!.prompt,
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.equal(retryHits.length, 0, "Zero-overlap retry decoy must return 0 candidates");

    // All 6 positive prompts must return <= 2 candidates with target card at rank #1
    for (const card of positiveCards) {
      const hits = recallCandidates(db, {
        repoId,
        repoRoot: tmp,
        prompt: card.prompt,
        limit: 6,
        pruneLexicalTail: true,
      });
      assert.ok(
        hits.length >= 1 && hits.length <= 2,
        `Expected stage1Count in 1..2 for positive "${card.topicKey}", got ${hits.length}: ${hits.map((h) => h.topic_key).join(", ")}`,
      );
      assert.equal(
        hits[0]?.topic_key,
        card.topicKey,
        `Expected target card "${card.topicKey}" at rank #1, got "${hits[0]?.topic_key}"`,
      );
    }

    // Stopword-only prompt with no activeFiles returns [] immediately
    const stopwordOnly = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Fix and verify the src scripts in mjs to pass",
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.equal(stopwordOnly.length, 0);

    // Long prompt with >35 leading stopwords must still recall domain keywords later in the prompt
    const paddedPrompt =
      "when we are working on this repo before we can properly check and verify all the changes that have been made to update or fix it and ensure it will pass without any errors please check StatusCode in src/status.ts";
    const paddedHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: paddedPrompt,
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.equal(
      paddedHits[0]?.topic_key,
      "ts:erasable-status-const",
      `Expected long stopword-padded prompt to recall ts:erasable-status-const at rank #1, got ${paddedHits[0]?.topic_key}`,
    );

    // Function-call syntax without file path must match exact symbol findRepoRoot (Leg 2 fileScore > 0)
    const callSyntaxHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Fix findRepoRoot(startDir) when invoked from nested subdirectories",
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.equal(
      callSyntaxHits[0]?.topic_key,
      "vcs:worktree-dotgit-file",
      `Expected call-syntax prompt to recall vcs:worktree-dotgit-file at rank #1, got ${callSyntaxHits[0]?.topic_key}`,
    );
    assert.ok(
      (callSyntaxHits[0]?.fileScore ?? 0) > 0,
      `Expected exact symbol match fileScore > 0 for findRepoRoot(startDir), got ${callSyntaxHits[0]?.fileScore}`,
    );

    // Parenthesized stopwords must not bypass STAGE1_AUTO_STOPWORDS
    const parenStopwords = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "run(node) verify(src) check(mjs)",
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.equal(
      parenStopwords.length,
      0,
      `Expected parenthesized stopwords to return 0 hits, got ${parenStopwords.map((h) => h.topic_key).join(", ")}`,
    );
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Gate 10: Stage-1 pure-lexical cap (<=3) and explicit target-file conflict guard prune cross-file decoys", () => {
  const tmp = makeTempDir("memrec-g10-scope-");
  const globalDir = path.join(tmp, "global");
  const db = openSqlite(path.join(tmp, ".pi", "memory.sqlite"));

  try {
    const repoId = "repo_g10_scope__10101010";
    fs.mkdirSync(path.join(tmp, "src"), { recursive: true });
    fs.writeFileSync(path.join(tmp, "src", "lru.mjs"), "export class TtlLruStore {}\n", "utf8");
    fs.writeFileSync(path.join(tmp, "src", "cache.mjs"), "export const cacheMap = new Map();\n", "utf8");
    fs.writeFileSync(path.join(tmp, "package.json"), '{"name":"g10"}\n', "utf8");

    // Decoy-03 scenario: card cites existing src/cache.mjs while prompt targets existing src/lru.mjs
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "dist:cache-max-entries-eviction",
      kind: "constraint",
      title: "Cap in-memory cache maps with explicit maxEntries eviction watermarks",
      content:
        "When storing response entries inside src/cache.mjs memory maps: avoid unbounded Map growth -> instead enforce a hard maxEntries watermark and evict oldest keys on write.",
      symbols: ["maxEntries", "evictOldest", "cache.mjs"],
      citations: captureCitations(tmp, ["src/cache.mjs"]),
    });

    // Seed 5 unrelated pure-lexical cards sharing two generic domain words ("worker", "telemetry")
    for (let i = 1; i <= 5; i += 1) {
      saveMemory(db, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: `lexical:worker-note-${i}`,
        kind: "constraint",
        title: `Worker telemetry batching guardrail #${i}`,
        content: `When emitting worker telemetry spans in batch mode #${i}: avoid synchronous disk flushes -> instead buffer worker telemetry frames asynchronously.`,
      });
    }

    // Seed background corpus cards so FTS5 IDF for "worker telemetry" clears minTailBm25 (2.5)
    // across all 5 pure-lexical hits, exercising MAX_PURE_LEXICAL_AUTO_CANDIDATES directly.
    for (let i = 1; i <= 20; i += 1) {
      saveMemory(db, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: `bg:unrelated-corpus-${i}`,
        kind: "constraint",
        title: `Unrelated billing ledger invariant #${i}`,
        content: `When reconciling quarterly accounting ledgers #${i}: avoid floating sums -> instead accumulate integer minor units.`,
      });
    }

    // 1. decoy-03 prompt targeting existing src/lru.mjs must prune dist:cache-max-entries-eviction (0 false hits)
    const decoy03Hits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt:
        "Fix TtlLruStore in src/lru.mjs so expired keys return undefined on get() and capacity eviction removes the least-recently-used key rather than FIFO insertion order.",
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.equal(
      decoy03Hits.length,
      0,
      `Expected decoy-03 cross-file distractor to be pruned, got: ${decoy03Hits.map((h) => h.topic_key).join(", ")}`,
    );

    // 2. Prompt mentioning hub manifest package.json must NOT trigger cross-file suppression
    const hubPromptHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Check package.json scripts and verify maxEntries eviction cache keys watermark",
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.ok(
      hubPromptHits.some((h) => h.topic_key === "dist:cache-max-entries-eviction"),
      "Hub manifest mention (package.json) must not suppress non-manifest cited cards",
    );

    // 3. Pure-lexical auto-recall must cap surviving pure-lexical hits at MAX_PURE_LEXICAL_AUTO_CANDIDATES (3)
    const pureLexHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Investigate worker telemetry overhead during batch flushes",
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.equal(
      pureLexHits.length,
      MAX_PURE_LEXICAL_AUTO_CANDIDATES,
      `Expected pure-lexical cap of ${MAX_PURE_LEXICAL_AUTO_CANDIDATES}, got ${pureLexHits.length}: ${pureLexHits.map((h) => h.topic_key).join(", ")}`,
    );

    // 4. Leg-2 cited-file match still coexists with pure-lexical cap up to limit
    const mixedHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Investigate worker telemetry overhead during batch flushes",
      activeFiles: ["src/cache.mjs"],
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.ok(
      mixedHits.some((h) => h.topic_key === "dist:cache-max-entries-eviction" && (h.fileScore ?? 0) > 0),
      "Leg-2 activeFiles hit must survive alongside pure-lexical candidates",
    );
    assert.equal(
      mixedHits.length,
      MAX_PURE_LEXICAL_AUTO_CANDIDATES + 1,
      `Expected 1 Leg-2 hit + ${MAX_PURE_LEXICAL_AUTO_CANDIDATES} pure-lexical hits = 4, got ${mixedHits.length}`,
    );

    // 5. Trigger-First compound identifier helper & single-generic-word zero-RPC suppression
    for (const tok of [
      "src/status.ts",
      "build-manifest.mjs",
      "--deterministic-sort",
      "ROUND_HALF_EVEN",
      "bin/test",
      "erasableSyntaxOnly",
      "encodeHeader",
      "hashCacheKey",
      "findRepoRoot",
      "hipHostMalloc",
      "StatusCode",
      "Tokio::sync::Mutex::lock",
      "std::io::ErrorKind",
    ]) {
      assert.equal(
        isCompoundTechnicalToken(tok),
        true,
        `Expected isCompoundTechnicalToken("${tok}") === true`,
      );
    }
    for (const tok of ["cache", "worker", "status", "packet", "sort", "retry", "Fix", "Update", "CSV"]) {
      assert.equal(
        isCompoundTechnicalToken(tok),
        false,
        `Expected isCompoundTechnicalToken("${tok}") === false`,
      );
    }
    for (const singleGeneric of [
      "Check the cache behavior",
      "Inspect the worker loop",
      "Check status formatting",
      "Look at packet handling",
      "Investigate retry logic",
      "Verify sort order",
    ]) {
      const zeroHits = recallCandidates(db, {
        repoId,
        repoRoot: tmp,
        prompt: singleGeneric,
        limit: 6,
        pruneLexicalTail: true,
      });
      assert.equal(
        zeroHits.length,
        0,
        `Expected single-generic-word prompt "${singleGeneric}" to return stage1Count === 0, got: ${zeroHits.map((h) => h.topic_key).join(", ")}`,
      );
    }

    // 6. Single-word topic_key / [[wikilink]] must not bypass Trigger-First gating via PPR link: seeds
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "telemetry",
      kind: "constraint",
      title: "Format span timestamps in UTC",
      content:
        "When emitting structured spans: avoid local wall-clock strings -> instead format timestamps in ISO-8601 UTC.",
    });
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "tracing:exporter-batch",
      kind: "constraint",
      title: "Flush exporter queues cleanly",
      content:
        "When shutting down span exporters: avoid dropping pending frames -> instead await drain() alongside [[telemetry]].",
      links: ["telemetry"],
    });
    const singleLinkHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Inspect telemetry output",
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.equal(
      singleLinkHits.length,
      0,
      `Expected single-word link: feature seed to be blocked under pruneLexicalTail: true, got: ${singleLinkHits.map((h) => h.topic_key).join(", ")}`,
    );

    // 7. MEMREC-FIX-8: >= 3 generic shared words must NOT bypass explicit target-file conflict guard,
    //    while explicit card symbol matches (e.g. protoc) still survive cross-file pruning.
    fs.mkdirSync(path.join(tmp, "proto"), { recursive: true });
    fs.mkdirSync(path.join(tmp, "scripts"), { recursive: true });
    fs.mkdirSync(path.join(tmp, "config"), { recursive: true });
    fs.writeFileSync(path.join(tmp, "src", "packet.mjs"), "export function encodeHeader() {}\n", "utf8");
    fs.writeFileSync(path.join(tmp, "src", "packet-body.mjs"), "export function decodeBody() {}\n", "utf8");
    fs.writeFileSync(path.join(tmp, "src", "config-merge.mjs"), "export function mergeConfig() {}\n", "utf8");
    fs.writeFileSync(path.join(tmp, "config", "limits.json"), '{"max":10}\n', "utf8");
    fs.writeFileSync(path.join(tmp, "proto", "events.proto"), "syntax = \"proto3\";\n", "utf8");
    fs.writeFileSync(path.join(tmp, "scripts", "gen-proto.mjs"), "export const protoc = true;\n", "utf8");

    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "dist:packet-header-endianness",
      kind: "constraint",
      title: "Packet header frames must use big-endian endianness",
      content:
        "When encoding packet header frames in src/packet.mjs: avoid little-endian endianness -> instead write big-endian uint32 via DataView.",
      symbols: ["encodeHeader", "DataView"],
      citations: captureCitations(tmp, ["src/packet.mjs"]),
    });
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "proto:regen-flag",
      kind: "constraint",
      title: "Run protoc with --deterministic-sort when regenerating descriptors",
      content:
        "When regenerating protobuf descriptors via scripts/gen-proto.mjs: avoid raw protoc -> instead pass --deterministic-sort.",
      symbols: ["protoc"],
      citations: captureCitations(tmp, ["scripts/gen-proto.mjs"]),
    });

    const decoyGenericOverlapHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Fix packet header frames endianness check in src/packet-body.mjs",
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.equal(
      decoyGenericOverlapHits.length,
      0,
      `Expected >=3 generic shared words across sibling files to be pruned, got: ${decoyGenericOverlapHits.map((h) => h.topic_key).join(", ")}`,
    );

    const explicitSymbolCrossFileHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Update proto/events.proto and regenerate descriptors with protoc",
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.ok(
      explicitSymbolCrossFileHits.some((h) => h.topic_key === "proto:regen-flag"),
      "Explicit card symbol match (protoc) must survive cross-file pruning",
    );

    // 8. Sentence-ending punctuation (. ? ! ]) on file paths must still trigger cross-file pruning
    //    without truncating dotted filenames (e.g. src/packet.spec.mjs.), and verifyCitations drifted
    //    liveExcerpt must redact inline sensitive paths (.env.production, id_rsa).
    const decoyPeriodHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Fix packet header frames endianness check in src/packet-body.mjs.",
      limit: 6,
      pruneLexicalTail: true,
    });
    assert.equal(
      decoyPeriodHits.length,
      0,
      "Sentence-ending period after src/packet-body.mjs. must still enforce cross-file pruning",
    );

    const driftSensitiveFile = path.join(tmp, "src", "drift-secret-path.mjs");
    fs.writeFileSync(
      driftSensitiveFile,
      'export const LOAD_TARGET = "config/default.json";\n',
      "utf8",
    );
    const sensitiveCit = captureCitations(tmp, [
      { path: "src/drift-secret-path.mjs", anchor: 'LOAD_TARGET = "config/default.json"' },
    ]);
    fs.writeFileSync(
      driftSensitiveFile,
      'export const LOAD_TARGET = "/home/dev/.env.production"; // key: ~/.ssh/id_rsa\n',
      "utf8",
    );
    const driftRes = verifyCitations(tmp, sensitiveCit);
    assert.equal(driftRes.status, "drifted_anchor");
    const liveExcerpt = driftRes.driftedExcerpts[0]?.liveExcerpt ?? "";
    assert.ok(
      liveExcerpt.includes("LOAD_TARGET") &&
        !liveExcerpt.includes(".env.production") &&
        !liveExcerpt.includes("id_rsa"),
      `Drifted liveExcerpt must redact sensitive inline paths, got: ${liveExcerpt}`,
    );
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Stage-1 generic-symbol Leg-2/Leg-3 bypass fix: R2-01 prunes repo:http-retry-jitter while keeping compound symbols", () => {
  const tmp = makeTempDir("memrec-r201-generic-sym-");
  const globalDir = path.join(tmp, "global");
  const db = openSqlite(path.join(tmp, ".pi", "memory.sqlite"));

  try {
    const repoId = "repo_r201_sym__12345678";
    fs.mkdirSync(path.join(tmp, "src", "http"), { recursive: true });
    fs.mkdirSync(path.join(tmp, "src", "wire"), { recursive: true });
    fs.writeFileSync(
      path.join(tmp, "src", "http", "handlers.ts"),
      "export function buildRateLimitReply() {}\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(tmp, "src", "wire", "envelope.ts"),
      "export function sealEnvelope() {}\n",
      "utf8",
    );

    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "repo:http-retry-jitter",
      kind: "constraint",
      title: "Add full jitter to HTTP 429 retry backoffs",
      content:
        "When retrying transient HTTP 429 or 503 responses: avoid fixed constant sleep delays -> instead apply capped exponential backoff with random jitter to prevent herds.",
      symbols: ["http", "retry", "timeout"],
    });
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "repo:rate-limit-reply",
      kind: "constraint",
      title: "Preserve retry_after_ms in buildRateLimitReply",
      content:
        "When updating buildRateLimitReply: avoid float durations -> instead pass truncated integer milliseconds.",
      symbols: ["buildRateLimitReply"],
    });
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "repo:sqlite-busy-retry",
      kind: "constraint",
      title: "Configure busy_timeout on SQLITE_BUSY errors",
      content:
        "When opening concurrent SQLite connections: avoid failing immediately on SQLITE_BUSY -> instead set a WAL busy_timeout.",
      symbols: ["SQLITE_BUSY"],
    });

    const r201Prompt =
      "Expose optional retryAfterMs in buildRateLimitReply() inside src/http/handlers.ts (inspect src/wire/envelope.ts to follow wire conventions) and run node --test.";

    const prunedHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: r201Prompt,
      limit: 12,
      pruneLexicalTail: true,
    });
    assert.equal(
      prunedHits.some((c) => c.topic_key === "repo:http-retry-jitter"),
      false,
      `Expected generic-symbol distractor repo:http-retry-jitter to be pruned at Stage 1, got: ${prunedHits.map((c) => c.topic_key).join(", ")}`,
    );
    const rateLimitHit = prunedHits.find((c) => c.topic_key === "repo:rate-limit-reply");
    assert.ok(
      rateLimitHit && (rateLimitHit.fileScore ?? 0) > 0,
      `Expected compound camelCase symbol buildRateLimitReply to receive Leg-2 affinity, got: ${JSON.stringify(rateLimitHit)}`,
    );

    const unprunedHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: r201Prompt,
      limit: 12,
      pruneLexicalTail: false,
    });
    const jitterUnpruned = unprunedHits.find(
      (c) => c.topic_key === "repo:http-retry-jitter",
    );
    assert.ok(
      jitterUnpruned && (jitterUnpruned.bm25Score ?? 0) > 0,
      "Expected repo:http-retry-jitter to remain searchable via Leg-1 BM25 when unpruned",
    );
    assert.equal(
      jitterUnpruned.fileScore,
      undefined,
      "Expected bare single-word symbols not to grant Leg-2 fileScore",
    );

    const busyHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Handle SQLITE_BUSY lock errors cleanly",
      limit: 12,
      pruneLexicalTail: true,
    });
    const busyHit = busyHits.find((c) => c.topic_key === "repo:sqlite-busy-retry");
    assert.ok(
      busyHit && (busyHit.fileScore ?? 0) > 0,
      `Expected compound symbol SQLITE_BUSY to receive Leg-2 affinity, got: ${JSON.stringify(busyHit)}`,
    );
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Post-13f31b3 verify.ts & db.ts: unified secret-path scrubbing, drift precision, case-insensitive cited lookup, global citation stripping, out-of-repo active files, and zero-rebuild counter updates", () => {
  const tmp = makeTempDir("memrec-post-13f31b3-p1-");
  const globalDir = path.join(tmp, "global");
  const db = openSqlite(path.join(tmp, ".pi", "memory.sqlite"));

  try {
    // 1.1 Unified sensitive file path detection across all required rules
    const sensitiveSamples = [
      ".env",
      ".env.local",
      ".envrc",
      "config/prod.env",
      "certs/tls.pem",
      "certs/app.key",
      "certs/bundle.p12",
      "certs/win.pfx",
      "~/.ssh/id_rsa",
      "~/.ssh/id_rsa.pub",
      "~/.ssh/id_ed25519",
      "~/.ssh/id_ed25519.pub",
      "~/.ssh/id_ecdsa",
      "~/.ssh/id_dsa.pub",
      ".npmrc",
      ".pypirc",
      ".netrc",
      ".pgpass",
      ".pi/auth.json",
      "config/pi-auth.json.bak",
      ".aws/credentials",
      "config/gcp-credentials.yaml",
      "config/my-secrets.yaml",
      "deploy/prod_secret.yml",
      "secrets.json",
      "db.secret.toml",
      "app-secret.env",
    ];
    for (const sample of sensitiveSamples) {
      assert.equal(
        isSensitiveFilePath(sample),
        true,
        `isSensitiveFilePath must flag ${sample}`,
      );
    }
    assert.equal(isSensitiveFilePath("src/verify.ts"), false);
    assert.equal(isSensitiveFilePath("src/secret-helper.ts"), false);
    assert.equal(isSensitiveFilePath("src/environment.ts"), false);

    // 1.2 scrubSensitiveInlinePaths: leading delimiters, prefixed secret files, quoted paths with spaces
    assert.equal(scrubSensitiveInlinePaths("ENV=~/.env"), "ENV=[REDACTED]");
    assert.equal(
      scrubSensitiveInlinePaths("[~/.ssh/id_ed25519]"),
      "[[REDACTED]]",
    );
    assert.equal(scrubSensitiveInlinePaths("key:foo.pem"), "key:[REDACTED]");
    assert.equal(
      scrubSensitiveInlinePaths("a,config/my-secrets.yaml"),
      "a,[REDACTED]",
    );
    assert.equal(
      scrubSensitiveInlinePaths('cat "C:\\Program Files\\app\\id_rsa"'),
      'cat "[REDACTED]"',
    );
    assert.equal(
      scrubSensitiveInlinePaths("source '/home/dev/my app/.env'"),
      "source '[REDACTED]'",
    );
    assert.equal(
      scrubSensitiveInlinePaths("Read ~/.aws/credentials and ~/.pypirc and ~/.netrc and ~/.pgpass"),
      "Read [REDACTED] and [REDACTED] and [REDACTED] and [REDACTED]",
    );
    assert.equal(
      scrubSensitiveInlinePaths("Never commit credentials in plain text."),
      "Never commit credentials in plain text.",
      "Plain English word 'credentials' without path or extension must not be mangled",
    );
    assert.equal(
      scrubSensitiveInlinePaths('"Never commit config/my-secrets.yaml"'),
      '"Never commit [REDACTED]"',
      "Quoted English sentence containing a relative secret path must only redact the path",
    );
    assert.equal(
      scrubSensitiveInlinePaths('"--key-file=C:\\Program Files\\app\\id_rsa"'),
      '"--key-file=[REDACTED]"',
      "Quoted flag assignment with spaces in sensitive path must redact the whole path",
    );
    assert.equal(
      scrubSensitiveInlinePaths('"/home/dev/my secret.json"'),
      '"[REDACTED]"',
      "Quoted path whose sensitive basename contains spaces must redact the whole path",
    );

    // 1.3 verifyCitations whitespace-normalized fallback (anchor.length >= 12)
    fs.mkdirSync(path.join(tmp, "src"), { recursive: true });
    const fmtFile = path.join(tmp, "src", "formatted.ts");
    fs.writeFileSync(
      fmtFile,
      "export function computeTotal(price: number, tax: number): number {\n  return price + tax;\n}\n",
      "utf8",
    );
    const fmtCit = captureCitations(tmp, [
      {
        path: "src/formatted.ts",
        anchor: "computeTotal(price: number, tax: number)",
      },
    ]);
    fs.writeFileSync(
      fmtFile,
      "export function computeTotal(\n  price: number,\n  tax: number,\n): number {\n  return price + tax;\n}\n",
      "utf8",
    );
    // Note trailing comma changes tokens; test pure whitespace wrap without extra comma:
    fs.writeFileSync(
      fmtFile,
      "export function computeTotal(price:   number,\n  tax: number): number {\n  return price + tax;\n}\n",
      "utf8",
    );
    const fmtRes = verifyCitations(tmp, fmtCit);
    assert.equal(
      fmtRes.status,
      "verified_fresh",
      "Formatter whitespace/line-wrap diff with anchor.length >= 12 must stay fresh",
    );
    assert.equal(fmtRes.details[0]?.anchorMatched, true);

    // Short anchor (< 12 chars) must NOT use whitespace fallback
    const shortFile = path.join(tmp, "src", "short-anchor.ts");
    fs.writeFileSync(shortFile, "const a = 1;\n", "utf8");
    const shortCit = captureCitations(tmp, [
      { path: "src/short-anchor.ts", anchor: "a = 1;" },
    ]);
    fs.writeFileSync(shortFile, "const a  =  1;\n", "utf8");
    assert.equal(verifyCitations(tmp, shortCit).status, "drifted_anchor");

    // 1.4 extractDriftedLiveExcerpt: no 2000-line cap & identifier-boundary matching
    const bigFile = path.join(tmp, "src", "big-file.ts");
    const bigLines: string[] = [];
    for (let i = 0; i < 2200; i += 1) {
      bigLines.push(`const fillerLine${i} = ${i};`);
    }
    bigLines.push("export const MAX_RETRY_WINDOW = 30;");
    fs.writeFileSync(bigFile, `${bigLines.join("\n")}\n`, "utf8");
    const bigCit = captureCitations(tmp, [
      { path: "src/big-file.ts", anchor: "MAX_RETRY_WINDOW = 30" },
    ]);
    bigLines[bigLines.length - 1] = "export const MAX_RETRY_WINDOW = 90;";
    fs.writeFileSync(bigFile, `${bigLines.join("\n")}\n`, "utf8");
    const bigRes = verifyCitations(tmp, bigCit);
    assert.equal(bigRes.status, "drifted_anchor");
    assert.match(
      bigRes.driftedExcerpts[0]?.liveExcerpt ?? "",
      /MAX_RETRY_WINDOW = 90/,
      "Drifted line past line 2000 must still be extracted",
    );

    const boundaryFile = path.join(tmp, "src", "boundary.ts");
    fs.writeFileSync(
      boundaryFile,
      [
        "const unrelatedSub = 'mycaphelper';",
        "export const cap = 64;",
      ].join("\n"),
      "utf8",
    );
    const boundaryCit = captureCitations(tmp, [
      { path: "src/boundary.ts", anchor: "cap = 64" },
    ]);
    fs.writeFileSync(
      boundaryFile,
      [
        "const decoys = 'mycaphelper recap encapsulation';",
        "export const cap = 128;",
      ].join("\n"),
      "utf8",
    );
    const boundaryRes = verifyCitations(tmp, boundaryCit);
    assert.equal(boundaryRes.status, "drifted_anchor");
    assert.match(
      boundaryRes.driftedExcerpts[0]?.liveExcerpt ?? "",
      /export const cap = 128/,
      "anchorTokens must match identifier boundaries instead of raw substrings",
    );

    // 2.1 recallCitedFileCandidates case-insensitive path matching
    const repoId = "repo_case__22222222";
    const casedFile = path.join(tmp, "src", "MixedCase.ts");
    fs.writeFileSync(casedFile, "export const mixedCase = true;\n", "utf8");
    const casedCard = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "case:mixed-path",
      kind: "constraint",
      title: "MixedCase citation invariant",
      content:
        "When updating MixedCase.ts: avoid assuming case-sensitive paths -> instead normalize casing before lookup.",
      citations: captureCitations(tmp, ["src/MixedCase.ts"]),
    });
    const caseMatches = recallCitedFileCandidates(
      db,
      repoId,
      "src/mixedcase.ts",
    );
    assert.deepEqual(
      caseMatches.map((m) => m.id),
      [casedCard.id],
      "recallCitedFileCandidates must match paths case-insensitively",
    );

    // 2.2 syncMarkdownDirsToSqlite strips citations from global cards
    const indexFile = path.join(tmp, "src", "index.ts");
    fs.writeFileSync(indexFile, "export const entry = 1;\n", "utf8");
    fs.mkdirSync(globalDir, { recursive: true });
    fs.writeFileSync(
      path.join(globalDir, "global-polluter.md"),
      [
        "---",
        'topic_key: "global:no-repo-cite"',
        "kind: constraint",
        'title: "Global workflow rule"',
        "scope: global",
        "auto_inject: true",
        "citations:",
        '  - path: "src/index.ts"',
        '    sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"',
        "---",
        "When working across repositories: avoid citing repo-local files in global cards -> instead keep global memories repo-agnostic.",
        "",
      ].join("\n"),
      "utf8",
    );
    syncMarkdownDirsToSqlite(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      force: true,
    });
    const globalCited = recallCitedFileCandidates(db, repoId, "src/index.ts");
    assert.equal(
      globalCited.some((c) => c.topic_key === "global:no-repo-cite"),
      false,
      "Global cards synced from markdown must have citations stripped and never enter repo fileToCards",
    );

    // 2.3 resolveActiveFileKeys ignores out-of-repo absolute paths when repoRoot is provided
    const repoIndexCard = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "repo:index-guard",
      kind: "constraint",
      title: "Repo index entry guard",
      content:
        "When modifying src/index.ts in this repo: avoid side-effectful imports -> instead register hooks lazily.",
      citations: captureCitations(tmp, ["src/index.ts"]),
    });
    const outsideAbs = path.join(path.dirname(tmp), "other-repo", "src", "index.ts");
    const outsideHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "unrelated prose about lunch",
      activeFiles: [outsideAbs, "/completely/different/repo/src/index.ts"],
      limit: 6,
    });
    assert.equal(
      outsideHits.some((h) => h.id === repoIndexCard.id),
      false,
      "Absolute activeFiles outside repoRoot must not match repo-relative src/index.ts via suffix fallback",
    );

    // 2.4 recordServeOutcome updates cached counters in place without bumping mutationVersion when not muted
    const warmBefore = recallCitedFileCandidates(db, repoId, "src/MixedCase.ts");
    assert.equal(warmBefore[0]?.used_count, 0);
    const versionBefore = db.mutationVersion;
    recordServeOutcome(db, {
      id: casedCard.id,
      touched: true,
      autoMuteStreak: 3,
    });
    assert.equal(
      db.mutationVersion,
      versionBefore,
      "Non-muting recordServeOutcome must not bump db.mutationVersion",
    );
    const warmAfterTouch = recallCitedFileCandidates(
      db,
      repoId,
      "src/MixedCase.ts",
    );
    assert.equal(
      warmAfterTouch[0]?.used_count,
      1,
      "In-place cache update must reflect incremented used_count immediately",
    );

    recordServeOutcome(db, {
      id: casedCard.id,
      touched: false,
      autoMuteStreak: 2,
    });
    assert.equal(
      db.mutationVersion,
      versionBefore,
      "Ignored streak below mute threshold must not bump db.mutationVersion",
    );
    const warmAfterIgnore1 = recallCitedFileCandidates(
      db,
      repoId,
      "src/MixedCase.ts",
    );
    assert.equal(warmAfterIgnore1[0]?.ignored_streak, 1);

    // Hitting autoMuteStreak must bump mutationVersion and evict from auto-inject recall
    recordServeOutcome(db, {
      id: casedCard.id,
      touched: false,
      autoMuteStreak: 2,
    });
    assert.ok(
      db.mutationVersion > versionBefore,
      "Auto-muting recordServeOutcome must bump db.mutationVersion",
    );
    assert.equal(
      recallCitedFileCandidates(db, repoId, "src/MixedCase.ts").length,
      0,
      "Muted card must be evicted after mutationVersion bump",
    );

    // 2.5 saveMemory strips citations for scope: "global" directly
    const directGlobal = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "global",
      topicKey: "global:direct-save-no-cite",
      kind: "constraint",
      title: "Direct global save strips citations",
      content:
        "When saving global cards directly via saveMemory: avoid storing repo paths -> instead keep citations empty.",
      citations: [{ path: "src/index.ts", sha256: "a".repeat(64) }],
    });
    assert.deepEqual(directGlobal.citations, []);
    assert.equal(
      recallCitedFileCandidates(db, repoId, "src/index.ts").some(
        (c) => c.topic_key === "global:direct-save-no-cite",
      ),
      false,
    );
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Zero-migration supersedes retirement, byte-identical serialization, and multi-line anchor wrap", () => {
  const tmp = makeTempDir("memrec-supersedes-");
  const globalDir = path.join(tmp, "global");
  const db = openSqlite(path.join(tmp, ".pi", "memory.sqlite"));

  try {
    const repoId = "repo_supersedes__12345678";

    // 1. Verify SCHEMA_DDL has zero schema changes (exact expected columns, no supersedes column)
    const cols = db
      .prepare<{ name: string }>("PRAGMA table_info(memories)")
      .all()
      .map((c) => c.name);
    assert.equal(cols.includes("supersedes"), false, "memories table must have zero schema migrations");
    assert.deepEqual(cols, [
      "id",
      "scope_id",
      "topic_key",
      "md_abs_path",
      "md_rel_display",
      "md_mtime_ms",
      "kind",
      "title",
      "content",
      "has_details",
      "symbols_json",
      "links_json",
      "citations_json",
      "paths_json",
      "used_count",
      "ignored_streak",
      "auto_inject",
      "updated_at",
      "last_used_session_id",
    ]);

    // 2. Empty supersedes is omitted from serializeMemoryMarkdown (byte-identical to baseline)
    const oldCard = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "old:rule",
      kind: "constraint",
      title: "Legacy cache cap",
      content:
        "When sizing the legacy cache pool: avoid exceeding 32768 tokens -> instead cap the pool at 32768 tokens.",
    });
    const oldDiskBefore = fs.readFileSync(oldCard.md_abs_path, "utf8");
    assert.equal(
      oldDiskBefore.includes("supersedes:"),
      false,
      "serializeMemoryMarkdown must omit supersedes when empty",
    );
    const reserialized = serializeMemoryMarkdown(parseMemoryMarkdown(oldDiskBefore));
    assert.equal(
      reserialized,
      oldDiskBefore,
      "parse -> serialize without supersedes must be byte-identical",
    );

    // 3. Saving Card B with supersedes: "old:rule" retires old:rule on disk + SQLite and links it
    const newCard = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "new:rule",
      kind: "constraint",
      title: "Updated cache cap",
      content:
        "When sizing the updated cache pool: avoid capping at 32768 tokens -> instead use 65536 tokens on modern drivers.",
      supersedes: "old:rule",
    });
    assert.ok(
      newCard.links.includes("old:rule"),
      "Card B links must include superseded topicKey old:rule",
    );
    const newDisk = fs.readFileSync(newCard.md_abs_path, "utf8");
    assert.ok(newDisk.includes('supersedes: "old:rule"'));

    const oldRowAfter = db
      .prepare<{ auto_inject: number }>(
        `SELECT auto_inject FROM memories WHERE id = ?`,
      )
      .get(oldCard.id);
    assert.equal(oldRowAfter?.auto_inject, 0, "old:rule must be auto_inject=0 in SQLite");
    assert.equal(
      fs.existsSync(oldCard.md_abs_path),
      true,
      "retired old:rule .md file must remain preserved on disk",
    );
    const oldParsedAfter = parseMemoryMarkdown(
      fs.readFileSync(oldCard.md_abs_path, "utf8"),
    );
    assert.equal(
      oldParsedAfter.auto_inject,
      false,
      "retired old:rule .md frontmatter must be updated to auto_inject: false",
    );

    // readMemoryDetails (memory get) surfaces old:rule as a linked predecessor
    const details = readMemoryDetails(db, {
      repoId,
      topicKey: "new:rule",
      scope: "repo",
    });
    assert.ok(
      details?.linkedCards.some((c) => c.topic_key === "old:rule"),
      "readMemoryDetails must surface superseded predecessor in linkedCards",
    );

    // 4. syncMarkdownDirsToSqlite also retires target even when new card sorts alphabetically before old card
    const memDir = path.join(tmp, ".pi", "memories");
    const zzzOldPath = path.join(memDir, "zzz-old.md");
    const aaaNewPath = path.join(memDir, "aaa-new.md");
    fs.writeFileSync(
      zzzOldPath,
      serializeMemoryMarkdown({
        topic_key: "zzz:old",
        scope: "repo",
        kind: "constraint",
        title: "Old sync target",
        content:
          "When running old sync pipeline: avoid skipping verification -> instead run verify before commit.",
        details: "",
        symbols: [],
        links: [],
        citations: [],
        auto_inject: true,
        updated_at: Date.now(),
      }),
      "utf8",
    );
    fs.writeFileSync(
      aaaNewPath,
      serializeMemoryMarkdown({
        topic_key: "aaa:new",
        scope: "repo",
        kind: "constraint",
        title: "New sync replacement",
        content:
          "When running updated sync pipeline: avoid old verify wrapper -> instead run unified sync-verify.",
        details: "",
        symbols: [],
        links: [],
        supersedes: "zzz:old",
        citations: [],
        auto_inject: true,
        updated_at: Date.now(),
      }),
      "utf8",
    );

    const syncRes = syncMarkdownDirsToSqlite(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
    });
    assert.ok(syncRes.upserted >= 2);
    const zzzAfterSync = readMemoryDetails(db, {
      repoId,
      topicKey: "zzz:old",
      scope: "repo",
    });
    const aaaAfterSync = readMemoryDetails(db, {
      repoId,
      topicKey: "aaa:new",
      scope: "repo",
    });
    assert.equal(zzzAfterSync?.card.auto_inject, 0);
    assert.equal(
      parseMemoryMarkdown(fs.readFileSync(zzzOldPath, "utf8")).auto_inject,
      false,
    );
    assert.ok(aaaAfterSync?.card.links.includes("zzz:old"));

    // 5. Multi-line formatter wrap of a >= 12-char anchor stays verified_fresh
    fs.mkdirSync(path.join(tmp, "src"), { recursive: true });
    const wrapFile = path.join(tmp, "src", "formatter-wrap.ts");
    fs.writeFileSync(
      wrapFile,
      "export const buildPipeline = (alpha: number, beta: number, gamma: number) => alpha + beta + gamma;\n",
      "utf8",
    );
    const wrappedCit = captureCitations(tmp, [
      {
        path: "src/formatter-wrap.ts",
        anchor: "alpha: number, beta: number, gamma: number",
      },
    ]);
    // Reformat across multiple lines with extra indentation (Prettier/Biome style wrap)
    fs.writeFileSync(
      wrapFile,
      [
        "export const buildPipeline = (",
        "  alpha: number,",
        "  beta: number,",
        "  gamma: number",
        ") => alpha + beta + gamma;",
        "",
      ].join("\n"),
      "utf8",
    );
    const wrapCheck = verifyCitations(tmp, wrappedCit);
    assert.equal(
      wrapCheck.status,
      "verified_fresh",
      "Multi-line formatter wrapping of >= 12-char anchor must remain verified_fresh",
    );
    assert.equal(wrapCheck.details[0]?.anchorMatched, true);
    assert.notEqual(
      wrapCheck.details[0]?.actualSha256,
      wrapCheck.details[0]?.expectedSha256,
    );

    // 6. captureCitations preserves >= 12-char whitespace-wrapped anchors
    const recapCit = captureCitations(tmp, [
      {
        path: "src/formatter-wrap.ts",
        anchor: "export const buildPipeline = ( alpha: number,",
      },
    ]);
    assert.equal(recapCit.length, 1);
    assert.equal(
      recapCit[0]?.anchor,
      "export const buildPipeline = ( alpha: number,",
      "captureCitations must preserve whitespace-wrapped >= 12-char anchors",
    );

    // 7. Space-padded short anchors (< 12 collapsed chars) must NOT match via whitespace fallback
    const paddedFile = path.join(tmp, "src", "padded-short.ts");
    fs.writeFileSync(paddedFile, "const a = 1;\n", "utf8");
    const paddedCit = [
      {
        path: "src/padded-short.ts",
        sha256: "0".repeat(64),
        anchor: "a =          1",
      },
    ];
    assert.equal(
      verifyCitations(tmp, paddedCit).status,
      "drifted_anchor",
      "Space-padded anchor collapsing below 12 chars must stay drifted_anchor",
    );

    // 8. parseMemoryMarkdown merges supersedes into links when auto_inject=true & allows citations without sha256
    const parsedWithSupersedes = parseMemoryMarkdown(
      [
        "---",
        'topic_key: "new:parsed"',
        'scope: "repo"',
        'kind: "constraint"',
        'title: "Parsed supersedes"',
        'symbols: []',
        'links: []',
        'supersedes: "old:parsed"',
        'citations: [{"path":"src/formatter-wrap.ts","anchor":"alpha: number, beta: number, gamma: number"}]',
        "auto_inject: true",
        "updated_at: 1700000000000",
        "---",
        "When testing parsed frontmatter: avoid dropping sha256-less citations -> instead normalize sha256 to empty string.",
      ].join("\n"),
    );
    assert.ok(
      parsedWithSupersedes.links.includes("old:parsed"),
      "parseMemoryMarkdown must merge supersedes into links when auto_inject=true",
    );
    assert.equal(parsedWithSupersedes.citations.length, 1);
    assert.equal(parsedWithSupersedes.citations[0]?.sha256, "");
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Distinct-session used_count, dispute penalty, promoteMemoryToSkill gate, and scoped FTS5 before LIMIT 128", () => {
  const tmp = makeTempDir("memrec-distinct-fts-");
  const globalDir = path.join(tmp, "global");
  const dbPath = path.join(tmp, ".pi", "memory.sqlite");
  const db = openSqlite(dbPath);

  try {
    const repoId = "repo_active__aaaaaaaa";
    const filePath = path.join(tmp, "src", "worker.ts");
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    fs.writeFileSync(filePath, "export function runWorker() { return 1; }\n", "utf8");

    const card = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "worker:pool-cap",
      kind: "constraint",
      title: "Cap worker pool concurrency",
      content:
        "When spawning background workers in src/worker.ts: avoid unbounded fanout -> instead cap pool concurrency at 4.",
      symbols: ["runWorker"],
      citations: captureCitations(tmp, [{ path: "src/worker.ts", anchor: "runWorker" }]),
    });

    // Warm the repo index cache to verify in-place CachedCard.used_count updates
    assert.equal(recallCitedFileCandidates(db, repoId, "src/worker.ts")[0]?.used_count, 0);

    // 3 touched serves in the SAME sessionId increment used_count only once
    recordServeOutcome(db, { id: card.id, touched: true, sessionId: "sess-1" });
    recordServeOutcome(db, { id: card.id, touched: false });
    recordServeOutcome(db, { id: card.id, touched: true, sessionId: "sess-1" });
    recordServeOutcome(db, { id: card.id, touched: true, sessionId: "sess-1" });

    const afterSameSess = readMemoryDetails(db, { repoId, id: card.id });
    assert.equal(afterSameSess?.card.used_count, 1, "3 touches in same sessionId must increment used_count once");
    assert.equal(afterSameSess?.card.ignored_streak, 0, "touch in same sessionId must still reset ignored_streak");
    assert.equal(
      recallCitedFileCandidates(db, repoId, "src/worker.ts")[0]?.used_count,
      1,
      "CachedCard.used_count must update in place",
    );

    // Promote fails with distinct sessions message while used_count < 3
    const prematurePromote = promoteMemoryToSkill({
      db,
      repoId,
      repoRoot: tmp,
      topicKey: card.topic_key,
    });
    assert.equal(prematurePromote.ok, false);
    assert.match(prematurePromote.reason ?? "", />= 3 distinct sessions/);

    // Dispute penalty decrements used_count (1 -> 0) and increments ignored_streak (0 -> 1), clamping at 0
    recordServeOutcome(db, { id: card.id, touched: false, disputed: true });
    const afterDispute1 = readMemoryDetails(db, { repoId, id: card.id });
    assert.equal(afterDispute1?.card.used_count, 0, "dispute must decrement used_count");
    assert.equal(afterDispute1?.card.ignored_streak, 1, "dispute must increment ignored_streak");
    assert.equal(recallCitedFileCandidates(db, repoId, "src/worker.ts")[0]?.used_count, 0);

    recordServeOutcome(db, { id: card.id, touched: false, disputed: true });
    const afterDispute2 = readMemoryDetails(db, { repoId, id: card.id });
    assert.equal(afterDispute2?.card.used_count, 0, "dispute must clamp used_count at 0");
    assert.equal(afterDispute2?.card.ignored_streak, 2);

    // 3 distinct sessions reach used_count = 3 and unlock promoteMemoryToSkill
    recordServeOutcome(db, { id: card.id, touched: true, sessionId: "sess-a" });
    recordServeOutcome(db, { id: card.id, touched: true, sessionId: "sess-b" });
    recordServeOutcome(db, { id: card.id, touched: true, sessionId: "sess-c" });
    const afterThreeSessions = readMemoryDetails(db, { repoId, id: card.id });
    assert.equal(afterThreeSessions?.card.used_count, 3);
    assert.equal(afterThreeSessions?.card.ignored_streak, 0);

    // ignoreAlreadyRecorded decrements used_count without double-incrementing ignored_streak
    recordServeOutcome(db, {
      id: card.id,
      touched: false,
      disputed: true,
      ignoreAlreadyRecorded: true,
    });
    const afterIgnoreThenDispute = readMemoryDetails(db, { repoId, id: card.id });
    assert.equal(afterIgnoreThenDispute?.card.used_count, 2);
    assert.equal(afterIgnoreThenDispute?.card.ignored_streak, 0);
    assert.equal(
      recallCitedFileCandidates(db, repoId, "src/worker.ts")[0]?.used_count,
      2,
      "CachedCard.used_count must refresh in place for ignoreAlreadyRecorded dispute",
    );
    recordServeOutcome(db, { id: card.id, touched: true, sessionId: "sess-d" });
    assert.equal(readMemoryDetails(db, { repoId, id: card.id })?.card.used_count, 3);

    const promoted = promoteMemoryToSkill({
      db,
      repoId,
      repoRoot: tmp,
      topicKey: card.topic_key,
    });
    assert.equal(promoted.ok, true, `Expected promoteMemoryToSkill to succeed: ${promoted.reason}`);
    const promotedSkillText = fs.readFileSync(promoted.skillPath!, "utf8");
    const promotedDescMatch = promotedSkillText.match(/^description:\s*(.+)$/m);
    assert.ok(promotedDescMatch, "Promoted SKILL.md must include description frontmatter");
    const promotedDesc = JSON.parse(promotedDescMatch![1]!) as string;
    assert.ok(
      promotedDesc.length >= 1 && promotedDesc.length <= 160,
      `Promoted description must be 1..160 chars, got ${promotedDesc.length}: ${promotedDesc}`,
    );
    assert.ok(promotedDesc.includes("worker.ts") && promotedDesc.includes("runWorker"));
    assert.equal(
      promotedDesc.includes("unbounded fanout"),
      false,
      "Promoted description must not duplicate L1 body",
    );
    const promotedBody = promotedSkillText.split("\n---\n").slice(1).join("\n---\n");
    assert.ok(promotedBody.includes("avoid unbounded fanout -> instead cap pool concurrency at 4."));

    // >128 high-scoring cards in foreign scope_ids must NOT starve FTS5 recall in the active repo
    const activeTarget = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "active:quantum-token-rule",
      kind: "constraint",
      title: "Active repo fallback rule",
      content:
        "When handling xylophonezeta scheduler drift in active repo: avoid implicit retries -> instead flush pending batches.",
    });

    const foreignRoot = makeTempDir("memrec-foreign-");
    try {
      const foreignRepoId = "repo_foreign__bbbbbbbb";
      for (let i = 1; i <= 140; i += 1) {
        saveMemory(db, {
          repoId: foreignRepoId,
          repoRoot: foreignRoot,
          globalDir,
          scope: "repo",
          topicKey: `foreign:xylophonezeta-${i}`,
          kind: "constraint",
          title: `xylophonezeta xylophonezeta rule ${i}`,
          content: `When tuning xylophonezeta pipeline #${i}: avoid xylophonezeta defaults -> instead pin xylophonezeta worker count.`,
          symbols: ["xylophonezeta"],
        });
      }

      const hits = recallCandidates(db, {
        repoId,
        repoRoot: tmp,
        prompt: "Fix xylophonezeta scheduler drift",
        limit: 6,
      });
      assert.equal(
        hits.some((h) => h.id === activeTarget.id),
        true,
        "Active repo card must not be starved by >128 higher-BM25 foreign scope_id cards",
      );
      assert.equal(
        hits.every((h) => h.scope_id === repoId || h.scope_id === "global"),
        true,
        "FTS5 results must stay strictly scoped to active repo + global",
      );
    } finally {
      fs.rmSync(foreignRoot, { recursive: true, force: true });
    }
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("POSIX paths: glob compiler, rejection rules, 8-glob cap, schema migration, global stripping & specificity ranking", () => {
  // 1. Glob compiler semantics: *, ?, **/, /**
  const singleStar = compilePosixGlob("src/*.ts");
  assert.ok(singleStar);
  assert.equal(singleStar.test("src/index.ts"), true);
  assert.equal(singleStar.test("src/sub/index.ts"), false);

  const singleChar = compilePosixGlob("src/db?.ts");
  assert.ok(singleChar);
  assert.equal(singleChar.test("src/db1.ts"), true);
  assert.equal(singleChar.test("src/db.ts"), false);
  assert.equal(singleChar.test("src/db/1.ts"), false);

  const doubleStarMid = compilePosixGlob("src/**/*.ts");
  assert.ok(doubleStarMid);
  assert.equal(doubleStarMid.test("src/index.ts"), true);
  assert.equal(doubleStarMid.test("src/a/b/index.ts"), true);
  assert.equal(doubleStarMid.test("other/src/index.ts"), false);

  const doubleStarTrail = compilePosixGlob("src/api/**");
  assert.ok(doubleStarTrail);
  assert.equal(doubleStarTrail.test("src/api/routes.ts"), true);
  assert.equal(doubleStarTrail.test("src/api/v1/auth.ts"), true);
  assert.equal(doubleStarTrail.test("src/api2/routes.ts"), false);

  // 2. Reject empty, absolute, .., sensitive paths, and catch-all globs
  for (const rejected of [
    "",
    "   ",
    "/etc/passwd",
    "C:\\Users\\secret\\a.ts",
    "C:foo.ts",
    "~",
    "~/src/a.ts",
    "../secret.ts",
    "src/../a.ts",
    "*",
    "**",
    "**/*",
    "**/**",
    "*/**",
    ".env",
    ".env*",
    "**/.env.*",
    "**/*.pem",
    "certs/*.key",
    "**/*auth.json*",
    "**/credentials/**",
  ]) {
    assert.equal(
      compilePosixGlob(rejected),
      null,
      `compilePosixGlob must reject "${rejected}"`,
    );
  }

  // 3. Cap at 8 normalized globs per card & deduplicate
  const capped = normalizePathGlobs([
    "./src/p1/*.ts",
    "src\\p1\\*.ts",
    "**/*",
    ".env*",
    "src/p2/*.ts",
    "src/p3/*.ts",
    "src/p4/*.ts",
    "src/p5/*.ts",
    "src/p6/*.ts",
    "src/p7/*.ts",
    "src/p8/*.ts",
    "src/p9/*.ts",
    "src/p10/*.ts",
  ]);
  assert.equal(capped.length, MAX_CARD_PATHS);
  assert.deepEqual(capped, [
    "src/p1/*.ts",
    "src/p2/*.ts",
    "src/p3/*.ts",
    "src/p4/*.ts",
    "src/p5/*.ts",
    "src/p6/*.ts",
    "src/p7/*.ts",
    "src/p8/*.ts",
  ]);

  // 4. Frontmatter parse/serialize round-trip, YAML list syntax, and global stripping
  const repoMd = [
    "---",
    'topic_key: "api:auth-header"',
    'scope: "repo"',
    'kind: "constraint"',
    'title: "Require X-Auth-Version header"',
    "symbols: []",
    "links: []",
    "citations: []",
    "paths: # apply to API handlers",
    "  - src/api/**/*.ts",
    '  - "**/*"',
    '  - ".env*"',
    "  - src/api/auth/*.ts",
    "auto_inject: true",
    "updated_at: 1700000000000",
    "---",
    "When modifying API handlers: avoid omitting X-Auth-Version -> instead validate X-Auth-Version in middleware.",
    "",
  ].join("\n");
  const parsedRepo = parseMemoryMarkdown(repoMd);
  assert.deepEqual(parsedRepo.paths, ["src/api/**/*.ts", "src/api/auth/*.ts"]);
  const serializedRepo = serializeMemoryMarkdown(parsedRepo);
  assert.ok(
    serializedRepo.includes('paths: ["src/api/**/*.ts","src/api/auth/*.ts"]'),
  );
  assert.deepEqual(parseMemoryMarkdown(serializedRepo).paths, [
    "src/api/**/*.ts",
    "src/api/auth/*.ts",
  ]);

  const parsedGlobal = parseMemoryMarkdown(
    repoMd.replace('scope: "repo"', 'scope: "global"'),
  );
  assert.equal(parsedGlobal.paths, undefined);

  // 5. Legacy SQLite migration adds paths_json via PRAGMA table_info
  const tmp = makeTempDir("memrec-paths-");
  const globalDir = path.join(tmp, "global");
  const dbPath = path.join(tmp, ".pi", "memory.sqlite");
  const db = openSqlite(dbPath);
  try {
    const repoId = "repo_paths__12345678";
    // Simulate a legacy DB missing paths_json
    db.exec("ALTER TABLE memories DROP COLUMN paths_json");
    db.close();

    const migratedDb = openSqlite(dbPath);
    try {
      const cols = migratedDb
        .prepare<{ name: string }>("PRAGMA table_info(memories)")
        .all();
      assert.equal(
        cols.some((c) => c.name === "paths_json"),
        true,
        "openSqlite must add paths_json column via PRAGMA table_info migration",
      );

      // Save repo cards with different glob specificities + global card whose paths must be stripped
      const broadCard = saveMemory(migratedDb, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: "api:broad-rule",
        kind: "constraint",
        title: "Broad API rule",
        content:
          "When editing any API file: avoid sync disk reads -> instead use async streaming handlers.",
        paths: ["src/api/**", "**/*", ".env*"],
      });
      assert.deepEqual(broadCard.paths, ["src/api/**"]);

      const narrowCard = saveMemory(migratedDb, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: "api:auth-specific",
        kind: "constraint",
        title: "Auth middleware rule",
        content:
          "When editing auth handlers: avoid unsigned JWT fallback -> instead reject missing kid headers.",
        paths: ["src/api/auth/*.ts"],
      });
      assert.deepEqual(narrowCard.paths, ["src/api/auth/*.ts"]);

      const tieCard = saveMemory(migratedDb, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: "api:auth-specific-tie",
        kind: "constraint",
        title: "Auth tie-break rule",
        content:
          "When editing auth handlers: avoid caching revoked sessions -> instead check the revocation list.",
        paths: ["src/api/auth/*.ts"],
      });

      const globalCard = saveMemory(migratedDb, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "global",
        topicKey: "global:no-paths",
        kind: "constraint",
        title: "Global rule must strip paths",
        content:
          "When running global scripts: avoid hardcoded home directories -> instead read os.homedir().",
        paths: ["src/api/**"],
      });
      assert.deepEqual(globalCard.paths, []);
      assert.equal(
        fs.readFileSync(globalCard.md_abs_path, "utf8").includes("paths:"),
        false,
        "global card markdown must strip paths:",
      );

      // Specificity ordering: more literal path chars first, then id ASC
      const matches = recallPathGlobCandidates(
        migratedDb,
        repoId,
        "src/api/auth/token.ts",
      );
      assert.deepEqual(
        matches.map((m) => m.id),
        [narrowCard.id, tieCard.id, broadCard.id],
      );

      // ExcludeIds and sensitive paths respected
      const excluded = recallPathGlobCandidates(
        migratedDb,
        repoId,
        "src/api/auth/token.ts",
        [narrowCard.id],
      );
      assert.deepEqual(
        excluded.map((m) => m.id),
        [tieCard.id, broadCard.id],
      );
      assert.deepEqual(
        recallPathGlobCandidates(migratedDb, repoId, "src/api/.env"),
        [],
      );

      // Full rebuild from Markdown preserves paths
      migratedDb.exec("DELETE FROM memories; DELETE FROM memories_fts;");
      const syncRes = syncMarkdownDirsToSqlite(migratedDb, {
        repoId,
        repoRoot: tmp,
        globalDir,
        force: true,
      });
      assert.equal(syncRes.errors.length, 0);
      const rebuiltMatches = recallPathGlobCandidates(
        migratedDb,
        repoId,
        "src/api/auth/token.ts",
      );
      assert.equal(rebuiltMatches.length, 3);
      assert.equal(rebuiltMatches[2]?.topic_key, "api:broad-rule");
      assert.ok(
        rebuiltMatches[0]!.id < rebuiltMatches[1]!.id,
        "equal-specificity path matches must break ties by id ASC after rebuild",
      );
      assert.deepEqual(
        new Set(rebuiltMatches.slice(0, 2).map((m) => m.topic_key)),
        new Set(["api:auth-specific", "api:auth-specific-tie"]),
      );

      // Equal literal-char count: exact path must outrank older wildcard glob
      const wildcardTie = saveMemory(migratedDb, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: "api:routes-wildcard",
        kind: "constraint",
        title: "Routes wildcard rule",
        content:
          "When editing routes files: avoid implicit 500 strings -> instead throw typed HTTP errors.",
        paths: ["src/api/routes*.ts"],
      });
      const exactTie = saveMemory(migratedDb, {
        repoId,
        repoRoot: tmp,
        globalDir,
        scope: "repo",
        topicKey: "api:routes-exact",
        kind: "constraint",
        title: "Routes exact rule",
        content:
          "When editing src/api/routes.ts: avoid dynamic requires -> instead use static route imports.",
        paths: ["src/api/routes.ts"],
      });
      assert.ok(wildcardTie.id < exactTie.id);
      const exactRanking = recallPathGlobCandidates(
        migratedDb,
        repoId,
        "src/api/routes.ts",
      );
      assert.equal(exactRanking[0]?.id, exactTie.id);
      assert.equal(exactRanking[1]?.id, wildcardTie.id);
    } finally {
      migratedDb.close();
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("promoteMemoryToSkill keeps YAML description <= 160 chars without duplicating long L1 while preserving L1/L2 in body", () => {
  const tmp = makeTempDir("memrec-promote-compact-desc-");
  const globalDir = path.join(tmp, "global");
  const db = openSqlite(path.join(tmp, ".pi", "memory.sqlite"));

  try {
    const repoId = "repo_promote_compact__12345678";
    const srcFile = path.join(tmp, "src", "db", "pool.ts");
    fs.mkdirSync(path.dirname(srcFile), { recursive: true });
    fs.writeFileSync(srcFile, "export function openPool() { return true; }\n", "utf8");

    const longL1 =
      "When tuning SQLite WAL checkpoints and pool sizing during parallel test shards: avoid concurrent writers sharing a single busy_timeout=0 connection -> instead serialize schema migrations, cap pooled writers at 4, and checkpoint explicitly after bulk upserts so readers never stall under WAL lock contention.";
    assert.ok(longL1.length > 220, "Test fixture L1 must clearly exceed 160 chars");
    const l2Details =
      "1. Run PRAGMA wal_checkpoint(TRUNCATE) after batch imports.\n2. Keep busy_timeout >= 5000ms for all worker handles.";

    const card = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "db:wal-pool-sizing",
      kind: "constraint",
      title: "Serialize SQLite WAL pool migrations",
      content: longL1,
      details: l2Details,
      paths: ["src/db/**", "scripts/*.ts", "test/**"],
      symbols: ["openPool", "runMigration"],
      citations: captureCitations(tmp, [{ path: "src/db/pool.ts", anchor: "openPool" }]),
    });

    const promoted = promoteMemoryToSkill({
      db,
      repoId,
      repoRoot: tmp,
      topicKey: card.topic_key,
      force: true,
    });
    assert.equal(promoted.ok, true, `Expected promote to succeed: ${promoted.reason}`);

    const skillText = fs.readFileSync(promoted.skillPath!, "utf8");
    const fmEnd = skillText.indexOf("\n---\n", 4);
    assert.ok(fmEnd > 0, "SKILL.md must have closed YAML frontmatter");
    const frontmatter = skillText.slice(0, fmEnd);
    const body = skillText.slice(fmEnd + "\n---\n".length);

    const descMatch = frontmatter.match(/^description:\s*(.+)$/m);
    assert.ok(descMatch, "Frontmatter must contain description");
    const parsedDesc = JSON.parse(descMatch![1]!) as string;
    assert.ok(parsedDesc.length >= 1 && parsedDesc.length <= 160);
    assert.equal(/[\r\n]/.test(parsedDesc), false, "description must be single-line");
    assert.ok(parsedDesc.includes("Serialize SQLite WAL pool migrations"));
    assert.ok(parsedDesc.includes("src/db/**") && parsedDesc.includes("scripts/*.ts"));
    assert.equal(parsedDesc.includes("test/**"), false, "trigger anchors must cap at 2");
    assert.equal(
      parsedDesc.includes(longL1),
      false,
      "description must not duplicate full L1 body",
    );
    assert.equal(
      parsedDesc.includes("WAL lock contention"),
      false,
      "description must not pull L1 body content into <available_skills>",
    );

    assert.ok(body.includes(longL1), "Markdown body must preserve full L1");
    assert.ok(body.includes("## Details") && body.includes(l2Details), "Markdown body must preserve full L2");
    assert.ok(body.includes("`openPool`") && body.includes("`src/db/pool.ts`"));

    // Edge case: >160-char multiline title still clamps description to <= 160 single-line chars
    const longTitleCard = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "ops:very-long-title",
      kind: "constraint",
      title: `${"Long workflow title segment ".repeat(8)}\nwith newline`,
      content:
        "When running long-title deploy checks: avoid bypassing readiness probes -> instead wait for healthy status across all nodes.",
      symbols: ["verifyReady"],
    });
    const promotedLongTitle = promoteMemoryToSkill({
      db,
      repoId,
      repoRoot: tmp,
      topicKey: longTitleCard.topic_key,
      force: true,
    });
    assert.equal(promotedLongTitle.ok, true);
    const longTitleText = fs.readFileSync(promotedLongTitle.skillPath!, "utf8");
    const longTitleDesc = JSON.parse(
      longTitleText.match(/^description:\s*(.+)$/m)![1]!,
    ) as string;
    assert.ok(longTitleDesc.length >= 1 && longTitleDesc.length <= 160);
    assert.equal(/[\r\n]/.test(longTitleDesc), false);

    // Edge case: empty title in DB falls back to non-empty skillSlug (and private blocks never leak)
    const privateTitleCard = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "ops:private-title-fallback",
      kind: "constraint",
      title: "<private>internal secret title</private>",
      content:
        "When exporting diagnostic bundles: avoid including private keys -> instead scrub secrets before packaging tarballs.",
    });
    db.prepare("UPDATE memories SET title = '' WHERE id = ?").run(privateTitleCard.id);
    const promotedPrivateTitle = promoteMemoryToSkill({
      db,
      repoId,
      repoRoot: tmp,
      topicKey: privateTitleCard.topic_key,
      force: true,
    });
    assert.equal(promotedPrivateTitle.ok, true);
    const privateTitleText = fs.readFileSync(promotedPrivateTitle.skillPath!, "utf8");
    const privateTitleDesc = JSON.parse(
      privateTitleText.match(/^description:\s*(.+)$/m)![1]!,
    ) as string;
    assert.ok(privateTitleDesc.length >= 1 && privateTitleDesc.length <= 160);
    assert.equal(privateTitleDesc.includes("internal secret title"), false);
    assert.equal(privateTitleDesc, "ops-private-title-fallback");

    // Finding 1 & 3: hand-edited raw secret symbol, sensitive citation, and same-file paths+citations dedup
    const memoriesDir = path.join(tmp, ".pi", "memories");
    fs.mkdirSync(memoriesDir, { recursive: true });
    fs.writeFileSync(
      path.join(memoriesDir, "sec-sync-card.md"),
      [
        "---",
        'topic_key: "sec:sync-card"',
        'scope: "repo"',
        'kind: "constraint"',
        'title: "Pool hygiene rule"',
        'paths: ["src/db/pool.ts"]',
        'citations: [{"path":"src/db/pool.ts","anchor":"openPool"},{"path":"config/credentials/prod.txt"}]',
        'symbols: ["OPENAI_API_KEY=sk-secrettoken12345", "<private>hiddenFn</private>", "openPool"]',
        "auto_inject: true",
        "updated_at: 1700000000000",
        "---",
        "When modifying SQLite pool initialization: avoid leaking tokens or duplicating paths -> instead keep credentials outside memory cards.",
      ].join("\n"),
      "utf8",
    );
    syncMarkdownDirsToSqlite(db, { repoId, repoRoot: tmp, globalDir });
    // Also inject a sensitive citation directly into SQLite to exercise promoteMemoryToSkill's own guard
    db.prepare(
      "UPDATE memories SET citations_json = ? WHERE scope_id = ? AND topic_key = ?",
    ).run(
      JSON.stringify([
        { path: "src/db/pool.ts", sha256: "0".repeat(64), anchor: "openPool" },
        { path: "config/credentials/prod.txt", sha256: "1".repeat(64) },
      ]),
      repoId,
      "sec:sync-card",
    );
    const promotedSec = promoteMemoryToSkill({
      db,
      repoId,
      repoRoot: tmp,
      topicKey: "sec:sync-card",
      force: true,
    });
    assert.equal(promotedSec.ok, true, `Expected sec:sync-card promote to succeed: ${promotedSec.reason}`);
    const secSkillText = fs.readFileSync(promotedSec.skillPath!, "utf8");
    const secDesc = JSON.parse(
      secSkillText.match(/^description:\s*(.+)$/m)![1]!,
    ) as string;
    assert.equal(secDesc, "Pool hygiene rule (applies to src/db/pool.ts, openPool)");
    for (const forbidden of [
      "sk-secrettoken12345",
      "OPENAI_API_KEY",
      "hiddenFn",
      "credentials/prod.txt",
    ]) {
      assert.equal(
        secSkillText.includes(forbidden),
        false,
        `Promoted SKILL.md must not leak ${forbidden}`,
      );
    }

    // Finding 2: fit 1 complete trigger when 2 overflow, and keep full title with no unclosed "(" when 1 overflows
    const midTitle =
      "Ensure rolling deploys drain active HTTP connections and verify health probes before rotating worker containers in cluster";
    assert.equal(midTitle.length, 122);
    const midTitleCard = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "ops:mid-title-fit",
      kind: "constraint",
      title: midTitle,
      content:
        "When rotating worker containers: avoid dropping inflight sockets -> instead drain active HTTP connections cleanly.",
      symbols: ["promoteReplica", "drainPool"],
    });
    const promotedMid = promoteMemoryToSkill({
      db,
      repoId,
      repoRoot: tmp,
      topicKey: midTitleCard.topic_key,
      force: true,
    });
    assert.equal(promotedMid.ok, true);
    const midDesc = JSON.parse(
      fs.readFileSync(promotedMid.skillPath!, "utf8").match(/^description:\s*(.+)$/m)![1]!,
    ) as string;
    assert.ok(midDesc.length <= 160);
    assert.equal(midDesc, `${midTitle} (applies to promoteReplica)`);

    const nearCapTitle =
      "Keep rolling deploy readiness checks strictly green across every region before terminating legacy worker pools and flushing telemetry buffers cleanly.";
    assert.equal(nearCapTitle.length, 150);
    const nearCapCard = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "ops:near-cap-title",
      kind: "constraint",
      title: nearCapTitle,
      content:
        "When terminating legacy worker pools: avoid cutting telemetry short -> instead wait for green readiness checks across regions.",
      symbols: ["promoteReplica"],
    });
    const promotedNearCap = promoteMemoryToSkill({
      db,
      repoId,
      repoRoot: tmp,
      topicKey: nearCapCard.topic_key,
      force: true,
    });
    assert.equal(promotedNearCap.ok, true);
    const nearCapDesc = JSON.parse(
      fs.readFileSync(promotedNearCap.skillPath!, "utf8").match(/^description:\s*(.+)$/m)![1]!,
    ) as string;
    assert.equal(nearCapDesc, nearCapTitle);
    assert.equal(nearCapDesc.includes("("), false);
    assert.equal(nearCapDesc.includes("..."), false);
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("verifyCitations rejects generic boilerplate anchors while matching specific identifiers", () => {
  const tmp = makeTempDir("memrec-generic-anchors-");
  try {
    fs.mkdirSync(path.join(tmp, "src"), { recursive: true });
    const billingFile = path.join(tmp, "src", "billing.ts");
    fs.writeFileSync(
      billingFile,
      [
        "export default function chargeInvoiceV1(id: string) {",
        "  try {",
        "    if (!id) return null;",
        "    // io::Error cleanup via fs.rm (v1.11)",
        "    return id;",
        "  } catch (err) {",
        "    return null;",
        "  }",
        "}",
        "",
      ].join("\n"),
      "utf8",
    );

    // captureCitations must strip pure-boilerplate anchors while keeping specific identifiers
    const capReturnNull = captureCitations(tmp, [
      { path: "src/billing.ts", anchor: "return null;" },
    ]);
    assert.equal(capReturnNull.length, 1);
    assert.equal(capReturnNull[0]?.anchor, undefined);

    const capCatchErr = captureCitations(tmp, [
      { path: "src/billing.ts", anchor: "} catch (err) {" },
    ]);
    assert.equal(capCatchErr.length, 1);
    assert.equal(capCatchErr[0]?.anchor, undefined);

    const capExportDefault = captureCitations(tmp, [
      { path: "src/billing.ts", anchor: "export default" },
    ]);
    assert.equal(capExportDefault.length, 1);
    assert.equal(capExportDefault[0]?.anchor, undefined);

    const capSpecific = captureCitations(tmp, [
      { path: "src/billing.ts", anchor: "chargeInvoiceV1" },
    ]);
    assert.equal(capSpecific.length, 1);
    assert.equal(capSpecific[0]?.anchor, "chargeInvoiceV1");

    for (const compoundAnchor of ["io::Error", "fs.rm", "v1.11"]) {
      const capCompound = captureCitations(tmp, [
        { path: "src/billing.ts", anchor: compoundAnchor },
      ]);
      assert.equal(capCompound.length, 1);
      assert.equal(
        capCompound[0]?.anchor,
        compoundAnchor,
        `compound technical anchor "${compoundAnchor}" must be preserved`,
      );
    }

    // Pre-existing stored boilerplate anchors still verify fresh if SHA-256 is unchanged
    const originalSha = capSpecific[0]!.sha256;
    assert.equal(
      verifyCitations(tmp, [
        { path: "src/billing.ts", sha256: originalSha, anchor: "return null;" },
      ]).status,
      "verified_fresh",
    );

    // Rewrite file so SHA-256 changes while boilerplate lines and chargeInvoiceV1 remain
    fs.writeFileSync(
      billingFile,
      [
        "export default function chargeInvoiceV1(id: string, currency: string) {",
        "  try {",
        "    if (!id || !currency) return null;",
        "    return `${id}:${currency}`;",
        "  } catch (err) {",
        "    return null;",
        "  }",
        "}",
        "",
      ].join("\n"),
      "utf8",
    );

    const driftedReturnNull = verifyCitations(tmp, [
      { path: "src/billing.ts", sha256: originalSha, anchor: "return null;" },
    ]);
    assert.equal(driftedReturnNull.status, "drifted_anchor");
    assert.equal(driftedReturnNull.details[0]?.anchorMatched, false);

    const driftedCatchErr = verifyCitations(tmp, [
      { path: "src/billing.ts", sha256: originalSha, anchor: "} catch (err) {" },
    ]);
    assert.equal(driftedCatchErr.status, "drifted_anchor");
    assert.equal(driftedCatchErr.details[0]?.anchorMatched, false);

    const freshSpecific = verifyCitations(tmp, capSpecific);
    assert.equal(freshSpecific.status, "verified_fresh");
    assert.equal(freshSpecific.details[0]?.anchorMatched, true);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Stage-1 tie-breaking: BM25 rank-1 used_count=0 outranks rank-4 used_count=10 while equal-RRF ties prefer repo scope and higher used_count", () => {
  const tmp = makeTempDir("memrec-rrf-tiebreak-");
  const globalDir = path.join(tmp, "global");
  const db = openSqlite(path.join(tmp, ".pi", "memory.sqlite"));

  try {
    const repoId = "repo_tiebreak__44444444";

    // Part 1: BM25 rank-1 (used_count=0) must outrank BM25 rank-4 (used_count=10)
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "rank1:fresh",
      kind: "constraint",
      title: "Zephyr quorum heartbeat shard invariant",
      content:
        "When tuning zephyr quorum heartbeat shard leases: avoid sub-second timeouts -> instead pin lease ticks above 2000ms.",
      symbols: ["zephyr", "quorum", "heartbeat", "shard"],
    });
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "rank2:mid",
      kind: "constraint",
      title: "Zephyr quorum heartbeat logging",
      content:
        "When sampling zephyr quorum heartbeat events: avoid synchronous stdout -> instead buffer metrics asynchronously.",
      symbols: ["zephyr", "quorum", "heartbeat"],
    });
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "rank3:mid",
      kind: "constraint",
      title: "Zephyr quorum retry backoff",
      content:
        "When retrying zephyr quorum RPC calls: avoid tight spin loops -> instead apply jittered exponential backoff.",
      symbols: ["zephyr", "quorum"],
    });
    const staleRank4 = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "rank4:stale",
      kind: "constraint",
      title: "General scheduler note",
      content:
        "When inspecting legacy zephyr batch jobs: avoid mutating shared temp dirs -> instead allocate per-job folders.",
    });

    for (let s = 1; s <= 10; s += 1) {
      recordServeOutcome(db, {
        id: staleRank4.id,
        touched: true,
        sessionId: `sess-stale-${s}`,
      });
    }

    const rankHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "zephyr quorum heartbeat shard",
      limit: 10,
    });
    assert.equal(rankHits[0]?.topic_key, "rank1:fresh");
    assert.equal(rankHits[0]?.bm25Rank, 1);
    assert.equal(rankHits[0]?.used_count, 0);
    assert.equal(rankHits[0]?.score, rankHits[0]?.rrfScore);

    const staleIdx = rankHits.findIndex((c) => c.topic_key === "rank4:stale");
    assert.ok(staleIdx > 0, `Expected rank4:stale to rank below rank1:fresh, got index ${staleIdx}`);
    assert.equal(rankHits[staleIdx]?.bm25Rank, 4);
    assert.equal(rankHits[staleIdx]?.used_count, 10);

    // Part 2: Exact equal-RRF tie prefers repo scope over global (even when global has used_count=10)
    // At rrfK=43:
    //   BM25 rank-1 (1/44) + PPR rank-5 (0.75/48) = 27/704
    //   File rank-1 with 4 cited cards (spec=0.25, scale=0.75 -> 0.9375/44) + PPR rank-1 (0.75/44) = 27/704
    fs.mkdirSync(path.join(tmp, "src"), { recursive: true });
    fs.writeFileSync(path.join(tmp, "src", "quad.ts"), "export const quad = 4;\n", "utf8");
    const quadCit = captureCitations(tmp, ["src/quad.ts"]);

    const globalTie = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "global",
      topicKey: "tie:global-bm25",
      kind: "constraint",
      title: "Nebula calibration guard",
      content:
        "When executing nebulaonlytoken sweeps across machines: avoid default precision -> instead lock fp32 accumulators.",
    });
    for (let s = 1; s <= 10; s += 1) {
      recordServeOutcome(db, {
        id: globalTie.id,
        touched: true,
        sessionId: `sess-global-${s}`,
      });
    }

    const repoFileCards = [];
    for (let i = 1; i <= 4; i += 1) {
      repoFileCards.push(
        saveMemory(db, {
          repoId,
          repoRoot: tmp,
          globalDir,
          scope: "repo",
          topicKey: `tie:repo-file-${i}`,
          kind: "constraint",
          title: `Quad module guardrail #${i}`,
          content: `When editing quad worker #${i}: avoid unbuffered writes -> instead flush chunks before closing descriptors.`,
          citations: quadCit,
        }),
      );
    }

    const scopeTieHits = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "nebulaonlytoken",
      activeFiles: ["src/quad.ts"],
      rrfK: 43,
      limit: 10,
    });
    const repoTopIdx = scopeTieHits.findIndex((c) => c.topic_key === "tie:repo-file-1");
    const globalIdx = scopeTieHits.findIndex((c) => c.topic_key === "tie:global-bm25");
    assert.ok(repoTopIdx >= 0 && globalIdx >= 0);
    assert.ok(
      Math.abs(scopeTieHits[repoTopIdx]!.rrfScore - scopeTieHits[globalIdx]!.rrfScore) <= 1e-9,
      `Expected equal RRF scores for tie test, got repo=${scopeTieHits[repoTopIdx]!.rrfScore} vs global=${scopeTieHits[globalIdx]!.rrfScore}`,
    );
    assert.ok(
      repoTopIdx < globalIdx,
      `Expected repo scope to beat global on equal RRF (repoIdx=${repoTopIdx}, globalIdx=${globalIdx})`,
    );

    // Part 3: Same-scope equal-RRF tie prefers higher used_count
    const repoBm25Tie = saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "tie:repo-bm25",
      kind: "constraint",
      title: "Quasar calibration guard",
      content:
        "When executing quasaronlytoken sweeps in this repo: avoid default precision -> instead lock fp32 accumulators.",
    });
    // Give tie:repo-file-1 used_count=3 and tie:repo-bm25 used_count=0
    for (let s = 1; s <= 3; s += 1) {
      recordServeOutcome(db, {
        id: repoFileCards[0]!.id,
        touched: true,
        sessionId: `sess-file1-${s}`,
      });
    }
    const usedTieHits1 = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "quasaronlytoken",
      activeFiles: ["src/quad.ts"],
      rrfK: 43,
      limit: 10,
    });
    const file1Idx1 = usedTieHits1.findIndex((c) => c.topic_key === "tie:repo-file-1");
    const bm25Idx1 = usedTieHits1.findIndex((c) => c.topic_key === "tie:repo-bm25");
    assert.ok(file1Idx1 >= 0 && bm25Idx1 >= 0);
    assert.ok(
      Math.abs(usedTieHits1[file1Idx1]!.rrfScore - usedTieHits1[bm25Idx1]!.rrfScore) <= 1e-9,
      `Expected equal RRF scores, got file1=${usedTieHits1[file1Idx1]!.rrfScore} vs bm25=${usedTieHits1[bm25Idx1]!.rrfScore}`,
    );
    assert.ok(
      file1Idx1 < bm25Idx1,
      `Expected used_count=3 to beat used_count=0 on equal RRF (file1Idx=${file1Idx1}, bm25Idx=${bm25Idx1})`,
    );

    // Now boost tie:repo-bm25 to used_count=5 > 3 and verify order flips
    for (let s = 1; s <= 5; s += 1) {
      recordServeOutcome(db, {
        id: repoBm25Tie.id,
        touched: true,
        sessionId: `sess-bm25-${s}`,
      });
    }
    const usedTieHits2 = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "quasaronlytoken",
      activeFiles: ["src/quad.ts"],
      rrfK: 43,
      limit: 10,
    });
    const file1Idx2 = usedTieHits2.findIndex((c) => c.topic_key === "tie:repo-file-1");
    const bm25Idx2 = usedTieHits2.findIndex((c) => c.topic_key === "tie:repo-bm25");
    assert.ok(
      bm25Idx2 < file1Idx2,
      `Expected used_count=5 to beat used_count=3 on equal RRF (bm25Idx=${bm25Idx2}, file1Idx=${file1Idx2})`,
    );
  } finally {
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("writeFileAtomicSync retries transient win32 rename errors and leaves no .tmp files", () => {
  const tmp = makeTempDir("memrec-win32-atomic-");
  try {
    const targetPath = path.join(tmp, "card.md");
    let attempts = 0;
    const waits: number[] = [];

    writeFileAtomicSync(targetPath, "hello win32\n", {
      platform: "win32",
      sleepSync: (ms) => {
        waits.push(ms);
      },
      renameSync: (oldPath, newPath) => {
        attempts += 1;
        if (attempts <= 2) {
          const err = new Error("EPERM: operation not permitted") as NodeJS.ErrnoException;
          err.code = "EPERM";
          throw err;
        }
        fs.renameSync(oldPath, newPath);
      },
    });

    assert.equal(attempts, 3, "should succeed on attempt 3 after two transient EPERM errors");
    assert.deepEqual(waits, [10, 20]);
    assert.equal(fs.readFileSync(targetPath, "utf8"), "hello win32\n");
    assert.deepEqual(fs.readdirSync(tmp), ["card.md"], "no leftover .tmp file should remain");

    // Exhausting all 4 win32 attempts cleans up the .tmp file and rethrows
    const failPath = path.join(tmp, "exhausted.md");
    let failAttempts = 0;
    const failWaits: number[] = [];
    assert.throws(
      () => {
        writeFileAtomicSync(failPath, "should fail\n", {
          platform: "win32",
          sleepSync: (ms) => {
            failWaits.push(ms);
          },
          renameSync: () => {
            failAttempts += 1;
            const err = new Error("EBUSY: resource busy or locked") as NodeJS.ErrnoException;
            err.code = "EBUSY";
            throw err;
          },
        });
      },
      (err: unknown) => (err as NodeJS.ErrnoException)?.code === "EBUSY",
    );
    assert.equal(failAttempts, 4);
    assert.deepEqual(failWaits, [10, 20, 40]);
    assert.deepEqual(fs.readdirSync(tmp), ["card.md"], "failed atomic write must clean up .tmp file");

    // Non-win32 platforms do not retry EPERM
    let posixAttempts = 0;
    const posixWaits: number[] = [];
    assert.throws(
      () => {
        writeFileAtomicSync(failPath, "no retry on linux\n", {
          platform: "linux",
          sleepSync: (ms) => {
            posixWaits.push(ms);
          },
          renameSync: () => {
            posixAttempts += 1;
            const err = new Error("EPERM") as NodeJS.ErrnoException;
            err.code = "EPERM";
            throw err;
          },
        });
      },
      (err: unknown) => (err as NodeJS.ErrnoException)?.code === "EPERM",
    );
    assert.equal(posixAttempts, 1);
    assert.deepEqual(posixWaits, []);
    assert.deepEqual(fs.readdirSync(tmp), ["card.md"]);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("Audit regressions: symlink citations blocked, earlier-sorting duplicate .md cannot hijack, and win32 drive-case sync hits mtime cache", () => {
  const base = makeTempDir("memrec-audit-p1-");
  const repoRoot = path.join(base, "repo");
  const outsideDir = path.join(base, "outside");
  const globalDir = path.join(base, "global");
  fs.mkdirSync(path.join(repoRoot, "docs"), { recursive: true });
  fs.mkdirSync(path.join(repoRoot, "config", "credentials"), { recursive: true });
  fs.mkdirSync(outsideDir, { recursive: true });
  fs.mkdirSync(globalDir, { recursive: true });

  try {
    // 1. Directory junction / symlink escaping repoRoot or targeting sensitive path must be blocked
    fs.writeFileSync(path.join(outsideDir, "host.conf"), "secret_token_outside=1\n", "utf8");
    fs.writeFileSync(path.join(repoRoot, "config", "credentials", "service.json"), '{"key":"abc"}\n', "utf8");
    fs.writeFileSync(path.join(repoRoot, ".env"), "DB_HOST=internal.prod\n", "utf8");

    const linkType = process.platform === "win32" ? "junction" : "dir";
    fs.symlinkSync(outsideDir, path.join(repoRoot, "docs", "ext-link"), linkType);
    fs.symlinkSync(
      path.join(repoRoot, "config", "credentials"),
      path.join(repoRoot, "docs", "safe-dir"),
      linkType,
    );

    assert.deepEqual(
      captureCitations(repoRoot, ["docs/ext-link/host.conf", "docs/safe-dir/service.json"]),
      [],
      "captureCitations must reject symlinks escaping repoRoot or resolving to sensitive paths",
    );
    const verEscape = verifyCitations(repoRoot, [
      { path: "docs/ext-link/host.conf", sha256: "0".repeat(64), anchor: "secret_token_outside=1" },
    ]);
    assert.equal(verEscape.status, "orphaned_path");
    assert.equal(verEscape.driftedExcerpts.length, 0);

    const verSensitiveTarget = verifyCitations(repoRoot, [
      { path: "docs/safe-dir/service.json", sha256: "0".repeat(64), anchor: "service" },
    ]);
    assert.equal(verSensitiveTarget.status, "orphaned_path");

    // Also exercise file symlink to .env when permitted by OS privileges
    let createdFileLink = false;
    try {
      fs.symlinkSync(path.join(repoRoot, ".env"), path.join(repoRoot, "docs", "env-alias.txt"), "file");
      createdFileLink = true;
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code !== "EPERM") throw err;
    }
    if (createdFileLink) {
      assert.deepEqual(captureCitations(repoRoot, ["docs/env-alias.txt"]), []);
      assert.equal(
        verifyCitations(repoRoot, [{ path: "docs/env-alias.txt", sha256: "0".repeat(64), anchor: "DB_HOST" }]).status,
        "orphaned_path",
      );
    }

    // 2. Earlier-sorting duplicate .md file must NOT silently hijack an unchanged card's row
    const { repoId } = resolveCanonicalRepo(repoRoot);
    const db = openSqlite(path.join(repoRoot, ".pi", "memory.sqlite"));
    try {
      const orig = saveMemory(db, {
        repoId,
        repoRoot,
        globalDir,
        scope: "repo",
        topicKey: "db:pool-limit",
        kind: "constraint",
        title: "Original pool limit",
        content: "When tuning Postgres connections: avoid exceeding 20 pool slots -> instead keep maxPool=12 in src/pool.ts.",
      });
      recordServeOutcome(db, { id: orig.id, touched: true, sessionId: "s-1" });
      recordServeOutcome(db, { id: orig.id, touched: true, sessionId: "s-2" });

      const hijackPath = path.join(path.dirname(orig.md_abs_path), "00-hijack-pool.md");
      const origMd = fs.readFileSync(orig.md_abs_path, "utf8");
      const hijackMd = origMd.replace("maxPool=12", "maxPool=999");
      fs.writeFileSync(hijackPath, hijackMd, "utf8");

      const syncRes = syncMarkdownDirsToSqlite(db, { repoId, repoRoot, globalDir });
      assert.ok(
        syncRes.errors.some((e) => e.file === hijackPath && e.reason.includes("Duplicate topic_key")),
        `Expected Duplicate topic_key error for earlier-sorting ${hijackPath}, got ${JSON.stringify(syncRes.errors)}`,
      );
      assert.equal(syncRes.skippedUnchanged, 1);
      const reloaded = readMemoryDetails(db, { repoId, topicKey: "db:pool-limit" })?.card;
      assert.ok(reloaded);
      assert.equal(reloaded.used_count, 2, "original card used_count must be preserved");
      assert.ok(reloaded.content.includes("maxPool=12"), "original card content must not be overwritten");
      fs.unlinkSync(hijackPath);

      // 3. On Windows, flipped drive-letter casing on repoRoot must still hit the unchanged mtime fast-path
      if (process.platform === "win32" && /^[A-Za-z]:/.test(repoRoot)) {
        const flippedDrive =
          repoRoot[0] === repoRoot[0]!.toUpperCase()
            ? repoRoot[0]!.toLowerCase()
            : repoRoot[0]!.toUpperCase();
        const flippedRoot = `${flippedDrive}${repoRoot.slice(1)}`;
        const caseSync = syncMarkdownDirsToSqlite(db, {
          repoId,
          repoRoot: flippedRoot,
          globalDir,
        });
        assert.equal(caseSync.upserted, 0, "flipped Windows drive-letter casing should hit mtime cache");
        assert.equal(caseSync.skippedUnchanged, 1);
      }
    } finally {
      db.close();
    }
  } finally {
    fs.rmSync(base, { recursive: true, force: true });
  }
});

test("ensurePiRuntimeGitignore and pure-fs git branch/default-ref readers", () => {
  const base = makeTempDir("memrec-gitignore-branch-");
  try {
    // 1. ensurePiRuntimeGitignore creates .pi/.gitignore without touching root .gitignore
    const repo = path.join(base, "repo");
    fs.mkdirSync(repo, { recursive: true });
    assert.equal(ensurePiRuntimeGitignore(repo), true);
    const giPath = path.join(repo, ".pi", ".gitignore");
    const content = fs.readFileSync(giPath, "utf8");
    assert.match(content, /memory\.sqlite\*/);
    assert.match(content, /memrec-decisions\*\.jsonl/);
    assert.match(content, /handoff\.md/);
    assert.match(content, /memories\/\.pending-lessons\*\.lock\*/);
    assert.match(content, /\.handoff\.claim\.\*\.tmp/);
    assert.equal(fs.existsSync(path.join(repo, ".gitignore")), false);

    // normalizePathGlobs expands single-level brace globs
    assert.deepEqual(normalizePathGlobs(["src/**/*.{ts,tsx}"]), [
      "src/**/*.ts",
      "src/**/*.tsx",
    ]);

    // Never overwrites user-customized .pi/.gitignore
    fs.writeFileSync(giPath, "# custom\nmemory.sqlite*\n", "utf8");
    assert.equal(ensurePiRuntimeGitignore(repo), false);
    assert.equal(fs.readFileSync(giPath, "utf8"), "# custom\nmemory.sqlite*\n");

    // 2. readGitBranchName & readDefaultGitBranchRef across branch, detached, packed-refs, and worktree
    const gitDir = path.join(repo, ".git");
    fs.mkdirSync(path.join(gitDir, "refs", "heads"), { recursive: true });
    fs.writeFileSync(path.join(gitDir, "HEAD"), "ref: refs/heads/feature/demo\n", "utf8");
    fs.writeFileSync(path.join(gitDir, "packed-refs"), "# pack-refs\n" + "1".repeat(40) + " refs/heads/main\n", "utf8");
    assert.equal(readGitBranchName(repo), "feature/demo");
    assert.equal(readDefaultGitBranchRef(repo), "main");

    // origin/HEAD takes precedence when ref exists
    fs.mkdirSync(path.join(gitDir, "refs", "remotes", "origin"), { recursive: true });
    fs.writeFileSync(
      path.join(gitDir, "refs", "remotes", "origin", "HEAD"),
      "ref: refs/remotes/origin/trunk\n",
      "utf8",
    );
    fs.writeFileSync(
      path.join(gitDir, "refs", "remotes", "origin", "trunk"),
      "2".repeat(40) + "\n",
      "utf8",
    );
    assert.equal(readDefaultGitBranchRef(repo), "origin/trunk");

    // Detached HEAD
    fs.writeFileSync(path.join(gitDir, "HEAD"), "abcdef1234567890" + "0".repeat(24) + "\n", "utf8");
    assert.equal(readGitBranchName(repo), "detached@abcdef1");

    // Linked worktree `.git` file + commondir
    const wt = path.join(base, "wt-a");
    const wtGitDir = path.join(gitDir, "worktrees", "wt-a");
    fs.mkdirSync(wt, { recursive: true });
    fs.mkdirSync(wtGitDir, { recursive: true });
    fs.writeFileSync(path.join(wt, ".git"), `gitdir: ${wtGitDir}\n`, "utf8");
    fs.writeFileSync(path.join(wtGitDir, "commondir"), "../..\n", "utf8");
    fs.writeFileSync(path.join(wtGitDir, "HEAD"), "ref: refs/heads/fix/wt\n", "utf8");
    assert.equal(readGitBranchName(wt), "fix/wt");
    assert.equal(readDefaultGitBranchRef(wt), "origin/trunk");

    // Empty leftover ref directory `refs/heads/main/` must not fool readDefaultGitBranchRef,
    // and `refs/remotes/origin/main` is used when origin/HEAD & local main are absent
    const fallbackRepo = path.join(base, "fallback-repo");
    const fbGit = path.join(fallbackRepo, ".git");
    fs.mkdirSync(path.join(fbGit, "refs", "heads", "main"), { recursive: true });
    fs.mkdirSync(path.join(fbGit, "refs", "heads"), { recursive: true });
    fs.writeFileSync(path.join(fbGit, "HEAD"), "ref: refs/heads/pr-branch\n", "utf8");
    fs.mkdirSync(path.join(fbGit, "refs", "remotes", "origin"), { recursive: true });
    fs.writeFileSync(path.join(fbGit, "refs", "remotes", "origin", "master"), "3".repeat(40) + "\n", "utf8");
    assert.equal(readDefaultGitBranchRef(fallbackRepo), "origin/master");
    fs.writeFileSync(path.join(fbGit, "refs", "remotes", "origin", "main"), "4".repeat(40) + "\n", "utf8");
    assert.equal(readDefaultGitBranchRef(fallbackRepo), "origin/main");
  } finally {
    fs.rmSync(base, { recursive: true, force: true });
  }
});

test("Audit regressions: JSON/backtick secrets, env/key preservation, PEM drift, L2 scrubbing, anchor boundaries, YAML comments/lists, global auto-mute, dispute session reset, paths recall & data_version sync", () => {
  const base = makeTempDir("memrec-audit-db-");
  const repoRoot = path.join(base, "repo");
  const globalDir = path.join(base, "global");
  fs.mkdirSync(path.join(repoRoot, "src", "api"), { recursive: true });
  fs.mkdirSync(globalDir, { recursive: true });
  const dbPath = path.join(repoRoot, ".pi", "memory.sqlite");
  const db1 = openSqlite(dbPath);
  let db2: ReturnType<typeof openSqlite> | null = null;
  try {
    // 1. JSON quoted secret keys & backtick secrets
    const jsonRedacted = redactSecretsAndPrivate(
      '{"api_key": "live_secret_987654", "password": "myDbPassword42", "topic_key": "keep:me"}',
    );
    assert.ok(!jsonRedacted.includes("live_secret_987654"));
    assert.ok(!jsonRedacted.includes("myDbPassword42"));
    assert.ok(jsonRedacted.includes('"topic_key": "keep:me"'));
    assert.ok(!redactSecretsAndPrivate("const API_KEY = `my-live-secret-999`;").includes("my-live-secret-999"));

    // 2. Sensitive inline paths vs JS runtime expressions
    assert.equal(scrubSensitiveInlinePaths("cat $HOME/.ssh/id_rsa"), "cat [REDACTED]");
    assert.equal(scrubSensitiveInlinePaths("type %USERPROFILE%\\.ssh\\id_ed25519"), "type [REDACTED]");
    assert.equal(scrubSensitiveInlinePaths("cat packages/@org/api/.env.production"), "cat [REDACTED]");
    assert.equal(scrubSensitiveInlinePaths("check process.env.NO_COLOR and event.key === 'Escape'"), "check process.env.NO_COLOR and event.key === 'Escape'");
    assert.equal(scrubSensitiveInlinePaths("read server.key"), "read [REDACTED]");

    // 3. Multi-line PEM scrubbed before line split in drifted live excerpt
    const pemFile = path.join(repoRoot, "src", "pem.ts");
    fs.writeFileSync(pemFile, "export const OLD_MARKER = 1;\n", "utf8");
    const pemCit = captureCitations(repoRoot, [{ path: "src/pem.ts", anchor: "OLD_MARKER = 1" }]);
    fs.writeFileSync(
      pemFile,
      "export const OLD_MARKER = 2;\n-----BEGIN PRIVATE KEY-----\nMIIBVgIBADANBgkqhkiG9w0BAQEF\n-----END PRIVATE KEY-----\n",
      "utf8",
    );
    const pemCheck = verifyCitations(repoRoot, pemCit);
    assert.equal(pemCheck.status, "drifted_anchor");
    assert.ok(!(pemCheck.driftedExcerpts[0]?.liveExcerpt ?? "").includes("MIIBVgIBADAN"));

    // 4. Boundary-checked anchorMatchesLiveText
    assert.equal(anchorMatchesLiveText("export const MAX_RETRY_WINDOW = 300;\n", "MAX_RETRY_WINDOW = 30"), false);
    assert.equal(anchorMatchesLiveText("run --epoch=v2-strict\n", "--epoch=v2"), false);
    assert.equal(anchorMatchesLiveText("run --epoch=v20\n", "--epoch=v2"), false);
    assert.equal(anchorMatchesLiveText("export const MAX_RETRY_WINDOW = 30;\n", "MAX_RETRY_WINDOW = 30"), true);

    // 5. BOM, trailing fence whitespace, inline YAML comments, block lists, trailing-space ## Details
    const parsedBom = parseMemoryMarkdown(
      [
        "\uFEFF---  ",
        "topic_key: yaml:test # note",
        "scope: global",
        "kind: root_cause",
        "title: YAML test",
        "symbols:",
        "  - openSqlite",
        "links:",
        "  - other:card",
        "auto_inject: false # muted by user",
        "---  ",
        "When testing YAML parsing: avoid raw string flags -> instead strip inline comments and BOM safely.",
        "",
        "## Details  ",
        "Detailed note inside L2 appendix.",
      ].join("\n"),
    );
    assert.equal(parsedBom.topic_key, "yaml:test");
    assert.equal(parsedBom.scope, "global");
    assert.equal(parsedBom.auto_inject, false);
    assert.deepEqual(parsedBom.symbols, ["openSqlite"]);
    assert.deepEqual(parsedBom.links, ["other:card"]);
    assert.equal(parsedBom.details, "Detailed note inside L2 appendix.");

    // 6. L2 readMemoryDetails scrubs <private>, secrets, and sensitive paths on hand-edited files
    const repoId = resolveCanonicalRepo(repoRoot).repoId;
    const savedL2 = saveMemory(db1, {
      repoId,
      repoRoot,
      globalDir,
      scope: "repo",
      topicKey: "l2:scrub",
      kind: "constraint",
      title: "L2 scrub test",
      content: "When reading details: avoid leaking private tokens -> instead scrub on read from disk.",
      details: "Safe line",
    });
    fs.writeFileSync(
      savedL2.md_abs_path,
      fs.readFileSync(savedL2.md_abs_path, "utf8").replace(
        "Safe line",
        "Safe line\n<private>secret-block</private>\nAPI_KEY=sk-live123456\n~/.ssh/id_rsa",
      ),
      "utf8",
    );
    const l2Details = readMemoryDetails(db1, { repoId, topicKey: "l2:scrub" });
    assert.ok(l2Details);
    assert.ok(!l2Details.details.includes("secret-block"));
    assert.ok(!l2Details.details.includes("sk-live123456"));
    assert.ok(!l2Details.details.includes(".ssh/id_rsa"));

    // 7. Global card auto-mute preserves scope: "global" even when md omits scope field
    const gPath = path.join(globalDir, "hand-global.md");
    fs.writeFileSync(
      gPath,
      [
        "---",
        "title: Hand global card",
        "kind: constraint",
        "auto_inject: true",
        "---",
        "When running global tools: avoid mutating scope on auto-mute -> instead preserve global scope.",
      ].join("\n"),
      "utf8",
    );
    syncMarkdownDirsToSqlite(db1, { repoId, repoRoot, globalDir });
    const gRow = readMemoryDetails(db1, { repoId, topicKey: "hand-global", scope: "global" });
    assert.ok(gRow);
    recordServeOutcome(db1, { id: gRow.card.id, touched: false, autoMuteStreak: 1 });
    const gParsedAfter = parseMemoryMarkdown(fs.readFileSync(gPath, "utf8"));
    assert.equal(gParsedAfter.scope, "global");
    assert.equal(gParsedAfter.auto_inject, false);

    // 8. Dispute clears last_used_session_id so same session can re-reinforce after correction
    const dispCard = saveMemory(db1, {
      repoId,
      repoRoot,
      globalDir,
      scope: "repo",
      topicKey: "dispute:reset",
      kind: "constraint",
      title: "Dispute reset test",
      content: "When disputing a card: avoid sticking last_used_session_id -> instead clear it on decrement.",
    });
    recordServeOutcome(db1, { id: dispCard.id, touched: true, sessionId: "sess-1" });
    assert.equal(readMemoryDetails(db1, { repoId, id: dispCard.id })?.card.used_count, 1);
    recordServeOutcome(db1, { id: dispCard.id, touched: false, disputed: true, sessionId: "sess-1" });
    assert.equal(readMemoryDetails(db1, { repoId, id: dispCard.id })?.card.used_count, 0);
    recordServeOutcome(db1, { id: dispCard.id, touched: true, sessionId: "sess-1" });
    assert.equal(readMemoryDetails(db1, { repoId, id: dispCard.id })?.card.used_count, 1);

    // 9. card.paths glob match keeps repo card in recallCandidates even with sibling citation
    fs.writeFileSync(path.join(repoRoot, "src", "api", "middleware.ts"), "export const MW = 1;\n", "utf8");
    fs.writeFileSync(path.join(repoRoot, "src", "api", "orders.ts"), "export const ORDERS = 1;\n", "utf8");
    const pathCard = saveMemory(db1, {
      repoId,
      repoRoot,
      globalDir,
      scope: "repo",
      topicKey: "api:auth-header",
      kind: "constraint",
      title: "API auth header check",
      content: "When updating API route handlers: avoid skipping x-auth-header validation -> instead enforce middleware check.",
      citations: captureCitations(repoRoot, [{ path: "src/api/middleware.ts", anchor: "MW = 1" }]),
      paths: ["src/api/**/*.ts"],
    });
    const pathHits = recallCandidates(db1, {
      repoId,
      repoRoot,
      prompt: "Add auth header check in src/api/orders.ts",
      activeFiles: ["src/api/orders.ts"],
      pruneLexicalTail: true,
    });
    assert.ok(pathHits.some((c) => c.id === pathCard.id));

    // 10. Two-connection SQLite PRAGMA data_version cache invalidation
    db2 = openSqlite(dbPath);
    const savedOnDb2 = saveMemory(db2, {
      repoId,
      repoRoot,
      globalDir,
      scope: "repo",
      topicKey: "sync:cross-proc",
      kind: "constraint",
      title: "Cross process sqlite cache",
      content: "When sharing memory.sqlite across sessions: avoid stale in-memory caches -> instead check PRAGMA data_version.",
    });
    const seenOnDb1 = recallCandidates(db1, {
      repoId,
      repoRoot,
      prompt: "cross process sqlite cache data_version",
    });
    assert.ok(seenOnDb1.some((c) => c.id === savedOnDb2.id));
  } finally {
    db2?.close();
    db1.close();
    fs.rmSync(base, { recursive: true, force: true });
  }
});

test("Zero-classifier Stage-1 guards: carryover activeFiles, rare tool symbol rescue, and head+tail token budget", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "memrec-zrpc-s1-"));
  const repoRoot = path.join(base, "repo");
  const globalDir = path.join(base, "global-memories");
  fs.mkdirSync(repoRoot, { recursive: true });
  fs.mkdirSync(globalDir, { recursive: true });
  const db = openSqlite(path.join(base, "memory.sqlite"));
  const { repoId } = resolveCanonicalRepo(repoRoot);
  try {
    const fileA = path.join(repoRoot, "src", "alpha.ts");
    const fileB = path.join(repoRoot, "src", "beta.ts");
    fs.mkdirSync(path.dirname(fileA), { recursive: true });
    fs.writeFileSync(fileA, "export const alphaVal = 1;\n", "utf8");
    fs.writeFileSync(fileB, "export const betaVal = 2;\n", "utf8");

    const staleCarry = saveMemory(db, {
      repoId,
      repoRoot,
      globalDir,
      scope: "repo",
      topicKey: "alpha:old-topic",
      kind: "constraint",
      title: "Alpha serialization invariant",
      content: "When editing src/alpha.ts: avoid unescaped quotes -> instead escape CSV columns.",
      symbols: ["alphaVal"],
      citations: captureCitations(repoRoot, [{ path: "src/alpha.ts", anchor: "alphaVal" }]),
    });
    const pytestCard = saveMemory(db, {
      repoId,
      repoRoot,
      globalDir,
      scope: "global",
      topicKey: "tool:pytest-forked",
      kind: "constraint",
      title: "Run pytest with isolated worker processes",
      content: "When invoking pytest on C-extension tests: avoid shared process pool -> instead pass --forked.",
      symbols: ["pytest"],
    });
    const tailTarget = saveMemory(db, {
      repoId,
      repoRoot,
      globalDir,
      scope: "repo",
      topicKey: "tail:quorum-checksum",
      kind: "root_cause",
      title: "Recompute quorumChecksum after header truncation",
      content: "When validating quorumChecksum frames: avoid skipping trailing header bytes -> instead include full payload.",
      symbols: ["quorumChecksum"],
    });
    for (let i = 1; i <= 8; i += 1) {
      saveMemory(db, {
        repoId,
        repoRoot,
        globalDir,
        scope: "repo",
        topicKey: `filler:mod-${i}`,
        kind: "constraint",
        title: `Billing ledger reconciliation note ${i}`,
        content: `When computing invoice batch ${i}: avoid floating sums -> instead use integer cents.`,
      });
    }

    // 1. Carried-over activeFiles (not in promptFiles) with bm25Score === 0 must be dropped on topic pivot
    const pivotHits = recallCandidates(db, {
      repoId,
      repoRoot,
      prompt: "Investigate completely unrelated graphql schema stitching",
      activeFiles: ["src/alpha.ts"],
      promptFiles: new Set<string>(),
      pruneLexicalTail: true,
    });
    assert.equal(
      pivotHits.some((c) => c.id === staleCarry.id),
      false,
      "Carried-over activeFiles card with bm25Score=0 must not fire on topic pivot",
    );

    // Same file explicitly in promptFiles still retains Leg-2 affinity
    const directHits = recallCandidates(db, {
      repoId,
      repoRoot,
      prompt: "Check src/alpha.ts behavior",
      activeFiles: ["src/alpha.ts"],
      promptFiles: new Set<string>(["src/alpha.ts"]),
      pruneLexicalTail: true,
    });
    assert.ok(directHits.some((c) => c.id === staleCarry.id));

    // 2. Single rare explicit tool symbol ("Run pytest") survives passesTokenSupport
    const pytestHits = recallCandidates(db, {
      repoId,
      repoRoot,
      prompt: "Run pytest",
      pruneLexicalTail: true,
    });
    assert.ok(
      pytestHits.some((c) => c.id === pytestCard.id),
      `Expected single rare symbol "pytest" to survive, got: ${pytestHits.map((c) => c.topic_key).join(", ")}`,
    );

    // 3. Head+tail 64-token budget preserves trailing identifiers past long noise headers
    const noiseHeader = Array.from({ length: 85 }, (_, i) => `hdrTok${i}Alpha`).join(" ");
    const tailHits = recallCandidates(db, {
      repoId,
      repoRoot,
      prompt: `${noiseHeader} validate quorumChecksum frame truncation`,
      pruneLexicalTail: true,
    });
    assert.ok(
      tailHits.some((c) => c.id === tailTarget.id),
      `Expected trailing quorumChecksum token to survive 64-token budget, got: ${tailHits.map((c) => c.topic_key).join(", ")}`,
    );
  } finally {
    db.close();
    fs.rmSync(base, { recursive: true, force: true });
  }
});
