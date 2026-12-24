import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import test from "node:test";
import {
  buildSafeFtsOrQuery,
  isSensitiveFilePath,
  openSqlite,
  readMemoryDetails,
  recallCandidates,
  recordServeOutcome,
  redactSecretsAndPrivate,
  resolveCanonicalRepo,
  runAssociativePpr,
  saveMemory,
  syncMarkdownDirsToSqlite,
  tokenizeCodeAndText,
  validateMemoryContent,
} from "../src/db.ts";
import { captureCitations, verifyCitations } from "../src/verify.ts";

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

    // Also verify rank 5+ Leg-2 exact prompt symbol match survives pruning
    saveMemory(db, {
      repoId,
      repoRoot: tmp,
      globalDir,
      scope: "repo",
      topicKey: "leg2:sym-match",
      kind: "constraint",
      title: "Exact symbol guard for allocator hook",
      content:
        "When registering custom heap callbacks: avoid mutating global hooks -> instead pass scoped arena callbacks.",
      symbols: ["allocator"],
    });
    const symPruned = recallCandidates(db, {
      repoId,
      repoRoot: tmp,
      prompt: "Fix ROCm WDDM allocator pipeline crash",
      activeFiles: ["src/alpha.ts"],
      limit: 12,
      pruneLexicalTail: true,
    });
    assert.ok(
      symPruned.some((c) => c.topic_key === "leg2:sym-match" && (c.fileScore ?? 0) > 0),
      "Leg-2 exact prompt symbol match must survive pruning",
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
        scope: card.scope ?? "repo",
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
  } finally {
    goldenDb.close();
    fs.rmSync(goldenTmp, { recursive: true, force: true });
  }
});
