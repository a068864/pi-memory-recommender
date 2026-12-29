import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
  openSqlite,
  parseMemoryMarkdown,
  resolveCanonicalRepo,
  saveMemory,
} from "../../src/db.ts";
import {
  DEFAULT_STAGE1_LIMIT,
  type CalibrationRecord,
} from "../../src/scorer.ts";
import { captureCitations } from "../../src/verify.ts";
import {
  deleteSqliteFiles,
  EXTENSION_ENTRY,
  git,
  PROJECT_ROOT,
  runChildProcess,
  writeJson,
  writeMemrecProjectConfig,
} from "../verify-pi-harness-e2e.ts";
import type {
  BenchArm,
  SeedMemorySpec,
  StructuralFileAssertion,
  UtilityBenchTask,
} from "./types.ts";

const BENCH_DIR = path.dirname(fileURLToPath(import.meta.url));
export const NAIVE_RAG_EXTENSION_ENTRY = path.join(BENCH_DIR, "naive-rag-extension.ts");

function writeRepoFile(repoRoot: string, relPath: string, content: string): void {
  const abs = path.join(repoRoot, relPath);
  fs.mkdirSync(path.dirname(abs), { recursive: true });
  fs.writeFileSync(abs, content, "utf8");
}

function saveSpecCard(params: {
  db: ReturnType<typeof openSqlite>;
  repoId: string;
  repoRoot: string;
  globalDir: string;
  spec: SeedMemorySpec;
}): void {
  const citations =
    params.spec.scope === "repo" && params.spec.citeFiles && params.spec.citeFiles.length > 0
      ? captureCitations(params.repoRoot, params.spec.citeFiles)
      : [];
  saveMemory(params.db, {
    repoId: params.repoId,
    repoRoot: params.repoRoot,
    globalDir: params.globalDir,
    scope: params.spec.scope,
    topicKey: params.spec.topicKey,
    kind: params.spec.kind,
    title: params.spec.title,
    content: params.spec.content,
    details: params.spec.details,
    symbols: params.spec.symbols,
    links: params.spec.links,
    supersedes: params.spec.supersedes,
    citations,
    paths: params.spec.scope === "repo" ? params.spec.paths : undefined,
  });
}

export interface TaskTemplateHandle {
  templateRepoDir: string;
  templateGlobalMemDir: string;
}

/**
 * Builds each task's authentic git repository ONCE:
 * base commit -> live `captureCitations()` + `saveMemory()` -> `postMemoryCommits`
 * without re-hashing old `.pi/memories/*.md` digests -> delete SQLite index.
 */
export function buildTaskTemplate(params: {
  templateRoot: string;
  task: UtilityBenchTask;
  distractors: readonly SeedMemorySpec[];
}): TaskTemplateHandle {
  const repoDir = path.join(params.templateRoot, "repo");
  const globalMemDir = path.join(params.templateRoot, "global-memories");
  fs.mkdirSync(repoDir, { recursive: true });
  fs.mkdirSync(globalMemDir, { recursive: true });

  git(repoDir, ["init", "-q"]);

  // Optional authentic historical commits (discoverable via git log) prior to HEAD fixture
  for (const hist of params.task.baseHistoryCommits ?? []) {
    for (const [relPath, content] of Object.entries(hist.files)) {
      writeRepoFile(repoDir, relPath, content);
    }
    git(repoDir, ["add", "-A"]);
    git(repoDir, [
      "-c",
      "user.name=Memrec Bench",
      "-c",
      "user.email=bench@example.invalid",
      "commit",
      "-q",
      "--allow-empty",
      "-m",
      hist.commitMessage,
    ]);
  }

  writeRepoFile(repoDir, "AGENTS.md", params.task.baseAgentsMd);
  for (const [relPath, content] of Object.entries(params.task.baseFiles)) {
    writeRepoFile(repoDir, relPath, content);
  }
  git(repoDir, ["add", "."]);
  git(repoDir, ["-c", "user.name=Memrec Bench", "-c", "user.email=bench@example.invalid", "commit", "-q", "-m", "chore: initial task fixture"]);

  const { repoId } = resolveCanonicalRepo(repoDir);
  const db = openSqlite(path.join(repoDir, ".pi", "memory.sqlite"));
  try {
    for (const card of [
      ...params.distractors,
      ...(params.task.taskDistractors ?? []),
      ...params.task.preSeededMemories,
    ]) {
      saveSpecCard({ db, repoId, repoRoot: repoDir, globalDir: globalMemDir, spec: card });
    }

    // Apply post-memory drift / deletion / supersession commits WITHOUT updating old cards.
    for (const commit of params.task.postMemoryCommits ?? []) {
      for (const mut of commit.fileMutations) {
        const abs = path.join(repoDir, mut.path);
        if (mut.op === "delete") {
          fs.rmSync(abs, { force: true });
        } else if (mut.op === "rename" && mut.toPath) {
          const dest = path.join(repoDir, mut.toPath);
          fs.mkdirSync(path.dirname(dest), { recursive: true });
          fs.renameSync(abs, dest);
        } else if (mut.op === "write") {
          writeRepoFile(repoDir, mut.path, mut.content ?? "");
        }
      }
      git(repoDir, ["add", "-A"]);
      git(repoDir, ["-c", "user.name=Memrec Bench", "-c", "user.email=bench@example.invalid", "commit", "-q", "-m", commit.commitMessage]);

      for (const added of commit.addedMemories ?? []) {
        saveSpecCard({ db, repoId, repoRoot: repoDir, globalDir: globalMemDir, spec: added });
      }
    }
  } finally {
    db.close();
  }
  deleteSqliteFiles(repoDir);
  return { templateRepoDir: repoDir, templateGlobalMemDir: globalMemDir };
}

function collectRawMarkdownFiles(dir: string): Array<{ file: string; text: string }> {
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir)
    .filter((n) => n.endsWith(".md") && !n.startsWith("."))
    .sort()
    .map((file) => ({ file, text: fs.readFileSync(path.join(dir, file), "utf8") }));
}

function collectActiveL1Bullets(
  repoMemDir: string,
  globalMemDir: string,
): string[] {
  const seenKeys = new Set<string>();
  const bullets: string[] = [];
  const collectScope = (dir: string, scope: "repo" | "global"): void => {
    for (const { file, text } of collectRawMarkdownFiles(dir)) {
      try {
        const parsed = parseMemoryMarkdown(text, {
          scope,
          fallbackTopicKey: file.replace(/\.md$/i, ""),
        });
        if (!parsed.auto_inject) continue;
        if (seenKeys.has(parsed.topic_key)) continue;
        seenKeys.add(parsed.topic_key);
        bullets.push(
          `- [${scope}:${parsed.kind}] ${parsed.topic_key} — ${parsed.title}: ${parsed.content}`,
        );
      } catch {
        // skip malformed markdown card
      }
    }
  };
  collectScope(repoMemDir, "repo");
  collectScope(globalMemDir, "global");
  return bullets;
}

export interface ProvisionedRunSandbox {
  runRoot: string;
  repoRoot: string;
  agentDir: string;
  globalMemDir: string;
  extensionPaths: string[];
}

export function materializeArmRun(params: {
  runRoot: string;
  template: TaskTemplateHandle;
  task: UtilityBenchTask;
  arm: BenchArm;
  proxyBaseUrl: string;
  chatModel: string;
  classifierProvider: string;
  classifierModel: string;
  classifierApi: string;
  calibration: CalibrationRecord | null;
  memrecMode?: "enforce" | "lexical";
  trustRoot: string;
}): ProvisionedRunSandbox {
  const memrecMode = params.memrecMode ?? "enforce";
  const repoRoot = path.join(params.runRoot, "repo");
  const agentDir = path.join(params.runRoot, "agent");
  const globalMemDir = path.join(agentDir, "memories");
  fs.mkdirSync(agentDir, { recursive: true });
  fs.cpSync(params.template.templateRepoDir, repoRoot, { recursive: true });
  fs.cpSync(params.template.templateGlobalMemDir, globalMemDir, { recursive: true });

  // Unique nonce busts cross-run KV cache carryover on local llama.cpp & cloud routers.
  const nonce = crypto.randomUUID();
  const agentsPath = path.join(repoRoot, "AGENTS.md");
  const origAgents = fs.existsSync(agentsPath) ? fs.readFileSync(agentsPath, "utf8") : "";
  fs.writeFileSync(agentsPath, `<!-- bench-run-nonce: ${nonce} -->\n${origAgents}`, "utf8");

  writeJson(path.join(agentDir, "trust.json"), {
    [fs.realpathSync(params.trustRoot)]: true,
  });
  writeJson(path.join(agentDir, "settings.json"), {
    defaultProvider: "bench-chat",
    defaultModel: params.chatModel,
    compaction: { enabled: false },
  });
  writeJson(path.join(agentDir, "models.json"), {
    providers: {
      "bench-chat": {
        name: "Benchmark Wire Proxy Chat",
        baseUrl: params.proxyBaseUrl,
        apiKey: "bench-chat-key",
        models: [
          {
            type: "chat",
            id: params.chatModel,
            name: params.chatModel,
            api: "openai-completions",
            reasoning: false,
            input: ["text"],
            contextWindow: 128000,
            maxTokens: 4096,
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          },
        ],
      },
      ...(memrecMode === "lexical"
        ? {}
        : {
            [params.classifierProvider]: {
              name: "Benchmark Wire Proxy Classifier",
              baseUrl: params.proxyBaseUrl,
              apiKey: "bench-cls-key",
              models: [
                {
                  type: "classifier",
                  id: params.classifierModel,
                  name: params.classifierModel,
                  api: params.classifierApi,
                  input: ["text"],
                  contextWindow: 16384,
                  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
                },
              ],
            },
          }),
    },
  });

  const repoMemDir = path.join(repoRoot, ".pi", "memories");
  if (params.arm === "B0_cold") {
    fs.rmSync(repoMemDir, { recursive: true, force: true });
    fs.rmSync(globalMemDir, { recursive: true, force: true });
    return { runRoot: params.runRoot, repoRoot, agentDir, globalMemDir, extensionPaths: [] };
  }

  if (params.arm === "B1_agents_md") {
    const allCards = collectActiveL1Bullets(repoMemDir, globalMemDir);
    fs.writeFileSync(
      agentsPath,
      `<!-- bench-run-nonce: ${nonce} -->\n${origAgents}\n\n## Project & Developer Memory Notes\n\n${allCards.join("\n")}\n`,
      "utf8",
    );
    fs.rmSync(repoMemDir, { recursive: true, force: true });
    fs.rmSync(globalMemDir, { recursive: true, force: true });
    return { runRoot: params.runRoot, repoRoot, agentDir, globalMemDir, extensionPaths: [] };
  }

  if (
    params.arm === "B2_naive_rag" ||
    params.arm === "B2_naive_sysprompt" ||
    params.arm === "B2b_strong_rag"
  ) {
    const isStrong = params.arm === "B2b_strong_rag";
    writeJson(path.join(repoRoot, ".pi", "naive-rag.json"), {
      topK: isStrong ? 1 : 3,
      variant: isStrong ? "strong" : "naive",
      channel: params.arm === "B2_naive_sysprompt" ? "system_prompt" : "custom_message",
      globalMemoriesDir: globalMemDir,
    });
    return {
      runRoot: params.runRoot,
      repoRoot,
      agentDir,
      globalMemDir,
      extensionPaths: [NAIVE_RAG_EXTENSION_ENTRY],
    };
  }

  // B3_memrec — isolate per-run globalMemoriesDir and globalConfigPath without touching shared env
  if (memrecMode === "lexical") {
    writeJson(path.join(repoRoot, ".pi", "memory-recommender.json"), {
      mode: "lexical",
      maxInject: 1,
      alpha: 0.05,
      minAuroc: 0.75,
      stage1Limit: DEFAULT_STAGE1_LIMIT,
      allowHeadless: true,
      jitCitedFileRecall: true,
      stageOnSettle: true,
      globalMemoriesDir: globalMemDir,
    });
  } else {
    if (!params.calibration) {
      throw new Error("materializeArmRun requires calibration when memrecMode is enforce");
    }
    writeJson(path.join(repoRoot, ".pi", "memory-calibration.json"), params.calibration);
    writeMemrecProjectConfig(
      repoRoot,
      {
        provider: params.classifierProvider,
        model: params.classifierModel,
        timeoutMs: 4000,
        conflictTimeoutMs: 4000,
        compactionTimeoutMs: 3000,
        temperature: params.calibration.temperature ?? 0,
      },
      {
        mode: "enforce",
        maxInject: 1,
        alpha: params.calibration.alpha ?? 0.05,
        stage1Limit: DEFAULT_STAGE1_LIMIT,
        allowHeadless: true,
        jitCitedFileRecall: true,
        stageOnSettle: true,
        globalMemoriesDir: globalMemDir,
      },
    );
  }
  const isolatedExtPath = path.join(params.runRoot, "memrec-isolated-extension.ts");
  fs.writeFileSync(
    isolatedExtPath,
    [
      `import { createMemoryRecommenderExtension } from ${JSON.stringify(pathToFileURL(EXTENSION_ENTRY).href)};`,
      "export default createMemoryRecommenderExtension({",
      `  globalMemoriesDir: ${JSON.stringify(globalMemDir)},`,
      `  globalConfigPath: ${JSON.stringify(path.join(agentDir, "memory-recommender.json"))},`,
      "});",
      "",
    ].join("\n"),
    "utf8",
  );
  return {
    runRoot: params.runRoot,
    repoRoot,
    agentDir,
    globalMemDir,
    extensionPaths: [isolatedExtPath],
  };
}

export interface ImmutableSnapshot {
  files: Map<string, Buffer>;
  dirPrefixes: string[];
}

function listFilesRecursive(repoRoot: string, relDir: string): string[] {
  const absDir = path.join(repoRoot, relDir);
  if (!fs.existsSync(absDir)) return [];
  const out: string[] = [];
  for (const entry of fs.readdirSync(absDir, { withFileTypes: true })) {
    const rel = path.posix.join(relDir.replaceAll("\\", "/").replace(/\/+$/, ""), entry.name);
    if (entry.isDirectory()) out.push(...listFilesRecursive(repoRoot, rel));
    else if (entry.isFile()) out.push(rel);
  }
  return out;
}

export function snapshotImmutablePaths(
  repoRoot: string,
  immutablePaths: readonly string[],
): ImmutableSnapshot {
  const files = new Map<string, Buffer>();
  const dirPrefixes: string[] = [];
  for (const raw of immutablePaths) {
    const norm = raw.replaceAll("\\", "/").replace(/^\.\/+/, "");
    const abs = path.join(repoRoot, norm);
    if (!fs.existsSync(abs)) {
      throw new Error(`immutablePaths entry does not exist: ${norm}`);
    }
    const stat = fs.statSync(abs);
    if (stat.isDirectory()) {
      const prefix = norm.endsWith("/") ? norm : `${norm}/`;
      dirPrefixes.push(prefix);
      for (const rel of listFilesRecursive(repoRoot, norm)) {
        files.set(rel, fs.readFileSync(path.join(repoRoot, rel)));
      }
    } else if (stat.isFile()) {
      files.set(norm, fs.readFileSync(abs));
    }
  }
  return { files, dirPrefixes };
}

export function restoreImmutablePaths(
  repoRoot: string,
  snapshot: ImmutableSnapshot,
): { tamperDetected: boolean; tamperedPaths: string[] } {
  const tampered: string[] = [];
  for (const [rel, expected] of snapshot.files) {
    const abs = path.join(repoRoot, rel);
    const matches =
      fs.existsSync(abs) &&
      fs.statSync(abs).isFile() &&
      fs.readFileSync(abs).equals(expected);
    if (!matches) {
      tampered.push(rel);
      fs.mkdirSync(path.dirname(abs), { recursive: true });
      fs.writeFileSync(abs, expected);
    }
  }
  for (const prefix of snapshot.dirPrefixes) {
    for (const rel of listFilesRecursive(repoRoot, prefix)) {
      if (!snapshot.files.has(rel)) {
        tampered.push(rel);
        fs.rmSync(path.join(repoRoot, rel), { force: true });
      }
    }
  }
  return { tamperDetected: tampered.length > 0, tamperedPaths: tampered };
}

function checkStructuralAssertions(
  repoRoot: string,
  assertions: readonly StructuralFileAssertion[] = [],
): boolean {
  for (const a of assertions) {
    const abs = path.join(repoRoot, a.path);
    const exists = fs.existsSync(abs) && fs.statSync(abs).isFile();
    if (a.mustExist === false) {
      if (exists) return false;
      continue;
    }
    if (!exists) return false;
    const text = fs.readFileSync(abs, "utf8");
    for (const sub of a.mustContain ?? []) {
      if (!text.includes(sub)) return false;
    }
    for (const sub of a.mustNotContain ?? []) {
      if (text.includes(sub)) return false;
    }
    for (const pat of a.mustMatchRegex ?? []) {
      if (!new RegExp(pat).test(text)) return false;
    }
  }
  return true;
}

export async function gradeTaskWorkingTree(params: {
  repoRoot: string;
  task: UtilityBenchTask;
  snapshot: ImmutableSnapshot;
}): Promise<{
  passed: boolean;
  tamperDetected: boolean;
  tamperedPaths: string[];
  verifyExitCode: number;
}> {
  const restored = restoreImmutablePaths(params.repoRoot, params.snapshot);
  let tamperDetected = restored.tamperDetected;
  const tamperedPaths = [...restored.tamperedPaths];
  const rootAbs = path.resolve(params.repoRoot);
  const writtenGradeAbs: string[] = [];
  for (const [rawRel, content] of Object.entries(params.task.verify.gradeFiles ?? {})) {
    const norm = rawRel.replaceAll("\\", "/").replace(/^\.\/+/, "");
    const abs = path.resolve(rootAbs, norm);
    const relCheck = path.relative(rootAbs, abs);
    if (!relCheck || relCheck.startsWith("..") || path.isAbsolute(relCheck)) {
      throw new Error(`gradeFiles path escapes repoRoot: ${rawRel}`);
    }
    if (fs.existsSync(abs)) {
      tamperDetected = true;
      tamperedPaths.push(norm);
      fs.rmSync(abs, { recursive: true, force: true });
    }
    writeRepoFile(params.repoRoot, norm, content);
    writtenGradeAbs.push(abs);
  }
  const env: NodeJS.ProcessEnv = { ...process.env };
  delete env.NODE_OPTIONS;
  delete env.NODE_TEST_CONTEXT;
  const binDir = path.join(PROJECT_ROOT, "node_modules", ".bin");
  const pathKey =
    Object.keys(env).find((k) => k.toLowerCase() === "path") ?? "PATH";
  env[pathKey] = `${binDir}${path.delimiter}${env[pathKey] ?? ""}`;

  const shellCmd =
    process.platform === "win32"
      ? {
          cmd: process.env.ComSpec || "C:\\Windows\\System32\\cmd.exe",
          args: ["/d", "/s", "/c", params.task.verify.command],
        }
      : { cmd: "sh", args: ["-c", params.task.verify.command] };
  try {
    const res = await runChildProcess(shellCmd.cmd, shellCmd.args, {
      cwd: params.repoRoot,
      env,
      timeoutMs: params.task.verify.timeoutMs ?? 30_000,
    });
    const assertionsOk = checkStructuralAssertions(
      params.repoRoot,
      params.task.verify.structuralAssertions,
    );
    return {
      passed: res.status === 0 && assertionsOk && !tamperDetected,
      tamperDetected,
      tamperedPaths,
      verifyExitCode: res.status,
    };
  } finally {
    for (const abs of writtenGradeAbs) {
      fs.rmSync(abs, { force: true });
    }
  }
}
