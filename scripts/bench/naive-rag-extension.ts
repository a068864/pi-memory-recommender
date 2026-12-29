import fs from "node:fs";
import path from "node:path";
import type {
  BeforeAgentStartEvent,
  BeforeAgentStartEventResult,
  ContextWithSystemEvent,
  ExtensionAPI,
  ToolResultEvent,
  ToolResultEventResult,
} from "@earendil-works/pi-coding-agent";
import { openSqlite, parseMemoryMarkdown, type SqliteDatabase } from "../../src/db.ts";
import { extractTextFromContent } from "../../src/handoff-compaction.ts";
import { ASTUTE_RAG_AUTHORITY_LINE, ASTUTE_RAG_IGNORE_LINE } from "../../src/index.ts";
import { normalizePosixPath } from "../../src/verify.ts";
import type { B2InjectionChannel } from "./types.ts";

type RagBaselineVariant = "naive" | "strong";

const STRONG_RAG_STOPWORDS = new Set([
  "src",
  "test",
  "run",
  "node",
  "const",
  "export",
  "function",
  "return",
]);

interface NaiveRagConfig {
  topK: number;
  variant: RagBaselineVariant;
  channel: B2InjectionChannel;
  globalMemoriesDir?: string;
}

interface IndexedNaiveCard {
  topicKey: string;
  scope: string;
  kind: string;
  title: string;
  content: string;
  citedPaths: string[];
}

function readConfig(cwd: string): NaiveRagConfig {
  const p = path.join(cwd, ".pi", "naive-rag.json");
  try {
    const raw = JSON.parse(fs.readFileSync(p, "utf8")) as Partial<NaiveRagConfig>;
    const variant: RagBaselineVariant = raw.variant === "strong" ? "strong" : "naive";
    return {
      topK:
        typeof raw.topK === "number" && raw.topK > 0
          ? Math.floor(raw.topK)
          : variant === "strong"
            ? 1
            : 3,
      variant,
      channel: raw.channel === "system_prompt" ? "system_prompt" : "custom_message",
      globalMemoriesDir: typeof raw.globalMemoriesDir === "string" ? raw.globalMemoriesDir : undefined,
    };
  } catch {
    return { topK: 3, variant: "naive", channel: "custom_message" };
  }
}

function loadRawCards(
  dir: string,
  scope: "repo" | "global",
  variant: RagBaselineVariant,
): IndexedNaiveCard[] {
  if (!fs.existsSync(dir)) return [];
  const out: IndexedNaiveCard[] = [];
  for (const name of fs.readdirSync(dir).sort()) {
    if (!name.endsWith(".md") || name.startsWith(".")) continue;
    try {
      const raw = fs.readFileSync(path.join(dir, name), "utf8");
      const parsed = parseMemoryMarkdown(raw, {
        scope,
        fallbackTopicKey: name.replace(/\.md$/i, ""),
      });
      // Strong RAG honors auto_inject: false on disk; naive RAG intentionally ignores it.
      if (variant === "strong" && !parsed.auto_inject) continue;
      out.push({
        topicKey: parsed.topic_key,
        scope,
        kind: parsed.kind,
        title: parsed.title,
        content: parsed.content,
        citedPaths: (parsed.citations ?? []).map((c) => normalizePosixPath(c.path)),
      });
    } catch {
      // skip unreadable card
    }
  }
  return out;
}

function buildNaiveFtsQuery(raw: string, variant: RagBaselineVariant): string {
  const tokens = Array.from(
    new Set(
      (raw.toLowerCase().match(/[a-z0-9_]{3,}/g) ?? [])
        .filter(
          (t) =>
            !/^\d+(?:ms|s)?$/.test(t) &&
            (variant !== "strong" || !STRONG_RAG_STOPWORDS.has(t)),
        )
        .slice(0, 24),
    ),
  );
  return tokens.map((t) => `"${t}"`).join(" OR ");
}

function formatBlock(
  cards: readonly IndexedNaiveCard[],
  origin: string,
  variant: RagBaselineVariant,
): string {
  if (cards.length === 0) return "";
  const lines = [`<recalled_memories origin="${origin}">`];
  if (variant === "strong") {
    lines.push(ASTUTE_RAG_AUTHORITY_LINE);
    lines.push(ASTUTE_RAG_IGNORE_LINE);
  }
  for (const c of cards) {
    lines.push(`- [${c.scope}:${c.kind}] ${c.topicKey} — ${c.content}`);
  }
  lines.push("</recalled_memories>");
  return lines.join("\n");
}

function normalizeToolRelPath(cwd: string, rawPath: string): string {
  const trimmed = rawPath.trim();
  if (!trimmed) return "";
  const abs = path.isAbsolute(trimmed) ? trimmed : path.resolve(cwd, trimmed);
  const rel = path.relative(cwd, abs);
  if (rel && !rel.startsWith("..") && !path.isAbsolute(rel)) {
    return normalizePosixPath(rel);
  }
  return normalizePosixPath(trimmed);
}

function logDecision(cwd: string, payload: Record<string, unknown>): void {
  try {
    const logPath = path.join(cwd, ".pi", "naive-rag-decisions.jsonl");
    fs.mkdirSync(path.dirname(logPath), { recursive: true });
    fs.appendFileSync(logPath, `${JSON.stringify(payload)}\n`, "utf8");
  } catch {
    // best effort telemetry log
  }
}

export default function naiveRagExtension(pi: ExtensionAPI): void {
  let db: SqliteDatabase | null = null;
  let cfg: NaiveRagConfig = { topK: 3, variant: "naive", channel: "custom_message" };
  let repoRoot = "";
  let baseSystemPrompt = "";
  let latestSystemRagBlock = "";
  let systemRagCards: IndexedNaiveCard[] = [];
  let cardsByTopicKey = new Map<string, IndexedNaiveCard>();
  let cardsByCitedPath = new Map<string, IndexedNaiveCard[]>();
  const injectedKeys = new Set<string>();

  interface PendingToolSlot {
    id: string;
    settled: boolean;
    promise: Promise<void>;
    resolve: () => void;
  }
  let pendingToolSlots: PendingToolSlot[] = [];

  const settleToolSlot = (toolCallId: string): void => {
    const slot = pendingToolSlots.find((s) => s.id === toolCallId);
    if (slot && !slot.settled) {
      slot.settled = true;
      slot.resolve();
    }
    while (pendingToolSlots.length > 0 && pendingToolSlots[0]!.settled) {
      pendingToolSlots.shift();
    }
  };

  const resetAllToolSlots = (): void => {
    const slots = pendingToolSlots;
    pendingToolSlots = [];
    for (const s of slots) {
      if (!s.settled) {
        s.settled = true;
        s.resolve();
      }
    }
  };

  pi.on("turn_start", () => {
    resetAllToolSlots();
  });
  pi.on("turn_end", () => {
    resetAllToolSlots();
  });
  pi.on("tool_call", (event) => {
    let resolve!: () => void;
    const promise = new Promise<void>((r) => {
      resolve = r;
    });
    pendingToolSlots.push({ id: event.toolCallId, settled: false, promise, resolve });
    return undefined;
  });
  pi.on("tool_execution_end", (event) => {
    settleToolSlot(event.toolCallId);
  });

  const ensureIndex = (cwd: string): void => {
    if (db) return;
    repoRoot = cwd;
    cfg = readConfig(cwd);
    const repoCards = loadRawCards(path.join(cwd, ".pi", "memories"), "repo", cfg.variant);
    const globalCards = cfg.globalMemoriesDir
      ? loadRawCards(cfg.globalMemoriesDir, "global", cfg.variant)
      : [];
    const cards: IndexedNaiveCard[] = [];
    const seenTopic = new Set<string>();
    for (const c of [...repoCards, ...globalCards]) {
      if (cfg.variant === "strong" && seenTopic.has(c.topicKey)) continue;
      seenTopic.add(c.topicKey);
      cards.push(c);
    }
    cardsByTopicKey = new Map();
    cardsByCitedPath = new Map();
    for (const c of cards) {
      if (!cardsByTopicKey.has(c.topicKey)) cardsByTopicKey.set(c.topicKey, c);
      for (const p of c.citedPaths) {
        const arr = cardsByCitedPath.get(p) ?? [];
        arr.push(c);
        cardsByCitedPath.set(p, arr);
      }
    }
    db = openSqlite(":memory:");
    db.exec(
      "CREATE VIRTUAL TABLE IF NOT EXISTS naive_fts USING fts5(topic_key, scope, kind, title, content);",
    );
    const ins = db.prepare(
      "INSERT INTO naive_fts(topic_key, scope, kind, title, content) VALUES (?, ?, ?, ?, ?)",
    );
    for (const c of cards) {
      ins.run(c.topicKey, c.scope, c.kind, c.title, c.content);
    }
  };

  const queryTopK = (text: string, excludeSeen: boolean, limit = cfg.topK): IndexedNaiveCard[] => {
    if (!db) return [];
    const ftsQuery = buildNaiveFtsQuery(text, cfg.variant);
    if (!ftsQuery) return [];
    try {
      const rows = db
        .prepare<{
          topic_key: string;
          scope: string;
          kind: string;
          title: string;
          content: string;
        }>(
          `SELECT topic_key, scope, kind, title, content
           FROM naive_fts
           WHERE naive_fts MATCH ?
           ORDER BY bm25(naive_fts) ASC, topic_key ASC
           LIMIT ?`,
        )
        .all(ftsQuery, Math.max(limit * 4, limit + (excludeSeen ? injectedKeys.size : 0) + 8));
      const out: IndexedNaiveCard[] = [];
      for (const r of rows) {
        if (excludeSeen && injectedKeys.has(r.topic_key)) continue;
        const full = cardsByTopicKey.get(r.topic_key);
        out.push(
          full ?? {
            topicKey: r.topic_key,
            scope: r.scope,
            kind: r.kind,
            title: r.title,
            content: r.content,
            citedPaths: [],
          },
        );
        if (out.length >= limit) break;
      }
      return out;
    } catch {
      return [];
    }
  };

  pi.on("before_agent_start", (event: BeforeAgentStartEvent, ctx): BeforeAgentStartEventResult | undefined => {
    if (event.messageType !== "user") return undefined;
    ensureIndex(ctx.cwd);
    if (cfg.channel === "system_prompt") {
      baseSystemPrompt = event.systemPrompt;
      systemRagCards = [];
      latestSystemRagBlock = "";
    }
    const hits = queryTopK(event.prompt, true, cfg.topK);
    if (hits.length === 0) return undefined;
    for (const h of hits) injectedKeys.add(h.topicKey);
    const origin = cfg.variant === "strong" ? "strong-rag" : "naive-rag";
    const block = formatBlock(hits, origin, cfg.variant);
    logDecision(repoRoot, {
      trigger: "turn0",
      variant: cfg.variant,
      channel: cfg.channel,
      injectedTopicKeys: hits.map((h) => h.topicKey),
    });

    if (cfg.channel === "system_prompt") {
      systemRagCards = [...hits];
      latestSystemRagBlock = formatBlock(systemRagCards, origin, cfg.variant);
      // Inject through context_with_system instead of returning { systemPrompt },
      // otherwise Pi's forceSystemPrompt projection overwrites mid-turn mutations.
      return undefined;
    }
    return {
      message: {
        customType: cfg.variant === "strong" ? "strong-rag-recall" : "naive-rag-recall",
        display: false,
        content: block,
      },
    };
  });

  pi.on("tool_result", async (event: ToolResultEvent, ctx): Promise<ToolResultEventResult | undefined> => {
    const slotIdx = pendingToolSlots.findIndex((s) => s.id === event.toolCallId);
    if (slotIdx > 0) {
      for (const s of pendingToolSlots.slice(0, slotIdx)) {
        if (!s.settled) await s.promise;
      }
    }
    try {
      ensureIndex(ctx.cwd);
      const input = event.input && typeof event.input === "object" ? (event.input as Record<string, unknown>) : {};
      const toolText = extractTextFromContent(event.content);

      if (cfg.variant === "strong") {
        if (event.toolName !== "read" && event.toolName !== "edit") return undefined;
        const relPath = typeof input.path === "string" ? normalizeToolRelPath(repoRoot, input.path) : "";
        if (!relPath) return undefined;
        const cited = (cardsByCitedPath.get(relPath) ?? []).filter(
          (c) => !injectedKeys.has(c.topicKey),
        );
        if (cited.length === 0) return undefined;
        let chosen = cited[0]!;
        if (cited.length > 1) {
          const ranked = queryTopK(`${relPath} ${toolText.slice(0, 800)}`, true, 12);
          const citedSet = new Set(cited.map((c) => c.topicKey));
          const bm25Hit = ranked.find((r) => citedSet.has(r.topicKey));
          if (bm25Hit) chosen = bm25Hit;
        }
        injectedKeys.add(chosen.topicKey);
        const block = formatBlock([chosen], "strong-rag-jit", "strong");
        logDecision(repoRoot, {
          trigger: "tool_result",
          variant: "strong",
          channel: cfg.channel,
          toolName: event.toolName,
          matchedPath: relPath,
          injectedTopicKeys: [chosen.topicKey],
        });
        return {
          content: [
            ...(Array.isArray(event.content) ? event.content : []),
            { type: "text", text: `\n\n${block}` },
          ],
        };
      }

      if (!["read", "edit", "bash", "powershell"].includes(event.toolName)) return undefined;
      const queryText = [
        typeof input.path === "string" ? input.path : "",
        typeof input.command === "string" ? input.command : "",
        toolText.slice(0, 800),
      ].join(" ");
      const hits = queryTopK(queryText, true, cfg.topK);
      if (hits.length === 0) return undefined;
      for (const h of hits) injectedKeys.add(h.topicKey);
      const block = formatBlock(hits, "naive-rag-jit", "naive");
      logDecision(repoRoot, {
        trigger: "tool_result",
        variant: "naive",
        channel: cfg.channel,
        toolName: event.toolName,
        injectedTopicKeys: hits.map((h) => h.topicKey),
      });

      if (cfg.channel === "system_prompt") {
        // Accumulate the exact same unique cards as custom_message while mutating messages[0].
        systemRagCards.push(...hits);
        latestSystemRagBlock = formatBlock(systemRagCards, "naive-rag", "naive");
        return undefined;
      }
      return {
        content: [
          ...(Array.isArray(event.content) ? event.content : []),
          { type: "text", text: `\n\n${block}` },
        ],
      };
    } finally {
      settleToolSlot(event.toolCallId);
    }
  });

  pi.on("context_with_system", (event: ContextWithSystemEvent) => {
    if (cfg.channel !== "system_prompt" || !latestSystemRagBlock) return undefined;
    const first = event.messages[0];
    if (!first || first.role !== "system") return undefined;
    return {
      messages: [
        { ...first, content: `${baseSystemPrompt}\n\n${latestSystemRagBlock}` },
        ...event.messages.slice(1),
      ],
    };
  });

  pi.on("session_shutdown", () => {
    resetAllToolSlots();
    try {
      db?.close();
    } catch {
      // ignore close error
    }
    db = null;
  });
}
