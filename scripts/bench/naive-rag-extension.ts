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
import type { B2InjectionChannel } from "./types.ts";

interface NaiveRagConfig {
  topK: number;
  channel: B2InjectionChannel;
  globalMemoriesDir?: string;
}

interface IndexedNaiveCard {
  topicKey: string;
  scope: string;
  kind: string;
  title: string;
  content: string;
}

function readConfig(cwd: string): NaiveRagConfig {
  const p = path.join(cwd, ".pi", "naive-rag.json");
  try {
    const raw = JSON.parse(fs.readFileSync(p, "utf8")) as Partial<NaiveRagConfig>;
    return {
      topK: typeof raw.topK === "number" && raw.topK > 0 ? Math.floor(raw.topK) : 3,
      channel: raw.channel === "system_prompt" ? "system_prompt" : "custom_message",
      globalMemoriesDir: typeof raw.globalMemoriesDir === "string" ? raw.globalMemoriesDir : undefined,
    };
  } catch {
    return { topK: 3, channel: "custom_message" };
  }
}

function loadRawCards(dir: string, scope: "repo" | "global"): IndexedNaiveCard[] {
  if (!fs.existsSync(dir)) return [];
  const out: IndexedNaiveCard[] = [];
  for (const name of fs.readdirSync(dir).sort()) {
    if (!name.endsWith(".md") || name.startsWith(".")) continue;
    try {
      const raw = fs.readFileSync(path.join(dir, name), "utf8");
      // Intentionally ignore auto_inject: false and skip verifyCitations (naive RAG baseline).
      const parsed = parseMemoryMarkdown(raw, {
        scope,
        fallbackTopicKey: name.replace(/\.md$/i, ""),
      });
      out.push({
        topicKey: parsed.topic_key,
        scope,
        kind: parsed.kind,
        title: parsed.title,
        content: parsed.content,
      });
    } catch {
      // skip unreadable card
    }
  }
  return out;
}

function buildNaiveFtsQuery(raw: string): string {
  const tokens = Array.from(
    new Set(
      (raw.toLowerCase().match(/[a-z0-9_]{3,}/g) ?? [])
        .filter((t) => !/^\d+$/.test(t))
        .slice(0, 24),
    ),
  );
  return tokens.map((t) => `"${t}"`).join(" OR ");
}

function formatBlock(cards: readonly IndexedNaiveCard[], origin: string): string {
  if (cards.length === 0) return "";
  const lines = [`<recalled_memories origin="${origin}">`];
  for (const c of cards) {
    lines.push(`- [${c.scope}:${c.kind}] ${c.topicKey} — ${c.content}`);
  }
  lines.push("</recalled_memories>");
  return lines.join("\n");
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
  let cfg: NaiveRagConfig = { topK: 3, channel: "custom_message" };
  let repoRoot = "";
  let baseSystemPrompt = "";
  let latestSystemRagBlock = "";
  let systemRagCards: IndexedNaiveCard[] = [];
  const injectedKeys = new Set<string>();

  const ensureIndex = (cwd: string): void => {
    if (db) return;
    repoRoot = cwd;
    cfg = readConfig(cwd);
    const cards = [
      ...loadRawCards(path.join(cwd, ".pi", "memories"), "repo"),
      ...(cfg.globalMemoriesDir ? loadRawCards(cfg.globalMemoriesDir, "global") : []),
    ];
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

  const queryTopK = (text: string, excludeSeen: boolean): IndexedNaiveCard[] => {
    if (!db) return [];
    const ftsQuery = buildNaiveFtsQuery(text);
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
        .all(ftsQuery, cfg.topK * 4);
      const out: IndexedNaiveCard[] = [];
      for (const r of rows) {
        if (excludeSeen && injectedKeys.has(r.topic_key)) continue;
        out.push({
          topicKey: r.topic_key,
          scope: r.scope,
          kind: r.kind,
          title: r.title,
          content: r.content,
        });
        if (out.length >= cfg.topK) break;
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
    const hits = queryTopK(event.prompt, true);
    if (hits.length === 0) return undefined;
    for (const h of hits) injectedKeys.add(h.topicKey);
    const block = formatBlock(hits, "naive-rag");
    logDecision(repoRoot, {
      trigger: "turn0",
      channel: cfg.channel,
      injectedTopicKeys: hits.map((h) => h.topicKey),
    });

    if (cfg.channel === "system_prompt") {
      systemRagCards = [...hits];
      latestSystemRagBlock = formatBlock(systemRagCards, "naive-rag");
      // Inject through context_with_system instead of returning { systemPrompt },
      // otherwise Pi's forceSystemPrompt projection overwrites mid-turn mutations.
      return undefined;
    }
    return {
      message: {
        customType: "naive-rag-recall",
        display: false,
        content: block,
      },
    };
  });

  pi.on("tool_result", (event: ToolResultEvent, ctx): ToolResultEventResult | undefined => {
    ensureIndex(ctx.cwd);
    if (!["read", "edit", "bash", "powershell"].includes(event.toolName)) return undefined;
    const input = event.input && typeof event.input === "object" ? (event.input as Record<string, unknown>) : {};
    const toolText = extractTextFromContent(event.content);
    const queryText = [
      typeof input.path === "string" ? input.path : "",
      typeof input.command === "string" ? input.command : "",
      toolText.slice(0, 800),
    ].join(" ");
    const hits = queryTopK(queryText, true);
    if (hits.length === 0) return undefined;
    for (const h of hits) injectedKeys.add(h.topicKey);
    const block = formatBlock(hits, "naive-rag-jit");
    logDecision(repoRoot, {
      trigger: "tool_result",
      channel: cfg.channel,
      toolName: event.toolName,
      injectedTopicKeys: hits.map((h) => h.topicKey),
    });

    if (cfg.channel === "system_prompt") {
      // Accumulate the exact same unique cards as custom_message while mutating messages[0].
      systemRagCards.push(...hits);
      latestSystemRagBlock = formatBlock(systemRagCards, "naive-rag");
      return undefined;
    }
    return {
      content: [
        ...(Array.isArray(event.content) ? event.content : []),
        { type: "text", text: `\n\n${block}` },
      ],
    };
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
    try {
      db?.close();
    } catch {
      // ignore close error
    }
    db = null;
  });
}
