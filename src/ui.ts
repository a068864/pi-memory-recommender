/**
 * Zero-dependency Pi TUI components for pi-memory-recommender:
 * - Always-on themed footer status badge
 * - Custom `memory` tool call/result renderers (`renderCall` / `renderResult`)
 * - Full interactive `/memrec` overlay panel (Cards | Pending | Health & Mode)
 */
import fs from "node:fs";
import path from "node:path";
import type {
  AgentToolResult,
  ExtensionCommandContext,
  ExtensionContext,
  Theme,
} from "@earendil-works/pi-coding-agent";
import {
  forgetMemory,
  listEffectiveMemories,
  parseMemoryMarkdown,
  serializeMemoryMarkdown,
  setMemoryAutoInject,
  syncMarkdownDirsToSqlite,
  type SavedMemoryRecord,
} from "./db.ts";
import {
  cancelHandoff,
  HANDOFF_REL_PATH,
  readPendingLessons,
  resolvePendingLessonCitationsAndPaths,
  synthesizePendingCardDraft,
  updatePendingLessons,
  writePendingLessons,
  type PendingLessonRecord,
} from "./handoff-compaction.ts";
import { PROMPT_SCHEMA_HASH } from "./scorer.ts";
import {
  STALE_CITATION_PREFIX,
  verifyCitations,
} from "./verify.ts";
import type { MemrecConfiguredMode, MemrecEffectiveMode } from "./index.ts";
import type {
  LifecycleRuntimeSnapshot,
  MemoryDoctorReport,
  MemoryToolParams,
} from "./lifecycle-tools.ts";

// ---------------------------------------------------------------------------
// Minimal zero-dep TUI Component & ANSI width/wrapping utilities
// ---------------------------------------------------------------------------

interface UiComponent {
  render(width: number): string[];
  handleInput?(data: string): void;
  invalidate(): void;
}

const ANSI_ESCAPE_RE =
  /\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|_[^\x07\x1b]*(?:\x07|\x1b\\))/g;
const ANSI_PREFIX_RE =
  /^\x1b(?:\[([0-?]*)[ -/]*([@-~])|\][^\x07\x1b]*(?:\x07|\x1b\\)|_[^\x07\x1b]*(?:\x07|\x1b\\))/;
const GRAPHEME_SEGMENTER = new Intl.Segmenter(undefined, {
  granularity: "grapheme",
});
const RGI_EMOJI_RE = new RegExp("^\\p{RGI_Emoji}$", "v");
const ZERO_WIDTH_CLUSTER_RE = new RegExp(
  "^(?:\\p{Default_Ignorable_Code_Point}|\\p{Control}|\\p{Mark}|\\p{Surrogate})+$",
  "v",
);
const LEADING_NON_PRINTING_RE = new RegExp(
  "^[\\p{Default_Ignorable_Code_Point}\\p{Control}\\p{Format}\\p{Mark}\\p{Surrogate}]+",
  "v",
);

export function stripAnsi(text: string): string {
  return text.replace(ANSI_ESCAPE_RE, "");
}

function isWideCodePoint(cp: number): boolean {
  return (
    (cp >= 0x1100 && cp <= 0x115f) ||
    cp === 0x2329 ||
    cp === 0x232a ||
    (cp >= 0x2e80 && cp <= 0xa4cf && cp !== 0x303f) ||
    (cp >= 0xac00 && cp <= 0xd7a3) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0xfe10 && cp <= 0xfe19) ||
    (cp >= 0xfe30 && cp <= 0xfe6f) ||
    (cp >= 0xff00 && cp <= 0xff60) ||
    (cp >= 0xffe0 && cp <= 0xffe6) ||
    (cp >= 0x1f300 && cp <= 0x1f9ff) ||
    (cp >= 0x20000 && cp <= 0x3fffd)
  );
}

function isPrintableAscii(text: string): boolean {
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code < 0x20 || code > 0x7e) return false;
  }
  return true;
}

function couldBeEmoji(segment: string): boolean {
  const cp = segment.codePointAt(0) ?? 0;
  return (
    (cp >= 0x1f000 && cp <= 0x1fbff) ||
    (cp >= 0x2300 && cp <= 0x23ff) ||
    (cp >= 0x2600 && cp <= 0x27bf) ||
    (cp >= 0x2b50 && cp <= 0x2b55) ||
    segment.includes("\uFE0F") ||
    segment.length > 2
  );
}

function graphemeWidth(segment: string): number {
  if (segment.length === 1) {
    const code = segment.charCodeAt(0);
    if (code >= 0x20 && code <= 0x7e) return 1;
    if (code === 0x09) return 3;
    if (code < 0x20 || (code >= 0x7f && code <= 0x9f)) return 0;
  }
  if (ZERO_WIDTH_CLUSTER_RE.test(segment)) return 0;
  if (couldBeEmoji(segment) && RGI_EMOJI_RE.test(segment)) return 2;
  const base = segment.replace(LEADING_NON_PRINTING_RE, "");
  const cp = base.codePointAt(0);
  if (cp === undefined) return 0;
  if (cp >= 0x1f1e6 && cp <= 0x1f1ff) return 2;
  return isWideCodePoint(cp) ? 2 : 1;
}

export function visibleWidth(text: string): number {
  if (text.length === 0) return 0;
  if (isPrintableAscii(text)) return text.length;
  const plain = stripAnsi(text).replaceAll("\t", "   ");
  if (plain.length === 0) return 0;
  if (isPrintableAscii(plain)) return plain.length;
  let width = 0;
  for (const { segment } of GRAPHEME_SEGMENTER.segment(plain)) {
    width += graphemeWidth(segment);
  }
  return width;
}

function updateSgrState(
  rawParams: string,
  state: { hasSgr: boolean; hasBg: boolean },
): void {
  const params = rawParams === "" ? ["0"] : rawParams.split(";");
  for (let pi = 0; pi < params.length; pi += 1) {
    const tok = params[pi] || "0";
    const subParts = tok.split(":");
    const n = Number.parseInt(subParts[0] || "0", 10);
    if (n === 0) {
      state.hasSgr = false;
      state.hasBg = false;
    } else {
      state.hasSgr = true;
      if (n === 48 || n === 49) {
        state.hasBg = n === 48;
        if (n === 48 && subParts.length === 1) {
          const mode = Number.parseInt(params[pi + 1] ?? "", 10);
          pi += mode === 2 ? 4 : mode === 5 ? 2 : 0;
        }
      } else if ((n >= 40 && n <= 47) || (n >= 100 && n <= 107)) {
        state.hasBg = true;
      }
    }
  }
}

export function truncateAnsi(text: string, maxWidth: number): string {
  if (maxWidth <= 0) return "";
  if (visibleWidth(text) <= maxWidth) return text;
  const limit = maxWidth > 1 ? maxWidth - 1 : maxWidth;
  let out = "";
  let col = 0;
  const sgr = { hasSgr: false, hasBg: false };
  let hasOsc8 = false;
  let i = 0;
  let hitLimit = false;
  while (i < text.length && !hitLimit) {
    if (text[i] === "\x1b") {
      const m = ANSI_PREFIX_RE.exec(text.slice(i));
      if (m) {
        out += m[0];
        i += m[0].length;
        if (m[2] === "m") {
          updateSgrState(m[1] ?? "", sgr);
        } else if (m[0].startsWith("\x1b]8;")) {
          const semi = m[0].indexOf(";", 4);
          if (semi >= 0) {
            const urlPart = m[0].slice(semi + 1).replace(/(?:\x07|\x1b\\)$/, "");
            hasOsc8 = urlPart.length > 0;
          }
        }
        continue;
      }
    }
    let end = i;
    while (end < text.length && text[end] !== "\x1b") {
      end += 1;
    }
    const chunk = text.slice(i, end).replaceAll("\t", "   ");
    for (const { segment } of GRAPHEME_SEGMENTER.segment(chunk)) {
      const charW = graphemeWidth(segment);
      if (col + charW > limit) {
        hitLimit = true;
        break;
      }
      out += segment;
      col += charW;
    }
    i = end;
  }
  const suffix = maxWidth > 1 ? "…" : "";
  const oscClose = hasOsc8 ? "\x1b]8;;\x07" : "";
  if (!sgr.hasSgr) return `${out}${oscClose}${suffix}`;
  // Preserve outer background (e.g. selectedBg) when only fg/text SGR was opened.
  return `${out}${oscClose}${suffix}${sgr.hasBg ? "\x1b[0m" : "\x1b[22;23;24;27;29;39m"}`;
}

function padToWidth(text: string, width: number): string {
  const clipped = truncateAnsi(text, width);
  const w = visibleWidth(clipped);
  return w < width ? clipped + " ".repeat(width - w) : clipped;
}

function wrapPlainText(text: string, maxWidth: number): string[] {
  const w = Math.max(8, maxWidth);
  const result: string[] = [];
  for (const rawLine of text.replace(/\r\n/g, "\n").replaceAll("\t", "   ").split("\n")) {
    if (rawLine.length === 0) {
      result.push("");
      continue;
    }
    const words = rawLine.split(/(\s+)/);
    let current = "";
    let currentW = 0;
    for (const part of words) {
      if (!part) continue;
      const partW = visibleWidth(part);
      if (currentW + partW <= w) {
        current += part;
        currentW += partW;
      } else if (part.trim().length === 0) {
        continue;
      } else {
        if (current.trimEnd().length > 0) {
          result.push(current.trimEnd());
          current = "";
          currentW = 0;
        }
        if (partW <= w) {
          current = part;
          currentW = partW;
        } else {
          // Hard-break overly long token without splitting grapheme clusters
          let chunk = "";
          let chunkW = 0;
          for (const { segment } of GRAPHEME_SEGMENTER.segment(part)) {
            const cw = graphemeWidth(segment);
            if (chunkW + cw > w && chunk.length > 0) {
              result.push(chunk);
              chunk = segment;
              chunkW = cw;
            } else {
              chunk += segment;
              chunkW += cw;
            }
          }
          current = chunk;
          currentW = chunkW;
        }
      }
    }
    if (current.length > 0 || result.length === 0) {
      result.push(current.trimEnd());
    }
  }
  return result;
}

function safeFg(
  theme: Theme | undefined,
  token: Parameters<Theme["fg"]>[0],
  text: string,
): string {
  if (theme && typeof theme.fg === "function") {
    try {
      return theme.fg(token, text);
    } catch {
      return text;
    }
  }
  return text;
}

function safeBold(theme: Theme | undefined, text: string): string {
  if (theme && typeof theme.bold === "function") {
    try {
      return theme.bold(text);
    } catch {
      return text;
    }
  }
  return text;
}

function safeBg(
  theme: Theme | undefined,
  token: Parameters<Theme["bg"]>[0],
  text: string,
): string {
  if (theme && typeof theme.bg === "function") {
    try {
      return theme.bg(token, text);
    } catch {
      return text;
    }
  }
  return text;
}

function staticLinesComponent(
  renderFn: (width: number) => string[],
): UiComponent {
  let cachedWidth: number | undefined;
  let cachedLines: string[] | undefined;
  return {
    render(width: number): string[] {
      if (cachedLines && cachedWidth === width) return cachedLines;
      cachedWidth = width;
      cachedLines = renderFn(width).map((l) => truncateAnsi(l, width));
      return cachedLines;
    },
    invalidate(): void {
      cachedWidth = undefined;
      cachedLines = undefined;
    },
  };
}

// ---------------------------------------------------------------------------
// Interactive TUI detection & Always-On Footer Status Badge
// ---------------------------------------------------------------------------

/**
 * True only when running inside a real interactive Pi TUI (not headless `-p`/JSON,
 * and not a minimal unit-test mock UI without a real `Theme`).
 */
export function hasInteractiveTui(ctx: ExtensionContext): boolean {
  return Boolean(
    ctx.hasUI &&
      ctx.mode === "tui" &&
      ctx.ui &&
      typeof ctx.ui.custom === "function" &&
      typeof ctx.ui.theme?.fg === "function",
  );
}

interface FooterStatusInput {
  effectiveMode: MemrecEffectiveMode;
  cardCount: number;
  pendingCount: number;
  lastRecalledCount: number;
  theme?: Theme;
  interactiveTui: boolean;
}

/**
 * Formats the footer status badge for `ctx.ui.setStatus("memrec", ...)`.
 * - In real interactive TUI: always-on compact themed badge with mode, card count,
 *   pending lessons, and recent recall count.
 * - In non-TUI / test mocks: preserves the exact legacy pending-only contract
 *   (`"memrec: N pending lesson(s)"` or `undefined`).
 */
export function formatMemrecFooterStatus(
  input: FooterStatusInput,
): string | undefined {
  if (!input.interactiveTui) {
    if (input.effectiveMode === "off") {
      return undefined;
    }
    if (input.pendingCount > 0) {
      return `memrec: ${input.pendingCount} pending lesson${input.pendingCount === 1 ? "" : "s"}`;
    }
    return undefined;
  }

  const t = input.theme;
  if (input.effectiveMode === "off") {
    const indicator = safeFg(t, "dim", "○");
    const modeLabel = safeBold(t, safeFg(t, "dim", "OFF"));
    return `${indicator} 🧠 ${safeFg(t, "muted", "memrec:")} ${modeLabel}`;
  }

  const isEnforce = input.effectiveMode === "enforce";
  const isLexical = input.effectiveMode === "lexical";
  const modeToken = isEnforce ? "success" : isLexical ? "accent" : "warning";
  const indicator = safeFg(
    t,
    modeToken,
    isEnforce ? "●" : isLexical ? "◆" : "○",
  );
  const modeLabel = safeBold(
    t,
    safeFg(t, modeToken, input.effectiveMode.toUpperCase()),
  );
  const parts: string[] = [
    `${indicator} 🧠 ${safeFg(t, "muted", "memrec:")} ${modeLabel}`,
    safeFg(t, "muted", `${input.cardCount} card${input.cardCount === 1 ? "" : "s"}`),
  ];
  if (input.pendingCount > 0) {
    parts.push(safeFg(t, "warning", `${input.pendingCount} pending`));
  }
  if (input.lastRecalledCount > 0) {
    parts.push(safeFg(t, "accent", `+${input.lastRecalledCount} recalled`));
  }
  return parts.join(safeFg(t, "dim", " · "));
}

// ---------------------------------------------------------------------------
// Custom `memory` Tool Renderers (`renderCall` & `renderResult`)
// ---------------------------------------------------------------------------

export function renderMemoryToolCall(
  args: Partial<MemoryToolParams> | undefined,
  theme: Theme,
): UiComponent {
  const a = args ?? {};
  const action = a.action ?? "memory";

  return staticLinesComponent((width) => {
    const head = safeBold(theme, safeFg(theme, "toolTitle", `memory ${action}`));
    let detail = "";
    if (action === "save") {
      const scope = a.scope ?? "repo";
      const kind = a.kind ?? "constraint";
      const key = a.topicKey ?? "";
      const title = a.title ? ` — ${a.title}` : "";
      detail = ` ${safeFg(theme, "accent", `[${scope}:${kind}]`)} ${safeFg(theme, "text", key)}${safeFg(theme, "muted", title)}`;
    } else if (action === "get" || action === "forget") {
      const scopeSuffix = a.scope ? safeFg(theme, "dim", ` (${a.scope})`) : "";
      detail = ` ${safeFg(theme, "accent", a.topicKey ?? "")}${scopeSuffix}`;
    } else if (action === "search") {
      const q = a.query ?? "";
      const mutedTag = a.includeMuted ? safeFg(theme, "dim", " [+muted]") : "";
      detail = ` ${safeFg(theme, "syntaxString", `"${q}"`)}${mutedTag}`;
    } else if (action === "handoff") {
      if (a.handoff?.cancel) {
        detail = ` ${safeFg(theme, "warning", "cancel")}`;
      } else if (a.handoff?.goal) {
        detail = ` ${safeFg(theme, "muted", a.handoff.goal)}`;
      }
    }
    return [truncateAnsi(`${head}${detail}`, width)];
  });
}

export function renderMemoryToolResult(
  result: AgentToolResult<Record<string, unknown>>,
  options: { expanded: boolean; isPartial: boolean },
  theme: Theme,
): UiComponent {
  return staticLinesComponent((width) => {
    if (options.isPartial) {
      return [safeFg(theme, "muted", "Working on memory store…")];
    }

    const rawText = (result.content ?? [])
      .filter((c): c is { type: "text"; text: string } => c.type === "text")
      .map((c) => c.text)
      .join("\n")
      .trim();
    const details = (result.details ?? {}) as Record<string, unknown>;
    const ok = details.ok !== false;
    const isStale = rawText.includes(STALE_CITATION_PREFIX);
    const lines = rawText ? rawText.split(/\r?\n/) : [];

    if (!ok) {
      const icon = safeFg(theme, "error", "✗");
      const first = lines[0] ?? "Memory action failed.";
      return [truncateAnsi(`${icon} ${safeFg(theme, "error", first)}`, width)];
    }

    if (!options.expanded) {
      const out: string[] = [];
      if (isStale) {
        out.push(
          truncateAnsi(
            safeFg(theme, "warning", `⚠ ${lines[0] ?? STALE_CITATION_PREFIX}`),
            width,
          ),
        );
        const bodyLines = lines.slice(1).filter((l) => l.trim().length > 0);
        for (const l of bodyLines.slice(0, 2)) {
          out.push(truncateAnsi(safeFg(theme, "toolOutput", l), width));
        }
        if (bodyLines.length > 2) {
          out.push(
            safeFg(
              theme,
              "dim",
              `… +${bodyLines.length - 2} more lines (Ctrl+O to expand)`,
            ),
          );
        }
        return out;
      }

      const maxPreview = 3;
      const nonEmpty = lines.filter((l) => l.trim().length > 0);
      if (nonEmpty.length === 0) {
        return [safeFg(theme, "success", "✓ Done")];
      }
      out.push(
        truncateAnsi(
          `${safeFg(theme, "success", "✓")} ${safeFg(theme, "toolOutput", nonEmpty[0]!)}`,
          width,
        ),
      );
      for (const l of nonEmpty.slice(1, maxPreview)) {
        out.push(truncateAnsi(safeFg(theme, "muted", `  ${l}`), width));
      }
      if (nonEmpty.length > maxPreview) {
        out.push(
          safeFg(
            theme,
            "dim",
            `  … +${nonEmpty.length - maxPreview} more lines (Ctrl+O to expand)`,
          ),
        );
      }
      return out;
    }

    // Expanded view: wrap cleanly and colorize headings/warnings
    const out: string[] = [];
    for (const raw of lines) {
      if (raw.includes(STALE_CITATION_PREFIX)) {
        for (const wl of wrapPlainText(raw, width)) {
          out.push(safeFg(theme, "warning", wl));
        }
      } else if (raw.startsWith("## ")) {
        out.push(safeBold(theme, safeFg(theme, "mdHeading", raw)));
      } else if (raw.startsWith("Path:") || raw.startsWith("Symbols:") || raw.startsWith("Citations:")) {
        for (const wl of wrapPlainText(raw, width)) {
          out.push(safeFg(theme, "muted", wl));
        }
      } else {
        for (const wl of wrapPlainText(raw, width)) {
          out.push(safeFg(theme, "toolOutput", wl));
        }
      }
    }
    return out.length > 0 ? out : [safeFg(theme, "success", "✓ Done")];
  });
}

// ---------------------------------------------------------------------------
// Interactive `/memrec` Overlay Panel (`Cards` | `Pending` | `Health & Mode`)
// ---------------------------------------------------------------------------

export type MemoryPanelTab = "cards" | "pending" | "health";

export type MemoryPanelActionResult =
  | { type: "close" }
  | {
      type: "edit_card";
      cardId: number;
      topicKey: string;
      scope: "repo" | "global";
      mdAbsPath: string;
    }
  | { type: "promote_pending"; lessonId: string }
  | { type: "curate_lessons"; ids: string[]; limit?: number };

interface MemoryPanelHandlers {
  getSnapshot(): LifecycleRuntimeSnapshot;
  getGlobalMemoriesDir(): string;
  setMode(mode: MemrecConfiguredMode): {
    effectiveMode: MemrecEffectiveMode;
    reason?: string;
  };
  updateStatus(): void;
  runInit(): Promise<string>;
  runDoctor(): Promise<{ report: MemoryDoctorReport; formatted: string }>;
  explainWhy?(): string;
  repairRenames?(): Promise<string>;
  runCalibrate(): Promise<string>;
  runReindex(): Promise<string>;
  refreshDigests?(): Promise<string>;
  pruneOrphans?(): Promise<string>;
  promoteCard(
    topicKey: string,
    scope: "repo" | "global",
    force: boolean,
  ): { ok: boolean; skillRelPath?: string; reason?: string };
  saveEditedCard(input: {
    cardId: number;
    topicKey: string;
    scope: "repo" | "global";
    editedText: string;
  }): Promise<
    | { ok: true; savedId: number; topicKey: string }
    | { ok: false; error: string }
  >;
  promotePendingDraft(input: {
    lessonId: string;
    editedText: string;
  }): Promise<
    | { ok: true; savedId: number; topicKey: string }
    | { ok: false; error: string }
  >;
}

interface MemoryPanelOptions {
  ctx: ExtensionCommandContext;
  handlers: MemoryPanelHandlers;
  initialTab?: MemoryPanelTab;
  initialSelectedCardId?: number;
  initialNotice?: { text: string; tone: "info" | "success" | "warning" | "error" };
  initialDoctorText?: string;
  initialDoctorTitle?: string;
}

type CardFilterMode =
  | "all"
  | "active"
  | "muted"
  | "stale"
  | "ready"
  | "repo"
  | "global";
const CARD_FILTER_ORDER: readonly CardFilterMode[] = [
  "all",
  "active",
  "muted",
  "stale",
  "ready",
  "repo",
  "global",
];

type PendingFilterMode = "all" | "verified" | "corrections" | "init";
const PENDING_FILTER_ORDER: readonly PendingFilterMode[] = [
  "all",
  "verified",
  "corrections",
  "init",
];

type PendingConfirm =
  | { kind: "forget_card"; card: SavedMemoryRecord }
  | { kind: "force_promote"; card: SavedMemoryRecord }
  | { kind: "clear_pending"; count: number }
  | { kind: "clear_handoff" };

interface HealthActionItem {
  id:
    | "mode_enforce"
    | "mode_lexical"
    | "mode_observe"
    | "mode_off"
    | "doctor"
    | "explain_why"
    | "repair_renames"
    | "refresh_digests"
    | "prune_orphans"
    | "sync"
    | "reindex"
    | "init"
    | "calibrate"
    | "clear_handoff";
  label: string;
  description: string;
}

interface CardCitationHealth {
  status: "none" | "fresh" | "drifted" | "orphaned";
  drifted: string[];
  orphaned: string[];
}

function getCardCitationHealth(
  repoRoot: string,
  card: SavedMemoryRecord,
): CardCitationHealth {
  if (card.scope !== "repo" || !card.citations || card.citations.length === 0) {
    return { status: "none", drifted: [], orphaned: [] };
  }
  const v = verifyCitations(repoRoot, card.citations);
  if (v.status === "orphaned_path") {
    return { status: "orphaned", drifted: v.driftedPaths, orphaned: v.missingPaths };
  }
  if (v.status === "drifted_anchor") {
    return { status: "drifted", drifted: v.driftedPaths, orphaned: v.missingPaths };
  }
  return { status: "fresh", drifted: [], orphaned: [] };
}

function keyMatches(
  keybindings: { matches(data: string, action: string): boolean } | undefined,
  data: string,
  action: string,
  fallbacks: readonly string[],
): boolean {
  try {
    if (keybindings && keybindings.matches(data, action)) return true;
  } catch {
    // ignore unknown keybinding id
  }
  return fallbacks.includes(data);
}

/**
 * Pure controller/component factory exported for both live `ctx.ui.custom()` and
 * headless unit tests of the interactive `/memrec` TUI overlay.
 */
export function createMemoryPanelComponent(params: {
  tui: { requestRender(): void };
  theme: Theme;
  keybindings?: { matches(data: string, action: string): boolean };
  handlers: MemoryPanelHandlers;
  done: (result: MemoryPanelActionResult) => void;
  initialTab?: MemoryPanelTab;
  initialCardFilter?: CardFilterMode;
  initialPendingFilter?: PendingFilterMode;
  onFilterChange?: (filters: {
    cardFilter: CardFilterMode;
    pendingFilter: PendingFilterMode;
  }) => void;
  initialSelectedCardId?: number;
  initialNotice?: { text: string; tone: "info" | "success" | "warning" | "error" };
  initialDoctorText?: string;
  initialDoctorTitle?: string;
}): UiComponent {
  const { tui, theme, keybindings, handlers, done } = params;

  let activeTab: MemoryPanelTab = params.initialTab ?? "cards";
  let filterMode: CardFilterMode = params.initialCardFilter ?? "all";
  let pendingFilterMode: PendingFilterMode = params.initialPendingFilter ?? "all";
  let searchQuery = "";
  let searchFocused = false;
  let cardIndex = 0;
  let cardDetailExpanded = false;
  let detailScroll = 0;
  let pendingIndex = 0;
  let healthIndex = 0;
  let healthScroll = 0;
  let busyMessage: string | null = null;
  let closed = false;
  let confirmState: PendingConfirm | null = null;
  let notice: { text: string; tone: "info" | "success" | "warning" | "error" } | null =
    params.initialNotice ?? null;
  let doctorOutput: string | null = params.initialDoctorText ?? null;
  let reportTitle = params.initialDoctorTitle ?? "Last Doctor Report";

  let allCards: SavedMemoryRecord[] = [];
  let citationHealthById = new Map<number, CardCitationHealth>();
  let cardDetailsCache = new Map<number, { mtimeMs: number; details: string }>();
  let pendingLessons: PendingLessonRecord[] = [];
  let handoffExists = false;

  let cachedWidth: number | undefined;
  let cachedLines: string[] | undefined;

  const invalidate = (): void => {
    cachedWidth = undefined;
    cachedLines = undefined;
  };

  const getOrComputeCitationHealth = (
    repoRoot: string,
    card: SavedMemoryRecord,
  ): CardCitationHealth => {
    const cached = citationHealthById.get(card.id);
    if (cached) return cached;
    const computed = getCardCitationHealth(repoRoot, card);
    citationHealthById.set(card.id, computed);
    return computed;
  };

  const getOrReadCardDetails = (card: SavedMemoryRecord): string => {
    if (card.has_details !== 1) return "";
    const cached = cardDetailsCache.get(card.id);
    if (cached && cached.mtimeMs === card.md_mtime_ms) {
      return cached.details;
    }
    let details = "";
    try {
      const rawMd = fs.readFileSync(card.md_abs_path, "utf8");
      details = parseMemoryMarkdown(rawMd, {
        scope: card.scope,
        fallbackTopicKey: card.topic_key,
      }).details;
    } catch {
      details = "";
    }
    cardDetailsCache.set(card.id, { mtimeMs: card.md_mtime_ms, details });
    return details;
  };

  const refreshData = (keepCardId?: number): void => {
    const snap = handlers.getSnapshot();
    const storeRoot = snap.storeRoot ?? snap.repoRoot;
    allCards = snap.db
      ? listEffectiveMemories(snap.db, snap.repoId, {
          includeMuted: true,
        })
      : [];
    citationHealthById = new Map();
    cardDetailsCache = new Map();
    pendingLessons = readPendingLessons(storeRoot);
    handoffExists = fs.existsSync(path.join(snap.repoRoot, HANDOFF_REL_PATH));

    if (keepCardId !== undefined) {
      const filtered = getFilteredCards();
      const idx = filtered.findIndex((c) => c.id === keepCardId);
      if (idx >= 0) cardIndex = idx;
    }
    clampIndices();
    invalidate();
  };

  const getFilteredCards = (): SavedMemoryRecord[] => {
    const snap = handlers.getSnapshot();
    const q = searchQuery.trim().toLowerCase();
    return allCards.filter((c) => {
      if (filterMode === "active" && c.auto_inject !== 1) return false;
      if (filterMode === "muted" && c.auto_inject !== 0) return false;
      if (filterMode === "stale") {
        const health = getOrComputeCitationHealth(snap.repoRoot, c);
        if (health.status !== "drifted" && health.status !== "orphaned") {
          return false;
        }
      }
      if (
        filterMode === "ready" &&
        !(c.used_count >= 3 && c.auto_inject === 1)
      ) {
        return false;
      }
      if (filterMode === "repo" && c.scope !== "repo") return false;
      if (filterMode === "global" && c.scope !== "global") return false;
      if (!q) return true;
      const hay = [
        c.topic_key,
        c.title,
        c.content,
        c.scope,
        c.kind,
        ...c.symbols,
        ...c.links,
        ...(c.paths ?? []),
        ...(c.citations ?? []).map((cit) => cit.path),
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
  };

  const getFilteredPendingLessons = (): PendingLessonRecord[] => {
    if (pendingFilterMode === "all") return pendingLessons;
    if (pendingFilterMode === "verified") {
      return pendingLessons.filter(
        (p) =>
          p.evidenceKind === "verified_fix" ||
          p.evidenceKind === "verified_dead_end",
      );
    }
    if (pendingFilterMode === "corrections") {
      return pendingLessons.filter((p) => p.evidenceKind === "user_correction");
    }
    return pendingLessons.filter(
      (p) =>
        p.evidenceKind === "init_runner_script" ||
        p.evidenceKind === "init_claude_rule" ||
        p.evidenceKind === "init_git_commit",
    );
  };

  const getHealthActions = (): HealthActionItem[] => {
    const snap = handlers.getSnapshot();
    const items: HealthActionItem[] = [
      {
        id: "mode_enforce",
        label: `Mode: ${snap.config.mode === "enforce" ? "ENFORCE (current)" : "enforce"}`,
        description: "Enforce calibrated conformal gate (observe if uncalibrated)",
      },
      {
        id: "mode_lexical",
        label: `Mode: ${snap.config.mode === "lexical" ? "LEXICAL (current)" : "lexical"}`,
        description: "0-RPC paths: + BM25F + cited-file recall (no classifier required)",
      },
      {
        id: "mode_observe",
        label: `Mode: ${snap.config.mode === "observe" ? "OBSERVE (current)" : "observe"}`,
        description: "Shadow-log decisions without injecting into prompts",
      },
      {
        id: "mode_off",
        label: `Mode: ${snap.config.mode === "off" ? "OFF (current)" : "off"}`,
        description: "Disable automatic recall, JIT, compaction, and classifier calls",
      },
      {
        id: "doctor",
        label: "Run Doctor audit",
        description: "Check drifted/orphaned citations, dead weight & rule clashes",
      },
      {
        id: "explain_why",
        label: "Explain recent recall (/memrec why)",
        description: "Show last 5 recall/suppression traces from decisions log",
      },
      {
        id: "repair_renames",
        label: "Repair renamed citations",
        description:
          "Heal orphaned citations matching a unique live anchor (0 LLM calls)",
      },
      {
        id: "refresh_digests",
        label: "Refresh anchor-verified digests",
        description:
          "Re-stamp sha256 strictly on anchor-matched cards (0 LLM calls)",
      },
      {
        id: "prune_orphans",
        label: "Prune orphaned cards",
        description:
          "Mute auto_inject on orphaned-path repo cards (keeps .md, 0 LLM calls)",
      },
      {
        id: "sync",
        label: "Sync Markdown -> SQLite",
        description: "Incremental sync of hand-edited .md memory files",
      },
      {
        id: "reindex",
        label: "Rebuild SQLite index",
        description: "Force rebuild SQLite index from Markdown files",
      },
      {
        id: "init",
        label: "Scan repo (/memrec init)",
        description: "Stage runner scripts & focused fix commits into Pending",
      },
      {
        id: "calibrate",
        label: "Run conformal calibration",
        description: "Calibrate Turn-Level Conformal Risk Control on golden turns",
      },
    ];
    if (handoffExists) {
      items.push({
        id: "clear_handoff",
        label: "Clear pending handoff (.pi/handoff.md)",
        description: "Delete unconsumed session handoff baton",
      });
    }
    return items;
  };

  const clampIndices = (): void => {
    const filtered = getFilteredCards();
    if (filtered.length === 0) {
      cardIndex = 0;
    } else {
      cardIndex = Math.max(0, Math.min(cardIndex, filtered.length - 1));
    }
    const filteredPending = getFilteredPendingLessons();
    if (filteredPending.length === 0) {
      pendingIndex = 0;
    } else {
      pendingIndex = Math.max(
        0,
        Math.min(pendingIndex, filteredPending.length - 1),
      );
    }
    const actions = getHealthActions();
    healthIndex = Math.max(0, Math.min(healthIndex, actions.length - 1));
  };

  refreshData(params.initialSelectedCardId);

  const setNotice = (
    text: string,
    tone: "info" | "success" | "warning" | "error" = "info",
  ): void => {
    notice = { text, tone };
    invalidate();
    tui.requestRender();
  };

  const closePanel = (result: MemoryPanelActionResult): void => {
    if (closed) return;
    closed = true;
    done(result);
  };

  const runAsyncAction = (
    label: string,
    fn: () => Promise<void>,
  ): void => {
    busyMessage = label;
    notice = null;
    invalidate();
    tui.requestRender();
    fn()
      .catch((err) => {
        if (closed) return;
        notice = {
          text: err instanceof Error ? err.message : String(err),
          tone: "error",
        };
      })
      .finally(() => {
        if (closed) return;
        busyMessage = null;
        refreshData();
        handlers.updateStatus();
        invalidate();
        tui.requestRender();
      });
  };

  const executeConfirm = (): void => {
    const current = confirmState;
    confirmState = null;
    if (!current) return;
    const snap = handlers.getSnapshot();
    const storeRoot = snap.storeRoot ?? snap.repoRoot;

    if (current.kind === "forget_card" && snap.db) {
      const removed = forgetMemory(snap.db, {
        repoId: snap.repoId,
        topicKey: current.card.topic_key,
        scope: current.card.scope,
      });
      if (removed) {
        snap.activeInjectedIds.delete(removed.id);
        refreshData();
        handlers.updateStatus();
        setNotice(`Deleted [${removed.scope}:${removed.kind}] ${removed.topic_key}`, "success");
      } else {
        setNotice(`Card "${current.card.topic_key}" was already removed.`, "warning");
      }
      return;
    }

    if (current.kind === "force_promote") {
      const res = handlers.promoteCard(
        current.card.topic_key,
        current.card.scope,
        true,
      );
      refreshData(current.card.id);
      handlers.updateStatus();
      if (res.ok) {
        setNotice(
          `Promoted "${current.card.topic_key}" -> ${res.skillRelPath} (card muted)`,
          "success",
        );
      } else {
        setNotice(res.reason ?? "Promotion failed.", "error");
      }
      return;
    }

    if (current.kind === "clear_pending") {
      writePendingLessons(storeRoot, []);
      refreshData();
      handlers.updateStatus();
      setNotice(`Cleared ${current.count} pending lesson(s).`, "success");
      return;
    }

    if (current.kind === "clear_handoff") {
      const removed = cancelHandoff(snap.repoRoot);
      refreshData();
      handlers.updateStatus();
      setNotice(
        removed ? "Deleted pending .pi/handoff.md." : "No pending handoff found.",
        removed ? "success" : "info",
      );
    }
  };

  const executeHealthAction = (item: HealthActionItem): void => {
    const snap = handlers.getSnapshot();
    const storeRoot = snap.storeRoot ?? snap.repoRoot;
    if (
      item.id === "mode_enforce" ||
      item.id === "mode_lexical" ||
      item.id === "mode_observe" ||
      item.id === "mode_off"
    ) {
      const target: MemrecConfiguredMode =
        item.id === "mode_enforce"
          ? "enforce"
          : item.id === "mode_lexical"
            ? "lexical"
            : item.id === "mode_observe"
              ? "observe"
              : "off";
      const res = handlers.setMode(target);
      handlers.updateStatus();
      refreshData();
      setNotice(
        `Mode -> ${target.toUpperCase()} (effective: ${res.effectiveMode.toUpperCase()}${res.reason ? ` — ${res.reason}` : ""})`,
        res.effectiveMode === target ? "success" : "warning",
      );
      return;
    }
    if (item.id === "sync" && snap.db) {
      const res = syncMarkdownDirsToSqlite(snap.db, {
        repoId: snap.repoId,
        repoRoot: storeRoot,
        globalDir: handlers.getGlobalMemoriesDir(),
        force: false,
      });
      refreshData();
      handlers.updateStatus();
      setNotice(
        `Synced: upserted=${res.upserted}, deleted=${res.deleted}, unchanged=${res.skippedUnchanged}, errors=${res.errors.length}`,
        res.errors.length > 0 ? "warning" : "success",
      );
      return;
    }
    if (item.id === "clear_handoff") {
      confirmState = { kind: "clear_handoff" };
      invalidate();
      tui.requestRender();
      return;
    }
    if (item.id === "doctor") {
      runAsyncAction("Running Doctor audit…", async () => {
        const res = await handlers.runDoctor();
        doctorOutput = res.formatted;
        reportTitle = "Last Doctor Report";
        healthScroll = 0;
        notice = {
          text:
            res.report.contradictions.length > 0 || res.report.orphanedCards.length > 0
              ? `Doctor found ${res.report.contradictions.length} conflict(s), ${res.report.orphanedCards.length} orphaned, ${res.report.driftedCards.length} drifted.`
              : `Doctor complete: ${res.report.driftedCards.length} drifted, 0 orphaned, 0 conflicts.`,
          tone:
            res.report.contradictions.length > 0 || res.report.orphanedCards.length > 0
              ? "warning"
              : "success",
        };
      });
      return;
    }
    if (item.id === "explain_why") {
      if (!handlers.explainWhy) {
        setNotice("Recall trace explainer is unavailable.", "warning");
        return;
      }
      doctorOutput = handlers.explainWhy();
      reportTitle = "Recent Recall Trace";
      healthScroll = 0;
      setNotice("Loaded recent recall trace.", "info");
      return;
    }
    if (item.id === "repair_renames") {
      if (!handlers.repairRenames) {
        setNotice("Rename repair handler is unavailable.", "warning");
        return;
      }
      runAsyncAction("Repairing renamed citations…", async () => {
        const msg = await handlers.repairRenames!();
        doctorOutput = null;
        healthScroll = 0;
        notice = { text: msg, tone: "success" };
      });
      return;
    }
    if (item.id === "refresh_digests") {
      if (!handlers.refreshDigests) {
        setNotice("Digest refresh handler is unavailable.", "warning");
        return;
      }
      runAsyncAction("Refreshing anchor-verified digests…", async () => {
        const msg = await handlers.refreshDigests!();
        doctorOutput = null;
        healthScroll = 0;
        notice = { text: msg, tone: "success" };
      });
      return;
    }
    if (item.id === "prune_orphans") {
      if (!handlers.pruneOrphans) {
        setNotice("Orphan prune handler is unavailable.", "warning");
        return;
      }
      runAsyncAction("Pruning orphaned cards…", async () => {
        const msg = await handlers.pruneOrphans!();
        doctorOutput = null;
        healthScroll = 0;
        notice = { text: msg, tone: "success" };
      });
      return;
    }
    if (item.id === "reindex") {
      runAsyncAction("Rebuilding SQLite index…", async () => {
        const msg = await handlers.runReindex();
        notice = { text: msg, tone: "success" };
      });
      return;
    }
    if (item.id === "init") {
      runAsyncAction("Scanning repo scripts & git history…", async () => {
        const msg = await handlers.runInit();
        notice = { text: msg, tone: "success" };
      });
      return;
    }
    if (item.id === "calibrate") {
      runAsyncAction("Running conformal calibration…", async () => {
        const msg = await handlers.runCalibrate();
        notice = {
          text: msg,
          tone: msg.startsWith("Calibrated") ? "success" : "warning",
        };
      });
    }
  };

  // --- Rendering helpers ---

  const buildCardDetailLines = (
    card: SavedMemoryRecord,
    colWidth: number,
  ): string[] => {
    const snap = handlers.getSnapshot();
    const lines: string[] = [];
    const statusBadge =
      card.auto_inject === 1
        ? safeFg(theme, "success", "● ACTIVE")
        : safeFg(theme, "warning", "○ MUTED");
    lines.push(
      `${safeBold(theme, safeFg(theme, "accent", card.topic_key))}  ${statusBadge}`,
    );
    lines.push(
      safeFg(
        theme,
        "muted",
        `[${card.scope}:${card.kind}]  used=${card.used_count}  ignored=${card.ignored_streak}  ${card.md_rel_display}`,
      ),
    );
    lines.push(safeBold(theme, safeFg(theme, "text", card.title)));
    lines.push(safeFg(theme, "borderMuted", "─".repeat(Math.max(8, colWidth))));

    for (const wl of wrapPlainText(card.content, colWidth)) {
      lines.push(safeFg(theme, "text", wl));
    }

    const health = getOrComputeCitationHealth(snap.repoRoot, card);
    if (card.citations && card.citations.length > 0) {
      lines.push("");
      lines.push(safeBold(theme, safeFg(theme, "mdHeading", "Citations")));
      for (const c of card.citations) {
        const isOrphan = health?.orphaned.includes(c.path);
        const isDrift = health?.drifted.includes(c.path);
        const badge = isOrphan
          ? safeFg(theme, "error", "✗ ORPHANED")
          : isDrift
            ? safeFg(theme, "warning", "⚠ DRIFTED")
            : safeFg(theme, "success", "✓ fresh");
        lines.push(
          truncateAnsi(
            `  ${badge}  ${safeFg(theme, "mdCode", c.path)}${c.anchor ? safeFg(theme, "dim", ` (${c.anchor.slice(0, 32)})`) : ""}`,
            colWidth,
          ),
        );
      }
    }

    if (card.paths && card.paths.length > 0) {
      lines.push(
        truncateAnsi(
          `${safeFg(theme, "muted", "Paths:   ")}${safeFg(theme, "mdCode", card.paths.join(", "))}`,
          colWidth,
        ),
      );
    }
    if (card.symbols.length > 0) {
      lines.push("");
      lines.push(
        truncateAnsi(
          `${safeFg(theme, "muted", "Symbols: ")}${safeFg(theme, "syntaxFunction", card.symbols.join(", "))}`,
          colWidth,
        ),
      );
    }
    if (card.links.length > 0) {
      lines.push(
        truncateAnsi(
          `${safeFg(theme, "muted", "Links:   ")}${safeFg(theme, "mdLink", card.links.join(", "))}`,
          colWidth,
        ),
      );
    }

    const l2Details = getOrReadCardDetails(card);
    if (l2Details) {
      lines.push("");
      lines.push(safeBold(theme, safeFg(theme, "mdHeading", "L2 Details")));
      for (const wl of wrapPlainText(l2Details, colWidth)) {
        lines.push(safeFg(theme, "toolOutput", wl));
      }
    }

    return lines;
  };

  const buildPendingDetailLines = (
    item: PendingLessonRecord,
    colWidth: number,
  ): string[] => {
    const lines: string[] = [];
    const kindColor =
      item.evidenceKind === "verified_fix" || item.evidenceKind === "verified_dead_end"
        ? "success"
        : "accent";
    const repeatSuffix =
      typeof item.repeatCount === "number" && item.repeatCount > 1
        ? ` ${safeBold(theme, safeFg(theme, "warning", `×${item.repeatCount}`))}`
        : "";
    lines.push(
      `${safeBold(theme, safeFg(theme, kindColor, `[${item.evidenceKind}]`))}${repeatSuffix} ${safeFg(theme, "muted", item.id)}`,
    );
    if (item.title) {
      lines.push(safeBold(theme, safeFg(theme, "text", item.title)));
    }
    lines.push(safeFg(theme, "borderMuted", "─".repeat(Math.max(8, colWidth))));
    const goalOrDirective =
      item.evidenceKind === "user_correction" && item.content
        ? item.content
        : item.userGoal;
    if (goalOrDirective) {
      lines.push(
        safeFg(
          theme,
          "muted",
          item.evidenceKind === "user_correction" ? "Directive:" : "Goal:",
        ),
      );
      for (const wl of wrapPlainText(goalOrDirective, colWidth)) {
        lines.push(`  ${wl}`);
      }
    }
    if (item.touchedFiles.length > 0) {
      lines.push("");
      lines.push(
        truncateAnsi(
          `${safeFg(theme, "muted", "Files: ")}${safeFg(theme, "mdCode", item.touchedFiles.join(", "))}`,
          colWidth,
        ),
      );
    }
    if (Array.isArray(item.paths) && item.paths.length > 0) {
      lines.push(
        truncateAnsi(
          `${safeFg(theme, "muted", "Paths: ")}${safeFg(theme, "mdCode", item.paths.join(", "))}`,
          colWidth,
        ),
      );
    }
    if (item.failedCommand) {
      lines.push(
        truncateAnsi(
          `${safeFg(theme, "error", "Failed: ")}${item.failedCommand}`,
          colWidth,
        ),
      );
    }
    if (item.passingCommand) {
      lines.push(
        truncateAnsi(
          `${safeFg(theme, "success", "Passed: ")}${item.passingCommand}`,
          colWidth,
        ),
      );
    }
    if (item.errorExcerpt) {
      lines.push("");
      lines.push(safeFg(theme, "muted", "Evidence / Excerpt:"));
      for (const wl of wrapPlainText(item.errorExcerpt, colWidth)) {
        lines.push(safeFg(theme, "toolOutput", `  ${wl}`));
      }
    }
    if (item.editExcerpt) {
      lines.push("");
      lines.push(safeFg(theme, "muted", "Edit Diff:"));
      for (const wl of wrapPlainText(item.editExcerpt, colWidth)) {
        lines.push(safeFg(theme, "toolOutput", `  ${wl}`));
      }
    }
    if (item.details && item.details.trim().length > 0) {
      lines.push("");
      lines.push(safeFg(theme, "muted", "Details:"));
      const preview =
        item.details.length > 600
          ? `${item.details.slice(0, 597).trimEnd()}...`
          : item.details;
      for (const wl of wrapPlainText(preview, colWidth)) {
        lines.push(safeFg(theme, "toolOutput", `  ${wl}`));
      }
    }
    const draft = synthesizePendingCardDraft(item);
    lines.push("");
    lines.push(
      safeBold(
        theme,
        safeFg(
          theme,
          "mdHeading",
          `Draft [${draft.kind}] ${draft.topicKey}${draft.needsManualFixDetail ? " (fill fix in editor)" : " (ready: press e)"}`,
        ),
      ),
    );
    for (const wl of wrapPlainText(draft.content, colWidth)) {
      lines.push(
        safeFg(
          theme,
          draft.needsManualFixDetail ? "warning" : "text",
          `  ${wl}`,
        ),
      );
    }
    return lines;
  };

  const buildHealthSummaryLines = (colWidth: number): string[] => {
    const snap = handlers.getSnapshot();
    const lines: string[] = [];
    const repoCount = allCards.filter((c) => c.scope === "repo").length;
    const globalCount = allCards.filter((c) => c.scope === "global").length;
    const mutedCount = allCards.filter((c) => c.auto_inject === 0).length;
    const modeColor =
      snap.effectiveMode === "enforce"
        ? "success"
        : snap.effectiveMode === "lexical"
          ? "accent"
          : snap.effectiveMode === "off"
            ? "dim"
            : "warning";

    lines.push(safeBold(theme, safeFg(theme, "mdHeading", "Runtime Status")));
    lines.push(
      `  Mode:        ${safeBold(theme, safeFg(theme, modeColor, snap.effectiveMode.toUpperCase()))} ${safeFg(theme, "muted", "(configured: ")}${safeBold(theme, safeFg(theme, "text", snap.config.mode.toUpperCase()))}${safeFg(theme, "muted", ")")}`,
    );
    lines.push(
      `  Cards:       ${allCards.length} total (${repoCount} repo, ${globalCount} global, ${mutedCount} muted)`,
    );
    lines.push(
      `  Limits:      maxInject=${snap.config.maxInject}, stage1=${snap.config.stage1Limit}, alpha=${snap.config.alpha}`,
    );
    lines.push(
      `  Handoff:     ${handoffExists ? safeFg(theme, "warning", "pending (.pi/handoff.md)") : safeFg(theme, "dim", "none")}`,
    );
    lines.push("");
    lines.push(safeBold(theme, safeFg(theme, "mdHeading", "Calibration")));
    if (snap.calibration) {
      const schemaOk = snap.calibration.promptSchemaHash === PROMPT_SCHEMA_HASH;
      lines.push(
        `  Model:       ${snap.calibration.provider}/${snap.calibration.model}`,
      );
      lines.push(
        `  Quality:     AUROC=${snap.calibration.auroc.toFixed(4)}  riskBound=${snap.calibration.conformalTurnRiskBound.toFixed(4)}`,
      );
      lines.push(
        `  Thresholds:  gate>=${snap.calibration.gateThreshold.toFixed(3)}  cand>=${snap.calibration.candidateThreshold.toFixed(3)}`,
      );
      lines.push(
        `  Schema:      ${schemaOk ? safeFg(theme, "success", "✓ match") : safeFg(theme, "error", "✗ MISMATCH (recalibrate)")}`,
      );
    } else if (snap.effectiveMode === "lexical") {
      lines.push(
        safeFg(
          theme,
          "accent",
          snap.config.mode === "enforce"
            ? "  LEXICAL 0-RPC mode (auto: no classifier configured) — no classifier calibration required."
            : "  LEXICAL 0-RPC mode — no classifier calibration required.",
        ),
      );
    } else {
      lines.push(
        safeFg(
          theme,
          "warning",
          "  Uncalibrated — running in shadow observe mode until calibrated (or run /memrec mode lexical).",
        ),
      );
    }

    if (doctorOutput) {
      lines.push("");
      lines.push(safeBold(theme, safeFg(theme, "mdHeading", reportTitle)));
      lines.push(safeFg(theme, "borderMuted", "─".repeat(Math.max(8, colWidth))));
      for (const wl of wrapPlainText(doctorOutput, colWidth)) {
        const tone =
          wl.includes("CONTRADICTION") ||
          wl.includes("Orphaned") ||
          wl.includes("Drifted")
            ? "warning"
            : "toolOutput";
        lines.push(safeFg(theme, tone, wl));
      }
    }

    return lines;
  };

  const renderFrame = (width: number): string[] => {
    const safeW = Math.max(44, width);
    const innerW = safeW - 4; // "│ " + content + " │"
    const bodyHeight = 16;
    const snap = handlers.getSnapshot();

    const frameTop = (titleText: string): string => {
      const bar = ` ${titleText} `;
      const barW = visibleWidth(bar);
      const rem = Math.max(2, safeW - 2 - barW);
      const leftDashes = 1;
      const rightDashes = Math.max(0, rem - leftDashes);
      return (
        safeFg(theme, "borderAccent", "╭" + "─".repeat(leftDashes)) +
        bar +
        safeFg(theme, "borderAccent", "─".repeat(rightDashes) + "╮")
      );
    };

    const frameRow = (content: string): string =>
      `${safeFg(theme, "border", "│")} ${padToWidth(content, innerW)} ${safeFg(theme, "border", "│")}`;

    const frameDivider = (): string =>
      safeFg(theme, "borderMuted", `├${"─".repeat(Math.max(1, safeW - 2))}┤`);

    const frameBottom = (): string =>
      safeFg(theme, "border", `╰${"─".repeat(Math.max(1, safeW - 2))}╯`);

    const modeBadge =
      snap.effectiveMode === "enforce"
        ? safeBold(theme, safeFg(theme, "success", "● ENFORCE"))
        : snap.effectiveMode === "lexical"
          ? safeBold(theme, safeFg(theme, "accent", "◆ LEXICAL"))
          : snap.effectiveMode === "off"
            ? safeBold(theme, safeFg(theme, "dim", "○ OFF"))
            : safeBold(theme, safeFg(theme, "warning", "◐ OBSERVE"));
    const headerTitle = `${safeBold(theme, safeFg(theme, "accent", "memrec"))} ${safeFg(theme, "dim", "·")} ${modeBadge}`;

    const tabLabel = (id: MemoryPanelTab, num: string, text: string): string => {
      const label = ` [${num}] ${text} `;
      return activeTab === id
        ? safeBg(theme, "selectedBg", safeBold(theme, safeFg(theme, "accent", label)))
        : safeFg(theme, "muted", label);
    };
    const tabsLine = [
      tabLabel("cards", "1", `Cards (${allCards.length})`),
      tabLabel("pending", "2", `Pending (${pendingLessons.length})`),
      tabLabel("health", "3", "Health & Mode"),
    ].join(" ");

    const out: string[] = [];
    out.push(frameTop(headerTitle));
    out.push(frameRow(tabsLine));
    out.push(frameDivider());

    const split = innerW >= 82 && !cardDetailExpanded;
    const leftW = split ? Math.floor(innerW * 0.42) : innerW;
    const rightW = split ? innerW - leftW - 3 : innerW; // " │ "

    const renderColumns = (leftLines: string[], rightLines: string[]): void => {
      if (split) {
        const sep = safeFg(theme, "borderMuted", " │ ");
        for (let r = 0; r < bodyHeight; r += 1) {
          const l = padToWidth(leftLines[r] ?? "", leftW);
          const ri = padToWidth(rightLines[r] ?? "", rightW);
          out.push(frameRow(`${l}${sep}${ri}`));
        }
      } else {
        const topH = Math.floor(bodyHeight * 0.45);
        for (let r = 0; r < topH; r += 1) {
          out.push(frameRow(leftLines[r] ?? ""));
        }
        if (topH > 0) {
          out.push(frameDivider());
        }
        const remH = bodyHeight - (topH > 0 ? topH + 1 : 0);
        for (let r = 0; r < remH; r += 1) {
          out.push(frameRow(rightLines[r] ?? ""));
        }
      }
    };

    const sliceCenteredWindow = <T>(items: readonly T[], selectedIdx: number, rows: number) => {
      const start = Math.max(0, Math.min(selectedIdx - Math.floor(rows / 2), items.length - rows));
      return { start, visible: items.slice(start, start + rows) };
    };
    const clampScrollSlice = (lines: readonly string[], scroll: number, viewH: number) => {
      const clamped = Math.max(0, Math.min(scroll, Math.max(0, lines.length - viewH)));
      return { scroll: clamped, visible: lines.slice(clamped, clamped + viewH) };
    };
    const listRows = split ? bodyHeight : Math.max(4, Math.floor(bodyHeight * 0.45));

    if (activeTab === "cards") {
      const filtered = getFilteredCards();
      const filterLabel = safeFg(theme, "accent", filterMode.toUpperCase());
      const searchCursor = searchFocused ? safeFg(theme, "accent", "▌") : "";
      const searchDisplay = searchFocused
        ? `${safeFg(theme, "accent", "Search:")} ${searchQuery}${searchCursor}`
        : searchQuery
          ? `${safeFg(theme, "muted", "Filter:")} ${safeFg(theme, "text", searchQuery)} ${safeFg(theme, "dim", "(/ edit, Esc clear)")}`
          : safeFg(theme, "dim", "Press / to filter cards…");
      out.push(
        frameRow(
          `${searchDisplay}   ${safeFg(theme, "muted", "Scope:")} ${filterLabel} ${safeFg(theme, "dim", "(f)")}`,
        ),
      );
      out.push(frameDivider());

      const leftLines: string[] = [];
      if (filtered.length === 0) {
        leftLines.push(
          safeFg(
            theme,
            "muted",
            allCards.length === 0
              ? "No memories stored yet."
              : "No cards match current filter.",
          ),
        );
        if (allCards.length === 0) {
          leftLines.push(
            safeFg(theme, "dim", "Tip: switch to [2] Pending or run Init in [3] Health."),
          );
        }
      } else {
        const { start, visible } = sliceCenteredWindow(filtered, cardIndex, listRows);
        visible.forEach((c, offset) => {
          const idx = start + offset;
          const selected = idx === cardIndex;
          const health = getOrComputeCitationHealth(snap.repoRoot, c);
          const flag =
            health?.status === "orphaned"
              ? safeFg(theme, "error", "✗")
              : health?.status === "drifted"
                ? safeFg(theme, "warning", "⚠")
                : c.auto_inject === 0
                  ? safeFg(theme, "dim", "○")
                  : safeFg(theme, "success", "●");
          const prefix = selected ? safeFg(theme, "accent", "▸ ") : "  ";
          const scopeTag = c.scope === "global" ? "G" : "R";
          const line = `${prefix}${flag} ${safeFg(theme, "dim", `[${scopeTag}]`)} ${selected ? safeBold(theme, c.topic_key) : c.topic_key} ${safeFg(theme, "dim", `(${c.used_count})`)}`;
          leftLines.push(
            selected ? safeBg(theme, "selectedBg", padToWidth(line, leftW)) : line,
          );
        });
      }

      const selectedCard = filtered[cardIndex];
      const detailAll = selectedCard
        ? buildCardDetailLines(selectedCard, cardDetailExpanded ? innerW : rightW)
        : [safeFg(theme, "muted", "Select a card to inspect its L1/L2 details and citation health.")];
      const viewH = split || cardDetailExpanded ? bodyHeight : Math.max(4, bodyHeight - listRows - 1);
      const sliced = clampScrollSlice(detailAll, detailScroll, viewH);
      detailScroll = sliced.scroll;
      const rightLines = sliced.visible;

      if (cardDetailExpanded) {
        for (let r = 0; r < bodyHeight; r += 1) {
          out.push(frameRow(rightLines[r] ?? ""));
        }
      } else {
        renderColumns(leftLines, rightLines);
      }
    } else if (activeTab === "pending") {
      const filteredPending = getFilteredPendingLessons();
      const pendingFilterLabel = safeFg(
        theme,
        "accent",
        pendingFilterMode.toUpperCase(),
      );
      out.push(
        frameRow(
          `${safeFg(theme, "muted", "Filter:")} ${pendingFilterLabel} ${safeFg(theme, "dim", "(f)")}   ${safeFg(theme, "dim", `Showing ${filteredPending.length}/${pendingLessons.length}`)}`,
        ),
      );
      out.push(frameDivider());

      const leftLines: string[] = [];
      if (filteredPending.length === 0) {
        leftLines.push(
          safeFg(
            theme,
            "muted",
            pendingLessons.length === 0
              ? "No pending lessons awaiting review."
              : "No pending lessons match current filter.",
          ),
        );
        if (pendingLessons.length === 0) {
          leftLines.push(safeFg(theme, "dim", "Press i to run /memrec init on this repo."));
        }
      } else {
        const { start, visible } = sliceCenteredWindow(
          filteredPending,
          pendingIndex,
          listRows,
        );
        visible.forEach((item, offset) => {
          const idx = start + offset;
          const selected = idx === pendingIndex;
          const prefix = selected ? safeFg(theme, "accent", "▸ ") : "  ";
          const badge =
            item.evidenceKind === "verified_fix"
              ? safeFg(theme, "success", "FIX")
              : item.evidenceKind === "verified_dead_end"
                ? safeFg(theme, "warning", "DEAD")
                : item.evidenceKind === "init_runner_script"
                  ? safeFg(theme, "accent", "RUN")
                  : item.evidenceKind === "init_claude_rule"
                    ? safeFg(theme, "accent", "RULE")
                    : item.evidenceKind === "user_correction"
                      ? safeFg(theme, "accent", "USER")
                      : safeFg(theme, "muted", "GIT");
          const baseLabel = item.title || item.userGoal || item.errorExcerpt || item.id;
          const repeatTag =
            typeof item.repeatCount === "number" && item.repeatCount > 1
              ? ` (×${item.repeatCount})`
              : "";
          const line = `${prefix}[${badge}]${repeatTag} ${selected ? safeBold(theme, baseLabel) : baseLabel}`;
          leftLines.push(
            selected ? safeBg(theme, "selectedBg", padToWidth(line, leftW)) : line,
          );
        });
      }

      const selectedLesson = filteredPending[pendingIndex];
      const detailAll = selectedLesson
        ? buildPendingDetailLines(selectedLesson, rightW)
        : [safeFg(theme, "muted", "Staged execution-verified lessons and /memrec init candidates appear here.")];
      const viewH = split ? bodyHeight : Math.max(4, bodyHeight - listRows - 1);
      const sliced = clampScrollSlice(detailAll, detailScroll, viewH);
      detailScroll = sliced.scroll;
      renderColumns(leftLines, sliced.visible);
    } else {
      // Health & Mode tab
      const actions = getHealthActions();
      const leftLines: string[] = [];
      actions.forEach((act, idx) => {
        const selected = idx === healthIndex;
        const isCurrentMode = act.id === `mode_${snap.config.mode}`;
        const prefix = selected ? safeFg(theme, "accent", "▸ ") : "  ";
        const line = `${prefix}${selected || isCurrentMode ? safeBold(theme, act.label) : act.label}`;
        leftLines.push(
          selected ? safeBg(theme, "selectedBg", padToWidth(line, leftW)) : line,
        );
        if (selected) {
          leftLines.push(safeFg(theme, "dim", `    ${act.description}`));
        }
      });

      const summaryAll = buildHealthSummaryLines(rightW);
      const viewH = split ? bodyHeight : Math.max(4, bodyHeight - listRows - 1);
      const sliced = clampScrollSlice(summaryAll, healthScroll, viewH);
      healthScroll = sliced.scroll;
      renderColumns(leftLines, sliced.visible);
    }

    // Status / Confirm / Busy banner
    out.push(frameDivider());
    if (busyMessage) {
      out.push(frameRow(safeFg(theme, "accent", `⏳ ${busyMessage}`)));
    } else if (confirmState) {
      let prompt = "";
      if (confirmState.kind === "forget_card") {
        prompt = `Delete card "${confirmState.card.topic_key}" from disk & SQLite?`;
      } else if (confirmState.kind === "force_promote") {
        prompt = `"${confirmState.card.topic_key}" has used_count=${confirmState.card.used_count} (<3). Force promote to Skill?`;
      } else if (confirmState.kind === "clear_pending") {
        prompt = `Clear all ${confirmState.count} pending lesson(s)?`;
      } else if (confirmState.kind === "clear_handoff") {
        prompt = "Delete pending session handoff (.pi/handoff.md)?";
      }
      out.push(
        frameRow(
          `${safeBold(theme, safeFg(theme, "warning", `⚠ ${prompt}`))}  ${safeFg(theme, "text", "[y] Confirm  [n/Esc] Cancel")}`,
        ),
      );
    } else if (notice) {
      const toneToken =
        notice.tone === "error"
          ? "error"
          : notice.tone === "warning"
            ? "warning"
            : notice.tone === "success"
              ? "success"
              : "accent";
      out.push(frameRow(safeFg(theme, toneToken, notice.text)));
    } else {
      const hint =
        activeTab === "cards"
          ? "↑↓ Select  Tab Switch  / Filter  f Scope  Enter Expand  m Mute  e Edit  p Promote  d Delete  J/K Scroll  q Close"
          : activeTab === "pending"
            ? "↑↓ Select  Tab Switch  f Filter  e Edit/Save  c/Enter Curate  a Curate batch  x Dismiss  C Clear all  i Init  J/K Scroll  q Close"
            : "↑↓ Action  Enter Run  Tab Switch  J/K Scroll report  q/Esc Close";
      out.push(frameRow(safeFg(theme, "dim", hint)));
    }

    out.push(frameBottom());
    return out;
  };

  const switchTab = (next: MemoryPanelTab): void => {
    if (activeTab !== next) {
      activeTab = next;
      searchFocused = false;
      cardDetailExpanded = false;
      detailScroll = 0;
      healthScroll = 0;
      confirmState = null;
      refreshData();
    }
  };

  const cycleTab = (delta: 1 | -1): void => {
    const order: readonly MemoryPanelTab[] = ["cards", "pending", "health"];
    const idx = order.indexOf(activeTab);
    const next = order[(idx + delta + order.length) % order.length]!;
    switchTab(next);
  };

  return {
    render(width: number): string[] {
      if (cachedLines && cachedWidth === width) return cachedLines;
      cachedWidth = width;
      cachedLines = renderFrame(width).map((line) =>
        width >= 0 && visibleWidth(line) > width ? truncateAnsi(line, width) : line,
      );
      return cachedLines;
    },

    handleInput(data: string): void {
      if (busyMessage) {
        if (
          data === "\x03" ||
          keyMatches(keybindings, data, "tui.select.cancel", ["\x1b"])
        ) {
          closePanel({ type: "close" });
        }
        return;
      }

      // 1. Inline confirmation modal takes precedence
      if (confirmState) {
        if (data === "y" || data === "Y" || keyMatches(keybindings, data, "tui.select.confirm", ["\r", "\n"])) {
          executeConfirm();
          return;
        }
        if (
          data === "n" ||
          data === "N" ||
          keyMatches(keybindings, data, "tui.select.cancel", ["\x1b"])
        ) {
          confirmState = null;
          setNotice("Cancelled.", "info");
          return;
        }
        return;
      }

      // 2. Search bar input capture on Cards tab
      if (activeTab === "cards" && searchFocused) {
        if (
          keyMatches(keybindings, data, "tui.select.cancel", ["\x1b"]) ||
          keyMatches(keybindings, data, "tui.select.confirm", ["\r", "\n"])
        ) {
          searchFocused = false;
          invalidate();
          tui.requestRender();
          return;
        }
        if (data === "\x7f" || data === "\b") {
          searchQuery = Array.from(searchQuery).slice(0, -1).join("");
          cardIndex = 0;
          detailScroll = 0;
          invalidate();
          tui.requestRender();
          return;
        }
        if (data === "\x15") {
          // Ctrl+U clears search
          searchQuery = "";
          cardIndex = 0;
          detailScroll = 0;
          invalidate();
          tui.requestRender();
          return;
        }
        // Printable characters
        if (data.length >= 1 && !data.startsWith("\x1b") && data.charCodeAt(0) >= 0x20) {
          searchQuery += data;
          cardIndex = 0;
          detailScroll = 0;
          invalidate();
          tui.requestRender();
          return;
        }
        return;
      }

      // 3. Global close / tab switching
      if (
        data === "q" ||
        data === "\x03" ||
        keyMatches(keybindings, data, "tui.select.cancel", ["\x1b"])
      ) {
        if (activeTab === "cards" && cardDetailExpanded && data === "\x1b") {
          cardDetailExpanded = false;
          invalidate();
          tui.requestRender();
          return;
        }
        if (activeTab === "cards" && searchQuery.length > 0 && data === "\x1b") {
          searchQuery = "";
          cardIndex = 0;
          invalidate();
          tui.requestRender();
          return;
        }
        closePanel({ type: "close" });
        return;
      }

      if (data === "\t") {
        cycleTab(1);
        tui.requestRender();
        return;
      }
      if (data === "\x1b[Z") {
        cycleTab(-1);
        tui.requestRender();
        return;
      }
      if (data === "1") {
        switchTab("cards");
        tui.requestRender();
        return;
      }
      if (data === "2") {
        switchTab("pending");
        tui.requestRender();
        return;
      }
      if (data === "3") {
        switchTab("health");
        tui.requestRender();
        return;
      }

      // 4. Scroll detail pane (J/K or PgUp/PgDn)
      if (data === "J" || data === "\x1b[6~") {
        if (activeTab === "health") {
          healthScroll += 4;
        } else {
          detailScroll += 4;
        }
        invalidate();
        tui.requestRender();
        return;
      }
      if (data === "K" || data === "\x1b[5~") {
        if (activeTab === "health") {
          healthScroll = Math.max(0, healthScroll - 4);
        } else {
          detailScroll = Math.max(0, detailScroll - 4);
        }
        invalidate();
        tui.requestRender();
        return;
      }

      const isUp =
        data === "k" || keyMatches(keybindings, data, "tui.select.up", ["\x1b[A"]);
      const isDown =
        data === "j" || keyMatches(keybindings, data, "tui.select.down", ["\x1b[B"]);
      const isConfirm = keyMatches(keybindings, data, "tui.select.confirm", [
        "\r",
        "\n",
      ]);

      // 5. Per-tab navigation & actions
      if (activeTab === "cards") {
        const filtered = getFilteredCards();
        if (isUp && filtered.length > 0) {
          cardIndex = (cardIndex - 1 + filtered.length) % filtered.length;
          detailScroll = 0;
          invalidate();
          tui.requestRender();
          return;
        }
        if (isDown && filtered.length > 0) {
          cardIndex = (cardIndex + 1) % filtered.length;
          detailScroll = 0;
          invalidate();
          tui.requestRender();
          return;
        }
        if (data === "/") {
          searchFocused = true;
          cardDetailExpanded = false;
          invalidate();
          tui.requestRender();
          return;
        }
        if (data === "f" || data === "F") {
          const nextIdx =
            (CARD_FILTER_ORDER.indexOf(filterMode) + 1) % CARD_FILTER_ORDER.length;
          filterMode = CARD_FILTER_ORDER[nextIdx]!;
          params.onFilterChange?.({
            cardFilter: filterMode,
            pendingFilter: pendingFilterMode,
          });
          cardIndex = 0;
          detailScroll = 0;
          invalidate();
          tui.requestRender();
          return;
        }
        if (isConfirm && filtered.length > 0) {
          cardDetailExpanded = !cardDetailExpanded;
          detailScroll = 0;
          invalidate();
          tui.requestRender();
          return;
        }

        const selected = filtered[cardIndex];
        if (!selected) return;

        if (data === "m" || data === "M") {
          const snap = handlers.getSnapshot();
          if (!snap.db) return;
          const nextAuto = selected.auto_inject === 0;
          const updated = setMemoryAutoInject(snap.db, {
            repoId: snap.repoId,
            id: selected.id,
            autoInject: nextAuto,
          });
          refreshData(selected.id);
          handlers.updateStatus();
          if (updated) {
            setNotice(
              `${updated.topic_key} -> ${nextAuto ? "ACTIVE (auto_inject=true)" : "MUTED (auto_inject=false)"}`,
              "success",
            );
          }
          return;
        }
        if (data === "e" || data === "E") {
          closePanel({
            type: "edit_card",
            cardId: selected.id,
            topicKey: selected.topic_key,
            scope: selected.scope,
            mdAbsPath: selected.md_abs_path,
          });
          return;
        }
        if (data === "p" || data === "P") {
          if (selected.used_count < 3) {
            confirmState = { kind: "force_promote", card: selected };
            invalidate();
            tui.requestRender();
            return;
          }
          const res = handlers.promoteCard(
            selected.topic_key,
            selected.scope,
            false,
          );
          refreshData(selected.id);
          handlers.updateStatus();
          if (res.ok) {
            setNotice(
              `Promoted "${selected.topic_key}" -> ${res.skillRelPath} (card muted)`,
              "success",
            );
          } else {
            setNotice(res.reason ?? "Promotion failed.", "error");
          }
          return;
        }
        if (data === "d" || data === "x") {
          confirmState = { kind: "forget_card", card: selected };
          invalidate();
          tui.requestRender();
          return;
        }
        return;
      }

      if (activeTab === "pending") {
        const filteredPending = getFilteredPendingLessons();
        if (isUp && filteredPending.length > 0) {
          pendingIndex =
            (pendingIndex - 1 + filteredPending.length) % filteredPending.length;
          detailScroll = 0;
          invalidate();
          tui.requestRender();
          return;
        }
        if (isDown && filteredPending.length > 0) {
          pendingIndex = (pendingIndex + 1) % filteredPending.length;
          detailScroll = 0;
          invalidate();
          tui.requestRender();
          return;
        }
        if (data === "f" || data === "F") {
          const nextIdx =
            (PENDING_FILTER_ORDER.indexOf(pendingFilterMode) + 1) %
            PENDING_FILTER_ORDER.length;
          pendingFilterMode = PENDING_FILTER_ORDER[nextIdx]!;
          params.onFilterChange?.({
            cardFilter: filterMode,
            pendingFilter: pendingFilterMode,
          });
          pendingIndex = 0;
          detailScroll = 0;
          invalidate();
          tui.requestRender();
          return;
        }
        if (data === "i" || data === "I") {
          runAsyncAction("Scanning repo scripts & git history…", async () => {
            const msg = await handlers.runInit();
            notice = { text: msg, tone: "success" };
          });
          return;
        }
        if (data === "C" && pendingLessons.length > 0) {
          confirmState = { kind: "clear_pending", count: pendingLessons.length };
          invalidate();
          tui.requestRender();
          return;
        }
        if (data === "a" && filteredPending.length > 0) {
          closePanel(
            pendingFilterMode === "all"
              ? { type: "curate_lessons", ids: [], limit: 5 }
              : {
                  type: "curate_lessons",
                  ids: filteredPending.slice(0, 5).map((p) => p.id),
                },
          );
          return;
        }
        const selected = filteredPending[pendingIndex];
        if (!selected) return;

        if (data === "e" || data === "E") {
          closePanel({ type: "promote_pending", lessonId: selected.id });
          return;
        }
        if (isConfirm || data === "c") {
          closePanel({ type: "curate_lessons", ids: [selected.id] });
          return;
        }
        if (data === "x" || data === "d") {
          const snap = handlers.getSnapshot();
          const storeRoot = snap.storeRoot ?? snap.repoRoot;
          let remainingCount = 0;
          updatePendingLessons(storeRoot, (current) => {
            const remaining = current.filter((p) => p.id !== selected.id);
            remainingCount = remaining.length;
            return remaining.length === current.length ? null : remaining;
          });
          refreshData();
          handlers.updateStatus();
          setNotice(
            `Dismissed "${selected.id}" (${remainingCount} remaining).`,
            "info",
          );
          return;
        }
        return;
      }

      // Health & Mode tab
      const actions = getHealthActions();
      if (isUp && actions.length > 0) {
        healthIndex = (healthIndex - 1 + actions.length) % actions.length;
        invalidate();
        tui.requestRender();
        return;
      }
      if (isDown && actions.length > 0) {
        healthIndex = (healthIndex + 1) % actions.length;
        invalidate();
        tui.requestRender();
        return;
      }
      if (isConfirm && actions[healthIndex]) {
        executeHealthAction(actions[healthIndex]!);
        return;
      }
    },

    invalidate,
  };
}

/**
 * Opens the interactive `/memrec` overlay panel and handles loop-back actions
 * (such as editing a card or promoting a pending lesson in Pi's multi-line editor and returning to the panel).
 */
export async function runMemoryPanelSession(
  opts: MemoryPanelOptions,
): Promise<{ curateIds?: string[]; curateBatchLimit?: number }> {
  let currentTab: MemoryPanelTab = opts.initialTab ?? "cards";
  let cardFilter: CardFilterMode = "all";
  let pendingFilter: PendingFilterMode = "all";
  let selectedCardId = opts.initialSelectedCardId;
  let pendingNotice = opts.initialNotice;
  let doctorText = opts.initialDoctorText;
  let doctorTitle = opts.initialDoctorTitle;

  while (true) {
    const result = await opts.ctx.ui.custom<MemoryPanelActionResult>(
      (tui, theme, keybindings, done) =>
        createMemoryPanelComponent({
          tui,
          theme,
          keybindings,
          handlers: opts.handlers,
          done,
          initialTab: currentTab,
          initialCardFilter: cardFilter,
          initialPendingFilter: pendingFilter,
          onFilterChange: (filters) => {
            cardFilter = filters.cardFilter;
            pendingFilter = filters.pendingFilter;
          },
          initialSelectedCardId: selectedCardId,
          initialNotice: pendingNotice,
          initialDoctorText: doctorText,
          initialDoctorTitle: doctorTitle,
        }),
      {
        overlay: true,
        overlayOptions: {
          width: "90%",
          minWidth: 64,
          maxHeight: "88%",
          anchor: "center",
        },
        blocked: {
          kind: "question",
          message: "memrec",
        },
      },
    );

    if (!result || result.type === "close") {
      return {};
    }

    if (result.type === "curate_lessons") {
      return result.ids.length > 0
        ? { curateIds: result.ids }
        : { curateBatchLimit: result.limit ?? 5 };
    }

    if (result.type === "promote_pending") {
      currentTab = "pending";
      pendingNotice = undefined;
      doctorText = undefined;
      doctorTitle = undefined;
      try {
        const snap = opts.handlers.getSnapshot();
        const storeRoot = snap.storeRoot ?? snap.repoRoot;
        const lesson = readPendingLessons(storeRoot).find(
          (p) => p.id === result.lessonId,
        );
        if (!lesson) {
          pendingNotice = {
            text: `Pending lesson "${result.lessonId}" was already removed.`,
            tone: "warning",
          };
          continue;
        }
        const synthesized = synthesizePendingCardDraft(lesson);
        const { citations: initialCitations, paths: initialPaths } =
          resolvePendingLessonCitationsAndPaths(
            snap.repoRoot,
            lesson,
            synthesized.omitTouchedFileCitations,
          );
        let draft = serializeMemoryMarkdown({
          topic_key: synthesized.topicKey,
          scope: "repo",
          kind: synthesized.kind,
          title: synthesized.title,
          content: synthesized.content,
          details: lesson.details ?? "",
          symbols: synthesized.symbols ?? [],
          links: [],
          citations: initialCitations,
          ...(initialPaths.length > 0 ? { paths: initialPaths } : {}),
          auto_inject: true,
          updated_at: Date.now(),
        });
        while (true) {
          const edited = await opts.ctx.ui.editor(
            `Promote pending lesson: ${synthesized.topicKey}`,
            draft,
          );
          if (edited === undefined) {
            pendingNotice = { text: "Promotion cancelled.", tone: "info" };
            break;
          }
          const saveRes = await opts.handlers.promotePendingDraft({
            lessonId: result.lessonId,
            editedText: edited,
          });
          if (saveRes.ok) {
            opts.handlers.updateStatus();
            pendingNotice = {
              text: `Promoted & saved "${saveRes.topicKey}".`,
              tone: "success",
            };
            break;
          }
          const canRetry = typeof opts.ctx.ui.confirm === "function";
          if (canRetry) {
            const retry = await opts.ctx.ui.confirm(
              "Memory validation failed — keep editing?",
              saveRes.error,
            );
            if (retry) {
              draft = edited;
              continue;
            }
          }
          pendingNotice = {
            text: `Promotion rejected: ${saveRes.error}`,
            tone: "error",
          };
          break;
        }
      } catch (err) {
        pendingNotice = {
          text: `Promotion failed: ${err instanceof Error ? err.message : String(err)}`,
          tone: "error",
        };
      }
      continue;
    }

    if (result.type === "edit_card") {
      currentTab = "cards";
      selectedCardId = result.cardId;
      pendingNotice = undefined;
      doctorText = undefined;
      doctorTitle = undefined;
      try {
        if (!fs.existsSync(result.mdAbsPath)) {
          pendingNotice = {
            text: `File missing on disk: ${result.mdAbsPath}`,
            tone: "error",
          };
          continue;
        }
        const original = fs.readFileSync(result.mdAbsPath, "utf8");
        let draft = original;
        while (true) {
          const edited = await opts.ctx.ui.editor(
            `Edit memory: ${result.topicKey}`,
            draft,
          );
          if (edited === undefined || edited === original) {
            pendingNotice = { text: "Edit cancelled (no changes).", tone: "info" };
            break;
          }
          const saveRes = await opts.handlers.saveEditedCard({
            cardId: result.cardId,
            topicKey: result.topicKey,
            scope: result.scope,
            editedText: edited,
          });
          if (saveRes.ok) {
            selectedCardId = saveRes.savedId;
            opts.handlers.updateStatus();
            pendingNotice = {
              text: `Saved & synced "${saveRes.topicKey}".`,
              tone: "success",
            };
            break;
          }
          const canRetry = typeof opts.ctx.ui.confirm === "function";
          if (canRetry) {
            const retry = await opts.ctx.ui.confirm(
              "Memory validation failed — keep editing?",
              saveRes.error,
            );
            if (retry) {
              draft = edited;
              continue;
            }
          }
          pendingNotice = {
            text: `Edit rejected: ${saveRes.error}`,
            tone: "error",
          };
          break;
        }
      } catch (err) {
        pendingNotice = {
          text: `Edit failed: ${err instanceof Error ? err.message : String(err)}`,
          tone: "error",
        };
      }
    }
  }
}
