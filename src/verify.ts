import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

const MAX_CITATION_FILE_BYTES = 2 * 1024 * 1024;
const MAX_CITATION_ANCHOR_CHARS = 120;
const MAX_DRIFT_EXCERPT_CHARS = 140;
export const STALE_CITATION_PREFIX =
  "[STALE WARNING - CITED FILE CHANGED; VERIFY LIVE CODE]";

export interface MemoryCitation {
  path: string;
  sha256: string;
  anchor?: string;
}

export interface CitationInput {
  path: string;
  anchor?: string;
}

type CitationStatus =
  | "no_citations"
  | "orphaned_path"
  | "drifted_anchor"
  | "verified_fresh";

interface CitationCheckDetail {
  path: string;
  status: "fresh" | "drifted" | "missing";
  expectedSha256: string;
  actualSha256?: string;
  anchorMatched?: boolean;
  liveExcerpt?: string;
}

interface CitationVerificationResult {
  status: CitationStatus;
  details: CitationCheckDetail[];
  driftedPaths: string[];
  driftedExcerpts: Array<{ path: string; liveExcerpt: string }>;
  missingPaths: string[];
}

export function normalizePosixPath(filePath: string): string {
  return filePath
    .trim()
    .replaceAll("\\", "/")
    .replace(/^(?:\.\/)+/, "")
    .replace(/\/\.(?=\/|$)/g, "")
    .replace(/\/{2,}/g, "/");
}

const SENSITIVE_BASENAME_EXACT_PATTERN = [
  "(?:\\.env[\\w.-]*|[\\w.-]+\\.env(?:\\.[\\w.-]*)?)",
  "[\\w.-]+\\.(?:pem|key|p12|pfx)",
  "id_(?:rsa|ed25519|ecdsa|dsa)(?:\\.pub)?",
  "[\\w.-]*\\.(?:npmrc|pypirc|netrc|pgpass)",
  "[\\w.-]*auth\\.json[\\w.-]*",
  "[\\w.-]*credentials[\\w.-]*\\.[A-Za-z0-9]+",
  "[\\w.-]*secret[\\w.-]*\\.(?:json|ya?ml|toml|env)",
].join("|");

const SENSITIVE_BASENAME_RE = new RegExp(
  `^(?:${SENSITIVE_BASENAME_EXACT_PATTERN})$`,
  "i",
);

export function isSensitiveFilePath(filePath: string): boolean {
  const normalized = normalizePosixPath(filePath).toLowerCase();
  if (!normalized) return false;
  const segments = normalized.split("/").filter(Boolean);
  const base = segments.at(-1) ?? "";
  if (!base) return false;

  if (SENSITIVE_BASENAME_RE.test(base)) {
    return true;
  }
  if (
    segments.some(
      (seg) => seg.includes("credentials") || seg.includes("auth.json"),
    )
  ) {
    return true;
  }
  return false;
}

export function normalizeRepoRelativePath(
  repoRoot: string,
  filePath: string,
): string | null {
  const trimmed = filePath.trim();
  if (!trimmed || /^[A-Za-z]:(?![\\/])/.test(trimmed)) return null;
  const resolvedRoot = path.resolve(repoRoot);
  const candidateAbs = path.isAbsolute(trimmed)
    ? path.resolve(trimmed)
    : path.resolve(resolvedRoot, trimmed);
  let rel = path.relative(resolvedRoot, candidateAbs);
  if (
    !rel ||
    rel === "." ||
    rel === ".." ||
    rel.startsWith(`..${path.sep}`) ||
    path.isAbsolute(rel)
  ) {
    if (path.isAbsolute(trimmed)) {
      const realRoot = getCachedRealRoot(resolvedRoot);
      const realAbs = safeRealpath(candidateAbs);
      if (realRoot && realAbs) {
        rel = path.relative(realRoot, realAbs);
      }
    }
    if (
      !rel ||
      rel === "." ||
      rel === ".." ||
      rel.startsWith(`..${path.sep}`) ||
      path.isAbsolute(rel)
    ) {
      return null;
    }
  }
  return normalizePosixPath(rel);
}

function sha256Hex(buffer: Buffer): string {
  return crypto.createHash("sha256").update(buffer).digest("hex");
}

const REAL_ROOT_CACHE = new Map<string, string>();
const MAX_REAL_ROOT_CACHE = 64;

function safeRealpath(targetPath: string): string | null {
  try {
    return fs.realpathSync(targetPath);
  } catch {
    return null;
  }
}

function getCachedRealRoot(resolvedRoot: string): string | null {
  const cached = REAL_ROOT_CACHE.get(resolvedRoot);
  if (cached !== undefined) return cached;
  const real = safeRealpath(resolvedRoot);
  if (!real) return null;
  if (REAL_ROOT_CACHE.size >= MAX_REAL_ROOT_CACHE) {
    REAL_ROOT_CACHE.clear();
  }
  REAL_ROOT_CACHE.set(resolvedRoot, real);
  return real;
}

function readVerifiableFile(
  resolvedRoot: string,
  realRoot: string | null,
  relPath: string,
  fileCache?: Map<string, Buffer | null>,
): Buffer | null {
  const cacheKey = process.platform === "win32" ? relPath.toLowerCase() : relPath;
  if (fileCache?.has(cacheKey)) {
    return fileCache.get(cacheKey) ?? null;
  }
  try {
    const absPath = path.join(resolvedRoot, relPath);
    const stat = fs.statSync(absPath);
    if (!stat.isFile() || stat.size > MAX_CITATION_FILE_BYTES) {
      fileCache?.set(cacheKey, null);
      return null;
    }
    const effectiveRealRoot = realRoot ?? getCachedRealRoot(resolvedRoot);
    const realAbs = safeRealpath(absPath);
    if (!effectiveRealRoot || !realAbs) {
      fileCache?.set(cacheKey, null);
      return null;
    }
    const realRel = normalizeRepoRelativePath(effectiveRealRoot, realAbs);
    if (!realRel || isSensitiveFilePath(realRel)) {
      fileCache?.set(cacheKey, null);
      return null;
    }
    const buf = fs.readFileSync(realAbs);
    fileCache?.set(cacheKey, buf);
    return buf;
  } catch {
    fileCache?.set(cacheKey, null);
    return null;
  }
}

export function captureCitations(
  repoRoot: string,
  citeFiles: ReadonlyArray<string | CitationInput>,
): MemoryCitation[] {
  const resolvedRoot = path.resolve(repoRoot);
  const realRoot = getCachedRealRoot(resolvedRoot);
  const fileCache = new Map<string, Buffer | null>();
  const seen = new Set<string>();
  const anchorlessIndexByPath = new Map<string, number>();
  const citations: MemoryCitation[] = [];

  for (const entry of citeFiles) {
    const rawPath = typeof entry === "string" ? entry : entry.path;
    const rawAnchor = typeof entry === "string" ? undefined : entry.anchor;
    const relPath = normalizeRepoRelativePath(resolvedRoot, rawPath);
    if (!relPath || isSensitiveFilePath(relPath)) {
      continue;
    }

    const buf = readVerifiableFile(resolvedRoot, realRoot, relPath, fileCache);
    if (!buf) {
      continue;
    }

    let validAnchor: string | undefined;
    if (typeof rawAnchor === "string") {
      const trimmedAnchor = rawAnchor.trim().slice(0, MAX_CITATION_ANCHOR_CHARS);
      if (trimmedAnchor.length > 0 && anchorMatchesLiveText(buf.toString("utf8"), trimmedAnchor)) {
        validAnchor = trimmedAnchor;
      }
    }

    const dedupeKey = `${relPath}\0${validAnchor ?? ""}`;
    if (seen.has(dedupeKey)) {
      continue;
    }
    if (validAnchor) {
      const existingIdx = anchorlessIndexByPath.get(relPath);
      if (existingIdx !== undefined) {
        citations[existingIdx] = {
          path: relPath,
          sha256: sha256Hex(buf),
          anchor: validAnchor,
        };
        anchorlessIndexByPath.delete(relPath);
        seen.add(dedupeKey);
        continue;
      }
    } else if (citations.some((c) => c.path === relPath)) {
      continue;
    }

    const citation: MemoryCitation = {
      path: relPath,
      sha256: sha256Hex(buf),
      ...(validAnchor ? { anchor: validAnchor } : {}),
    };

    if (!validAnchor) {
      anchorlessIndexByPath.set(relPath, citations.length);
    }
    seen.add(dedupeKey);
    citations.push(citation);
  }

  return citations;
}

const HARMLESS_KEY_PREFIXES: ReadonlySet<string> = new Set([
  "topic_key",
  "primary_key",
  "foreign_key",
  "cache_key",
  "sort_key",
  "hash_key",
  "lookup_key",
  "index_key",
  "public_key",
  "unique_key",
  "partition_key",
  "key_order",
  "key_name",
  "key_prefix",
  "key_id",
  "max_key",
]);

export const PRIVATE_BLOCK_OR_UNCLOSED_RE =
  /<private\b[^>]*>[\s\S]*?(?:<\/private>|$)/gi;

const SENSITIVE_BASENAME_QUOTED_RE = new RegExp(
  `^(?:${[
    "(?:\\.env[\\w .-]*|[\\w .-]+\\.env(?:\\.[\\w .-]*)?)",
    "[\\w .-]+\\.(?:pem|key|p12|pfx)",
    "id_(?:rsa|ed25519|ecdsa|dsa)(?:\\.pub)?",
    "[\\w .-]*\\.(?:npmrc|pypirc|netrc|pgpass)",
    "[\\w .-]*auth\\.json[\\w .-]*",
    "[\\w .-]*credentials[\\w .-]*\\.[A-Za-z0-9]+",
    "[\\w .-]*secret[\\w .-]*\\.(?:json|ya?ml|toml|env)",
  ].join("|")})$`,
  "i",
);

const CREDENTIALS_QUOTED_SEGMENT_RE = /^[\w .-]*credentials[\w .-]*$/i;

const QUOTED_PATH_START_RE =
  /^(?:[A-Za-z]:[\\/]|file:\/\/\/?|\$\{?\w+\}?[\\/]|%\w+%[\\/]|~[\\/]|\.\.?[\\/]|[\\/](?!\/)|[\w.@+-]+[\\/])/;
const QUOTED_PATH_FORBIDDEN_RE = /[\r\n\t;|&<>]/;
const QUOTED_ASSIGN_PREFIX_RE =
  /^(--?[\w-]+=[ \t]*|[A-Za-z_][A-Za-z0-9_]*=[ \t]*)/;

function isSensitiveQuotedPath(rawInner: string): boolean {
  const trimmed = rawInner.trim();
  if (!trimmed || QUOTED_PATH_FORBIDDEN_RE.test(trimmed)) return false;
  if (!trimmed.includes("/") && !trimmed.includes("\\")) return false;
  if (!QUOTED_PATH_START_RE.test(trimmed)) return false;
  const segments = normalizePosixPath(trimmed).split("/").filter(Boolean);
  const base = segments.at(-1) ?? "";
  if (!base) return false;
  if (SENSITIVE_BASENAME_QUOTED_RE.test(base)) return true;
  if (CREDENTIALS_QUOTED_SEGMENT_RE.test(base)) return true;
  return (
    /^[\w .-]+$/.test(base) &&
    segments.some((seg) => CREDENTIALS_QUOTED_SEGMENT_RE.test(seg))
  );
}

function redactQuotedIfSensitive(quote: string, inner: string): string | null {
  const assign = QUOTED_ASSIGN_PREFIX_RE.exec(inner);
  const prefix = assign ? assign[1]! : "";
  const pathPart = inner.slice(prefix.length);
  return isSensitiveQuotedPath(pathPart) ? `${quote}${prefix}[REDACTED]${quote}` : null;
}

const INLINE_SENSITIVE_PATH_PREFIX =
  "(?:file:\\/\\/\\/?|(?:[A-Za-z]:|\\$\\{?\\w+\\}?|%\\w+%|[.~])[\\\\/]+|[\\\\/]+)?(?:[\\w.@+$%{}~-]+[\\\\/]+)*";
const INLINE_SENSITIVE_CRED_PREFIX =
  "(?:(?:file:\\/\\/\\/?|(?:[A-Za-z]:|\\$\\{?\\w+\\}?|%\\w+%|[.~])[\\\\/]+|[\\\\/]+)(?:[\\w.@+$%{}~-]+[\\\\/]+)*|(?:[\\w.@+$%{}~-]+[\\\\/]+)+)";
const INLINE_SENSITIVE_PATH_RE = new RegExp(
  `(?:^|[\\s"'\`(=[:,])(${INLINE_SENSITIVE_PATH_PREFIX}(?:${SENSITIVE_BASENAME_EXACT_PATTERN})|${INLINE_SENSITIVE_CRED_PREFIX}[\\w.-]*credentials[\\w.-]*(?:[\\\\/][\\w.-]+)*)(?=$|[\\s"'\`),;:\\]])`,
  "gi",
);
const RUNTIME_ENV_MEMBER_RE = /^(?:process|import\.meta|bun|deno)\.env(?:\.|$)/i;
const BARE_JS_KEY_MEMBER_RE = /^[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*\.key$/i;
const SENSITIVE_KEY_FILENAME_HINT_RE =
  /[-]|^(?:server|client|tls|ssl|ca|root|host|user|ssh|gpg|pgp|private|signing|secret|api|auth|jwt|cert)\b/i;

export function scrubSensitiveInlinePaths(text: string): string {
  let out = text;
  for (const quote of ['"', "'", "`"] as const) {
    if (!out.includes(quote)) continue;
    const re = new RegExp(`${quote}([^${quote}\\r\\n]+)${quote}`, "g");
    out = out.replace(
      re,
      (full, inner: string) => redactQuotedIfSensitive(quote, inner) ?? full,
    );
  }
  return out.replace(INLINE_SENSITIVE_PATH_RE, (full, matchedPath: string) => {
    if (!matchedPath.includes("/") && !matchedPath.includes("\\")) {
      if (RUNTIME_ENV_MEMBER_RE.test(matchedPath)) {
        return full;
      }
      if (
        BARE_JS_KEY_MEMBER_RE.test(matchedPath) &&
        !SENSITIVE_KEY_FILENAME_HINT_RE.test(matchedPath)
      ) {
        return full;
      }
    }
    const prefixLen = full.length - matchedPath.length;
    return `${full.slice(0, prefixLen)}[REDACTED]`;
  });
}

export function redactSecretsAndPrivate(input: string): string {
  if (!input) return "";

  let out = input.includes("<")
    ? input.replace(PRIVATE_BLOCK_OR_UNCLOSED_RE, "")
    : input;
  if (out.trim().length === 0) {
    return "";
  }

  // PEM private keys
  if (out.includes("-----")) {
    out = out.replace(
      /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g,
      "[REDACTED]",
    );
  }

  // Bearer tokens
  out = out.replace(
    /\b(Bearer\s+)[A-Za-z0-9._~+/=-]{6,}/gi,
    "$1[REDACTED]",
  );

  // URL credentials user:pass@ (bounded scheme length avoids ReDoS on huge tokens)
  if (out.includes("://")) {
    out = out.replace(
      /([a-zA-Z][a-zA-Z0-9+.-]{0,20}:\/\/)([^/\s:@]+:[^/\s@]+)@/g,
      "$1[REDACTED]@",
    );
  }

  // Known token prefixes
  out = out.replace(
    /\b(?:sk-[A-Za-z0-9_-]{6,}|ghp_[A-Za-z0-9]{6,}|github_pat_[A-Za-z0-9_]{6,}|AKIA[0-9A-Z]{12,}|AIza[0-9A-Za-z_-]{12,}|xoxb-[0-9A-Za-z-]{6,})\b/g,
    "[REDACTED]",
  );

  // KEY|TOKEN|SECRET|PASSWORD=... assignments (bounded prefix avoids ReDoS on huge unbroken tokens)
  out = out.replace(
    /\b([A-Za-z0-9_]{0,64}(?:API_?KEY|KEY|TOKEN|SECRET|PASSWORD|PASSWD))(["']?\s*[:=]\s*)("[^"\r\n]*"|'[^'\r\n]*'|`[^`\r\n]*`|[^\s,;'"`]+)/gi,
    (fullMatch, varName: string, sep: string, rawVal: string) => {
      if (
        HARMLESS_KEY_PREFIXES.has(varName.toLowerCase()) ||
        (rawVal.startsWith("`") && rawVal.includes("${"))
      ) {
        return fullMatch;
      }
      return `${varName}${sep}[REDACTED]`;
    },
  );

  return out;
}

const GENERIC_ANCHOR_KEYWORDS: ReadonlySet<string> = new Set([
  "const",
  "let",
  "var",
  "return",
  "export",
  "function",
  "import",
  "from",
  "true",
  "false",
  "null",
  "undefined",
  "async",
  "await",
  "class",
  "default",
  "type",
  "interface",
  "try",
  "catch",
  "finally",
  "throw",
  "else",
  "for",
  "while",
  "switch",
  "case",
  "break",
  "continue",
  "new",
  "this",
  "super",
  "void",
  "typeof",
  "instanceof",
  "extends",
  "implements",
  "public",
  "private",
  "protected",
  "readonly",
  "static",
  "err",
  "error",
]);

function scrubDriftExcerpt(raw: string): string {
  const out = scrubSensitiveInlinePaths(redactSecretsAndPrivate(raw))
    .replace(/<\/recalled_memories\s*>/gi, "<\\/recalled_memories>")
    .replace(/\s+/g, " ")
    .trim();
  if (out.length > MAX_DRIFT_EXCERPT_CHARS) {
    return `${out.slice(0, MAX_DRIFT_EXCERPT_CHARS - 3).trimEnd()}...`;
  }
  return out;
}

function commonPrefixLength(a: string, b: string): number {
  const limit = Math.min(a.length, b.length);
  let i = 0;
  while (i < limit && a.charCodeAt(i) === b.charCodeAt(i)) {
    i += 1;
  }
  return i;
}

function isCommentOnlyLine(trimmed: string): boolean {
  return /^(?:\/\/|\/\*|\*|#(?!!))/.test(trimmed);
}

export function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function extractDriftedLiveExcerpt(
  text: string,
  anchor: string | undefined,
): string | undefined {
  if (!text || text.includes("\u0000")) return undefined;
  let safeText = text.includes("<")
    ? text.replace(PRIVATE_BLOCK_OR_UNCLOSED_RE, "")
    : text;
  if (safeText.includes("-----")) {
    safeText = safeText.replace(
      /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g,
      "[REDACTED]",
    );
  }
  const trimmedAnchor = anchor?.trim() ?? "";
  if (trimmedAnchor.length === 0) {
    if (safeText.length > 8192) return undefined;
    let lineCount = 1;
    for (let i = 0; i < safeText.length; i += 1) {
      if (safeText.charCodeAt(i) === 10) {
        lineCount += 1;
        if (lineCount > 12) return undefined;
      }
    }
    const shortLines = safeText.replace(/\r\n/g, "\n").split("\n");
    for (let i = 0; i < shortLines.length; i += 1) {
      const compact = shortLines[i]!.trim();
      if (!compact || isCommentOnlyLine(compact)) continue;
      const scrubbed = scrubDriftExcerpt(compact);
      if (scrubbed.length > 0) return scrubbed;
    }
    return undefined;
  }

  const rawLines = safeText.replace(/\r\n/g, "\n").split("\n");

  if (trimmedAnchor.length > 0) {
    const anchorLower = trimmedAnchor.toLowerCase();
    const prefixes = new Set<string>();
    const eqIdx = anchorLower.indexOf("=");
    if (eqIdx >= 2) {
      const left = anchorLower.slice(0, eqIdx + 1).trim();
      if (left.length >= 3) prefixes.add(left);
    }
    for (const m of anchorLower.matchAll(/--?[a-z0-9_.-]+=/g)) {
      if (m[0].length >= 3) prefixes.add(m[0]);
    }
    const anchorChunks = anchorLower
      .split(/[\s"'`(),;{}[\]]+/)
      .filter((tok) => tok.length >= 4);
    const anchorChunkPrefixes4 = Array.from(
      new Set(anchorChunks.map((tok) => tok.slice(0, 4))),
    );
    const anchorTokens = Array.from(
      new Set(
        (anchorLower.match(/[\p{L}\p{N}_-]+/gu) ?? []).filter(
          (tok) => tok.length >= 3 && !GENERIC_ANCHOR_KEYWORDS.has(tok),
        ),
      ),
    );
    const anchorTokenChecks = anchorTokens.map((tok) => ({
      tok,
      re: new RegExp(`(?<![A-Za-z0-9_])${escapeRegExp(tok)}(?![A-Za-z0-9_])`),
    }));

    let bestScore = 0.99;
    let bestLine: string | null = null;
    for (let i = 0; i < rawLines.length; i += 1) {
      const compact = rawLines[i]!.trim();
      if (!compact || isCommentOnlyLine(compact)) continue;
      const compactLower = compact.toLowerCase();
      let score = 0;

      for (const pfx of prefixes) {
        if (compactLower.includes(pfx)) {
          score += 4;
        }
      }
      for (const { tok, re } of anchorTokenChecks) {
        if (compactLower.includes(tok) && re.test(compactLower)) {
          score += 1;
        }
      }
      if (
        anchorChunks.length > 0 &&
        anchorChunkPrefixes4.some((p4) => compactLower.includes(p4))
      ) {
        const lineChunks = compactLower
          .split(/[\s"'`(),;{}[\]]+/)
          .filter((tok) => tok.length >= 4);
        for (const aChunk of anchorChunks) {
          let maxLcp = 0;
          for (const lChunk of lineChunks) {
            const lcp = commonPrefixLength(aChunk, lChunk);
            if (lcp > maxLcp) maxLcp = lcp;
          }
          if (maxLcp >= 4) {
            score += 2 + maxLcp / aChunk.length;
          }
        }
      }

      if (score > bestScore) {
        bestScore = score;
        bestLine = compact;
      }
    }

    if (bestLine) {
      const scrubbed = scrubDriftExcerpt(bestLine);
      if (scrubbed.length > 0) return scrubbed;
    }
  }

  if (rawLines.length <= 12) {
    for (let i = 0; i < rawLines.length; i += 1) {
      const compact = rawLines[i]!.trim();
      if (!compact || isCommentOnlyLine(compact)) continue;
      const scrubbed = scrubDriftExcerpt(compact);
      if (scrubbed.length > 0) return scrubbed;
    }
  }

  return undefined;
}

const ANCHOR_IDENTIFIER_RE = /[A-Za-z_$][A-Za-z0-9_$]{2,}/g;
const ANCHOR_COMPOUND_TECHNICAL_RE =
  /(?:--[A-Za-z0-9][A-Za-z0-9_-]*|\b0x[0-9a-fA-F]{2,}\b|\b[A-Za-z0-9]+(?:[._/:-]+[A-Za-z0-9]+)+\b)/;

function isSpecificCitationAnchor(anchor: string): boolean {
  const matches = anchor.match(ANCHOR_IDENTIFIER_RE);
  if (matches) {
    for (const token of matches) {
      if (!GENERIC_ANCHOR_KEYWORDS.has(token.toLowerCase())) {
        return true;
      }
    }
  }
  return ANCHOR_COMPOUND_TECHNICAL_RE.test(anchor);
}

function matchesBoundedLiteral(haystack: string, needle: string): boolean {
  if (!haystack.includes(needle)) return false;
  const startsWord = /^[A-Za-z0-9_$]/.test(needle);
  const endsWord = /[A-Za-z0-9_$]$/.test(needle);
  if (!startsWord && !endsWord) return true;
  const isFlagLike = /^--?[A-Za-z0-9]/.test(needle);
  const left = startsWord ? "(?<![A-Za-z0-9_$])" : "";
  const right = endsWord
    ? isFlagLike
      ? "(?![A-Za-z0-9_$-])"
      : "(?![A-Za-z0-9_$])"
    : "";
  return new RegExp(`${left}${escapeRegExp(needle)}${right}`).test(haystack);
}

export function anchorMatchesLiveText(
  text: string,
  rawAnchor: string | undefined,
): boolean {
  const anchor = rawAnchor?.trim();
  if (!anchor || anchor.length === 0) return false;
  if (!isSpecificCitationAnchor(anchor)) return false;
  if (matchesBoundedLiteral(text, anchor)) return true;
  const collapsedAnchor = anchor.replace(/\s+/g, " ");
  if (collapsedAnchor.length >= 12 && collapsedAnchor.includes(" ")) {
    const parts = collapsedAnchor
      .split(" ")
      .filter((p) => p.length > 0)
      .sort((a, b) => b.length - a.length);
    if (parts.every((p) => text.includes(p))) {
      return matchesBoundedLiteral(text.replace(/\s+/g, " "), collapsedAnchor);
    }
  }
  return false;
}

export function verifyCitations(
  repoRoot: string,
  citations: ReadonlyArray<MemoryCitation>,
  fileCache?: Map<string, Buffer | null>,
): CitationVerificationResult {
  if (citations.length === 0) {
    return {
      status: "no_citations",
      details: [],
      driftedPaths: [],
      driftedExcerpts: [],
      missingPaths: [],
    };
  }

  const resolvedRoot = path.resolve(repoRoot);
  const realRoot = getCachedRealRoot(resolvedRoot);
  const details: CitationCheckDetail[] = [];
  const driftedPaths: string[] = [];
  const driftedExcerpts: Array<{ path: string; liveExcerpt: string }> = [];
  const missingPaths: string[] = [];

  for (const citation of citations) {
    const relPath = normalizeRepoRelativePath(resolvedRoot, citation.path);
    if (!relPath || isSensitiveFilePath(relPath)) {
      missingPaths.push(citation.path);
      details.push({
        path: citation.path,
        status: "missing",
        expectedSha256: citation.sha256,
      });
      continue;
    }

    const buf = readVerifiableFile(resolvedRoot, realRoot, relPath, fileCache);
    if (!buf) {
      missingPaths.push(relPath);
      details.push({
        path: relPath,
        status: "missing",
        expectedSha256: citation.sha256,
      });
      continue;
    }

    const actualSha256 = sha256Hex(buf);
    const anchor = citation.anchor?.trim();
    if (
      actualSha256 === citation.sha256 ||
      (citation.sha256 === "" && !anchor)
    ) {
      details.push({
        path: relPath,
        status: "fresh",
        expectedSha256: citation.sha256,
        actualSha256,
      });
      continue;
    }

    const text = buf.toString("utf8");
    if (anchorMatchesLiveText(text, anchor)) {
      details.push({
        path: relPath,
        status: "fresh",
        expectedSha256: citation.sha256,
        actualSha256,
        anchorMatched: true,
      });
      continue;
    }

    const liveExcerpt = extractDriftedLiveExcerpt(text, anchor);
    driftedPaths.push(relPath);
    if (liveExcerpt) {
      driftedExcerpts.push({ path: relPath, liveExcerpt });
    }
    details.push({
      path: relPath,
      status: "drifted",
      expectedSha256: citation.sha256,
      actualSha256,
      anchorMatched: false,
      ...(liveExcerpt ? { liveExcerpt } : {}),
    });
  }

  let status: CitationStatus;
  if (missingPaths.length === citations.length) {
    status = "orphaned_path";
  } else if (driftedPaths.length > 0 || missingPaths.length > 0) {
    status = "drifted_anchor";
  } else {
    status = "verified_fresh";
  }

  return {
    status,
    details,
    driftedPaths,
    driftedExcerpts,
    missingPaths,
  };
}
