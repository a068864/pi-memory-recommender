import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

export const MAX_CITATION_FILE_BYTES = 2 * 1024 * 1024;
export const MAX_CITATION_ANCHOR_CHARS = 120;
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

export type CitationStatus =
  | "no_citations"
  | "orphaned_path"
  | "drifted_anchor"
  | "verified_fresh";

export interface CitationCheckDetail {
  path: string;
  status: "fresh" | "drifted" | "missing";
  expectedSha256: string;
  actualSha256?: string;
  anchorMatched?: boolean;
}

export interface CitationVerificationResult {
  status: CitationStatus;
  details: CitationCheckDetail[];
  driftedPaths: string[];
  missingPaths: string[];
}

export function normalizePosixPath(filePath: string): string {
  return filePath
    .trim()
    .replaceAll("\\", "/")
    .replace(/^\.\/+/, "")
    .replace(/\/{2,}/g, "/");
}

export function isSensitiveFilePath(filePath: string): boolean {
  const normalized = normalizePosixPath(filePath).toLowerCase();
  if (!normalized) return false;
  const segments = normalized.split("/").filter(Boolean);
  const base = segments.at(-1) ?? "";

  if (
    base === ".env" ||
    base.startsWith(".env.") ||
    base.endsWith(".env") ||
    base.includes(".env.")
  ) {
    return true;
  }
  if (
    base.endsWith(".pem") ||
    base.endsWith(".key") ||
    base.endsWith(".p12") ||
    base.endsWith(".pfx")
  ) {
    return true;
  }
  if (base.includes("auth.json") || normalized.includes("auth.json")) {
    return true;
  }
  if (base === ".npmrc" || base.endsWith(".npmrc")) {
    return true;
  }
  if (segments.some((seg) => seg.includes("credentials"))) {
    return true;
  }
  if (base === "id_rsa" || base === "id_ed25519") {
    return true;
  }
  return false;
}

export function normalizeRepoRelativePath(
  repoRoot: string,
  filePath: string,
): string | null {
  const trimmed = filePath.trim();
  if (!trimmed) return null;
  const resolvedRoot = path.resolve(repoRoot);
  const candidateAbs = path.isAbsolute(trimmed)
    ? path.resolve(trimmed)
    : path.resolve(resolvedRoot, trimmed);
  const rel = path.relative(resolvedRoot, candidateAbs);
  if (
    !rel ||
    rel === "." ||
    rel === ".." ||
    rel.startsWith(`..${path.sep}`) ||
    path.isAbsolute(rel)
  ) {
    return null;
  }
  return normalizePosixPath(rel);
}

function sha256Hex(buffer: Buffer): string {
  return crypto.createHash("sha256").update(buffer).digest("hex");
}

function readVerifiableFile(absPath: string): Buffer | null {
  try {
    const stat = fs.statSync(absPath);
    if (!stat.isFile() || stat.size > MAX_CITATION_FILE_BYTES) {
      return null;
    }
    return fs.readFileSync(absPath);
  } catch {
    return null;
  }
}

export function captureCitations(
  repoRoot: string,
  citeFiles: ReadonlyArray<string | CitationInput>,
): MemoryCitation[] {
  const resolvedRoot = path.resolve(repoRoot);
  const seen = new Set<string>();
  const citations: MemoryCitation[] = [];

  for (const entry of citeFiles) {
    const rawPath = typeof entry === "string" ? entry : entry.path;
    const rawAnchor = typeof entry === "string" ? undefined : entry.anchor;
    const relPath = normalizeRepoRelativePath(resolvedRoot, rawPath);
    if (!relPath || seen.has(relPath) || isSensitiveFilePath(relPath)) {
      continue;
    }

    const buf = readVerifiableFile(path.join(resolvedRoot, relPath));
    if (!buf) {
      continue;
    }

    const citation: MemoryCitation = {
      path: relPath,
      sha256: sha256Hex(buf),
    };

    if (typeof rawAnchor === "string") {
      const trimmedAnchor = rawAnchor.trim().slice(0, MAX_CITATION_ANCHOR_CHARS);
      if (trimmedAnchor.length > 0) {
        const text = buf.toString("utf8");
        if (text.includes(trimmedAnchor)) {
          citation.anchor = trimmedAnchor;
        }
      }
    }

    seen.add(relPath);
    citations.push(citation);
  }

  return citations;
}

export function verifyCitations(
  repoRoot: string,
  citations: ReadonlyArray<MemoryCitation>,
): CitationVerificationResult {
  if (citations.length === 0) {
    return {
      status: "no_citations",
      details: [],
      driftedPaths: [],
      missingPaths: [],
    };
  }

  const resolvedRoot = path.resolve(repoRoot);
  const details: CitationCheckDetail[] = [];
  const driftedPaths: string[] = [];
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

    const buf = readVerifiableFile(path.join(resolvedRoot, relPath));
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
    if (actualSha256 === citation.sha256) {
      details.push({
        path: relPath,
        status: "fresh",
        expectedSha256: citation.sha256,
        actualSha256,
      });
      continue;
    }

    const anchor = citation.anchor?.trim();
    if (anchor && anchor.length > 0) {
      const text = buf.toString("utf8");
      if (text.includes(anchor)) {
        details.push({
          path: relPath,
          status: "fresh",
          expectedSha256: citation.sha256,
          actualSha256,
          anchorMatched: true,
        });
        continue;
      }
    }

    driftedPaths.push(relPath);
    details.push({
      path: relPath,
      status: "drifted",
      expectedSha256: citation.sha256,
      actualSha256,
      anchorMatched: false,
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
    missingPaths,
  };
}
