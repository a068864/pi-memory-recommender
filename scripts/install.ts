#!/usr/bin/env node
/**
 * Cross-platform installer for pi-memory-recommender on the Pi agent harness.
 * Zero runtime dependencies: runs directly on Node.js >= 22.19.0 or Bun.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { writeFileAtomicSync } from "../src/db.ts";
import { loadMemrecConfig, resolveCalibrationFilePath } from "../src/index.ts";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
export const DEFAULT_REPO_ROOT = path.resolve(SCRIPT_DIR, "..");
const PACKAGE_DIR_NAME = "pi-memory-recommender";
const EXAMPLE_CONFIG_REL = path.join("examples", "memory-recommender.example.json");
const NON_LOCAL_PREFIX_RE = /^(?:npm:|git:|https?:\/\/|ssh:\/\/|builtin:)/i;
const MIN_NODE_MAJOR = 22;
const MIN_NODE_MINOR = 19;

export interface InstallOptions {
  repoRoot: string;
  local: boolean;
  targetDir: string;
  agentDir: string;
  uninstall: boolean;
  noConfig: boolean;
  forceConfig: boolean;
  dryRun: boolean;
  help: boolean;
}

export interface InstallResult {
  action: "install" | "uninstall";
  scope: "user" | "project";
  repoRoot: string;
  baseDir: string;
  settingsPath: string;
  packageEntry: string;
  settingsChanged: boolean;
  removedLegacyLink: string | null;
  legacyLinkWarning: string | null;
  memoriesDirCreated: string | null;
  configAction: "created" | "overwritten" | "kept" | "skipped";
  configPath: string;
  classifierModels: string[];
  calibrationPath: string;
  calibrationExists: boolean;
  dryRun: boolean;
  notes: string[];
}

interface PackageEntryObject {
  source: string;
  [key: string]: unknown;
}

type PackageEntry = string | PackageEntryObject;

export function parseInstallArgs(
  argv: readonly string[],
  cwd: string = process.cwd(),
  repoRoot: string = DEFAULT_REPO_ROOT,
): InstallOptions {
  const defaultAgentDir =
    process.env.PI_CODING_AGENT_DIR?.trim() ||
    path.join(os.homedir(), ".pi", "agent");

  const opts: InstallOptions = {
    repoRoot: path.resolve(repoRoot),
    local: false,
    targetDir: path.resolve(cwd),
    agentDir: path.resolve(defaultAgentDir),
    uninstall: false,
    noConfig: false,
    forceConfig: false,
    dryRun: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!;
    const next = (): string => {
      const value = argv[i + 1];
      if (!value || value.startsWith("-")) {
        throw new Error(`Missing value for ${arg}`);
      }
      i += 1;
      return value;
    };

    if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else if (arg === "--local" || arg === "-l") {
      opts.local = true;
    } else if (arg === "--target") {
      opts.targetDir = path.resolve(cwd, next());
    } else if (arg === "--agent-dir") {
      opts.agentDir = path.resolve(cwd, next());
    } else if (arg === "--uninstall" || arg === "--remove") {
      opts.uninstall = true;
    } else if (arg === "--no-config") {
      opts.noConfig = true;
    } else if (arg === "--force-config") {
      opts.forceConfig = true;
    } else if (arg === "--dry-run") {
      opts.dryRun = true;
    } else {
      throw new Error(`Unknown option: ${arg}`);
    }
  }

  return opts;
}

export function formatUsage(): string {
  return `Usage:
  node scripts/install.ts [options]

Install or uninstall pi-memory-recommender for the Pi agent harness.

Options:
  -l, --local         Install project-locally into <target>/.pi/settings.json
      --target <dir>  Project directory for --local (default: current directory)
      --agent-dir <d> Override Pi agent dir (default: $PI_CODING_AGENT_DIR or ~/.pi/agent)
      --uninstall     Remove package registration (preserves memories and config)
      --no-config     Do not create memory-recommender.json when missing
      --force-config  Overwrite existing memory-recommender.json from example
      --dry-run       Show planned changes without writing files
  -h, --help          Show this help text

Examples:
  npm run install:pi
  node scripts/install.ts --dry-run
  node scripts/install.ts --local --target /path/to/project
  npm run uninstall:pi`;
}

function isObjectRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function expandHome(inputPath: string): string {
  if (inputPath === "~") return os.homedir();
  if (inputPath.startsWith("~/") || inputPath.startsWith("~\\")) {
    return path.join(os.homedir(), inputPath.slice(2));
  }
  return inputPath;
}

function canonicalKey(p: string): string {
  const resolved = path.resolve(p);
  let real = resolved;
  try {
    real = fs.realpathSync(resolved);
  } catch {
    // Target may not exist (e.g. removed package or dry-run directory).
  }
  return process.platform === "win32" ? real.toLowerCase() : real;
}

function getPackageSourceString(entry: PackageEntry): string | null {
  if (typeof entry === "string") return entry;
  if (isObjectRecord(entry) && typeof entry.source === "string") {
    return entry.source;
  }
  return null;
}

function isLocalPackageSource(source: string): boolean {
  return !NON_LOCAL_PREFIX_RE.test(source.trim());
}

function matchesLocalPackage(
  entry: PackageEntry,
  baseDir: string,
  repoKey: string,
): boolean {
  const source = getPackageSourceString(entry);
  if (!source || !isLocalPackageSource(source)) return false;
  const expanded = expandHome(source.replaceAll("\\", "/"));
  const resolved = path.isAbsolute(expanded)
    ? expanded
    : path.resolve(baseDir, expanded);
  return canonicalKey(resolved) === repoKey;
}

function normalizePackageSource(baseDir: string, repoRoot: string): string {
  const rel = path.relative(baseDir, repoRoot);
  return (rel || ".").replaceAll("\\", "/");
}

function readJsonObject(filePath: string): Record<string, unknown> {
  if (!fs.existsSync(filePath)) return {};
  const raw = fs.readFileSync(filePath, "utf8").trim();
  if (!raw) return {};
  const parsed: unknown = JSON.parse(raw);
  if (!isObjectRecord(parsed)) {
    throw new Error(`Expected JSON object in ${filePath}`);
  }
  return parsed;
}

function removeLinkOnly(linkPath: string): void {
  const st = fs.lstatSync(linkPath);
  if (!st.isSymbolicLink()) {
    throw new Error(`Refusing to remove non-symlink path: ${linkPath}`);
  }
  try {
    fs.unlinkSync(linkPath);
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    if (code === "EPERM" || code === "EISDIR") {
      fs.rmdirSync(linkPath);
      return;
    }
    throw err;
  }
}

function checkRuntime(): void {
  if (process.versions.bun) return;
  const parts = process.versions.node.split(".").map((n) => Number.parseInt(n, 10));
  const major = parts[0] ?? 0;
  const minor = parts[1] ?? 0;
  if (major < MIN_NODE_MAJOR || (major === MIN_NODE_MAJOR && minor < MIN_NODE_MINOR)) {
    throw new Error(
      `Node.js >= ${MIN_NODE_MAJOR}.${MIN_NODE_MINOR}.0 is required for node:sqlite (found ${process.versions.node}).`,
    );
  }
}

function checkRepoRoot(repoRoot: string): void {
  const pkgPath = path.join(repoRoot, "package.json");
  const entryPath = path.join(repoRoot, "src", "index.ts");
  if (!fs.existsSync(pkgPath) || !fs.existsSync(entryPath)) {
    throw new Error(
      `Invalid pi-memory-recommender directory: ${repoRoot} (missing package.json or src/index.ts).`,
    );
  }
}

function discoverClassifierModels(agentDir: string): string[] {
  const modelsPath = path.join(agentDir, "models.json");
  if (!fs.existsSync(modelsPath)) return [];
  try {
    const parsed = readJsonObject(modelsPath);
    const providers = parsed.providers;
    if (!isObjectRecord(providers)) return [];
    const found: string[] = [];
    for (const [providerName, providerVal] of Object.entries(providers)) {
      if (!isObjectRecord(providerVal) || !Array.isArray(providerVal.models)) {
        continue;
      }
      for (const model of providerVal.models) {
        if (isObjectRecord(model) && model.type === "classifier" && typeof model.id === "string") {
          found.push(`${providerName}/${model.id}`);
        }
      }
    }
    return found;
  } catch {
    return [];
  }
}

export function runInstall(options: InstallOptions): InstallResult {
  checkRuntime();
  checkRepoRoot(options.repoRoot);

  const scope: "user" | "project" = options.local ? "project" : "user";
  const baseDir = options.local
    ? path.join(options.targetDir, ".pi")
    : options.agentDir;
  const settingsPath = path.join(baseDir, "settings.json");
  const configPath = path.join(baseDir, "memory-recommender.json");
  const packageEntry = normalizePackageSource(baseDir, options.repoRoot);
  const repoKey = canonicalKey(options.repoRoot);
  const notes: string[] = [];

  const settings = readJsonObject(settingsPath);
  if (settings.packages !== undefined && !Array.isArray(settings.packages)) {
    throw new Error(`Expected "packages" array in ${settingsPath}`);
  }
  const currentPackages: PackageEntry[] = Array.isArray(settings.packages)
    ? (settings.packages as PackageEntry[])
    : [];

  let settingsChanged = false;
  let removedLegacyLink: string | null = null;
  let legacyLinkWarning: string | null = null;
  let memoriesDirCreated: string | null = null;
  let configAction: InstallResult["configAction"] = "skipped";

  if (options.uninstall) {
    const nextPackages = currentPackages.filter(
      (entry) => !matchesLocalPackage(entry, baseDir, repoKey),
    );
    settingsChanged = nextPackages.length !== currentPackages.length;
    if (settingsChanged) {
      settings.packages = nextPackages;
      if (!options.dryRun) {
        writeFileAtomicSync(settingsPath, `${JSON.stringify(settings, null, 2)}\n`);
      }
      notes.push(`Removed package entry from ${settingsPath}.`);
    } else {
      notes.push(`Package entry was not present in ${settingsPath}.`);
    }
  } else {
    const matchIndex = currentPackages.findIndex((entry) =>
      matchesLocalPackage(entry, baseDir, repoKey),
    );
    if (matchIndex === -1) {
      settings.packages = [...currentPackages, packageEntry];
      settingsChanged = true;
    } else {
      const existing = currentPackages[matchIndex]!;
      const existingSource = getPackageSourceString(existing);
      if (existingSource !== packageEntry) {
        const nextPackages = [...currentPackages];
        nextPackages[matchIndex] =
          typeof existing === "string"
            ? packageEntry
            : { ...existing, source: packageEntry };
        settings.packages = nextPackages;
        settingsChanged = true;
      }
    }

    if (settingsChanged) {
      if (!options.dryRun) {
        writeFileAtomicSync(settingsPath, `${JSON.stringify(settings, null, 2)}\n`);
      }
      notes.push(`Registered "${packageEntry}" in ${settingsPath}.`);
    } else {
      notes.push(`Already registered as "${packageEntry}" in ${settingsPath}.`);
    }
  }

  // Handle legacy symlink/junction at <agentDir>/extensions/pi-memory-recommender
  // only for user-scope operations so project-local installs never touch global dir.
  if (!options.local) {
    const legacyExtPath = path.join(options.agentDir, "extensions", PACKAGE_DIR_NAME);
    let legacyStat: fs.Stats | null = null;
    try {
      legacyStat = fs.lstatSync(legacyExtPath);
    } catch {
      legacyStat = null;
    }
    if (legacyStat) {
      if (legacyStat.isSymbolicLink()) {
        if (canonicalKey(legacyExtPath) === repoKey) {
          removedLegacyLink = legacyExtPath;
          if (!options.dryRun) {
            removeLinkOnly(legacyExtPath);
          }
          notes.push(
            options.uninstall
              ? `Removed symlink/junction ${legacyExtPath}.`
              : `Removed redundant symlink/junction ${legacyExtPath} (now registered in settings.json).`,
          );
        } else {
          legacyLinkWarning = `Found ${legacyExtPath} pointing to a different target; left untouched.`;
        }
      } else {
        legacyLinkWarning = `Found non-symlink directory ${legacyExtPath}; left untouched to avoid duplicate loading or data loss.`;
      }
    }
  }

  if (!options.uninstall) {
    const memoriesDir = path.join(baseDir, "memories");
    if (!fs.existsSync(memoriesDir)) {
      memoriesDirCreated = memoriesDir;
      if (!options.dryRun) {
        fs.mkdirSync(memoriesDir, { recursive: true });
      }
    }

    const examplePath = path.join(options.repoRoot, EXAMPLE_CONFIG_REL);
    const configExists = fs.existsSync(configPath);
    if (options.noConfig || !fs.existsSync(examplePath)) {
      configAction = "skipped";
    } else if (!configExists) {
      configAction = "created";
      if (!options.dryRun) {
        writeFileAtomicSync(configPath, fs.readFileSync(examplePath, "utf8"));
      }
      notes.push(`Created default config at ${configPath}.`);
    } else if (options.forceConfig) {
      configAction = "overwritten";
      if (!options.dryRun) {
        writeFileAtomicSync(configPath, fs.readFileSync(examplePath, "utf8"));
      }
      notes.push(`Overwrote config at ${configPath} from example.`);
    } else {
      configAction = "kept";
      notes.push(`Preserved existing config at ${configPath}.`);
    }
  }

  const classifierModels = discoverClassifierModels(options.agentDir);
  const globalConfigPath = path.join(options.agentDir, "memory-recommender.json");
  let configuredCal = ".pi/memory-calibration.json";
  try {
    const cfg = readJsonObject(configPath);
    if (typeof cfg.calibrationFile === "string" && cfg.calibrationFile.trim()) {
      configuredCal = cfg.calibrationFile.trim();
    }
  } catch {
    // Keep default when existing config cannot be parsed.
  }
  const calibrationPath = options.local
    ? resolveCalibrationFilePath(
        options.targetDir,
        loadMemrecConfig(options.targetDir, globalConfigPath),
        undefined,
        globalConfigPath,
      )
    : path.isAbsolute(configuredCal)
      ? configuredCal
      : path.join(options.agentDir, path.basename(configuredCal));
  const calibrationExists = fs.existsSync(calibrationPath);

  return {
    action: options.uninstall ? "uninstall" : "install",
    scope,
    repoRoot: options.repoRoot,
    baseDir,
    settingsPath,
    packageEntry,
    settingsChanged,
    removedLegacyLink,
    legacyLinkWarning,
    memoriesDirCreated,
    configAction,
    configPath,
    classifierModels,
    calibrationPath,
    calibrationExists,
    dryRun: options.dryRun,
    notes,
  };
}

function printSummary(result: InstallResult): void {
  const prefix = result.dryRun ? "[dry-run] " : "";
  console.log(
    `${prefix}pi-memory-recommender ${result.action} (${result.scope} scope)`,
  );
  console.log(`  repo:     ${result.repoRoot}`);
  console.log(`  settings: ${result.settingsPath}`);
  for (const note of result.notes) {
    console.log(`  - ${note}`);
  }
  if (result.memoriesDirCreated) {
    console.log(`  - Ensured memories directory: ${result.memoriesDirCreated}`);
  }
  if (result.legacyLinkWarning) {
    console.warn(`  ! ${result.legacyLinkWarning}`);
  }
  if (result.action === "install") {
    if (result.classifierModels.length > 0) {
      console.log(`  - Classifier models detected: ${result.classifierModels.join(", ")}`);
    } else {
      console.log(
        `  - No classifier model found in models.json. Copy examples/models.cloud-systemone.json or examples/models.local-gpu-systemone.json to enable Stage-2 scoring.`,
      );
    }
    if (result.calibrationExists) {
      console.log(`  - Calibration file found: ${result.calibrationPath}`);
    } else {
      console.log(
        result.classifierModels.length === 0
          ? `  - No calibration file found (${result.calibrationPath}); Pi will start in auto 0-RPC "lexical" mode until a classifier is configured and calibrated.`
          : `  - No calibration file found (${result.calibrationPath}); Pi will start in safe "observe" mode until calibrated via /memrec calibrate or scripts/calibrate.ts.`,
      );
    }
    console.log(`  - Verify with: pi list`);
  }
}

function main(): void {
  const opts = parseInstallArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(formatUsage());
    return;
  }
  const result = runInstall(opts);
  printSummary(result);
}

const isMain =
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));
if (isMain) {
  try {
    main();
  } catch (err) {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(1);
  }
}
