import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  DEFAULT_REPO_ROOT,
  parseInstallArgs,
  runInstall,
} from "../scripts/install.ts";

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function readJson(filePath: string): Record<string, unknown> {
  return JSON.parse(fs.readFileSync(filePath, "utf8")) as Record<string, unknown>;
}

test("install registers package, creates config & memories dir, and is idempotent", () => {
  const tmp = makeTempDir("memrec-install-");
  const agentDir = path.join(tmp, "agent");
  fs.mkdirSync(agentDir, { recursive: true });
  fs.writeFileSync(
    path.join(agentDir, "settings.json"),
    JSON.stringify({ packages: ["npm:pi-web-access"], theme: "dark" }, null, 2),
    "utf8",
  );
  fs.writeFileSync(
    path.join(agentDir, "models.json"),
    JSON.stringify({
      providers: {
        "local-gpu-systemone": {
          baseUrl: "http://127.0.0.1:8082/v1",
          models: [{ id: "kev4b-decision", type: "classifier" }],
        },
      },
    }),
    "utf8",
  );

  try {
    const opts = parseInstallArgs(["--agent-dir", agentDir], tmp, DEFAULT_REPO_ROOT);
    const first = runInstall(opts);
    assert.equal(first.settingsChanged, true);
    assert.equal(first.configAction, "created");
    assert.deepEqual(first.classifierModels, ["local-gpu-systemone/kev4b-decision"]);
    assert.ok(fs.existsSync(path.join(agentDir, "memories")));
    const cfgPath = path.join(agentDir, "memory-recommender.json");
    assert.ok(fs.existsSync(cfgPath));
    assert.equal(readJson(cfgPath).mode, "enforce");

    const settings = readJson(path.join(agentDir, "settings.json"));
    const pkgs = settings.packages as string[];
    assert.equal(settings.theme, "dark");
    assert.equal(pkgs[0], "npm:pi-web-access");
    assert.equal(pkgs.length, 2);
    assert.equal(
      path.resolve(agentDir, pkgs[1]!).toLowerCase(),
      DEFAULT_REPO_ROOT.toLowerCase(),
    );

    // Second run is a no-op and preserves custom config
    fs.writeFileSync(cfgPath, JSON.stringify({ mode: "observe", maxInject: 2 }), "utf8");
    const second = runInstall(opts);
    assert.equal(second.settingsChanged, false);
    assert.equal(second.configAction, "kept");
    assert.equal(readJson(cfgPath).mode, "observe");
    assert.equal(readJson(cfgPath).maxInject, 2);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("install removes redundant extension symlink/junction without deleting target", () => {
  const tmp = makeTempDir("memrec-install-link-");
  const agentDir = path.join(tmp, "agent");
  const extDir = path.join(agentDir, "extensions");
  const fakeRepo = path.join(tmp, "fake-repo");
  const linkPath = path.join(extDir, "pi-memory-recommender");

  fs.mkdirSync(extDir, { recursive: true });
  fs.mkdirSync(path.join(fakeRepo, "src"), { recursive: true });
  fs.writeFileSync(path.join(fakeRepo, "package.json"), "{}", "utf8");
  fs.writeFileSync(path.join(fakeRepo, "src", "index.ts"), "export default () => {};\n", "utf8");

  fs.symlinkSync(
    fakeRepo,
    linkPath,
    process.platform === "win32" ? "junction" : "dir",
  );

  try {
    const res = runInstall(
      parseInstallArgs(["--agent-dir", agentDir], tmp, fakeRepo),
    );
    assert.equal(res.removedLegacyLink, linkPath);
    assert.equal(fs.existsSync(linkPath), false);
    assert.equal(fs.existsSync(path.join(fakeRepo, "src", "index.ts")), true);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("local install, dry-run, and uninstall behave safely", () => {
  const tmp = makeTempDir("memrec-install-local-");
  const agentDir = path.join(tmp, "agent");
  const projectDir = path.join(tmp, "proj");
  fs.mkdirSync(agentDir, { recursive: true });
  fs.mkdirSync(projectDir, { recursive: true });

  try {
    // Dry-run makes zero filesystem changes
    const dry = runInstall(
      parseInstallArgs(
        ["--local", "--target", projectDir, "--agent-dir", agentDir, "--dry-run"],
        tmp,
        DEFAULT_REPO_ROOT,
      ),
    );
    assert.equal(dry.settingsChanged, true);
    assert.equal(fs.existsSync(path.join(projectDir, ".pi", "settings.json")), false);

    // Real local install writes <project>/.pi/settings.json
    const installed = runInstall(
      parseInstallArgs(
        ["--local", "--target", projectDir, "--agent-dir", agentDir, "--no-config"],
        tmp,
        DEFAULT_REPO_ROOT,
      ),
    );
    assert.equal(installed.scope, "project");
    assert.equal(installed.configAction, "skipped");
    const settingsPath = path.join(projectDir, ".pi", "settings.json");
    assert.ok(fs.existsSync(settingsPath));

    // Uninstall removes entry and leaves memories dir intact
    const removed = runInstall(
      parseInstallArgs(
        ["--local", "--target", projectDir, "--agent-dir", agentDir, "--uninstall"],
        tmp,
        DEFAULT_REPO_ROOT,
      ),
    );
    assert.equal(removed.settingsChanged, true);
    assert.deepEqual(readJson(settingsPath).packages, []);
    assert.ok(fs.existsSync(path.join(projectDir, ".pi", "memories")));
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("local install resolves calibrationPath against targetDir instead of extension repoRoot", () => {
  const tmp = makeTempDir("memrec-install-cal-");
  const agentDir = path.join(tmp, "agent");
  const projectDir = path.join(tmp, "proj");
  const fakeRepo = path.join(tmp, "fake-repo");
  fs.mkdirSync(agentDir, { recursive: true });
  fs.mkdirSync(path.join(projectDir, ".pi"), { recursive: true });
  fs.mkdirSync(path.join(fakeRepo, "src"), { recursive: true });
  fs.mkdirSync(path.join(fakeRepo, ".pi"), { recursive: true });
  fs.writeFileSync(path.join(fakeRepo, "package.json"), "{}", "utf8");
  fs.writeFileSync(path.join(fakeRepo, "src", "index.ts"), "export default () => {};\n", "utf8");
  // Place calibration ONLY in extension repoRoot, not targetDir
  fs.writeFileSync(path.join(fakeRepo, ".pi", "memory-calibration.json"), "{}", "utf8");

  try {
    const res = runInstall(
      parseInstallArgs(
        ["--local", "--target", projectDir, "--agent-dir", agentDir, "--no-config", "--dry-run"],
        tmp,
        fakeRepo,
      ),
    );
    assert.equal(res.calibrationPath, path.join(projectDir, ".pi", "memory-calibration.json"));
    assert.equal(res.calibrationExists, false);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("install writes POSIX forward slashes, rejects missing flag values & non-array packages, and allows classifier auto-discovery", () => {
  const tmp = makeTempDir("memrec-install-audit-");
  const agentDir = path.join(tmp, "agent");
  const projectDir = path.join(tmp, "proj");
  const fakeRepo = path.join(tmp, "fake-repo");
  fs.mkdirSync(agentDir, { recursive: true });
  fs.mkdirSync(path.join(projectDir, ".pi"), { recursive: true });
  fs.mkdirSync(path.join(fakeRepo, "src"), { recursive: true });
  fs.writeFileSync(path.join(fakeRepo, "package.json"), "{}", "utf8");
  fs.writeFileSync(path.join(fakeRepo, "src", "index.ts"), "export default () => {};\n", "utf8");

  try {
    // Missing flag value followed by another flag must throw
    assert.throws(
      () => parseInstallArgs(["--local", "--target", "--dry-run"], tmp, DEFAULT_REPO_ROOT),
      /Missing value for --target/,
    );

    // Non-array packages in settings.json must throw instead of silently overwriting
    fs.writeFileSync(path.join(projectDir, ".pi", "settings.json"), '{"packages":{}}', "utf8");
    assert.throws(
      () =>
        runInstall(
          parseInstallArgs(
            ["--local", "--target", projectDir, "--agent-dir", agentDir, "--no-config"],
            tmp,
            DEFAULT_REPO_ROOT,
          ),
        ),
      /Expected "packages" array/,
    );

    // Forward-slash POSIX package source + cross-separator uninstall
    fs.writeFileSync(path.join(projectDir, ".pi", "settings.json"), '{"packages":[]}', "utf8");
    const installed = runInstall(
      parseInstallArgs(
        ["--local", "--target", projectDir, "--agent-dir", agentDir],
        tmp,
        DEFAULT_REPO_ROOT,
      ),
    );
    assert.ok(!installed.packageEntry.includes("\\"), `Expected POSIX slashes, got ${installed.packageEntry}`);
    const cfg = readJson(path.join(projectDir, ".pi", "memory-recommender.json")) as {
      classifier?: { provider?: string; model?: string; timeoutMs?: number };
    };
    assert.equal(cfg.classifier?.provider, undefined);
    assert.equal(cfg.classifier?.model, undefined);
    assert.equal(cfg.classifier?.timeoutMs, 1800);

    // Simulate Windows backslash entry on uninstall
    const settingsPath = path.join(projectDir, ".pi", "settings.json");
    fs.writeFileSync(
      settingsPath,
      JSON.stringify({ packages: [installed.packageEntry.replaceAll("/", "\\")] }),
      "utf8",
    );
    const removed = runInstall(
      parseInstallArgs(
        ["--local", "--target", projectDir, "--agent-dir", agentDir, "--uninstall"],
        tmp,
        DEFAULT_REPO_ROOT,
      ),
    );
    assert.equal(removed.settingsChanged, true);
    assert.deepEqual(readJson(settingsPath).packages, []);

    // User-global calibration check does not report extension repoRoot calibration as active
    fs.mkdirSync(path.join(fakeRepo, ".pi"), { recursive: true });
    fs.writeFileSync(path.join(fakeRepo, ".pi", "memory-calibration.json"), "{}", "utf8");
    const userRes = runInstall(
      parseInstallArgs(["--agent-dir", agentDir, "--no-config", "--dry-run"], tmp, fakeRepo),
    );
    assert.equal(userRes.calibrationPath, path.join(agentDir, "memory-calibration.json"));
    assert.equal(userRes.calibrationExists, false);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
