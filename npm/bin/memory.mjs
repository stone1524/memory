#!/usr/bin/env node
// Zero-dependency platform binary launcher for `@stone1524/memory`.
// Fetches the verified Rust release binary once into `~/.cache/stone1524-memory/v<ver>/`,
// checks SHA-256 against SHA256SUMS.txt, and forwards stdio/args transparently.

import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const VERSION = "0.2.1";
const REPO = "stone1524/memory";

function resolveTarget() {
  const { platform, arch } = process;
  if (platform === "win32" && arch === "x64") return { triple: "x86_64-pc-windows-msvc", ext: ".exe" };
  if (platform === "darwin" && arch === "arm64") return { triple: "aarch64-apple-darwin", ext: "" };
  if (platform === "darwin" && arch === "x64") return { triple: "x86_64-apple-darwin", ext: "" };
  if (platform === "linux" && arch === "x64") return { triple: "x86_64-unknown-linux-gnu", ext: "" };
  throw new Error(`Unsupported platform/arch: ${platform}/${arch}`);
}

async function ensureBinary() {
  const { triple, ext } = resolveTarget();
  const asset = `memory-${triple}${ext}`;
  const cacheDir = path.join(os.homedir(), ".cache", "stone1524-memory", `v${VERSION}`);
  const binPath = path.join(cacheDir, `memory${ext}`);
  if (fs.existsSync(binPath)) return binPath;

  fs.mkdirSync(cacheDir, { recursive: true });
  const base = `https://github.com/${REPO}/releases/download/v${VERSION}`;
  const [binRes, sumsRes] = await Promise.all([
    fetch(`${base}/${asset}`),
    fetch(`${base}/SHA256SUMS.txt`),
  ]);
  if (!binRes.ok) throw new Error(`Failed to download ${asset}: HTTP ${binRes.status}`);
  if (!sumsRes.ok) throw new Error(`Fail-Closed: failed to download SHA256SUMS.txt: HTTP ${sumsRes.status}`);
  const buf = Buffer.from(await binRes.arrayBuffer());
  const sums = await sumsRes.text();
  const line = sums.split(/\r?\n/).find((l) => {
    const parts = l.trim().split(/\s+/);
    return parts.length >= 2 && parts[parts.length - 1].replace(/^\*/, "") === asset;
  });
  if (!line) {
    throw new Error(`Fail-Closed: SHA256SUMS.txt does not contain an entry for ${asset}`);
  }
  const expected = line.trim().split(/\s+/)[0].toLowerCase();
  const actual = crypto.createHash("sha256").update(buf).digest("hex").toLowerCase();
  if (expected !== actual) {
    throw new Error(`Fail-Closed: SHA-256 verification failed for ${asset}`);
  }
  const tmp = `${binPath}.tmp-${process.pid}`;
  fs.writeFileSync(tmp, buf);
  if (process.platform !== "win32") fs.chmodSync(tmp, 0o755);
  fs.renameSync(tmp, binPath);
  return binPath;
}

try {
  const bin = await ensureBinary();
  const child = spawnSync(bin, process.argv.slice(2), { stdio: "inherit" });
  process.exit(child.status ?? 1);
} catch (err) {
  process.stderr.write(`[memory] ${err?.message || err}\n`);
  process.exit(1);
}
