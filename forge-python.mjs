import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const MINIMUM_VERSION = [3, 11];
const CANDIDATES = ["python3.14", "python3.13", "python3.12", "python3.11", "python3"];

export function selectPython({ env = process.env, run = spawnSync } = {}) {
  const candidates = env.PYTHON ? [env.PYTHON] : CANDIDATES;
  const seen = new Set();
  for (const executable of candidates) {
    if (seen.has(executable)) continue;
    seen.add(executable);
    const result = run(executable, ["-c", "import lzma,sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"], { encoding: "utf8" });
    if (result.error || result.status !== 0) continue;
    const match = /^([0-9]+)\.([0-9]+)/.exec((result.stdout || "").trim());
    if (!match) continue;
    const major = Number(match[1]);
    const minor = Number(match[2]);
    if (major > MINIMUM_VERSION[0] || (major === MINIMUM_VERSION[0] && minor >= MINIMUM_VERSION[1])) return executable;
  }
  const requested = env.PYTHON ? ` The interpreter selected by PYTHON (${env.PYTHON}) is unsupported.` : "";
  throw new Error(`Forge needs Python 3.11 or later with lzma support.${requested} Install Python 3.11 or later, then run npm run setup:python again.`);
}

export function pythonArgs(action) {
  if (action === "setup") return ["-m", "pip", "install", "-r", "requirements.txt"];
  if (action === "serve") return ["-m", "uvicorn", "forge_app:app", "--host", "127.0.0.1", "--port", "8765"];
  throw new Error("Usage: node forge-python.mjs <setup|serve>");
}

async function main() {
  let python;
  let args;
  try {
    python = selectPython();
    args = pythonArgs(process.argv[2]);
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
    return;
  }
  const child = spawn(python, args, { stdio: "inherit" });
  child.on("error", error => {
    console.error(`Could not start ${python}: ${error.message}`);
    process.exitCode = 1;
  });
  child.on("exit", (code, signal) => {
    process.exitCode = signal ? 1 : (code ?? 1);
  });
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) await main();
