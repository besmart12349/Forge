import { readFile } from "node:fs/promises";
import vm from "node:vm";

const html = await readFile(new URL("./index.html", import.meta.url), "utf8");
const scripts = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script\s*>/gi)]
  .filter(([, attributes]) => !/\bsrc\s*=/.test(attributes));

if (!scripts.length) throw new Error("index.html has no inline scripts to check.");

for (const [index, match] of scripts.entries()) {
  new vm.Script(match[2], { filename: `index.html inline script ${index + 1}` });
}

console.log(`Checked ${scripts.length} inline scripts in index.html.`);
