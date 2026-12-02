import test from "node:test";
import assert from "node:assert/strict";
import { pythonArgs, selectPython } from "../forge-python.mjs";

test("prefers a supported Python when the default python3 is too old", () => {
  const seen = [];
  const versions = { python3: "3.9", "python3.11": "3.11" };
  const selected = selectPython({
    env: {},
    run(executable) {
      seen.push(executable);
      return versions[executable]
        ? { status: 0, stdout: versions[executable], error: null }
        : { status: 1, stdout: "", error: new Error("not found") };
    },
  });
  assert.equal(selected, "python3.11");
  assert.deepEqual(seen, ["python3.14", "python3.13", "python3.12", "python3.11"]);
});

test("honors PYTHON but rejects an unsupported override clearly", () => {
  assert.throws(
    () => selectPython({ env: { PYTHON: "/custom/python" }, run: () => ({ status: 0, stdout: "3.9", error: null }) }),
    /Python 3.11 or later/,
  );
});

test("keeps setup and serving on the selected Python interpreter", () => {
  assert.deepEqual(pythonArgs("setup"), ["-m", "pip", "install", "-r", "requirements.txt"]);
  assert.deepEqual(pythonArgs("serve"), ["-m", "uvicorn", "forge_app:app", "--host", "127.0.0.1", "--port", "8765"]);
});
