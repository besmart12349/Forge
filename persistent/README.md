# Continuum runtime

Continuum is the always-on agent and continuity architecture powering the Recursive
model family, developed by Persistent.

This package contains the first working runtime implementation:

- Provider registry for Ollama and OpenAI-compatible model servers.
- Model discovery and per-request model selection.
- Shared Recursive system contract.
- Timezone-aware clock context.
- Local SQLite memory with explicit user-intent writes.
- Registered tool calls with native and prompted-structured-action modes.
- Always-on local reminder scheduler.

Start the runtime from the repository root:

~~~~bash
npm run persistent:serve
~~~~

Install the default Gemma 4 E2B Ollama profile:

~~~~bash
npm run persistent:install-model
~~~~

See [Recursive + Continuum model-independent runtime](../docs/RECURSIVE_CONTINUUM_MODEL_AGNOSTIC_RUNTIME.md)
and [provider profile examples](providers.example.json).
