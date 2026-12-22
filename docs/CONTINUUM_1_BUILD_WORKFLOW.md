# Continuum-1 architecture build workflow

Forge Persistent's Continuum-1 Builder creates an architecture-first research scaffold around a selected local or Hugging Face-cached base checkpoint.

## Current build behavior

1. Inspects the selected checkpoint's config.json and confirms non-empty weight files.
2. Reads text hidden size, layer count, attention-head count, architecture names, and multimodal configuration when declared.
3. Writes a project containing an MLX recurrent residual bridge prototype, a versioned task-state schema, an atomic checkpoint store with SHA-256 integrity validation, architecture and compatibility manifests, a build plan, and per-artifact hashes.
4. Preserves the base checkpoint. It does not patch the model's forward method, merge new tensors, run training, or create a deployable modified model.

## Current architecture prototype

The MLX bridge uses a gated recurrent update and a zero-initialized output projection. This is not proof of numerical parity inside a real backbone. The bridge is intentionally not wired into Gemma 4 or another model's forward pass yet.

The checkpoint store supports integrity-checked task-state persistence and a handoff-ready revision counter. It does not itself launch a new inference process or restore a provider session. A serving/runtime adapter must implement those operations.

## Required next engineering gates

1. Implement a backbone-specific adapter for the inspected architecture and pin exact model/backend versions.
2. Attach the recurrent bridge at a selected transformer boundary without disrupting cache, masks, rotary embeddings, or multimodal inputs.
3. Thread recurrent state through prefill/decode and inference-instance handoff.
4. Implement Planning, Perseverance, and Dreaming control pathways.
5. Prove base-model numerical parity and add text plus multimodal regression tests.
6. Train new parameters, run long-horizon agent tests, and qualify the export.

A project marked scaffold_ready is a verified research scaffold, not a functioning Continuum-native model. The export UI no longer offers a Continuum activation switch; use the Continuum-1 Builder first, then export a qualified model separately.
