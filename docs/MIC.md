# MIC — Mass Information Cluster Training

MIC is a from-scratch model-training method in Forge.

## Kernel contract

The selected **Zeither Kernel** is an architecture and tokenizer blueprint. Forge reads its model configuration and tokenizer support files, but never loads or copies its pretrained weights. The new model's parameters are randomly initialized by the existing FMT initializer.

## Training contract

1. Select one or more uploaded datasets.
2. Forge normalizes whitespace and streams source rows into deterministic topical buckets. Exact duplicate documents are removed across all selected files using disk-backed SHA-256 deduplication.
3. Each text document is converted to raw training text and split into context-safe chunks.
4. MIC interleaves the topical buckets round-robin into one CPT corpus. This reduces the chance that a large single-domain source dominates the beginning of training.
5. The Zeither Kernel supplies the architecture/tokenizer blueprint; the FMT initializer creates random weights, and MLX-LM runs full-weight CPT (next-token prediction).
6. Forge records a MIC v2 manifest with source rows, unique-document and duplicate counts, per-cluster document/chunk counts, kernel role, and training objective.
7. On successful completion, the trained weights are published as a standalone model folder.

## Current implementation boundary

- **MIC** is the data organization and from-scratch training workflow.
- **FMT** supplies random initialization from the kernel architecture.
- **CPT** supplies the next-token training objective and loss.
- **Zeither Kernel** is the architecture/tokenizer blueprint, not a pretrained checkpoint or separate training runtime. MLX-LM is the actual execution backend.
- Exact deduplication is performed after whitespace normalization; case, punctuation, and wording remain significant, so this is not fuzzy or semantic deduplication. The deduplication index is disk-backed to avoid holding corpus-wide hashes in memory.\n- The first clustering implementation is deterministic lexical topic bucketing, not embedding-based semantic clustering. Documents that do not match the topic vocabulary enter the general cluster.
- The first trainer uses one unified model and one interleaved corpus. Clusters are not separate neural networks and are not independently optimized.
- MIC is local Apple MLX only, text-only, and requires full-weight training. A kernel's pretrained weights are never used.
- The selected tokenizer must be compatible with the kernel architecture and supported by the installed MLX-LM version.

## Start MIC

In Train, choose **MIC · from scratch**, select the Zeither Kernel in the model field, select one or more uploaded datasets, and start training. MIC forces CPT, full-weight updates, and local MLX. The kernel field is not a starting checkpoint; it defines the architecture and tokenizer only.

## Next engineering steps

1. Replace lexical bucketing with optional embedding-based semantic clustering while retaining bounded-memory streaming.
2. Add cluster-level sampling weights and curriculum scheduling.
3. Add per-cluster validation and forgetting/retention evaluations.
4. Add a compute/scaling experiment layer to compare model size, token budget, data mix, and training FLOPs.
