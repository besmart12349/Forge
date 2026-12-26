"""MIC (Mass Information Cluster) preparation for from-scratch model training.

The Zeither Kernel is an architecture/tokenizer blueprint only. MIC never loads its
weights. It streams uploaded corpora into bounded on-disk topical buckets, then
interleaves buckets so one large source/domain cannot monopolize early training.
This is deterministic lexical clustering (not embedding-based semantic clustering).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from collections.abc import Callable, Iterable

from cpt_data import iter_character_chunks

CLUSTER_TERMS = {
    "mathematics": ("math", "algebra", "calculus", "geometry", "equation", "theorem", "proof", "statistics"),
    "programming": ("python", "javascript", "typescript", "function", "class ", "algorithm", "compiler", "code", "api"),
    "science": ("physics", "chemistry", "biology", "experiment", "molecule", "cell ", "quantum", "laboratory"),
    "aviation": ("aircraft", "airplane", "aviation", "airport", "runway", "pilot", "aerodynamic", "faa", "atc"),
    "technology": ("computer", "software", "hardware", "machine learning", "neural network", "database", "internet"),
    "history": ("history", "historical", "century", "empire", "revolution", "ancient", "war ", "president"),
    "humanities": ("philosophy", "literature", "language", "poetry", "ethics", "culture", "theology", "religion"),
    "business": ("business", "market", "company", "finance", "economy", "revenue", "customer", "management"),
    "law": ("law ", "legal", "court", "statute", "regulation", "contract", "constitution", "jurisdiction"),
    "health": ("medical", "medicine", "health", "patient", "diagnosis", "clinical", "anatomy", "treatment"),
    "education": ("education", "student", "teacher", "school", "learning objective", "curriculum", "lesson"),
}
CLUSTER_NAMES = tuple(CLUSTER_TERMS) + ("general",)


def classify_text(text: str) -> str:
    """Assign a document to its strongest lexical topic bucket; ties are stable."""
    sample = re.sub(r"\s+", " ", text[:12000].lower())
    scores = {
        name: sum(sample.count(term) for term in terms)
        for name, terms in CLUSTER_TERMS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] else "general"


def prepare_mic_corpus(
    source_paths: Iterable[Path],
    output_path: Path,
    render_row: Callable[[dict, int], str],
    max_seq_length: int,
) -> dict:
    """Stream source JSONL into topical shards, then round-robin merge to train.jsonl."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = output_path.parent / "mic_clusters"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = {name: shard_dir / (name + ".jsonl") for name in CLUSTER_NAMES}
    handles = {}
    counts = {name: 0 for name in CLUSTER_NAMES}
    source_rows = chunks = 0
    max_chars = max(256, min(int(max_seq_length) * 2, 32768))
    try:
        handles = {name: path.open("w", encoding="utf-8") for name, path in shard_paths.items()}
        for source in source_paths:
            source = Path(source)
            if not source.is_file():
                raise ValueError("MIC source dataset is missing: " + source.name)
            with source.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    source_rows += 1
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{source.name}:{line_number}: invalid JSON ({exc.msg}).") from exc
                    if not isinstance(row, dict):
                        raise ValueError(f"{source.name}:{line_number}: expected a JSON object.")
                    text = render_row(row, source_rows)
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(f"{source.name}:{line_number}: empty training text.")
                    cluster = classify_text(text)
                    for piece in iter_character_chunks(text, max_chars):
                        handles[cluster].write(json.dumps({"text": piece}, ensure_ascii=False) + "\n")
                        counts[cluster] += 1
                        chunks += 1
        for handle in handles.values():
            handle.flush()
            handle.close()
        handles = {}
        if not chunks:
            raise ValueError("MIC library contains no non-empty training text.")
        # Round-robin by topical cluster. Only one line per cluster is held at once.
        active = [name for name in CLUSTER_NAMES if counts[name]]
        readers = {name: shard_paths[name].open("r", encoding="utf-8") for name in active}
        try:
            with output_path.open("w", encoding="utf-8") as output:
                remaining = set(active)
                while remaining:
                    for name in active:
                        if name not in remaining:
                            continue
                        line = readers[name].readline()
                        if line:
                            output.write(line)
                        else:
                            remaining.remove(name)
        finally:
            for reader in readers.values():
                reader.close()
        manifest = {
            "format": "forge-mic-v1",
            "training_method": "MIC",
            "kernel_role": "architecture_and_tokenizer_blueprint_only",
            "kernel_weights_loaded": False,
            "initialization": "random",
            "objective": "CPT_next_token_prediction",
            "execution": "MLX-LM full-weight CPT",
            "cluster_strategy": "deterministic_lexical_topic_buckets",
            "interleave_strategy": "round_robin",
            "source_rows": source_rows,
            "training_chunks": chunks,
            "clusters": {name: count for name, count in counts.items() if count},
        }
        (output_path.parent / "mic_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return manifest
    finally:
        for handle in handles.values():
            try:
                handle.close()
            except Exception:
                pass
