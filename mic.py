"""MIC (Mass Information Cluster) preparation for from-scratch model training.

The Zeither Kernel is an architecture/tokenizer blueprint only. MIC never loads its
weights. This module streams uploaded corpora into disk-backed topical buckets,
deduplicates normalized documents, and interleaves clusters for CPT.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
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


def normalize_document(text: str) -> str:
    """Normalize whitespace without changing case, punctuation, or wording."""
    return re.sub(r"\s+", " ", text).strip()


def classify_text(text: str) -> str:
    """Assign a document to its strongest lexical topic bucket; ties are stable."""
    sample = normalize_document(text[:12000]).lower()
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
    """Stream JSONL into disk-backed topical shards and merge them round-robin.

    Exact duplicate documents are removed using SHA-256 keys stored in a temporary
    SQLite database. Corpus text and deduplication keys are never held in RAM as a
    complete dataset.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = output_path.parent / "mic_clusters"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = {name: shard_dir / (name + ".jsonl") for name in CLUSTER_NAMES}
    handles = {}
    chunk_counts = {name: 0 for name in CLUSTER_NAMES}
    document_counts = {name: 0 for name in CLUSTER_NAMES}
    source_rows = unique_documents = duplicate_documents = chunks = 0
    max_chars = max(256, min(int(max_seq_length) * 2, 32768))
    temp_output = None

    try:
        with tempfile.TemporaryDirectory(prefix="mic-dedupe-", dir=output_path.parent) as temp_dir:
            db = sqlite3.connect(str(Path(temp_dir) / "seen.sqlite3"))
            try:
                db.execute("CREATE TABLE seen (digest TEXT PRIMARY KEY)")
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
                            rendered = render_row(row, source_rows)
                            if not isinstance(rendered, str):
                                raise ValueError(f"{source.name}:{line_number}: training text must be a string.")
                            document = normalize_document(rendered)
                            if not document:
                                raise ValueError(f"{source.name}:{line_number}: empty training text.")
                            digest = hashlib.sha256(document.encode("utf-8")).hexdigest()
                            try:
                                db.execute("INSERT INTO seen(digest) VALUES (?)", (digest,))
                            except sqlite3.IntegrityError:
                                duplicate_documents += 1
                                continue

                            cluster = classify_text(document)
                            document_counts[cluster] += 1
                            unique_documents += 1
                            for piece in iter_character_chunks(document, max_chars):
                                piece = piece.strip()
                                if not piece:
                                    continue
                                handles[cluster].write(json.dumps({"text": piece}, ensure_ascii=False) + "\n")
                                chunk_counts[cluster] += 1
                                chunks += 1
                db.commit()
            finally:
                db.close()

        for handle in handles.values():
            handle.flush()
            handle.close()
        handles = {}
        if not chunks:
            raise ValueError("MIC library contains no non-empty training text.")

        # Round-robin by topic. At most one JSONL line per active cluster is in memory.
        active = [name for name in CLUSTER_NAMES if chunk_counts[name]]
        readers = {name: shard_paths[name].open("r", encoding="utf-8") for name in active}
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=output_path.parent,
                prefix=output_path.name + ".", suffix=".tmp", delete=False
            ) as output:
                temp_output = Path(output.name)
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
                output.flush()
                os.fsync(output.fileno())
        finally:
            for reader in readers.values():
                reader.close()
        os.replace(temp_output, output_path)
        temp_output = None

        manifest = {
            "format": "forge-mic-v2",
            "training_method": "MIC",
            "kernel_role": "architecture_and_tokenizer_blueprint_only",
            "kernel_weights_loaded": False,
            "initialization": "random",
            "objective": "CPT_next_token_prediction",
            "execution": "MLX-LM full-weight CPT",
            "cluster_strategy": "deterministic_lexical_topic_buckets",
            "deduplication": "sha256_exact_match_after_whitespace_normalization",
            "interleave_strategy": "round_robin",
            "source_rows": source_rows,
            "unique_documents": unique_documents,
            "duplicate_documents_removed": duplicate_documents,
            "training_chunks": chunks,
            "documents_by_cluster": {name: count for name, count in document_counts.items() if count},
            "clusters": {name: count for name, count in chunk_counts.items() if count},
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
        if temp_output is not None:
            temp_output.unlink(missing_ok=True)
