"""Gold-set loading and the optional Langfuse dataset mirror.

The checked-in JSONL is the label source of truth. Langfuse holds a mirror so
experiment runs can be compared side by side in its UI; items are upserted by a
stable id and the file's content hash is recorded with every run.
"""

import hashlib
import json
import subprocess
from pathlib import Path

from ai_service.config import Settings

# One Langfuse dataset per eval, so each dataset's run-compare view only holds
# runs that share the same score columns.
RETRIEVAL_DATASET = "rag-retrieval-src001"
ANSWER_DATASET = "rag-answer-src001"
# Gold labels are clause numbers of SRC-001 only, and the metrics match on clause
# number alone, so every eval retrieves from SRC-001 even though the knowledge
# base holds other policies (a "2.1" from another document would score as a hit).
GOLD_DOC_IDS: tuple[str, ...] = ("SRC-001",)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def content_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def git_sha() -> str:
    try:
        out = subprocess.run(  # fixed argv, no user input
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True  # noqa: S607
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def strategy_label(s: Settings) -> str:
    """Short run-name label, e.g. 'naive rag' or 'hybrid rag/per_chunk/w=2:1'."""
    if s.rag_strategy != "hybrid rag":
        return s.rag_strategy
    return f"{s.rag_strategy}/{s.hybrid_gate}/w={s.rrf_vector_weight:g}:{s.rrf_bm25_weight:g}"


def retrieval_params(s: Settings) -> dict[str, str]:
    """Every setting that changes retrieval, as Langfuse run metadata.

    Single source of truth for both eval scripts so their runs carry identical
    keys. Hybrid-only knobs are omitted for naive runs (they have no effect).
    """
    hybrid = s.rag_strategy == "hybrid rag"
    params = {
        "rag_strategy": s.rag_strategy,
        "hybrid_gate": s.hybrid_gate if hybrid else "-",
        "gate_mode": s.gate_mode,
        "chunk_strategy": s.chunk_strategy,
        "top_k": str(s.retrieval_top_k),
        "similarity_threshold": str(s.similarity_threshold),
        "embedding_model": s.embedding_model,
    }
    if hybrid:
        params |= {
            "hybrid_candidates": str(s.hybrid_candidates),
            "rrf_k": str(s.rrf_k),
            "rrf_vector_weight": str(s.rrf_vector_weight),
            "rrf_bm25_weight": str(s.rrf_bm25_weight),
            "bm25_k1": str(s.bm25_k1),
            "bm25_b": str(s.bm25_b),
        }
    return params


def item_id(dataset_name: str, case_id: str) -> str:
    return f"{dataset_name}:{case_id}"


def sync_langfuse_dataset(langfuse, cases: list[dict], *, dataset_name: str, source_hash: str):
    """Upsert every case into the Langfuse dataset; return its items in file order."""
    langfuse.create_dataset(
        name=dataset_name,
        description="SRC-001 gold set (mirror of evals/retrieval.jsonl)",
        metadata={"source": "evals/retrieval.jsonl", "content_hash": source_hash},
    )
    for case in cases:
        langfuse.create_dataset_item(
            dataset_name=dataset_name,
            id=item_id(dataset_name, case["id"]),
            input={"query": case["query"]},
            expected_output={
                "relevant": case["relevant"],
                "kind": case["kind"],
                "expected_intent": case.get("expected_intent", []),
            },
            metadata={"case_id": case["id"], "kind": case["kind"]},
        )
    wanted = {item_id(dataset_name, c["id"]): i for i, c in enumerate(cases)}
    items = [it for it in langfuse.get_dataset(dataset_name).items if it.id in wanted]
    return sorted(items, key=lambda it: wanted[it.id])
