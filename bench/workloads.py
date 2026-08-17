"""Builds the RAG request stream (the one workload without a matching real
production trace -- see trace_workloads.py for chat/code, which now replay
real Mooncake traces instead of synthetic construction).

Common abstraction with trace_workloads.py: each request is a RequestUnit
holding one or more sequential Turns. RAG units are single-turn (a
self-contained request); the multi-turn Turn structure exists for that
shared abstraction even though RAG never uses more than one.
"""
import random
from dataclasses import dataclass

from datasets_prep import prepare_hotpotqa


@dataclass
class Turn:
    text: str
    max_tokens: int


@dataclass
class RequestUnit:
    turns: list[Turn]
    think_time_s: float = 0.0
    unit_id: str = ""
    workload: str = ""


def build_rag_requests(
    n_docs: int, n_requests: int, seed: int, zipf_s: float = 0.99,
) -> list[RequestUnit]:
    """Generates n_requests query units drawn against n_docs documents with
    Zipfian-skewed document popularity (zipf_s=0.99 is the standard YCSB
    default power-law exponent for cache/storage benchmarks) instead of
    uniform round-robin cycling: a few "hot" documents get queried far more
    often than "cold" ones, matching real-world access skew and giving
    LRU/FIFO/LFU genuinely different reuse patterns to exploit, rather than
    every document getting exactly equal representation.

    Each draw independently samples (with replacement) a document by
    Zipfian rank weight and a query-phrasing variant uniformly, so the
    returned list -- consumed index-by-index by the load driver -- is
    already a realistic, non-repeating-pattern access sequence, not a
    shuffled-once list that then cycles identically forever.
    """
    rng = random.Random(seed)
    docs = prepare_hotpotqa(n_docs=n_docs)
    # Randomize which specific document gets which popularity rank, so
    # "hot" documents aren't correlated with dataset/download order.
    rng.shuffle(docs)
    contexts = [d["context"][:12000] for d in docs]
    questions = [d["question"] for d in docs]

    weights = [1.0 / (rank ** zipf_s) for rank in range(1, n_docs + 1)]

    query_prefixes = [
        "",
        "Follow-up question: ",
        "Another user asks: ",
        "Quick question: ",
        "One more thing -- ",
    ]

    units = []
    for uid in range(n_requests):
        doc_idx = rng.choices(range(n_docs), weights=weights, k=1)[0]
        prefix = rng.choice(query_prefixes)
        prompt = (
            f"Answer the question using only the context below.\n\n"
            f"Context:\n{contexts[doc_idx]}\n\n"
            f"{prefix}Question: {questions[doc_idx]}\nAnswer:"
        )
        units.append(
            RequestUnit(
                turns=[Turn(text=prompt, max_tokens=32)],
                think_time_s=0.0,
                unit_id=f"rag-{uid}-doc{doc_idx}",
                workload="rag",
            )
        )
    return units


if __name__ == "__main__":
    rag = build_rag_requests(n_docs=40, n_requests=1200, seed=0)
    from collections import Counter

    doc_counts = Counter(u.unit_id.split("-doc")[1] for u in rag)
    top5 = doc_counts.most_common(5)
    print(f"rag units={len(rag)} unique_docs_hit={len(doc_counts)} top5_doc_counts={top5}")
