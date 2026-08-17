"""Loads and locally caches the three raw datasets used by workloads.py.

- Chat: ShareGPT (already present locally as a big JSON file).
- RAG: HotpotQA "distractor" config (question + multi-document context).
- Code/Agentic: HumanEval (164 function-completion problems).

Each prepare_* function returns a plain-Python list of dicts and also
writes a small cached JSON file under CACHE_DIR so re-running the harness
doesn't re-hit the network or re-parse the 672MB ShareGPT file every time.
"""
import json
import os

CACHE_DIR = os.path.expanduser("~/tiering/bench/data_cache")
SHAREGPT_PATH = os.path.expanduser("~/ShareGPT_V3_unfiltered_cleaned_split.json")

os.makedirs(CACHE_DIR, exist_ok=True)


def _cache_path(name: str) -> str:
    return os.path.join(CACHE_DIR, f"{name}.json")


def prepare_sharegpt(min_turns: int = 2, max_conversations: int = 500) -> list[dict]:
    """Returns a list of {"turns": [human_turn_str, ...]} conversations."""
    cache = _cache_path("sharegpt")
    if os.path.exists(cache):
        convs = json.load(open(cache))
        if len(convs) >= max_conversations:
            return convs[:max_conversations]

    with open(SHAREGPT_PATH) as f:
        raw = json.load(f)

    convs = []
    for row in raw:
        turns = [
            t["value"] for t in row.get("conversations", []) if t.get("from") == "human"
        ]
        if len(turns) >= min_turns:
            convs.append({"turns": turns})
        if len(convs) >= max_conversations:
            break

    json.dump(convs, open(cache, "w"))
    print(f"prepare_sharegpt: cached {len(convs)} conversations -> {cache}")
    return convs


def prepare_hotpotqa(n_docs: int = 30, pool_size: int = 200) -> list[dict]:
    """Returns the first n_docs of {"title": str, "context": str,
    "question": str} docs.

    The on-disk cache always holds `pool_size` docs (independent of
    whatever n_docs happens to be requested by the caller) and is refreshed
    if a caller ever asks for more than what's cached -- otherwise a
    smaller n_docs from an earlier run would silently cap every later run
    at that same smaller count regardless of what's actually requested.
    """
    cache = _cache_path("hotpotqa")
    if os.path.exists(cache):
        docs = json.load(open(cache))
        if len(docs) >= n_docs:
            return docs[:n_docs]

    from datasets import load_dataset

    fetch_n = max(n_docs, pool_size)
    ds = load_dataset(
        "hotpotqa/hotpot_qa", "distractor", split=f"validation[:{fetch_n}]"
    )

    docs = []
    for ex in ds:
        titles = ex["context"]["title"]
        sentences = ex["context"]["sentences"]
        parts = []
        for title, sents in zip(titles, sentences):
            parts.append(f"# {title}\n" + "".join(sents))
        context_text = "\n\n".join(parts)
        docs.append(
            {
                "id": ex["id"],
                "context": context_text,
                "question": ex["question"],
                "answer": ex["answer"],
            }
        )

    json.dump(docs, open(cache, "w"))
    print(f"prepare_hotpotqa: cached {len(docs)} docs -> {cache}")
    return docs[:n_docs]


def prepare_humaneval() -> list[dict]:
    """Returns a list of {"task_id": str, "prompt": str}."""
    cache = _cache_path("humaneval")
    if os.path.exists(cache):
        return json.load(open(cache))

    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    problems = [{"task_id": ex["task_id"], "prompt": ex["prompt"]} for ex in ds]

    json.dump(problems, open(cache, "w"))
    print(f"prepare_humaneval: cached {len(problems)} problems -> {cache}")
    return problems


if __name__ == "__main__":
    sg = prepare_sharegpt()
    hp = prepare_hotpotqa()
    he = prepare_humaneval()
    print(f"sharegpt={len(sg)} hotpotqa={len(hp)} humaneval={len(he)}")
