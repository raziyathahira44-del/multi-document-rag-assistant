"""Measure the system so your resume has real numbers.

Fill eval/questions.csv (see the example file), ingest the same PDFs, then run:
    python eval.py

Columns:
  question        - the question to ask
  expected_file   - PDF filename that holds the answer (leave EMPTY for an unanswerable question)
  expected_page   - page number that holds the answer
  keywords        - words/numbers the correct answer must contain, separated by ';'

Metrics:
  Retrieval hit rate@k  - the right file+page is among the top-k chunks
  Answer accuracy       - every keyword appears in the answer (crude: spot-check by hand too)
  Refusal accuracy      - unanswerable questions correctly get "not found"
  Avg latency           - seconds per question on your machine
"""
import csv
import time
from pathlib import Path

import config
from rag import answer

EVAL_FILE = Path(__file__).parent / "eval" / "questions.csv"


def main():
    rows = list(csv.DictReader(EVAL_FILE.open(encoding="utf-8")))
    answerable = [r for r in rows if r["expected_file"].strip()]
    unanswerable = [r for r in rows if not r["expected_file"].strip()]

    hits = correct = refused_ok = 0
    latencies, failures = [], []

    print(f"Asking {len(rows)} questions with {config.LLM_MODEL}; each can take 5-60s on a laptop.\n", flush=True)
    for i, r in enumerate(rows, 1):
        start = time.perf_counter()
        result = answer(r["question"])
        latencies.append(time.perf_counter() - start)
        tag = f"[{i}/{len(rows)}] {latencies[-1]:5.1f}s"

        if r in unanswerable:
            if not result["found"]:
                refused_ok += 1
            else:
                failures.append(("should refuse", r["question"], result["answer"][:120]))
            print(f"{tag} {'REFUSED (good)' if not result['found'] else 'ANSWERED (should refuse)'}  {r['question']}", flush=True)
            continue

        retrieved = {(s["file"], s["page"]) for s in result["sources"]}
        if (r["expected_file"].strip(), int(r["expected_page"])) in retrieved:
            hits += 1
        else:
            failures.append(("retrieval miss", r["question"], sorted(retrieved)))

        keywords = [k.strip().lower() for k in r["keywords"].split(";") if k.strip()]
        is_hit = (r["expected_file"].strip(), int(r["expected_page"])) in retrieved
        is_correct = result["found"] and all(k in result["answer"].lower() for k in keywords)
        if is_correct:
            correct += 1
        else:
            failures.append(("answer wrong", r["question"], result["answer"][:120]))
        print(f"{tag} retrieval {'HIT ' if is_hit else 'MISS'} | answer {'PASS' if is_correct else 'FAIL'}  {r['question']}", flush=True)

    pct = lambda n, d: f"{100 * n / d:.0f}% ({n}/{d})" if d else "n/a"
    print(f"\nModels: LLM={config.LLM_MODEL}  embeddings={config.EMBED_MODEL}  k={config.TOP_K}")
    print(f"Retrieval hit rate@{config.TOP_K}: {pct(hits, len(answerable))}")
    print(f"Answer accuracy:        {pct(correct, len(answerable))}")
    print(f"Refusal accuracy:       {pct(refused_ok, len(unanswerable))}")
    print(f"Avg latency:            {sum(latencies) / len(latencies):.1f}s per question")
    if failures:
        print("\nFailures to inspect:")
        for kind, q, detail in failures:
            print(f"  - {kind}: {q}\n      {detail}")


if __name__ == "__main__":
    main()
