#!/usr/bin/env python3
"""Dual-Precision (BF16 vs INT8) 15-Question RAG Evaluation Suite (`tests/eval_rag.py`).

Features:
- Loads questions and expected-fact strings from `--questions <path>` (default: `tests/eval_holdout.json`).
- Runs all questions under both `--quant bf16` and `--quant int8`.
- Prints a side-by-side comparison table including:
    * `generated_passed_check` (bool)
    * `raw_generated_answer` (first 120 chars, before grounding fallback)
    * `grounding_failure_reason`
    * `answer_source` (`generated` vs `extractive`), `fact_present`, `has_repeats`
- Reports the percentage of answers with `answer_source=generated` per quant mode.
- Prints diagnostics for Q08 (exact 3-gram flagged as a repeat) and for all abstained questions
  (best_cosine, top retrieved chunk, and which chunk actually contained the expected answer facts).
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("DNNL_MAX_CPU_ISA", "SSE41")
os.environ.setdefault("MKL_ENABLE_INSTRUCTIONS", "SSE4_2")
os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cli import resolve_or_download_model_dir
from src.inference.engine import DhruvaEngine
from src.rag.pipeline import (
    DEFAULT_INDEX_DIR,
    DhruvaRAGPipeline,
    WORD_RE,
    _dot,
    has_repeated_3gram,
)

DEFAULT_QUESTIONS_PATH = CURRENT_DIR / "eval_holdout.json"


def load_questions(path: Path) -> List[Tuple[str, str, List[str]]]:
    """Loads evaluation questions and expected facts from a JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Questions file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list of question objects in {path}")
    items: List[Tuple[str, str, List[str]]] = []
    for entry in raw:
        q = str(entry["question"])
        doc = str(entry.get("expected_doc", ""))
        facts = [str(x) for x in entry.get("expected_facts", entry.get("facts", []))]
        items.append((q, doc, facts))
    return items


def find_repeated_3grams(text: str) -> List[Tuple[str, str, str]]:
    """Returns all distinct 3-word sequences that appear more than once in `text`."""
    words = [w.lower() for w in WORD_RE.findall(text)]
    seen = set()
    repeated = []
    for i in range(len(words) - 2):
        tg = (words[i], words[i + 1], words[i + 2])
        if tg in seen and tg not in repeated:
            repeated.append(tg)
        seen.add(tg)
    return repeated


def _evaluate_single_quant(
    quant: str,
    questions: List[Tuple[str, str, List[str]]],
    max_new_tokens: int = 36,
    answer_mode: str = "auto",
    reingest: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Evaluates all questions under a single `quant` mode ('bf16' or 'int8')."""
    torch.set_num_threads(1)
    resolved_dir = resolve_or_download_model_dir(quant=quant)
    engine = DhruvaEngine(model_dir=resolved_dir, quant=quant, context_window=2048)

    rag = DhruvaRAGPipeline(
        engine=engine,
        index_dir=DEFAULT_INDEX_DIR,
        chunk_tokens=280,
        chunk_overlap=40,
    )

    if reingest or rag.chunk_count == 0:
        rag._records = []
        hr_path = PROJECT_ROOT / "data" / "docs" / "hr_policy_2026.txt"
        bill_path = PROJECT_ROOT / "data" / "docs" / "billing_invoices_q2.txt"
        hr_chunks = rag.ingest_text(hr_path.read_text(encoding="utf-8"), doc_name=hr_path.name, page=1)
        bill_chunks = rag.ingest_text(bill_path.read_text(encoding="utf-8"), doc_name=bill_path.name, page=1)
        rag.save()
        assert hr_chunks >= 4, f"Expected >= 4 chunks for hr_policy_2026.txt, got {hr_chunks}"
        assert bill_chunks >= 4, f"Expected >= 4 chunks for billing_invoices_q2.txt, got {bill_chunks}"

    results: List[Dict[str, Any]] = []
    records_snapshot = list(rag._records)

    for idx, (question, expected_doc, expected_facts) in enumerate(questions, start=1):
        res = rag.query(
            question=question,
            top_k=2,
            max_new_tokens=max_new_tokens,
            output_mode="auto",
            answer_mode=answer_mode,
        )
        time.sleep(0.25)
        ans_text = str(res.get("data", ""))
        sources = res.get("sources", [])
        retrieved_doc = sources[0]["doc"] if sources else "none"
        mode = res.get("mode", "unknown")
        ans_source = res.get("answer_source", "unknown")
        gen_passed = bool(res.get("generated_passed_check", False))
        raw_gen = str(res.get("raw_generated_answer", "")).replace("\n", "\\n")[:120]
        fail_reason = str(res.get("grounding_failure_reason", ""))

        doc_match = (retrieved_doc == expected_doc) if expected_doc else True
        fact_match = all(fact.lower() in ans_text.lower() for fact in expected_facts)
        first3_fact = str(fact_match) if idx <= 3 else "N/A"
        body_only = ans_text.split("\n\nSources:")[0]
        rep_3grams = find_repeated_3grams(body_only)
        # Task 2: Skip repeated-3-gram check when answer_source == "extractive"
        has_repeats = False if ans_source == "extractive" else has_repeated_3gram(body_only)
        has_braces = ("{" in body_only) or ("}" in body_only) or ("```" in body_only)
        passed = doc_match and fact_match and (not has_repeats) and (not has_braces)

        # Also inspect per-chunk cosine scores across all indexed chunks for abstention diagnostics
        q_vec = rag._embed_texts([question])[0]
        all_hits = rag.hybrid_retrieve(question, top_k=len(records_snapshot))
        top_hit_info = (
            f"{all_hits[0].doc_name} (cosine={all_hits[0].cosine_score:.4f}, rrf={all_hits[0].rrf_score:.4f})"
            if all_hits
            else "none"
        )
        oracle_chunks = []
        for c_idx, rec in enumerate(records_snapshot):
            if all(fact.lower() in rec["text"].lower() for fact in expected_facts):
                c_cos = _dot(q_vec, rec["embedding"])
                # Find rank in hybrid_retrieve
                rrf_rank = next(
                    (r for r, h in enumerate(all_hits, 1) if h.chunk_id == rec["chunk_id"]),
                    -1,
                )
                oracle_chunks.append(
                    {
                        "chunk_index": c_idx,
                        "doc_name": rec["doc_name"],
                        "cosine_score": round(c_cos, 4),
                        "hybrid_rank": rrf_rank,
                        "preview": rec["text"].replace("\n", " ")[:110],
                    }
                )

        results.append(
            {
                "q_num": idx,
                "question": question,
                "expected_doc": expected_doc,
                "expected_facts": expected_facts,
                "retrieved_doc": retrieved_doc,
                "mode": mode,
                "best_cosine": res.get("best_cosine", 0.0),
                "answer_source": ans_source,
                "generated_passed_check": gen_passed,
                "raw_generated_answer": raw_gen,
                "grounding_failure_reason": fail_reason,
                "fact_present": fact_match,
                "first3_fact": first3_fact,
                "has_repeats": has_repeats,
                "repeated_3grams": rep_3grams,
                "final_answer_body": body_only,
                "passed": passed,
                "top_hit_info": top_hit_info,
                "oracle_chunks": oracle_chunks,
            }
        )

    del rag, engine
    gc.collect()
    return results, records_snapshot


def _print_source_pass_rates(label: str, results: List[Dict[str, Any]]) -> None:
    """Prints pass rates separately for answer_source=generated and answer_source=extractive."""
    gen_rows = [r for r in results if r["answer_source"] == "generated"]
    ext_rows = [r for r in results if r["answer_source"] == "extractive"]

    gen_pass = sum(1 for r in gen_rows if r["passed"])
    ext_pass = sum(1 for r in ext_rows if r["passed"])
    gen_pct = (gen_pass / len(gen_rows) * 100.0) if gen_rows else 0.0
    ext_pct = (ext_pass / len(ext_rows) * 100.0) if ext_rows else 0.0

    print(
        f"  [{label}] Pass Rate by answer_source:\n"
        f"    • answer_source=generated : {gen_pass}/{len(gen_rows)} ({gen_pct:.1f}%)\n"
        f"    • answer_source=extractive: {ext_pass}/{len(ext_rows)} ({ext_pct:.1f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-Precision (BF16 vs INT8) RAG Evaluation Suite")
    parser.add_argument(
        "--questions",
        type=str,
        default=str(DEFAULT_QUESTIONS_PATH),
        help=f"Path to JSON questions file (default: {DEFAULT_QUESTIONS_PATH})",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=36,
        help="Max new tokens per question (default: 36)",
    )
    parser.add_argument(
        "--answer-mode",
        type=str,
        choices=["extractive", "generated", "auto"],
        default="auto",
        help="Answer synthesis mode for evaluation (default: 'auto' to test generated + fallback)",
    )
    args = parser.parse_args()

    q_path = Path(args.questions)
    if not q_path.is_file():
        q_path = PROJECT_ROOT / args.questions
    questions = load_questions(q_path)

    print("=" * 124)
    print(
        f"  📊 NORTHH DHRUVA 500M — SIDE-BY-SIDE RAG EVALUATION (BF16 vs INT8) | "
        f"answer_mode={args.answer_mode} | Questions: {q_path}"
    )
    print("=" * 124)

    int8_results, _ = _evaluate_single_quant(
        "int8",
        questions,
        max_new_tokens=args.max_new_tokens,
        answer_mode=args.answer_mode,
        reingest=True,
    )
    bf16_results, _ = _evaluate_single_quant(
        "bf16",
        questions,
        max_new_tokens=args.max_new_tokens,
        answer_mode=args.answer_mode,
        reingest=False,
    )

    print("\n" + "=" * 124)
    print("  1. SIDE-BY-SIDE COMPARISON TABLE (--quant bf16 vs --quant int8)")
    print("=" * 124)

    for r_bf16, r_int8 in zip(bf16_results, int8_results):
        qn = r_bf16["q_num"]
        print(f"\n--- Q{qn:02d}: {r_bf16['question']} (expected_doc={r_bf16['expected_doc']}, facts={r_bf16['expected_facts']}) ---")
        for label, r in (("bf16", r_bf16), ("int8", r_int8)):
            status = "PASS" if r["passed"] else "FAIL"
            print(
                f"  [{label.upper()} | {status}] doc={r['retrieved_doc']:23s} | mode={r['mode']:12s} | "
                f"answer_source={r['answer_source']:10s} | generated_passed_check={str(r['generated_passed_check']):5s} | "
                f"fact={str(r['fact_present']):5s} | first3_fact={r['first3_fact']:5s} | repeats={str(r['has_repeats']):5s}"
            )
            print(f"    grounding_failure_reason: {r['grounding_failure_reason']}")
            print(f"    raw_generated_answer:     {r['raw_generated_answer']!r}")

    # Summary statistics per quant mode
    n_total = max(1, len(questions))
    bf16_pass = sum(1 for r in bf16_results if r["passed"])
    int8_pass = sum(1 for r in int8_results if r["passed"])
    bf16_gen_cnt = sum(1 for r in bf16_results if r["answer_source"] == "generated")
    int8_gen_cnt = sum(1 for r in int8_results if r["answer_source"] == "generated")
    bf16_gen_check_cnt = sum(1 for r in bf16_results if r["generated_passed_check"])
    int8_gen_check_cnt = sum(1 for r in int8_results if r["generated_passed_check"])

    print("\n" + "=" * 124)
    print("  SUMMARY METRICS PER QUANT MODE & PASS RATE BY ANSWER_SOURCE")
    print("=" * 124)
    print(
        f"  --quant bf16: Overall Pass Rate = {bf16_pass}/{n_total} ({bf16_pass / n_total * 100:.1f}%) | "
        f"answer_source=generated: {bf16_gen_cnt}/{n_total} ({bf16_gen_cnt / n_total * 100:.1f}%) | "
        f"generated_passed_check=True: {bf16_gen_check_cnt}/{n_total} ({bf16_gen_check_cnt / n_total * 100:.1f}%)"
    )
    _print_source_pass_rates("BF16", bf16_results)
    print(
        f"  --quant int8: Overall Pass Rate = {int8_pass}/{n_total} ({int8_pass / n_total * 100:.1f}%) | "
        f"answer_source=generated: {int8_gen_cnt}/{n_total} ({int8_gen_cnt / n_total * 100:.1f}%) | "
        f"generated_passed_check=True: {int8_gen_check_cnt}/{n_total} ({int8_gen_check_cnt / n_total * 100:.1f}%)"
    )
    _print_source_pass_rates("INT8", int8_results)

    # 2. Q08 Investigation
    if len(int8_results) >= 8:
        q8 = int8_results[7]
        print("\n" + "=" * 124)
        print("  2. Q08 REPEAT INVESTIGATION")
        print("=" * 124)
        print(f"  Question:        {q8['question']}")
        print(f"  Final Answer:    {q8['final_answer_body']}")
        print(f"  Flagged 3-grams: {q8['repeated_3grams']}")

    # 3. Abstained Questions Diagnostic Report
    abstained = [r for r in int8_results if r["mode"] == "rag_abstain"]
    print("\n" + "=" * 124)
    print(f"  3. ABSTAINED QUESTIONS DIAGNOSTIC REPORT ({len(abstained)} questions)")
    print("=" * 124)
    for r in abstained:
        print(f"\n  [Q{r['q_num']:02d}] {r['question']}")
        print(f"    best_cosine:        {r['best_cosine']:.4f} (abstain band: 0.38 <= best_cosine < 0.48)")
        print(f"    Top retrieved hit:  {r['top_hit_info']}")
        print(f"    Expected facts:     {r['expected_facts']} in {r['expected_doc']}")
        print(f"    Oracle chunk(s) containing expected facts:")
        for oc in r["oracle_chunks"]:
            print(
                f"      -> Chunk #{oc['chunk_index']} ({oc['doc_name']}) | "
                f"cosine={oc['cosine_score']:.4f} | hybrid_retrieve_rank=#{oc['hybrid_rank']} | "
                f"text='{oc['preview']}...'"
            )
    print("=" * 124)


if __name__ == "__main__":
    main()
