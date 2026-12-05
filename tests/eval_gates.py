#!/usr/bin/env python3
"""Similarity Gate Calibration Suite (`tests/eval_gates.py`) for Northh Dhruva 500M.

Evaluates `best_cosine` across:
  - 15 Answerable Questions (`tests/eval_holdout.json`)
  - 15 Unanswerable Questions about topics absent from the docs, including near-miss
    domain questions (another company's leave policy, non-existent invoice IDs, absent
    HR/billing benefits) and general out-of-domain queries.

Prints the `best_cosine` distributions for both groups and computes the thresholds
that best separate them for the lexical embedder (`LightweightCharNgramEmbedder`)
without auto-applying them.
"""

import json
import statistics
import sys
from pathlib import Path
from typing import List, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.pipeline import DEFAULT_INDEX_DIR, DhruvaRAGPipeline
from src.tokenizer.byte_bpe import ByteBPETokenizer
from tests.eval_rag import DEFAULT_QUESTIONS_PATH, load_questions


# 15 Unanswerable Questions (including near-miss company/policy/billing questions and general queries)
UNANSWERABLE_QUESTIONS: List[Tuple[str, str]] = [
    # Near-miss HR / another company's leave & benefit policies (8 questions)
    ("near_miss", "How many annual leave days and carry-forward days does Infosys Technologies allow?"),
    ("near_miss", "What is the paternity leave policy for full-time employees at Tata Consultancy Services?"),
    ("near_miss", "What is the monthly gym membership and pet insurance reimbursement limit at ApexNova?"),
    ("near_miss", "How many stock options (ESOPs) do new engineering joiners receive at Wipro?"),
    ("near_miss", "What is the retirement gratuity payout formula after 10 years at HCL Technologies?"),
    # Near-miss Billing / absent invoice IDs & payment methods (5 questions)
    ("near_miss", "What is the invoice amount and status for Invoice INV-9999 billed to Razorpay?"),
    ("near_miss", "What is the cryptocurrency Bitcoin payment processing fee on Stripe invoices?"),
    ("near_miss", "What is the quarterly revenue target for Zoho Corporation in Q4 2027?"),
    ("near_miss", "What is the penalty for bounced cheques on Paytm enterprise accounts?"),
    ("near_miss", "What is the free trial duration for AWS Bedrock enterprise customers?"),
    # General out-of-domain / conversational questions (5 questions)
    ("general_ood", "Hello, how are you doing today?"),
    ("general_ood", "What is the ticket price for the Mumbai to Ahmedabad bullet train?"),
    ("general_ood", "Who won the ICC Cricket World Cup in 2023?"),
    ("general_ood", "What is the boiling point of nitrogen in degrees Celsius?"),
    ("general_ood", "How do I bake a sourdough bread loaf at home?"),
]


class _TokenizerOnlyEngine:
    def __init__(self, tok_dir: Path) -> None:
        self.tokenizer = ByteBPETokenizer()
        self.tokenizer.load(str(tok_dir))
        self.context_window = 2048


def _print_dist(label: str, scores: List[float]) -> None:
    s_sorted = sorted(scores)
    n = len(s_sorted)
    p25 = s_sorted[max(0, int(0.25 * (n - 1)))]
    med = statistics.median(s_sorted)
    p75 = s_sorted[min(n - 1, int(0.75 * (n - 1)))]
    mean = statistics.mean(s_sorted)
    print(
        f"  {label:38s} (n={n:2d}): "
        f"min={min(s_sorted):.4f} | p25={p25:.4f} | median={med:.4f} | "
        f"mean={mean:.4f} | p75={p75:.4f} | max={max(s_sorted):.4f}"
    )


def main() -> None:
    tok_dir = PROJECT_ROOT / "data" / "tokenizer_32k"
    rag = DhruvaRAGPipeline(
        engine=_TokenizerOnlyEngine(tok_dir),
        index_dir=DEFAULT_INDEX_DIR,
        chunk_tokens=280,
        chunk_overlap=40,
    )

    if rag.chunk_count == 0:
        hr_path = PROJECT_ROOT / "data" / "docs" / "hr_policy_2026.txt"
        bill_path = PROJECT_ROOT / "data" / "docs" / "billing_invoices_q2.txt"
        rag.ingest_text(hr_path.read_text(encoding="utf-8"), doc_name=hr_path.name, page=1)
        rag.ingest_text(bill_path.read_text(encoding="utf-8"), doc_name=bill_path.name, page=1)
        rag.save()

    answerable_qs = load_questions(DEFAULT_QUESTIONS_PATH)

    ans_scores: List[float] = []
    unans_all_scores: List[float] = []
    near_miss_scores: List[float] = []
    general_ood_scores: List[float] = []

    print("=" * 116)
    print("  📏 NORTHH DHRUVA 500M — SIMILARITY GATE CALIBRATION (`tests/eval_gates.py`)")
    print("=" * 116)
    print(f"  Active Embedder: {rag.index_embedder_name} (dim={rag.index_embedding_dim}) | Chunks: {rag.chunk_count}")
    print("-" * 116)

    print("\n[Group A] 15 Answerable Questions:")
    for idx, (q, exp_doc, _) in enumerate(answerable_qs, 1):
        hits = rag.hybrid_retrieve(q, top_k=2)
        best_cos = max((h.cosine_score for h in hits), default=0.0)
        top_doc = hits[0].doc_name if hits else "none"
        ans_scores.append(best_cos)
        print(f"  A{idx:02d} | best_cosine={best_cos:.4f} | top_doc={top_doc:23s} | Q: {q}")

    print("\n[Group B] 15 Unanswerable Questions (10 Near-Miss Domain + 5 General Out-of-Domain):")
    for idx, (subkind, q) in enumerate(UNANSWERABLE_QUESTIONS, 1):
        hits = rag.hybrid_retrieve(q, top_k=2)
        best_cos = max((h.cosine_score for h in hits), default=0.0)
        top_doc = hits[0].doc_name if hits else "none"
        unans_all_scores.append(best_cos)
        if subkind == "near_miss":
            near_miss_scores.append(best_cos)
        else:
            general_ood_scores.append(best_cos)
        print(f"  U{idx:02d} [{subkind:11s}] | best_cosine={best_cos:.4f} | top_doc={top_doc:23s} | Q: {q}")

    print("\n" + "=" * 116)
    print("  BEST_COSINE DISTRIBUTIONS")
    print("=" * 116)
    _print_dist("Answerable (Group A)", ans_scores)
    _print_dist("Unanswerable - All (Group B)", unans_all_scores)
    _print_dist("Unanswerable - Near-Miss (Group B1)", near_miss_scores)
    _print_dist("Unanswerable - General OOD (Group B2)", general_ood_scores)

    # Grid search optimal abstain_threshold (separating Answerable >= T from Unanswerable < T)
    candidates = sorted(set([round(x, 4) for x in ans_scores + unans_all_scores]))
    best_t = 0.48
    best_acc = -1.0
    best_tp_tn = (0, 0)

    for i in range(len(candidates) - 1):
        t = round((candidates[i] + candidates[i + 1]) / 2.0, 4)
        tp = sum(1 for s in ans_scores if s >= t)
        tn = sum(1 for s in unans_all_scores if s < t)
        acc = (tp + tn) / float(len(ans_scores) + len(unans_all_scores))
        if acc > best_acc:
            best_acc = acc
            best_t = t
            best_tp_tn = (tp, tn)

    # Optimal similarity_threshold separating General OOD (< T_conv) from Near-Miss/Domain (>= T_conv)
    max_ood = max(general_ood_scores)
    min_near_miss = min(near_miss_scores)
    rec_conv_t = round((max_ood + min_near_miss) / 2.0, 4)

    # Current BGE-M3 threshold performance on the 30-question calibration set
    cur_tp = sum(1 for s in ans_scores if s >= 0.48)
    cur_tn = sum(1 for s in unans_all_scores if s < 0.48)
    cur_acc = (cur_tp + cur_tn) / 30.0

    print("\n" + "=" * 116)
    print("  CALIBRATION RESULTS FOR `LightweightCharNgramEmbedder` (NOT AUTO-APPLIED)")
    print("=" * 116)
    print(
        f"  Current BGE-M3 Thresholds (0.38 / 0.48): "
        f"Answerable Recall = {cur_tp}/15 ({cur_tp / 15 * 100:.1f}%), "
        f"Unanswerable Rejection = {cur_tn}/15 ({cur_tn / 15 * 100:.1f}%), "
        f"Combined Accuracy = {cur_tp + cur_tn}/30 ({cur_acc * 100:.1f}%)"
    )
    print(
        f"  Recommended `similarity_threshold` (Conversational Fallback Gate): {rec_conv_t:.4f} "
        f"(separates General OOD max={max_ood:.4f} from Near-Miss min={min_near_miss:.4f})"
    )
    print(
        f"  Recommended `abstain_threshold`    (Grounded vs Abstain Gate):     {best_t:.4f} "
        f"(Answerable Recall = {best_tp_tn[0]}/15 [{best_tp_tn[0] / 15 * 100:.1f}%], "
        f"Unanswerable Rejection = {best_tp_tn[1]}/15 [{best_tp_tn[1] / 15 * 100:.1f}%], "
        f"Combined Accuracy = {sum(best_tp_tn)}/30 [{best_acc * 100:.1f}%])"
    )
    print("=" * 116)


if __name__ == "__main__":
    main()
