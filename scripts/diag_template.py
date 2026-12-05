#!/usr/bin/env python3
"""Prompt-Template Diagnostic (`scripts/diag_template.py`) for Northh Dhruva 500M.

Compares raw generation across 5 questions from `tests/eval_rag.py` under:
  (a) Current RAG plain-text prompt:
      `### User:\nRead the document below and answer the question concisely.\n\nDocument:\n{clean_context}\n\nQuestion: {question}\nAnswer:\n\n### Assistant:\n`
  (b) Exact Stage 3 SFT-format prompt:
      `### User:\nContext:\n{clean_context}\n\nInstruction:\n{question}\n\n### Assistant:\n`

Both run with `allow_json=False`, NO brace mask (`apply_brace_mask=False`), and NO grounding fallback,
in both `--quant bf16` and `--quant int8`. Prints raw outputs side by side.
"""

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
from src.rag.pipeline import DEFAULT_INDEX_DIR, DhruvaRAGPipeline
from tests.eval_rag import load_questions, DEFAULT_QUESTIONS_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 SFT vs RAG Prompt-Template Diagnostic")
    parser.add_argument(
        "--quant",
        type=str,
        choices=["int8", "bf16", "both"],
        default="both",
        help="Quantization mode(s) to run (default: 'both')",
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    all_qs = load_questions(DEFAULT_QUESTIONS_PATH)
    # Pick 5 questions spanning both documents: Q01, Q02, Q03, Q09, Q12
    sample_indices = [0, 1, 2, 8, 11]
    picked_qs = [(idx + 1, all_qs[idx][0]) for idx in sample_indices]
    quants = ("int8", "bf16") if args.quant == "both" else (args.quant,)

    print("=" * 120)
    print("  🔬 NORTHH DHRUVA 500M — PROMPT-TEMPLATE DIAGNOSTIC (`scripts/diag_template.py`)")
    print("=" * 120)
    print("  Template (a) [Current RAG plain-text path in pipeline.py]:")
    print("    ### User:\\nRead the document below and answer the question concisely.\\n\\nDocument:\\n{clean_context}\\n\\nQuestion: {question}\\nAnswer:\\n\\n### Assistant:\\n")
    print("  Template (b) [Exact Stage 3 SFT format]:")
    print("    ### User:\\nContext:\\n{clean_context}\\n\\nInstruction:\\n{question}\\n\\n### Assistant:\\n")
    print("  Settings: allow_json=False, apply_brace_mask=False (NO brace mask), NO grounding fallback")
    print("=" * 120, flush=True)

    # Retrieve the top chunk context once for each of the 5 questions
    contexts: Dict[int, str] = {}
    outputs: Dict[str, Dict[int, Tuple[str, str]]] = {q: {} for q in quants}

    for quant in quants:
        resolved_dir = resolve_or_download_model_dir(quant=quant)
        engine = DhruvaEngine(model_dir=resolved_dir, quant=quant, context_window=2048)

        if not contexts:
            rag = DhruvaRAGPipeline(engine=engine, index_dir=DEFAULT_INDEX_DIR)
            for q_num, q_text in picked_qs:
                hits = rag.hybrid_retrieve(q_text, top_k=1)
                contexts[q_num] = hits[0].text.strip() if hits else ""
            del rag

        for q_num, q_text in picked_qs:
            ctx = contexts[q_num]
            # (a) Current RAG plain-text prompt
            prose_prompt = (
                "Read the document below and answer the question concisely.\n\n"
                f"Document:\n{ctx}\n\n"
                f"Question: {q_text}\n"
                "Answer:"
            )
            res_a = engine.generate(
                prompt=prose_prompt,
                context=None,
                max_new_tokens=16,
                temperature=0.0,
                allow_json=False,
                apply_brace_mask=False,
            )
            time.sleep(0.3)
            # (b) Exact Stage 3 SFT format (`Context:\n...\n\nInstruction:\n...`)
            res_b = engine.generate(
                prompt=q_text,
                context=ctx,
                max_new_tokens=16,
                temperature=0.0,
                allow_json=False,
                apply_brace_mask=False,
            )
            time.sleep(0.3)
            raw_a = str(res_a.get("raw", "")).replace("\n", "\\n")[:130]
            raw_b = str(res_b.get("raw", "")).replace("\n", "\\n")[:130]
            outputs[quant][q_num] = (raw_a, raw_b)
            print(f"  [{quant.upper()} | Q{q_num:02d}] (a)={raw_a!r} | (b)={raw_b!r}", flush=True)

        del engine
        gc.collect()
        time.sleep(1.0)

    for q_num, q_text in picked_qs:
        print(f"\n--- Q{q_num:02d}: {q_text} ---")
        for quant in quants:
            raw_a, raw_b = outputs[quant][q_num]
            print(f"  [{quant.upper()} | (a) Current RAG Prompt]: {raw_a!r}")
            print(f"  [{quant.upper()} | (b) Exact SFT Prompt ]: {raw_b!r}")

    print("\n" + "=" * 120)


if __name__ == "__main__":
    main()
