#!/usr/bin/env python3
"""One-Command Global CLI for Northh Dhruva 500M:
- `dhruva ingest <file> [<file> ...]` — Ingest PDF or text documents into `<repo>/data/rag_index/rag_index.json`
- `dhruva ask "<question>"` — Similarity-gated bilingual RAG query with conversational fallback
- `dhruva run --quant [bf16|int8]` — Interactive chat & JSON extraction CLI
- `dhruva serve --port 8000` — FastAPI server (`/v1/generate`, `/v1/rag/ingest`, `/v1/rag/query`, `/health`)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.pipeline import DEFAULT_INDEX_DIR

DEFAULT_HF_REPO_ID = os.environ.get("DHRUVA_HF_REPO", "northh-ai/dhruva-500m-instruct-json")


def resolve_or_download_model_dir(
    model_dir: str = "release/dhruva-500m-instruct-json",
    quant: str = "bf16",
    repo_id: str = DEFAULT_HF_REPO_ID,
) -> str:
    """Finds local release directory or selectively downloads requested precision from Hugging Face Hub."""
    required_weight_file = "dhruva_500m_int8.pt" if quant == "int8" else "model.safetensors"

    local_candidates = [
        Path(model_dir),
        PROJECT_ROOT / model_dir,
        PROJECT_ROOT.parent / model_dir,
        PROJECT_ROOT.parent / "release_v3_prod-20261120T085149Z-1-001" / "release_v3_prod",
    ]
    for cand in local_candidates:
        if cand.is_dir() and (cand / "config.json").is_file() and (cand / required_weight_file).is_file():
            return str(cand.resolve())

    from huggingface_hub import snapshot_download

    if quant == "int8":
        ignore_patterns = ["*.safetensors", "model.safetensors"]
        size_hint = "~475 MB (INT8)"
    else:
        ignore_patterns = ["*.pt", "dhruva_500m_int8.pt"]
        size_hint = "~940 MB (BF16 Safetensors)"

    print(
        f"[Dhruva] Local release not found. Downloading '{repo_id}' [{size_hint}] "
        f"into Hugging Face cache (~/.cache/huggingface/hub/)..."
    )
    cached_dir = snapshot_download(
        repo_id=repo_id,
        ignore_patterns=ignore_patterns,
    )
    return str(cached_dir)


def _add_common_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--quant",
        type=str,
        choices=["bf16", "int8"],
        default="bf16",
        help="Precision format ('bf16' for model.safetensors, 'int8' for dhruva_500m_int8.pt)",
    )
    p.add_argument(
        "--model-dir",
        type=str,
        default="release/dhruva-500m-instruct-json",
        help="Local release folder (downloads from Hugging Face Hub if absent)",
    )
    p.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_HF_REPO_ID,
        help="Hugging Face Hub repository ID for auto-download fallback",
    )
    p.add_argument(
        "--context-window",
        type=int,
        default=2048,
        help="Maximum context window tokens (default: 2048)",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Max CPU threads for PyTorch (default: 4 to prevent laptop thermal/power spikes)",
    )


def _build_shared_rag_index_parser() -> argparse.ArgumentParser:
    """Shared parent parser providing `--index-dir` (defaulting to `<repo>/data/rag_index`)."""
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--index-dir",
        "--index-path",
        dest="index_dir",
        type=str,
        default=str(DEFAULT_INDEX_DIR),
        help=f"Directory (or .json file) for persisted RAG index (default: {DEFAULT_INDEX_DIR})",
    )
    return parent


def _resolve_input_files(raw_paths: List[str]) -> List[Path]:
    """Resolves input file or directory arguments against CWD and PROJECT_ROOT."""
    resolved: List[Path] = []
    for raw in raw_paths:
        candidates = [Path(raw), PROJECT_ROOT / raw]
        matched = None
        for cand in candidates:
            if cand.exists():
                matched = cand.resolve()
                break
        if matched is None:
            raise FileNotFoundError(f"File or directory not found: {raw}")
        if matched.is_dir():
            for child in sorted(matched.iterdir()):
                if child.is_file() and child.suffix.lower() in (".pdf", ".txt", ".md"):
                    resolved.append(child.resolve())
        else:
            resolved.append(matched)
    return resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dhruva",
        description="Northh Dhruva 500M — Bilingual (English/Hindi), Structured JSON & RAFT RAG CLI",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)
    rag_index_parent = _build_shared_rag_index_parser()

    # 1. `dhruva run`
    run_parser = subparsers.add_parser(
        "run",
        help="Start interactive chat / JSON extraction REPL or run a single prompt",
    )
    _add_common_model_args(run_parser)
    run_parser.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens")
    run_parser.add_argument("--prompt", type=str, default=None, help="Optional single prompt")
    run_parser.add_argument("--context", type=str, default=None, help="Optional context block")

    # 2. `dhruva serve`
    serve_parser = subparsers.add_parser(
        "serve",
        parents=[rag_index_parent],
        help="Launch FastAPI server (/v1/generate, /v1/rag/ingest, /v1/rag/query, /health)",
    )
    _add_common_model_args(serve_parser)
    serve_parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    serve_parser.add_argument("--host", type=str, default="0.0.0.0", help="Host (default: 0.0.0.0)")

    # 3. `dhruva ingest`
    ingest_parser = subparsers.add_parser(
        "ingest",
        parents=[rag_index_parent],
        help=f"Ingest one or more PDF/text files into the persisted RAG index ({DEFAULT_INDEX_DIR})",
    )
    _add_common_model_args(ingest_parser)
    ingest_parser.add_argument(
        "paths",
        nargs="+",
        type=str,
        help="One or more PDF or UTF-8 text files (or directories) to ingest",
    )
    ingest_parser.add_argument("--doc-name", type=str, default=None, help="Optional document display name")

    # 4. `dhruva ask`
    ask_parser = subparsers.add_parser(
        "ask",
        parents=[rag_index_parent],
        help="Ask a question against the persisted RAG index with similarity gating",
    )
    _add_common_model_args(ask_parser)
    ask_parser.add_argument("question", type=str, help="Question or greeting in English or Hindi")
    ask_parser.add_argument("--top-k", type=int, default=2, help="Number of chunks to retrieve (default: 2)")
    ask_parser.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens")
    ask_parser.add_argument(
        "--output-mode",
        type=str,
        choices=["auto", "json", "table", "specs_card"],
        default="auto",
        help="Output mode ('auto', 'json', 'table', or 'specs_card')",
    )
    ask_parser.add_argument(
        "--answer-mode",
        type=str,
        choices=["extractive", "generated", "auto"],
        default="extractive",
        help="Plain-text RAG answer mode ('extractive' default, 'generated', or 'auto')",
    )
    ask_parser.add_argument(
        "--json",
        dest="force_json",
        action="store_true",
        help="Shortcut for structured JSON output (--output-mode json)",
    )
    ask_parser.add_argument(
        "--threshold",
        type=float,
        default=0.38,
        help="Cosine similarity threshold for RAG gating (default: 0.38)",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    import torch

    if getattr(args, "threads", None) and args.threads > 0:
        torch.set_num_threads(args.threads)

    from src.inference.engine import DhruvaEngine
    from src.rag.pipeline import DhruvaRAGPipeline
    from src.tokenizer.byte_bpe import ByteBPETokenizer
    from scripts.serve_dhruva import create_fastapi_app, run_cli_mode

    resolved_dir = resolve_or_download_model_dir(
        model_dir=args.model_dir,
        quant=args.quant,
        repo_id=args.repo_id,
    )

    if args.subcommand == "ingest":
        try:
            target_files = _resolve_input_files(args.paths)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

        class _TokenizerOnlyEngine:
            def __init__(self, tok_dir: str, ctx_win: int) -> None:
                self.tokenizer = ByteBPETokenizer()
                self.tokenizer.load(tok_dir)
                self.context_window = ctx_win

        light_engine = _TokenizerOnlyEngine(resolved_dir, args.context_window)
        rag = DhruvaRAGPipeline(engine=light_engine, index_dir=args.index_dir)
        # Reset index before fresh multi-file CLI ingest if requested or keep cumulative
        rag._records = []
        added_total = 0
        for file_path in target_files:
            doc_label = args.doc_name if (args.doc_name and len(target_files) == 1) else file_path.name
            if file_path.suffix.lower() == ".pdf":
                added = rag.ingest_pdf(str(file_path), doc_name=doc_label)
            else:
                raw_text = file_path.read_text(encoding="utf-8", errors="replace")
                added = rag.ingest_text(raw_text, doc_name=doc_label, page=1)
            added_total += added
            print(f"[Dhruva RAG] Ingested '{doc_label}' -> +{added} chunk(s)")

        saved_path = rag.save()
        print(
            f"[Dhruva RAG] Persisted index: path={saved_path} | "
            f"added={added_total} | total_chunks={rag.chunk_count}"
        )
        return

    engine = DhruvaEngine(
        model_dir=resolved_dir,
        quant=args.quant,
        context_window=args.context_window,
    )

    if args.subcommand == "run":
        if args.prompt is not None:
            res = engine.generate(
                prompt=args.prompt,
                context=args.context,
                max_new_tokens=args.max_new_tokens,
            )
            print(
                f"\n[Dhruva | quant={args.quant} | ui_component={res['ui_component']} | "
                f"format={res['format']} | {res['tokens_generated']} tokens | {res['latency_ms']} ms]:"
            )
            if res["format"] == "structured_json":
                print(json.dumps(res["data"], indent=2, ensure_ascii=False))
            else:
                print(res["data"])
            return

        run_cli_mode(engine, default_max_tokens=args.max_new_tokens)

    elif args.subcommand == "serve":
        import uvicorn

        app = create_fastapi_app(engine, index_dir=args.index_dir)
        uvicorn.run(app, host=args.host, port=args.port)

    elif args.subcommand == "ask":
        rag = DhruvaRAGPipeline(
            engine=engine,
            index_dir=args.index_dir,
            similarity_threshold=args.threshold,
        )
        if rag.chunk_count == 0:
            print(
                f"Error: RAG index at '{rag.index_path}' contains 0 chunks. "
                f"Please run `python -m src.cli ingest <file> ...` first.",
                file=sys.stderr,
            )
            sys.exit(1)

        effective_mode = "json" if getattr(args, "force_json", False) else args.output_mode
        res = rag.query(
            question=args.question,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            output_mode=effective_mode,
            answer_mode=args.answer_mode,
        )
        print(
            f"\n[Dhruva RAG | mode={res['mode']} | answer_source={res.get('answer_source', 'generated')} | "
            f"best_cosine={res['best_cosine']} | index={rag.index_path} | chunks={rag.chunk_count} | "
            f"ui_component={res['ui_component']} | {res['tokens_generated']} tokens | {res['latency_ms']} ms]:"
        )
        if res["format"] == "structured_json":
            print(json.dumps(res["data"], indent=2, ensure_ascii=False))
            if res.get("citations"):
                print(f"\n{res['citations']}")
        else:
            print(res["data"])


if __name__ == "__main__":
    main()
