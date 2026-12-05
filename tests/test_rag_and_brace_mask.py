"""Pytest tests for Task 1 (brace/code-fence logit mask) and Task 2 (shared persisted RAG index)."""

import os
from pathlib import Path
from typing import List
import pytest
import torch

from configs.model_config import DhruvaConfig
from src.inference.engine import BRACE_CHARS, DhruvaEngine, compute_brace_token_ids
from src.models.dhruva_lm import DhruvaForCausalLM
from src.rag.pipeline import (
    DEFAULT_INDEX_DIR,
    DhruvaRAGPipeline,
    check_answer_grounding,
    extract_best_sentences,
    sanitize_plain_text_output,
)
from src.tokenizer.byte_bpe import ByteBPETokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = PROJECT_ROOT / "data" / "tokenizer_32k"


@pytest.fixture(scope="module")
def tokenizer() -> ByteBPETokenizer:
    tok = ByteBPETokenizer()
    tok.load(str(TOKENIZER_DIR))
    return tok


def test_brace_mask_excludes_eos_and_includes_braces(tokenizer: ByteBPETokenizer) -> None:
    """(a) The brace mask contains no EOS id and contains ids for '{' and '}'."""
    banned = set(compute_brace_token_ids(tokenizer))
    assert tokenizer.eos_token_id not in banned
    assert tokenizer.bos_token_id not in banned
    assert tokenizer.pad_token_id not in banned

    open_brace_ids = tokenizer.encode("{")
    close_brace_ids = tokenizer.encode("}")
    assert len(open_brace_ids) >= 1 and all(tid in banned for tid in open_brace_ids)
    assert len(close_brace_ids) >= 1 and all(tid in banned for tid in close_brace_ids)

    # Every token in the vocabulary that decodes with '{', '}' or '```' must be in banned
    for tid in range(tokenizer.vocab_size):
        decoded = tokenizer.decode([tid])
        if any(ch in decoded for ch in BRACE_CHARS):
            assert tid in banned, f"Token {tid} ({decoded!r}) missing from brace mask"


def test_plain_text_generation_contains_no_braces_even_when_model_favors_braces(
    tokenizer: ByteBPETokenizer,
) -> None:
    """(b) A full plain-text generation on a fixed prompt contains no brace characters."""
    # Build a lightweight DhruvaEngine-backed instance whose model heavily biases '{' and '}' logits
    engine = DhruvaEngine.__new__(DhruvaEngine)
    engine.device = "cpu"
    engine.loaded_format = "int8"
    engine.context_window = 256
    engine.tokenizer = tokenizer
    engine._brace_token_ids = compute_brace_token_ids(tokenizer)
    engine._brace_mask = torch.tensor(engine._brace_token_ids, dtype=torch.long, device="cpu")

    cfg = DhruvaConfig.tiny_debug()
    cfg.vocab_size = tokenizer.vocab_size
    model = DhruvaForCausalLM(cfg)
    model.eval()

    # Force the LM head to assign huge positive logits (+50.0) to '{' and '}' tokens on every step
    with torch.no_grad():
        for tid in engine._brace_token_ids[:30]:
            model.lm_head.weight.data[tid].fill_(5.0)
    engine.model = model
    engine.config = cfg

    res = engine.generate(
        prompt="How many annual leave days does ApexNova allow?",
        context=None,
        max_new_tokens=24,
        temperature=0.0,
        allow_json=False,
    )
    output_text = res["data"]
    assert isinstance(output_text, str)
    assert "{" not in output_text
    assert "}" not in output_text
    assert "```" not in output_text

    # Also verify the pipeline's post-generation safety net
    leaked = 'ApexNova allows 24 days of annual leave. { "type": "special" } }'
    cleaned = sanitize_plain_text_output(leaked)
    assert cleaned == "ApexNova allows 24 days of annual leave."
    assert "{" not in cleaned and "}" not in cleaned


def test_ingest_then_load_round_trips_same_chunk_count_across_cwds(
    tokenizer: ByteBPETokenizer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(c) Ingest-then-load round-trips the same chunk count from a different CWD."""
    assert DEFAULT_INDEX_DIR.is_absolute()

    class _DummyEngine:
        def __init__(self, tok: ByteBPETokenizer) -> None:
            self.tokenizer = tok
            self.context_window = 2048

    class _DeterministicEmbedder:
        def encode(self, texts: List[str], normalize_embeddings: bool = True, show_progress_bar: bool = False):
            return [[1.0] + [0.0] * 15 for _ in texts]

    dummy_engine = _DummyEngine(tokenizer)
    index_dir = tmp_path / "shared_rag_index"

    # CWD 1: ingest documents and persist
    cwd_one = tmp_path / "dir_one"
    cwd_one.mkdir()
    monkeypatch.chdir(cwd_one)

    rag_writer = DhruvaRAGPipeline(engine=dummy_engine, index_dir=index_dir)
    rag_writer._embedder = _DeterministicEmbedder()
    added_1 = rag_writer.ingest_text(
        "ApexNova Technologies grants 24 days of paid annual leave and 10 days carry forward.",
        doc_name="hr_policy_2026.txt",
        page=1,
    )
    added_2 = rag_writer.ingest_text(
        "IndusPay Solutions invoices use Net 30 payment terms with 18% GST.",
        doc_name="billing_invoices_q2.txt",
        page=1,
    )
    saved_path = rag_writer.save()
    expected_count = rag_writer.chunk_count
    assert expected_count == added_1 + added_2
    assert expected_count == 2
    assert saved_path.is_file()

    # CWD 2: switch to a completely different working directory and reload
    cwd_two = tmp_path / "nested" / "dir_two"
    cwd_two.mkdir(parents=True)
    monkeypatch.chdir(cwd_two)
    assert Path.cwd() == cwd_two

    rag_reader = DhruvaRAGPipeline(engine=dummy_engine, index_dir=index_dir)
    assert rag_reader.index_path == saved_path
    assert rag_reader.chunk_count == expected_count


def test_embedder_mismatch_is_refused_and_grounding_check_catches_drift(
    tokenizer: ByteBPETokenizer,
    tmp_path: Path,
) -> None:
    """Verifies embedder safety check on load and extractive grounding fallback conditions."""
    chunk = (
        "Full-time employees at ApexNova Technologies receive 24 days of paid annual leave "
        "per calendar year. Up to 10 unused annual leave days may be carried forward."
    )
    # 1. Non-ASCII script leak ('ये') on English chunk must fail grounding check
    ok_script, reason_script = check_answer_grounding(
        "ये the reference (ApexNova Technologies) at ApexNova.", chunk
    )
    assert not ok_script and reason_script == "non_ascii_script_mismatch"

    # 2. Repeated 3-gram must fail grounding check
    ok_rep, reason_rep = check_answer_grounding(
        "annual leave days annual leave days annual leave days are 24.", chunk
    )
    assert not ok_rep and reason_rep == "repeated_3gram"

    # 3. Clean grounded answer must pass
    extracted = extract_best_sentences(
        "How many annual leave days and carry-forward days does ApexNova Technologies allow?",
        chunk,
    )
    ok_ext, _ = check_answer_grounding(extracted, chunk)
    assert ok_ext
    assert "24" in extracted and "10" in extracted

    # 4. Embedder mismatch on load must raise RuntimeError
    class _DummyEngine:
        def __init__(self, tok: ByteBPETokenizer) -> None:
            self.tokenizer = tok
            self.context_window = 2048

    idx_dir = tmp_path / "mismatch_idx"
    rag = DhruvaRAGPipeline(engine=_DummyEngine(tokenizer), index_dir=idx_dir)
    rag.ingest_text(chunk, doc_name="hr_policy_2026.txt", page=1)
    rag.save()

    # Tamper with embedder_name in persisted JSON and verify reload refuses
    rag_reloaded = DhruvaRAGPipeline(engine=_DummyEngine(tokenizer), index_dir=idx_dir)
    rag_reloaded.index_embedder_name = "sentence_transformers:BAAI/bge-m3"
    with pytest.raises(RuntimeError, match="Embedder mismatch"):
        rag_reloaded._get_embedder()

    # 5. Query content term grounding check catches answers copied from unrelated chunk sentences
    invoice_chunk = (
        "Invoice INV-4821 was billed to Meridian Logistics on 2026-04-12 for Rs 6,49,000. "
        "NEFT and RTGS transfers must be remitted to HDFC Bank Account 502000884917264, IFSC Code HDFC0000240."
    )
    ok_qterm, reason_qterm = check_answer_grounding(
        "4917264, IFSC Code HDFC0000240. International SWIFT BIC HDFCXX",
        invoice_chunk,
        question="Which client was billed under invoice INV-4821 and what was the total payable amount?",
    )
    assert not ok_qterm and reason_qterm == "no_query_content_term"


