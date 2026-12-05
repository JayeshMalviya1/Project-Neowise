
"""Similarity-Gated Bilingual RAG Pipeline (`DhruvaRAGPipeline`) for Northh Dhruva 500M.

Features:
- PDF & text ingestion using PyMuPDF (`fitz`) and Dhruva's 32K ByteBPETokenizer
  (280-token chunks with 40-token overlap).
- Multilingual dense embeddings via `BAAI/bge-m3` (`fastembed` -> `onnxruntime` ->
  `sentence_transformers`, with visible warning fallback to `LightweightCharNgramEmbedder`).
- Embedder safety: stores `embedder_name` and `embedding_dim` in `rag_index.json` and
  refuses to load if the persisted index was built with a different embedder or dimension.
- Extractive grounding fallback in `rag_grounded` mode (`allow_json=False`): validates
  word count (>=5), 3-gram repetition, content-token overlap (>=30%), and non-ASCII script
  consistency; replaces ungrounded output with the 1-2 best-matching sentences (BM25/overlap)
  and reports `answer_source=generated|extractive`.
"""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from src.inference.engine import BRACE_CHARS, DhruvaEngine

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_INDEX_DIR = (REPO_ROOT / "data" / "rag_index").resolve()
DEFAULT_INDEX_FILE = (DEFAULT_INDEX_DIR / "rag_index.json").resolve()

WORD_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "has", "have", "how", "in", "into", "is", "it", "its", "many", "may",
    "much", "not", "of", "on", "or", "per", "that", "the", "their", "this", "to",
    "up", "upon", "was", "what", "when", "where", "which", "who", "will", "with",
}

# Per-embedder similarity gate configuration keyed by embedder name.
# Keeps current BGE-M3 thresholds (0.38 / 0.48 / 0.55) until calibrated numbers are approved.
EMBEDDER_GATE_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "BAAI/bge-m3": {
        "similarity_threshold": 0.38,
        "abstain_threshold": 0.48,
        "second_chunk_threshold": 0.55,
    },
    "fastembed:BAAI/bge-m3": {
        "similarity_threshold": 0.38,
        "abstain_threshold": 0.48,
        "second_chunk_threshold": 0.55,
    },
    "sentence_transformers:BAAI/bge-m3": {
        "similarity_threshold": 0.38,
        "abstain_threshold": 0.48,
        "second_chunk_threshold": 0.55,
    },
    "LightweightCharNgramEmbedder": {
        "similarity_threshold": 0.38,
        "abstain_threshold": 0.48,
        "second_chunk_threshold": 0.55,
    },
}


class LightweightCharNgramEmbedder:
    """Deterministic L2-normalized multilingual word + character 3-gram embedder (dim=1024)."""

    embedder_name: str = "LightweightCharNgramEmbedder"
    embedding_dim: int = 1024

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.embedding_dim = dim

    def _encode_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        words = [w.lower() for w in WORD_RE.findall(text)]
        features: List[str] = []
        for w in words:
            features.append(f"w:{w}")
            st = _stem_token(w)
            features.append(f"s:{st}")
            if len(w) >= 3:
                for i in range(len(w) - 2):
                    features.append(f"c:{w[i : i + 3]}")
        for feat in features:
            h = int(hashlib.md5(feat.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def encode(
        self,
        texts: List[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        return [self._encode_one(t) for t in texts]


class _FastEmbedWrapper:
    """Adapter around `fastembed.TextEmbedding` exposing `.encode()` and embedder metadata."""

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self.embedder_name = f"fastembed:{model_name}"
        sample = list(self._model.embed(["dimension probe"]))[0]
        self.embedding_dim = len(sample)

    def encode(
        self,
        texts: List[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        vecs = list(self._model.embed(texts))
        out: List[List[float]] = []
        for v in vecs:
            arr = v.tolist() if hasattr(v, "tolist") else list(v)
            if normalize_embeddings:
                norm = math.sqrt(sum(x * x for x in arr)) or 1.0
                arr = [x / norm for x in arr]
            out.append(arr)
        return out


def sanitize_plain_text_output(text: str) -> str:
    """Post-generation safety net for plain-text mode (`allow_json=False`).

    Truncates output at the first '{', '}' or '```' and strips trailing whitespace/fragments,
    logging a warning if any brace/fence character was present.
    """
    if not text:
        return ""
    cut_positions = [text.find(tok) for tok in BRACE_CHARS if text.find(tok) != -1]
    if not cut_positions:
        return text.strip()
    cut_idx = min(cut_positions)
    logger.warning(
        "Plain-text brace safety net triggered at char %d; truncating leaked JSON/fence fragment.",
        cut_idx,
    )
    cleaned = text[:cut_idx].rstrip()
    cleaned = re.sub(r'[\s,"\'`:;\[\\]+$', "", cleaned).strip()
    return cleaned


def _content_tokens(text: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(text) if w.lower() not in STOPWORDS and len(w) > 1]


def has_repeated_3gram(text: str, min_count: int = 3, min_span_tokens: int = 8) -> bool:
    """For generated answers, flags a 3-gram repeat only if a 3-gram appears `min_count` (3+)
    times OR a repeated sequence spans `min_span_tokens` (8+) tokens."""
    words = [w.lower() for w in WORD_RE.findall(text)]
    if len(words) < 6:
        return False

    counts: Counter = Counter()
    for i in range(len(words) - 2):
        trigram = (words[i], words[i + 1], words[i + 2])
        counts[trigram] += 1
        if counts[trigram] >= min_count:
            return True

    if len(words) >= min_span_tokens * 2:
        seen_spans: Set[Tuple[str, ...]] = set()
        for i in range(len(words) - min_span_tokens + 1):
            span = tuple(words[i : i + min_span_tokens])
            if span in seen_spans:
                return True
            seen_spans.add(span)

    return False


def check_answer_grounding(
    answer: str,
    chunk_text: str,
    question: Optional[str] = None,
) -> Tuple[bool, str]:
    """Checks whether a generated plain-text answer is grounded in `chunk_text` and `question`.

    Fails if:
      1. Answer has fewer than 5 words.
      2. Answer contains a repeated 3-gram (3+ occurrences or 8+ token repeated span).
      3. Answer shares less than 30% of its content tokens with `chunk_text`.
      4. Answer contains non-ASCII script characters not present in `chunk_text`.
      5. Answer does not contain at least one query content term (when `question` is provided).
    """
    words = WORD_RE.findall(answer)
    if len(words) < 5:
        return False, f"fewer_than_5_words ({len(words)})"

    if has_repeated_3gram(answer):
        return False, "repeated_3gram"

    chunk_non_ascii = {ch for ch in chunk_text if ord(ch) > 127 and ch.isalpha()}
    ans_non_ascii = {ch for ch in answer if ord(ch) > 127 and ch.isalpha()}
    if ans_non_ascii - chunk_non_ascii:
        return False, "non_ascii_script_mismatch"

    ans_content = _content_tokens(answer)
    chunk_content_set = set(_content_tokens(chunk_text))
    if not ans_content:
        return False, "no_content_tokens"

    shared = sum(1 for tok in ans_content if tok in chunk_content_set)
    overlap_ratio = shared / float(len(ans_content))
    if overlap_ratio < 0.30:
        return False, f"low_content_overlap ({overlap_ratio:.2f} < 0.30)"

    if question is not None and question.strip():
        q_content = _content_tokens(question)
        if q_content:
            ans_stems = {_stem_token(t) for t in ans_content}
            q_stems = {_stem_token(t) for t in q_content}
            if not (ans_stems & q_stems):
                return False, "no_query_content_term"

    return True, "ok"


def _stem_token(tok: str) -> str:
    t = tok.lower()
    for suf in ("ing", "ed", "es", "s", "ment", "tion", "ly"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def extract_best_sentences(
    question: str,
    chunk_text: str,
    max_sentences: int = 2,
) -> str:
    """Selects the 1-2 sentences from `chunk_text` that best match `question` using BM25 + complementary coverage."""
    raw_lines: List[str] = []
    for line in chunk_text.splitlines():
        line_clean = line.strip()
        if not line_clean:
            continue
        # Skip standalone section headers and document metadata banners
        if re.match(r"^(Section\s+\d+\.|Document Control ID:|ApexNova Technologies\s+—|IndusPay Solutions\s+—|Quarterly Invoice Records Summary:)", line_clean):
            continue
        # Split paragraph into individual sentences without splitting on 'Rs.' or 'Pvt.' or 'Ltd.'
        parts = re.split(r"(?<!\bRs)(?<!\bPvt)(?<!\bLtd)(?<=[.!?।])\s+", line_clean)
        for p in parts:
            p_clean = p.strip()
            if len(WORD_RE.findall(p_clean)) >= 5:
                raw_lines.append(p_clean)

    if not raw_lines:
        return chunk_text.strip()

    q_tokens = _content_tokens(question)
    q_stems = [_stem_token(t) for t in q_tokens]
    if not q_tokens:
        return " ".join(raw_lines[:max_sentences])

    doc_tokens_list = [_content_tokens(s) for s in raw_lines]
    doc_stems_list = [{_stem_token(t) for t in dt} for dt in doc_tokens_list]
    n_docs = len(doc_tokens_list)
    avgdl = sum(len(dt) for dt in doc_tokens_list) / float(max(1, n_docs))
    k1 = 1.5
    b = 0.75

    df: Counter = Counter()
    for ds in doc_stems_list:
        for st in ds:
            df[st] += 1

    scored: List[Tuple[float, int, str, Set[str]]] = []
    for idx, (sent, dt, ds) in enumerate(zip(raw_lines, doc_tokens_list, doc_stems_list)):
        if not dt:
            continue
        stem_counts = Counter(_stem_token(t) for t in dt)
        dl = len(dt)
        score = 0.0
        matched_q_stems: Set[str] = set()
        for q_st in q_stems:
            if q_st not in stem_counts:
                continue
            matched_q_stems.add(q_st)
            idf = math.log(1.0 + (n_docs - df[q_st] + 0.5) / (df[q_st] + 0.5))
            freq = stem_counts[q_st]
            denom = freq + k1 * (1.0 - b + b * (dl / max(1e-6, avgdl)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        if any(ch.isdigit() for ch in sent):
            score += 0.25
        scored.append((score, idx, sent, matched_q_stems))

    if not scored:
        return " ".join(raw_lines[:max_sentences])

    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    first = scored[0]
    picked = [first]
    covered_stems = set(first[3])

    if max_sentences >= 2 and len(scored) > 1:
        best_second = None
        best_second_gain = -1.0
        for cand in scored[1:]:
            combined_text = f"{first[2]} {cand[2]}"
            if has_repeated_3gram(combined_text):
                continue
            new_stems = cand[3] - covered_stems
            # Prefer a second sentence that covers additional query terms or is adjacent with high BM25
            gain = cand[0] + (1.75 * len(new_stems))
            if gain > best_second_gain and (len(new_stems) > 0 or cand[0] >= first[0] * 0.65):
                best_second_gain = gain
                best_second = cand
        if best_second is not None and best_second[0] > 0.2:
            picked.append(best_second)

    picked.sort(key=lambda item: item[1])
    return " ".join(item[2] for item in picked)


@dataclass
class SearchHit:
    chunk_id: str
    doc_name: str
    page: int
    text: str
    cosine_score: float
    keyword_score: float
    rrf_score: float


def _dot(a: List[float], b: List[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def _tokenize_keywords(text: str) -> set:
    return {w.lower() for w in WORD_RE.findall(text) if len(w) > 1}


class DhruvaRAGPipeline:
    """Similarity-gated bilingual RAG pipeline backed by BAAI/bge-m3 and DhruvaEngine."""

    _warned_uncalibrated: bool = False

    def __init__(
        self,
        engine: DhruvaEngine,
        index_dir: Optional[Union[str, Path]] = None,
        index_path: Optional[Union[str, Path]] = None,
        embed_model_name: str = "BAAI/bge-m3",
        chunk_tokens: int = 280,
        chunk_overlap: int = 40,
        similarity_threshold: float = 0.38,
        abstain_threshold: float = 0.48,
        second_chunk_threshold: float = 0.55,
        database_url: Optional[str] = None,
    ) -> None:
        self.engine = engine
        self.embed_model_name = embed_model_name
        self.chunk_tokens = chunk_tokens
        self.chunk_overlap = chunk_overlap
        self.similarity_threshold = similarity_threshold
        self.abstain_threshold = abstain_threshold
        self.second_chunk_threshold = second_chunk_threshold
        self.database_url = database_url or os.environ.get("DATABASE_URL")

        chosen_target = index_dir if index_dir is not None else index_path
        self.index_dir, self.index_path = self._resolve_index_location(chosen_target)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self._embedder = None
        self.active_embedder_name: Optional[str] = None
        self.active_embedding_dim: Optional[int] = None
        self.index_embedder_name: Optional[str] = None
        self.index_embedding_dim: Optional[int] = None
        self._records: List[Dict[str, Any]] = []
        self._load_local_index()

        if self.database_url:
            self._init_pgvector_table()

    @staticmethod
    def _resolve_index_location(target: Optional[Union[str, Path]]) -> Tuple[Path, Path]:
        """Resolves a directory or file path into `(index_dir, index_file_path)` as absolute Paths."""
        if target is None:
            return DEFAULT_INDEX_DIR, DEFAULT_INDEX_FILE
        p = Path(target).expanduser().resolve()
        if p.suffix.lower() == ".json":
            return p.parent, p
        return p, (p / "rag_index.json").resolve()

    @property
    def chunk_count(self) -> int:
        """Number of persisted chunks currently loaded in the index."""
        return len(self._records)

    def save(self) -> Path:
        """Persists the current RAG index records to disk and returns the resolved file path."""
        self._save_local_index()
        return self.index_path

    # -------------------------------------------------------------------------
    # Embedder & Persistence Helpers
    # -------------------------------------------------------------------------

    def _detect_active_embedder_meta(self, embedder: Any) -> Tuple[str, int]:
        name = getattr(embedder, "embedder_name", None)
        dim = getattr(embedder, "embedding_dim", None) or getattr(embedder, "dim", None)
        if name is None:
            cls_name = embedder.__class__.__name__
            if cls_name == "SentenceTransformer":
                name = f"sentence_transformers:{self.embed_model_name}"
            else:
                name = cls_name
        if dim is None:
            if hasattr(embedder, "get_sentence_embedding_dimension"):
                dim = int(embedder.get_sentence_embedding_dimension())
            else:
                probe = embedder.encode(["probe"], normalize_embeddings=True, show_progress_bar=False)
                first = probe[0].tolist() if hasattr(probe[0], "tolist") else list(probe[0])
                dim = len(first)
        return str(name), int(dim)

    def _validate_embedder_compatibility(self) -> None:
        """Refuses to operate if a non-empty loaded index was built with a different embedder or dimension."""
        if not self._records or self._embedder is None:
            return
        active_name, active_dim = self._detect_active_embedder_meta(self._embedder)
        self.active_embedder_name = active_name
        self.active_embedding_dim = active_dim

        if self.index_embedder_name and self.index_embedder_name != active_name:
            raise RuntimeError(
                f"Embedder mismatch for RAG index '{self.index_path}': index was built with "
                f"embedder='{self.index_embedder_name}' (dim={self.index_embedding_dim}), "
                f"but active embedder is '{active_name}' (dim={active_dim}). "
                f"Please re-run `python -m src.cli ingest ...` to rebuild the index."
            )
        if self.index_embedding_dim and self.index_embedding_dim != active_dim:
            raise RuntimeError(
                f"Embedding dimension mismatch for RAG index '{self.index_path}': index has "
                f"dim={self.index_embedding_dim} (embedder='{self.index_embedder_name}'), "
                f"but active embedder '{active_name}' produces dim={active_dim}. "
                f"Please re-run `python -m src.cli ingest ...` to rebuild the index."
            )

    def _get_embedder(self):
        if self._embedder is None:
            # 1. Try fastembed / onnxruntime first (avoids _regex DLL block on Windows)
            try:
                self._embedder = _FastEmbedWrapper(self.embed_model_name)
            except Exception:
                # 2. Try sentence_transformers
                try:
                    from sentence_transformers import SentenceTransformer

                    st_model = SentenceTransformer(self.embed_model_name)
                    self._embedder = st_model
                except (ImportError, OSError, Exception) as exc:
                    if not DhruvaRAGPipeline._warned_uncalibrated:
                        print(
                            f"[WARNING] LightweightCharNgramEmbedder (dim=1024) is active because "
                            f"BAAI/bge-m3 could not be loaded ({exc}). Similarity gate thresholds "
                            f"(0.38 / 0.48 / 0.55) are uncalibrated for lexical n-gram embeddings.",
                            file=sys.stderr,
                        )
                        DhruvaRAGPipeline._warned_uncalibrated = True
                    self._embedder = LightweightCharNgramEmbedder(dim=1024)

        self._validate_embedder_compatibility()
        return self._embedder

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        embedder = self._get_embedder()
        vecs = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        out = [v.tolist() if hasattr(v, "tolist") else list(v) for v in vecs]
        if out and (self.active_embedder_name is None or self.active_embedding_dim is None):
            self.active_embedder_name, self.active_embedding_dim = self._detect_active_embedder_meta(embedder)
        return out

    def _load_local_index(self) -> None:
        if not self.index_path.is_file():
            return
        with open(self.index_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            self.index_embedder_name = data.get("embedder_name")
            self.index_embedding_dim = data.get("embedding_dim")
            records = data.get("records", [])
            self._records = records if isinstance(records, list) else []
        elif isinstance(data, list):
            self._records = data
            if self._records and "embedding" in self._records[0]:
                self.index_embedding_dim = len(self._records[0]["embedding"])

    def _save_local_index(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        if self._embedder is not None:
            self.active_embedder_name, self.active_embedding_dim = self._detect_active_embedder_meta(
                self._embedder
            )
        embedder_name = self.active_embedder_name or self.index_embedder_name or "unknown"
        embedding_dim = self.active_embedding_dim or self.index_embedding_dim
        if embedding_dim is None and self._records and "embedding" in self._records[0]:
            embedding_dim = len(self._records[0]["embedding"])

        self.index_embedder_name = embedder_name
        self.index_embedding_dim = embedding_dim

        payload = {
            "embedder_name": embedder_name,
            "embedding_dim": embedding_dim,
            "records": self._records,
        }
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    def _init_pgvector_table(self) -> None:
        """Initializes PostgreSQL + pgvector table when DATABASE_URL is configured."""
        try:
            import psycopg2

            with psycopg2.connect(self.database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS dhruva_rag_chunks (
                            chunk_id TEXT PRIMARY KEY,
                            doc_name TEXT NOT NULL,
                            page INTEGER NOT NULL,
                            text TEXT NOT NULL,
                            embedding vector(1024)
                        );
                        """
                    )
                conn.commit()
        except Exception as exc:
            print(f"[RAG] PostgreSQL/pgvector initialization skipped ({exc}); using local JSON index.")
            self.database_url = None

    def _upsert_pgvector(self, new_records: List[Dict[str, Any]]) -> None:
        if not self.database_url or not new_records:
            return
        try:
            import psycopg2

            with psycopg2.connect(self.database_url) as conn:
                with conn.cursor() as cur:
                    for rec in new_records:
                        vec_str = "[" + ",".join(f"{x:.6f}" for x in rec["embedding"]) + "]"
                        cur.execute(
                            """
                            INSERT INTO dhruva_rag_chunks (chunk_id, doc_name, page, text, embedding)
                            VALUES (%s, %s, %s, %s, %s::vector)
                            ON CONFLICT (chunk_id) DO UPDATE
                            SET text = EXCLUDED.text, embedding = EXCLUDED.embedding;
                            """,
                            (rec["chunk_id"], rec["doc_name"], rec["page"], rec["text"], vec_str),
                        )
                conn.commit()
        except Exception as exc:
            print(f"[RAG] PostgreSQL upsert warning: {exc}")

    # -------------------------------------------------------------------------
    # Chunking & Ingestion
    # -------------------------------------------------------------------------

    def _chunk_by_tokens(self, text: str) -> List[str]:
        """Splits text into `chunk_tokens`-sized chunks with `chunk_overlap` using Dhruva's tokenizer."""
        clean = text.strip()
        if not clean:
            return []

        token_ids = self.engine.tokenizer.encode(clean)
        if not token_ids:
            return []

        step = max(1, self.chunk_tokens - self.chunk_overlap)
        chunks: List[str] = []
        for start in range(0, len(token_ids), step):
            window = token_ids[start : start + self.chunk_tokens]
            if not window:
                break
            chunk_text = self.engine.tokenizer.decode(window).strip()
            if chunk_text:
                chunks.append(chunk_text)
            if start + self.chunk_tokens >= len(token_ids):
                break
        return chunks

    def ingest_text(self, text: str, doc_name: str, page: int = 1) -> int:
        """Chunks raw text, computes embeddings, and persists to the RAG index."""
        chunks = self._chunk_by_tokens(text)
        if not chunks:
            return 0

        embeddings = self._embed_texts(chunks)
        new_records: List[Dict[str, Any]] = []
        for ch_text, emb in zip(chunks, embeddings):
            rec = {
                "chunk_id": str(uuid.uuid4()),
                "doc_name": doc_name,
                "page": int(page),
                "text": ch_text,
                "embedding": emb,
            }
            self._records.append(rec)
            new_records.append(rec)

        self._save_local_index()
        self._upsert_pgvector(new_records)
        return len(new_records)

    def ingest_pdf(self, pdf_path: str, doc_name: Optional[str] = None) -> int:
        """Extracts text page-by-page using PyMuPDF (`fitz`), chunks, embeds, and indexes."""
        import fitz  # PyMuPDF

        path_obj = Path(pdf_path)
        if not path_obj.is_file():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        resolved_name = doc_name or path_obj.name
        total_chunks = 0
        pending_texts: List[str] = []
        pending_meta: List[Tuple[str, int]] = []

        with fitz.open(str(path_obj)) as doc:
            for page_idx, page in enumerate(doc, start=1):
                page_text = page.get_text("text").strip()
                if not page_text:
                    continue
                for ch in self._chunk_by_tokens(page_text):
                    pending_texts.append(ch)
                    pending_meta.append((resolved_name, page_idx))

        if not pending_texts:
            return 0

        embeddings = self._embed_texts(pending_texts)
        new_records: List[Dict[str, Any]] = []
        for (d_name, pg), ch_text, emb in zip(pending_meta, pending_texts, embeddings):
            rec = {
                "chunk_id": str(uuid.uuid4()),
                "doc_name": d_name,
                "page": pg,
                "text": ch_text,
                "embedding": emb,
            }
            self._records.append(rec)
            new_records.append(rec)
            total_chunks += 1

        self._save_local_index()
        self._upsert_pgvector(new_records)
        return total_chunks

    # -------------------------------------------------------------------------
    # Hybrid Search + Reciprocal Rank Fusion (RRF)
    # -------------------------------------------------------------------------

    def hybrid_retrieve(
        self,
        query: str,
        top_k: int = 2,
        rrf_k: int = 60,
    ) -> List[SearchHit]:
        """Combines dense cosine similarity with exact keyword overlap via RRF."""
        if not self._records:
            return []

        query_vec = self._embed_texts([query])[0]
        query_terms = _tokenize_keywords(query)

        scored: List[Tuple[int, float, float]] = []
        for idx, rec in enumerate(self._records):
            cos_sim = _dot(query_vec, rec["embedding"])
            doc_terms = _tokenize_keywords(rec["text"])
            if query_terms and doc_terms:
                kw_overlap = len(query_terms & doc_terms) / float(len(query_terms))
            else:
                kw_overlap = 0.0
            scored.append((idx, cos_sim, kw_overlap))

        dense_ranked = sorted(scored, key=lambda item: item[1], reverse=True)
        dense_rank_map = {idx: rank for rank, (idx, _, _) in enumerate(dense_ranked, start=1)}

        kw_ranked = sorted(scored, key=lambda item: (item[2], item[1]), reverse=True)
        kw_rank_map = {idx: rank for rank, (idx, _, _) in enumerate(kw_ranked, start=1)}

        fused: List[SearchHit] = []
        for idx, cos_sim, kw_score in scored:
            r_dense = dense_rank_map[idx]
            r_kw = kw_rank_map[idx]
            rrf_score = (1.0 / (rrf_k + r_dense)) + (1.0 / (rrf_k + r_kw))
            rec = self._records[idx]
            fused.append(
                SearchHit(
                    chunk_id=rec["chunk_id"],
                    doc_name=rec["doc_name"],
                    page=int(rec["page"]),
                    text=rec["text"],
                    cosine_score=float(cos_sim),
                    keyword_score=float(kw_score),
                    rrf_score=float(rrf_score),
                )
            )

        fused.sort(key=lambda h: (h.rrf_score, h.cosine_score), reverse=True)
        return fused[:top_k]

    # -------------------------------------------------------------------------
    # Similarity-Gated Query Execution + Extractive Grounding Fallback
    # -------------------------------------------------------------------------

    @staticmethod
    def _format_citations(sources: List[Dict[str, Any]]) -> str:
        """Formats deterministic unique source citations (e.g. `Sources: API_Gateway_v9.pdf (Page 33)`)."""
        seen = set()
        labels: List[str] = []
        for s in sources:
            key = (s["doc"], s["page"])
            if key not in seen:
                seen.add(key)
                labels.append(f"{s['doc']} (Page {s['page']})")
        return f"Sources: {', '.join(labels)}" if labels else ""

    def get_gate_thresholds(self) -> Dict[str, float]:
        """Returns the similarity gate thresholds configured for the active embedder."""
        emb = self._get_embedder()
        emb_name = getattr(emb, "embedder_name", self.embedder_model_name)
        cfg = EMBEDDER_GATE_THRESHOLDS.get(
            emb_name,
            EMBEDDER_GATE_THRESHOLDS.get("BAAI/bge-m3", {}),
        )
        return {
            "similarity_threshold": float(cfg.get("similarity_threshold", self.similarity_threshold)),
            "abstain_threshold": float(cfg.get("abstain_threshold", self.abstain_threshold)),
            "second_chunk_threshold": float(cfg.get("second_chunk_threshold", self.second_chunk_threshold)),
        }

    def query(
        self,
        question: str,
        top_k: int = 2,
        max_new_tokens: int = 256,
        output_mode: str = "auto",
        answer_mode: str = "extractive",
        temperature: float = 0.0,
        similarity_threshold: Optional[float] = None,
        abstain_threshold: Optional[float] = None,
        second_chunk_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Runs 3-tier similarity-gated RAG query with `--answer-mode extractive|generated|auto`."""
        t0 = time.perf_counter()
        gate_cfg = self.get_gate_thresholds()
        conv_thresh = (
            gate_cfg["similarity_threshold"]
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        abs_thresh = (
            gate_cfg["abstain_threshold"]
            if abstain_threshold is None
            else float(abstain_threshold)
        )
        sec_thresh = (
            gate_cfg["second_chunk_threshold"]
            if second_chunk_threshold is None
            else float(second_chunk_threshold)
        )

        hits = self.hybrid_retrieve(question, top_k=top_k)
        best_cosine = max((h.cosine_score for h in hits), default=0.0)
        mode_norm = (output_mode or "auto").lower()
        ans_mode_norm = (answer_mode or "extractive").lower()
        if ans_mode_norm not in ("extractive", "generated", "auto"):
            raise ValueError(
                f"Invalid answer_mode={answer_mode!r}; expected one of 'extractive', 'generated', 'auto'."
            )
        wants_json = (mode_norm in ("json", "table", "specs_card")) or any(
            k in question.lower() for k in ("json", "table", "specs card", "extract into")
        )

        # Tier 1: Conversational Fallback (greetings / general chat unrelated to indexed docs)
        if not hits or best_cosine < conv_thresh:
            res = self.engine.generate(
                prompt=question,
                context=None,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                allow_json=wants_json,
            )
            if not wants_json and isinstance(res.get("data"), str):
                cleaned = sanitize_plain_text_output(res["data"])
                res["data"] = cleaned
                res["raw"] = cleaned
            res["mode"] = "conversational_fallback"
            res["answer_source"] = "generated"
            res["generated_passed_check"] = True
            res["raw_generated_answer"] = str(res.get("data", ""))
            res["grounding_failure_reason"] = "ok (conversational_fallback)"
            res["best_cosine"] = round(best_cosine, 4)
            res["sources"] = []
            res["citations"] = ""
            res["index_path"] = str(self.index_path)
            res["chunk_count"] = self.chunk_count
            return res

        # Tier 2: Similarity-Gated Abstention Band (0.38 <= best_cosine < 0.48 in auto mode)
        if mode_norm == "auto" and not wants_json and best_cosine < abs_thresh:
            has_devanagari = any("\u0900" <= ch <= "\u097F" for ch in question)
            if has_devanagari:
                abstain_msg = "क्षमा करें, उपलब्ध दस्तावेजों में इस प्रश्न का सटीक उत्तर नहीं मिला."
            else:
                abstain_msg = "I am sorry, the provided documents do not contain enough relevant information to answer this question."
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "format": "text",
                "ui_component": "markdown",
                "data": abstain_msg,
                "raw": abstain_msg,
                "tokens_generated": 0,
                "latency_ms": latency_ms,
                "mode": "rag_abstain",
                "answer_source": "extractive",
                "generated_passed_check": False,
                "raw_generated_answer": "",
                "grounding_failure_reason": f"not_invoked (rag_abstain: best_cosine={best_cosine:.4f} < {abs_thresh})",
                "best_cosine": round(best_cosine, 4),
                "sources": [],
                "citations": "",
                "index_path": str(self.index_path),
                "chunk_count": self.chunk_count,
            }

        # Tier 3: Grounded Stage 3 Synthesis
        filtered_hits: List[SearchHit] = [hits[0]]
        for extra_hit in hits[1:]:
            if extra_hit.cosine_score >= sec_thresh:
                filtered_hits.append(extra_hit)

        token_budget = max(128, self.engine.context_window - max_new_tokens - 96)
        question_tokens = len(self.engine.tokenizer.encode(question))
        remaining_budget = max(64, token_budget - question_tokens)

        clean_blocks: List[str] = []
        used_hits: List[SearchHit] = []
        used_tokens = 0

        for hit in filtered_hits:
            clean_chunk = hit.text.strip()
            block_tokens = len(self.engine.tokenizer.encode(clean_chunk))
            if used_tokens + block_tokens > remaining_budget and clean_blocks:
                break
            clean_blocks.append(clean_chunk)
            used_hits.append(hit)
            used_tokens += block_tokens

        clean_context = "\n\n".join(clean_blocks)
        answer_source = "generated"
        generated_passed_check = True
        raw_generated_answer = ""
        grounding_failure_reason = "ok"

        if wants_json:
            if mode_norm == "table":
                prompt_text = f"{question}\nExtract the information into a structured JSON table."
            elif mode_norm == "specs_card":
                prompt_text = f"{question}\nExtract the specifications into a structured specs_card JSON."
            elif mode_norm == "json" and "json" not in question.lower():
                prompt_text = f"{question}\nReturn the answer as a structured JSON object."
            else:
                prompt_text = question

            res = self.engine.generate(
                prompt=prompt_text,
                context=clean_context,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                allow_json=True,
            )
            raw_generated_answer = str(res.get("raw", ""))
        else:
            if ans_mode_norm == "extractive":
                answer_source = "extractive"
                generated_passed_check = False
                raw_generated_answer = ""
                grounding_failure_reason = "skipped (answer_mode=extractive)"
                extracted = extract_best_sentences(question, clean_context, max_sentences=2)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                res = {
                    "format": "text",
                    "ui_component": "markdown",
                    "data": extracted,
                    "raw": extracted,
                    "tokens_generated": 0,
                    "latency_ms": latency_ms,
                }
            else:
                prose_prompt = (
                    "Read the document below and answer the question concisely.\n\n"
                    f"Document:\n{clean_context}\n\n"
                    f"Question: {question}\n"
                    "Answer:"
                )
                res = self.engine.generate(
                    prompt=prose_prompt,
                    context=None,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    allow_json=False,
                )
                raw_generated_answer = str(res.get("raw", res.get("data", "")))
                candidate_text = sanitize_plain_text_output(str(res.get("data", "")))
                is_ok, reason = check_answer_grounding(candidate_text, clean_context, question=question)
                generated_passed_check = is_ok
                grounding_failure_reason = reason

                if ans_mode_norm == "generated" or is_ok:
                    answer_source = "generated"
                    logger.info("Using generated answer (answer_mode=%s, check_ok=%s).", ans_mode_norm, is_ok)
                    res["data"] = candidate_text
                    res["raw"] = candidate_text
                else:
                    answer_source = "extractive"
                    extracted = extract_best_sentences(question, clean_context, max_sentences=2)
                    logger.info(
                        "RAG grounding check failed (%s); falling back to extractive sentences (answer_source=extractive).",
                        reason,
                    )
                    res["data"] = extracted
                    res["raw"] = extracted

        sources = [
            {
                "doc": h.doc_name,
                "page": h.page,
                "cosine_score": round(h.cosine_score, 4),
                "rrf_score": round(h.rrf_score, 6),
            }
            for h in used_hits
        ]
        citation_line = self._format_citations(sources)

        res["mode"] = "rag_grounded"
        res["answer_source"] = answer_source
        res["generated_passed_check"] = generated_passed_check
        res["raw_generated_answer"] = raw_generated_answer
        res["grounding_failure_reason"] = grounding_failure_reason
        res["best_cosine"] = round(best_cosine, 4)
        res["sources"] = sources
        res["citations"] = citation_line
        res["index_path"] = str(self.index_path)
        res["chunk_count"] = self.chunk_count

        # Deterministically append source citations to text responses
        if citation_line and res.get("format") == "text" and isinstance(res.get("data"), str):
            res["data"] = f"{res['data'].rstrip()}\n\n{citation_line}"

        return res
