"""Unified Production Inference Engine for Northh Dhruva 500M (Stage 3 Instruct + JSON).

Features:
- Self-contained loading from `release/dhruva-500m-instruct-json/`.
- Hardware-aware precision: BF16/FP16 `model.safetensors` on CUDA/MPS, INT8/FP32 on CPU.
- Stage 3 ChatML prompt formatting (with optional `Context:` + `Instruction:` blocks).
- Auto-Mode Repetition Penalty: 1.0 when first generated token starts with `{` (JSON mode),
  1.15 otherwise (conversational mode).
- Structured Output Parser returning `ui_component` (`table`, `specs_card`, `json`, or `markdown`).
"""

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Lock OpenMP/MKL/oneDNN to 1 thread and SSE4.2 before importing torch to prevent laptop VRM/AVX2 power trips
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("DNNL_MAX_CPU_ISA", "SSE41")
os.environ.setdefault("MKL_ENABLE_INSTRUCTIONS", "SSE4_2")
os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")

import torch
import torch.nn.functional as F
from safetensors.torch import load as safetensors_load, load_file

# Cap default CPU threads to 1 on laptops to prevent AVX2 thermal/power trip reboots
_default_threads = int(os.environ.get("DHRUVA_NUM_THREADS", "1"))
if torch.get_num_threads() > _default_threads:
    torch.set_num_threads(_default_threads)

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.model_config import DhruvaConfig
from src.models.dhruva_lm import DhruvaForCausalLM
from src.tokenizer.byte_bpe import ByteBPETokenizer


BRACE_CHARS = ("{", "}", "```", "`")


def compute_brace_token_ids(tokenizer: ByteBPETokenizer) -> List[int]:
    """Returns every vocab id whose decoded text contains '{', '}' or '```'.

    Special tokens (pad/bos/eos/unk) decode to "" and are never included, so EOS
    always stays available to terminate generation.
    """
    special_ids = {
        tokenizer.pad_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
        tokenizer.unk_token_id,
    }
    banned: List[int] = []
    for tid in range(tokenizer.vocab_size):
        if tid in special_ids:
            continue
        decoded = tokenizer.decode([tid])
        if any(ch in decoded for ch in BRACE_CHARS):
            banned.append(tid)
    assert tokenizer.eos_token_id not in banned, "EOS must never be in the brace mask"
    return banned


def _select_default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    return "cpu"


class DhruvaEngine:
    """Production inference engine for Northh Dhruva 500M (Chat + Structured JSON)."""

    def __init__(
        self,
        model_dir: str = "release/dhruva-500m-instruct-json",
        quant: str = "bf16",
        context_window: int = 2048,
        device: Optional[str] = None,
        release_dir: Optional[str] = None,
        prefer_format: Optional[str] = None,
    ) -> None:
        target_dir = release_dir or model_dir
        self.device = device or _select_default_device()
        self.release_dir = self._resolve_release_dir(target_dir)
        self.model_dir = str(self.release_dir)
        self.context_window = context_window
        self.loaded_format: str = "unknown"

        # Normalize quant / prefer_format
        if prefer_format in ("int8", "safetensors"):
            self.quant = "int8" if prefer_format == "int8" else "bf16"
        else:
            self.quant = quant.lower() if quant else "bf16"

        # 1. Load Config
        config_path = self.release_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing config.json in release directory: {self.release_dir}")

        with open(config_path, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)

        valid_fields = {
            "vocab_size",
            "dim",
            "n_layers",
            "n_heads",
            "n_kv_heads",
            "intermediate_size",
            "max_seq_len",
            "rope_theta",
            "rms_norm_eps",
            "tie_word_embeddings",
            "initializer_range",
            "use_checkpoint",
        }
        filtered_cfg = {k: v for k, v in raw_cfg.items() if k in valid_fields}
        filtered_cfg["max_seq_len"] = context_window
        self.config = DhruvaConfig(**filtered_cfg)

        # 2. Load Tokenizer & precompute the brace/code-fence banned set (once, at load time)
        self.tokenizer = ByteBPETokenizer()
        self.tokenizer.load(str(self.release_dir))
        self._brace_token_ids: List[int] = compute_brace_token_ids(self.tokenizer)

        # 3. Load Model Weights (Safetensors for bf16, dhruva_500m_int8.pt for int8)
        chosen_fmt = "int8" if self.quant == "int8" else "safetensors"
        self.model = self._load_model(prefer_format=chosen_fmt)

        # Move the banned-id tensor to the logits device once (int8 always executes on CPU)
        exec_device = "cpu" if self.loaded_format == "int8" else self.device
        self._brace_mask = torch.tensor(self._brace_token_ids, dtype=torch.long, device=exec_device)

    @staticmethod
    def _resolve_release_dir(release_dir: str) -> Path:
        candidates = [
            Path(release_dir),
            PROJECT_ROOT / release_dir,
            PROJECT_ROOT.parent / release_dir,
        ]
        for cand in candidates:
            if cand.is_dir() and (cand / "config.json").is_file():
                return cand.resolve()
        raise FileNotFoundError(
            f"Release directory '{release_dir}' not found or incomplete. "
            f"Run `python scripts/export_release.py` first."
        )

    def _load_model(self, prefer_format: Optional[str] = None) -> torch.nn.Module:
        safetensors_path = self.release_dir / "model.safetensors"
        int8_path = self.release_dir / "dhruva_500m_int8.pt"

        # Determine target format: prefer safetensors (BF16/FP16 on GPU/MPS, FP32 with KV-cache on CPU),
        # falling back to dhruva_500m_int8.pt when requested or when safetensors is absent.
        if prefer_format in ("int8", "safetensors"):
            target_fmt = prefer_format
        elif safetensors_path.is_file():
            target_fmt = "safetensors"
        elif int8_path.is_file():
            target_fmt = "int8"
        else:
            raise FileNotFoundError(f"No model weights found in {self.release_dir}")

        if target_fmt == "int8" and self.device == "cpu" and int8_path.is_file():
            supported_engines = [e for e in torch.backends.quantized.supported_engines if e != "none"]
            if torch.backends.quantized.engine == "none" and supported_engines:
                torch.backends.quantized.engine = (
                    "fbgemm" if "fbgemm" in supported_engines else supported_engines[0]
                )

            with open(int8_path, "rb") as f_int8:
                ckpt = torch.load(f_int8, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and "quantized_engine" in ckpt:
                eng = ckpt["quantized_engine"]
                if eng in supported_engines:
                    torch.backends.quantized.engine = eng

            with torch.device("meta"):
                q_model = DhruvaForCausalLM(self.config, init_weights=False)
            _replace_meta_modules_for_int8(q_model)
            cpu_rope = RotaryEmbedding(
                dim=self.config.head_dim,
                max_seq_len=self.config.max_seq_len,
                theta=self.config.rope_theta,
            )
            q_model.rope = cpu_rope
            for layer in q_model.layers:
                layer.attention.rope = cpu_rope

            sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            q_model.load_state_dict(sd, strict=False)

            if "tok_embeddings.weight" in sd:
                q_model.tok_embeddings.weight.data.copy_(sd["tok_embeddings.weight"].float())
            elif hasattr(q_model.lm_head, "weight"):
                q_model.tok_embeddings.weight.data.copy_(q_model.lm_head.weight().dequantize())

            del sd, ckpt
            gc.collect()
            q_model.eval()
            self.loaded_format = "int8"
            self.loaded_weights_path = str(int8_path)
            print(
                f"[DhruvaEngine] Loaded weights: {int8_path} "
                f"(format=int8, engine={torch.backends.quantized.engine})",
                file=sys.stderr,
            )
            return q_model

        # Load from model.safetensors using meta device + assign=True to avoid 2 GB duplicate allocation
        with torch.device("meta"):
            model = DhruvaForCausalLM(self.config, init_weights=False)
        sd = load_file(str(safetensors_path), device="cpu")
        if self.device == "cpu":
            for k in list(sd.keys()):
                sd[k] = sd[k].to(dtype=torch.float32)
                time.sleep(0.001)
        model.load_state_dict(sd, strict=False, assign=True)
        del sd
        gc.collect()

        if self.config.tie_word_embeddings:
            model.lm_head.weight = model.tok_embeddings.weight

        cpu_rope = RotaryEmbedding(
            dim=self.config.head_dim,
            max_seq_len=self.config.max_seq_len,
            theta=self.config.rope_theta,
        )
        model.rope = cpu_rope
        for layer in model.layers:
            layer.attention.rope = cpu_rope

        if self.device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model.to(device=self.device, dtype=dtype)
        elif self.device == "mps":
            model.to(device=self.device, dtype=torch.float16)

        model.eval()
        self.loaded_format = "safetensors"
        self.loaded_weights_path = str(safetensors_path)
        print(
            f"[DhruvaEngine] Loaded weights: {safetensors_path} "
            f"(format=safetensors, device={self.device})",
            file=sys.stderr,
        )
        return model

    @staticmethod
    def format_prompt(
        prompt: str,
        context: Optional[str] = None,
        retrieved_context: Optional[str] = None,
    ) -> str:
        """Formats prompt using the exact Stage 3/4 ChatML template.

        - `retrieved_context`: RAFT Q&A format (`Retrieved Context:\\n...\\n\\nQuestion:\\n...`)
        - `context`: Direct JSON extraction format (`Context:\\n...\\n\\nInstruction:\\n...`)
        - neither: Standalone conversational turn (`### User:\\n{prompt}\\n\\n### Assistant:\\n`)
        """
        clean_prompt = prompt.strip()
        if retrieved_context is not None and str(retrieved_context).strip():
            clean_rc = str(retrieved_context).strip()
            return f"### User:\nRetrieved Context:\n{clean_rc}\n\nQuestion:\n{clean_prompt}\n\n### Assistant:\n"
        if context is not None and str(context).strip():
            clean_context = str(context).strip()
            return f"### User:\nContext:\n{clean_context}\n\nInstruction:\n{clean_prompt}\n\n### Assistant:\n"
        return f"### User:\n{clean_prompt}\n\n### Assistant:\n"

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor,
        generated_ids: List[int],
        penalty: float,
    ) -> torch.Tensor:
        """Applies Keskar/HuggingFace repetition penalty to already generated tokens."""
        if penalty == 1.0 or not generated_ids:
            return logits
        unique_ids = torch.tensor(list(set(generated_ids)), dtype=torch.long, device=logits.device)
        score = logits[:, unique_ids]
        score = torch.where(score < 0, score * penalty, score / penalty)
        logits = logits.clone()
        logits[:, unique_ids] = score
        return logits

    @staticmethod
    def _apply_ngram_repeat_guard(
        logits: torch.Tensor,
        generated_ids: List[int],
        ngram_size: int = 4,
    ) -> torch.Tensor:
        """Blocks tokens that would complete an already-seen n-gram loop."""
        if ngram_size < 2 or len(generated_ids) < ngram_size:
            return logits
        prefix = tuple(generated_ids[-(ngram_size - 1) :])
        banned = set()
        for i in range(len(generated_ids) - ngram_size + 1):
            if tuple(generated_ids[i : i + ngram_size - 1]) == prefix:
                banned.add(generated_ids[i + ngram_size - 1])
        if banned:
            logits = logits.clone()
            ban_idx = torch.tensor(list(banned), dtype=torch.long, device=logits.device)
            logits[:, ban_idx] = -float("inf")
        return logits

    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        retrieved_context: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        top_k: int = 40,
        allow_json: bool = True,
        no_repeat_ngram_size: int = 4,
        apply_brace_mask: bool = True,
    ) -> Dict[str, Any]:
        """Runs Stage 3/4 inference with repetition penalty floor, n-gram guard, and (when
        `allow_json=False` and `apply_brace_mask=True`) a brace/code-fence logit mask applied on every decoding step."""
        t0 = time.perf_counter()

        formatted_prompt = self.format_prompt(
            prompt=prompt,
            context=context,
            retrieved_context=retrieved_context,
        )
        input_ids = [self.tokenizer.bos_token_id] + self.tokenizer.encode(formatted_prompt)

        exec_device = "cpu" if self.loaded_format == "int8" else self.device
        x = torch.tensor([input_ids], dtype=torch.long, device=exec_device)

        generated_ids: List[int] = []
        repetition_penalty: float = 1.15
        eos_id = self.tokenizer.eos_token_id
        past_key_values = None
        curr_input = x

        with torch.no_grad():
            # On CPU, prefill long prompts in 16-token slices to eliminate large GEMM current spikes
            if exec_device == "cpu" and curr_input.shape[1] > 16:
                seq_total = curr_input.shape[1]
                pos = 0
                while pos + 16 < seq_total:
                    slice_in = curr_input[:, pos : pos + 16]
                    out_prefill = self.model(
                        slice_in,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = out_prefill.get("past_key_values", None)
                    pos += 16
                    time.sleep(0.015)
                curr_input = curr_input[:, pos:]

            for step_idx in range(max_new_tokens):
                out = self.model(
                    curr_input,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                logits = out["logits"][:, -1, :]
                past_key_values = out.get("past_key_values", None)

                # Apply repetition penalty floor (>= 1.08 for JSON, 1.15 for prose) and n-gram repeat guard
                if step_idx > 0:
                    if repetition_penalty > 1.0:
                        logits = self._apply_repetition_penalty(logits, generated_ids, repetition_penalty)
                    if no_repeat_ngram_size >= 2:
                        logits = self._apply_ngram_repeat_guard(logits, generated_ids, no_repeat_ngram_size)

                # Plain-text mode: ban '{', '}' and '```' tokens on EVERY step. Applied last, right
                # before argmax/sampling, so nothing above can re-enable a banned token.
                if not allow_json and apply_brace_mask and self._brace_mask.numel() > 0:
                    logits = logits.clone()
                    logits[..., self._brace_mask] = -float("inf")

                # Sample or Greedy Argmax
                if temperature <= 0.0 or temperature < 1e-5:
                    next_id = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    scaled_logits = logits / temperature
                    if top_k is not None and top_k > 0:
                        k = min(top_k, scaled_logits.size(-1))
                        v, _ = torch.topk(scaled_logits, k)
                        scaled_logits[scaled_logits < v[:, [-1]]] = -float("Inf")
                    if top_p is not None and 0.0 < top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
                        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                        sorted_indices_to_remove[:, 0] = False
                        indices_to_remove = sorted_indices[sorted_indices_to_remove]
                        scaled_logits[:, indices_to_remove] = -float("Inf")
                    probs = F.softmax(scaled_logits, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)

                tok_id = int(next_id.item())
                if tok_id == eos_id:
                    break

                generated_ids.append(tok_id)
                curr_input = next_id
                if exec_device == "cpu":
                    time.sleep(0.01)

                # Auto-Mode Repetition Penalty detection on the very first token (>= 1.08 JSON, 1.15 prose)
                if step_idx == 0:
                    first_token_text = self.tokenizer.decode(generated_ids).lstrip()
                    if first_token_text.startswith("{"):
                        repetition_penalty = 1.08
                    else:
                        repetition_penalty = 1.15

        t1 = time.perf_counter()
        latency_ms = round((t1 - t0) * 1000.0, 2)
        raw_text = self.tokenizer.decode(generated_ids).strip()
        token_count = len(generated_ids)

        # Structured Output Parser
        if raw_text.startswith("{"):
            parsed, repaired_raw = self._try_parse_json(raw_text)
            if isinstance(parsed, dict):
                return {
                    "format": "structured_json",
                    "ui_component": parsed.get("type", "json"),
                    "data": parsed,
                    "raw": repaired_raw,
                    "tokens_generated": token_count,
                    "latency_ms": latency_ms,
                }

        return {
            "format": "text",
            "ui_component": "markdown",
            "data": raw_text,
            "raw": raw_text,
            "tokens_generated": token_count,
            "latency_ms": latency_ms,
        }

    @staticmethod
    def _try_parse_json(raw_text: str) -> Tuple[Optional[Dict[str, Any]], str]:
        """Parses JSON string with fallback extraction/repair for truncated output."""
        try:
            obj = json.loads(raw_text, strict=False)
            if isinstance(obj, dict):
                return obj, json.dumps(obj, ensure_ascii=False)
        except json.JSONDecodeError:
            pass

        last_brace = raw_text.rfind("}")
        if last_brace != -1:
            candidate = raw_text[: last_brace + 1]
            try:
                obj = json.loads(candidate, strict=False)
                if isinstance(obj, dict):
                    return obj, json.dumps(obj, ensure_ascii=False)
            except json.JSONDecodeError:
                pass

        # Attempt lightweight bracket/quote closure if generation truncated at max_new_tokens
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        while len(lines) > 1:
            lines.pop()
            prefix = "\n".join(lines).rstrip(", ")
            for suffix in ("}", "]}", '"]}', "]]}", '"]]}', '""}'):
                try:
                    obj = json.loads(prefix + suffix, strict=False)
                    if isinstance(obj, dict):
                        return obj, json.dumps(obj, ensure_ascii=False)
                except json.JSONDecodeError:
                    continue
        return None, raw_text
