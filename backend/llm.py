"""
Language Model — Claude through the Anthropic API (llm_provider = "claude"), or a local model:

  1. transformers — standard HuggingFace pipeline (CPU / MPS)
  2. mlx-lm       — Apple MLX backend for M-series Macs

Backend auto-selected: Claude when llm_provider = claude; else mlx_lm on an ARM Mac, else transformers.
Override via USE_MLX env variable (true/false). generate() and warmup() return (result, usage); `usage` is a dict
(latency_ms, status_code, cold_start, tokens_in, tokens_out); the pipeline logs the call's timing.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Optional

from config import cfg

logger = logging.getLogger(__name__)

# ── Phi-3 stop tokens ────────────────────────────────────────────
_END       = "<" + "|end|" + ">"
_ENDOFTEXT = "<" + "|endoftext|" + ">"
_ASSISTANT = "<" + "|assistant|" + ">"
_USER      = "<" + "|user|" + ">"
_SYSTEM    = "<" + "|system|" + ">"
_PHI3_STOP_TOKENS = [_END, _ENDOFTEXT, _ASSISTANT, _USER, _SYSTEM]

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ModelLoadingError(RuntimeError):
    """
    Raised by ClaudeLLM.generate() when the API is unreachable, rate-limited or failing.
    Pipeline catches this and returns a user-facing retry message instead
    of the generic fallback response. `.notice` is set when the active
    endpoint was switched to the fallback (user-facing text).
    """
    notice: str | None = None
    usage: dict | None = None


def _local_usage(start: float, prompt: str, text: str) -> dict:
    """Usage dict for the local backends (Transformers/MLX) — no HTTP
    status or cold-start concept, so those fields are None/False."""
    return {
        "latency_ms":  int((time.monotonic() - start) * 1000),
        "status_code": None,
        "cold_start":  False,
        "tokens_in":   len(prompt.split()),
        "tokens_out":  len(text.split()),
    }


# ── Backend detection ────────────────────────────────────────────
def _use_mlx() -> bool:
    env = os.environ.get("USE_MLX", "").lower()
    if env in ("true", "1", "yes"):
        return True
    if env in ("false", "0", "no"):
        return False
    try:
        import mlx_lm   # noqa: F401
        import platform
        return "arm" in platform.processor() or "Apple" in platform.processor()
    except ImportError:
        return False


# ── Transformers backend ─────────────────────────────────────────
class TransformersLLM:
    def __init__(self, model_name: str):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

        logger.info("[transformers] Loading %s", model_name)

        dtype = torch.float32
        if torch.backends.mps.is_available():
            device_map = {"": "mps"}
            logger.info("Using MPS (Apple Silicon)")
        else:
            device_map = {"": "cpu"}
            logger.info("Using CPU")

        tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, token=cfg.hf_api_token or None,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
            token=cfg.hf_api_token or None,
        )
        self.pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
        self.tokenizer = tokenizer
        logger.info("[transformers] Model loaded")

    def generate(self, prompt: str) -> tuple[str, dict]:
        start = time.monotonic()
        phi3_stop_ids = []
        for tok in _PHI3_STOP_TOKENS:
            enc = self.tokenizer.encode(tok, add_special_tokens=False)
            if enc:
                phi3_stop_ids.append(enc[0])
        out = self.pipe(
            prompt,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=cfg.do_sample,
            repetition_penalty=cfg.repetition_penalty,
            no_repeat_ngram_size=cfg.no_repeat_ngram_size,
            eos_token_id=phi3_stop_ids or None,
            return_full_text=False,
        )
        text = out[0]["generated_text"]
        usage = _local_usage(start, prompt, text)
        return text, usage


# ── MLX backend (Apple Silicon) ──────────────────────────────────
class MLXLLM:
    def __init__(self, model_name: str):
        from mlx_lm import load, generate as mlx_generate  # type: ignore

        logger.info("[mlx-lm] Loading %s", model_name)
        self.model, self.tokenizer = load(model_name)
        self._generate_fn = mlx_generate
        logger.info("[mlx-lm] Model loaded")

    def generate(self, prompt: str) -> tuple[str, dict]:
        start = time.monotonic()
        try:
            raw = self._generate_fn(
                self.model, self.tokenizer,
                prompt=prompt,
                max_tokens=cfg.max_new_tokens,
                temp=cfg.temperature,
                repetition_penalty=cfg.repetition_penalty,
                verbose=False,
            )
        except TypeError:
            logger.warning("[mlx-lm] repetition_penalty not supported — greedy fallback")
            raw = self._generate_fn(
                self.model, self.tokenizer,
                prompt=prompt,
                max_tokens=cfg.max_new_tokens,
                verbose=False,
            )
        return raw, _local_usage(start, prompt, raw)


class ClaudeLLM:
    """llm_provider = "claude": the answer is written by Claude through the Anthropic API (ANTHROPIC_API_KEY in
    backend/.env). generate() takes prompt_builder.build_claude_prompt's {"system", "user"} and returns
    (text, usage) like the other backends, usage carrying the real input / output token counts. Connection
    errors, rate limits and server errors (after the SDK's own retries) raise ModelLoadingError, so the
    pipeline shows its "please try again" message; a refusal returns the fallback response."""

    def __init__(self):
        import anthropic
        if not cfg.anthropic_api_key:
            raise RuntimeError("LLM_PROVIDER=claude needs ANTHROPIC_API_KEY in backend/.env")
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=cfg.anthropic_api_key, timeout=cfg.claude_timeout_s, max_retries=2)

    def generate(self, prompt) -> tuple[str, dict]:
        if not isinstance(prompt, dict):
            raise TypeError("ClaudeLLM.generate takes build_claude_prompt's {'system', 'user'}")
        a = self._anthropic
        start = time.monotonic()

        def _usage(status: int | None, tokens_in: int | None = None, tokens_out: int | None = None) -> dict:
            return {"latency_ms": int((time.monotonic() - start) * 1000), "status_code": status,
                    "cold_start": False, "tokens_in": tokens_in, "tokens_out": tokens_out}
        try:
            r = self.client.messages.create(
                model=cfg.claude_model,
                max_tokens=cfg.claude_max_tokens,
                system=prompt["system"],
                messages=[{"role": "user", "content": prompt["user"]}],
                output_config={"effort": cfg.claude_effort},
            )
        except (a.APIConnectionError, a.RateLimitError, a.InternalServerError) as e:
            err = ModelLoadingError(f"Claude unavailable: {e}")
            err.usage = _usage(getattr(e, "status_code", None))
            raise err from e
        usage = _usage(200, r.usage.input_tokens, r.usage.output_tokens)
        if r.stop_reason == "refusal":
            logger.warning("Claude declined (request %s)", r._request_id)
            return cfg.fallback_response_text, usage
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        if r.stop_reason == "max_tokens":
            logger.warning("Claude hit max_tokens (%d) (request %s)", cfg.claude_max_tokens, r._request_id)
        return text, usage


# ── Singleton ────────────────────────────────────────────────────
_llm: Optional[object] = None


def get_llm():
    """Get or create the LLM singleton. Auto-selects backend.

    Priority:
      0. Claude via the Anthropic API (if llm_provider = "claude")
      1. MLX (if on Apple Silicon and mlx_lm is installed)
      2. Transformers (CPU / MPS)
    """
    global _llm
    if _llm is None:
        if cfg.llm_provider == "claude":
            logger.info("Claude selected (%s)", cfg.claude_model)
            _llm = ClaudeLLM()
        elif _use_mlx():
            logger.info("MLX backend selected (Apple Silicon)")
            _llm = MLXLLM(cfg.llm_model)
        else:
            logger.info("Transformers backend selected")
            _llm = TransformersLLM(cfg.llm_model)
    return _llm


def generate(prompt: str) -> tuple[str, dict]:
    """Generate text using the auto-selected backend. Returns (text, usage).
    Raises ModelLoadingError if the Claude API is unavailable."""
    return get_llm().generate(prompt)


def warmup(endpoint: str | None = None, name: str = "llm-warmup") -> tuple[bool, dict]:
    """Single-attempt model check.
    Returns (success, usage); usage is {} when the attempt raised."""
    try:
        lm = get_llm()
        if isinstance(lm, ClaudeLLM):   # an API, always up: nothing to wake (and no tokens to spend)
            return True, {"status_code": 200}
        _text, usage = lm.generate(
            "<|system|>\nWarm-up.<|end|>\n<|user|>\nhi<|end|>\n<|assistant|>\n"
        )
        return True, usage
    except Exception as e:
        logger.warning("LLM warmup failed (non-critical): %s", e)
        return False, {}
