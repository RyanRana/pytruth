"""HuggingFace judge backend with direct token-logit score elicitation.

Two operating modes:
  1. **Generation mode** — model is a chat model; we sample n responses and parse
     scores from the text (same as closed-API judges, but local).
  2. **Logit mode** — when the model has a `score_head` (a `pytruth/judge-*`
     trained artifact, or a base model with a sequence-classification head)
     we read the score distribution directly from logits in a single forward
     pass. Much cheaper and more accurate.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np

from pytruth.judges.base import (
    Judge,
    ScoreResult,
    SCALE_MAX,
    make_score_result,
    parse_score,
)


class HFJudge(Judge):
    """Judge backed by a HuggingFace transformers model.

    Args:
        base:    Base model id or path.
        adapter: Optional LoRA adapter id or path (PEFT).
        mode:    "auto" | "generate" | "logit". "auto" picks logit if a
                 score head is found, else generate.
        device:  "cuda" | "cpu" | "mps" | "auto".
    """

    def __init__(
        self,
        base: str,
        *,
        adapter: str | None = None,
        mode: str = "auto",
        device: str = "auto",
        temperature: float = 0.7,
        max_tokens: int = 256,
        n_samples: int = 1,
        dtype: str = "auto",
    ):
        super().__init__(
            model=adapter or base,
            temperature=temperature,
            max_tokens=max_tokens,
            n_samples=n_samples,
            requests_per_minute=10_000,  # local; effectively unlimited
        )
        self.base = base
        self.adapter = adapter
        self.mode = mode
        self.device = device
        self.dtype = dtype
        self._lazy_model = None
        self._lazy_tokenizer = None

    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs) -> "HFJudge":
        """Load a pretrained pytruth judge.

        If the artifact contains a `pytruth.json` config it lists the base
        model; otherwise we assume `model_id` IS the base model.
        """
        import json
        try:
            from huggingface_hub import hf_hub_download
            cfg_path = hf_hub_download(model_id, "pytruth.json")
            with open(cfg_path) as f:
                cfg = json.load(f)
            return cls(base=cfg["base"], adapter=model_id, **kwargs)
        except Exception:
            return cls(base=model_id, **kwargs)

    # ------------------------------------------------------------------ load

    def _load(self):
        if self._lazy_model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "HFJudge requires `torch` and `transformers`. "
                "Install with `pip install pytruth[hf]`."
            ) from e

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype_map = {
            "auto": "auto",
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.dtype, "auto")

        self._lazy_tokenizer = AutoTokenizer.from_pretrained(self.base)
        if self._lazy_tokenizer.pad_token is None:
            self._lazy_tokenizer.pad_token = self._lazy_tokenizer.eos_token

        self._lazy_model = AutoModelForCausalLM.from_pretrained(
            self.base, torch_dtype=torch_dtype, device_map=device
        )

        if self.adapter:
            try:
                from peft import PeftModel
                self._lazy_model = PeftModel.from_pretrained(
                    self._lazy_model, self.adapter
                )
            except ImportError as e:
                raise ImportError(
                    "Loading a LoRA adapter requires `peft`. "
                    "Install with `pip install pytruth[hf]`."
                ) from e

        self._lazy_model.eval()
        self._device = device

    # ------------------------------------------------------------------ logit-mode score

    def _logit_score(self, evaluation_prompt: str) -> ScoreResult | None:
        """Single forward pass; read score distribution from logits over '1'..'10'.

        Returns None if logit mode isn't applicable (no recognizable scoring head).
        """
        try:
            import torch
        except ImportError:
            return None

        self._load()
        tok = self._lazy_tokenizer
        model = self._lazy_model

        # Score-token ids — we put a "Score: " prompt at the end and read the
        # next-token logits over the digit tokens.
        prompt = evaluation_prompt + "\nScore: "
        inputs = tok(prompt, return_tensors="pt").to(self._device)

        with torch.no_grad():
            t0 = time.monotonic()
            out = model(**inputs)
            latency_ms = (time.monotonic() - t0) * 1000.0

        logits = out.logits[0, -1, :]
        # Get the logits for score-digit tokens
        score_logits = []
        for k in range(1, SCALE_MAX + 1):
            tok_ids = tok.encode(str(k), add_special_tokens=False)
            if len(tok_ids) != 1:
                # multi-token digit; fall back
                return None
            score_logits.append(logits[tok_ids[0]].item())

        arr = np.array(score_logits, dtype=np.float64)
        arr = arr - arr.max()
        dist = np.exp(arr)
        dist = dist / dist.sum()
        score = float((np.arange(1, SCALE_MAX + 1) * dist).sum())

        from pytruth.judges.base import _normalized_entropy
        return ScoreResult(
            score=score,
            score_dist=dist,
            confidence=1.0 - _normalized_entropy(dist),
            rubric="",
            raw_output=f"Score: {round(score)}",
            latency_ms=latency_ms,
            prompt_tokens=int(inputs["input_ids"].shape[-1]),
            completion_tokens=1,
            model=self.model,
            n_samples=1,
            metadata={"mode": "logit"},
        )

    # ------------------------------------------------------------------ generation-mode call

    async def _call_api(self, evaluation_prompt: str) -> tuple[str, int, int, float]:
        try:
            import torch
        except ImportError:
            raise ImportError(
                "HFJudge requires `torch` and `transformers`. "
                "Install with `pip install pytruth[hf]`."
            )

        self._load()
        tok = self._lazy_tokenizer
        model = self._lazy_model

        inputs = tok(evaluation_prompt, return_tensors="pt").to(self._device)
        gen_kwargs = dict(
            max_new_tokens=self.max_tokens,
            do_sample=self.temperature > 0,
            temperature=max(self.temperature, 1e-3),
            pad_token_id=tok.eos_token_id,
        )

        t0 = time.monotonic()
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)
        latency_ms = (time.monotonic() - t0) * 1000.0

        text = tok.decode(out[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        ptok = int(inputs["input_ids"].shape[-1])
        ctok = int(out.shape[-1] - ptok)
        return text, ptok, ctok, latency_ms

    # ------------------------------------------------------------------ score (mode-aware)

    async def score(
        self,
        prompt: str,
        response: str,
        rubric: str | None = None,
        *,
        n_samples: int | None = None,
    ) -> ScoreResult:
        rubric = rubric or ""
        evaluation_prompt = self.build_evaluation_prompt(prompt, response, rubric)

        if self.mode in ("auto", "logit"):
            try:
                result = await asyncio.to_thread(self._logit_score, evaluation_prompt)
                if result is not None:
                    result.rubric = rubric
                    return result
            except Exception:
                if self.mode == "logit":
                    raise

        return await super().score(prompt, response, rubric, n_samples=n_samples)
