"""Domain-LoRA adapter loading."""

from __future__ import annotations


def load_domain_adapter(base_model_id: str, adapter_id: str, device: str = "auto"):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
    except ImportError as e:
        raise ImportError(
            "Adapter loading requires `pytruth[train]`. "
            "Install with `pip install pytruth[train]`."
        ) from e

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    base = AutoModelForCausalLM.from_pretrained(base_model_id)
    model = PeftModel.from_pretrained(base, adapter_id).to(device)
    tok = AutoTokenizer.from_pretrained(base_model_id)
    return model, tok
