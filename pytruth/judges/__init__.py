"""LLM judge interfaces with distributional score outputs."""

from pytruth.judges.base import Judge, ScoreResult, parse_score
from pytruth.judges.ensemble import EnsembleJudge
from pytruth.judges.mock import MockJudge

__all__ = ["Judge", "ScoreResult", "parse_score", "EnsembleJudge", "MockJudge"]


def from_mock(**kwargs) -> Judge:
    """Construct a MockJudge for offline testing."""
    return MockJudge(**kwargs)


def from_openai(model: str, **kwargs) -> Judge:
    """Construct an OpenAI judge. Requires `pytruth[openai]`."""
    from pytruth.judges.openai import OpenAIJudge
    return OpenAIJudge(model=model, **kwargs)


def from_anthropic(model: str, **kwargs) -> Judge:
    """Construct an Anthropic judge. Requires `pytruth[anthropic]`."""
    from pytruth.judges.anthropic import AnthropicJudge
    return AnthropicJudge(model=model, **kwargs)


def from_hf(base: str, adapter: str | None = None, **kwargs) -> Judge:
    """Construct a HuggingFace judge with optional LoRA adapter.

    Requires `pytruth[hf]`.
    """
    from pytruth.judges.hf import HFJudge
    return HFJudge(base=base, adapter=adapter, **kwargs)


def from_pretrained(model_id: str, **kwargs) -> Judge:
    """Load a pretrained pytruth judge from HuggingFace Hub.

    Equivalent to `from_hf(base=base_in_card, adapter=model_id)` for adapter
    artifacts, or `from_hf(base=model_id)` for full model artifacts.
    """
    from pytruth.judges.hf import HFJudge
    return HFJudge.from_pretrained(model_id, **kwargs)


# Hoist constructors onto the Judge class so users can write `pt.Judge.from_openai(...)`.
Judge.from_openai = staticmethod(from_openai)
Judge.from_anthropic = staticmethod(from_anthropic)
Judge.from_hf = staticmethod(from_hf)
Judge.from_pretrained = staticmethod(from_pretrained)
Judge.from_mock = staticmethod(from_mock)
