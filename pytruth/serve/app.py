"""FastAPI service for a pytruth judge.

Endpoints:
    POST /v1/score     — score one (prompt, response)
    POST /v1/compare   — pairwise comparison with invariance check
    POST /v1/probe     — run the probe battery and return a Bias Card
    GET  /v1/judges    — list mounted judges
    GET  /v1/health    — liveness check
    GET  /              — minimal frontend (Ollama-style)
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Optional


_GLOBAL_JUDGE = None
_GLOBAL_JUDGES: dict[str, Any] = {}


# Try to import FastAPI/Pydantic eagerly so request models can live at module scope.
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel
    _SERVE_AVAILABLE = True
except ImportError:
    _SERVE_AVAILABLE = False
    BaseModel = object  # type: ignore


if _SERVE_AVAILABLE:
    class ScoreRequest(BaseModel):
        prompt: str
        response: str
        rubric: Optional[str] = None
        judge: Optional[str] = None
        n_samples: Optional[int] = None

    class CompareRequest(BaseModel):
        prompt: str
        a: str
        b: str
        rubric: Optional[str] = None
        judge: Optional[str] = None
        check_invariance: bool = True

    class ProbeRequest(BaseModel):
        domain: str = "general"
        suite: str = "standard"
        n_per_probe: int = 3
        judge: Optional[str] = None


def _make_app():
    if not _SERVE_AVAILABLE:
        raise ImportError(
            "Serving requires `pytruth[serve]`. "
            "Install with `pip install pytruth[serve]`."
        )

    app = FastAPI(title="pytruth", version="0.1.0",
                  description="Measure and remove surface bias in LLM judges.")

    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    def _resolve_judge(name: str | None):
        if name and name in _GLOBAL_JUDGES:
            return _GLOBAL_JUDGES[name]
        if _GLOBAL_JUDGE is not None:
            return _GLOBAL_JUDGE
        if _GLOBAL_JUDGES:
            return next(iter(_GLOBAL_JUDGES.values()))
        raise HTTPException(503, "No judge mounted. Use `pytruth serve` or `pt.serve(judge)`.")

    @app.get("/", response_class=HTMLResponse)
    def index():
        index_path = static_dir / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h1>pytruth</h1><p>Frontend not found.</p>")
        return HTMLResponse(index_path.read_text())

    @app.get("/v1/health")
    def health():
        return {
            "status": "ok",
            "version": "0.1.0",
            "judges_mounted": list(_GLOBAL_JUDGES.keys()) or (
                [_GLOBAL_JUDGE.model] if _GLOBAL_JUDGE else []
            ),
        }

    @app.get("/v1/judges")
    def list_judges():
        out = {}
        for name, j in _GLOBAL_JUDGES.items():
            out[name] = {"model": j.model, "type": type(j).__name__}
        if _GLOBAL_JUDGE and _GLOBAL_JUDGE.model not in out:
            out["default"] = {"model": _GLOBAL_JUDGE.model, "type": type(_GLOBAL_JUDGE).__name__}
        return {"judges": out}

    @app.post("/v1/score")
    async def score(req: ScoreRequest):
        judge = _resolve_judge(req.judge)
        result = await judge.score(req.prompt, req.response, req.rubric,
                                   n_samples=req.n_samples)
        return result.to_dict()

    @app.post("/v1/compare")
    async def compare(req: CompareRequest):
        judge = _resolve_judge(req.judge)
        sa, sb = await asyncio.gather(
            judge.score(req.prompt, req.a, req.rubric),
            judge.score(req.prompt, req.b, req.rubric),
        )
        winner = "a" if sa.score > sb.score else "b" if sb.score > sa.score else "tie"
        result = {
            "winner": winner,
            "margin": float(abs(sa.score - sb.score)),
            "score_a": sa.score,
            "score_b": sb.score,
            "score_a_dist": [float(x) for x in sa.score_dist],
            "score_b_dist": [float(x) for x in sb.score_dist],
        }
        if req.check_invariance:
            from pytruth.orbits.base import registry as tr
            from pytruth.orbits import deterministic  # noqa: F401
            transforms = tr.by_domain(None)[:5]
            violated = []
            for t in transforms:
                a_var = next((r for r in t.fn(req.a) if r.changed), None)
                b_var = next((r for r in t.fn(req.b) if r.changed), None)
                if not a_var or not b_var:
                    continue
                sa2, sb2 = await asyncio.gather(
                    judge.score(req.prompt, a_var.perturbed, req.rubric),
                    judge.score(req.prompt, b_var.perturbed, req.rubric),
                )
                new_winner = "a" if sa2.score > sb2.score else "b" if sb2.score > sa2.score else "tie"
                if new_winner != winner:
                    violated.append({"transform": t.name,
                                     "score_a": sa2.score, "score_b": sb2.score})
            result["invariance_passed"] = len(violated) == 0
            result["invariance_violations"] = violated
        return result

    @app.post("/v1/probe")
    async def probe_endpoint(req: ProbeRequest):
        from pytruth.api import probe
        judge = _resolve_judge(req.judge)
        report = await probe(judge, domain=req.domain, suite=req.suite,
                             n_per_probe=req.n_per_probe)
        return report.bias_card.to_dict()

    return app


def serve_judge(judge, *, host: str = "127.0.0.1", port: int = 8000,
                additional_judges: dict | None = None):
    """Mount a judge and start uvicorn."""
    global _GLOBAL_JUDGE, _GLOBAL_JUDGES
    _GLOBAL_JUDGE = judge
    if additional_judges:
        _GLOBAL_JUDGES.update(additional_judges)

    try:
        import uvicorn
    except ImportError as e:
        raise ImportError(
            "Serving requires `pytruth[serve]`. "
            "Install with `pip install pytruth[serve]`."
        ) from e

    app = _make_app()
    print(f"pytruth: serving {judge.model} on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


# Module-level app for `uvicorn pytruth.serve.app:app` deployment.
app = _make_app() if _SERVE_AVAILABLE else None
