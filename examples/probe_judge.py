"""Probe a judge end-to-end with a single high-level call."""

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytruth as pt


async def main():
    if os.environ.get("OPENAI_API_KEY"):
        judge = pt.Judge.from_openai("gpt-4o", n_samples=10)
    else:
        print("[no OPENAI_API_KEY] using MockJudge")
        judge = pt.Judge.from_mock()

    print(f"Probing {judge.model}...")
    report = await pt.probe(judge, domain="general", suite="standard", n_per_probe=3)
    print(report.to_markdown())
    report.save("results/probe.md")


if __name__ == "__main__":
    asyncio.run(main())
