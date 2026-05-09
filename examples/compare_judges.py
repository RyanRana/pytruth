"""Compare multiple judges side-by-side."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytruth as pt
from pytruth.judges.mock import MockJudge


async def main():
    # Three differently-biased mock judges
    j_clean   = MockJudge(length_bias=0.1, markdown_bias=0.1, citation_bias=0.1,
                          sycophancy_bias=0.1, scaffold_bias=0.1, noise_sigma=0.1)
    j_biased  = MockJudge(length_bias=2.0, markdown_bias=1.0, citation_bias=0.8,
                          sycophancy_bias=0.7, scaffold_bias=0.6, noise_sigma=0.2)
    j_noisy   = MockJudge(length_bias=0.5, markdown_bias=0.3, citation_bias=0.3,
                          noise_sigma=1.5)
    j_clean.model = "mock-clean"
    j_biased.model = "mock-biased"
    j_noisy.model = "mock-noisy"

    comp = await pt.compare([j_clean, j_biased, j_noisy], domain="general", suite="standard")
    df = comp.to_dataframe()
    print(df.to_string(index=False))


if __name__ == "__main__":
    asyncio.run(main())
