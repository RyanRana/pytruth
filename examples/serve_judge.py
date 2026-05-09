"""Serve a judge as an HTTP API with the minimal pytruth frontend.

Visit http://localhost:8000/ in your browser after running.
Requires `pytruth[serve]`: pip install fastapi uvicorn jinja2.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytruth as pt


def main():
    judge = pt.Judge.from_mock(length_bias=1.5, markdown_bias=0.6, sycophancy_bias=0.4)
    pt.serve(judge, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
