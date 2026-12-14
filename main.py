"""Thin compatibility shim — real CLI lives in agentforge/cli.py.
Canonical usage: `pip install -e .` then `agentforge demo`, or `python -m agentforge demo`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agentforge.cli import main

if __name__ == "__main__":
    main()
