#!/usr/bin/env python3
"""Run the standalone LLM Gateway.

Usage:
    python run.py [--config config.yaml] [--host 127.0.0.1] [--port 8010]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402

from gateway.config import load_config  # noqa: E402
from gateway.main import create_app  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the standalone LLM Gateway")
    parser.add_argument("--config", dest="config_path", default=None, help="Path to YAML config file")
    parser.add_argument("--host", default=None, help="Bind host (overrides config)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (overrides config)")
    parser.add_argument("--log-level", default="info", help="Uvicorn log level")
    args = parser.parse_args()

    config = load_config(args.config_path)
    if args.host:
        config.server.host = args.host
    if args.port:
        config.server.port = args.port

    app = create_app(config)
    print(f"LLM gateway listening on http://{config.server.host}:{config.server.port}")
    print(f"Data directory: {config.runtime_root}")
    uvicorn.run(app, host=config.server.host, port=config.server.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
