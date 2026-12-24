"""CLI entry point for running CatDeskDetector."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from .engine import CatDeskEngine
from .web import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CatDeskDetector local service & web UI.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to CatDeskDetector project root (stores data/ and models/).",
    )
    parser.add_argument("--host", type=str, default=None, help="Bind host (default from config.json).")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default from config.json).")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    engine = CatDeskEngine(project_root=args.project_root, enable_camera=True)
    cfg = engine.get_config()
    host = args.host or cfg.host
    port = args.port or cfg.port

    app = create_app(engine, autostart=True)
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level=args.log_level.lower(),
        timeout_graceful_shutdown=3,
    )


if __name__ == "__main__":
    main()
