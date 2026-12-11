"""CLI entrypoint for `vii-acp` (ACP stdio server)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

import acp

from assistant.acp.agent import ViiAcpAgent


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="vii-acp",
        description="Vii local ACP agent (JSON-RPC over stdio).",
    )
    parser.add_argument(
        "--inference-url",
        default=None,
        help="Override vii-inference base URL (default: VII_INFERENCE_URL or config.json).",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("VII_ACP_LOG_LEVEL", "WARNING"),
        help="Log level written to stderr (default: WARNING).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, str(args.log_level).upper(), logging.WARNING),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    agent = ViiAcpAgent(inference_url=args.inference_url)
    asyncio.run(acp.run_agent(agent))


if __name__ == "__main__":
    main()
