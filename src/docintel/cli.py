from __future__ import annotations

import argparse

import uvicorn

from .config import get_settings


def main() -> None:
    ap = argparse.ArgumentParser(prog="docintel")
    sub = ap.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the API")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("purge", help="delete documents past their retention period")
    args = ap.parse_args()
    if args.cmd == "serve":
        uvicorn.run(
            "docintel.api.main:app",
            host=args.host,
            port=args.port,
            log_level=get_settings().log_level.lower(),
        )
    elif args.cmd == "purge":
        from .factory import build_components

        comp = build_components(get_settings())
        ids = comp.store.expired()
        for i in ids:
            comp.store.delete_document(i)
            comp.store.audit("cli", "retention_purge", i)
        print(f"purged {len(ids)} documents")
