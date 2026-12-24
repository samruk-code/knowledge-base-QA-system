"""Print why a question was answered as it was: uv run python -m kbqa.trace <request_id>"""

import argparse
import json
import sys
from typing import Any
from uuid import UUID

from kbqa.config import get_settings
from kbqa.db import connect
from kbqa.tracestore import TraceStore

SUMMARY = (
    "created_at",
    "status",
    "principal",
    "session_id",
    "mode",
    "question",
    "answer",
    "abstained",
    "degraded",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cost_usd",
    "config",
)


def render(record: dict[str, Any]) -> str:
    lines = [f"request {record['id']}"]
    lines += [f"  {name}: {record[name]}" for name in SUMMARY]
    lines.append("timeline")
    for item in sorted(record["spans"], key=lambda s: s["at"]):
        data = {k: v for k, v in item.items() if k not in ("name", "at", "seconds")}
        duration = f"{item['seconds']:7.3f}s" if "seconds" in item else " " * 8
        lines.append(f"  {item['at']:7.3f} {duration}  {item['name']}  {json.dumps(data)}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m kbqa.trace")
    parser.add_argument("request_id", type=UUID, help="from the X-Request-ID header")
    args = parser.parse_args()
    with connect(get_settings().database_url) as conn:
        record = TraceStore(conn).load(args.request_id)
    if record is None:
        print("no such request", file=sys.stderr)
        return 1
    print(render(record))
    return 0


if __name__ == "__main__":
    sys.exit(main())
