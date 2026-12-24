"""Latency, cost and guardrail rates from the traces: uv run python -m kbqa.report"""

import argparse
import sys
from datetime import timedelta

import psycopg

from kbqa.config import get_settings
from kbqa.db import connect

WINDOW = "created_at >= now() - %(window)s"

# (title, column names, query)
SECTIONS = (
    (
        "Requests",
        ("mode", "requests", "failed", "p50_ms", "p95_ms", "mean_cost_usd", "abstained"),
        f"""
        SELECT mode, count(*), count(*) FILTER (WHERE status >= 500),
               round(percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)),
               round(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)),
               round(avg(cost_usd)::numeric, 6),
               round(avg(abstained::int), 3)
        FROM requests WHERE {WINDOW} GROUP BY mode ORDER BY mode
        """,
    ),
    (
        "Time by stage",
        ("stage", "spans", "p50_s", "p95_s"),
        f"""
        SELECT concat_ws(' ', s ->> 'name', s ->> 'purpose') AS stage, count(*),
               percentile_cont(0.5) WITHIN GROUP (ORDER BY (s ->> 'seconds')::float),
               percentile_cont(0.95) WITHIN GROUP (ORDER BY (s ->> 'seconds')::float)
        FROM requests, jsonb_array_elements(spans) AS s
        WHERE {WINDOW} AND s ? 'seconds'
        GROUP BY stage ORDER BY 4 DESC
        """,
    ),
    (
        "Degraded and guardrails",
        ("what", "requests", "share"),
        f"""
        WITH recent AS (SELECT * FROM requests WHERE {WINDOW}),
        flags AS (
            SELECT id, unnest(degraded) AS what FROM recent
            UNION
            SELECT id, s ->> 'name' FROM recent, jsonb_array_elements(spans) AS s
            WHERE s ->> 'name' IN ('blocked', 'redacted', 'citation_problems')
        )
        SELECT what, count(*), round(count(*)::numeric / (SELECT count(*) FROM recent), 3)
        FROM flags GROUP BY what ORDER BY what
        """,
    ),
    (
        "Tool calls",
        ("tool", "calls"),
        f"""
        SELECT s ->> 'tool', count(*) FROM requests, jsonb_array_elements(spans) AS s
        WHERE {WINDOW} AND s ->> 'name' = 'tool_call'
        GROUP BY 1 ORDER BY 2 DESC
        """,
    ),
    (
        "Feedback",
        ("rating", "count"),
        f"""
        SELECT rating, count(*) FROM feedback JOIN requests ON requests.id = request_id
        WHERE {WINDOW.replace("created_at", "requests.created_at")}
        GROUP BY rating ORDER BY rating
        """,
    ),
)


def report(conn: psycopg.Connection, window: timedelta) -> str:
    lines = []
    for title, columns, query in SECTIONS:
        rows = conn.execute(query.encode(), {"window": window}).fetchall()
        lines += [f"\n## {title}\n"]
        if not rows:
            lines.append("none")
            continue
        lines += [f"| {' | '.join(columns)} |", "|---" * len(columns) + "|"]
        lines += [f"| {' | '.join(str(value) for value in row)} |" for row in rows]
    return "\n".join(lines)


def _window(text: str) -> timedelta:
    units = {"h": "hours", "d": "days"}
    if len(text) < 2 or text[-1] not in units or not text[:-1].isdigit():
        raise argparse.ArgumentTypeError("use a number of hours or days, such as 24h or 7d")
    return timedelta(**{units[text[-1]]: int(text[:-1])})


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m kbqa.report")
    parser.add_argument("--since", type=_window, default=timedelta(hours=24), help="24h, 7d, ...")
    args = parser.parse_args()
    with connect(get_settings().database_url) as conn:
        print(report(conn, args.since))
    return 0


if __name__ == "__main__":
    sys.exit(main())
