"""Delete old traces. Run it daily: uv run python scripts/purge.py"""

from kbqa.config import get_settings
from kbqa.db import connect
from kbqa.tracestore import TraceStore


def main() -> None:
    settings = get_settings()
    with connect(settings.database_url) as conn:
        deleted = TraceStore(conn).purge(settings.trace_retention_days)
    print(f"deleted {deleted} traces older than {settings.trace_retention_days} days")


if __name__ == "__main__":
    main()
