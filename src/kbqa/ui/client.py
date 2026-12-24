"""The front end's calls to the API."""

import json
from collections.abc import Iterator
from typing import Any

import httpx

TIMEOUT = httpx.Timeout(10.0, read=120.0)  # an agent can take a while between events
UNREACHABLE = "The service is not reachable right now. Please try again shortly."

MESSAGES = {
    401: "That access key is not recognised.",
    404: "This conversation is no longer available. Please ask again to start a new one.",
    422: "That question could not be read. Keep it under 1000 characters.",
    429: "Too many requests.",
}


def _error(status: int, detail: object) -> dict[str, Any]:
    message = MESSAGES.get(status) or "Something went wrong. Please try again."
    if status in (429, 503) and isinstance(detail, str):
        message = detail[:1].upper() + detail[1:]
    return {"type": "error", "status": status, "detail": message}


def stream_query(
    base_url: str, body: dict[str, Any], headers: dict[str, str]
) -> Iterator[dict[str, Any]]:
    """The events of /query/stream. Failures come as an `error` event, never as an exception."""
    finished = False
    try:
        with httpx.stream(
            "POST", f"{base_url}/query/stream", json=body, headers=headers, timeout=TIMEOUT
        ) as response:
            if response.status_code != 200:
                response.read()
                try:
                    detail = response.json().get("detail")
                except ValueError:
                    detail = None
                yield _error(response.status_code, detail)
                return
            for line in response.iter_lines():
                if line:
                    event = json.loads(line)
                    finished = event["type"] in ("final", "error")
                    if event["type"] == "error":
                        event = _error(event["status"], event.get("detail"))
                    yield event
    except httpx.HTTPError, ValueError:
        yield {"type": "error", "status": 0, "detail": UNREACHABLE}
        return
    if not finished:  # the connection closed with no answer
        yield {"type": "error", "status": 0, "detail": UNREACHABLE}


def send_feedback(base_url: str, request_id: str, rating: str, headers: dict[str, str]) -> bool:
    try:
        response = httpx.post(
            f"{base_url}/feedback",
            json={"request_id": request_id, "rating": rating},
            headers=headers,
            timeout=TIMEOUT,
        )
    except httpx.HTTPError:
        return False
    return response.status_code == 204
