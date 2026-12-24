"""Who is asking, and what they may read. Decided here, never by the request body or the model."""

import hmac
from dataclasses import dataclass

from kbqa.config import ApiKey

ANONYMOUS = "anonymous"


@dataclass(frozen=True)
class Principal:
    id: str  # owns the sessions it creates
    visibility: list[str]


PUBLIC = Principal(ANONYMOUS, ["public"])


def authenticate(api_key: str | None, keys: dict[str, ApiKey]) -> Principal | None:
    """Anonymous without a key, and None for a key that is not known."""
    if api_key is None:
        return PUBLIC
    for name, entry in keys.items():
        expected = entry.key.get_secret_value()
        if expected and hmac.compare_digest(api_key.encode(), expected.encode()):
            return Principal(name, entry.visibility)
    return None
