"""What a Claude API call costs."""

# US dollars per million tokens: (input, output, cache write, cache read). Claude API list
# prices. Haiku's is the one for prompts under 100,000 tokens, which all of ours are.
PRICES = {
    "claude-opus-5-6": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-6": (2.00, 10.00, 2.50, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float | None:
    """None for a model without a known price. `input_tokens` excludes cached ones."""
    if model not in PRICES:
        return None
    input_price, output_price, write_price, read_price = PRICES[model]
    return (
        input_tokens * input_price
        + output_tokens * output_price
        + cache_write_tokens * write_price
        + cache_read_tokens * read_price
    ) / 1_000_000
