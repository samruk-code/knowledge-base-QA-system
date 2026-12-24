"""Contextual retrieval: a model describes where each chunk sits in its document."""

import anthropic

PROMPT = """Here is a chunk from the document above:
<chunk>
{chunk}
</chunk>
Write one or two short sentences that situate this chunk within the document, to improve search
retrieval of the chunk. Name the subject, section and any product or SKU it concerns that the
chunk itself leaves out. Reply with the sentences only."""


class ContextError(Exception):
    """The model did not finish a description."""


class Contextualizer:
    def __init__(self, client: anthropic.Anthropic, model: str) -> None:
        self._client = client
        self._model = model
        self.name = f"{model}:{PROMPT}"  # a change to either re-ingests the documents
        self.usage = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}

    def __call__(self, document: str, chunks: list[str]) -> list[str]:
        return [self._describe(document, chunk) for chunk in chunks]

    def _describe(self, document: str, chunk: str) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=1000,
            thinking={"type": "disabled"},
            output_config={"effort": "low"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"<document>\n{document}\n</document>",
                            # The same for every chunk of a document, so later calls read it
                            # from the prompt cache.
                            "cache_control": {"type": "ephemeral"},
                        },
                        {"type": "text", "text": PROMPT.format(chunk=chunk)},
                    ],
                }
            ],
        )
        if response.stop_reason != "end_turn":
            raise ContextError(f"model stopped with {response.stop_reason}")
        usage = response.usage
        self.usage["input"] += usage.input_tokens
        self.usage["cache_write"] += usage.cache_creation_input_tokens or 0
        self.usage["cache_read"] += usage.cache_read_input_tokens or 0
        self.usage["output"] += usage.output_tokens
        return "".join(block.text for block in response.content if block.type == "text").strip()
