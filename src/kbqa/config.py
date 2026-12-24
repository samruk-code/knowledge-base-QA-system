"""Application settings. The only module that reads environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApiKey(BaseModel):
    key: SecretStr
    visibility: list[str] = ["public"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://user:kbqa@localhost:5432/kbqa"
    anthropic_api_key: SecretStr = SecretStr("")
    log_level: str = "INFO"
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    llm_model: str = "claude-haiku-5-5"
    judge_model: str = "claude-opus-5-6"  # grades answers in the eval
    chunk_strategy: Literal["fixed", "headings"] = "fixed"
    chunk_size: int = 1200  # characters, about 300 tokens
    chunk_overlap: int = 200
    contextual_retrieval: bool = False  # calls the Claude API once per chunk at ingest
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "dense"
    rerank_model: str = ""  # a cross-encoder; empty turns reranking off
    rerank_candidates: int = 20
    agent_model: str = "claude-sonnet-5-6"  # runs the agent loop and writes its answer
    small_model: str = "claude-haiku-5-5"  # query rewriting and scope checks
    agent_max_iterations: int = 5
    agent_token_budget: int = 60_000
    agent_time_budget_seconds: float = 60.0
    agent_rewrite: bool = True
    abstain_on_low_confidence: bool = False  # agent only; unmeasured
    history_keep_turns: int = 4  # exchanges kept word for word
    history_max_chars: int = 4000  # older ones are summarized once history passes this
    api_keys: dict[str, ApiKey] = {}  # by principal name; no key means public documents only
    llm_timeout_seconds: float = 20.0  # per attempt
    llm_max_retries: int = 1  # by the SDK, before the fallback model is tried
    fallback_model: str = "claude-sonnet-5-6"  # when llm_model fails; empty turns it off
    breaker_threshold: int = 5  # transient failures in a row before a model is skipped
    breaker_reset_seconds: float = 30.0
    db_connect_timeout_seconds: int = 3
    db_statement_timeout_ms: int = 5000
    scope_check: bool = False  # an extra small-model call per question; unmeasured

    max_request_cost_usd: float = 0.05  # checked before each model call
    rate_limit_per_minute: int = 30  # per principal, or per address without a key; 0 is off
    auth_failures_per_minute: int = 10  # wrong keys per address
    max_concurrent_requests: int = 4  # the local models are shared, so more would only queue
    trace_retention_days: int = 30
    prompt_caching: bool = True  # on the agent loop
    max_daily_cost_usd: float = 1.0  # across all callers, over 24 hours; 0 is off
    # A front end that sends this as X-Proxy-Secret may name its visitor's address in
    # X-Client-Address, so that visitors are rate limited one by one.
    proxy_secret: SecretStr = SecretStr("")
    commit: str = ""  # recorded in traces where there is no git checkout
    api_url: str = "http://localhost:8000"  # where the Streamlit front end finds the API

    @field_validator("api_keys")
    @classmethod
    def _reserved_name(cls, keys: dict[str, ApiKey]) -> dict[str, ApiKey]:
        if "anonymous" in keys:
            raise ValueError("'anonymous' is the name of callers without a key")
        return keys


@lru_cache
def get_settings() -> Settings:
    return Settings()
