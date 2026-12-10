from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["anthropic", "openai", "ollama"] = "ollama"
    # Provider used to synthesize skills when the primary LLM fails
    skill_synth_provider: Literal["anthropic", "openai", "ollama"] = "anthropic"
    # When true, a skill is reused only after a reviewer approved it.
    # When false, a skill that ran successfully once in an SPE may be reused.
    skill_require_approval: bool = False
    # Embeddings for skill retrieval ("none" = keyword overlap only)
    embedding_provider: Literal["none", "ollama", "openai"] = "none"
    ollama_embedding_model: str = "nomic-embed-text"
    openai_embedding_model: str = "text-embedding-3-small"
    # Minimum cosine similarity for an embedding match
    skill_min_similarity: float = 0.55
    reviewer_password: str = ""

    # Anthropic
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"

    # Ollama (OpenAI-compatible, no key needed)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    discovery_api_url: str = "http://localhost:8003"
    permit_service_url: str = "http://localhost:8002"


settings = Settings()
