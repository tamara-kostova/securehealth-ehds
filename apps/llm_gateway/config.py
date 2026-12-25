from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# "local" is any server with an OpenAI-compatible API (Ollama, vLLM, SGLang, llama.cpp).
# "ollama" is the older name for the same thing.
ProviderName = Literal["anthropic", "openai", "ollama", "local"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: ProviderName = "ollama"
    # Provider used to synthesize skills when the primary LLM fails
    skill_synth_provider: ProviderName = "anthropic"
    # When true, a skill is reused only after a reviewer approved it.
    # When false, a skill that ran successfully once in an SPE may be reused.
    skill_require_approval: bool = False
    # When true, a stored skill is revised by the synthesis model when code that used it
    # fails, and the revision takes the skill's place once it has run successfully.
    skill_refine: bool = True
    # Model that plans and combines supervised questions (`supervise` in spe_startup).
    # Unset: the skill-synthesis model. It sees view and column names and the code the
    # small model wrote, never rows.
    supervisor_provider: ProviderName | None = None
    # Embeddings for skill retrieval ("none" = keyword overlap only)
    embedding_provider: Literal["none", "ollama", "openai"] = "none"
    ollama_embedding_model: str = "nomic-embed-text"
    openai_embedding_model: str = "text-embedding-3-small"
    # Minimum cosine similarity for an embedding match
    # Deliberately high: on OMOP questions, unrelated questions about the same views score
    # 0.6-0.9 with general-purpose embedding models, and a mismatched skill misleads the
    # primary model more than no skill does.
    skill_min_similarity: float = 0.85
    # Sampling temperature for local models (unset = the model's default).
    # Set it to 0 for repeatable evaluation runs.
    llm_temperature: float | None = None
    # Upper bound on a local model's reply, in tokens, including any thinking. A small model can fall into a
    # loop and generate for minutes; analysis code needs a few hundred tokens.
    llm_max_tokens: int | None = 2000
    # Largest prompt plus reply a local model may use, in tokens as its server counts
    # them. A larger one is refused, as it would be on a machine with that little memory.
    # The server's own window must be larger, or it may shorten the prompt unnoticed.
    llm_context_limit: int | None = None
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

    # Local models on any OpenAI-compatible server. Unset values fall back to the OLLAMA_*
    # ones above; embeddings always use OLLAMA_BASE_URL.
    local_base_url: str = ""
    local_api_key: str = ""
    local_model: str = ""
    # Extra request fields as JSON, for example to switch thinking off.
    local_extra_body: dict = {}
    # The model that supervises, and that writes skills when SKILL_SYNTH_PROVIDER=local.
    # Unset: the worker's model. The address is only needed when it runs elsewhere, and
    # then the worker's key is not sent there.
    supervisor_model: str = ""
    supervisor_base_url: str = ""
    supervisor_api_key: str = ""
    supervisor_extra_body: dict = {}

    discovery_api_url: str = "http://localhost:8003"
    permit_service_url: str = "http://localhost:8002"


settings = Settings()
