from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM Provider Configuration (Port and Adapter Pattern)
    llm_provider: Literal["openai"] = Field(
        default="openai",
        description="LLM provider to use (openai, ...)",
    )

    # OpenAI Configuration
    openai_api_key: Optional[SecretStr] = Field(
        default=None,
        description="OpenAI API key (required if llm_provider=openai)",
    )
    openai_model: str = Field(
        default="gpt-4o",
        description="OpenAI model to use for completions",
    )
    openai_max_tokens: int = Field(
        default=4096,
        ge=1,
        le=128000,
        description="Maximum tokens in LLM response",
    )
    openai_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Temperature for LLM sampling",
    )

    # Application Configuration
    app_env: Literal["development", "production"] = Field(
        default="development",
        description="Application environment",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging level",
    )
    debug: bool = Field(
        default=False,
        description="Enable debug mode",
    )

    # Memory Configuration
    max_conversation_tokens: int = Field(
        default=8000,
        ge=1000,
        le=128000,
        description="Maximum tokens to keep in conversation history",
    )

    # Request Limits
    max_input_tokens: int = Field(
        default=25000,
        ge=1000,
        le=100000,
        description="Maximum input tokens per LLM request (prevents rate limit errors)",
    )
    max_images_per_request: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of images to send to vision model per request",
    )

    # API Configuration
    api_host: str = Field(
        default="0.0.0.0",
        description="API host address",
    )
    api_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="API port number",
    )

    # Agent Configuration
    max_agent_iterations: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum iterations in agent loop",
    )
    tool_timeout_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=300.0,
        description="Timeout for tool execution in seconds",
    )

    # Retry Configuration
    max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum retries for failed operations",
    )
    retry_base_delay: float = Field(
        default=1.0,
        ge=0.1,
        le=10.0,
        description="Base delay between retries in seconds",
    )

    # Storage Configuration (Port and Adapter Pattern)
    storage_backend: Literal["memory"] = Field(
        default="memory",
        description="Storage backend adapter to use (memory, ...)",
    )

    @property
    def is_development(self) -> bool:
        return self.app_env == "development"

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
