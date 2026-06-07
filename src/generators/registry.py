from .base import BaseGenerator
from .anthropic_llm import ClaudeGenerator
from .openai_llm import OpenAIGenerator
from .google_llm import GeminiGenerator
from .deepseek_llm import DeepSeekGenerator
from .groq_llm import GroqGenerator
from .deepinfra_llm import DeepInfraGenerator
from .cerebras_llm import CerebrasGenerator


_PROVIDERS: dict[str, type[BaseGenerator]] = {
    "anthropic": ClaudeGenerator,
    "openai": OpenAIGenerator,
    "google": GeminiGenerator,
    "deepseek": DeepSeekGenerator,
    "groq": GroqGenerator,
    "deepinfra": DeepInfraGenerator,
    "cerebras": CerebrasGenerator,
}


def get_generator(provider: str, model: str | None = None) -> BaseGenerator:
    provider_lower = provider.lower()
    if provider_lower not in _PROVIDERS:
        raise ValueError(
            f"Unknown provider {provider!r}. "
            f"Available: {sorted(_PROVIDERS.keys())}"
        )
    cls = _PROVIDERS[provider_lower]
    return cls(model=model)


def list_providers() -> list[str]:
    return sorted(_PROVIDERS.keys())
