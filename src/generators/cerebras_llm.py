import os
from openai import OpenAI, APIError, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from .base import BaseGenerator, GenerationResult


class CerebrasGenerator(BaseGenerator):
    """Cerebras Inference hosts Llama models on CS-3 wafer-scale accelerators.

    Observed output throughput for llama-3.3-70b is around 450 tokens/sec,
    roughly 4-8x faster than typical GPU cloud inference. OpenAI-compatible
    REST API.

    Added 2026-04-20 as a replacement for DeepInfra Llama paraphrasing
    after DeepInfra throughput fluctuated between 5 and 45 seconds per
    article.
    """

    provider = "cerebras"
    default_model = "llama-3.3-70b"
    base_url = "https://api.cerebras.ai/v1"

    def __init__(self, model: str | None = None):
        super().__init__(model)
        api_key = os.environ.get("CEREBRAS_API_KEY")
        if not api_key:
            raise RuntimeError("CEREBRAS_API_KEY not set in environment")
        self.client = OpenAI(api_key=api_key, base_url=self.base_url)

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        retry=retry_if_exception_type((APIError, RateLimitError)),
    )
    def generate(self, prompt, max_tokens=800, temperature=0.7):
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        choice = response.choices[0]
        usage = response.usage
        return GenerationResult(
            text=choice.message.content or "",
            model=self.model,
            provider=self.provider,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            metadata={"finish_reason": choice.finish_reason},
        )
