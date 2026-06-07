import os
import time
from groq import Groq, APIError, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from .base import BaseGenerator, GenerationResult


class GroqGenerator(BaseGenerator):
    """Groq serves Llama models with fast LPU inference.

    Default pinned to llama-3.3-70b-versatile. If Groq deprecates this
    slug, update configs/models.yaml (not this file) and run
    scripts/00_check_keys.py to confirm the new slug responds.

    Includes a class-level rate limiter to stay within the 30 RPM
    free-tier limit for llama-3.3-70b-versatile. Set to 2.5s =>
    effective ~24 RPM, which leaves headroom for clock skew.
    """

    provider = "groq"
    default_model = "llama-3.3-70b-versatile"

    _min_interval_sec: float = 2.5
    _last_call_time: float = 0.0

    def __init__(self, model: str | None = None):
        super().__init__(model)
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set in environment")
        self.client = Groq(api_key=api_key)

    def _pace(self) -> None:
        now = time.monotonic()
        elapsed = now - GroqGenerator._last_call_time
        if elapsed < self._min_interval_sec:
            time.sleep(self._min_interval_sec - elapsed)
        GroqGenerator._last_call_time = time.monotonic()

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        retry=retry_if_exception_type((APIError, RateLimitError)),
    )
    def generate(self, prompt, max_tokens=800, temperature=0.7):
        self._pace()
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
