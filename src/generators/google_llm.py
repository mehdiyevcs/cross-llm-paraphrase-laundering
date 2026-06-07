import os
import time
from google import genai
from google.genai import types as genai_types
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import BaseGenerator, GenerationResult


class GeminiGenerator(BaseGenerator):
    """Google Gemini via the new google-genai SDK (google.generativeai deprecated).

    Includes a class-level rate limiter so batch jobs do not exceed the
    free-tier 10 RPM ceiling. The limiter only sleeps if the previous call
    was recent; it does not block between rounds where Gemini is idle.
    """

    provider = "google"
    default_model = "gemini-2.5-flash"

    # Class-level rate limiter: set to 0.0 when on paid Tier 1 (1000 RPM
    # ceiling, bursty traffic is fine). Set to 6.5 for free-tier 10 RPM.
    _min_interval_sec: float = 0.0
    _last_call_time: float = 0.0

    def __init__(self, model: str | None = None):
        super().__init__(model)
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY not set in environment")
        self.client = genai.Client(api_key=api_key)

    def _pace(self) -> None:
        """Sleep if the last Gemini call was less than `_min_interval_sec` ago."""
        now = time.monotonic()
        elapsed = now - GeminiGenerator._last_call_time
        if elapsed < self._min_interval_sec:
            time.sleep(self._min_interval_sec - elapsed)
        GeminiGenerator._last_call_time = time.monotonic()

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=60),
    )
    def generate(self, prompt, max_tokens=800, temperature=0.7):
        # Rate-limit Gemini calls to the free-tier 10 RPM.
        self._pace()
        # Thinking-mode policy (2026-05-12 retune):
        #   - 2.5 Pro REQUIRES thinking_budget > 0. Default (-1) lets the
        #     model spend most of the output budget on reasoning, leaving
        #     short answers. Bound thinking to 128 tokens (the API minimum
        #     for Pro) so the response gets the rest of max_output_tokens.
        #   - 2.5 Flash defaults to thinking on, which eats the output budget
        #     and truncates outputs to ~25 words. Disable on Flash.
        cfg_kwargs = dict(max_output_tokens=max_tokens, temperature=temperature)
        model_l = (self.model or "").lower()
        if "flash" in model_l:
            cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=0)
        elif "pro" in model_l:
            cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=128)
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(**cfg_kwargs),
        )
        text = response.text or ""
        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
        output_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0
        finish_reason = ""
        if response.candidates:
            finish_reason = str(response.candidates[0].finish_reason)
        return GenerationResult(
            text=text,
            model=self.model,
            provider=self.provider,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            metadata={"finish_reason": finish_reason},
        )
