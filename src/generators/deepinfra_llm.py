import os
from openai import OpenAI, APIError, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from .base import BaseGenerator, GenerationResult


class DeepInfraGenerator(BaseGenerator):
    """DeepInfra hosts Llama models with an OpenAI-compatible API.

    Added 2026-04-20 as a replacement for the Groq free-tier Llama
    paraphraser after Groq TPD quota was exhausted and paid upgrade
    blocked. DeepInfra offers llama-3.3-70B-instruct at roughly
    $0.23 input / $0.40 output per million tokens.
    """

    provider = "deepinfra"
    default_model = "meta-llama/Llama-3.3-70B-Instruct"
    base_url = "https://api.deepinfra.com/v1/openai"

    def __init__(self, model: str | None = None):
        super().__init__(model)
        api_key = os.environ.get("DEEPINFRA_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPINFRA_API_KEY not set in environment")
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
