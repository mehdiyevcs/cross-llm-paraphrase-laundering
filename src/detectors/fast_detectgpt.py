"""Fast-DetectGPT detector (Bao et al., ICLR 2024, arXiv:2310.05130).

Stub for Phase 4 (Detection). Full implementation runs on Colab Pro+
with an A100 because it needs a scorer LM (GPT-2-XL or Falcon-7B) and
a reference LM for conditional-probability curvature.

The Fast-DetectGPT paper repo is:
    https://github.com/baoguangsheng/fast-detect-gpt

Usage (once implemented):
    det = FastDetectGPTDetector(
        scorer="gpt2-xl",
        reference="falcon-7b",
    )
    p_ai = det.score("Some text here")   # float in [0, 1]
"""

from dataclasses import dataclass


@dataclass
class FastDetectGPTConfig:
    scorer_model: str = "gpt2-xl"
    reference_model: str = "tiiuae/falcon-7b"
    max_tokens: int = 512
    device: str = "cuda"


class FastDetectGPTDetector:
    """Stub. Implement in Phase 4 before detector runs."""

    def __init__(self, config: FastDetectGPTConfig | None = None) -> None:
        self.config = config or FastDetectGPTConfig()
        self._loaded = False

    def load(self) -> None:
        # Implementation deferred to Phase 4.
        raise NotImplementedError(
            "Fast-DetectGPT implementation pending Phase 4. "
            "Reference: arXiv:2310.05130, repo baoguangsheng/fast-detect-gpt"
        )

    def score(self, text: str) -> float:
        raise NotImplementedError("See load() note.")
