"""MAUVE distance between distributions of human vs laundered text.

MAUVE (Pillutla et al., NeurIPS 2021, arXiv:2102.01454) is the standard
NLP distribution-similarity metric. Replaces the n-gram TV-distance
approximation in the original design.

Why MAUVE: it projects both text corpora into a feature space via a
pretrained language model (GPT-2 by default), then compares the
distributions using a divergence frontier. Output is a single scalar in
(0, 1] where 1.0 = identical distributions.

Usage:
    from src.metrics import compute_mauve
    result = compute_mauve(laundered_texts, human_texts)
    print(result.score, result.frontier)
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class MauveResult:
    score: float
    frontier: Any | None
    n_samples_p: int
    n_samples_q: int
    featurizer: str


def compute_mauve(
    laundered_texts: list[str],
    human_texts: list[str],
    featurizer: str = "gpt2-large",
    max_text_length: int = 512,
    device_id: int = -1,
    verbose: bool = False,
) -> MauveResult:
    """Compute MAUVE score between two corpora.

    Args:
        laundered_texts: list of strings, the P distribution (laundered).
        human_texts:     list of strings, the Q distribution (reference).
        featurizer:      HF model ID used to embed text. Default GPT-2 large.
        max_text_length: truncate each text to this many tokens.
        device_id:       -1 for CPU, 0+ for CUDA / MPS device index.
        verbose:         print progress.

    Returns:
        MauveResult with score in (0, 1]; 1.0 = identical distributions.
    """
    # Lazy import: mauve-text pulls in torch + transformers which are heavy.
    import mauve  # type: ignore

    out = mauve.compute_mauve(
        p_text=laundered_texts,
        q_text=human_texts,
        featurize_model_name=featurizer,
        max_text_length=max_text_length,
        device_id=device_id,
        verbose=verbose,
    )
    return MauveResult(
        score=float(out.mauve),
        frontier=out.divergence_curve,
        n_samples_p=len(laundered_texts),
        n_samples_q=len(human_texts),
        featurizer=featurizer,
    )
