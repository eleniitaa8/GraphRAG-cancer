# src/llm_metrics.py
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

# Pricing in USD per 1M tokens (text / image / video),
# from official Gemini API pricing docs for the Developer API.:contentReference[oaicite:1]{index=1}
MODEL_PRICING_USD: Dict[str, Dict[str, float]] = {
    "gemini-2.5-flash": {
        "input_per_million": 0.30,
        "output_per_million": 2.50,
    },
    # If you ever switch to the preview name, treat it the same:
    "gemini-2.5-flash-preview-09-2025": {
        "input_per_million": 0.30,
        "output_per_million": 2.50,
    },
    # Optional: legacy model you might still use somewhere
    "gemini-1.5-flash": {
        "input_per_million": 0.075,
        "output_per_million": 0.30,
    },
}


@dataclass
class LLMUsage:
    """
    Lightweight container for LLM usage information.

    - prompt/output/total_tokens are Optional[int] so we can represent "unknown"
      (e.g. for backend GraphRAG until we wire it up).
    """

    model: str
    prompt_tokens: Optional[int]
    output_tokens: Optional[int]
    total_tokens: Optional[int]
    calls: int = 1
    cost_usd: Optional[float] = None
    cost_eur: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _get_usd_to_eur_rate_from_env() -> Optional[float]:
    """
    Read an approximate USD→EUR rate from environment variables.

    You can set, for example:
        USD_TO_EUR_RATE=0.87
    in your .env file. If not set or invalid, we just skip EUR cost.
    """
    raw = os.getenv("USD_TO_EUR_RATE") or os.getenv("USD_EUR_RATE")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def estimate_cost_usd(model: str, prompt_tokens: int, output_tokens: int) -> Optional[float]:
    """
    Estimate cost in USD given token counts and a model name.

    Returns None if we don't know the pricing for this model.
    """
    pricing = MODEL_PRICING_USD.get(model)
    if not pricing:
        return None

    input_cost = (prompt_tokens / 1_000_000.0) * pricing["input_per_million"]
    output_cost = (output_tokens / 1_000_000.0) * pricing["output_per_million"]
    return input_cost + output_cost


def build_usage_from_response(
    response: Any,
    *,
    model: str,
    usd_to_eur_rate: Optional[float] = None,
) -> Optional[LLMUsage]:
    """
    Extract usage information from a google-genai GenerateContentResponse.

    If response.usage_metadata is missing (older versions, errors, etc.),
    returns None instead of raising.
    """
    usage_meta = getattr(response, "usage_metadata", None)
    if usage_meta is None:
        return None

    prompt_raw = getattr(usage_meta, "prompt_token_count", None)
    output_raw = getattr(usage_meta, "candidates_token_count", None)
    total_raw = getattr(usage_meta, "total_token_count", None)

    prompt_tokens: Optional[int] = int(prompt_raw) if prompt_raw is not None else None
    output_tokens: Optional[int] = int(output_raw) if output_raw is not None else None
    total_tokens: Optional[int] = int(total_raw) if total_raw is not None else None

    # Si no tenemos output_tokens pero sí total+prompt, lo deducimos.
    if output_tokens is None and total_tokens is not None and prompt_tokens is not None:
        output_tokens = max(total_tokens - prompt_tokens, 0)

    # Si no tenemos total_tokens pero sí prompt+output, lo sumamos.
    if total_tokens is None and prompt_tokens is not None and output_tokens is not None:
        total_tokens = prompt_tokens + output_tokens

    # Si no tenemos ni prompt ni output, no podemos estimar coste.
    if prompt_tokens is None and output_tokens is None:
        cost_usd = None
    else:
        cost_usd = estimate_cost_usd(
            model,
            prompt_tokens or 0,
            output_tokens or 0,
        )

    if usd_to_eur_rate is None:
        usd_to_eur_rate = _get_usd_to_eur_rate_from_env()
    cost_eur = (
        cost_usd * usd_to_eur_rate
        if (cost_usd is not None and usd_to_eur_rate is not None)
        else None
    )

    return LLMUsage(
        model=model,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        calls=1,
        cost_usd=cost_usd,
        cost_eur=cost_eur,
    )
