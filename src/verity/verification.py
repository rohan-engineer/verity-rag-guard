"""Citation verification: every claim must be supported by its chunk."""

from __future__ import annotations

from dataclasses import dataclass

from verity.corpus import tokenize


@dataclass(frozen=True)
class Claim:
    """One answer sentence with the chunk it cites."""

    text: str
    chunk_id: str
    support: float
    verified: bool


def support_ratio(claim_text: str, chunk_text: str) -> float:
    """Fraction of claim content tokens present in the cited chunk."""
    claim_tokens = set(tokenize(claim_text))
    if not claim_tokens:
        return 0.0
    chunk_tokens = set(tokenize(chunk_text))
    return len(claim_tokens & chunk_tokens) / len(claim_tokens)


def verify_claims(
    claims: list[tuple[str, str]], chunk_texts: dict[str, str], threshold: float
) -> list[Claim]:
    """Verify (text, chunk_id) claims against their cited chunks."""
    verified: list[Claim] = []
    for text, chunk_id in claims:
        ratio = support_ratio(text, chunk_texts.get(chunk_id, ""))
        verified.append(
            Claim(text=text, chunk_id=chunk_id, support=ratio, verified=ratio >= threshold)
        )
    return verified
