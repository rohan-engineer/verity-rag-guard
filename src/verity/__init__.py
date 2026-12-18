"""Verity — a RAG reliability & abstention gateway.

Verity sits in front of a retrieval-augmented generation (RAG) pipeline and
decides, per query, whether the retrieved evidence is strong enough to answer
or whether the system should abstain. Every answer carries calibrated
confidence and verified citations; every abstention carries a reason.
"""

from verity.config import VerityConfig
from verity.gateway import AskResult, VerityGateway

__version__ = "0.1.0"
__all__ = ["AskResult", "VerityConfig", "VerityGateway", "__version__"]
