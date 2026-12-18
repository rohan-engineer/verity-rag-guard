from pathlib import Path

import pytest

from verity.corpus import load_corpus
from verity.gateway import VerityGateway

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="session")
def gateway() -> VerityGateway:
    return VerityGateway(load_corpus(DATA / "sample_corpus.json"))
