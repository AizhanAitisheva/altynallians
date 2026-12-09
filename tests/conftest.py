import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402


@pytest.fixture(scope="session")
def pipeline_db(tmp_path_factory):
    """Run the full pipeline once on demo data into a temporary database."""
    from analytics.pipeline import run_pipeline

    db = tmp_path_factory.mktemp("db") / "test.db"
    original = config.DB_PATH
    config.DB_PATH = db
    result = run_pipeline(mode="demo", db_path=db)
    yield db, result
    config.DB_PATH = original


def make_events(rows):
    """Minimal events frame for weighting / index tests."""
    base = {"relevant": 1, "source_reliability": 1.0, "significance": 1.0, "novelty": 1.0, "half_life": 3.0,
            "linked_indicator": None, "direction": -1, "direct_coefficient": 1.0}
    df = pd.DataFrame([{**base, **r} for r in rows])
    df["published_at"] = pd.to_datetime(df["published_at"])
    return df
