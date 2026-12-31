"""The bundled real-data example (examples/data/dexuseu_fred.csv) is intact."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


def load() -> pd.DataFrame:
    return pd.read_csv(DATA / "dexuseu_fred.csv", index_col="date", parse_dates=True)


def test_csv_shape_and_columns():
    df = load()
    assert list(df.columns) == ["DEXUSEU"]
    assert len(df) > 7000  # 1999-01-04 onward, daily business days


def test_index_is_monotonic_and_unique():
    idx = load().index
    assert isinstance(idx, pd.DatetimeIndex)
    assert idx.is_monotonic_increasing and idx.is_unique
    assert idx[0] == pd.Timestamp("1999-01-04")


def test_no_missing_and_plausible_values():
    s = load()["DEXUSEU"]
    assert not s.isna().any()
    assert s.dtype.kind == "f"
    assert s.between(0.5, 2.0).all()  # USD per EUR has never left this range


def test_file_is_small_and_documented():
    assert (DATA / "dexuseu_fred.csv").stat().st_size < 1_000_000
    readme = (DATA / "README.md").read_text()
    assert "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSEU" in readme
    assert "Retrieved" in readme
