import numpy as np
import pandas as pd


def make_data(n: int = 500, seed: int = 0) -> pd.DataFrame:
    """The standard iid-normal daily-return frame the suite sweeps over."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, n)}, index=pd.bdate_range("2018-01-01", periods=n))
