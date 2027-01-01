import numpy as np


def momentum(data, lookback, hold):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(1)
    return (sig * r).iloc[lookback + 1:].rolling(hold).mean().dropna()


def momentum_commented(data, lookback, hold):
    """A docstring."""
    r = data["ret"]  # comment
    sig = np.sign(r.rolling(lookback).sum()).shift(1)

    return (sig * r).iloc[lookback + 1:].rolling(hold).mean().dropna()


def momentum_edited(data, lookback, hold):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(2)
    return (sig * r).iloc[lookback + 2:].rolling(hold).mean().dropna()


def flaky(data, a):
    if a == 3:
        raise RuntimeError("boom")
    return data["ret"] * (1 + a / 100)


def hang_on_3(data, a):
    import time
    if a == 3:
        time.sleep(3600)
    return data["ret"] * (1 + a / 100)
