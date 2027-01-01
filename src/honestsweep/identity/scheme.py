"""The hash scheme version and the prefix every identity string carries.

Identity strings (``code_hash``, ``data_hash``, ``cache_key``) start with ``v1-``. Two ids from
different schemes never compare equal, so a future scheme 2 cannot silently merge or split
trial histories. **Changing any algorithm in this package without bumping HASH_SCHEME is a bug**:
the pinned-digest tests in tests/identity fail when a digest moves.

Scheme 1 is made of three algorithms, named in the docs:

- ``p1``: canonical JSON for params (identity/params.py)
- ``c1``: normalized-AST walk plus captured values for strategy code (identity/code.py)
- ``d1``: canonical column-wise bytes for data (identity/data.py)

Changelog: 1 = first scheme (honestsweep 0.3.0).
"""
from __future__ import annotations

HASH_SCHEME = 1
PREFIX = f"v{HASH_SCHEME}-"
# ids are ``PREFIX`` + hex; cache_key is also a file name, so it stays [A-Za-z0-9_-]
CODE_ID_HEX = 32   # 128 bits
DATA_ID_HEX = 32


def tag(hexdigest: str, length: int) -> str:
    return PREFIX + hexdigest[:length]
