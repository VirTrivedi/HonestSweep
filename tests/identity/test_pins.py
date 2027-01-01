"""Pinned-digest tests for hash scheme v1: fixed corpora, exact expected digests (see pins.py)."""
import pytest

from honestsweep.identity import HASH_SCHEME, code_id, data_id
from tests.identity import corpus
from tests.identity.data_cases import data_cases
from tests.identity.pins import CODE_PINS, DATA_PINS

_FNS = corpus._corpus()
_GATED, _UNSUPPORTED = corpus._gated()
_FNS.update(_GATED)


def test_scheme_constant():
    assert HASH_SCHEME == 1


def test_corpus_size():
    # 68 functions parse on every supported Python; 6 more need 3.11 (except*) / 3.12 (PEP 695, 701),
    # 2 need 3.14. Together 74 on 3.13 and 76 on 3.14 (the original 65-function corpus plus cases for
    # scopes, nested functions, wrapper layers, project classes and global arrays).
    assert len(corpus._corpus()) == 68
    assert len(_GATED) + len(_UNSUPPORTED) == 8


@pytest.mark.parametrize("name", sorted(_FNS))
def test_code_id_pinned(name):
    if name not in CODE_PINS:
        pytest.skip("only exists on a newer Python than the one that produced the pins")
    assert code_id(_FNS[name]) == CODE_PINS[name]


def test_every_pin_is_checked_or_unsupported():
    missing = set(CODE_PINS) - set(_FNS)
    assert missing <= {"pep695_bound", "pep695_generic_fn", "pep701_backslash",
                       "pep701_multiline_expr", "pep701_nested_quotes"}, missing


def test_newest_syntax_hashes_where_supported():
    for name in ("pep758_except_noparens", "pep750_tstring"):
        if name in _GATED:
            assert code_id(_GATED[name]).startswith("v1-")


def test_corpus_digests_are_distinct_except_cosmetic_twins():
    twins = [("plain_sma", "plain_docstring")]            # a docstring and comments do not count
    for a, b in twins:
        assert CODE_PINS[a] == CODE_PINS[b], (a, b)
    assert len(set(CODE_PINS.values())) == len(CODE_PINS) - len(twins)
    # nested functions keep their names and decorators: these pairs must differ
    assert CODE_PINS["decorated_inner"] != CODE_PINS["decorated_with_args"]
    assert CODE_PINS["nested_swap_a"] != CODE_PINS["nested_swap_b"]
    # every wrapper layer counts: a wraps() decorator's own code and closure are in the id
    assert len({CODE_PINS[n] for n in ("decorated_top", "decorated_stacked", "wrapped_cost_1", "wrapped_cost_50")}) == 4


@pytest.mark.parametrize("name", sorted(data_cases()))
def test_data_id_pinned(name):
    assert data_id(data_cases()[name]) == DATA_PINS[name]
