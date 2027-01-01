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
    # 59 functions parse on every supported Python; 6 more need 3.11 (except*) / 3.12 (PEP 695, 701),
    # 2 need 3.14. Together 65 on 3.13 and 66 on 3.14.
    assert len(corpus._corpus()) == 59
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
    twins = [("plain_sma", "plain_docstring"),            # a docstring and comments do not count
             ("decorated_top", "decorated_stacked"),      # decorators do not count
             ("decorated_inner", "decorated_with_args")]
    for a, b in twins:
        assert CODE_PINS[a] == CODE_PINS[b], (a, b)
    assert len(set(CODE_PINS.values())) == len(CODE_PINS) - len(twins)


@pytest.mark.parametrize("name", sorted(data_cases()))
def test_data_id_pinned(name):
    assert data_id(data_cases()[name]) == DATA_PINS[name]
