"""Property-based tests for the _key normalization function."""

import re

from hypothesis import given
from hypothesis import strategies as st

from monaco_dict_utils.params_to_sim import _key


@given(st.text())
def test_key_is_idempotent(s):
    assert _key(_key(s)) == _key(s)


@given(st.text())
def test_key_output_charset(s):
    assert re.fullmatch(r"[a-z0-9_]*", _key(s)) is not None


@given(st.text())
def test_key_never_has_leading_or_trailing_whitespace(s):
    assert _key(s) == _key(s).strip()


@given(st.from_regex(r"[a-z0-9_]+", fullmatch=True))
def test_already_normalized_keys_unchanged(s):
    assert _key(s) == s
