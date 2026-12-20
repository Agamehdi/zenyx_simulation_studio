"""The ten physics/numerics verification checks with explicit acceptance criteria."""
import pytest

import validation


@pytest.mark.parametrize("check", validation.ALL_CHECKS, ids=lambda f: f.__name__)
def test_validation_check(check):
    r = check()
    assert r.passed, f"{r.title}: {r.metric} (criterion: {r.criterion}) {r.detail}"
