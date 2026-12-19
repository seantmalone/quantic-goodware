"""Deliberately failing test: shows that a red test job blocks the deploy job. Reverted next."""

import pytest


def test_deliberate_failure_blocks_deploy():
    pytest.fail("deliberate failure to demonstrate the CI deploy gate")
