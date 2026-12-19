"""Deliberately failing test: shows that a red test job blocks the deploy job. Reverted next."""


def test_deliberate_failure_blocks_deploy():
    assert False, "deliberate failure to demonstrate the CI deploy gate"
