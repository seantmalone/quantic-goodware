"""The deliverable documents agree with reports/*.json, models/production.json and the code.

Placeholders for results that do not exist yet (``{{LIVE_URL}}``, ``PENDING:``) are allowed
here; ``scripts/check_docs.py --final`` fails on them before submission.
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import check_docs  # noqa: E402


def test_documents_match_reports_and_code():
    errors, _pending = check_docs.run(final=False)
    assert errors == []


def test_final_mode_counts_placeholders_as_errors():
    errors, pending = check_docs.run(final=True)
    assert set(pending) <= set(errors)


def test_unknown_number_is_flagged():
    allowed = {4: {"0.1234"}, 5: {"0.99742"}, 6: set()}
    text = "AUC 0.99742, accuracy 0.12345, ratio 0.1234"
    assert check_docs.numeric_errors("x.md", text, allowed) == [
        "x.md: 0.12345 is not a value in reports/*.json or models/production.json"
    ]


def test_heading_slugs_follow_github():
    assert check_docs.slug("6.5 Commit order (evidence first)") == "65-commit-order-evidence-first"
    assert check_docs.slug("12. Testing and CI/CD") == "12-testing-and-cicd"
    assert check_docs.slug("`get_result` filters") == "get_result-filters"
