"""The deliverable documents agree with reports/*.json, models/production.json and the code.

Placeholders (``{{LIVE_URL}}``, ``PENDING:``) are allowed by ``check_docs.run(final=False)``;
``--final`` fails on all of them except the demo video link (``ALLOWED_PENDING``).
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
    allowed = tuple(check_docs.ALLOWED_PENDING)
    assert {p for p in pending if not p.endswith(allowed)} <= set(errors)


def test_only_the_video_link_may_stay_pending_in_final_mode():
    errors, pending = check_docs.run(final=True)
    assert errors == []
    assert all(p.endswith(tuple(check_docs.ALLOWED_PENDING)) for p in pending)


def test_unknown_number_is_flagged():
    allowed = {4: {"0.1234"}, 5: {"0.99742"}, 6: set()}
    text = "AUC 0.99742, accuracy 0.12345, ratio 0.1234"
    assert check_docs.numeric_errors("x.md", text, allowed) == [
        "x.md: 0.12345 is not a value in reports/*.json or models/production.json"
    ]


TOKEN = "?access=" + "a" * 20
OTHER = "?access=" + "b" * 20


def _docs(**overrides: str) -> dict[str, str]:
    texts = {"README.md": f"[live]({TOKEN})", "deployed.md": f"[live]({TOKEN})", "x.md": ""}
    texts.update({k.replace("_", "."): v for k, v in overrides.items()})
    return texts


def test_token_link_allowed_in_readme_and_deployed_when_identical():
    assert check_docs.token_link_errors(_docs()) == []


def test_token_link_elsewhere_is_flagged():
    errors = check_docs.token_link_errors(_docs(x_md=f"see {TOKEN}"))
    assert errors == ["x.md: contains a tokenized live link; keep it in README.md and deployed.md"]


def test_token_links_must_be_identical():
    errors = check_docs.token_link_errors(_docs(deployed_md=f"[live]({OTHER})"))
    assert len(errors) == 1 and "differ" in errors[0]


def test_token_link_missing_from_readme_is_flagged():
    errors = check_docs.token_link_errors(_docs(README_md="no link"))
    assert errors == ["README.md: the tokenized live link is missing"]


def test_placeholder_token_is_not_a_link():
    assert check_docs.token_link_errors(_docs(x_md="/?access=<token> or ?access=$TOKEN")) == []


def test_heading_slugs_follow_github():
    assert check_docs.slug("6.5 Commit order (evidence first)") == "65-commit-order-evidence-first"
    assert check_docs.slug("12. Testing and CI/CD") == "12-testing-and-cicd"
    assert check_docs.slug("`get_result` filters") == "get_result-filters"
