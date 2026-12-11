"""Check the GitHub issue forms in .github/ISSUE_TEMPLATE."""

from pathlib import Path

import pytest
import yaml

TEMPLATE_DIR = Path(__file__).resolve().parents[1] / ".github" / "ISSUE_TEMPLATE"
FORMS = ["bug_report", "feature_request", "feedback", "docs_problem"]
ALLOWED_LABELS = {"bug", "enhancement", "question", "documentation"}
PRIVACY_LABEL = "I removed participant data, scan files, real subject IDs and private paths from this issue."


def _load(name):
    return yaml.safe_load((TEMPLATE_DIR / f"{name}.yml").read_text())


@pytest.mark.parametrize("name", FORMS)
def test_form_has_required_keys(name):
    form = _load(name)
    assert form["name"]
    assert form["description"]
    assert form["body"]


@pytest.mark.parametrize("name", FORMS)
def test_form_has_required_privacy_checkbox(name):
    form = _load(name)
    boxes = [b for b in form["body"] if b["type"] == "checkboxes"]
    options = [o for b in boxes for o in b["attributes"]["options"]]
    assert any(o["label"] == PRIVACY_LABEL and o.get("required") is True for o in options)


@pytest.mark.parametrize("name", FORMS)
def test_form_starts_with_privacy_notice(name):
    first = _load(name)["body"][0]
    assert first["type"] == "markdown"
    assert "participant data" in first["attributes"]["value"]


@pytest.mark.parametrize("name", FORMS)
def test_form_label_is_allowed(name):
    labels = _load(name)["labels"]
    assert labels
    assert set(labels) <= ALLOWED_LABELS


def test_config_allows_blank_issues():
    config = yaml.safe_load((TEMPLATE_DIR / "config.yml").read_text())
    assert config["blank_issues_enabled"] is True
    assert len(config["contact_links"]) == 2
