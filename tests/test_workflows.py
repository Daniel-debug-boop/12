"""Supply-chain properties of the workflows themselves.

These are cheap assertions on the YAML, so a future edit that reintroduces a
mutable action tag or publishes from a pull request fails in CI instead of
after the fact.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / ".github" / "workflows"
PINNED = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$")


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _uses(workflow: dict) -> list[str]:
    found: list[str] = []
    for job in workflow.get("jobs", {}).values():
        for step in job.get("steps", []) or []:
            if isinstance(step, dict) and "uses" in step:
                found.append(str(step["uses"]))
    return found


@pytest.mark.parametrize("path", sorted(p.name for p in WORKFLOWS.glob("*.yml")))
def test_every_action_is_pinned_to_a_commit_sha(path: str):
    for use in _uses(_workflow(path)):
        assert PINNED.match(use), f"{path}: {use} is a mutable tag, pin the commit SHA"


def test_dependabot_keeps_the_pins_moving():
    data = yaml.safe_load((REPO / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    ecosystems = {update["package-ecosystem"] for update in data["updates"]}
    assert "github-actions" in ecosystems


def test_release_attests_provenance_with_the_oidc_identity():
    release = _workflow("release.yml")
    build = release["jobs"]["build"]
    assert "attest-build-provenance" in " ".join(_uses(release))
    assert build["permissions"]["id-token"] == "write"
    assert build["permissions"]["attestations"] == "write"


def test_the_container_is_published_only_from_the_default_branch():
    ci = _workflow("ci.yml")
    publish = ci["jobs"]["image"]
    assert "event_name == 'push'" in publish["if"]  # never a pull request
    assert "refs/heads/main" in publish["if"]
    assert publish["permissions"]["packages"] == "write"
    assert ci["jobs"]["image"]["needs"] == "docker"


def test_the_real_model_suite_never_runs_on_a_pull_request():
    workflow = _workflow("e2e.yml")
    # YAML 1.1 parses the bare key `on` as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"schedule", "workflow_dispatch"}


def test_macos_packaging_is_exercised():
    jobs = _workflow("ci.yml")["jobs"]
    assert any(job.get("runs-on") == "macos-latest" for job in jobs.values())


def test_issue_templates_are_valid_and_private_security_reporting_is_linked():
    templates = REPO / ".github" / "ISSUE_TEMPLATE"
    for name in ("bug_report.yml", "feature_request.yml", "config.yml"):
        data = yaml.safe_load((templates / name).read_text(encoding="utf-8"))
        assert isinstance(data, dict), name
    config = yaml.safe_load((templates / "config.yml").read_text(encoding="utf-8"))
    links = " ".join(link["url"] for link in config["contact_links"])
    assert "SECURITY.md" in links
