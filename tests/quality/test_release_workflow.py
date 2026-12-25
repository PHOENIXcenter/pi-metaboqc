"""Release workflow tests for publishing safeguards."""

from pathlib import Path


def test_ci_validation_cannot_publish_on_push_or_manual_dispatch():
    """Keep validation triggers separate from the release-only publish job."""
    root = Path(__file__).parents[2]
    workflow = (root / ".github/workflows/publish.yml").read_text(
        encoding="utf-8"
    )
    for trigger in ("  push:", "  pull_request:", "  workflow_dispatch:"):
        assert trigger in workflow
    publish_job = workflow.split("  build-and-publish:", 1)[1]
    assert (
        "if: github.event_name == 'release' "
        "&& github.event.action == 'published'"
    ) in publish_job
    assert "needs: [verify, slow-integration]" in publish_job
