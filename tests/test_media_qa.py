"""Automated QA checks verifying tracked README visual assets stay valid and crisp."""

from __future__ import annotations

from scripts.qa_media import validate_media_directory


def test_readme_media_assets_meet_size_aspect_and_motion_budgets() -> None:
    reports, extra_errors = validate_media_directory()

    assert not extra_errors, f"Media registry/README errors: {extra_errors}"
    failures = [f"{rep.filename}: {err}" for rep in reports for err in rep.errors]
    assert not failures, "Media QA failures:\n" + "\n".join(failures)
