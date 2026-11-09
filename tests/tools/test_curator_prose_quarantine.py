"""The curator may reorganise the shelf; it may not write on the pages (2026-11-09).

Five directions, because the failure this replaces had two halves and only one of them was loud:
the external fence refused 216/216 shared-root writes (correct, but the proposals were LOST) while
562 lines landed silently in a profile skill tree (the tree a wife reasons with). So the tests assert
both that prose does not land AND that the proposal survives as an artefact.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools import skill_manager_guards as guards


@pytest.fixture()
def skill(tmp_path, monkeypatch):
    """A profile-local skill with a SKILL.md, and the guards pointed at it."""
    root = tmp_path / "skills"
    sdir = root / "demo-skill"
    sdir.mkdir(parents=True)
    (sdir / "SKILL.md").write_text("---\nname: demo-skill\n---\n\nOriginal body.\n", encoding="utf-8")

    monkeypatch.setattr(guards, "_is_background_review", lambda: True)
    monkeypatch.setattr(guards, "_containing_skills_root", lambda _p: root)

    from tools import skill_manager_tool as smt
    monkeypatch.setattr(smt, "_find_skill", lambda _n: {"path": str(sdir)})

    import agent.skill_utils as su
    monkeypatch.setattr(su, "is_external_skill_path", lambda _p: False, raising=False)

    # Read-before-write is the senior rule: a review fork that has not loaded the target is refused
    # by THAT guard, not quarantined by this one. Every quarantine test therefore starts read-satisfied.
    guards.mark_background_review_skill_read(sdir / "SKILL.md")
    return sdir, root


def _drafts(root: Path) -> Path:
    return root / ".curator_drafts" / "demo-skill"


def test_patch_is_quarantined_and_the_file_is_untouched(skill):
    sdir, root = skill
    before = (sdir / "SKILL.md").read_text(encoding="utf-8")
    res = guards._background_review_preflight(
        "patch", "demo-skill",
        {"old_string": "Original body.", "new_string": "Rewritten by the curator."})

    assert res is not None and res["success"] is False
    assert (sdir / "SKILL.md").read_text(encoding="utf-8") == before, "prose landed on a page"
    draft = _drafts(root) / "SKILL.md"
    assert draft.exists(), "proposal was lost instead of quarantined"
    assert "Rewritten by the curator." in draft.read_text(encoding="utf-8")
    assert res.get("_quarantined") == str(draft)
    log = root / ".curator_drafts" / "PROPOSALS.log"
    assert "quarantined" in log.read_text(encoding="utf-8")


def test_write_file_draft_carries_the_whole_proposed_body(skill):
    sdir, root = skill
    res = guards._background_review_preflight(
        "write_file", "demo-skill", {"file_content": "completely new body\n"})
    assert res and res["success"] is False
    assert (sdir / "SKILL.md").read_text(encoding="utf-8").startswith("---")
    assert (_drafts(root) / "SKILL.md").read_text(encoding="utf-8") == "completely new body\n"


def test_a_stale_patch_does_not_invent_a_draft(skill):
    """old_string that no longer exists = the fork patched a copy it had not re-read."""
    _sdir, root = skill
    res = guards._background_review_preflight(
        "patch", "demo-skill", {"old_string": "text that is not there", "new_string": "x"})
    assert res and res["success"] is False and res.get("_quarantined") is None
    assert not (_drafts(root) / "SKILL.md").exists()
    assert "quarantine-failed" in (root / ".curator_drafts" / "PROPOSALS.log").read_text(encoding="utf-8")


def test_an_unread_target_is_left_to_the_senior_guard(skill, monkeypatch):
    """Quarantine must not preempt read-before-write: 'drafted' after an unread edit is a lie."""
    _sdir, _root = skill
    monkeypatch.setattr(guards, "_background_review_has_read", lambda _p: False)
    assert guards._background_review_preflight(
        "patch", "demo-skill", {"old_string": "a", "new_string": "b"}) is None


def test_a_wifes_own_pen_is_untouched(skill, monkeypatch):
    """Foreground is not federated away: the guard must be invisible to an attended write."""
    monkeypatch.setattr(guards, "_is_background_review", lambda: False)
    assert guards._background_review_preflight(
        "patch", "demo-skill", {"old_string": "a", "new_string": "b"}) is None


def test_external_root_still_takes_the_old_refusal(skill, monkeypatch):
    import agent.skill_utils as su
    monkeypatch.setattr(su, "is_external_skill_path", lambda _p: True, raising=False)
    res = guards._background_review_preflight(
        "patch", "demo-skill", {"old_string": "Original body.", "new_string": "x"})
    assert res and res["success"] is False
    assert "skills.external_dirs" in res["error"], "external path must keep its own refusal wording"
    assert res.get("_quarantined") is None
