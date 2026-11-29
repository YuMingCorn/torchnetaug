"""Tests for comment, naming, and ASD-STE100 standards checks."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import check_standards


def test_comment_checker_rejects_prose_comment() -> None:
    """Reject a normal inline comment in Python source."""
    sample_code = "total_count = 1  # explain this\n"
    violations = check_standards.check_comments_in_source(sample_code, "sample.py")
    assert len(violations) == 1
    assert violations[0].rule == "NO_COMMENT"


def test_comment_checker_allows_directives_and_strings() -> None:
    """Allow tool directives, docstrings, and hash characters inside strings."""
    sample_code = (
        "#!/usr/bin/env python3\n"
        '"""Keep this module docstring."""\n'
        'color_hex = "#2a78d6"\n'
        "value = compute()  # noqa: F821\n"
        "branch = skip()  # pragma: no cover\n"
        "typed_item = cast_value()  # ty: ignore[invalid-argument-type]\n"
    )
    violations = check_standards.check_comments_in_source(sample_code, "sample.py")
    assert violations == []


def test_naming_checker_rejects_short_unclear_identifiers() -> None:
    """Reject one-letter and two-letter names outside the allowlist."""
    sample_code = "def fn(gm):\n    sz = gm\n    return sz\n"
    violations = check_standards.check_naming_in_source(sample_code, "sample.py")
    flagged_messages = [item.message for item in violations]
    assert len(violations) == 3
    assert any("'fn'" in message for message in flagged_messages)
    assert any("'gm'" in message for message in flagged_messages)
    assert any("'sz'" in message for message in flagged_messages)


def test_naming_checker_allows_domain_allowlist_and_clear_names() -> None:
    """Allow minimal math conventions and clear descriptive names."""
    sample_code = (
        "import torch.nn.functional as F\n"
        "def compute_loss(x, y):\n"
        "    for i in range(4):\n"
        "        for j in range(4):\n"
        "            _ = i + j\n"
        "    return F.mse_loss(x, y)\n"
    )
    violations = check_standards.check_naming_in_source(sample_code, "sample.py")
    assert violations == []


def test_ste_checker_rejects_long_sentence_and_passive_voice() -> None:
    """Reject procedural sentences over 20 words and passive voice."""
    sample_markdown = (
        "Run this very long procedural command with far too many extra words "
        "so that the sentence clearly exceeds the strict twenty word limit.\n"
        "The model is tested by the script.\n"
    )
    violations = check_standards.check_ste_in_markdown(sample_markdown, "guide.md")
    rules = {item.rule for item in violations}
    assert "STE_LENGTH" in rules
    assert "STE_PASSIVE" in rules


def test_ste_checker_accepts_compliant_english_and_skips_chinese() -> None:
    """Accept short active English sentences and ignore Chinese lines."""
    sample_markdown = (
        "Run the verification script before each commit.\n"
        "The checker scans Python tokens and syntax trees.\n"
        "這是繁體中文規則說明，不套用英文詞典檢查。\n"
    )
    violations = check_standards.check_ste_in_markdown(sample_markdown, "guide.md")
    assert violations == []


def test_new_standards_files_comply_with_all_rules() -> None:
    """Verify that CLAUDE.md and the new standards files have zero violations."""
    target_files = [
        ROOT_DIR / "CLAUDE.md",
        ROOT_DIR / "scripts" / "check_standards.py",
        ROOT_DIR / "tests" / "test_standards.py",
    ]
    violations = check_standards.check_files(target_files, ROOT_DIR, with_ruff=False)
    assert violations == [], "\n".join(item.format() for item in violations)
