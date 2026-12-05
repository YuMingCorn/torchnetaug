"""Repository rules that replace prose instructions with executable checks."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import check_standards

TEXT_SUFFIXES = {".md", ".py", ".sh", ".toml", ".txt", ".yaml", ".yml"}
LEGACY_FOLDER_PATTERN = re.compile(r"(?<![\w/.-])netaug/")
LEGACY_FOLDER_EXEMPT = {"docs/reference/netaug_paper.md", "tests/test_repo_rules.py"}
DOC_STYLE_EXEMPT = {
    "CLAUDE.md",
    "docs/reference/glossary.md",
    "docs/reference/netaug_paper.md",
    "docs/reference/papers/README.md",
}
GLOSSARY_PATH = "docs/reference/glossary.md"
STANDARDS_BASELINE_PATH = ROOT_DIR / "tests" / "standards_baseline.json"
MAX_LIST_ITEMS = 5
KEY_POINTS_HEADING = re.compile(r"^##\s+(?:\d+\.\s+)?(?:重點|Key points|結論與適用邊界|Conclusion and scope)\s*$")
HEADING_PATTERN = re.compile(r"^#{1,6}\s", re.MULTILINE)
PYTHON_BLOCK_PATTERN = re.compile(r"^```python\s*$", re.MULTILINE)
CODE_FENCE_PATTERN = re.compile(r"^```.*?^```", re.DOTALL | re.MULTILINE)
INLINE_CODE_PATTERN = re.compile(r"`[^`\n]*`")
LIST_ITEM_PATTERN = re.compile(r"^ ?(?:[-*]|\d+\.)\s")
TEST_COUNT_PATTERNS = (
    re.compile(r"\d+\s*(?:個|項)[^\s，。、；]{0,8}測試"),
    re.compile(r"\b\d+\s+(?:[A-Za-z/-]+\s+){0,3}tests\b"),
)


def repository_text_files() -> list[str]:
    """Return tracked and untracked text files that git does not ignore."""
    listing = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted(
        name
        for name in listing.splitlines()
        if Path(name).suffix in TEXT_SUFFIXES and (ROOT_DIR / name).is_file()
    )


def read_text(name: str) -> str:
    """Return the UTF-8 text of a repository file."""
    return (ROOT_DIR / name).read_text(encoding="utf-8", errors="replace")


def markdown_docs() -> list[str]:
    """Return every Markdown file that the documentation style rules cover."""
    return [name for name in repository_text_files() if name.endswith(".md") and name not in DOC_STYLE_EXEMPT]


def prose_only(text: str) -> str:
    """Return Markdown text with fenced code blocks and inline code removed."""
    return INLINE_CODE_PATTERN.sub("", CODE_FENCE_PATTERN.sub("", text))


def find_legacy_folder_mentions(text: str) -> list[int]:
    """Return the line numbers that name the removed legacy folder."""
    return [
        line_number
        for line_number, line in enumerate(text.splitlines(), start=1)
        if LEGACY_FOLDER_PATTERN.search(line)
    ]


def long_lists(text: str) -> list[tuple[int, int]]:
    """Return the start line and item count of each list with too many items."""
    found: list[tuple[int, int]] = []
    item_count = 0
    start_line = 0
    inside_fence = False
    for line_number, line in enumerate([*text.splitlines(), "end"], start=1):
        if line.startswith("```"):
            inside_fence = not inside_fence
        if not inside_fence and LIST_ITEM_PATTERN.match(line):
            if item_count == 0:
                start_line = line_number
            item_count += 1
        elif inside_fence or not (line.startswith("  ") or not line.strip()):
            if item_count > MAX_LIST_ITEMS:
                found.append((start_line, item_count))
            item_count = 0
    return found


def glossary_avoid_terms() -> list[str]:
    """Return the synonyms that the glossary Avoid column forbids."""
    terms: list[str] = []
    for row in read_text(GLOSSARY_PATH).splitlines():
        if not row.startswith("|") or row.startswith("|---"):
            continue
        cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
        if len(cells) < 4 or "Avoid" in cells[3]:
            continue
        terms.extend(part.strip() for part in re.split(r" / |、|,", cells[3]) if part.strip())
    return terms


def avoid_term_pattern(term: str) -> re.Pattern[str]:
    """Return a matcher for one avoid term, with word edges for Latin text."""
    if re.search(r"[A-Za-z]", term[0]) and re.search(r"[A-Za-z]", term[-1]):
        return re.compile(rf"(?<![A-Za-z_]){re.escape(term)}(?![A-Za-z_])", re.IGNORECASE)
    return re.compile(re.escape(term))


def find_hard_coded_test_counts(text: str) -> list[str]:
    """Return phrases that state a fixed number of tests."""
    return [match.group(0) for pattern in TEST_COUNT_PATTERNS for match in pattern.finditer(text)]


def standards_violation_count(name: str) -> int:
    """Return the comment and naming violations in one Python file."""
    source = read_text(name)
    return len(check_standards.check_comments_in_source(source, name)) + len(
        check_standards.check_naming_in_source(source, name)
    )


def test_legacy_folder_matcher_flags_folder_and_ignores_package_paths() -> None:
    """Flag the bare legacy folder and accept paths inside the package."""
    assert find_legacy_folder_mentions("leaves the legacy `netaug/` folder") == [1]
    assert find_legacy_folder_mentions("netaug/\n") == [1]
    assert find_legacy_folder_mentions("see `src/torchnetaug/netaug.py`") == []
    assert find_legacy_folder_mentions("torchnetaug/ and tiny-netaug/") == []


def test_no_file_mentions_legacy_folder() -> None:
    """Keep every repository file free of references to the legacy folder."""
    offenders = []
    for name in repository_text_files():
        if name in LEGACY_FOLDER_EXEMPT:
            continue
        offenders.extend(f"{name}:{line_number}" for line_number in find_legacy_folder_mentions(read_text(name)))
    assert offenders == [], f"Remove references to the legacy folder: {offenders}"


def test_every_chinese_doc_has_a_matching_english_twin() -> None:
    """Pair each Chinese doc with an English twin that has the same structure."""
    problems = []
    for name in markdown_docs():
        if name.endswith(".en.md"):
            if not (ROOT_DIR / name.replace(".en.md", ".md")).is_file():
                problems.append(f"{name}: missing Chinese twin")
            continue
        twin = name[:-3] + ".en.md"
        if not (ROOT_DIR / twin).is_file():
            problems.append(f"{name}: missing {twin}")
            continue
        chinese_text, english_text = read_text(name), read_text(twin)
        if Path(twin).name not in "\n".join(chinese_text.splitlines()[:5]):
            problems.append(f"{name}: opening lines do not link to {Path(twin).name}")
        if Path(name).name not in "\n".join(english_text.splitlines()[:5]):
            problems.append(f"{twin}: opening lines do not link to {Path(name).name}")
        structure_counts = (
            ("headings", HEADING_PATTERN, CODE_FENCE_PATTERN.sub("", chinese_text), CODE_FENCE_PATTERN.sub("", english_text)),
            ("python blocks", PYTHON_BLOCK_PATTERN, chinese_text, english_text),
        )
        for label, pattern, chinese_scope, english_scope in structure_counts:
            chinese_count, english_count = len(pattern.findall(chinese_scope)), len(pattern.findall(english_scope))
            if chinese_count != english_count:
                problems.append(f"{name} has {chinese_count} {label}, {twin} has {english_count}")
    assert problems == [], "\n".join(problems)


def test_docs_avoid_glossary_synonyms() -> None:
    """Use the glossary term instead of any synonym in its Avoid column."""
    terms = glossary_avoid_terms()
    assert "tiny model" in terms
    offenders = []
    for name in markdown_docs():
        prose = prose_only(read_text(name))
        for term in terms:
            hits = len(avoid_term_pattern(term).findall(prose))
            if hits:
                offenders.append(f"{name}: '{term}' x{hits}")
    assert offenders == [], "Replace glossary synonyms: " + "; ".join(offenders)


def test_docs_open_with_at_most_five_key_points() -> None:
    """Start each doc with a key points section of at most five items."""
    problems = []
    for name in markdown_docs():
        lines = read_text(name).splitlines()
        heading_lines = [index for index, line in enumerate(lines) if line.startswith("## ")]
        if not heading_lines or not KEY_POINTS_HEADING.match(lines[heading_lines[0]]):
            problems.append(f"{name}: first section is not key points")
            continue
        section_end = heading_lines[1] if len(heading_lines) > 1 else len(lines)
        section = lines[heading_lines[0] + 1 : section_end]
        item_count = sum(1 for line in section if LIST_ITEM_PATTERN.match(line))
        if not 1 <= item_count <= MAX_LIST_ITEMS:
            problems.append(f"{name}: key points section has {item_count} items")
    assert problems == [], "\n".join(problems)


def test_list_checker_counts_items_across_continuations_and_blank_lines() -> None:
    """Count list items across continuation and blank lines, and stop at a paragraph."""
    six_items = "\n".join(f"- item {index}" for index in range(6))
    assert long_lists(six_items) == [(1, 6)]
    assert long_lists("\n\n".join(f"- item {index}" for index in range(6))) == [(1, 6)]
    assert long_lists("- one\n  more text\n- two\n\nA paragraph.\n\n- three\n- four\n- five\n- six") == []
    assert long_lists("```\n" + six_items + "\n```") == []


def test_docs_keep_lists_short() -> None:
    """Keep every list in the docs at five items or fewer."""
    offenders = [
        f"{name}:{start_line} has {item_count} items"
        for name in markdown_docs()
        for start_line, item_count in long_lists(read_text(name))
    ]
    assert offenders == [], "Split long lists: " + "; ".join(offenders)


def test_test_count_matcher() -> None:
    """Flag fixed test totals and ignore other counts."""
    assert find_hard_coded_test_counts("611 個正確性與文件測試") == ["611 個正確性與文件測試"]
    assert find_hard_coded_test_counts("runs 618 tests") == ["618 tests"]
    assert find_hard_coded_test_counts("3 個 seed，60 個隨機架構") == []


def test_docs_do_not_hard_code_test_counts() -> None:
    """Keep test totals out of docs, because they go stale when tests change."""
    offenders = [
        f"{name}: {phrase}" for name in markdown_docs() for phrase in find_hard_coded_test_counts(read_text(name))
    ]
    assert offenders == [], "Remove fixed test counts: " + "; ".join(offenders)


def test_docs_with_python_examples_are_executed() -> None:
    """List every doc that holds python examples in tests/test_docs.py."""
    spec = importlib.util.spec_from_file_location("doc_examples", ROOT_DIR / "tests" / "test_docs.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    missing = [
        name
        for name in repository_text_files()
        if name.endswith(".md") and PYTHON_BLOCK_PATTERN.search(read_text(name)) and name not in module.DOCS
    ]
    assert missing == [], f"Add these docs to DOCS in tests/test_docs.py: {missing}"


def test_python_files_add_no_new_standards_violations() -> None:
    """Hold each file at its recorded violation count, so the count can only go down."""
    baseline = json.loads(STANDARDS_BASELINE_PATH.read_text(encoding="utf-8"))
    regressions = []
    for name in repository_text_files():
        if not name.endswith(".py"):
            continue
        current = standards_violation_count(name)
        allowed = baseline.get(name, 0)
        if current > allowed:
            regressions.append(f"{name}: {current} violations, baseline {allowed}; fix the new violations")
        elif current < allowed:
            regressions.append(f"{name}: {current} violations, baseline {allowed}; lower the baseline")
    stale_entries = sorted(set(baseline) - set(repository_text_files()))
    assert stale_entries == [], f"Remove deleted files from {STANDARDS_BASELINE_PATH.name}: {stale_entries}"
    assert regressions == [], "Standards baseline mismatch: " + "; ".join(regressions)


def test_markdown_files_follow_english_style_rules() -> None:
    """Keep English Markdown sentences within the ASD-STE100 checks."""
    violations = [
        violation.format()
        for name in repository_text_files()
        if name.endswith(".md")
        for violation in check_standards.check_ste_in_markdown(read_text(name), name)
    ]
    assert violations == [], "\n".join(violations)


def test_every_public_name_is_documented() -> None:
    """Name every export of torchnetaug in the usage or design doc of each language."""
    import torchnetaug

    doc_sets = {
        "zh": ("docs/howto/usage.md", "docs/explanation/design.md"),
        "en": ("docs/howto/usage.en.md", "docs/explanation/design.en.md"),
    }
    missing = []
    for language, doc_names in doc_sets.items():
        combined = "\n".join(read_text(name) for name in doc_names)
        missing.extend(
            f"{language}: {public_name}"
            for public_name in torchnetaug.__all__
            if not re.search(rf"\b{re.escape(public_name)}\b", combined)
        )
    assert missing == [], f"Document these public names in docs/howto/usage(.en).md: {missing}"
