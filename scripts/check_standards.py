"""Check code comments, identifier names, and ASD-STE100 English rules."""

from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

ALLOWED_SHORT_NAMES: frozenset[str] = frozenset({"x", "y", "i", "j", "F", "_"})
ALLOWED_DIRECTIVE_PREFIXES: tuple[str, ...] = (
    "# noqa",
    "# pragma: no cover",
    "# type: ignore",
    "# ty: ignore",
    "# pyright: ignore",
    "# doc: skip",
)
PROCEDURAL_MAX_WORDS = 20
DESCRIPTIVE_MAX_WORDS = 25
PASSIVE_VOICE_PATTERN = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+[a-z]+(?:ed|en)\b",
    re.IGNORECASE,
)
IMPERATIVE_STARTERS: frozenset[str] = frozenset(
    {
        "add",
        "apply",
        "build",
        "call",
        "check",
        "create",
        "delete",
        "do",
        "enable",
        "fix",
        "give",
        "keep",
        "limit",
        "list",
        "make",
        "move",
        "open",
        "pass",
        "put",
        "read",
        "remove",
        "rename",
        "replace",
        "return",
        "run",
        "select",
        "set",
        "start",
        "stop",
        "test",
        "update",
        "use",
        "verify",
        "write",
    }
)
INLINE_CODE_PATTERN = re.compile(r"`[^`]*`")
MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\([^)]+\)")
WORD_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")


@dataclass(frozen=True)
class Violation:
    """Single rule violation with file location and message."""

    path: str
    line: int
    rule: str
    message: str

    def format(self) -> str:
        """Return a readable single-line violation report."""
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


def is_allowed_directive(comment_text: str, line_number: int) -> bool:
    """Return True when the comment is an allowed tool directive or shebang."""
    stripped = comment_text.strip()
    if line_number == 1 and stripped.startswith("#!"):
        return True
    lowered = stripped.lower()
    return any(lowered.startswith(prefix) for prefix in ALLOWED_DIRECTIVE_PREFIXES)


def check_comments_in_source(source_text: str, path_label: str) -> list[Violation]:
    """Find forbidden Python comments using the standard tokenize scanner."""
    violations: list[Violation] = []
    token_stream = tokenize.generate_tokens(io.StringIO(source_text).readline)
    for token_info in token_stream:
        if token_info.type != tokenize.COMMENT:
            continue
        line_number = token_info.start[0]
        if not is_allowed_directive(token_info.string, line_number):
            violations.append(
                Violation(
                    path=path_label,
                    line=line_number,
                    rule="NO_COMMENT",
                    message=f"Remove forbidden comment: {token_info.string.strip()}",
                )
            )
    return violations


def is_allowed_identifier(identifier_name: str) -> bool:
    """Return True when the identifier satisfies the minimum descriptive length rule."""
    if identifier_name in ALLOWED_SHORT_NAMES:
        return True
    if identifier_name.startswith("__") and identifier_name.endswith("__"):
        return True
    core_name = identifier_name.strip("_")
    return len(core_name) >= 3


def iter_target_names(target_node: ast.AST) -> list[tuple[str, int]]:
    """Collect bound variable names and line numbers from an assignment target."""
    if isinstance(target_node, ast.Name):
        return [(target_node.id, target_node.lineno)]
    if isinstance(target_node, (ast.Tuple, ast.List)):
        collected: list[tuple[str, int]] = []
        for element in target_node.elts:
            collected.extend(iter_target_names(element))
        return collected
    if isinstance(target_node, ast.Starred):
        return iter_target_names(target_node.value)
    return []


def check_naming_in_source(source_text: str, path_label: str) -> list[Violation]:
    """Find cryptic one-letter or two-letter identifiers outside the allowlist."""
    syntax_tree = ast.parse(source_text, filename=path_label)
    violations: list[Violation] = []

    def record_if_unclear(identifier_name: str, line_number: int, kind: str) -> None:
        if not is_allowed_identifier(identifier_name):
            violations.append(
                Violation(
                    path=path_label,
                    line=line_number,
                    rule="CLEAR_NAME",
                    message=f"Rename unclear {kind} '{identifier_name}' to show its purpose.",
                )
            )

    for node in ast.walk(syntax_tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            record_if_unclear(node.name, node.lineno, "function")
            all_args = (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            )
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            for argument in all_args:
                record_if_unclear(argument.arg, argument.lineno, "parameter")
        elif isinstance(node, ast.ClassDef):
            record_if_unclear(node.name, node.lineno, "class")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for name, line_number in iter_target_names(target):
                    record_if_unclear(name, line_number, "variable")
        elif isinstance(node, ast.AnnAssign):
            for name, line_number in iter_target_names(node.target):
                record_if_unclear(name, line_number, "variable")
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            for name, line_number in iter_target_names(node.target):
                record_if_unclear(name, line_number, "loop variable")
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    for name, line_number in iter_target_names(item.optional_vars):
                        record_if_unclear(name, line_number, "context variable")
        elif isinstance(node, ast.ExceptHandler) and node.name is not None:
            record_if_unclear(node.name, node.lineno, "exception variable")
    return sorted(violations, key=lambda item: (item.line, item.message))


def strip_markdown_markup(raw_line: str) -> str:
    """Remove inline code, links, and list prefixes from a Markdown line."""
    cleaned = MARKDOWN_LINK_PATTERN.sub(r"\1", raw_line)
    cleaned = INLINE_CODE_PATTERN.sub("CODE", cleaned)
    cleaned = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    return cleaned.strip()


def split_english_sentences(paragraph_text: str) -> list[str]:
    """Split a cleaned English paragraph into candidate sentences."""
    parts = re.split(r"(?<=[.!?])\s+", paragraph_text.strip())
    return [part.strip() for part in parts if part.strip()]


def is_procedural_sentence(words: list[str]) -> bool:
    """Return True when the sentence starts with an imperative verb."""
    if not words:
        return False
    return words[0].lower() in IMPERATIVE_STARTERS


def check_ste_in_markdown(markdown_text: str, path_label: str) -> list[Violation]:
    """Check English prose in Markdown against core ASD-STE100 rules."""
    violations: list[Violation] = []
    in_code_fence = False
    for line_number, raw_line in enumerate(markdown_text.splitlines(), start=1):
        stripped_line = raw_line.strip()
        if stripped_line.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence or not stripped_line:
            continue
        if stripped_line.startswith(("#", "|", ">")):
            continue
        if CJK_PATTERN.search(stripped_line):
            continue
        cleaned_line = strip_markdown_markup(stripped_line)
        for sentence in split_english_sentences(cleaned_line):
            words = WORD_PATTERN.findall(sentence)
            if not words:
                continue
            procedural = is_procedural_sentence(words)
            max_words = PROCEDURAL_MAX_WORDS if procedural else DESCRIPTIVE_MAX_WORDS
            if len(words) > max_words:
                kind_label = "procedural" if procedural else "descriptive"
                violations.append(
                    Violation(
                        path=path_label,
                        line=line_number,
                        rule="STE_LENGTH",
                        message=(
                            f"Shorten {kind_label} sentence from {len(words)} words "
                            f"to at most {max_words} words."
                        ),
                    )
                )
            passive_match = PASSIVE_VOICE_PATTERN.search(sentence)
            if passive_match is not None:
                violations.append(
                    Violation(
                        path=path_label,
                        line=line_number,
                        rule="STE_PASSIVE",
                        message=f"Replace passive voice '{passive_match.group(0)}' with active voice.",
                    )
                )
    return violations


def list_changed_files(repo_root: Path) -> list[Path]:
    """Return modified and untracked Python and Markdown files from git."""
    changed_cmd = ["git", "diff", "--name-only", "--diff-filter=ACMRT", "HEAD"]
    untracked_cmd = ["git", "ls-files", "--others", "--exclude-standard"]
    changed_out = subprocess.run(
        changed_cmd, cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout
    untracked_out = subprocess.run(
        untracked_cmd, cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout
    relative_names = sorted(
        {
            line.strip()
            for line in (changed_out.splitlines() + untracked_out.splitlines())
            if line.strip()
        }
    )
    paths: list[Path] = []
    for relative_name in relative_names:
        candidate = repo_root / relative_name
        if candidate.is_file() and candidate.suffix in {".py", ".md"}:
            paths.append(candidate)
    return paths


def run_ruff_naming(python_files: list[Path], repo_root: Path) -> list[Violation]:
    """Run Ruff pep8-naming checks on the given Python files."""
    if not python_files:
        return []
    relative_args = [str(file_path.relative_to(repo_root)) for file_path in python_files]
    result = subprocess.run(
        [
            "uvx",
            "ruff",
            "check",
            "--select",
            "N",
            "--ignore",
            "N812",
            "--output-format",
            "concise",
            *relative_args,
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        return []
    violations: list[Violation] = []
    for output_line in result.stdout.splitlines():
        if ": " in output_line and "N8" in output_line:
            violations.append(
                Violation(
                    path="ruff",
                    line=0,
                    rule="RUFF_NAMING",
                    message=output_line.strip(),
                )
            )
    if not violations:
        error_detail = (result.stderr or result.stdout).strip()
        violations.append(
            Violation(path="ruff", line=0, rule="RUFF_NAMING", message=error_detail)
        )
    return violations


def check_files(paths: list[Path], repo_root: Path, with_ruff: bool) -> list[Violation]:
    """Run all applicable standards checks on the provided files."""
    violations: list[Violation] = []
    python_files: list[Path] = []
    for file_path in paths:
        relative_label = (
            str(file_path.relative_to(repo_root))
            if file_path.is_relative_to(repo_root)
            else str(file_path)
        )
        text = file_path.read_text(encoding="utf-8")
        if file_path.suffix == ".py":
            python_files.append(file_path)
            violations.extend(check_comments_in_source(text, relative_label))
            violations.extend(check_naming_in_source(text, relative_label))
        elif file_path.suffix == ".md":
            violations.extend(check_ste_in_markdown(text, relative_label))
    if with_ruff:
        violations.extend(run_ruff_naming(python_files, repo_root))
    return violations


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run checks, and return 0 when all checks pass."""
    parser = argparse.ArgumentParser(
        description="Check comments, naming, and ASD-STE100 rules."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="File paths to check.",
    )
    parser.add_argument(
        "--changed",
        action="store_true",
        help="Check modified and untracked Python and Markdown files in git.",
    )
    parser.add_argument(
        "--with-ruff",
        action="store_true",
        help="Also run uvx ruff check --select N on Python files.",
    )
    parsed_args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]

    target_paths: list[Path] = []
    if parsed_args.changed:
        target_paths.extend(list_changed_files(repo_root))
    for file_arg in parsed_args.files:
        resolved = Path(file_arg)
        if not resolved.is_absolute():
            resolved = (Path.cwd() / resolved).resolve()
        target_paths.append(resolved)

    unique_paths = list(dict.fromkeys(target_paths))
    if not unique_paths:
        print("No target files found.")
        return 0

    violations = check_files(unique_paths, repo_root, with_ruff=parsed_args.with_ruff)
    for violation in violations:
        print(violation.format())
    if violations:
        print(f"Found {len(violations)} violation(s).")
        return 1
    print(f"Checked {len(unique_paths)} file(s): 0 violations.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
