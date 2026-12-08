import importlib
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"

# Spans that name something deliberately absent, each with its reason.
ALLOWED = {
    # Build output, named `.pyd` on Windows.
    "python/rscm/_lib.abi3.so",
}

# History, not documentation of the current API.
EXCLUDED = ("plans/", "changelog.md")
PATH_PREFIXES = ("tests/", "python/", "crates/", "scripts/", "docs/", "changelog/")
PYTHON_NAME = re.compile(r"rscm(\.[A-Za-z_][A-Za-z0-9_]*)+")
SPAN = re.compile(r"`([^`\n]+)`")
PATH_SUFFIX = re.compile(r"(::[\w\[\]\-.]+|:\d+(-\d+)?)$")


def pages() -> list[Path]:
    docs = [
        p
        for p in DOCS.rglob("*.md")
        if not p.relative_to(DOCS).as_posix().startswith(EXCLUDED)
    ]
    return [ROOT / "README.md", *sorted(docs)]


def spans(path: Path):
    """Yield (line number, span) for inline code outside fenced blocks."""
    fence = False
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
            continue
        if not fence:
            for match in SPAN.finditer(line):
                yield number, match.group(1)


def resolves(name: str) -> bool:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:end]))
        except ImportError:
            continue
        for part in parts[end:]:
            if not hasattr(obj, part):
                return False
            obj = getattr(obj, part)
        return True
    return False


def test_python_names_resolve():
    broken = [
        (path.relative_to(ROOT).as_posix(), line, span)
        for path in pages()
        for line, span in spans(path)
        if PYTHON_NAME.fullmatch(span) and span not in ALLOWED and not resolves(span)
    ]
    assert not broken, broken


def test_repository_paths_exist():
    broken = []
    for path in pages():
        for line, span in spans(path):
            if not span.startswith(PATH_PREFIXES) or span in ALLOWED:
                continue
            if any(char in span for char in "*<{ "):
                continue
            target = PATH_SUFFIX.sub("", span)
            if not (ROOT / target).exists():
                broken.append((path.relative_to(ROOT).as_posix(), line, span))
    assert not broken, broken
