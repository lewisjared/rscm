import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"

# Pages whose Python fences run, with the number of fences each may skip.
PAGES = {
    "getting_started.md": 0,
    "magicc_runs.md": 1,
    "interop.md": 3,
    "fair_runs.md": 1,
}

# Pages with Python fences that do not run yet. Move a page to PAGES to cover it.
NOT_COVERED = {
    "key_concepts.md",
    "grids.md",
    "model_configuration.md",
    "external_modules.md",
    "tutorials.md",
    "developers/troubleshooting.md",
    "developers/documenting_components.md",
    "developers/index.md",
    "notebooks/component_rust.md",
    "modules/module_07b_rf_aggregation.md",
}

# History, not documentation of the current API.
EXCLUDED = ("plans/", "changelog.md")

SKIP = re.compile(r"<!--\s*docs-test:\s*skip\b")


def fences(path: Path) -> list[tuple[int, str, bool]]:
    """Return (first line number, source, skipped) for each Python fence in a page."""
    out = []
    lines = path.read_text().splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "```python":
            skipped = i > 0 and bool(SKIP.search(lines[i - 1]))
            start = i + 1
            i = start
            while lines[i].strip() != "```":
                i += 1
            out.append((start + 1, "\n".join(lines[start:i]), skipped))
        i += 1
    return out


@pytest.mark.parametrize("page", sorted(PAGES))
def test_page_snippets_run(page, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    namespace: dict[str, object] = {"__name__": "__docs__"}
    skipped = 0
    for line, source, skip in fences(DOCS / page):
        if skip:
            skipped += 1
            continue
        # Blank lines keep traceback line numbers equal to the page's line numbers.
        code = compile("\n" * (line - 1) + source, f"docs/{page}", "exec")
        exec(code, namespace)  # noqa: S102
    expected = PAGES[page]
    assert skipped == expected, (
        f"docs/{page} skips {skipped} fences, expected {expected}"
    )


def test_every_page_with_snippets_is_listed():
    found = {
        path.relative_to(DOCS).as_posix()
        for path in DOCS.rglob("*.md")
        if fences(path) and not path.relative_to(DOCS).as_posix().startswith(EXCLUDED)
    }
    assert found == set(PAGES) | NOT_COVERED
