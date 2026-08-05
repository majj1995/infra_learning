from pathlib import Path

from tools.check_docs import validate_repository


def test_missing_required_figure_is_reported(tmp_path: Path):
    (tmp_path / "chapter.md").write_text("# Title\n\n## Input\n", encoding="utf-8")
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference/chapter-manifest.json").write_text(
        '[{"path":"chapter.md","required_headings":["Input"],'
        '"min_mermaid":1,"required_links":[],"status":"Syntax/Logic Checked"}]',
        encoding="utf-8",
    )
    assert validate_repository(tmp_path) == [
        "chapter.md: expected at least 1 Mermaid figure, found 0"
    ]


def test_missing_chapter_is_reported(tmp_path: Path):
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference/chapter-manifest.json").write_text(
        '[{"path":"chapter.md","required_headings":[],"min_mermaid":1,'
        '"required_links":[],"status":"Syntax/Logic Checked"}]',
        encoding="utf-8",
    )

    assert validate_repository(tmp_path) == ["chapter.md: file is missing"]


def test_missing_heading_and_link_are_reported(tmp_path: Path):
    (tmp_path / "chapter.md").write_text(
        "# Title\n\n```mermaid\nflowchart LR\n    A --> B\n```\n",
        encoding="utf-8",
    )
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference/chapter-manifest.json").write_text(
        '[{"path":"chapter.md","required_headings":["Input"],"min_mermaid":1,'
        '"required_links":["reference/source-registry.md"],'
        '"status":"Syntax/Logic Checked"}]',
        encoding="utf-8",
    )

    assert validate_repository(tmp_path) == [
        "chapter.md: missing heading 'Input'",
        "chapter.md: missing required link 'reference/source-registry.md'",
    ]
