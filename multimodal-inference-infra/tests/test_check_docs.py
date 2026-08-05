import json
from pathlib import Path

from tools.check_docs import main, validate_repository


def write_manifest(tmp_path: Path, entries: list[dict[str, object]]) -> None:
    (tmp_path / "reference").mkdir(exist_ok=True)
    (tmp_path / "reference/chapter-manifest.json").write_text(
        json.dumps(entries), encoding="utf-8"
    )


def entry(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "path": "chapter.md",
        "required_headings": [],
        "min_mermaid": 1,
        "required_links": [],
        "required_diagram_types": ["flowchart"],
        "status": "Syntax/Logic Checked",
    }
    result.update(overrides)
    return result


def test_missing_required_figure_is_reported(tmp_path: Path):
    (tmp_path / "chapter.md").write_text("# Title\n\n## Input\n", encoding="utf-8")
    write_manifest(tmp_path, [entry(required_headings=["Input"])])

    assert validate_repository(tmp_path) == [
        "chapter.md: expected at least 1 Mermaid figure, found 0",
        "chapter.md: expected a Mermaid diagram of one of types flowchart",
    ]


def test_missing_chapter_is_reported(tmp_path: Path):
    write_manifest(tmp_path, [entry()])

    assert validate_repository(tmp_path) == ["chapter.md: file is missing"]


def test_missing_heading_and_link_are_reported(tmp_path: Path):
    (tmp_path / "chapter.md").write_text(
        "# Title\n\n```mermaid\nflowchart LR\n    A --> B\n```\n",
        encoding="utf-8",
    )
    write_manifest(
        tmp_path,
        [
            entry(
                required_headings=["Input"],
                required_links=["reference/source-registry.md"],
            )
        ],
    )
    (tmp_path / "reference/source-registry.md").write_text("# Sources\n", encoding="utf-8")

    assert validate_repository(tmp_path) == [
        "chapter.md: missing heading 'Input'",
        "chapter.md: missing required link 'reference/source-registry.md'",
    ]


def test_manifest_schema_errors_are_reported_stably(tmp_path: Path):
    missing_status = entry()
    del missing_status["status"]
    write_manifest(
        tmp_path,
        [
            missing_status,
            entry(path=""),
            entry(path="zero.md", min_mermaid=0),
            entry(path="status.md", status="Draft"),
        ],
    )

    assert validate_repository(tmp_path) == [
        "manifest[0]: missing field 'status'",
        "manifest[1]: path must be a non-empty relative path",
        "manifest[2]: min_mermaid must be a positive integer",
        "manifest[3]: invalid status 'Draft'",
    ]


def test_required_link_must_be_markdown_not_inline_code(tmp_path: Path):
    (tmp_path / "labs").mkdir()
    (tmp_path / "labs/run.py").write_text("pass\n", encoding="utf-8")
    (tmp_path / "chapter.md").write_text(
        "`[run](labs/run.py)`\n\n```mermaid\nflowchart LR\n    A --> B\n```\n",
        encoding="utf-8",
    )
    write_manifest(tmp_path, [entry(required_links=["labs/run.py"])])

    assert validate_repository(tmp_path) == [
        "chapter.md: missing required link 'labs/run.py'"
    ]


def test_required_link_target_must_exist(tmp_path: Path):
    (tmp_path / "chapter.md").write_text(
        "[run](labs/missing.py)\n\n```mermaid\nflowchart LR\n    A --> B\n```\n",
        encoding="utf-8",
    )
    write_manifest(tmp_path, [entry(required_links=["labs/missing.py"])])

    assert validate_repository(tmp_path) == [
        "chapter.md: required link target 'labs/missing.py' is missing"
    ]


def test_relative_markdown_link_to_existing_target_is_accepted(tmp_path: Path):
    (tmp_path / "textbook").mkdir()
    (tmp_path / "labs").mkdir()
    (tmp_path / "labs/run.py").write_text("pass\n", encoding="utf-8")
    (tmp_path / "textbook/chapter.md").write_text(
        "[run](../labs/run.py)\n\n```mermaid\nflowchart LR\n    A --> B\n```\n",
        encoding="utf-8",
    )
    write_manifest(
        tmp_path,
        [entry(path="textbook/chapter.md", required_links=["labs/run.py"])],
    )

    assert validate_repository(tmp_path) == []


def test_code_flow_diagram_accepts_sequence_diagram(tmp_path: Path):
    (tmp_path / "chapter.md").write_text(
        "```mermaid\nsequenceDiagram\n    caller->>callee: run\n```\n",
        encoding="utf-8",
    )
    write_manifest(
        tmp_path,
        [entry(required_diagram_types=["flowchart", "sequenceDiagram"])],
    )

    assert validate_repository(tmp_path) == []


def test_required_diagram_type_is_reported(tmp_path: Path):
    (tmp_path / "chapter.md").write_text(
        "```mermaid\nclassDiagram\n    A --> B\n```\n", encoding="utf-8"
    )
    write_manifest(
        tmp_path,
        [entry(required_diagram_types=["flowchart", "sequenceDiagram"])],
    )

    assert validate_repository(tmp_path) == [
        "chapter.md: expected a Mermaid diagram of one of types flowchart, sequenceDiagram"
    ]


def test_unlisted_relative_markdown_link_and_anchor_are_validated(tmp_path: Path):
    (tmp_path / "chapter.md").write_text(
        "[missing](missing.md) [bad anchor](target.md#absent)\n\n"
        "```mermaid\nflowchart LR\n    A --> B\n```\n",
        encoding="utf-8",
    )
    (tmp_path / "target.md").write_text("# Present heading\n", encoding="utf-8")
    write_manifest(tmp_path, [entry()])

    assert validate_repository(tmp_path) == [
        "chapter.md: local link target 'missing.md' is missing",
        "chapter.md: anchor '#absent' is missing in 'target.md'",
    ]


def test_all_local_markdown_links_accept_existing_heading_anchor(tmp_path: Path):
    (tmp_path / "chapter.md").write_text(
        "[target](target.md#present-heading)\n\n"
        "```mermaid\nflowchart LR\n    A --> B\n```\n",
        encoding="utf-8",
    )
    (tmp_path / "target.md").write_text("# Present heading\n", encoding="utf-8")
    write_manifest(tmp_path, [entry()])

    assert validate_repository(tmp_path) == []


def test_cli_reports_success_and_failure_with_exit_codes(tmp_path: Path, capsys):
    (tmp_path / "chapter.md").write_text(
        "```mermaid\nflowchart LR\n    A --> B\n```\n", encoding="utf-8"
    )
    write_manifest(tmp_path, [entry()])

    assert main(tmp_path) == 0
    assert capsys.readouterr().out == "validated 1 chapters\n"

    (tmp_path / "chapter.md").unlink()
    assert main(tmp_path) == 1
    assert capsys.readouterr().out == "chapter.md: file is missing\n"
