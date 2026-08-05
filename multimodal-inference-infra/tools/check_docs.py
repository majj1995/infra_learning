"""Validate the multimodal inference guide's chapter contract."""

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote


ALLOWED_STATUSES = {"Verified", "Syntax/Logic Checked", "Hardware Required"}
REQUIRED_FIELDS = (
    "path",
    "required_headings",
    "min_mermaid",
    "required_links",
    "required_diagram_types",
    "status",
)
MERMAID_BLOCK = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)
MARKDOWN_LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\s]+)(?:\s+[^)]*)?\)")
CODE_SPANS = re.compile(r"```.*?```|`[^`]*`", re.DOTALL)


def validate_repository(root: Path) -> list[str]:
    """Return stable manifest and chapter-contract violations rooted at *root*."""
    manifest_path = root / "reference/chapter-manifest.json"
    entries: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        return ["manifest: expected a JSON array"]

    errors: list[str] = []
    valid_entries: list[dict[str, Any]] = []
    for index, raw_entry in enumerate(entries):
        entry_errors, entry = _validate_manifest_entry(index, raw_entry)
        errors.extend(entry_errors)
        if entry is not None:
            valid_entries.append(entry)

    reported_required_targets: set[tuple[Path, Path]] = set()
    for entry in valid_entries:
        chapter_path = root / entry["path"]
        if not chapter_path.exists():
            errors.append(f'{entry["path"]}: file is missing')
            continue

        text = chapter_path.read_text(encoding="utf-8")
        for heading in entry["required_headings"]:
            if not re.search(rf"^#+\s+{re.escape(heading)}\s*$", text, re.MULTILINE):
                errors.append(f'{entry["path"]}: missing heading {heading!r}')

        diagram_types = _mermaid_diagram_types(text)
        figure_count = len(diagram_types)
        if figure_count < entry["min_mermaid"]:
            errors.append(
                f'{entry["path"]}: expected at least {entry["min_mermaid"]} '
                f"Mermaid figure, found {figure_count}"
            )
        if not set(entry["required_diagram_types"]) & set(diagram_types):
            expected_types = ", ".join(entry["required_diagram_types"])
            errors.append(
                f'{entry["path"]}: expected a Mermaid diagram of one of types '
                f"{expected_types}"
            )

        for required_link in entry["required_links"]:
            target = _find_required_link_target(root, chapter_path, text, required_link)
            if target is None:
                errors.append(f'{entry["path"]}: missing required link {required_link!r}')
            elif not target.exists():
                errors.append(
                    f'{entry["path"]}: required link target {required_link!r} is missing'
                )
                reported_required_targets.add((chapter_path.resolve(), target.resolve()))
    errors.extend(_validate_all_local_markdown_links(root, reported_required_targets))
    return errors


def _validate_manifest_entry(
    index: int, raw_entry: object
) -> tuple[list[str], dict[str, Any] | None]:
    label = f"manifest[{index}]"
    if not isinstance(raw_entry, dict):
        return [f"{label}: expected an object"], None

    missing_fields = [field for field in REQUIRED_FIELDS if field not in raw_entry]
    if missing_fields:
        return [f"{label}: missing field {field!r}" for field in missing_fields], None

    path = raw_entry["path"]
    if not _is_project_relative_path(path):
        return [f"{label}: path must be a non-empty relative path"], None
    headings = raw_entry["required_headings"]
    if not isinstance(headings, list) or not all(
        isinstance(heading, str) and heading.strip() for heading in headings
    ):
        return [f"{label}: required_headings must be an array of non-empty strings"], None
    min_mermaid = raw_entry["min_mermaid"]
    if not isinstance(min_mermaid, int) or isinstance(min_mermaid, bool) or min_mermaid <= 0:
        return [f"{label}: min_mermaid must be a positive integer"], None
    links = raw_entry["required_links"]
    if not isinstance(links, list) or not all(_is_project_relative_path(link) for link in links):
        return [f"{label}: required_links must be an array of relative paths"], None
    diagram_types = raw_entry["required_diagram_types"]
    if not isinstance(diagram_types, list) or not diagram_types or not all(
        isinstance(diagram_type, str) and diagram_type.strip()
        for diagram_type in diagram_types
    ):
        return [
            f"{label}: required_diagram_types must be a non-empty array of strings"
        ], None
    status = raw_entry["status"]
    if status not in ALLOWED_STATUSES:
        return [f"{label}: invalid status {status!r}"], None

    return [], raw_entry


def _is_project_relative_path(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    path = Path(value)
    return not path.is_absolute() and ".." not in path.parts


def _mermaid_diagram_types(text: str) -> list[str]:
    diagram_types: list[str] = []
    for block in MERMAID_BLOCK.findall(text):
        first_content_line = next(
            (line.strip() for line in block.splitlines() if line.strip()), ""
        )
        match = re.match(r"([A-Za-z][A-Za-z0-9_-]*)", first_content_line)
        if match:
            diagram_types.append(match.group(1))
    return diagram_types


def _find_required_link_target(
    root: Path, chapter_path: Path, text: str, required_link: str
) -> Path | None:
    root = root.resolve()
    required_target = (root / required_link).resolve()
    markdown_text = CODE_SPANS.sub("", text)
    for raw_target in MARKDOWN_LINK.findall(markdown_text):
        target_text = raw_target.split("#", 1)[0].split("?", 1)[0]
        if not target_text or target_text.startswith("/") or "://" in target_text:
            continue
        target = (chapter_path.parent / target_text).resolve()
        if root not in target.parents and target != root:
            continue
        if target == required_target:
            return target
    return None


def _validate_all_local_markdown_links(
    root: Path, reported_required_targets: set[tuple[Path, Path]]
) -> list[str]:
    root = root.resolve()
    errors: list[str] = []
    for markdown_path in sorted(root.rglob("*.md")):
        relative_source = markdown_path.relative_to(root).as_posix()
        text = CODE_SPANS.sub("", markdown_path.read_text(encoding="utf-8"))
        for raw_target in MARKDOWN_LINK.findall(text):
            if raw_target.startswith(("http://", "https://", "mailto:", "/")):
                continue
            target_text, separator, fragment = raw_target.partition("#")
            target_text = unquote(target_text.split("?", 1)[0])
            target = (
                markdown_path
                if not target_text
                else (markdown_path.parent / target_text).resolve()
            )
            if root not in target.parents and target != root:
                continue
            if not target.exists():
                key = (markdown_path.resolve(), target.resolve())
                if key not in reported_required_targets:
                    errors.append(
                        f"{relative_source}: local link target {target_text!r} is missing"
                    )
                continue
            if separator and target.suffix.lower() == ".md":
                anchors = _markdown_anchors(target.read_text(encoding="utf-8"))
                decoded_fragment = unquote(fragment).lower()
                if decoded_fragment not in anchors:
                    target_label = target_text if target_text else markdown_path.name
                    errors.append(
                        f"{relative_source}: anchor '#{fragment}' is missing in {target_label!r}"
                    )
    return errors


def _markdown_anchors(text: str) -> set[str]:
    without_code = CODE_SPANS.sub("", text)
    anchors: set[str] = set()
    occurrences: dict[str, int] = {}
    for match in re.finditer(r"^#{1,6}\s+(.+?)\s*#*\s*$", without_code, re.MULTILINE):
        heading = re.sub(r"<[^>]+>", "", match.group(1)).strip().lower()
        slug = re.sub(r"[^\w\- ]", "", heading, flags=re.UNICODE).replace(" ", "-")
        duplicate_index = occurrences.get(slug, 0)
        occurrences[slug] = duplicate_index + 1
        anchors.add(slug if duplicate_index == 0 else f"{slug}-{duplicate_index}")
    return anchors


def main(root: Path | None = None) -> int:
    """Print validation errors, or the number of validated chapters."""
    root = root if root is not None else Path(__file__).resolve().parent.parent
    errors = validate_repository(root)
    if errors:
        print("\n".join(errors))
        return 1
    entries = json.loads(
        (root / "reference/chapter-manifest.json").read_text(encoding="utf-8")
    )
    print(f"validated {len(entries)} chapters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
