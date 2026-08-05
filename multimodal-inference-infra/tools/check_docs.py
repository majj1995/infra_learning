"""Validate that planned learning chapters satisfy their content contract."""

import json
import re
from pathlib import Path


def validate_repository(root: Path) -> list[str]:
    """Return contract violations for the chapter manifest rooted at *root*."""
    manifest_path = root / "reference/chapter-manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for entry in entries:
        path = root / entry["path"]
        if not path.exists():
            errors.append(f'{entry["path"]}: file is missing')
            continue
        text = path.read_text(encoding="utf-8")
        for heading in entry["required_headings"]:
            if not re.search(rf"^#+\s+{re.escape(heading)}\s*$", text, re.MULTILINE):
                errors.append(f'{entry["path"]}: missing heading {heading!r}')
        count = text.count("```mermaid")
        if count < entry["min_mermaid"]:
            errors.append(
                f'{entry["path"]}: expected at least {entry["min_mermaid"]} '
                f"Mermaid figure, found {count}"
            )
        for linked_path in entry["required_links"]:
            if linked_path not in text:
                errors.append(f'{entry["path"]}: missing required link {linked_path!r}')
    return errors


def main() -> int:
    """Print validation errors, or the number of validated chapters."""
    root = Path(__file__).resolve().parent.parent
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
