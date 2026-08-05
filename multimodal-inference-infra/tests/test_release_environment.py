from pathlib import Path
import tomllib


def _all_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for nested in value.values():
            yield from _all_strings(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _all_strings(nested)


def test_project_and_lock_require_python_311_and_use_portable_registry():
    """Reintroducing 3.9 support or a machine-local mirror must fail release checks."""
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))

    assert project["project"]["requires-python"] == ">=3.11"
    assert lock["requires-python"] == ">=3.11"
    registry_strings = [text for text in _all_strings(lock) if text.startswith("https://")]
    assert registry_strings
    assert all("pypi.tuna.tsinghua.edu.cn" not in text for text in registry_strings)
    assert any(text == "https://pypi.org/simple" for text in registry_strings)
