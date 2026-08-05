"""Report a small, non-identifying view of CUDA and Ascend availability.

Accelerator frameworks are optional and intentionally imported only inside the
corresponding probe function.  The JSON output contains package/runtime
versions, accelerator product names, validation state, and bounded diagnostic
labels.  It never dumps environment variables, host names, paths, or raw
exception messages.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import importlib.util
import json
from dataclasses import asdict, dataclass
from typing import Any, Sequence


_PROBE_ERRORS = (
    ImportError,
    AttributeError,
    RuntimeError,
    OSError,
    TypeError,
    ValueError,
)


@dataclass(frozen=True)
class BackendFacts:
    """Safe facts collected for one accelerator family."""

    kind: str
    available: bool
    framework_versions: dict[str, str]
    device_names: list[str]
    validation_state: str
    notes: list[str]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable copy without adding host information."""
        return asdict(self)


def _installed_version(distribution: str) -> str | None:
    try:
        return _version_text(metadata.version(distribution))
    except metadata.PackageNotFoundError:
        return None


def _version_text(value: object) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        return text[:96] if text else None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (tuple, list)) and all(
        isinstance(part, (str, int)) for part in value
    ):
        return ".".join(str(part) for part in value)
    return None


def _module_version(module: Any, distribution: str) -> str | None:
    return _version_text(getattr(module, "__version__", None)) or _installed_version(
        distribution
    )


def _safe_device_name(device_api: Any, index: int) -> str:
    raw_name = device_api.get_device_name(index)
    name = "".join(character for character in str(raw_name) if character.isprintable())
    return name.strip()[:128] or f"device-{index}"


def _unavailable(kind: str, versions: dict[str, str], note: str) -> BackendFacts:
    return BackendFacts(
        kind=kind,
        available=False,
        framework_versions=versions,
        device_names=[],
        validation_state="Hardware Required",
        notes=[note],
    )


def probe_nvidia() -> BackendFacts:
    """Discover PyTorch CUDA devices without requiring CUDA at import time."""
    versions: dict[str, str] = {}
    try:
        if importlib.util.find_spec("torch") is None:
            return _unavailable(
                "nvidia",
                versions,
                "PyTorch is not installed; CUDA discovery was skipped.",
            )

        torch = importlib.import_module("torch")
        torch_version = _module_version(torch, "torch")
        if torch_version:
            versions["torch"] = torch_version
        cuda_version = _version_text(getattr(getattr(torch, "version", None), "cuda", None))
        if cuda_version:
            versions["cuda"] = cuda_version
        vllm_version = _installed_version("vllm")
        if vllm_version:
            versions["vllm"] = vllm_version

        cuda = torch.cuda
        if not cuda.is_available():
            return _unavailable(
                "nvidia", versions, "CUDA runtime did not report an available device."
            )

        count = int(cuda.device_count())
        if count <= 0:
            return _unavailable(
                "nvidia", versions, "CUDA runtime reported zero devices."
            )
        names = [_safe_device_name(cuda, index) for index in range(count)]

        nccl_api = getattr(cuda, "nccl", None)
        nccl_version_fn = getattr(nccl_api, "version", None)
        if callable(nccl_version_fn):
            nccl_version = _version_text(nccl_version_fn())
            if nccl_version:
                versions["nccl"] = nccl_version

        return BackendFacts(
            kind="nvidia",
            available=True,
            framework_versions=dict(sorted(versions.items())),
            device_names=names,
            validation_state="Verified",
            notes=[],
        )
    except _PROBE_ERRORS as error:
        return _unavailable(
            "nvidia",
            dict(sorted(versions.items())),
            f"CUDA runtime discovery failed ({type(error).__name__}).",
        )


def probe_ascend() -> BackendFacts:
    """Discover torch_npu devices without requiring CANN at import time."""
    versions: dict[str, str] = {}
    try:
        if importlib.util.find_spec("torch_npu") is None:
            return _unavailable(
                "ascend",
                versions,
                "torch_npu is not installed; Ascend discovery was skipped.",
            )
        if importlib.util.find_spec("torch") is None:
            return _unavailable(
                "ascend",
                versions,
                "PyTorch is not installed; Ascend discovery was skipped.",
            )

        torch = importlib.import_module("torch")
        torch_npu = importlib.import_module("torch_npu")
        torch_version = _module_version(torch, "torch")
        if torch_version:
            versions["torch"] = torch_version
        torch_npu_version = _module_version(torch_npu, "torch-npu")
        if torch_npu_version:
            versions["torch_npu"] = torch_npu_version
        vllm_version = _installed_version("vllm")
        if vllm_version:
            versions["vllm"] = vllm_version
        plugin_version = _installed_version("vllm-ascend")
        if plugin_version:
            versions["vllm_ascend"] = plugin_version

        cann_version_fn = getattr(getattr(torch_npu, "npu", None), "get_cann_version", None)
        if callable(cann_version_fn):
            cann_version = _version_text(cann_version_fn())
            if cann_version:
                versions["cann"] = cann_version

        npu = torch.npu
        if not npu.is_available():
            return _unavailable(
                "ascend", versions, "Ascend runtime did not report an available device."
            )

        count = int(npu.device_count())
        if count <= 0:
            return _unavailable(
                "ascend", versions, "Ascend runtime reported zero devices."
            )
        names = [_safe_device_name(npu, index) for index in range(count)]

        return BackendFacts(
            kind="ascend",
            available=True,
            framework_versions=dict(sorted(versions.items())),
            device_names=names,
            validation_state="Verified",
            notes=[],
        )
    except _PROBE_ERRORS as error:
        return _unavailable(
            "ascend",
            dict(sorted(versions.items())),
            f"Ascend runtime discovery failed ({type(error).__name__}).",
        )


def _facts_payload() -> dict[str, dict[str, object]]:
    return {
        "ascend": probe_ascend().to_dict(),
        "nvidia": probe_nvidia().to_dict(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit safe JSON facts")
    args = parser.parse_args(argv)
    payload = _facts_payload()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 0

    for kind in ("nvidia", "ascend"):
        facts = payload[kind]
        state = "available" if facts["available"] else "not available"
        print(f"{kind}: {state} ({facts['validation_state']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
