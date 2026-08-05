import importlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_probe_module():
    return importlib.import_module("labs.backend_probe.probe")


def no_distribution(_name: str) -> str:
    raise importlib.metadata.PackageNotFoundError


def test_import_does_not_load_accelerator_packages():
    code = """
import builtins

blocked = ("torch", "torch_npu", "vllm", "vllm_ascend")
real_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    if name in blocked or name.startswith(tuple(item + "." for item in blocked)):
        raise AssertionError(f"optional dependency imported at module load: {name}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
import labs.backend_probe.probe
print("import-safe")
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "import-safe"


def test_missing_torch_reports_nvidia_hardware_required(monkeypatch):
    probe = load_probe_module()
    monkeypatch.setattr(probe.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(probe.metadata, "version", no_distribution)

    facts = probe.probe_nvidia()

    assert facts.kind == "nvidia"
    assert facts.available is False
    assert facts.framework_versions == {}
    assert facts.device_names == []
    assert facts.validation_state == "Hardware Required"
    assert facts.notes == ["PyTorch is not installed; CUDA discovery was skipped."]


def test_missing_torch_npu_reports_ascend_hardware_required(monkeypatch):
    probe = load_probe_module()
    monkeypatch.setattr(
        probe.importlib.util,
        "find_spec",
        lambda name: object() if name == "torch" else None,
    )
    monkeypatch.setattr(probe.metadata, "version", no_distribution)

    facts = probe.probe_ascend()

    assert facts.kind == "ascend"
    assert facts.available is False
    assert facts.framework_versions == {}
    assert facts.device_names == []
    assert facts.validation_state == "Hardware Required"
    assert facts.notes == ["torch_npu is not installed; Ascend discovery was skipped."]


def test_nvidia_versions_and_device_names_are_serialized(monkeypatch):
    probe = load_probe_module()

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 2

        @staticmethod
        def get_device_name(index: int):
            return ["NVIDIA test GPU 0", "NVIDIA test GPU 1"][index]

        nccl = SimpleNamespace(version=lambda: (2, 27, 7))

    fake_torch = SimpleNamespace(
        __version__="2.10.0",
        version=SimpleNamespace(cuda="12.9"),
        cuda=FakeCuda(),
    )
    monkeypatch.setattr(
        probe.importlib.util,
        "find_spec",
        lambda name: object() if name == "torch" else None,
    )
    monkeypatch.setattr(
        probe.importlib,
        "import_module",
        lambda name: fake_torch if name == "torch" else pytest.fail(name),
    )
    versions = {"vllm": "0.18.0"}
    monkeypatch.setattr(
        probe.metadata,
        "version",
        lambda name: versions[name]
        if name in versions
        else (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError),
    )

    facts = probe.probe_nvidia()

    assert facts.available is True
    assert facts.framework_versions == {
        "cuda": "12.9",
        "nccl": "2.27.7",
        "torch": "2.10.0",
        "vllm": "0.18.0",
    }
    assert facts.device_names == ["NVIDIA test GPU 0", "NVIDIA test GPU 1"]
    assert facts.validation_state == "Verified"
    assert facts.notes == []


def test_ascend_versions_and_device_names_are_serialized(monkeypatch):
    probe = load_probe_module()

    class FakeNpuApi:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 1

        @staticmethod
        def get_device_name(index: int):
            assert index == 0
            return "Ascend test NPU"

    fake_torch = SimpleNamespace(__version__="2.9.0", npu=FakeNpuApi())
    fake_torch_npu = SimpleNamespace(
        __version__="2.9.0.post2",
        npu=SimpleNamespace(get_cann_version=lambda: "9.0.0"),
    )
    modules = {"torch": fake_torch, "torch_npu": fake_torch_npu}
    monkeypatch.setattr(
        probe.importlib.util,
        "find_spec",
        lambda name: object() if name in modules else None,
    )
    monkeypatch.setattr(probe.importlib, "import_module", modules.__getitem__)
    versions = {"vllm": "0.18.0", "vllm-ascend": "0.18.0"}
    monkeypatch.setattr(
        probe.metadata,
        "version",
        lambda name: versions[name]
        if name in versions
        else (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError),
    )

    facts = probe.probe_ascend()

    assert facts.available is True
    assert facts.framework_versions == {
        "cann": "9.0.0",
        "torch": "2.9.0",
        "torch_npu": "2.9.0.post2",
        "vllm": "0.18.0",
        "vllm_ascend": "0.18.0",
    }
    assert facts.device_names == ["Ascend test NPU"]
    assert facts.validation_state == "Verified"
    assert facts.notes == []


def test_nvidia_metadata_oserror_does_not_hide_available_device(monkeypatch):
    probe = load_probe_module()

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 1

        @staticmethod
        def get_device_name(_index: int):
            return "NVIDIA available GPU"

    fake_torch = SimpleNamespace(
        version=SimpleNamespace(cuda="12.9"),
        cuda=FakeCuda(),
    )
    monkeypatch.setattr(
        probe.importlib.util,
        "find_spec",
        lambda name: object() if name == "torch" else None,
    )
    monkeypatch.setattr(probe.importlib, "import_module", lambda _name: fake_torch)

    def metadata_version(name: str) -> str:
        if name in {"torch", "vllm"}:
            raise OSError("unreadable metadata")
        return no_distribution(name)

    monkeypatch.setattr(probe.metadata, "version", metadata_version)

    facts = probe.probe_nvidia()

    assert facts.available is True
    assert facts.device_names == ["NVIDIA available GPU"]
    assert facts.validation_state == "Verified"
    assert facts.notes == [
        "torch package metadata lookup failed (OSError).",
        "vllm package metadata lookup failed (OSError).",
    ]


def test_ascend_metadata_valueerror_does_not_hide_available_device(monkeypatch):
    probe = load_probe_module()

    class FakeNpuApi:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 1

        @staticmethod
        def get_device_name(_index: int):
            return "Ascend available NPU"

    fake_torch = SimpleNamespace(__version__="2.9.0", npu=FakeNpuApi())
    fake_torch_npu = SimpleNamespace(
        npu=SimpleNamespace(get_cann_version=lambda: "9.0.0"),
    )
    modules = {"torch": fake_torch, "torch_npu": fake_torch_npu}
    monkeypatch.setattr(
        probe.importlib.util,
        "find_spec",
        lambda name: object() if name in modules else None,
    )
    monkeypatch.setattr(probe.importlib, "import_module", modules.__getitem__)

    def metadata_version(name: str) -> str:
        if name == "torch-npu":
            raise ValueError("damaged framework metadata")
        if name == "vllm":
            return "0.18.0"
        if name == "vllm-ascend":
            raise ValueError("damaged package metadata")
        return no_distribution(name)

    monkeypatch.setattr(probe.metadata, "version", metadata_version)

    facts = probe.probe_ascend()

    assert facts.available is True
    assert facts.device_names == ["Ascend available NPU"]
    assert facts.framework_versions["vllm"] == "0.18.0"
    assert facts.validation_state == "Verified"
    assert facts.notes == [
        "torch-npu package metadata lookup failed (ValueError).",
        "vllm-ascend package metadata lookup failed (ValueError).",
    ]


def test_runtime_diagnostic_does_not_leak_exception_details(monkeypatch):
    probe = load_probe_module()

    class BrokenCuda:
        @staticmethod
        def is_available():
            raise RuntimeError("driver log at /Users/alice/private/secret.txt")

    fake_torch = SimpleNamespace(
        __version__="2.10.0",
        version=SimpleNamespace(cuda="12.9"),
        cuda=BrokenCuda(),
    )
    monkeypatch.setattr(
        probe.importlib.util, "find_spec", lambda name: object() if name == "torch" else None
    )
    monkeypatch.setattr(probe.importlib, "import_module", lambda _name: fake_torch)
    monkeypatch.setattr(probe.metadata, "version", no_distribution)

    facts = probe.probe_nvidia()

    assert facts.available is False
    assert facts.validation_state == "Hardware Required"
    assert facts.device_names == []
    assert facts.notes == ["CUDA runtime discovery failed (RuntimeError)."]
    assert "alice" not in json.dumps(facts.to_dict())


def test_json_cli_emits_only_backend_facts(monkeypatch, capsys):
    probe = load_probe_module()
    nvidia = probe.BackendFacts(
        kind="nvidia",
        available=False,
        framework_versions={"torch": "2.10.0"},
        device_names=[],
        validation_state="Hardware Required",
        notes=["CUDA runtime is not available."],
    )
    ascend = probe.BackendFacts(
        kind="ascend",
        available=False,
        framework_versions={"torch_npu": "2.9.0.post2"},
        device_names=[],
        validation_state="Hardware Required",
        notes=["Ascend runtime is not available."],
    )
    monkeypatch.setattr(probe, "probe_nvidia", lambda: nvidia)
    monkeypatch.setattr(probe, "probe_ascend", lambda: ascend)

    exit_code = probe.main(["--json"])
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload == {
        "ascend": ascend.to_dict(),
        "nvidia": nvidia.to_dict(),
    }
    assert set(payload["nvidia"]) == {
        "available",
        "device_names",
        "framework_versions",
        "kind",
        "notes",
        "validation_state",
    }
