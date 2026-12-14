from pathlib import Path

import pytest

pytest.importorskip("torch")

from simg_worker.runtime import (
    RuntimeConfig,
    _cuda_metadata,
    _select_device,
    _verify_source,
    softmax_rows,
)


def test_softmax_rows_is_stable():
    values = softmax_rows([[1000.0, 1001.0], [-1000.0, -1000.0]])

    assert values[0][1] > values[0][0]
    assert sum(values[0]) == pytest.approx(1.0)
    assert values[1] == pytest.approx([0.5, 0.5])


def test_runtime_config_reads_worker_environment(monkeypatch):
    monkeypatch.setenv("SIMG_REPO_DIR", "/srv/simg")
    monkeypatch.setenv("SIMG_CHECKPOINT_DIR", "/srv/checkpoints")
    monkeypatch.setenv("SIMG_DEVICE", "cuda")
    monkeypatch.setenv("SIMG_MAX_HEAVY_ATOMS", "96")
    monkeypatch.setenv("SIMG_MAX_ATOMS", "224")

    config = RuntimeConfig()

    assert config.source_dir == Path("/srv/simg")
    assert config.resolved_checkpoint_dir() == Path("/srv/checkpoints")
    assert config.requested_device == "cuda"
    assert config.max_heavy_atoms == 96
    assert config.max_atoms == 224


def test_default_checkpoint_directory_is_outside_the_upstream_source():
    source_dir = Path("/srv/simg-upstream")
    config = RuntimeConfig(source_dir=source_dir, checkpoint_dir=None)

    assert config.resolved_checkpoint_dir() != source_dir / "simg" / "checkpoints"
    assert config.resolved_checkpoint_dir().parts[-2:] == (".simg-runtime", "checkpoints")


def test_cuda_request_falls_back_to_cpu_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr("simg_worker.runtime.torch.cuda.is_available", lambda: False)
    warnings = []

    device = _select_device("cuda", warnings)

    assert str(device) == "cpu"
    assert warnings == ["CUDA was requested but is unavailable; using CPU."]


def test_cuda_probe_failure_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr("simg_worker.runtime.torch.cuda.is_available", lambda: True)

    def fail_probe(*args, **kwargs):
        raise RuntimeError("driver rejected kernel")

    monkeypatch.setattr("simg_worker.runtime.torch.ones", fail_probe)
    warnings = []

    device = _select_device("auto", warnings)

    assert str(device) == "cpu"
    assert "driver rejected kernel" in warnings[0]


def test_cuda_diagnostics_do_not_break_cpu_fallback(monkeypatch):
    monkeypatch.setattr("simg_worker.runtime.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr(
        "simg_worker.runtime.torch.cuda.get_device_name",
        lambda index: (_ for _ in ()).throw(RuntimeError("driver unavailable")),
    )
    warnings = []

    metadata = _cuda_metadata(warnings)

    assert metadata == {
        "cuda_available": True,
        "cuda_device_name": None,
        "cuda_capability": None,
    }
    assert "driver unavailable" in warnings[0]


def test_cuda_is_selected_only_after_a_successful_probe(monkeypatch):
    class Probe:
        def __mul__(self, value):
            return self

        def item(self):
            return 2

    monkeypatch.setattr("simg_worker.runtime.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("simg_worker.runtime.torch.ones", lambda *args, **kwargs: Probe())
    warnings = []

    device = _select_device("cuda", warnings)

    assert str(device) == "cuda"
    assert warnings == []


def test_source_provenance_comes_from_verified_git_state(monkeypatch):
    expected_commit = "8667245c122324fda44af1d4966a770b9da7d947"
    outputs = {
        ("rev-parse", "HEAD"): expected_commit,
        ("remote", "get-url", "origin"): "https://github.com/gomesgroup/simg.git",
        ("status", "--porcelain", "--untracked-files=all", "--ignored"): "",
    }
    monkeypatch.setattr(
        "simg_worker.runtime._git_output",
        lambda source_dir, *args: outputs[args],
    )

    provenance = _verify_source(
        RuntimeConfig(source_dir=Path("/srv/simg"), upstream_commit=expected_commit)
    )

    assert provenance["repository_commit"] == expected_commit
    assert provenance["repository_remote"] == "https://github.com/gomesgroup/simg.git"
    assert provenance["source_verification"] == "git_head_clean"


def test_source_verification_rejects_wrong_git_head(monkeypatch):
    monkeypatch.setattr(
        "simg_worker.runtime._git_output",
        lambda source_dir, *args: "wrong" if args == ("rev-parse", "HEAD") else "",
    )

    with pytest.raises(RuntimeError, match="HEAD mismatch"):
        _verify_source(RuntimeConfig(source_dir=Path("/srv/simg")))


@pytest.mark.parametrize(
    "dirty_entry",
    ["?? simg/override.py", "!! simg/__pycache__/models.cpython-310.pyc"],
)
def test_source_verification_rejects_untracked_or_ignored_files(
    monkeypatch, dirty_entry
):
    expected_commit = "8667245c122324fda44af1d4966a770b9da7d947"
    outputs = {
        ("rev-parse", "HEAD"): expected_commit,
        ("remote", "get-url", "origin"): "https://github.com/gomesgroup/simg.git",
        ("status", "--porcelain", "--untracked-files=all", "--ignored"): dirty_entry,
    }
    monkeypatch.setattr(
        "simg_worker.runtime._git_output",
        lambda source_dir, *args: outputs[args],
    )

    with pytest.raises(RuntimeError, match="unverified files"):
        _verify_source(RuntimeConfig(source_dir=Path("/srv/simg")))


def test_disabled_source_verification_never_claims_a_commit():
    warnings = []

    provenance = _verify_source(
        RuntimeConfig(source_dir=Path("/srv/reference"), verify_source=False),
        warnings,
    )

    assert provenance["repository_commit"] is None
    assert provenance["source_verification"] == "disabled"
    assert "disabled" in warnings[0].lower()
