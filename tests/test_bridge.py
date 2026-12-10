"""bridge.py end to end against a stand-in cluster on this machine: fake sbatch and sacct, real rsync."""

import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

import bridge
import pytest

pytestmark = pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync is needed")

SBATCH = """#!/bin/bash
echo "$PWD|$*|$PROFILE" >> "$FAKE_LOG"
echo "4242;mn5"
"""
SACCT = """#!/bin/bash
echo "COMPLETED"
"""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> bridge.Cluster:
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, script in (("sbatch", SBATCH), ("sacct", SACCT)):
        (tools / name).write_text(script)
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "sbatch.log"))
    monkeypatch.setattr(bridge, "STATE", tmp_path / "state" / "jobs.jsonl")
    config = tmp_path / "bsc.env"
    config.write_text(f"BSC_USER=user\nBSC_ACCOUNT=ehpc000\nBSC_AREA={tmp_path / 'area'}\nBSC_LOGIN=local\n")
    return bridge.settings(config)


def sealed(folder: Path, files: dict[str, bytes]) -> Path:
    folder.mkdir(parents=True)
    for name, content in files.items():
        (folder / name).write_bytes(content)
    (folder / "SHA256SUMS").write_text("".join(f"{digest(folder / n)}  {n}\n" for n in files))
    return folder


def test_settings_must_name_user_account_and_an_absolute_area(tmp_path: Path) -> None:
    config = tmp_path / "bsc.env"
    config.write_text("BSC_USER=u\nBSC_AREA=relative\n")
    with pytest.raises(bridge.BridgeError, match="BSC_ACCOUNT"):
        bridge.settings(config)
    config.write_text("BSC_USER=u\nBSC_ACCOUNT=a\nBSC_AREA=relative\n")
    with pytest.raises(bridge.BridgeError, match="absolute"):
        bridge.settings(config)
    with pytest.raises(bridge.BridgeError, match="No settings"):
        bridge.settings(tmp_path / "none.env")


def test_a_run_goes_out_and_comes_back_checked(cluster: bridge.Cluster, tmp_path: Path) -> None:
    area = Path(cluster.area)
    bridge.prepare(cluster)
    assert (area / "creovum-hpc" / "slurm" / "eval.sbatch").exists()
    assert (area / "creovum-hpc" / "models" / "qwen3-coder-next-fp8.env").exists()

    model = sealed(tmp_path / "models" / "qwen3-coder-next-fp8", {"config.json": b"{}", "w.safetensors": b"w" * 999})
    tasks = sealed(tmp_path / "export", {"tasks.json": b'{"tasks": []}'})
    bridge.checked_sums(model)
    cluster.push(model, f"{cluster.area}/models/{model.name}/")
    cluster.push(tasks, f"{cluster.area}/tasks/first/")
    assert (area / "models" / model.name / "w.safetensors").read_bytes() == b"w" * 999

    job = bridge.submit(cluster, bridge.REPO / "models" / "qwen3-coder-next-fp8.env", "first", debug=True)
    assert job == "4242"
    where, args, _ = (tmp_path / "sbatch.log").read_text().strip().split("|")
    assert where == str(area / "creovum-hpc")
    assert "-A ehpc000" in args and "--qos=acc_debug" in args and args.endswith("slurm/eval.sbatch")
    assert f"MODEL_DIR={area}/models/qwen3-coder-next-fp8" in args
    assert f"MANIFEST={area}/tasks/first/tasks.json" in args
    assert bridge.status(cluster, job) == "COMPLETED"

    # What eval.sbatch leaves behind on the cluster.
    name = f"qwen3-coder-next-fp8-{job}"
    work = tmp_path / "work"
    (work / "src").mkdir(parents=True)
    (work / "src" / "a.php").write_text("<?php\n")
    products = area / "creovum-hpc" / "products" / name
    products.mkdir(parents=True)
    with tarfile.open(products / "t1.tar.gz", "w:gz") as archive:
        archive.add(work, arcname=".")
    results = area / "creovum-hpc" / "results" / f"{name}.jsonl"
    rows = [{"id": "t1", "passed": True, "product_sha256": digest(products / "t1.tar.gz")},
            {"id": "t2", "passed": False}]
    results.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (results.parent / f"{name}.jsonl.sha256").write_text(f"{digest(results)}  {results.name}\n")
    (area / "creovum-hpc" / "logs" / f"creovum-eval-{job}.out").write_text("done\n")

    summary = bridge.collect(cluster, job, tmp_path / "back")
    assert summary["passed"] == 1 and summary["total"] == 2
    back = tmp_path / "back" / name
    assert (back / "products" / "t1.tar.gz").exists() and (back / "logs" / f"creovum-eval-{job}.out").exists()
    assert json.loads((back / "summary.json").read_text())["label"] == "qwen3-coder-next-fp8"

    # A product changed on the way is refused.
    (products / "t1.tar.gz").write_bytes(b"other")
    with pytest.raises(bridge.BridgeError, match="t1"):
        bridge.collect(cluster, job, tmp_path / "again")


def test_nothing_unsealed_or_unknown_is_sent(cluster: bridge.Cluster, tmp_path: Path) -> None:
    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / "tasks.json").write_text("{}")
    with pytest.raises(bridge.BridgeError, match="SHA256SUMS"):
        bridge.checked_sums(loose)
    model = sealed(tmp_path / "m", {"w": b"1"})
    (model / "w").write_bytes(b"2")
    with pytest.raises(bridge.BridgeError, match="does not match"):
        bridge.checked_sums(model)
    stray = tmp_path / "stray.env"
    stray.write_text("LABEL=x\nSERVE_ARGS=--a\n")
    with pytest.raises(bridge.BridgeError, match="models/"):
        bridge.submit(cluster, stray, "first", debug=False)
    with pytest.raises(bridge.BridgeError, match="not sent from here"):
        bridge.collect(cluster, "999", tmp_path / "back")


def test_main_reports_a_bridge_error_and_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(bridge, "CONFIG", tmp_path / "none.env")
    assert bridge.main(["status", "1"]) == 1
    assert "No settings" in capsys.readouterr().err
