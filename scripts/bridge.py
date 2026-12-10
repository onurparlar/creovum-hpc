#!/usr/bin/env python3
"""Send work from the VPS to MareNostrum 5 and bring the results back. Run as the hpc user on the VPS.

    bridge.py prepare                                   folders in the project area, slurm/ and models/ copied
    bridge.py push-image creovum-hpc.sif                the Singularity image
    bridge.py push-model /srv/hpc/models/<label>        a model fetched by fetch_model.py (needs its SHA256SUMS)
    bridge.py push-tasks <dir> <name>                   tasks exported by Creovum (needs tasks.json, SHA256SUMS)
    bridge.py smoke                                     slurm/smoke.sbatch on acc_debug
    bridge.py submit models/<label>.env <name> [--debug]  slurm/eval.sbatch; --debug uses acc_debug for 2 hours
    bridge.py status <job>
    bridge.py collect <job> <dir>                       results, products and logs, every digest checked

Settings come from ~/.config/creovum-hpc/bsc.env (or BRIDGE_CONFIG), as KEY=VALUE lines:
    BSC_USER      the BSC user name
    BSC_ACCOUNT   the project account for sbatch -A
    BSC_AREA      the folder in the project area, e.g. /gpfs/projects/<group>/creovum
    BSC_LOGIN     login node, default alogin1.bsc.es; "local" runs everything on this machine (for tests)
    BSC_TRANSFER  transfer node for rsync, default transfer1.bsc.es
Jobs sent are remembered in ~/.local/state/creovum-hpc/jobs.jsonl. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = Path(os.environ.get("BRIDGE_CONFIG", Path.home() / ".config/creovum-hpc/bsc.env"))
STATE = Path(os.environ.get("BRIDGE_STATE", Path.home() / ".local/state/creovum-hpc/jobs.jsonl"))
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ServerAliveInterval=30"]


class BridgeError(Exception):
    """Something the operator has to look at; nothing after it was done."""


@dataclass(frozen=True)
class Cluster:
    user: str
    account: str
    area: str
    login: str = "alogin1.bsc.es"
    transfer: str = "transfer1.bsc.es"

    @property
    def local(self) -> bool:
        return self.login == "local"

    def run(self, command: str) -> str:
        """A shell command on the login node; its output."""
        argv = ["bash", "-c", command] if self.local else ["ssh", *SSH_OPTIONS, f"{self.user}@{self.login}", command]
        done = subprocess.run(argv, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise BridgeError(f"{command!r} failed on the login node: {done.stderr.strip()[-2000:]}")
        return done.stdout

    def _remote(self, path: str) -> str:
        return path if self.local else f"{self.user}@{self.transfer}:{path}"

    def push(self, source: Path, target: str) -> None:
        """Copy a file or a folder's content into target, resuming partial files."""
        content = f"{source}/" if source.is_dir() else str(source)
        self._rsync([content, self._remote(target)])

    def pull(self, source: str, target: Path) -> None:
        target.mkdir(parents=True, exist_ok=True)
        self._rsync([self._remote(source), f"{target}/"])

    def _rsync(self, paths: list[str]) -> None:
        argv = ["rsync", "-a", "--partial", "--chmod=Fu+rw,Dg+rx,Fg+r"]
        if not self.local:
            argv += ["-e", shlex.join(["ssh", *SSH_OPTIONS])]
        done = subprocess.run([*argv, *paths], capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise BridgeError(f"rsync {' '.join(paths)} failed: {done.stderr.strip()[-2000:]}")


def settings(path: Path = CONFIG) -> Cluster:
    if not path.exists():
        raise BridgeError(f"No settings in {path}; see the top of scripts/bridge.py.")
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip().strip('"')
    missing = [key for key in ("BSC_USER", "BSC_ACCOUNT", "BSC_AREA") if not values.get(key)]
    if missing:
        raise BridgeError(f"{path} lacks {', '.join(missing)}.")
    if not values["BSC_AREA"].startswith("/"):
        raise BridgeError("BSC_AREA must be an absolute path in the project area.")
    return Cluster(values["BSC_USER"], values["BSC_ACCOUNT"], values["BSC_AREA"].rstrip("/"),
                   values.get("BSC_LOGIN") or "alogin1.bsc.es", values.get("BSC_TRANSFER") or "transfer1.bsc.es")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def checked_sums(folder: Path) -> None:
    """Every file listed in folder/SHA256SUMS is there and matches."""
    sums = folder / "SHA256SUMS"
    if not sums.exists():
        raise BridgeError(f"{folder} has no SHA256SUMS; it was not fetched or exported completely.")
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if not (folder / name).is_file() or sha256(folder / name) != digest:
            raise BridgeError(f"{folder / name} does not match SHA256SUMS.")


def profile_label(profile: Path) -> str:
    shown = subprocess.run(["bash", "-c", 'set -a; . "$1"; printf %s "$LABEL"', "_", str(profile)],
                           capture_output=True, text=True, check=True).stdout
    if not shown:
        raise BridgeError(f"{profile} sets no LABEL.")
    return shown


def prepare(cluster: Cluster) -> None:
    area = cluster.area
    cluster.run(f"mkdir -p {shlex.quote(area)}/{{models,tasks,creovum-hpc/logs,creovum-hpc/results,creovum-hpc/products}}")
    for folder in ("slurm", "models"):
        cluster.push(REPO / folder, f"{area}/creovum-hpc/{folder}/")
    print(f"prepared {area}")


def submit(cluster: Cluster, profile: Path, tasks: str, debug: bool) -> str:
    label = profile_label(profile)
    if profile.parent.resolve() != (REPO / "models").resolve():
        raise BridgeError("Submit a profile from models/, which prepare copied to the cluster.")
    area = shlex.quote(cluster.area)
    queue = "--qos=acc_debug --time=02:00:00 " if debug else ""
    exports = ",".join([
        "ALL", f"PROFILE=models/{profile.name}", f"MODEL_DIR={cluster.area}/models/{label}",
        f"MANIFEST={cluster.area}/tasks/{tasks}/tasks.json",
    ])
    output = cluster.run(f"cd {area}/creovum-hpc && sbatch --parsable -A {shlex.quote(cluster.account)} {queue}"
                         f"--export={shlex.quote(exports)} slurm/eval.sbatch")
    job = output.strip().split(";")[0]
    if not job.isdigit():
        raise BridgeError(f"sbatch did not give a job id: {output!r}")
    remember({"job": job, "label": label, "tasks": tasks, "debug": debug, "submitted": int(time.time())})
    print(f"submitted {job}: {label} on {tasks}{' (acc_debug)' if debug else ''}")
    return job


def smoke(cluster: Cluster) -> str:
    area = shlex.quote(cluster.area)
    job = cluster.run(f"cd {area}/creovum-hpc && sbatch --parsable -A {shlex.quote(cluster.account)} "
                      "slurm/smoke.sbatch").strip().split(";")[0]
    remember({"job": job, "label": "smoke", "tasks": "", "debug": True, "submitted": int(time.time())})
    print(f"submitted {job}: smoke")
    return job


def remember(entry: dict[str, object]) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with STATE.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry) + "\n")


def recorded(job: str) -> dict[str, object]:
    if STATE.exists():
        for line in reversed(STATE.read_text(encoding="utf-8").splitlines()):
            entry = json.loads(line)
            if entry["job"] == job:
                return entry
    raise BridgeError(f"Job {job} was not sent from here.")


def status(cluster: Cluster, job: str) -> str:
    state = cluster.run(f"sacct -j {shlex.quote(job)} -n -X -P -o State").strip().splitlines()
    shown = state[0].split()[0] if state else "UNKNOWN"
    print(f"{job}: {shown}")
    return shown


def collect(cluster: Cluster, job: str, target: Path) -> dict[str, object]:
    entry = recorded(job)
    name = f"{entry['label']}-{job}"
    folder = target / name
    base = f"{cluster.area}/creovum-hpc"
    if entry["label"] == "smoke":
        cluster.pull(f"{base}/logs/creovum-smoke-{job}.out", folder)
        print((folder / f"creovum-smoke-{job}.out").read_text(encoding="utf-8"))
        return {"job": job}
    cluster.pull(f"{base}/results/{name}.jsonl", folder)
    cluster.pull(f"{base}/results/{name}.jsonl.sha256", folder)
    cluster.pull(f"{base}/products/{name}/", folder / "products")
    for log in (f"logs/creovum-eval-{job}.out", f"logs/vllm-{job}.log"):
        try:
            cluster.pull(f"{base}/{log}", folder / "logs")
        except BridgeError:
            print(f"no {log}")
    results = folder / f"{name}.jsonl"
    listed = (folder / f"{name}.jsonl.sha256").read_text(encoding="utf-8").split()[0]
    if sha256(results) != listed:
        raise BridgeError(f"{results} does not match the digest written on the cluster.")
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        product = folder / "products" / f"{row['id']}.tar.gz"
        if row.get("product_sha256") and (not product.exists() or sha256(product) != row["product_sha256"]):
            raise BridgeError(f"The product of {row['id']} does not match its digest.")
    passed = sum(1 for row in rows if row.get("passed"))
    summary: dict[str, object] = {"job": job, "label": entry["label"], "tasks": entry["tasks"], "passed": passed,
                                  "total": len(rows), "folder": str(folder)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{name}: {passed}/{len(rows)} passed on the cluster, products checked, in {folder}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send work to MareNostrum 5 and bring the results back.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("push-image").add_argument("image", type=Path)
    commands.add_parser("push-model").add_argument("folder", type=Path)
    tasks = commands.add_parser("push-tasks")
    tasks.add_argument("folder", type=Path)
    tasks.add_argument("name")
    commands.add_parser("smoke")
    send = commands.add_parser("submit")
    send.add_argument("profile", type=Path)
    send.add_argument("tasks")
    send.add_argument("--debug", action="store_true")
    commands.add_parser("status").add_argument("job")
    gather = commands.add_parser("collect")
    gather.add_argument("job")
    gather.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    try:
        cluster = settings()
        if args.command == "prepare":
            prepare(cluster)
        elif args.command == "push-image":
            cluster.push(args.image, f"{cluster.area}/creovum-hpc/creovum-hpc.sif")
            print(f"image {sha256(args.image)[:16]} sent")
        elif args.command == "push-model":
            checked_sums(args.folder)
            cluster.push(args.folder, f"{cluster.area}/models/{args.folder.name}/")
            print(f"model {args.folder.name} sent")
        elif args.command == "push-tasks":
            checked_sums(args.folder)
            if not (args.folder / "tasks.json").exists():
                raise BridgeError(f"{args.folder} has no tasks.json.")
            cluster.push(args.folder, f"{cluster.area}/tasks/{args.name}/")
            print(f"tasks {args.name} sent")
        elif args.command == "smoke":
            smoke(cluster)
        elif args.command == "submit":
            submit(cluster, args.profile, args.tasks, args.debug)
        elif args.command == "status":
            status(cluster, args.job)
        else:
            collect(cluster, args.job, args.folder)
    except BridgeError as error:
        print(f"bridge: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
