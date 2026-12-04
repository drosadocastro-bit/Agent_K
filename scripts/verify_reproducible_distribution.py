from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import venv


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_VERSION = tomllib.loads(
    (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
)["project"]["version"]


def _run(command: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def _venv_python(environment: Path) -> Path:
    if os.name == "nt":
        return environment / "Scripts" / "python.exe"
    return environment / "bin" / "python"


def _venv_cli(environment: Path) -> Path:
    if os.name == "nt":
        return environment / "Scripts" / "agent-k.exe"
    return environment / "bin" / "agent-k"


def _smoke_artifact(artifact: Path, *, kind: str) -> None:
    with tempfile.TemporaryDirectory(prefix=f"agent-k-{kind}-smoke-") as temporary:
        work_dir = Path(temporary)
        environment = work_dir / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        python = _venv_python(environment)
        _run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--force-reinstall",
                "--require-hashes",
                "--only-binary=:all:",
                "--no-deps",
                "--requirement",
                str(REPO_ROOT / "requirements-pip.lock"),
            ],
            cwd=work_dir,
        )
        if kind == "sdist":
            _run(
                [
                    str(python),
                    "-m",
                    "pip",
                    "install",
                    "--force-reinstall",
                    "--require-hashes",
                    "--only-binary=:all:",
                    "--no-deps",
                    "--requirement",
                    str(REPO_ROOT / "requirements-build.txt"),
                ],
                cwd=work_dir,
            )
        _run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                str(artifact),
            ],
            cwd=work_dir,
        )
        _run([str(python), "-m", "pip", "check"], cwd=work_dir)

        run_dir = work_dir / "run"
        run_dir.mkdir()
        json_path = run_dir / "evaluation.json"
        markdown_path = run_dir / "evaluation.md"
        environment_variables = os.environ.copy()
        environment_variables.pop("PYTHONPATH", None)
        _run(
            [
                str(_venv_cli(environment)),
                "eval-trace",
                str(REPO_ROOT / "examples" / "k_baseline" / "traces" / "01_baseline.json"),
                "--uncalibrated",
                "--json-out",
                str(json_path),
                "--markdown-out",
                str(markdown_path),
            ],
            cwd=run_dir,
            env=environment_variables,
        )

        result = json.loads(json_path.read_text(encoding="utf-8"))
        if result.get("evaluator_version") != PROJECT_VERSION:
            raise RuntimeError(
                f"{kind} reports evaluator version {result.get('evaluator_version')!r}; "
                f"expected {PROJECT_VERSION!r}."
            )
        if len(result.get("input_sha256", "")) != 64 or not markdown_path.is_file():
            raise RuntimeError(f"{kind} did not produce a complete evaluation report.")
        print(f"{kind} smoke passed with Agent_K {PROJECT_VERSION}.", flush=True)


def _source_date_epoch() -> str:
    revision = "HEAD"
    if os.environ.get("GITHUB_EVENT_NAME") == "pull_request":
        merge_ref = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD^2"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        # Use the PR head timestamp, not GitHub's synthetic merge-commit time.
        if merge_ref.returncode == 0:
            revision = "HEAD^2"
    result = subprocess.run(
        ["git", "log", "-1", "--format=%ct", revision],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    value = result.stdout.strip()
    if not value.isdecimal():
        raise RuntimeError("Could not determine the source commit timestamp.")
    return value


def _source_snapshot() -> list[tuple[Path, bytes, int]]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    names = sorted(name for name in result.stdout.split(b"\0") if name)
    snapshot: list[tuple[Path, bytes, int]] = []
    for name in names:
        relative_path = Path(os.fsdecode(name))
        if relative_path.is_absolute() or relative_path.drive or ".." in relative_path.parts:
            raise RuntimeError(f"Unsafe source path in Git index: {relative_path}")
        source = REPO_ROOT / relative_path
        if not source.resolve().is_relative_to(REPO_ROOT.resolve()) or source.is_symlink():
            raise RuntimeError(f"Unsafe source path in build snapshot: {relative_path}")
        if source.is_file():
            snapshot.append(
                (relative_path, source.read_bytes(), stat.S_IMODE(source.stat().st_mode))
            )
    return snapshot


def _copy_snapshot(
    snapshot: list[tuple[Path, bytes, int]], destination: Path, epoch: int
) -> None:
    destination.mkdir(parents=True)
    for relative_path, content, mode in snapshot:
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        os.chmod(target, mode)
        os.utime(target, (epoch, epoch))
    directories = [destination, *(path for path in destination.rglob("*") if path.is_dir())]
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        os.utime(directory, (epoch, epoch))


def _normalize_sdist(archive_path: Path, epoch: int) -> None:
    normalized_path = archive_path.with_name(f"{archive_path.name}.normalized")
    with tarfile.open(archive_path, mode="r:gz") as source:
        members = source.getmembers()
        with normalized_path.open("wb") as raw_output:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw_output, mtime=epoch, compresslevel=9
            ) as compressed:
                with tarfile.open(
                    fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT
                ) as target:
                    for member in sorted(members, key=lambda item: item.name):
                        if not (member.isdir() or member.isfile()):
                            raise RuntimeError(
                                f"Unsupported source-distribution member: {member.name}"
                            )
                        member.mtime = epoch
                        member.uid = 0
                        member.gid = 0
                        member.uname = ""
                        member.gname = ""
                        member.pax_headers = {}
                        if member.isdir():
                            member.mode = 0o755
                            member.size = 0
                            target.addfile(member)
                        else:
                            member.mode = 0o644
                            content = source.extractfile(member)
                            if content is None:
                                raise RuntimeError(f"Could not read sdist member: {member.name}")
                            target.addfile(member, content)
    os.replace(normalized_path, archive_path)


def _build_artifacts(
    source_dir: Path, output_dir: Path, env: dict[str, str], epoch: int
) -> None:
    output_dir.mkdir()
    _run(
        [
            sys.executable,
            "-m",
            "build",
            "--sdist",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(output_dir),
        ],
        cwd=source_dir,
        env=env,
    )
    _normalize_sdist(output_dir / f"agent_k-{PROJECT_VERSION}.tar.gz", epoch)


def _artifact_hashes(directory: Path) -> dict[str, str]:
    artifacts = sorted(
        path
        for path in directory.iterdir()
        if path.name.endswith(".whl") or path.name.endswith(".tar.gz")
    )
    expected = {
        f"agent_k-{PROJECT_VERSION}-py3-none-any.whl",
        f"agent_k-{PROJECT_VERSION}.tar.gz",
    }
    if {path.name for path in artifacts} != expected:
        raise RuntimeError(
            f"Expected wheel and sdist in {directory}; found "
            f"{sorted(path.name for path in artifacts)}."
        )
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in artifacts
    }


def main() -> int:
    epoch = int(_source_date_epoch())
    snapshot = _source_snapshot()
    with tempfile.TemporaryDirectory(prefix="agent-k-repro-build-") as temporary:
        root = Path(temporary)
        first_source = root / "source-first"
        second_source = root / "source-second"
        first_dist = root / "dist-first"
        second_dist = root / "dist-second"
        _copy_snapshot(snapshot, first_source, epoch)
        _copy_snapshot(snapshot, second_source, epoch)

        build_env = os.environ.copy()
        build_env.pop("PYTHONPATH", None)
        build_env["PYTHONHASHSEED"] = "0"
        build_env["SOURCE_DATE_EPOCH"] = str(epoch)
        build_env["TZ"] = "UTC"
        print(f"Using SOURCE_DATE_EPOCH={epoch}.", flush=True)
        _build_artifacts(first_source, first_dist, build_env, epoch)
        _build_artifacts(second_source, second_dist, build_env, epoch)

        first_hashes = _artifact_hashes(first_dist)
        second_hashes = _artifact_hashes(second_dist)
        if first_hashes != second_hashes:
            raise RuntimeError(
                f"Repeat builds differ: first={first_hashes}, second={second_hashes}"
            )
        for filename, digest in first_hashes.items():
            print(f"reproducible artifact {filename}: sha256={digest}", flush=True)

        wheel_path = first_dist / f"agent_k-{PROJECT_VERSION}-py3-none-any.whl"
        sdist_path = first_dist / f"agent_k-{PROJECT_VERSION}.tar.gz"
        _smoke_artifact(wheel_path, kind="wheel")
        _smoke_artifact(sdist_path, kind="sdist")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
