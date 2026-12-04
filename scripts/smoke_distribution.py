from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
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
            [str(python), "-m", "pip", "install", "--upgrade", "pip==26.3"],
            cwd=work_dir,
        )
        if kind == "sdist":
            _run(
                [
                    str(python),
                    "-m",
                    "pip",
                    "install",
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


def main() -> int:
    distribution_dir = REPO_ROOT / "dist"
    wheel_path = distribution_dir / f"agent_k-{PROJECT_VERSION}-py3-none-any.whl"
    sdist_path = distribution_dir / f"agent_k-{PROJECT_VERSION}.tar.gz"
    missing = [str(path) for path in (wheel_path, sdist_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Expected built distribution artifact(s): {', '.join(missing)}")
    _smoke_artifact(wheel_path, kind="wheel")
    _smoke_artifact(sdist_path, kind="sdist")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
