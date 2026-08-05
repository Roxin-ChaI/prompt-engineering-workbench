"""Stable, offline release-readiness contracts for the source repository."""

import importlib
import importlib.util
import random
import tomllib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PYPROJECT_PATH = _ROOT / "pyproject.toml"
_PACKAGE_PREFIX = "prompt_engineering_workbench"
_PRODUCTION_MODULES = (
    _PACKAGE_PREFIX,
    f"{_PACKAGE_PREFIX}.models",
    f"{_PACKAGE_PREFIX}.config",
    f"{_PACKAGE_PREFIX}.model_client",
    f"{_PACKAGE_PREFIX}.deepseek_client",
    f"{_PACKAGE_PREFIX}.deepseek_e2e",
    f"{_PACKAGE_PREFIX}.ablation",
    f"{_PACKAGE_PREFIX}.tool_executor",
    f"{_PACKAGE_PREFIX}.agent_step",
    f"{_PACKAGE_PREFIX}.agent_loop",
    f"{_PACKAGE_PREFIX}.environment",
    f"{_PACKAGE_PREFIX}.user_simulator",
    f"{_PACKAGE_PREFIX}.experiment_runner",
    f"{_PACKAGE_PREFIX}.evaluation",
    f"{_PACKAGE_PREFIX}.persistence",
    f"{_PACKAGE_PREFIX}.analysis",
    f"{_PACKAGE_PREFIX}.batch_runner",
    f"{_PACKAGE_PREFIX}.result_reader",
    f"{_PACKAGE_PREFIX}.report",
    f"{_PACKAGE_PREFIX}.cli",
)


def _load_pyproject() -> dict[str, object]:
    return tomllib.loads(_PYPROJECT_PATH.read_text(encoding="utf-8"))


def test_pyproject_release_metadata() -> None:
    data = _load_pyproject()
    project = data["project"]
    build_system = data["build-system"]

    assert project["name"] == "prompt-engineering-workbench"
    assert isinstance(project["version"], str)
    assert project["version"]
    package = importlib.import_module(_PACKAGE_PREFIX)
    assert project["version"] == package.__version__
    assert project["requires-python"] == ">=3.12"
    assert isinstance(build_system["requires"], list)
    assert build_system["requires"]
    assert isinstance(build_system["build-backend"], str)
    assert build_system["build-backend"]


def test_console_script_and_runtime_dependency_boundaries() -> None:
    project = _load_pyproject()["project"]
    scripts = project["scripts"]
    dependencies = tuple(dependency.lower() for dependency in project["dependencies"])

    assert scripts == {
        "prompt-engineering-workbench": "prompt_engineering_workbench.cli:main"
    }
    assert any(dependency.startswith("pydantic") for dependency in dependencies)
    assert any(dependency.startswith("openai") for dependency in dependencies)
    assert not any(
        dependency.startswith(("argparse", "click", "typer"))
        for dependency in dependencies
    )


@pytest.mark.parametrize("module_name", _PRODUCTION_MODULES)
def test_production_module_is_importable(module_name: str) -> None:
    before_random_state = random.getstate()
    env_exists_before = (_ROOT / ".env").exists()

    module = importlib.import_module(module_name)

    assert module.__name__ == module_name
    assert random.getstate() == before_random_state
    assert (_ROOT / ".env").exists() is env_exists_before


def test_public_cli_entry_point_is_callable() -> None:
    cli = importlib.import_module(f"{_PACKAGE_PREFIX}.cli")

    assert callable(cli.main)
    assert cli.main.__module__ == f"{_PACKAGE_PREFIX}.cli"


def test_module_entry_exists_without_executing_cli() -> None:
    module_name = f"{_PACKAGE_PREFIX}.__main__"
    spec = importlib.util.find_spec(module_name)

    assert spec is not None
    assert spec.origin is not None
    assert Path(spec.origin).is_file()
