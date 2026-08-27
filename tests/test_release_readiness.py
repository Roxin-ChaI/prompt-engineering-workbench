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
_RELEASE_FILES = (
    "README.md",
    "README.zh-CN.md",
    "LICENSE",
    "CHANGELOG.md",
)
_KEYWORDS = {
    "prompt-engineering",
    "agent",
    "tool-calling",
    "deepseek",
    "ablation",
    "evaluation",
}
_REQUIRED_CLASSIFIERS = {
    "Development Status :: 3 - Alpha",
    "License :: OSI Approved :: Apache Software License",
    "Programming Language :: Python :: 3.12",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
}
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
    assert project["version"] == "0.2.0"
    package = importlib.import_module(_PACKAGE_PREFIX)
    assert project["version"] == package.__version__
    assert project["readme"] == "README.md"
    assert project["license"] == "Apache-2.0"
    assert project["license-files"] == ["LICENSE"]
    assert project["requires-python"] == ">=3.12"
    assert set(project["keywords"]) == _KEYWORDS
    assert set(project["classifiers"]) >= _REQUIRED_CLASSIFIERS
    assert isinstance(build_system["requires"], list)
    assert build_system["requires"]
    assert isinstance(build_system["build-backend"], str)
    assert build_system["build-backend"]


def test_release_document_files_and_license() -> None:
    for relative_path in _RELEASE_FILES:
        assert (_ROOT / relative_path).is_file()

    license_text = (_ROOT / "LICENSE").read_text(encoding="utf-8")

    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text
    assert "APPENDIX: How to apply the Apache License to your work." in license_text
    assert "END OF TERMS AND CONDITIONS" in license_text


def test_release_readmes_have_stable_public_markers() -> None:
    english = (_ROOT / "README.md").read_text(encoding="utf-8")
    chinese = (_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")

    assert "[简体中文](README.zh-CN.md)" in english
    assert "[English](README.md)" in chinese
    for content in (english, chinese):
        assert "0.2.0" in content
        assert "report" in content
        assert "--confirm-live-api" in content
        assert "Apache License" in content
    assert "independent reimplementation" in english
    assert "独立重实现" in chinese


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
