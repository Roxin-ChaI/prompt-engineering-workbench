import prompt_engineering_workbench


def test_package_metadata() -> None:
    assert prompt_engineering_workbench.__version__ == "0.1.0"
    assert prompt_engineering_workbench.__all__ == ["__version__"]
