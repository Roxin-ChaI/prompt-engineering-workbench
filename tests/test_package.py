import prompt_engineering_workbench


def test_package_metadata() -> None:
    assert prompt_engineering_workbench.__version__ == "0.1.0"
    assert prompt_engineering_workbench.__all__[-1] == "__version__"
    assert prompt_engineering_workbench.__all__[:-1] == sorted(
        prompt_engineering_workbench.__all__[:-1]
    )
