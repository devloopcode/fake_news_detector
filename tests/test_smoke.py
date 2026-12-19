"""Smoke test: the package imports and the core libraries are installed."""

import importlib


def test_package_imports() -> None:
    import fake_news

    assert fake_news.__version__


def test_core_dependencies_installed() -> None:
    for name in ["numpy", "pandas", "sklearn", "matplotlib", "yaml"]:
        importlib.import_module(name)
