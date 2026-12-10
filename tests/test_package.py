from importlib import import_module

import waveleet


def test_package_has_version():
    assert waveleet.__version__ == "0.1.0"


def test_planned_modules_are_importable():
    modules = (
        "format",
        "spatial",
        "bitplane",
        "temporal",
        "rate_control",
        "metrics",
        "synthetic",
    )

    for module in modules:
        import_module(f"waveleet.{module}")

    for module in modules:
        import_module(f"waveleet.core.{module}")


def test_application_layers_are_importable():
    for module in ("waveleet.cli", "waveleet.gui", "waveleet.app"):
        import_module(module)
