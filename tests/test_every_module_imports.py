"""Every module of cerberqml imports without error (catches leftover names after renames)."""
import importlib
import pkgutil

import pytest

import cerberqml

MODULE_NAMES = [module.name for module in pkgutil.walk_packages(cerberqml.__path__, prefix="cerberqml.")]


def test_package_has_modules():
    assert len(MODULE_NAMES) >= 10


@pytest.mark.parametrize("module_name", MODULE_NAMES)
def test_module_imports(module_name):
    importlib.import_module(module_name)
