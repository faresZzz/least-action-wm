import importlib

import pytest


@pytest.mark.parametrize("sub", ["envs", "data", "models", "planning", "optimum", "metrics", "run"])
def test_subpackages_import(sub):
    importlib.import_module(f"least_action_wm.{sub}")


def test_import_check_catches_a_missing_subpackage():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("least_action_wm.does_not_exist")
