import importlib

import pytest


@pytest.mark.parametrize("sub", ["envs", "data", "models", "planning", "optimum", "metrics", "run"])
def test_subpackages_import(sub):
    importlib.import_module(f"least_action_wm.{sub}")
