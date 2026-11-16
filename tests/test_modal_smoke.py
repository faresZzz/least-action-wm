"""Vérification du test GPU Modal (tâche 9). Chaque contrôle passe sur le cas normal et échoue sur un cas faux
(règle 31) : un contrôle qui laisserait tout passer ne prouverait pas que le GPU est là."""
import importlib.util
import pathlib

import pytest

pytest.importorskip("modal")
spec = importlib.util.spec_from_file_location("modal_smoke", pathlib.Path(__file__).parents[1] / "scripts/modal_smoke.py")
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_check_gpu_reads_the_card_name():
    assert smoke.check_gpu("Tesla T4, 15360 MiB\n") == "Tesla T4"


@pytest.mark.parametrize("bad", ["", "   \n", ",\n"])
def test_check_gpu_rejects_a_container_without_gpu(bad):
    with pytest.raises(RuntimeError):
        smoke.check_gpu(bad)


def test_smoke_asks_for_a_cheap_gpu():
    assert smoke.GPU in smoke.CHEAP_GPUS
    assert "H100" not in smoke.CHEAP_GPUS  # cas faux : un GPU de plusieurs dollars/heure ne doit pas passer
