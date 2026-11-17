"""The concurrent-training bench reads LeHami's own speed lines, both ways (rule 31)."""
import pytest

from least_action_wm.run.bench import last_speed

LOG = """[Epoch 0/1] step 50/300 (2.1 it/s)
[Epoch 0/1] step 100/300 (5.8 it/s)
[Epoch 0/1] step 300/300 (6.1 it/s)
[Epoch 0/1] done in 61.0s"""


def test_last_speed_is_the_steady_one():
    assert last_speed(LOG) == 6.1
    assert last_speed("no speed line") is None
    with pytest.raises(AssertionError):  # broken: the first line is the start-up speed, not the steady one
        assert float(LOG.splitlines()[0].split("(")[1].split()[0]) == 6.1
