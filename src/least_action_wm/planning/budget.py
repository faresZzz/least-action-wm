"""Compute counter of the protocol: the unit is one predictor step evaluated, and a backprop step counts two.

`Budget.wrap(objective, n_frames)` counts what really runs: rows x n_frames per call, and twice that again when
autograd actually goes back through the call (a hook on the output), never for a no-grad evaluation.
"""
from __future__ import annotations


class Budget:
    def __init__(self):
        self.steps = 0

    def add(self, n):
        self.steps += n

    def wrap(self, objective, n_frames):
        def counted(u):
            c = objective(u)
            n = u.shape[0] * n_frames
            self.add(n)
            if c.requires_grad:
                c.register_hook(lambda g: self.add(2 * n))  # None keeps the gradient
            return c
        return counted
