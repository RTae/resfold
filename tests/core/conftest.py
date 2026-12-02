"""Fixtures that the core tests of several folders share."""

import pytest


@pytest.fixture
def fake_page_lock(monkeypatch):
    """``HostTensor.pin`` without CUDA, for the CPU tests of a tensor that a placement puts in page-locked memory: it
    sets ``registered_bytes`` to the tensor's bytes, as a real lock does, and records the tensor. A real lock fails
    without CUDA (``host_grid.HostTensor.pin``). Returns the list of the tensors that it locked."""
    from src.runtime.host_grid import HostTensor

    locked = []

    def pin(self, flags=None):
        if self.data is None:
            raise RuntimeError(f"the {self._kind} is closed")
        self.registered_bytes = self.nbytes
        locked.append(self)

    monkeypatch.setattr(HostTensor, "pin", pin)
    return locked
