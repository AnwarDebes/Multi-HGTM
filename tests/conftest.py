import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _cuda_available():
    try:
        import pycuda.driver as cuda
        cuda.init()
        return cuda.Device.count() > 0
    except Exception:
        return False


CUDA = _cuda_available()

requires_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device + HGTM")
