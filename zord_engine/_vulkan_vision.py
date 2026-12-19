"""Vulkan projection adapter shared by the NumPy vision towers."""
from ._vulkan_common import DenseLinear
from .vulkan_backend import VulkanBackend


class VisionProjections:
    def __init__(self, backend=None):
        self.backend = VulkanBackend() if backend is None else backend
        self._packed = {}

    def linear(self, name, x, weight):
        projection = self._packed.get(name)
        if projection is None:
            # Float32 inputs use BF16 limbs, rather than silently rounding
            # vision F32/F16 weights to the nearest single BF16 value.
            projection = self._packed[name] = DenseLinear.from_array(weight)
        return projection.project(self.backend, x)
