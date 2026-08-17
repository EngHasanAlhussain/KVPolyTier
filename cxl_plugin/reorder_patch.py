"""Reorders LMCache's StorageManager backend chain so a dynamically loaded
CXL tier sits between LocalCPUBackend (DRAM) and LocalDiskBackend (NVMe).

LMCache's CreateStorageBackends() hierarchy is hardcoded: LocalCPUBackend,
then LocalDiskBackend, then dynamically-loaded storage_plugins (see
lmcache/v1/storage_backend/__init__.py). That means a plugin like our
CxlBackend always lands *after* LocalDiskBackend in the OrderedDict, so a
lookup miss on local_cpu would check slow NVMe disk before CXL. This patch
reorders storage_backends immediately after creation to enforce
LocalCPUBackend -> cxl -> LocalDiskBackend -> (anything else).
"""
from collections import OrderedDict

from lmcache.logging import init_logger
from lmcache.v1.storage_backend.storage_manager import StorageManager

logger = init_logger(__name__)

_DESIRED_ORDER = ["LocalCPUBackend", "cxl", "LocalDiskBackend"]

_orig_create_backends = StorageManager.create_backends


def _patched_create_backends(self):
    result = _orig_create_backends(self)

    reordered = OrderedDict()
    for name in _DESIRED_ORDER:
        if name in self.storage_backends:
            reordered[name] = self.storage_backends.pop(name)
    reordered.update(self.storage_backends)
    self.storage_backends = reordered

    logger.info(
        "cxl-tiering: reordered storage_backends -> %s",
        list(self.storage_backends.keys()),
    )
    return result


StorageManager.create_backends = _patched_create_backends
