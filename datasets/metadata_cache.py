"""Bound native ABC metadata caches independently in each loader process."""

import sys
from collections import OrderedDict
from collections.abc import MutableMapping
from pathlib import Path


def _metadata_bytes(value):
    """Estimate retained bytes for JSON labels and video keyframe sets."""
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(_metadata_bytes(key) + _metadata_bytes(item) for key, item in value.items())
    elif isinstance(value, (set, frozenset)):
        size += sum(sys.getsizeof(item) for item in value)
    elif isinstance(value, Path):
        size += sys.getsizeof(str(value))
    return size


class MetadataCache(MutableMapping):
    """Evict least recently used episodes to bound estimated retained metadata bytes.

    A single oversized episode is retained until the next insertion because native ABC reads a newly
    inserted value back from the mapping immediately. The budget excludes temporary JSON parsing allocations.
    """

    def __init__(self, max_bytes):
        """Create an empty cache with the given byte budget."""
        self.max_bytes = max_bytes
        self.current_bytes = 0
        self.entries = OrderedDict()

    def __getitem__(self, key):
        """Return metadata and mark the episode recently used."""
        value, _ = self.entries[key]
        self.entries.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        """Store metadata, evicting older episodes when the budget is exceeded."""
        if key in self.entries:
            del self[key]
        # Include a conservative allowance for mapping entries and accounting objects.
        size = _metadata_bytes(key) + _metadata_bytes(value) + 256
        self.entries[key] = (value, size)
        self.current_bytes += size
        while self.current_bytes > self.max_bytes and len(self.entries) > 1:
            _, (_, removed_bytes) = self.entries.popitem(last=False)
            self.current_bytes -= removed_bytes

    def __delitem__(self, key):
        """Remove an episode and its accounted bytes."""
        _, size = self.entries.pop(key)
        self.current_bytes -= size

    def __iter__(self):
        """Iterate episode keys from least to most recently used."""
        return iter(self.entries)

    def __len__(self):
        """Return the number of retained episodes."""
        return len(self.entries)


def bound_metadata_caches(dataset):
    """Share bounded label caches across a process's mixture components and bound its video cache."""
    from abc_minimal import dataloader
    from torch.utils.data import Subset

    subtask_cache = MetadataCache(64 * 1024**2)
    operator_cache = MetadataCache(4 * 1024**2)

    def install(component):
        if isinstance(component, Subset):
            install(component.dataset)
        elif isinstance(component, dataloader.MixtureDataset):
            for child in component.components:
                install(child)
        else:
            component._subtask_cache = subtask_cache
            component._operator_cache = operator_cache

    install(dataset)
    dataloader._KEYFRAME_CACHE = MetadataCache(8 * 1024**2)


def initialize_metadata_caches(worker_id):
    """Install caches inside a spawned loader worker before its first sample."""
    from torch.utils.data import get_worker_info

    bound_metadata_caches(get_worker_info().dataset)
