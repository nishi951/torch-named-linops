from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Generic, TypeVar

T = TypeVar("T")

__all__ = ["IndexedSet", "MultiCollection"]


class IndexedSet:
    def __init__(self, iterable=()):
        self._items = []
        self._index_map = {}
        for item in iterable:
            self.add(item)

    def add(self, item) -> int:
        if item not in self._index_map:
            self._index_map[item] = len(self._items)
            self._items.append(item)
            return len(self._items) - 1
        return self._index_map[item]

    def extend(self, items: Iterable) -> list[int]:
        """Convenience function for adding several items at once."""
        return [self.add(item) for item in items]

    def index(self, item) -> int:
        return self._index_map[item]  # O(1) reverse lookup

    def delete(self, item) -> int | None:
        """Removes an item in O(1) time.

        Returns
        -------
        int | None
            If the item is not in the set, returns None
            Otherwise, returns the index of the item removed from the set
        """
        if item not in self._index_map:
            return

        # 1. Get the index of the item to remove and the last item in the list
        idx_to_remove = self._index_map[item]
        last_item = self._items[-1]

        # 2. Move the last item into the slot of the item being removed
        self._items[idx_to_remove] = last_item
        self._index_map[last_item] = idx_to_remove

        # 3. Clean up the trailing element and remove the target from the map
        self._items.pop()
        del self._index_map[item]

        return idx_to_remove

    def __getitem__(self, idx):
        return self._items[idx]  # O(1) index-based lookup

    def __iter__(self):
        return iter(self._items)

    def __contains__(self, item):
        return item in self._index_map  # O(1) membership check

    def __len__(self):
        return len(self._items)

    def __repr__(self):
        return f"IndexedSet({self._items})"

    def __eq__(self, other):
        if not isinstance(other, type(self)):
            return False
        return self._items == other._items


@dataclass
class MultiCollection(Generic[T]):
    value_type: type[T]
    index: dict = field(default_factory=dict)
    values: IndexedSet = field(default_factory=IndexedSet)
    used_by: defaultdict = field(default_factory=lambda: defaultdict(set))

    def add(self, key: str, data: tuple | list | Mapping | T):
        """Add a new key -> value mapping to the index."""
        if key in self.index:
            raise ValueError(f"{key} already in index of shape: {self}")
        if isinstance(data, (tuple, list)):
            self._add_sequence(key, data)
        elif isinstance(data, Mapping):
            self._add_mapping(key, data)
        elif isinstance(data, self.value_type):
            self._add_value(key, data)
        else:
            raise TypeError(
                f"{self} expected type `{self.value_type.__name__}` but found type `{type(data).__name__}` instead."
            )

    def _add_value(self, key: str, data: T):
        self._add_all_values_for_key(key, [data])
        self.index[key] = self.values.index(data)

    def _add_sequence(self, key: str, data: tuple | list):
        self._add_all_values_for_key(key, data)
        self.index[key] = type(data)(self.values.index(d) for d in data)

    def _add_mapping(self, key, data):
        self._add_all_values_for_key(key, data)
        self.index[key] = {self.values.index(d): v for d, v in data.items()}

    def _add_all_values_for_key(self, key, data: Iterable):
        for d in data:
            if not isinstance(d, self.value_type):
                raise TypeError(
                    f"{self} expected type `{self.value_type.__name__}` but found type `{type(d)}` in {data} instead."
                )
        for d in data:
            i = self.values.add(d)
            self.used_by[i].add(key)

    def update_value(self, value, new_value):
        """Update a single value with another single value."""
        if value not in self.values:
            raise KeyError(
                f"Attempted to replace {value} with {new_value} but was not found in {self.values}"
            )
        if value == new_value:
            return
        if isinstance(new_value, (tuple, list)):
            raise TypeError(
                f"Cannot update singleton value {value} with list of new values {new_value}"
            )
        self.update_value_with_values(value, [new_value])

    def update_value_with_values(self, value, new_values: list):
        """Update a single value with a list of values."""
        self.update_all_values({value: new_values})

    def update_all_values(self, value_map: Mapping[T, list[T]]):
        """Update several values atomically, mapping each to a list of values."""
        all_old_values = set()
        all_new_values = set()
        old_index2new_values = {self.values.index(value): [] for value in value_map}
        for value, new_value_list in value_map.items():
            if value not in self.values:
                raise KeyError(
                    f"Attempted to replace {value} with {new_value_list} but was not found in {self.values}"
                )
            all_old_values.add(value)
            for new_value in new_value_list:
                if not isinstance(new_value, self.value_type):
                    raise TypeError(
                        f"{self} expected type `{self.value_type.__name__}` but found type `{type(new_value).__name__}` instead in {value_map}"
                    )
                all_new_values.add(new_value)
                old_index2new_values[self.values.index(value)].append(new_value)

        # 1. Add the new_value(s). Does not change any existing indices.
        to_add = all_new_values - all_old_values
        self.values.extend(to_add)

        # 2. Set the new indices, but use negative indices as placeholders
        # This prevents them from being updated multiple times
        negatives_used = set()
        for old_index, new_values in old_index2new_values.items():
            # Use negative values as placeholders
            new_idxs = [
                self.values.index(new_value) - len(self.values)
                for new_value in new_values
            ]
            self._update_multiple_idxs(old_index, new_idxs)
            negatives_used.update(new_idxs)

        # 3. Flip all negative indices back to positive.
        for neg in negatives_used:
            self._update_multiple_idxs(neg, [neg + len(self.values)])

        # 4. Clean up by deleting values that are for sure going away
        to_delete = all_old_values - all_new_values
        for value in to_delete:
            old_idx = self.values.delete(value)
            deleted_idx = len(self.values)  # self.values got shorter by 1
            # 5. if any index was has changed, swap it with the old one
            if old_idx != deleted_idx:
                self._swap_idxs(old_idx, deleted_idx)

    def _swap_idxs(self, idx1, idx2):
        """Update all usages of `idx1` to be `idx2` and vice versa."""
        temp_idx = -1
        # idx2 -> temp
        self._update_multiple_idxs(idx2, [temp_idx])
        # idx1 -> idx2
        self._update_multiple_idxs(idx1, [idx2])
        # temp -> idx1
        self._update_multiple_idxs(temp_idx, [idx1])

    def _update_multiple_idxs(self, idx, new_idxs):
        """Update all locations where `idx` is used to contain `new_idxs` instead.

        Parameters
        ----------
        idx : int
        new_idxs : list[int]

        """
        keys = self.used_by[idx]
        del self.used_by[idx]
        for key in keys:
            data = self.index[key]
            if isinstance(data, (tuple, list)):
                self._update_multiple_sequence(key, data, idx, new_idxs)
            elif isinstance(data, Mapping):
                self._update_multiple_mapping(key, data, idx, new_idxs)
            elif isinstance(data, int):
                self._update_multiple_value(key, data, idx, new_idxs)
            else:
                raise TypeError(f"Unknown type {type(data)}")
            for i in new_idxs:
                self.used_by[i].add(key)

    def _update_multiple_value(self, key, _data: type[T], _idx, new_idxs):
        if len(new_idxs) == 1:
            self.index[key] = new_idxs[0]
        elif len(new_idxs) == 0:
            del self.index[key]
        else:
            self.index[key] = new_idxs

    def _update_multiple_sequence(self, key, data: list | tuple, idx, new_idxs):
        orig_type = type(data)
        data = list(data)
        for i in reversed(range(len(data))):
            # Reverse order because data may get longer
            if data[i] == idx:
                data[i : i + 1] = new_idxs
        self.index[key] = orig_type(data)

    def _update_multiple_mapping(self, key, data: dict, idx, new_idxs):
        assert idx in data, f"Could not find desired update key {idx} in {data}."
        old_val = data.pop(idx)
        for new_idx in new_idxs:
            data[new_idx] = old_val
        self.index[key] = data

    def __getitem__(self, key):
        """Given a key, return the associated object with values resolved."""
        data = self.index[key]
        if isinstance(data, Mapping):
            return {self.values[k]: v for k, v in data.items()}
        elif isinstance(data, (tuple, list)):
            return type(data)(self.values[i] for i in self.index[key])
        return self.values[self.index[key]]

    def __contains__(self, key):
        return key in self.index

    def keys(self):
        return self.index.keys()

    def __repr__(self):
        return (
            str(type(self).__name__)
            + "["
            + str(self.value_type.__name__)
            + "]("
            + ", ".join(f"{key}={self[key]}" for key in self.index)
            + ")"
        )
