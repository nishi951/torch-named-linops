from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field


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

    def index(self, item) -> int:
        return self._index_map[item]  # O(1) reverse lookup

    def delete(self, item) -> bool:
        """Removes an item in O(1) time. Returns True if removed, False if not found."""
        if item not in self._index_map:
            return False

        # 1. Get the index of the item to remove and the last item in the list
        idx_to_remove = self._index_map[item]
        last_item = self._items[-1]

        # 2. Move the last item into the slot of the item being removed
        self._items[idx_to_remove] = last_item
        self._index_map[last_item] = idx_to_remove

        # 3. Clean up the trailing element and remove the target from the map
        self._items.pop()
        del self._index_map[item]

        return True

    def __getitem__(self, idx):
        return self._items[idx]  # O(1) index-based lookup

    def __setitem__(self, idx, value):
        self._items[idx] = value

    def __contains__(self, item):
        return item in self._index_map  # O(1) membership check

    def __len__(self):
        return len(self._items)

    def __repr__(self):
        return f"IndexedSet({self._items})"


@dataclass
class MultiCollection[T]:
    value_type: type[T]
    index: dict = field(default_factory=dict)
    values: IndexedSet = field(default_factory=IndexedSet)
    used_by: defaultdict = field(default_factory=lambda: defaultdict(set))

    def add(self, key: str, data: tuple | list | Mapping | type[T]):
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
            raise TypeError(f"Unknown type {type(data)}")

    def _add_value(self, key: str, data):
        i = self.values.add(data)
        self.index[key] = i
        self.used_by[i].add(key)

    def _add_sequence(self, key: str, data: tuple | list):
        for d in data:
            i = self.values.add(d)
            self.used_by[i].add(key)
        self.index[key] = type(data)(self.values.index(d) for d in data)

    def _add_mapping(self, key, data):
        for d in data:
            i = self.values.add(d)
            self.used_by[i].add(key)
        self.index[key] = {self.values.index(d): v for d, v in data.items()}

    def update(self, value, new_value):
        if value not in self.values:
            raise ValueError(
                f"Attempted to replace {value} with {new_value} but {value} not found in {self.values}"
            )
        if isinstance(new_value, (tuple, list)):
            if len(new_value) > 1:
                self._update_multiple(value, new_value)
            elif len(new_value) == 1:
                self._update_inplace(value, new_value[0])
            else:
                raise ValueError(
                    f"Cannot update value {value} with length-zero sequence."
                )
        else:
            self._update_inplace(value, new_value)

    def _update_inplace(self, value, new_value):
        """Leverages the indexing to avoid effort."""
        i = self.values.index(value)
        self.values[i] = new_value  # in-place replacement

    def _update_multiple(self, value, new_values):
        idx = self.values.index(value)
        new_idxs = [self.values.add(new_value) for new_value in new_values]
        for key in self.used_by[idx]:
            data = self.index[key]
            if isinstance(data, (tuple, list)):
                self._update_multiple_sequence(key, data, idx, new_idxs)
            elif isinstance(data, Mapping):
                self._update_multiple_mapping(key, data, idx, new_idxs)
            elif isinstance(data, self.value_type):
                self._update_multiple_value(key, data, idx, new_idxs)
            else:
                raise TypeError(f"Unknown type {type(data)}")

    def _update_multiple_value(self, key, _data: type[T], _idx, new_idxs):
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
        elif isinstance(data, tuple):
            return tuple(self.values[i] for i in self.index[key])
        return self.values[self.index[key]]
