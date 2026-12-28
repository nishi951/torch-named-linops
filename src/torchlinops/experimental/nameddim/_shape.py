from collections.abc import Mapping
from copy import deepcopy

from ._core import Dimension, EllipsisDimension
from .multi_collection import MultiCollection


class Shape:
    """The shape of a NamedLinop."""

    def __init__(
        self,
        ishape: tuple[Dimension, ...] | None = None,
        oshape: tuple[Dimension, ...] | None = None,
        **other_shapes,
    ):
        self.collection: MultiCollection[Dimension] = MultiCollection(Dimension)

        if oshape is None:
            if ishape is None:
                oshape = (EllipsisDimension(),)
            else:
                oshape = ishape
        if ishape is None:
            ishape = (EllipsisDimension(),)

        self.collection.add("ishape", ishape)
        self.collection.add("oshape", oshape)
        for k, v in other_shapes.items():
            self.collection.add(k, v)

    @property
    def ishape(self) -> tuple[Dimension, ...]:
        return self.collection["ishape"]

    @property
    def oshape(self) -> tuple[Dimension, ...]:
        return self.collection["oshape"]

    @property
    def other_shapes(self) -> dict:
        return self._other_shapes(self.collection)

    @staticmethod
    def _other_shapes(collection: MultiCollection):
        return {
            k: collection[k]
            for k in collection.keys()  # noqa: SIM118
            if k not in ("ishape", "oshape")
        }

    def adjoint(self):
        coll = deepcopy(self.collection)
        # Note: I think you could actually leave out both if statements
        # Because dims in both ishape and oshape will double-update.
        for dim in self.ishape:
            if dim not in self.oshape:
                coll.update_value(dim, dim.adjoint())
        for dim in self.oshape:
            if dim not in self.ishape:
                coll.update_value(dim, dim.adjoint())
        return type(self)(coll["oshape"], coll["ishape"], **self._other_shapes(coll))

    def normal(self):
        coll = deepcopy(self.collection)
        for dim in self.ishape:
            if dim not in self.oshape:
                coll.update_value(dim, dim.adjoint())

        # Combine other shapes by name
        # TODO: This is dubious, might need some fixing in the future.
        other_shapes = {}
        for key, value in self.other_shapes.items():
            if isinstance(value, Mapping):
                # Combine key sets
                other_shapes[key] = {**value, **self._other_shapes(coll)[key]}
            elif isinstance(value, (tuple, list, Dimension)):
                # Keep only the first key
                other_shapes[key] = value
            else:
                raise TypeError(
                    f"Invalid type `{type(value)}` found at key {key} for shape {value}."
                )

        return type(self)(self.ishape, coll["ishape"], **other_shapes)

    @property
    def H(self):
        return self.adjoint()

    @property
    def N(self):
        return self.normal()

    def __getitem__(self, key):
        return self.collection[key]

    def __repr__(self):
        return f"{self.ishape} -> {self.oshape}"

    def __eq__(self, other):
        if not isinstance(other, type(self)):
            return False
        return (
            self.ishape == other.ishape
            and self.oshape == other.oshape
            and self.other_shapes == other.other_shapes
        )
