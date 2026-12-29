from collections.abc import Mapping
from copy import deepcopy
from warnings import warn

from ._core import Dimension, EllipsisDimension, dimensions
from ._matching import align
from .multi_collection import MultiCollection

__all__ = ["Shape"]


class Shape:
    """The shape of a NamedLinop."""

    def __init__(
        self,
        ishape: str | tuple[Dimension, ...] | None = None,
        oshape: str | tuple[Dimension, ...] | None = None,
        **other_shapes,
    ):
        """
        Notes
        -----
        Auto-converts ishape and oshape from str with `dimensions`, but does NOT autoconvert
        anything in `other_shapes`
        """
        self.collection: MultiCollection[Dimension] = MultiCollection(Dimension)
        if isinstance(ishape, str):
            ishape = dimensions(ishape)
        if isinstance(oshape, str):
            oshape = dimensions(oshape)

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

    @ishape.setter
    def ishape(self, new_ishape):
        self.update("ishape", new_ishape)

    @property
    def oshape(self) -> tuple[Dimension, ...]:
        return self.collection["oshape"]

    @oshape.setter
    def oshape(self, new_oshape):
        self.update("oshape", new_oshape)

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

    def update(self, key, new_value):
        if key not in self.collection:
            raise KeyError(f"Shape key {key} not found in Shape `{self}`")

        orig_value = self.collection[key]
        if not (
            isinstance(orig_value, type(new_value))
            or isinstance(new_value, type(orig_value))
        ):
            raise TypeError(
                f"Must update with similarly-typed object but got orig: {type(orig_value)} and new: {type(new_value)}"
            )

        if isinstance(new_value, (tuple, list)):
            self.align_and_update_shape(orig_value, new_value)
        elif isinstance(new_value, Dimension):
            self.collection.update_value(orig_value, new_value)
        else:
            raise NotImplementedError(
                f"shape.update not yet implemented for new_value type {type(new_value)}"
            )

    def align_and_update_shape(
        self, orig_value: tuple[Dimension, ...], new_value: tuple[Dimension, ...]
    ):
        assignment = align(orig_value, new_value, fspec="align_free")
        a2b = assignment.a2b
        b2a = assignment.b2a

        if orig_value and not a2b:
            raise RuntimeError(
                f"Could not construct forward mapping when aligning {orig_value} and {new_value}"
            )
        if any(isinstance(bi, EllipsisDimension) for bi in new_value):
            if b2a is None:
                warn(
                    f"Ellipses without reverse mapping found for align({orig_value}, {new_value}). This may lead to unexpected shape behavior."
                )

            else:
                a2b = self._prune_multiple_ellipsis_assignment_from_a2b(a2b, b2a)

        self.collection.update_all_values(a2b)

    def _prune_multiple_ellipsis_assignment_from_a2b(self, a2b, b2a):
        for bi in b2a:
            if isinstance(bi, EllipsisDimension):
                keep = b2a[bi]
                if len(keep) > 0:
                    keep = keep[0]
                    for ai in set(b2a[bi]):
                        if ai != keep:
                            a2b[ai] = []
        return a2b

    def adjoint(self):
        coll = deepcopy(self.collection)
        # Note: I think you could actually leave out both if statements
        # Because dims in both ishape and oshape will double-update.
        remap = {}
        for dim in set(self.ishape):
            if dim not in self.oshape:
                remap[dim] = [dim.adjoint()]
        for dim in set(self.oshape):
            if dim not in self.ishape:
                remap[dim] = [dim.adjoint()]
        coll.update_all_values(remap)
        return type(self)(coll["oshape"], coll["ishape"], **self._other_shapes(coll))

    def normal(self):
        coll = deepcopy(self.collection)
        remap = {}
        for dim in set(self.ishape):
            if dim not in self.oshape:
                remap[dim] = [dim.adjoint()]
        coll.update_all_values(remap)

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
