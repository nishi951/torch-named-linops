import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar
from warnings import warn

import einops.parsing

from ._matching import align


def dimensions(s: str) -> tuple:
    """Parse a whitespace-delimited string of dimensions into a tuple.

    Loosely inspired by sympy's Symbol class and symbols() function
    """
    tokens = s.split()
    output = []
    if len(tokens) == 0:
        return ()
    for token in tokens:
        next_dim = None
        for cls in [Dimension, AnyDimension, EllipsisDimension]:
            m = cls.regex.fullmatch(token)
            if m:
                name = str(m.group(1))
                prime = len(m.group(2)) > 0
                next_dim = cls(name, prime)
                break
        if next_dim is None:
            raise ValueError(
                f"Could not match a Dimension subclass to token '{token}' in input '{s}'"
            )
        output.append(next_dim)
    return tuple(output)


# Shorthand
dims = dimensions


@dataclass(frozen=True)
class Dimension:
    """A symbol representing some number of possibly anonymous dimensions.

    Parameters
    ----------
    name : str
        The base name of the dimension (e.g. ``'A'``, ``'Nx'``).
    prime : bool
        A boolean flag, used for toggling the adjoint dimension name.
    """

    name: str = ""
    prime: bool = False

    regex: ClassVar = re.compile(r"([A-Za-z0-9_]+)('?)")

    def __post_init__(self):
        if not einops.parsing.ParsedExpression.check_axis_name(self.__einops_repr__()):
            warn(
                f"Dimension named '{self.__einops_repr__()}' is not usable as an einops axis."
            )

    def matches(self, other: "Dimension | None") -> bool:
        if not other:
            return False
        return self.name == other.name and self.prime == other.prime

    def adjoint(self):
        return Dimension(self.name, not self.prime)

    def __repr__(self):
        return self.name + ("'" if self.prime else "")

    def __einops_repr__(self):
        return self.name + ("_p" if self.prime else "")

    def __align_repr__(self):
        """For alignment (edit distance algorithm)"""
        return str(self)

    def __format__(self, spec):
        if spec == "einops":
            return self.__einops_repr__()
        if spec == "align":
            return self.__align_repr__()
        return str(self)


@dataclass(frozen=True)
class AnyDimension(Dimension):
    regex: ClassVar = re.compile(r"\(([A-Za-z0-9]+)('?)\)")

    def matches(self, other: "Dimension | None") -> bool:
        return other is not None

    def __repr__(self):
        return "(" + super().__repr__() + ")"

    def __einops_repr__(self):
        # Guarantees the identifier neither starts nor ends with underscore
        return "any_" + super().__einops_repr__() + "_any"

    def __align_repr__(self):
        return "?"


@dataclass(frozen=True)
class EllipsisDimension(Dimension):
    regex: ClassVar = re.compile(r"([A-Za-z0-9]+)('?)\.{3}")

    def __post_init__(self):
        pass  # Bypass check for warning because we have a special einops repr for ellipsis.

    def matches(self, other: "Dimension | None"):
        return True

    def __repr__(self):
        return super().__repr__() + "..."

    def __einops_repr__(self):
        """Note: All EllipsesDimensions are represented as '...'. Therefore, using multiple
        ellipses dimensions in the same einops dimension list is generally not possible"""
        return "..."

    def __align_repr__(self):
        return "*"


@dataclass
class Assignment:
    a: Sequence
    b: Sequence
    a2b: Mapping | None
    a2b_index: Mapping | None
    b2a: Mapping | None
    b2a_index: Mapping | None

    def __reversed__(self):
        return type(self)(
            self.b, self.a, self.b2a, self.b2a_index, self.a2b, self.a2b_index
        )

    def __getitem__(self, ai) -> list | None:
        """element of a -> list of elements of b"""
        if self.a2b is None:
            return None
        return self.a2b.get(ai, [])

    def itoi(self, i) -> list[int] | None:
        """index into a -> list of indices into b"""
        if self.a2b_index is None:
            return None
        return self.a2b_index.get(i, [])


def align_dimensions(a, b) -> Assignment:
    a_with_wildcards = [format(ai, "align") for ai in a]
    b_with_wildcards = [format(bi, "align") for bi in b]
    a2b_index, b2a_index = align(a_with_wildcards, b_with_wildcards)
    a2b = _indexmap2valuemap(a, b, a2b_index)
    b2a = _indexmap2valuemap(b, a, b2a_index)
    return Assignment(a, b, a2b, a2b_index, b2a, b2a_index)


def _indexmap2valuemap(a, b, a2b_index) -> Mapping | None:
    """Convert the index mapping to a mapping between actual values.

    Returns
    -------
    Mapping | None
        The mapping from values in `a` to values in `b`, or None if a consistent mapping isn't possible.
    """
    a2b = {}
    for i, ai in enumerate(a):
        bis = [b[j] for j in a2b_index[i]]
        if ai in a2b and a2b[ai] != bis:
            return None  # Fail to match
        elif ai not in a2b:
            a2b[ai] = bis
    return a2b
