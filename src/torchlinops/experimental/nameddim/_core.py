import re
from dataclasses import dataclass
from typing import ClassVar
from warnings import warn

import einops.parsing

__all__ = [
    "AnyDimension",
    "Dimension",
    "DimensionConversionError",
    "EllipsisDimension",
    "dimensions",
    "dims",
]


class DimensionConversionError(ValueError):
    """Raised when a string cannot be converted to a Dimension."""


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
            try:
                next_dim = cls.from_str(token)
            except DimensionConversionError:
                pass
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

    @classmethod
    def from_str(cls, s: str):
        m = cls.regex.fullmatch(s.strip())
        if m:
            name = str(m.group(1))
            prime = len(m.group(2)) > 0
            return cls(name, prime)
        raise DimensionConversionError(
            f"Could not convert string '{s}' into {cls.__name__}"
        )

    def matches(self, other: "Dimension | None") -> bool:
        if not other:
            return False
        return self.name == other.name and self.prime == other.prime

    def adjoint(self):
        return type(self)(self.name, not self.prime)

    def __repr__(self):
        return self.name + ("'" if self.prime else "")

    def __einops_repr__(self):
        return self.name + ("_p" if self.prime else "")

    def __align_repr__(self):
        """For alignment (edit distance algorithm)"""
        return str(self)

    def __align_free_repr__(self):
        """For alignment (edit distance algorithm) with more permissive restrictions."""
        return "?"

    def __format__(self, spec):
        if spec == "einops":
            return self.__einops_repr__()
        if spec == "align":
            return self.__align_repr__()
        if spec == "align_free":
            return self.__align_free_repr__()
        return str(self)


@dataclass(frozen=True)
class AnyDimension(Dimension):
    regex: ClassVar = re.compile(r"\(([A-Za-z0-9_]*)('?)\)")

    def matches(self, other: "Dimension | None") -> bool:
        return other is not None

    def __repr__(self):
        return "(" + super().__repr__() + ")"

    def __einops_repr__(self):
        # Guarantees the identifier neither starts nor ends with underscore
        return "any_" + super().__einops_repr__() + "_any"

    def __align_repr__(self):
        return "?"

    def __align_free_repr__(self):
        return self.__align_repr__()


@dataclass(frozen=True)
class EllipsisDimension(Dimension):
    regex: ClassVar = re.compile(r"([A-Za-z0-9_]*)('?)\.{3}")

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

    def __align_free_repr__(self):
        return self.__align_repr__()
