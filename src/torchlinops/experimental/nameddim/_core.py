from dataclasses import dataclass
from warnings import warn

import einops.parsing

from ._matching import align


@dataclass
class Dimension:
    """A symbol representing some number of possibly anonymous dimensions.

    Parameters
    ----------
    name : str
        The base name of the dimension (e.g. ``'A'``, ``'Nx'``).
    prime : bool
        A boolean flag corresponding for the adjoint dimension.
    """

    name: str = ""
    prime: bool = False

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


@dataclass
class AnyDimension(Dimension):
    def matches(self, other: "Dimension | None") -> bool:
        return other is not None

    def __repr__(self):
        return "(" + super().__repr__() + ")"

    def __einops_repr__(self):
        # Guarantees the identifier neither starts nor ends with underscore
        return "any_" + super().__einops_repr__() + "_any"

    def __align_repr__(self):
        return "?"


@dataclass
class EllipsisDimension(Dimension):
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


def align_dimensions(a, b):
    a_with_wildcards = [format(ai, "align") for ai in a]
    b_with_wildcards = [format(bi, "align") for bi in b]
    a2b_index, b2a_index = align(a_with_wildcards, b_with_wildcards)
    a2b = _indexmap2valuemap(a, b, a2b_index)
    b2a = _indexmap2valuemap(b, a, b2a_index)
    return a2b, b2a


def _indexmap2valuemap(a, b, a2b_index):
    a2b = {}
    for i, ai in enumerate(a):
        bis = [b[j] for j in a2b_index[i]]
        if ai in a2b and a2b[ai] != bis:
            return None  # Fail to match
        elif ai not in a2b:
            a2b[ai] = bis
    return a2b
