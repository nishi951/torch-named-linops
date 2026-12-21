from dataclasses import dataclass
from warnings import warn

import einops.parsing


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

    def matches(self, other: "Dimension | None"):
        if other is None:
            return False
        return self.name == other.name

    def adjoint(self):
        return Dimension(self.name, not self.prime)

    def __repr__(self):
        return self.name + ("'" if self.prime else "")

    def __einops_repr__(self):
        return self.name + ("_p" if self.prime else "")

    def __format__(self, spec):
        if spec == "einops":
            return self.__einops_repr__()
        return str(self)


@dataclass
class AnyDimension(Dimension):
    def matches(self, other: "Dimension | None"):
        return other is not None

    def __repr__(self):
        return "(" + super().__repr__() + ")"

    def __einops_repr__(self):
        return "any_" + super().__einops_repr__() + "_any"


# @dataclass(slots=True, frozen=True)
# class EllipsisDimension(Dimension):
#     def match(self, other: "NamedDimension" | None):
#         return True

# ANY = AnyDimension("")
# ELLIPSIS = EllipsisDimension("")


class Shape(tuple[Dimension]):
    def match(self, other): ...
