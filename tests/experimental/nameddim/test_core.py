import pytest

from torchlinops.experimental.nameddim import (
    align,
    dimensions,
    Dimension,
    AnyDimension,
    EllipsisDimension,
    DimensionConversionError,
)


class TestDimension:
    def test_init(self):
        _ = Dimension("A")
        _ = Dimension("dim")

    def test_adjoint(self):
        a = Dimension("A")
        aprime = a.adjoint()
        assert aprime.prime

    def test_matches(self):
        a = Dimension("A")
        a2 = Dimension("A")
        b = Dimension("B")
        assert a.matches(a2)
        assert not a.matches(b)

        assert a.adjoint() != a
        assert a.adjoint() == a2.adjoint()

        assert not a.matches(None)

    def test_repr(self):
        m = Dimension("M")
        mprime = m.adjoint()
        assert repr(m) == "M"
        assert repr(mprime) == "M'"

    def test_einops_repr(self):
        m = Dimension("M")
        assert m.__einops_repr__() == "M"

        mprime = m.adjoint()
        assert mprime.__einops_repr__() == "M_p"

        with pytest.warns(UserWarning, match="einops"):
            _ = Dimension("1")

    def test_format(self):
        A1 = Dimension("A1", prime=True)

        assert format(A1) == "A1'"
        assert format(A1, "einops") == "A1_p"
        assert format(A1, "align") == "A1'"
        assert format(A1, "align_free") == "?"


class TestAnyDimension:
    def test_matches(self):
        _any = AnyDimension("")
        assert _any.matches(Dimension("A"))
        assert _any.matches(Dimension("B"))
        assert _any.matches(AnyDimension(""))
        assert _any.matches(AnyDimension("A"))

    def test_repr(self):
        _any = AnyDimension("")
        assert str(_any) == "()"

        _any = AnyDimension("A")
        assert str(_any) == "(A)"

        _any = AnyDimension("A", prime=True)
        assert str(_any) == "(A')"

    def test_einops_repr(self):
        _any = AnyDimension("")
        assert _any.__einops_repr__() == "any__any"

        _any = AnyDimension("A")
        assert _any.__einops_repr__() == "any_A_any"

        _any = AnyDimension("B", prime=True)
        assert _any.__einops_repr__() == "any_B_p_any"

    def test_align_repr(self):
        _any = AnyDimension("A")
        assert _any.__align_repr__() == "?"

    def test_align_free_repr(self):
        _any = AnyDimension("A")
        assert _any.__align_free_repr__() == "?"


class TestEllipsesDimension:
    def test_matches(self):
        _ellipsis = EllipsisDimension("")
        assert _ellipsis.matches(Dimension("A"))
        assert _ellipsis.matches(AnyDimension("A"))
        assert _ellipsis.matches(None)
        assert _ellipsis.matches(tuple())

        assert _ellipsis.matches(EllipsisDimension("B"))

    def test_repr(self):
        _ellipsis = EllipsisDimension("")
        assert str(_ellipsis) == "..."

        _ellipsis = EllipsisDimension("A")
        assert str(_ellipsis) == "A..."

        _ellipsis = EllipsisDimension("A", prime=True)
        assert str(_ellipsis) == "A'..."

    def test_einops_repr(self):
        _ellipsis = EllipsisDimension("")
        assert _ellipsis.__einops_repr__() == "..."

        _ellipsis = EllipsisDimension("asdf", prime=True)
        assert _ellipsis.__einops_repr__() == "..."

    def test_align_repr(self):
        _ellipsis = EllipsisDimension("asdf", prime=True)
        assert _ellipsis.__align_repr__() == "*"

    def test_align_free_repr(self):
        _ellipsis = EllipsisDimension("asdf", prime=True)
        assert _ellipsis.__align_free_repr__() == "*"


class TestAlignDimensions:
    def test_align_simple(self):
        a = (Dimension("A"), Dimension("B"))
        b = (Dimension("A"), Dimension("B"))
        assignment = align(a, b)
        assert assignment[Dimension("A")] == [Dimension("A")]
        assert assignment.itoi(1) == [1]

    def test_align_ellipsis(self):
        a = (Dimension("A"), Dimension("B"))
        b = (EllipsisDimension(),)
        assignment = align(a, b)
        assert assignment[Dimension("A")] == [EllipsisDimension()]
        assert reversed(assignment).itoi(0) == [0, 1]


def test_dimensions():
    shape = dimensions("A B C")
    assert shape[0] == Dimension("A")

    shape = dimensions("A' B' C'")
    assert shape[1] == Dimension("B", prime=True)

    shape = dimensions("(A') (B)")
    assert shape[0] == AnyDimension("A", prime=True)
    assert shape[1] == AnyDimension("B")

    shape = dimensions("A... B...")
    assert shape[0] == EllipsisDimension("A")
    assert shape[1] == EllipsisDimension("B")

    shape = dimensions("")
    assert shape == ()


def test_any_and_ellipses_with_empty_name():
    shape = dimensions("...")
    assert shape[0] == EllipsisDimension()

    shape = dimensions("()")
    assert shape[0] == AnyDimension()

    shape = dimensions("(_)")
    assert shape[0] == AnyDimension("_")

    shape = dimensions("_...")
    assert shape[0] == EllipsisDimension("_")

    shape = dimensions("foo_bar")
    assert shape[0] == Dimension("foo_bar")


def test_dimensions_anti_examples():
    with pytest.raises(ValueError, match="token"):
        shape = dimensions("A!")
    with pytest.raises(ValueError, match="token"):
        shape = dimensions("-")
    with pytest.raises(ValueError, match="token"):
        shape = dimensions("''''")
    with pytest.raises(ValueError, match="token"):
        shape = dimensions("C..")
    with pytest.raises(ValueError, match="token"):
        shape = dimensions("A'A")


def test_from_str_errors():
    with pytest.raises(DimensionConversionError):
        Dimension.from_str("")
    with pytest.raises(DimensionConversionError):
        AnyDimension.from_str("(A")
    with pytest.raises(DimensionConversionError):
        EllipsisDimension.from_str("B..")
