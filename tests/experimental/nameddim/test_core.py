import pytest

from torchlinops.experimental.nameddim import Dimension, AnyDimension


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

        assert format(A1, "einops") == "A1_p"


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
