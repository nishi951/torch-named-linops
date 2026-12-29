import pytest
from torchlinops.experimental.nameddim import (
    Shape,
    dimensions,
    Dimension,
    EllipsisDimension,
    AnyDimension,
)


class TestShape:
    def test_init(self):
        shape = Shape()

    def test_adjoint_basic(self):
        # Basic
        shape = Shape(
            dimensions("A B C"),
            dimensions("D E F"),
            another_shape={Dimension("A"): 3, Dimension("E"): 4},
        )
        shapeH = shape.H
        # Original shape remains unchanged
        assert shape.ishape == dimensions("A B C")
        assert shape.oshape == dimensions("D E F")
        assert shape.other_shapes["another_shape"] == {
            Dimension("A"): 3,
            Dimension("E"): 4,
        }

        assert shapeH.ishape == dimensions("D' E' F'")
        assert shapeH.oshape == dimensions("A' B' C'")
        assert shapeH.other_shapes["another_shape"] == {
            Dimension("A", prime=True): 3,
            Dimension("E", prime=True): 4,
        }

        assert shape["ishape"] == shape.ishape
        assert str(shape.ishape) in str(shape) and str(shape.oshape) in str(shape)
        assert shape != "A B C"
        assert shape != ("A", "B", "C")

    def test_adjoint_repeated_dims(self):
        shape = Shape("A A", "B B")
        assert shape.H.ishape == dimensions("B' B'")
        assert shape.H.oshape == dimensions("A' A'")

    def test_adjoint_diagonal(self):
        # Diagonal
        shape = Shape(dimensions("A B C"))
        shapeH = shape.H

        assert shape.ishape == dimensions("A B C")
        assert shape.oshape == shape.ishape

        assert shapeH.ishape == dimensions("A B C")
        assert shapeH.oshape == shapeH.ishape

    def test_adjoint_wildcard_shape(self):
        shapeH = Shape(dimensions("A B"), dimensions("...")).H
        assert isinstance(shapeH.ishape[0], EllipsisDimension)
        assert shapeH.ishape[0].prime

    def test_adjoint_wildcard_both_sides(self):
        assert Shape("A", "A'").H.oshape == dimensions("A'")
        assert Shape("A B", "A' C").H.oshape == dimensions("A' B'")

    def test_normal_wildcard_shape(self):
        shapeN = Shape("...", "A B").N
        assert isinstance(shapeN.oshape[0], EllipsisDimension)
        assert shapeN.oshape[0].prime

    def test_normal(self):
        shape = Shape(
            dimensions("A B C"),
            dimensions("A D E"),
            another_shape={Dimension("B"): 6, Dimension("E"): 7},
            yet_another_shape=(dimensions("... B")),
        )
        shapeN = shape.N

        assert shape.ishape == dimensions("A B C")

        assert shapeN.ishape == dimensions("A B C")
        assert shapeN.oshape == dimensions("A B' C'")
        assert shapeN.other_shapes["another_shape"] == {
            Dimension("B"): 6,
            Dimension("B", prime=True): 6,
            Dimension("E"): 7,
        }
        assert shapeN.other_shapes["yet_another_shape"] == dimensions("... B")

    def test_normal_diagonal(self):
        shape = Shape(dimensions("A B C"))
        shapeN = shape.N
        assert shapeN == shape

    def test_normal_repeated_dims(self):
        shape = Shape("A A", "B B")
        assert shape.N.ishape == dimensions("A A")
        assert shape.N.oshape == dimensions("A' A'")

    def test_normal_wildcard_both_sides(self):
        assert Shape("A", "A'").N.oshape == dimensions("A'")
        assert Shape("A B", "A' C").N.oshape == dimensions("A' B'")

    def test_update_basic(self):
        shape = Shape(
            "A B C",
            "A D E",
            another_shape={Dimension("B"): 6, Dimension("E"): 7},
            yet_another_shape=(dimensions("... B")),
            lone_dim=Dimension("E"),
        )

        shape.ishape = dimensions("A F G")
        assert shape.ishape == dimensions("A F G")
        assert shape["another_shape"] == {Dimension("F"): 6, Dimension("E"): 7}
        assert shape["yet_another_shape"] == dimensions("... F")

        shape.update("lone_dim", Dimension("G"))
        assert shape["lone_dim"] == Dimension("G")
        assert shape.oshape == dimensions("A D G")

        shape.oshape = dimensions("A A A")
        assert shape.oshape == dimensions("A A A")
        assert shape["lone_dim"] == Dimension("A")
        assert shape["another_shape"][Dimension("A")] == 7

    def test_update_overlapping_dims(self):
        shape = Shape("A B")
        shape.ishape = dimensions("B C")
        assert shape.ishape == dimensions("B C")

    def test_update_reverse_dims(self):
        shape = Shape("A B")
        shape.ishape = dimensions("B A")
        assert shape.ishape == dimensions("B A")

    def test_replace_and_duplicate_dims(self):
        shape = Shape("A B C", "A B C")
        shape.ishape = dimensions("A C A")
        assert shape.ishape == dimensions("A C A")

    def test_update_with_single_ellipsis(self):
        s = Shape("A B C")
        with pytest.warns(UserWarning, match="Ellipsis"):
            s.ishape = dimensions("...")

        s = Shape("A B C")
        with pytest.warns(UserWarning, match="Ellipsis"):
            s.ishape = dimensions("... D")

    def test_update_with_multiple_ellipses(self):
        shape = Shape("A B C")
        with pytest.warns(UserWarning, match="Ellipsis"):
            shape.ishape = dimensions("... ...")

    def test_update_multiple_repeated_dims_with_ellipsis(self):
        s = Shape("A A")
        with pytest.warns(UserWarning, match="Ellipsis"):
            s.ishape = dimensions("...")

        s = Shape("A A B")
        with pytest.warns(UserWarning, match="Ellipsis"):
            s.ishape = dimensions("... D")

        s = Shape("A A B", "A B B")
        with pytest.warns(UserWarning, match="Ellipsis"):
            s.ishape = dimensions("... D")

    def test_shape_update_does_not_delete_other_dim(self):
        s = Shape(dimensions("A ..."), dimensions("A"), lone=EllipsisDimension("B"))
        s.ishape = dimensions("A")
        assert s["lone"] == EllipsisDimension("B")

    def test_empty_shape(self):
        assert Shape("", "").ishape == dimensions("")

    def test_raises_on_no_a2b(self):
        shape = Shape("A A", "D E")
        with pytest.raises(RuntimeError, match="mapping"):
            shape.ishape = dimensions("B C")
        shape = Shape("A A B")
        with pytest.raises(RuntimeError, match="mapping"):
            shape.ishape = dimensions("C D D")

    def test_errors(self):
        shape = Shape(
            "A B C",
            "A D E",
            another_shape={Dimension("B"): 6, Dimension("E"): 7},
            yet_another_shape=(dimensions("... B")),
            lone_dim=Dimension("E"),
        )
        with pytest.raises(KeyError, match="Shape"):
            shape.update("blarg", (1, 2, 3))
        with pytest.raises(TypeError, match="typed"):
            shape.update("ishape", Dimension("Q"))
