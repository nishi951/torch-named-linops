import pytest
from torchlinops.experimental.nameddim import Shape, dimensions, Dimension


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

    def test_adjoint_diagonal(self):
        # Diagonal
        shape = Shape(dimensions("A B C"))
        shapeH = shape.H

        assert shape.ishape == dimensions("A B C")
        assert shape.oshape == shape.ishape

        assert shapeH.ishape == dimensions("A B C")
        assert shapeH.oshape == shapeH.ishape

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

    def test_update_basic(self):
        shape = Shape(
            dimensions("A B C"),
            dimensions("A D E"),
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

    def test_errors(self):
        shape = Shape(
            dimensions("A B C"),
            dimensions("A D E"),
            another_shape={Dimension("B"): 6, Dimension("E"): 7},
            yet_another_shape=(dimensions("... B")),
            lone_dim=Dimension("E"),
        )
        with pytest.raises(KeyError, match="Shape"):
            shape.update("blarg", (1, 2, 3))
        with pytest.raises(TypeError, match="typed"):
            shape.update("ishape", Dimension("Q"))
        with pytest.raises(RuntimeError, match="align"):
            shape.align_and_update_shape(("*", "*"), ("A", "A", "A"))
