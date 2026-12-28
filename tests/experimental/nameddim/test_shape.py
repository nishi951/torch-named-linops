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
