from torchlinops.experimental.nameddim import align


class TestAlign:
    def test_simple(self):
        a = ("a", "b", "c")
        b = ("a", "b", "c")
        assignment = align(a, b)
        assert assignment.a2b_index == assignment.b2a_index
        assert (
            assignment.a2b_index[0] == [0]
            and assignment.a2b_index[1] == [1]
            and assignment.a2b_index[2] == [2]
        )

    def test_single_wildcard(self):
        a = ("a", "?", "c")
        b = ("a", "b", "?")
        assignment = align(a, b)
        assert assignment.a2b_index == assignment.b2a_index
        assert (
            assignment.a2b_index[0] == [0]
            and assignment.a2b_index[1] == [1]
            and assignment.a2b_index[2] == [2]
        )

    def test_multi_wildcard(self):
        a = ("a", "b", "c")
        b = ("*", "c")
        assignment = align(a, b)
        assert assignment.a2b_index == {0: [0], 1: [0], 2: [1]}
        assert assignment.b2a_index == {0: [0, 1], 1: [2]}

    def test_tricky_assignment(self):
        a = ("a", "a")
        b = ("*", "*")
        assignment = align(a, b)
        assert assignment.a2b is not None
        assert assignment.a2b["a"] == ["*"]

    def test_impossible_assignment(self):
        a = ("a", "a", "a")
        b = ("*", "*")
        assignment = align(a, b)
        # Can't assign the '*' on the b side consistently.
        assert assignment.b2a is None

    def test_edge_cases(self):
        a = ("*",)
        b = ()
        assignment = align(a, b)
        assert assignment.a2b == {"*": []}
