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
