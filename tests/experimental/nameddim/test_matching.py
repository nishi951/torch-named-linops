from torchlinops.experimental.nameddim import align


class TestAlign:
    def test_simple(self):
        a = ("a", "b", "c")
        b = ("a", "b", "c")
        a2b_index, b2a_index = align(a, b)
        assert a2b_index == b2a_index
        assert a2b_index[0] == [0] and a2b_index[1] == [1] and a2b_index[2] == [2]

    def test_single_wildcard(self):
        a = ("a", "?", "c")
        b = ("a", "b", "?")
        a2b_index, b2a_index = align(a, b)
        assert a2b_index == b2a_index
        assert a2b_index[0] == [0] and a2b_index[1] == [1] and a2b_index[2] == [2]

    def test_multi_wildcard(self):
        a = ("a", "b", "c")
        b = ("*", "c")
        a2b_index, b2a_index = align(a, b)
        assert a2b_index == {0: [0], 1: [0], 2: [1]}
        assert b2a_index == {0: [0, 1], 1: [2]}
