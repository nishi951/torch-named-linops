import pytest
from torchlinops.experimental.nameddim import (
    align,
    symmetric_assignment_with_wildcards,
    SymmetricAlignmentError,
    all_paths_recursive,
    path2indexmap,
)


class TestAlign:
    def test_simple(self):
        a = ("a", "b", "c")
        b = ("a", "b", "c")
        assignment = align(a, b)
        assert assignment.a2b_index == assignment.b2a_index
        assert assignment.a2b_index is not None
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
        assert assignment.a2b_index is not None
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

    def test_alignment_failure(self):
        with pytest.raises(SymmetricAlignmentError, match="aligned"):
            align(("A", "B"), ("A", "C"))

    def test_impossible_wildcard_assignment(self):
        a = ("a", "a", "a")
        b = ("*", "*")
        assignment = align(a, b)
        # Can't assign the '*' on the b side consistently.
        assert assignment.b2a is None
        assert reversed(assignment)["*"] is None

    def test_edge_cases(self):
        a = ("*",)
        b = ()
        assignment = align(a, b)
        assert assignment.a2b == {"*": []}

    def test_score_fn(self):
        a = ("*", "a", "b")
        b = ("*", "b")
        # Score that rewards empty mappings
        assignment = align(
            a, b, score_fn=lambda m: -sum(len(v) > 0 for v in m.values())
        )
        # a's wildcard gets nothing
        assert assignment.a2b is not None
        assert assignment.a2b["*"] == []
        assert assignment.itoi(0) == []
        # First wildcard in `b` just gets "a"
        assert assignment.b2a is not None
        assert assignment.b2a["*"] == ["a"]

        # Score that rewards nonempty mappings
        assignment = align(a, b, score_fn=lambda m: sum(len(v) > 0 for v in m.values()))
        # a's wildcard gets b's wildcard
        assert assignment.a2b is not None
        assert assignment.a2b["*"] == ["*"]
        assert assignment.itoi(0) == [0]
        # b's wildcard gets first two elements of a
        assert assignment.b2a is not None
        assert assignment.b2a["*"] == ["*", "a"]

    def test_tiered_score_fn(self):
        alignment = align(("*", "a", "b"), ("*", "*"))
        assert alignment.a2b == {"*": ["*"], "a": ["*"], "b": ["*"]}

        assignment = align(("*", "*"), ("*", "a", "a"))
        assert assignment.a2b == {"*": ["a"]}

    def test_empty_align(self):
        assignment = align((), ())
        assert assignment.a2b == {}
        assert assignment.b2a == {}

        # Should complete without erroring
        assignment = reversed(align((), ()))
        assert assignment.path is not None

    def test_reversed(self):
        x = align(("a", "a"), ("a", "*", "*"))
        # x.a2b is None, x.b2a is None, x.path is None, x.a2b_index is None
        reversed(x)  # TypeError: 'NoneType' object is not iterable


class TestAssignmentInternals:
    def test_multipath(self):
        a = ("a", "*", "*")
        b = ("a", "b", "c")
        ptrs = symmetric_assignment_with_wildcards(a, b)
        all_paths = list(all_paths_recursive(ptrs, row=len(a), col=len(b)))

        # First wildcard consumes (), ("b",), or ("b", "c")
        all_index_maps_first_wildcard = {
            tuple(path2indexmap(p, a, b)[0][1]) for p in all_paths
        }
        assert all_index_maps_first_wildcard == {(), (1,), (1, 2)}

        # Second wildcard consumes (), ("c",), or ("b", "c")
        all_index_maps_second_wildcard = {
            tuple(path2indexmap(p, a, b)[0][2]) for p in all_paths
        }
        assert all_index_maps_second_wildcard == {(), (2,), (1, 2)}
