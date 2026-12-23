from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass
class Assignment:
    a: Sequence
    b: Sequence
    a2b: Mapping | None
    a2b_index: Mapping | None
    b2a: Mapping | None
    b2a_index: Mapping | None

    def __reversed__(self):
        return type(self)(
            self.b, self.a, self.b2a, self.b2a_index, self.a2b, self.a2b_index
        )

    def __getitem__(self, ai) -> list | None:
        """element of a -> list of elements of b"""
        if self.a2b is None:
            return None
        return self.a2b.get(ai, [])

    def itoi(self, i) -> list[int] | None:
        """index into a -> list of indices into b"""
        if self.a2b_index is None:
            return None
        return self.a2b_index.get(i, [])


def align(a, b) -> Assignment:
    """
    a has priority by default, in terms of matching all of its values consistently.
    """
    # Hack: using the fact that format(str, "s") does nothing, while overriding
    # Dimension.__format__(self, "s")
    a_with_wildcards = [format(ai, "s") for ai in a]
    b_with_wildcards = [format(bi, "s") for bi in b]
    ptrs = _symmetric_assignment_with_wildcards(a_with_wildcards, b_with_wildcards)
    row, col = len(a), len(b)

    # Enumerate all the usable paths through the DP solution with dfs
    # In order of priority: a2b and b2a both non-None > a2b non-None > b2a non-None > both None
    a2b, b2a = None, None
    for path in _path_dfs_recursive(ptrs, row, col):
        a2b_index, b2a_index = _path2indexmap(path, row, col)
        a2b_path = _indexmap2valuemap(a, b, a2b_index)
        b2a_path = _indexmap2valuemap(b, a, b2a_index)
        if a2b_path and b2a_path:
            a2b, b2a = a2b_path, b2a_path
            break  # Done
        elif (a2b_path and a2b is None) or (b2a_path and a2b is None and b2a is None):
            a2b, b2a = a2b_path, b2a_path

    return Assignment(a, b, a2b, a2b_index, b2a, b2a_index)


def _indexmap2valuemap(a, b, a2b_index) -> Mapping | None:
    """Convert the index mapping to a mapping between actual values.

    Returns
    -------
    Mapping | None
        The mapping from values in `a` to values in `b`, or None if a consistent mapping isn't possible.
    """
    a2b = {}
    for i, ai in enumerate(a):
        bis = [b[j] for j in a2b_index[i]]
        if ai in a2b and a2b[ai] != bis:
            return None  # Fail to match
        elif ai not in a2b:
            a2b[ai] = bis
    return a2b


def _symmetric_assignment_with_wildcards(
    a: Sequence,
    b: Sequence,
    single_wildcard: str = "?",
    multi_wildcard: str = "*",
):
    """

    Notes
    -----
    Store all the possible paths so that we can search over them later.
    """
    ptrs = [[None for _ in range(len(b) + 1)] for _ in range(len(a) + 1)]
    # Base cases
    ptrs[0][0] = [(0, 0)]  # True (note that bool(tuple()) == False)
    for i in range(1, len(a) + 1):
        ptrs[i][0] = [(-1, 0)] if a[0] == multi_wildcard else None
    for j in range(1, len(b) + 1):
        ptrs[0][j] = [(0, -1)] if b[0] == multi_wildcard else None
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            val = []
            if ptrs[i - 1][j - 1] and (
                a[i - 1] == multi_wildcard
                or b[j - 1] == multi_wildcard
                or a[i - 1] == b[j - 1]
                or a[i - 1] == single_wildcard
                or b[j - 1] == single_wildcard
            ):
                val.append((-1, -1))
                # val = (-1, -1)
            # else:
            #     val = None
            if ptrs[i - 1][j] and b[j - 1] == multi_wildcard:
                val.append((-1, 0))
                # val = (-1, 0)
            # else:
            #     val = None
            if ptrs[i][j - 1] and a[i - 1] == multi_wildcard:
                val.append((0, -1))
            #     val = (0, -1)
            # else:
            #     val = None
            # else:
            #     val = None
            if len(val) == 0:
                ptrs[i][j] = None
            else:
                ptrs[i][j] = val
    return ptrs


def _path_dfs_recursive(ptrs, row, col, path=None):
    if ptrs[row][col] is None:
        raise ValueError(f"Recursive path dfs called with non-matching ptrs array.")
    if path is None:
        path = []
    if row == 0 and col == 0:
        yield path
        return
    val = ptrs[row][col]
    if val is None:
        return None  # Should only happen 1 level of recursion deep

    for drow, dcol in val:
        yield from _path_dfs_recursive(
            ptrs, row + drow, col + dcol, path + [(drow, dcol)]
        )


def _path2indexmap(path, row, col):
    row2col = defaultdict(list)
    col2row = defaultdict(list)
    for drow, dcol in path:
        if row > 0 and col > 0:  # Don't make changes for the last rows
            row2col[row - 1].insert(0, col - 1)
            col2row[col - 1].insert(0, row - 1)
        row += drow
        col += dcol
    return row2col, col2row


def _ptrs2indexmap(ptrs):
    row2col = defaultdict(list)
    col2row = defaultdict(list)
    row, col = len(ptrs) - 1, len(ptrs[0]) - 1  # Start at the end

    while True:
        if row == 0 and col == 0:
            break
        if ptrs[row][col] is None:
            return None, None
        drow, dcol = ptrs[row][col]
        row2col[row - 1].insert(0, col - 1)
        col2row[col - 1].insert(0, row - 1)
        row += drow
        col += dcol
    return row2col, col2row
