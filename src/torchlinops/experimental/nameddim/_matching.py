from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass
class Assignment:
    source: Sequence
    target: Sequence
    mapping_index: Mapping


def align(a, b):
    ptrs = _symmetric_assignment_with_wildcards(a, b)
    a2b_index, b2a_index = _ptrs2indexmap(ptrs)
    return a2b_index, b2a_index


def _symmetric_assignment_with_wildcards(
    a: Sequence,
    b: Sequence,
    single_wildcard: str = "?",
    multi_wildcard: str = "*",
):
    ptrs = [[None for _ in range(len(b) + 1)] for _ in range(len(a) + 1)]
    # Base cases
    ptrs[0][0] = (0, 0)  # True (note that bool(tuple()) == False)
    for i in range(1, len(a) + 1):
        ptrs[i][0] = (-1, 0) if a[0] == multi_wildcard else None
    for j in range(1, len(b) + 1):
        ptrs[0][j] = (0, -1) if b[0] == multi_wildcard else None
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if ptrs[i - 1][j - 1]:
                if (
                    a[i - 1] == multi_wildcard
                    or b[j - 1] == multi_wildcard
                    or a[i - 1] == b[j - 1]
                    or a[i - 1] == single_wildcard
                    or b[j - 1] == single_wildcard
                ):
                    val = (-1, -1)
                else:
                    val = None
            elif ptrs[i - 1][j]:
                if b[j - 1] == multi_wildcard:
                    val = (-1, 0)
                else:
                    val = None
            elif ptrs[i][j - 1]:
                if a[i - 1] == multi_wildcard:
                    val = (0, -1)
                else:
                    val = None
            else:
                val = None
            ptrs[i][j] = val
    return ptrs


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
