from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from enum import Enum
from pprint import pprint

__all__ = [
    "Assignment",
    "SymmetricAlignmentError",
    "align",
    "all_paths_recursive",
    "path2indexmap",
    "symmetric_assignment_with_wildcards",
]


@dataclass
class Assignment:
    """A mapping between two sequences.

    Notes
    -----
    On "consistent" mappings:
    Regarding mappings `a2b` and `b2a`, consistent means that the same symbol in `a` can always be
    mapped to the same symbol or set of symbols in `b` or vice versa. In this example:

    a = ("A?", "A?")
    b = ("X", "Y")

    Here, the `?` means that the value can be matched to any value (a single wildcard).

    Note that `a` and `b` can be aligned successfully (since "A?" matches any value in b),
    but there is no consistent mapping of "A?" - it is matched once to "X" and once to "Y".
    Hence `a2b_index` would be {0: [0], 1: [1]} but `a2b` would be None.
    """

    a: Sequence
    """The first sequence."""
    b: Sequence
    """The second sequence."""
    a2b: dict | None
    """Mapping from values in `a` to values in `b`. If a consistent mapping cannot be generated, this is None"""
    a2b_index: dict | None
    """Mapping from indices in `a` to indices in `b`."""
    b2a: dict | None
    """Mapping from values in `b` to values in `a`. If a consistent mapping cannot be generated, this is None"""
    b2a_index: dict | None
    """Mapping from indices in `a` to indices in `b`."""
    ptrs: list[list] | None
    """The raw result of running the matching algorithm."""
    path: list | None
    """The winning path through the `ptrs` that corresponds to the a2b_index/b2a_index mappings."""

    def __reversed__(self):
        return type(self)(
            self.b,
            self.a,
            self.b2a,
            self.b2a_index,
            self.a2b,
            self.a2b_index,
            self.transpose_ptrs(self.ptrs),
            self.transpose_path(self.path),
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

    @staticmethod
    def transpose_ptrs(ptrs):
        """Modify the `ptrs` array to swap `a` and `b`."""
        rows, cols = len(ptrs), len(ptrs[0])
        new_rows, new_cols = cols, rows
        new_ptrs = [[None for _ in range(new_cols)] for _ in range(new_rows)]
        for i in range(rows):
            for j in range(cols):
                if ptrs[i][j] is not None:
                    new_ptrs[j][i] = [(c, r) for r, c in ptrs[i][j]]
        return new_ptrs

    @staticmethod
    def transpose_path(path):
        """Modify the `path` to swap `a` and `b`."""
        if path is None:
            return None
        return [(c, r) for (r, c) in path]

    def pprint_ptrs(self):
        """Convenience function for printing the ptrs array."""
        pprint(self.ptrs)


class ScoreTier(int, Enum):
    """Enum type representing the priority (0=high, 2=low) of an alignment
    based on whether the forward (a2b) or reverse (b2a) mappings or both (BOTH) exist."""

    BOTH = 0
    """Both `a2b` and `b2a` can be generated."""
    A2B = 1
    """Only `a2b` mappings can be generated."""
    B2A = 2
    """Only `b2a` mappings can be generated."""


def align(
    a: Sequence,
    b: Sequence,
    score_fn: Callable[[dict], float | int] | None = None,
    fspec: str = "align",
) -> Assignment:
    """Align two string sequences with each other.

    Parameters
    ----------
    a, b : Sequence
        The sequences to align.
    score_fn: Callable | None, default None
        A function that takes a mapping from a to b and returns a score (higher is better)
        for ranking the quality of the mapping.
        Default score rewards fewer empty matches (i.e. penalizes wildcards matching nothing [])
    fspec : str, default "align"
        The format spec (i.e. `fspec` in `format(val, fspec)`) used to convert values of `a` and `b`
        into strings.
        If `a` and `b` contain custom objects, override their __format__() methods to customize this behavior.


    Returns
    -------
    Assignment
        The mapping between the two sequences produced by the alignment operation.

    Notes
    -----
    a has priority by default, in terms of matching all of its values consistently.

    """
    if score_fn is None:
        score_fn = alignment_score
    a_with_wildcards = [ai if isinstance(ai, str) else format(ai, fspec) for ai in a]
    b_with_wildcards = [bi if isinstance(bi, str) else format(bi, fspec) for bi in b]
    ptrs = symmetric_assignment_with_wildcards(a_with_wildcards, b_with_wildcards)
    row, col = len(a), len(b)

    # Enumerate all the usable paths through the DP solution
    # In order of priority: a2b and b2a both non-None > a2b non-None > b2a non-None > both None
    best_scores = [None] * len(ScoreTier)
    best_scores[ScoreTier.BOTH] = None
    best_scores[ScoreTier.A2B] = None
    best_scores[ScoreTier.B2A] = None
    best_assignment = Assignment(a, b, None, None, None, None, ptrs, None)

    def _update_best(best_scores, score, best_assignment, assignment, tier):
        if any(a is not None for a in best_scores[:tier]):
            return best_assignment
        if best_scores[tier] is None or score > best_scores[tier]:
            best_scores[tier] = score
            return assignment
        return best_assignment

    try:
        for path in all_paths_recursive(ptrs, row, col):
            a2b_index, b2a_index = path2indexmap(
                path, a_with_wildcards, b_with_wildcards
            )
            a2b_path = _indexmap2valuemap(a, b, a2b_index)
            b2a_path = _indexmap2valuemap(b, a, b2a_index)
            assignment = Assignment(
                a, b, a2b_path, a2b_index, b2a_path, b2a_index, ptrs, path
            )
            if a2b_path is not None and b2a_path is not None:
                score = score_fn(a2b_path) + score_fn(b2a_path)
                best_assignment = _update_best(
                    best_scores, score, best_assignment, assignment, ScoreTier.BOTH
                )
            elif a2b_path is not None:
                score = score_fn(a2b_path)
                best_assignment = _update_best(
                    best_scores, score, best_assignment, assignment, ScoreTier.A2B
                )
            elif b2a_path is not None:
                score = score_fn(b2a_path)
                best_assignment = _update_best(
                    best_scores, score, best_assignment, assignment, ScoreTier.B2A
                )
    except SymmetricAlignmentError as e:
        raise SymmetricAlignmentError(f"Inputs {a} and {b} could not be aligned") from e
    return best_assignment


def alignment_score(a2b: dict) -> float | int:
    """Default score function for heuristically finding the best match.

    Parameters
    ----------
    a2b : dict
        The mapping between values in `a` and `b`.

    Returns
    -------
    float | int
        Numerical value representing the quality of the assignment.

    Notes
    -----
    Higher is better.
    """
    score = 0
    # Fewer empty lists is better
    score += -sum(len(value) == 0 for value in a2b.values())
    return score


def symmetric_assignment_with_wildcards(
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
    # Any number of multi_wildcards at the front can match a length-0 sequence
    for i in range(1, len(a) + 1):
        ptrs[i][0] = (
            [(-1, 0)] if a[i - 1] == multi_wildcard and ptrs[i - 1][0] else None
        )
    for j in range(1, len(b) + 1):
        ptrs[0][j] = (
            [(0, -1)] if b[j - 1] == multi_wildcard and ptrs[0][j - 1] else None
        )
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            val = []
            if ptrs[i - 1][j - 1] and (
                a[i - 1] == multi_wildcard
                or b[j - 1] == multi_wildcard
                or a[i - 1] == single_wildcard
                or b[j - 1] == single_wildcard
                or a[i - 1] == b[j - 1]
            ):
                val.append((-1, -1))
            # Consume a[i-1] wildcard emptily OR
            # Consume a[i-1] with b[j-1] wildcard
            if ptrs[i - 1][j] and (
                a[i - 1] == multi_wildcard or b[j - 1] == multi_wildcard
            ):
                val.append((-1, 0))
            # Consume b[i-1] wildcard emptily OR
            # Consume b[i-1] with a[j-1] wildcard
            if ptrs[i][j - 1] and (
                b[j - 1] == multi_wildcard or a[i - 1] == multi_wildcard
            ):
                val.append((0, -1))
            if len(val) == 0:
                ptrs[i][j] = None
            else:
                ptrs[i][j] = val
    return ptrs


class SymmetricAlignmentError(ValueError):
    """Thrown when no paths can be found for a particular alignment."""


def all_paths_recursive(ptrs, row, col, path=None) -> Generator:
    """Helper function for enumerating through all possible dynamic programming solutions.

    Parameters
    ----------
    ptrs : list[list]
        The list of ptrs output from the assignment function.
    row : int
    col : int
        The (row, col) from which to trace the ptrs back to ptrs[0][0]
    path : list[tuple]
        The path "so far" (used for recursion).

    Yields
    ------
    list[tuple[int, int]]
        A valid path corresponding to an assignment encoded in `ptrs`.


    """
    if ptrs[row][col] is None:
        raise SymmetricAlignmentError(f"No paths available for this ptrs array.")
    if path is None:
        path = []
    if row == 0 and col == 0:
        yield path
        return
    val = ptrs[row][col]

    for drow, dcol in val:
        yield from all_paths_recursive(
            ptrs, row + drow, col + dcol, path + [(drow, dcol)]
        )


def path2indexmap(
    path: list[tuple[int, int]],
    a: Sequence[str],
    b: Sequence[str],
    multi_wildcard: str = "*",
):
    """Convert a path through ptrs into a mapping from row to col indices and a mapping from col
    to row indices.

    Parameters
    ----------
    path : list[tuple[int, int]]
        Path through ptrs.
    a : Sequence[str]
    b : Sequence[str]
        The string sequences being aligned.
    multi_wildcard : str, default "*"
        The symbol appearing in `a` and `b` as the multiple wildcard.

    Returns
    -------
    tuple[dict, dict]
        Mappings a2b_index and b2a_index mapping from indices into `a` to a list of indices into `b`.
    """
    row, col = len(a), len(b)
    a2b_index = defaultdict(list)
    b2a_index = defaultdict(list)
    for drow, dcol in path:
        # When row or col is 0, no additional matching occurs
        if row == 0 or col == 0:
            break
        ai, bi = a[row - 1], b[col - 1]
        if drow == -1 and dcol == -1:
            a2b_index[row - 1].insert(0, col - 1)
            b2a_index[col - 1].insert(0, row - 1)
        elif drow == -1 and dcol == 0:
            # The column is a wildcard and consumes the row (drow=-1)
            if bi == multi_wildcard:
                a2b_index[row - 1].insert(0, col - 1)
                b2a_index[col - 1].insert(0, row - 1)
            # The col is not a wildcard (so it doesn't consume anything), and the row is a wildcard that didn't consume anything else
            elif ai == multi_wildcard:
                pass  # Redundant but illustrative
        elif drow == 0 and dcol == -1:
            # The row is a wildcard and consumes the column (dcol=-1)
            if ai == multi_wildcard:
                a2b_index[row - 1].insert(0, col - 1)
                b2a_index[col - 1].insert(0, row - 1)
            # The row is not a wildcard (so it doesn't consume anything), and the column is a wildcard that didn't consume anything else
            elif bi == multi_wildcard:
                pass  # Redundant but illustrative
        row += drow
        col += dcol
    return a2b_index, b2a_index


def _indexmap2valuemap(a: Sequence, b: Sequence, a2b_index: dict) -> dict | None:
    """Convert the index mapping to a mapping between actual values.

    Parameters
    ----------
    a : Sequence
    b : Sequence
        The original two sequences (may not be of strings).
    a2b_index : dict
        The mapping from the indices of `a` to lists of indices of `b`.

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
