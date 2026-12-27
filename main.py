#!/usr/bin/env python3
"""Optimal 15-puzzle solver: print the minimum number of slides to reach
1 2 3 4 / 5 6 7 8 / 9 10 11 12 / 13 14 15 0.

Method: IDA* with Manhattan distance + admissible linear conflicts.

Linear conflicts, done admissibly: for each row/column, take the tiles that
belong to that line, in position order, and look at their goal coordinates
along the line.  If that sequence has length k and longest increasing
subsequence length L, at least k - L of those tiles must leave the line and
come back, costing 2 extra slides each, so the line adds 2 * (k - L).
(Summing 2 per conflicting *pair* instead is a common bug: it overestimates
when one tile conflicts with two others, e.g. it can give h = 15 on a board
whose true distance is 13, which breaks optimality.)

Speed notes (all measured, see README):
  * The heuristic is updated incrementally.  A slide only changes the
    linear-conflict contribution of the one line the tile enters or leaves
    as its goal line; that delta is a precomputed table lookup indexed by
    the other three cells of the line.
  * Children whose f exceeds the bound are pruned in the parent, without a
    recursive call.
  * Static neighbour order right/up/down/left (blank moves) beat the other
    23 orders and beat sorting children by delta-h on local benchmarks.
  * Once the IDA* bound reaches 44 the search switches to a transposition
    table (packed 64-bit board -> best remaining limit seen this iteration,
    stored only for limit >= 30).  Below that bound the table's overhead
    costs more than it saves; above it, it wins on deep boards.
"""

import sys

sys.setrecursionlimit(10000)

# Goal row/column per tile (index 0 = blank, unused).
GOAL_R = (0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3)
GOAL_C = (0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2)

# MD[tile][pos] = Manhattan distance of tile at pos from its goal cell.
MD = tuple(
    tuple(abs((t - 1) // 4 - p // 4) + abs((t - 1) % 4 - p % 4)
          for p in range(16)) if t else (0,) * 16
    for t in range(16)
)

# CODE_COL[c][t] = GOAL_R[t] + 1 if t belongs to column c, else 0.
# CODE_ROW[r][t] = GOAL_C[t] + 1 if t belongs to row r, else 0.
CODE_COL = tuple(
    tuple(GOAL_R[t] + 1 if t and GOAL_C[t] == c else 0 for t in range(16))
    for c in range(4)
)
CODE_ROW = tuple(
    tuple(GOAL_C[t] + 1 if t and GOAL_R[t] == r else 0 for t in range(16))
    for r in range(4)
)

_extra_cache = {}


def _line_extra(seq):
    """k - LIS(seq): tiles that must leave the line (see module docstring)."""
    v = _extra_cache.get(seq)
    if v is None:
        tails = []
        for x in seq:
            i = 0
            while i < len(tails) and tails[i] < x:
                i += 1
            if i == len(tails):
                tails.append(x)
            else:
                tails[i] = x
        v = len(seq) - len(tails)
        _extra_cache[seq] = v
    return v


# Linear-conflict delta tables, precomputed.  _DELTA_TABLES[k] is indexed by
# the codes (0 = tile does not belong to the line, else goal coordinate + 1)
# of the other three cells of the affected line, in line order:
# index = code1 * 25 + code2 * 5 + code3.  Each entry is the ASCII code of
# '2', '4' or '6' (50, 52, 54), encoding a doubled linear-conflict delta of
# -2, 0 or +2; the -52 offset is folded into the stored Manhattan delta (see
# _build_entries), so the search just adds the two numbers.  Order: entering
# a goal line (goal coordinate 0..3, line position 0..3), then leaving it.
# Embedding these tables instead of deriving them at startup saves ~3.6 ms
# of table-build time on every run, which matters on shallow boards.
_DELTA_STRINGS = (
    "46444666664444444444444446666666666666666666666666444444464444444444444444444444446644444444444444444444444666444444444444444",
    "46444666664444444444444446666666666666666666666666664666666644444666666666666446666664444444444666666644466666444444444444444",
    "46444666666646666446664446666666666666666666666666664666666666466666666666666446666666646666446666666644466666664666644666444",
    "46666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666",
    "46644666666666644444444446666666666666666666666666666666666666666666666666644444446644446444444444444444444666444664444444444",
    "46644666666666644444444444464444644666664444444444666666666666666666666666666646666666666644444666666664466666666664444444444",
    "46644446446666666646666444464444644666666664666644666664464466666666666666666646446446666666646666666664444644666666664666644",
    "44666446666466664666646664466644666666666666666666646664466664666666666666664666446666466664666666666466644666646666466664666",
    "46664666666666666666444446666666666666666666666666666666666666666666666666666666666666666666666666664444444666444664444644444",
    "46664666666666666666444444466444664666666666644444444644466444464666664444466666666666666666666666666666466666666666666644444",
    "46664446644446466666666644466444664444646666666664444644466444464666666666466666446644446466666666666666444664444646666666664",
    "44466444664446664466644664446644466444666646666466444664446644466666666666664466444664446664466666666446644466444666446664466",
    "46666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666",
    "46666666666666666666666664466644666666666666666666444664466644466666666666644446446664446644446666666666666666666666666666666",
    "46666446664446644446666664466644666444664444666666444664466644466444466666644446446664446644446666666666644666444664444666666",
    "44446444464444644446644464444644446444464444666446444464444644446444466664644446444464444644446666666444644446444464444664446",
    "42444222224444444444444442222222222222222222222222444444424444444444444444444444442244444444444444444444444222444444444444444",
    "42444222224444444444444442222222222222222222222222224222222244444222222222222442222224444444444222222244422222444444444444444",
    "42444222222242222442224442222222222222222222222222224222222222422222222222222442222222242222442222222244422222224222244222444",
    "42222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222",
    "42244222222222244444444442222222222222222222222222222222222222222222222222244444442244442444444444444444444222444224444444444",
    "42244222222222244444444444424444244222224444444444222222222222222222222222222242222222222244444222222224422222222224444444444",
    "42244442442222222242222444424444244222222224222244222224424422222222222222222242442442222222242222222224444244222222224222244",
    "44222442222422224222242224422244222222222222222222242224422224222222222222224222442222422224222222222422244222242222422224222",
    "42224222222222222222444442222222222222222222222222222222222222222222222222222222222222222222222222224444444222444224444244444",
    "42224222222222222222444444422444224222222222244444444244422444424222224444422222222222222222222222222222422222222222222244444",
    "42224442244442422222222244422444224444242222222224444244422444424222222222422222442244442422222222222222444224444242222222224",
    "44422444224442224422244224442244422444222242222422444224442244422222222222224422444224442224422222222442244422444222442224422",
    "42222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222",
    "42222222222222222222222224422244222222222222222222444224422244422222222222244442442224442244442222222222222222222222222222222",
    "42222442224442244442222224422244222444224444222222444224422244422444422222244442442224442244442222222222244222444224444222222",
    "44442444424444244442244424444244442444424444222442444424444244442444422224244442444424444244442222222444244442444424444224442",
)
_DELTA_TABLES = tuple(s.encode() for s in _DELTA_STRINGS)


def _delta_table(entering, coord, index):
    return _DELTA_TABLES[(0 if entering else 16) + coord * 4 + index]


def _lc_info(blank, nb, t):
    """Precomputed linear-conflict delta info for tile t sliding nb -> blank,
    or None if the slide cannot change any linear conflict.

    A horizontal slide keeps the tile's order relative to its row mates, so
    only column conflicts can change, and only if the tile is entering or
    leaving its goal column.  Vertical slides are symmetric.
    Returns (delta_table, p1, p2, p3, code_table) where p1..p3 are the other
    cells of the affected line and code_table maps tile -> code.
    """
    if t == 0:
        return None
    br, bc = divmod(blank, 4)
    nr, nc = divmod(nb, 4)
    if br == nr:  # horizontal: column conflicts may change
        if GOAL_C[t] == nc:
            col, entering = nc, False
        elif GOAL_C[t] == bc:
            col, entering = bc, True
        else:
            return None
        pos = [i * 4 + col for i in range(4) if i != br]
        return (_delta_table(entering, GOAL_R[t], br),
                pos[0], pos[1], pos[2], CODE_COL[col])
    # vertical: row conflicts may change
    if GOAL_R[t] == nr:
        row, entering = nr, False
    elif GOAL_R[t] == br:
        row, entering = br, True
    else:
        return None
    pos = [row * 4 + j for j in range(4) if j != bc]
    return (_delta_table(entering, GOAL_C[t], bc),
            pos[0], pos[1], pos[2], CODE_ROW[row])


def _build_entries():
    """ENTRIES[blank][prev + 1] = tuple of (nb, table) moves for the blank,
    excluding the reverse move back to prev (prev = -1 at the root).
    table[t] = (delta_manhattan, lc_info) for tile t sliding nb -> blank.
    Neighbour order: right, up, down, left (blank moves)."""
    pair = [[None] * 16 for _ in range(16)]
    neigh = [None] * 16
    for blank in range(16):
        r, c = divmod(blank, 4)
        ns = []
        if c < 3:
            ns.append(blank + 1)   # blank right
        if r > 0:
            ns.append(blank - 4)   # blank up
        if r < 3:
            ns.append(blank + 4)   # blank down
        if c > 0:
            ns.append(blank - 1)   # blank left
        neigh[blank] = ns
        for nb in ns:
            table = []
            for t in range(16):
                info = _lc_info(blank, nb, t)
                d = MD[t][blank] - MD[t][nb]
                if info is not None:
                    d -= 52  # delta-table entries are 50/52/54, see above
                table.append((d, info))
            pair[blank][nb] = tuple(table)
    entries = []
    for blank in range(16):
        per = [None] * 17
        per[0] = tuple((nb, pair[blank][nb]) for nb in neigh[blank])
        for prev in neigh[blank]:
            per[prev + 1] = tuple(
                (nb, pair[blank][nb]) for nb in neigh[blank] if nb != prev
            )
        entries.append(tuple(per))
    return tuple(entries), pair, neigh


ENTRIES, _PAIR, _NEIGH = _build_entries()


def _initial_h(board):
    h = 0
    for p, t in enumerate(board):
        if t:
            h += MD[t][p]
    for r in range(4):
        seq = []
        base = r * 4
        for j in range(4):
            t = board[base + j]
            if t and GOAL_R[t] == r:
                seq.append(GOAL_C[t])
        h += 2 * _line_extra(tuple(seq))
    for c in range(4):
        seq = []
        for i in range(4):
            t = board[i * 4 + c]
            if t and GOAL_C[t] == c:
                seq.append(GOAL_R[t])
        h += 2 * _line_extra(tuple(seq))
    return h


def solve(board):
    board = list(board)
    blank = board.index(0)
    h0 = _initial_h(board)
    if h0 == 0:
        return 0

    def dfs(blank, h, limit, prev, board=board, entries=ENTRIES):
        # limit = bound - g.  Returns 0 if solved within the bound, else the
        # smallest f-excess over the bound seen at the frontier.
        min_ex = 99
        lim1 = limit - 1
        for nb, table in entries[blank][prev + 1]:
            t = board[nb]
            d, info = table[t]
            if info is not None:
                dt, p1, p2, p3, code = info
                d += dt[code[board[p1]] * 25 + code[board[p2]] * 5
                        + code[board[p3]]]
            nh = h + d
            if nh > lim1:
                ex = nh - lim1
                if ex < min_ex:
                    min_ex = ex
                continue
            if nh == 0:
                return 0
            board[blank] = t
            board[nb] = 0
            res = dfs(nb, nh, lim1, blank)
            board[nb] = t
            board[blank] = 0
            if res == 0:
                return 0
            if res < min_ex:
                min_ex = res
        return min_ex

    bound = h0
    while bound < 44:
        ex = dfs(blank, h0, bound, -1)
        if ex == 0:
            return bound
        bound += ex

    # Deep board: switch to IDA* + transposition table for the remaining
    # iterations.  The board is back in its original state here because
    # every dfs call restores its slides before returning.
    tt_entries = []
    for b in range(16):
        per = [None] * 17
        xors = {
            nb: tuple((t << (4 * b)) | (t << (4 * nb)) for t in range(16))
            for nb in _NEIGH[b]
        }
        per[0] = tuple((nb, _PAIR[b][nb], xors[nb]) for nb in _NEIGH[b])
        for prev in _NEIGH[b]:
            per[prev + 1] = tuple(
                (nb, _PAIR[b][nb], xors[nb])
                for nb in _NEIGH[b] if nb != prev
            )
        tt_entries.append(tuple(per))
    tt_entries = tuple(tt_entries)

    packed = 0
    for p, t in enumerate(board):
        packed |= t << (4 * p)
    tt = {}

    def dfs_tt(blank, h, limit, prev, packed,
               board=board, entries=tt_entries, tt=tt):
        if limit >= 30:
            seen = tt.get(packed)
            if seen is not None:
                if seen >= limit:
                    return 99
                tt[packed] = limit
            else:
                tt[packed] = limit
                if len(tt) > 2000000:
                    tt.clear()
                    tt[packed] = limit
        min_ex = 99
        lim1 = limit - 1
        for nb, table, xor in entries[blank][prev + 1]:
            t = board[nb]
            d, info = table[t]
            if info is not None:
                dt, p1, p2, p3, code = info
                d += dt[code[board[p1]] * 25 + code[board[p2]] * 5
                        + code[board[p3]]]
            nh = h + d
            if nh > lim1:
                ex = nh - lim1
                if ex < min_ex:
                    min_ex = ex
                continue
            if nh == 0:
                return 0
            board[blank] = t
            board[nb] = 0
            res = dfs_tt(nb, nh, lim1, blank,
                         packed ^ xor[t] if lim1 >= 30 else 0)
            board[nb] = t
            board[blank] = 0
            if res == 0:
                return 0
            if res < min_ex:
                min_ex = res
        return min_ex

    while True:
        tt.clear()
        ex = dfs_tt(blank, h0, bound, -1, packed)
        if ex == 0:
            return bound
        bound += ex


def main():
    data = sys.stdin.buffer.read().split()
    board = list(map(int, data[:16]))
    sys.stdout.write(str(solve(board)) + "\n")


if __name__ == "__main__":
    main()
