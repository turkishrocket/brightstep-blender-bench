# SPDX-License-Identifier: GPL-3.0-or-later
"""Easy Sculpt Layers: frozen oracle (grader) for the kill test and the build (SPEC.md clauses C1-C6, C8).

The oracle never reads a layer add-on's math. The harness tells it what the user did (add a layer, make it active,
the measured delta of each scripted stroke, strength / eye / solo changes, move, merge down, the painted mask, Erase
Masked) and it computes the expected composite E = base + sum strength_i * visible_i * D_i itself, where D_i is the
sum of the stroke deltas made while layer i was active (SPEC "Exact definitions").
Bars: C1-C3, C6 err < 1e-5 x diag; C4 < 1e-6 x diag; C5 and C8 bitwise.
Pure numpy; runs inside Blender's Python (no bpy import here)."""
import numpy as np

BAR = 1e-5
BAR_DRIFT = 1e-6

# Cases 1-12 of SPEC "Tuning set" as action lists (13-20 need the build: file, modifiers, guard, Apply All).
# mesh: key into sculpt20.json. Actions:
#   add <id>            add a layer (becomes active)          stroke          one scripted stroke (next curve)
#   active <id>         make a layer active                   set <id> s v    strength s (1.0 = 100%), visible v
#   solo <id> / unsolo  solo a layer / show all again          move <id> UP|DOWN   reorder
#   merge <id>          merge <id> down into the layer below  mask            harness paints mask m (seeded)
#   erase <id>          Erase Masked on <id>                   c5              commit, then C5 for the last stroke group
#   check Cn            read shape, compare with E            sweep <id> [s]  C2 at each strength
#   drift <seed>        C4: 100 eye toggles + 100 slider moves (0-1), back to start, compare with start shape
#   undo                one Ctrl+Z (ed.undo) of the last layer operation
TUNING = {
    1: {"mesh": "plain_50k", "do": [("add", "A"), ("stroke",), ("stroke",), ("stroke",), ("set", "A", 0.5, True),
                                    ("check", "C1")]},
    2: {"mesh": "plain_200k", "do": sum([[("add", n), ("stroke",), ("stroke",), ("c5",)] for n in "ABCDE"], [])
        + [("set", "B", 0.5, True), ("set", "D", 1.0, False), ("check", "C1")]},
    3: {"mesh": "plain_1m", "do": [("add", "A"), ("stroke",), ("stroke",), ("set", "A", 0.5, True), ("check", "C1")]},
    4: {"mesh": "mr_l2", "do": [("add", "A"), ("stroke",), ("stroke",), ("c5",), ("add", "B"), ("stroke",),
                                ("stroke",), ("c5",), ("set", "A", 0.5, True), ("check", "C1")]},
    5: {"mesh": "mr_l4", "do": [("add", "A"), ("stroke",), ("stroke",), ("c5",), ("add", "B"), ("stroke",),
                                ("stroke",), ("c5",), ("set", "A", 0.5, True), ("check", "C1")]},
    6: {"mesh": "mr_l6", "do": [("add", "A"), ("stroke",), ("stroke",), ("set", "A", 0.5, True), ("check", "C1")]},
    7: {"mesh": "plain_50k", "do": [("add", "A"), ("stroke",), ("stroke",),
                                    ("sweep", "A", [0.0, 0.25, 0.5, 1.0, 1.5, 2.0])]},
    8: {"mesh": "plain_50k", "do": [("add", "A"), ("stroke",), ("stroke",), ("c5",), ("add", "B"), ("stroke",),
                                    ("stroke",), ("c5",), ("add", "C"), ("stroke",), ("stroke",), ("active", "A"),
                                    ("c5",), ("set", "B", 1.0, False), ("check", "C3"), ("set", "B", 1.0, True),
                                    ("solo", "A"), ("check", "C3"), ("unsolo",), ("check", "C3")]},
    9: {"mesh": "plain_50k", "do": [("add", "A"), ("stroke",), ("stroke",), ("add", "B"), ("stroke",), ("stroke",),
                                    ("add", "C"), ("stroke",), ("stroke",), ("set", "B", 0.5, True),
                                    ("move", "C", "DOWN"), ("check", "C3"), ("merge", "C"), ("check", "C3")]},
    10: {"mesh": "plain_50k", "do": [("add", "A"), ("stroke",), ("stroke",), ("add", "B"), ("stroke",), ("stroke",),
                                     ("mask",), ("erase", "B"), ("check", "C6")]},
    11: {"mesh": "plain_50k", "do": [("add", "A"), ("stroke",), ("stroke",), ("add", "B"), ("stroke",), ("stroke",),
                                     ("drift", 11)]},
    12: {"mesh": "plain_50k", "do": [("add", "A"), ("stroke",), ("stroke",), ("add", "B"), ("stroke",), ("stroke",),
                                     ("set", "A", 0.5, True), ("undo",), ("check", "C1")]},
}
KILL_CASES = list(range(1, 13))


def diag(base):
    b = np.asarray(base, dtype=np.float64).reshape(-1, 3)
    return float(np.linalg.norm(b.max(0) - b.min(0)))


def err(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 3)
    if a.shape != b.shape:
        return float("inf")
    return float(np.sqrt(((a - b) ** 2).sum(1)).max()) if len(a) else 0.0


class Oracle:
    """Tracks the user's layer stack and the measured stroke deltas; computes E. Ids are the harness's names."""

    def __init__(self, base):
        self.base = np.asarray(base, dtype=np.float64).reshape(-1, 3).copy()
        self.diag = diag(self.base)
        self.order = []          # bottom -> top
        self.L = {}              # id -> {"s", "v", "D"}
        self.active = None
        self.solo = None
        self.checks = []
        self.mask = None

    def add(self, i):
        self.order.append(i)
        self.L[i] = {"s": 1.0, "v": True, "D": np.zeros_like(self.base)}
        self.active = i

    def set_active(self, i):
        self.active = i

    def stroke(self, delta):
        self.L[self.active]["D"] += np.asarray(delta, dtype=np.float64).reshape(-1, 3)

    def set(self, i, s=None, v=None):
        if s is not None:
            self.L[i]["s"] = float(s)
        if v is not None:
            self.L[i]["v"] = bool(v)

    def set_solo(self, i):
        self.solo = i

    def move(self, i, direction):
        k = self.order.index(i)
        j = k + (1 if direction == "UP" else -1)
        if 0 <= j < len(self.order):
            self.order[k], self.order[j] = self.order[j], self.order[k]

    def merge_down(self, i):
        """Upper layer i into the one below; the visible composite must not change."""
        k = self.order.index(i)
        if k == 0:
            return
        lo = self.order[k - 1]
        u, l_ = self.L[i], self.L[lo]
        eff = self._w(i) * u["D"] + self._w(lo) * l_["D"]
        self.L[lo] = {"s": 1.0, "v": True, "D": eff}
        del self.L[i]
        self.order.remove(i)
        if self.active == i:
            self.active = lo

    def set_mask(self, m):
        self.mask = np.asarray(m, dtype=np.float64).reshape(-1)

    def erase_masked(self, i):
        self.L[i]["D"] = self.L[i]["D"] * (1.0 - self.mask)[:, None]

    def _w(self, i):
        if self.solo is not None:
            return self.L[i]["s"] if i == self.solo else 0.0
        return self.L[i]["s"] * (1.0 if self.L[i]["v"] else 0.0)

    def E(self):
        e = self.base.copy()
        for i in self.order:
            e += self._w(i) * self.L[i]["D"]
        return e

    def check(self, clause, shape, note=""):
        e = err(shape, self.E())
        bar = (BAR_DRIFT if clause == "C4" else BAR) * self.diag
        r = {"clause": clause, "err": e, "err_rel": e / self.diag if self.diag else e, "bar_rel":
             BAR_DRIFT if clause == "C4" else BAR, "pass": bool(e < bar), "note": note}
        self.checks.append(r)
        return r

    def check_against(self, clause, shape, ref, note=""):
        e = err(shape, ref)
        bar = (BAR_DRIFT if clause == "C4" else BAR) * self.diag
        r = {"clause": clause, "err": e, "err_rel": e / self.diag if self.diag else e,
             "bar_rel": BAR_DRIFT if clause == "C4" else BAR, "pass": bool(e < bar), "note": note}
        self.checks.append(r)
        return r

    def check_bitwise(self, clause, before, after, note=""):
        """C5 / C8: dicts name -> array (or shape arrays). Equal keys and bitwise-equal arrays."""
        same = set(before) == set(after) and all(
            np.asarray(before[k]).shape == np.asarray(after[k]).shape
            and np.array_equal(np.asarray(before[k]), np.asarray(after[k])) for k in before)
        diff = {k: (float(np.abs(np.asarray(before[k], dtype=np.float64) - np.asarray(after[k], dtype=np.float64)).max())
                    if k in after and np.asarray(before[k]).shape == np.asarray(after[k]).shape else "missing")
                for k in before}
        r = {"clause": clause, "pass": bool(same), "note": note,
             "maxdiff": {k: v for k, v in diff.items() if v != 0.0}}
        self.checks.append(r)
        return r


def grade(checks, expressible=True):
    """Case verdict for the kill test: every C1-C6 / C8 check passes and every action was expressible."""
    return bool(expressible and checks and all(c["pass"] for c in checks))
