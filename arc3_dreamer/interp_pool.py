"""arc3's interpreter, stepped in three stages on a batch of grids held by persistent worker processes.

Each worker (a subprocess that never imports torch; see interp_worker.py) owns a fixed, contiguous slice of the
batch and keeps its grids, so only action indices go in and only the
stage's output (colours, masks or next grids, as small integer arrays) comes back. One dream step is three round trips:
`colour(c)`, `mask(s)`, `next(t)`, the same cut the model's chain has (docs/project/plan.md, section 2.2).

A DSL call that raises leaves the grid unchanged, and the actor reads colour 0 and an empty mask for that step
(section 6, point 8). `failed` marks those rows.
"""
from __future__ import annotations

import pickle
import sys
from typing import List, Optional, Sequence

import numpy as np

PAD = -1


def unpad(grid: np.ndarray) -> np.ndarray:
    """Top-left aligned content of a padded grid (arc3's `unpad_grid`, without the empty-grid case)."""
    rows = (grid != PAD).any(1)
    cols = (grid != PAD).any(0)
    return grid[: int(rows.sum()), : int(cols.sum())].copy()


def pad(grid: np.ndarray, canvas) -> np.ndarray:
    out = np.full(canvas, PAD, dtype=np.int8)
    out[: grid.shape[0], : grid.shape[1]] = grid
    return out


class Slice:
    """The grids of one worker, and the stage each row is at."""

    def __init__(self, preset: str = "default"):
        from buffer.interpreter import Interpreter
        interp = Interpreter(preset)
        self.colour_fns, self.select_fns, self.transform_fns = interp._colour, interp._select, interp._transform
        self.sizes = interp.sizes
        self.grids: List[np.ndarray] = []
        self.canvas = (10, 10)

    # ---- state ------------------------------------------------------------------------------------------------- #
    def set(self, arg):
        rows, padded = arg
        padded = np.asarray(padded)
        self.canvas = padded.shape[1:]
        if rows is None:
            self.grids = [unpad(g) for g in padded]
            n = len(self.grids)
            self.colour_values = [None] * n
            self.masks = [None] * n
        else:
            for row, g in zip(rows, padded):
                self.grids[row] = unpad(g)
                self.colour_values[row] = None
                self.masks[row] = None
        return None

    def get(self, _=None):
        return np.stack([pad(g, self.canvas) for g in self.grids]) if self.grids else np.zeros((0, *self.canvas), np.int8)

    # ---- the three stages --------------------------------------------------------------------------------------- #
    def _colour_of(self, grid, c):
        try:
            return int(self.colour_fns[c](grid.copy()))
        except Exception:
            return None

    def _mask_of(self, grid, s, colour):
        if colour is None:
            return None
        try:
            mask = np.asarray(self.select_fns[s](grid.copy(), colour), dtype=bool)
        except Exception:
            return None
        return mask if mask.shape == grid.shape else None

    def _next_of(self, grid, t, mask):
        if mask is None:
            return grid, True
        try:
            out = np.asarray(self.transform_fns[t](grid.copy(), mask)).astype(np.int8)
        except Exception:
            return grid, True
        if out.shape != grid.shape:
            raise RuntimeError(f"transform {t} changed a grid's shape {grid.shape} -> {out.shape}")
        return out, False

    def colour(self, cs):
        out = np.zeros(len(self.grids), dtype=np.int16)
        failed = np.zeros(len(self.grids), dtype=bool)
        for row, (grid, c) in enumerate(zip(self.grids, cs)):
            value = self._colour_of(grid, int(c))
            self.colour_values[row] = value
            failed[row] = value is None
            out[row] = 0 if value is None else value
        return out, failed

    def mask(self, ss):
        out = np.zeros((len(self.grids), *self.canvas), dtype=bool)
        failed = np.zeros(len(self.grids), dtype=bool)
        for row, (grid, s) in enumerate(zip(self.grids, ss)):
            mask = self._mask_of(grid, int(s), self.colour_values[row])
            self.masks[row] = mask
            failed[row] = mask is None
            if mask is not None:
                out[row, : grid.shape[0], : grid.shape[1]] = mask
        return out, failed

    def next(self, ts):
        out = np.full((len(self.grids), *self.canvas), PAD, dtype=np.int8)
        failed = np.zeros(len(self.grids), dtype=bool)
        for row, (grid, t) in enumerate(zip(self.grids, ts)):
            new, failed[row] = self._next_of(grid, int(t), self.masks[row])
            self.grids[row] = new
            self.colour_values[row] = None
            self.masks[row] = None
            out[row, : new.shape[0], : new.shape[1]] = new
        return out, failed

    def apply(self, triples):
        """All three stages at once for given (n, 3) triples."""
        triples = np.asarray(triples)
        colours, f1 = self.colour(triples[:, 0])
        masks, f2 = self.mask(triples[:, 1])
        nxt, f3 = self.next(triples[:, 2])
        return colours, masks, nxt, f1 | f2 | f3

    def enumerate(self, _=None):
        """The colour of every colour rule and the mask of every (rule, selection), for every row:
        (n, 23) int16 colours and (n, 23, 5, H, W) bool masks. Failures read as colour 0 and an empty mask, as in the
        staged calls. A selection depends only on the grid and the colour value, so each is run once per distinct
        colour."""
        n_colour, n_select, _ = self.sizes
        colours = np.zeros((len(self.grids), n_colour), dtype=np.int16)
        masks = np.zeros((len(self.grids), n_colour, n_select, *self.canvas), dtype=bool)
        for row, grid in enumerate(self.grids):
            by_value = {}
            for c in range(n_colour):
                value = self._colour_of(grid, c)
                if value is None:
                    continue
                colours[row, c] = value
                if value not in by_value:
                    by_value[value] = [self._mask_of(grid, s, value) for s in range(n_select)]
                for s, mask in enumerate(by_value[value]):
                    if mask is not None:
                        masks[row, c, s, : grid.shape[0], : grid.shape[1]] = mask
        return colours, masks


class _Worker:
    """A subprocess running `arc3_dreamer.interp_worker`, spoken to with pickles over its stdin and stdout."""

    def __init__(self, preset: str):
        import os
        import subprocess
        from arc3_dreamer.paths import HERE
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(HERE), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        self.proc = subprocess.Popen([sys.executable, "-m", "arc3_dreamer.interp_worker", preset],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)

    def send(self, message):
        pickle.dump(message, self.proc.stdin, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc.stdin.flush()

    def recv(self):
        return pickle.load(self.proc.stdout)

    def close(self):
        try:
            self.send(("close", None))
            self.proc.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class InterpreterPool:
    """A batch of n grids split over `workers` processes (0 = in this process)."""

    def __init__(self, workers: int = 0, preset: str = "default"):
        self.workers = workers
        self.n = 0
        self.bounds: List[tuple] = []
        if workers == 0:
            self.local = Slice(preset)
            self.sizes = self.local.sizes
            return
        self.conns = [_Worker(preset) for _ in range(workers)]
        from buffer.interpreter import Interpreter
        self.sizes = Interpreter(preset).sizes

    # ---- plumbing -------------------------------------------------------------------------------------------------- #
    def _call(self, command, args: Optional[list] = None):
        """Send command (with a per-worker argument) to every worker that holds rows, gather the replies."""
        if self.workers == 0:
            return [getattr(self.local, command)(None if args is None else args[0])]
        live = [w for w, (lo, hi) in enumerate(self.bounds) if hi > lo] if self.bounds else range(self.workers)
        for w in live:
            self.conns[w].send((command, None if args is None else args[w]))
        out = []
        for w in live:
            status, value = self.conns[w].recv()
            if status != "ok":
                raise RuntimeError(f"interpreter worker {w} failed:\n{value}")
            out.append(value)
        return out

    def _split(self, array):
        return [array[lo:hi] for lo, hi in self.bounds] if self.workers else [array]

    @staticmethod
    def _join(parts):
        if isinstance(parts[0], tuple):
            return tuple(np.concatenate([p[i] for p in parts]) for i in range(len(parts[0])))
        return np.concatenate(parts)

    # ---- the interface ----------------------------------------------------------------------------------------------- #
    def set(self, padded: np.ndarray):
        """Replace the whole batch."""
        padded = np.asarray(padded, dtype=np.int8)
        self.n = len(padded)
        if self.workers:
            edges = np.linspace(0, self.n, self.workers + 1).round().astype(int)
            self.bounds = list(zip(edges[:-1], edges[1:]))
            for w, (lo, hi) in enumerate(self.bounds):
                self.conns[w].send(("set", (None, padded[lo:hi])))
            for w in range(self.workers):
                status, value = self.conns[w].recv()
                if status != "ok":
                    raise RuntimeError(value)
        else:
            self.local.set((None, padded))

    def replace(self, rows: np.ndarray, padded: np.ndarray):
        """Replace some rows (global indices) of the batch."""
        rows = np.asarray(rows)
        padded = np.asarray(padded, dtype=np.int8)
        if not self.workers:
            self.local.set((rows, padded))
            return
        sent = []
        for w, (lo, hi) in enumerate(self.bounds):
            pick = (rows >= lo) & (rows < hi)
            if pick.any():
                self.conns[w].send(("set", (rows[pick] - lo, padded[pick])))
                sent.append(w)
        for w in sent:
            status, value = self.conns[w].recv()
            if status != "ok":
                raise RuntimeError(value)

    def get(self) -> np.ndarray:
        return self._join(self._call("get"))

    def colour(self, cs):
        return self._join(self._call("colour", self._split(np.asarray(cs))))

    def mask(self, ss):
        return self._join(self._call("mask", self._split(np.asarray(ss))))

    def next(self, ts):
        return self._join(self._call("next", self._split(np.asarray(ts))))

    def apply(self, triples):
        return self._join(self._call("apply", self._split(np.asarray(triples))))

    def enumerate(self):
        return self._join(self._call("enumerate"))

    def close(self):
        if self.workers:
            for conn in self.conns:
                conn.close()
            self.workers = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
