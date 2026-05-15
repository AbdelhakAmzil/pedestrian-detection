"""
tracker.py — Standalone Centroid Tracker
Can be imported independently for custom pipelines.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


class CentroidTracker:
    """
    Simple centroid-based multi-object tracker.

    Parameters
    ----------
    max_disappeared : int
        Number of consecutive frames an object can be absent
        before its track is deleted.
    max_distance : float
        Maximum pixel distance to consider two centroids as the same object.
    """

    def __init__(self, max_disappeared: int = 30, max_distance: float = 80.0):
        self.max_disappeared = max_disappeared
        self.max_distance    = max_distance

        self._next_id: int                   = 0
        self.objects: Dict[int, np.ndarray]  = {}   # id → centroid
        self.disappeared: Dict[int, int]     = {}   # id → frames missing
        self.traces: Dict[int, List]         = {}   # id → list of past centroids

    # ─────────────────────────────────────────────────────────────────

    def register(self, centroid: np.ndarray) -> int:
        tid = self._next_id
        self.objects[tid]    = centroid
        self.disappeared[tid] = 0
        self.traces[tid]     = [centroid.tolist()]
        self._next_id       += 1
        return tid

    def deregister(self, tid: int):
        del self.objects[tid]
        del self.disappeared[tid]
        del self.traces[tid]

    def update(self, bboxes: List[Tuple[int, int, int, int]]) -> Dict[int, np.ndarray]:
        """
        Parameters
        ----------
        bboxes : list of (x1, y1, x2, y2)

        Returns
        -------
        dict mapping track_id → centroid
        """
        if not bboxes:
            for tid in list(self.disappeared):
                self.disappeared[tid] += 1
                if self.disappeared[tid] > self.max_disappeared:
                    self.deregister(tid)
            return self.objects.copy()

        centroids = np.array([
            [(x1 + x2) // 2, (y1 + y2) // 2]
            for x1, y1, x2, y2 in bboxes
        ], dtype=float)

        if not self.objects:
            for c in centroids:
                self.register(c.astype(int))
            return self.objects.copy()

        obj_ids  = list(self.objects.keys())
        obj_ctrs = np.array(list(self.objects.values()), dtype=float)

        # Distance matrix  (n_existing × n_new)
        D = np.linalg.norm(obj_ctrs[:, None] - centroids[None, :], axis=2)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)

        used_rows: set = set()
        used_cols: set = set()

        for r in rows:
            c = cols[r]
            if r in used_rows or c in used_cols:
                continue
            if D[r, c] > self.max_distance:
                continue
            tid = int(obj_ids[r])
            self.objects[tid]    = centroids[c].astype(int)
            self.disappeared[tid] = 0
            self.traces[tid].append(centroids[c].astype(int).tolist())
            if len(self.traces[tid]) > 50:
                self.traces[tid] = self.traces[tid][-50:]
            used_rows.add(r)
            used_cols.add(c)

        # Unmatched existing → age out
        for r in range(len(obj_ids)):
            if r not in used_rows:
                tid = int(obj_ids[r])
                self.disappeared[tid] += 1
                if self.disappeared[tid] > self.max_disappeared:
                    self.deregister(tid)

        # Unmatched new detections → register
        for c in range(len(centroids)):
            if c not in used_cols:
                self.register(centroids[c].astype(int))

        return self.objects.copy()

    @property
    def count(self) -> int:
        return len(self.objects)