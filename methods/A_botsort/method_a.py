"""Method A pure logic: Results-like detections for BoT-SORT, and the A/B identity assignment from track IDs."""
from __future__ import annotations
import numpy as np


class Dets:
    """Minimal Results-like object for ultralytics BOTSORT.update: conf, cls, xywh, xyxy, boolean indexing, len."""
    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4); self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)
    @property
    def xywh(self):
        b = self.xyxy; return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1) if len(b) else np.zeros((0, 4), np.float32)
    def __len__(self): return len(self.conf)
    def __getitem__(self, m):
        d = Dets.__new__(Dets); d.xyxy, d.conf, d.cls = self.xyxy[m], self.conf[m], self.cls[m]; return d


class Assigner:
    """Doc rule: the first two track IDs seen on court become A and B. When an unknown ID appears and a player's ID has
    vanished (not observed this frame), the new ID goes to that player; if both vanished, to whoever was last seen nearest."""
    def __init__(self):
        self.tid = {"A": None, "B": None}      # current track id owned by each player
        self.last = {"A": None, "B": None}     # last seen floor position (x, y)
        self.log = []                          # (frame, event, details)

    def step(self, frame: int, obs: list[tuple[int, tuple[float, float]]]) -> dict:
        """obs: [(track_id, (floor_x, floor_y))] for player candidates that have a track id. Returns {player: obs index}."""
        out, used = {}, set()
        for i, (t, _) in enumerate(obs):                         # known ids keep their player
            for p in "AB":
                if self.tid[p] == t and p not in out: out[p] = i; used.add(i)
        for i, (t, pos) in enumerate(obs):                       # unknown ids
            if i in used: continue
            fresh = [p for p in "AB" if self.tid[p] is None and p not in out]
            if fresh:
                p = fresh[0]; self.log.append((frame, "first_id", f"{p}<-{t}"))
            else:
                vanished = [p for p in "AB" if p not in out]
                if not vanished: self.log.append((frame, "extra_id_ignored", str(t))); continue
                p = min(vanished, key=lambda q: np.hypot(pos[0] - self.last[q][0], pos[1] - self.last[q][1]))
                self.log.append((frame, "reassign", f"{p}:{self.tid[p]}->{t}"))
            self.tid[p] = t; out[p] = i; used.add(i)
        for p, i in out.items(): self.last[p] = obs[i][1]
        return out
