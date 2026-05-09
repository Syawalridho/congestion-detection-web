import math
from collections import defaultdict, deque

try:
    from src.config import SPEED_SMOOTHING, MAX_SPEED_KMH, MIN_DT
except ImportError:
    from config import SPEED_SMOOTHING, MAX_SPEED_KMH, MIN_DT


class SpeedEstimator:
    def __init__(self):
        self.history = defaultdict(lambda: deque(maxlen=SPEED_SMOOTHING))

    def reset(self):
        self.history.clear()

    @staticmethod
    def _distance(p1, p2):
        x1, y1 = p1
        x2, y2 = p2
        return math.hypot(x2 - x1, y2 - y1)

    def update(self, objects, time_sec):
        results = []

        for obj in objects:
            new_obj = obj.copy()
            track_id = new_obj.get("track_id", None)
            world = new_obj.get("world", None)

            new_obj["speed_mps"] = None
            new_obj["speed_kmh"] = None

            if track_id is None or world is None:
                results.append(new_obj)
                continue

            hist = self.history[track_id]
            hist.append((time_sec, world[0], world[1]))

            if len(hist) >= 2:
                t1, x1, y1 = hist[0]
                t2, x2, y2 = hist[-1]

                dt = t2 - t1
                if dt > MIN_DT:
                    dist_m = self._distance((x1, y1), (x2, y2))
                    speed_mps = dist_m / dt
                    speed_kmh = speed_mps * 3.6

                    if speed_kmh <= MAX_SPEED_KMH:
                        new_obj["speed_mps"] = speed_mps
                        new_obj["speed_kmh"] = speed_kmh

            results.append(new_obj)

        return results