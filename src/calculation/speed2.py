import math
from collections import defaultdict, deque

try:
    from src.config import SPEED_SMOOTHING, MAX_SPEED_KMH, MIN_DT
except ImportError:
    from config import SPEED_SMOOTHING, MAX_SPEED_KMH, MIN_DT


class SpeedEstimator:
    def __init__(self):
        # simpan posisi terakhir per ID
        self.last_state = {}
        # simpan history speed untuk smoothing
        self.speed_history = defaultdict(lambda: deque(maxlen=SPEED_SMOOTHING))

    def reset(self):
        self.last_state.clear()
        self.speed_history.clear()

    @staticmethod
    def _distance(p1, p2):
        x1, y1 = p1
        x2, y2 = p2
        return math.hypot(x2 - x1, y2 - y1)

    @staticmethod
    def _robust_mean(values):
        """
        Mean sederhana. Bisa diganti median kalau mau lebih tahan spike.
        """
        if not values:
            return None
        return sum(values) / len(values)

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

            prev = self.last_state.get(track_id, None)

            if prev is not None:
                prev_t = prev["time_sec"]
                prev_world = prev["world"]

                dt = float(time_sec - prev_t)

                if dt >= MIN_DT:
                    dist_m = self._distance(prev_world, world)
                    inst_speed_mps = dist_m / dt
                    inst_speed_kmh = inst_speed_mps * 3.6

                    # filter lonjakan tidak masuk akal
                    if inst_speed_kmh <= MAX_SPEED_KMH:
                        hist = self.speed_history[track_id]
                        hist.append(inst_speed_mps)

                        smooth_speed_mps = self._robust_mean(hist)
                        smooth_speed_kmh = smooth_speed_mps * 3.6

                        new_obj["speed_mps"] = smooth_speed_mps
                        new_obj["speed_kmh"] = smooth_speed_kmh

            # update state terakhir
            self.last_state[track_id] = {
                "time_sec": float(time_sec),
                "world": (float(world[0]), float(world[1])),
            }

            results.append(new_obj)

        return results