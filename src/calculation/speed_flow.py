import math
from collections import defaultdict, deque

try:
    from src.config import MAX_SPEED_KMH
except ImportError:
    from config import MAX_SPEED_KMH


class SpeedEstimator:
    """
    Speed estimator yang lebih stabil untuk tracking kendaraan.

    Perbaikan dari versi lama:
    1. Posisi dunia di-smoothing dulu
    2. Speed dihitung dari beberapa frame ke belakang, bukan frame-ke-frame
    3. Speed output juga di-smoothing
    """

    def __init__(
        self,
        position_window=5,   # smoothing posisi world
        speed_window=5,      # smoothing hasil speed
        frame_gap=6,         # bandingkan dengan 6 frame sebelumnya
        min_history=7        # minimal histori sebelum speed keluar
    ):
        self.position_window = position_window
        self.speed_window = speed_window
        self.frame_gap = frame_gap
        self.min_history = min_history

        self.pos_history = defaultdict(lambda: deque(maxlen=64))
        self.speed_history = defaultdict(lambda: deque(maxlen=self.speed_window))

    def reset(self):
        self.pos_history.clear()
        self.speed_history.clear()

    @staticmethod
    def _distance(p1, p2):
        x1, y1 = p1
        x2, y2 = p2
        return math.hypot(x2 - x1, y2 - y1)

    @staticmethod
    def _mean_xy(points):
        n = len(points)
        sx = sum(p[0] for p in points)
        sy = sum(p[1] for p in points)
        return (sx / n, sy / n)

    @staticmethod
    def _mean(values):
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
            new_obj["world_smooth"] = None

            if track_id is None or world is None:
                results.append(new_obj)
                continue

            hist = self.pos_history[track_id]

            # simpan posisi mentah
            hist.append({
                "time": float(time_sec),
                "world": (float(world[0]), float(world[1]))
            })

            # smoothing posisi dari beberapa titik terakhir
            recent_points = [h["world"] for h in list(hist)[-self.position_window:]]
            smooth_world = self._mean_xy(recent_points)
            new_obj["world_smooth"] = smooth_world

            # replace titik terakhir dengan versi smooth
            hist[-1]["world"] = smooth_world

            # belum cukup histori untuk hitung speed
            if len(hist) < self.min_history:
                results.append(new_obj)
                continue

            # hitung speed dari beberapa frame ke belakang
            idx_prev = max(0, len(hist) - 1 - self.frame_gap)
            prev_state = hist[idx_prev]
            curr_state = hist[-1]

            dt = curr_state["time"] - prev_state["time"]
            if dt <= 1e-6:
                results.append(new_obj)
                continue

            dist_m = self._distance(prev_state["world"], curr_state["world"])
            inst_speed_mps = dist_m / dt
            inst_speed_kmh = inst_speed_mps * 3.6

            # filter speed tidak masuk akal
            if inst_speed_kmh <= MAX_SPEED_KMH:
                sh = self.speed_history[track_id]
                sh.append(inst_speed_mps)

                smooth_speed_mps = self._mean(list(sh))
                smooth_speed_kmh = smooth_speed_mps * 3.6

                new_obj["speed_mps"] = smooth_speed_mps
                new_obj["speed_kmh"] = smooth_speed_kmh

            results.append(new_obj)

        return results