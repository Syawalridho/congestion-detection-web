from collections import defaultdict
import numpy as np

from .utils import point_in_polygon


class ZoneCounter:
    def __init__(self, zones, count_zones):
        self.zones = {name: np.array(poly, dtype=np.float32) for name, poly in zones.items()}
        self.count_zones = set(count_zones)

        self.zone_total_counts = defaultdict(int)
        self.zone_counts_by_minute = defaultdict(lambda: defaultdict(int))

    def get_inside_zones(self, x, y):
        inside = set()

        for zone_name, polygon in self.zones.items():
            if point_in_polygon((x, y), polygon):
                inside.add(zone_name)

        return inside

    def update(self, vehicle_state, inside_zones, time_sec):
        entered_zones = inside_zones - vehicle_state.current_zones
        minute_bucket = int(time_sec // 60)

        for zone_name in entered_zones:
            if zone_name not in self.count_zones:
                continue

            if zone_name not in vehicle_state.visited_count_zones:
                self.zone_total_counts[zone_name] += 1
                self.zone_counts_by_minute[zone_name][minute_bucket] += 1
                vehicle_state.visited_count_zones.add(zone_name)

        vehicle_state.current_zones = inside_zones
        return entered_zones