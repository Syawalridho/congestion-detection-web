from collections import defaultdict


class SpeedStatistics:
    def __init__(self, sample_every_sec=1.0):
        self.sample_every_sec = sample_every_sec
        self.zone_speed_samples = defaultdict(list)
        self.zone_speed_samples_by_minute = defaultdict(lambda: defaultdict(list))

    def update(self, vehicle_state, inside_zones, speed_kmh, time_sec):
        if speed_kmh is None:
            return

        minute_bucket = int(time_sec // 60)

        for zone_name in inside_zones:
            last_time = vehicle_state.last_speed_sample_time_by_zone.get(zone_name, -1e9)

            if time_sec - last_time >= self.sample_every_sec:
                self.zone_speed_samples[zone_name].append(speed_kmh)
                self.zone_speed_samples_by_minute[zone_name][minute_bucket].append(speed_kmh)
                vehicle_state.last_speed_sample_time_by_zone[zone_name] = time_sec