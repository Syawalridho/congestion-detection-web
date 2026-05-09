from collections import defaultdict


class TurningMovement:
    def __init__(self, entry_zones, exit_zones):
        self.entry_zones = set(entry_zones)
        self.exit_zones = set(exit_zones)
        self.turn_counts = defaultdict(lambda: defaultdict(int))

    @staticmethod
    def arm_name(zone_name):
        return zone_name.split("_")[0]

    def update(self, vehicle_state, entered_zones):
        for zone_name in entered_zones:
            if zone_name in self.entry_zones and vehicle_state.entry_zone is None:
                vehicle_state.entry_zone = zone_name

        for zone_name in entered_zones:
            if zone_name not in self.exit_zones:
                continue

            if vehicle_state.entry_zone is None:
                continue

            if vehicle_state.turn_counted:
                continue

            if self.arm_name(zone_name) == self.arm_name(vehicle_state.entry_zone):
                continue

            self.turn_counts[vehicle_state.entry_zone][zone_name] += 1
            vehicle_state.exit_zone = zone_name
            vehicle_state.turn_counted = True