import cv2
import numpy as np


class TurningOverlay:
    def __init__(self, zones):
        self.zones = {
            name: np.array(poly, dtype=np.int32)
            for name, poly in zones.items()
        }

    def _centroid(self, poly):
        cx = int(np.mean(poly[:, 0]))
        cy = int(np.mean(poly[:, 1]))
        return cx, cy

    def _arm_name(self, zone_name):
        return zone_name.split("_")[0]

    def draw_zone_counts(self, frame, zone_counts):
        out = frame.copy()

        for zone_name, poly in self.zones.items():
            if zone_name not in zone_counts:
                continue

            cx, cy = self._centroid(poly)
            count = zone_counts[zone_name]

            cv2.polylines(out, [poly], True, (0, 255, 255), 2)

            text = str(count)
            cv2.rectangle(out, (cx - 22, cy - 15), (cx + 22, cy + 15), (255, 255, 255), -1)
            cv2.rectangle(out, (cx - 22, cy - 15), (cx + 22, cy + 15), (0, 0, 0), 1)

            cv2.putText(
                out,
                text,
                (cx - 14, cy + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
            )

        return out

    def draw_turning_counts(self, frame, turn_counts):
        out = frame.copy()

        for entry_zone, exit_dict in turn_counts.items():
            if entry_zone not in self.zones:
                continue

            p1 = self._centroid(self.zones[entry_zone])

            for exit_zone, count in exit_dict.items():
                if exit_zone not in self.zones:
                    continue

                p2 = self._centroid(self.zones[exit_zone])

                mid = (
                    int((p1[0] + p2[0]) / 2),
                    int((p1[1] + p2[1]) / 2),
                )

                cv2.arrowedLine(
                    out,
                    p1,
                    p2,
                    (0, 0, 0),
                    2,
                    tipLength=0.04,
                )

                cv2.rectangle(out, (mid[0] - 24, mid[1] - 14), (mid[0] + 24, mid[1] + 14), (255, 255, 255), -1)
                cv2.rectangle(out, (mid[0] - 24, mid[1] - 14), (mid[0] + 24, mid[1] + 14), (0, 0, 0), 1)

                cv2.putText(
                    out,
                    str(count),
                    (mid[0] - 13, mid[1] + 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 0),
                    2,
                )

        return out

    def save_zone_counts_overlay(self, frame, zone_counts, output_path):
        out = self.draw_zone_counts(frame, zone_counts)
        cv2.imwrite(output_path, out)

    def save_turning_overlay(self, frame, turn_counts, output_path):
        out = self.draw_turning_counts(frame, turn_counts)
        cv2.imwrite(output_path, out)