import cv2

try:
    from src.config import (
        SHOW_LABELS,
        SHOW_TRACK_ID,
        SHOW_WORLD_POS,
        SHOW_SPEED_MPS,
        SHOW_SPEED_KMH,
        LABEL_FONT_SCALE,
        LABEL_FONT_THICKNESS,
        LABEL_COLOR,
        LABEL_OFFSET_Y,
        LABEL_POSITION,
    )
except ImportError:
    from config import (
        SHOW_LABELS,
        SHOW_TRACK_ID,
        SHOW_WORLD_POS,
        SHOW_SPEED_MPS,
        SHOW_SPEED_KMH,
        LABEL_FONT_SCALE,
        LABEL_FONT_THICKNESS,
        LABEL_COLOR,
        LABEL_OFFSET_Y,
        LABEL_POSITION,
    )


class LabelDrawer:
    @staticmethod
    def build_label(obj):
        parts = []

        track_id = obj.get("track_id", None)
        world = obj.get("world", None)
        speed_mps = obj.get("speed_mps", None)
        speed_kmh = obj.get("speed_kmh", None)

        if SHOW_TRACK_ID and track_id is not None:
            parts.append(f"ID {track_id}")

        if SHOW_WORLD_POS and world is not None:
            x_m, y_m = world
            parts.append(f"({x_m:.1f},{y_m:.1f})m")

        if SHOW_SPEED_MPS and speed_mps is not None:
            parts.append(f"{speed_mps:.1f} m/s")

        if SHOW_SPEED_KMH and speed_kmh is not None:
            parts.append(f"{speed_kmh:.1f} km/h")

        return " | ".join(parts)

    def draw(self, frame, objects):
        if not SHOW_LABELS:
            return frame

        out = frame.copy()

        for obj in objects:
            bbox = obj.get("bbox", None)
            if bbox is None:
                continue

            label = self.build_label(obj)
            if not label:
                continue

            x1, y1, x2, y2 = bbox

            if LABEL_POSITION == "bottom":
                text_x = x1
                text_y = min(out.shape[0] - 10, y2 + LABEL_OFFSET_Y + 15)
            else:
                text_x = x1
                text_y = max(20, y1 - LABEL_OFFSET_Y)

            cv2.putText(
                out,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                LABEL_FONT_SCALE,
                LABEL_COLOR,
                LABEL_FONT_THICKNESS,
            )

        return out