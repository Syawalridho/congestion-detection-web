import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BASE_DIR.parent


def _public_path(path: Path):
    relative = path.relative_to(BASE_DIR)
    return "/" + str(relative).replace("\\", "/")


def _read_summary(summary_path: Path):
    if not summary_path.exists():
        return {}

    with open(summary_path, "r", encoding="utf-8") as file:
        return json.load(file)


def _sum_vehicle_count(summary):
    zone_counts = summary.get("zone_total_counts", {})
    return int(sum(zone_counts.values())) if zone_counts else 0


def _estimate_avg_speed(summary):
    speed_summary = summary.get("speed_summary", {})
    avg_speed = speed_summary.get("avg_speed_kmh", None)

    if avg_speed is not None:
        return round(float(avg_speed), 1)

    grid = summary.get("avg_speed_grid", [])
    values = []

    for row in grid:
        for value in row:
            value = float(value)

            if value <= 1.0:
                continue

            if value > 150.0:
                continue

            values.append(value)

    if not values:
        return 0

    return round(sum(values) / len(values), 1)


def _estimate_congestion_index(avg_speed, vehicle_count):
    speed_score = max(0, min(100, (35 - avg_speed) / 35 * 100))
    count_score = max(0, min(100, vehicle_count / 150 * 100))
    return round((speed_score * 0.6) + (count_score * 0.4))


def _classify_status(avg_speed, vehicle_count):
    if avg_speed <= 12 or vehicle_count >= 120:
        return "Macet"

    if avg_speed <= 22 or vehicle_count >= 70:
        return "Agak Macet"

    return "Lancar"


def _build_directions(summary):
    zone_counts = summary.get("zone_total_counts", {})

    return [
        {
            "name": zone_name,
            "count": int(count),
            "avgSpeed": 0,
        }
        for zone_name, count in zone_counts.items()
    ]


def _create_heatmap_layer_from_overlay(
    base_image_path: Path,
    overlay_image_path: Path,
    output_layer_path: Path,
    overlay_alpha: float = 0.45,
):
    """
    Program Python kamu saat ini menyimpan overlay yang sudah menyatu dengan gambar.
    Fungsi ini mencoba memisahkan bagian heatmap-nya menjadi PNG transparan.

    Hasil:
    - base image tetap raw
    - heatmap_layer_*.png menjadi layer transparan
    - slider frontend hanya mengubah opacity layer ini
    """

    if not base_image_path.exists() or not overlay_image_path.exists():
        return None

    base = cv2.imread(str(base_image_path), cv2.IMREAD_COLOR)
    overlay = cv2.imread(str(overlay_image_path), cv2.IMREAD_COLOR)

    if base is None or overlay is None:
        return None

    if base.shape[:2] != overlay.shape[:2]:
        base = cv2.resize(base, (overlay.shape[1], overlay.shape[0]))

    base_f = base.astype(np.float32)
    overlay_f = overlay.astype(np.float32)

    alpha = max(0.01, min(1.0, overlay_alpha))

    # Reverse addWeighted:
    # overlay = base * (1 - alpha) + heatmap * alpha
    heatmap_f = (overlay_f - (base_f * (1.0 - alpha))) / alpha
    heatmap_f = np.clip(heatmap_f, 0, 255).astype(np.uint8)

    diff = cv2.absdiff(overlay, base)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # Mask area yang benar-benar ada perubahan heatmap
    _, mask = cv2.threshold(diff_gray, 12, 255, cv2.THRESH_BINARY)

    # Haluskan alpha supaya tidak patah
    mask = cv2.GaussianBlur(mask, (0, 0), 3)

    bgra = cv2.cvtColor(heatmap_f, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask

    output_layer_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_layer_path), bgra)

    return output_layer_path


def _create_all_heatmap_layers(output_dir: Path):
    base_frame = output_dir / "thumbnail_raw.jpg"

    files = {
        "congestion": {
            "overlay": output_dir / "overlay_congestion.png",
            "layer": output_dir / "heatmap_layer_congestion.png",
        },
        "dwell": {
            "overlay": output_dir / "overlay_dwell.png",
            "layer": output_dir / "heatmap_layer_dwell.png",
        },
        "speed": {
            "overlay": output_dir / "overlay_speed.png",
            "layer": output_dir / "heatmap_layer_speed.png",
        },
    }

    created = {}

    for key, item in files.items():
        layer = _create_heatmap_layer_from_overlay(
            base_image_path=base_frame,
            overlay_image_path=item["overlay"],
            output_layer_path=item["layer"],
            overlay_alpha=0.45,
        )

        created[key] = layer

    return created


def run_processing_for_video(
    road_id: str,
    road_name: str,
    taken_time: str,
    video_path: Path,
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    command = [
        "python",
        "-m",
        "src.main",
        "--video",
        str(video_path),
        "--output",
        str(output_dir),
    ]

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )

    heatmap_layers = _create_all_heatmap_layers(output_dir)

    summary_path = output_dir / "summary.json"
    summary = _read_summary(summary_path)

    avg_speed = _estimate_avg_speed(summary)
    vehicle_count = _sum_vehicle_count(summary)
    congestion_index = _estimate_congestion_index(avg_speed, vehicle_count)
    status = _classify_status(avg_speed, vehicle_count)

    thumbnail_raw = output_dir / "thumbnail_raw.jpg"

    return {
        "status": status,
        "avgSpeed": avg_speed,
        "vehicleCount": vehicle_count,
        "congestionIndex": congestion_index,
        "thumbnail": _public_path(thumbnail_raw)
        if thumbnail_raw.exists()
        else None,
        "baseFrame": _public_path(thumbnail_raw)
        if thumbnail_raw.exists()
        else None,
        "heatmaps": {
            "congestion": _public_path(heatmap_layers["congestion"])
            if heatmap_layers.get("congestion") is not None
            else None,
            "dwell": _public_path(heatmap_layers["dwell"])
            if heatmap_layers.get("dwell") is not None
            else None,
            "speed": _public_path(heatmap_layers["speed"])
            if heatmap_layers.get("speed") is not None
            else None,
        },
        "charts": {
            "zoneCounts": _public_path(output_dir / "zone_counts.png")
            if (output_dir / "zone_counts.png").exists()
            else None,
            "zoneCountsOverlay": _public_path(output_dir / "zone_counts_overlay.png")
            if (output_dir / "zone_counts_overlay.png").exists()
            else None,
            "turningOverlay": _public_path(output_dir / "turning_overlay.png")
            if (output_dir / "turning_overlay.png").exists()
            else None,
        },
        "directions": _build_directions(summary),
    }