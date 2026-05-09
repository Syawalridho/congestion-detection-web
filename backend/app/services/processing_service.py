import json
import subprocess
from pathlib import Path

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
    grid = summary.get("avg_speed_grid", [])
    values = []

    for row in grid:
        for value in row:
            value = float(value)
            if value > 0:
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

    summary_path = output_dir / "summary.json"
    summary = _read_summary(summary_path)

    avg_speed = _estimate_avg_speed(summary)
    vehicle_count = _sum_vehicle_count(summary)
    congestion_index = _estimate_congestion_index(avg_speed, vehicle_count)
    status = _classify_status(avg_speed, vehicle_count)

    overlay_congestion = output_dir / "overlay_congestion.png"
    overlay_dwell = output_dir / "overlay_dwell.png"
    overlay_speed = output_dir / "overlay_speed.png"

    return {
        "status": status,
        "avgSpeed": avg_speed,
        "vehicleCount": vehicle_count,
        "congestionIndex": congestion_index,
        "thumbnail": _public_path(overlay_congestion)
        if overlay_congestion.exists()
        else None,
        "heatmaps": {
            "congestion": _public_path(overlay_congestion)
            if overlay_congestion.exists()
            else None,
            "dwell": _public_path(overlay_dwell)
            if overlay_dwell.exists()
            else None,
            "speed": _public_path(overlay_speed)
            if overlay_speed.exists()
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