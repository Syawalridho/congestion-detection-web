from pathlib import Path
from datetime import datetime
import json

import cv2
from fastapi import APIRouter, UploadFile, File, Form

from app.services.road_store import make_road_id, upsert_road_analysis
from app.services.processing_service import run_processing_for_video

router = APIRouter()

BASE_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def save_video_thumbnail(video_path: Path, thumbnail_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return None

    thumbnail_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(thumbnail_path), frame)

    return thumbnail_path


@router.post("/video")
async def upload_video(
    road_name: str = Form(...),
    taken_time: str = Form(...),
    count_lines: str = Form("[]"),
    video: UploadFile = File(...),
):
    road_id = make_road_id(road_name)
    time_id = taken_time.replace(":", "")

    road_upload_dir = UPLOAD_DIR / road_id
    road_output_dir = OUTPUT_DIR / road_id / time_id

    road_upload_dir.mkdir(parents=True, exist_ok=True)
    road_output_dir.mkdir(parents=True, exist_ok=True)

    video_path = road_upload_dir / f"{time_id}_{video.filename}"

    with open(video_path, "wb") as file:
        file.write(await video.read())

    thumbnail_path = road_output_dir / "thumbnail_raw.jpg"
    save_video_thumbnail(video_path, thumbnail_path)

    # Simpan line counter dari frontend
    try:
        parsed_count_lines = json.loads(count_lines)
    except json.JSONDecodeError:
        parsed_count_lines = []

    count_lines_path = road_output_dir / "count_lines.json"

    with open(count_lines_path, "w", encoding="utf-8") as file:
        json.dump(parsed_count_lines, file, indent=2, ensure_ascii=False)

    result = run_processing_for_video(
        road_id=road_id,
        road_name=road_name,
        taken_time=taken_time,
        video_path=video_path,
        output_dir=road_output_dir,
    )

    payload = {
        "id": road_id,
        "name": road_name,
        "status": result["status"],
        "lastUpdated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "thumbnail": result["thumbnail"],
        "times": [
            {
                "label": taken_time,
                "status": result["status"],
                "avgSpeed": result["avgSpeed"],
                "vehicleCount": result["vehicleCount"],
                "congestionIndex": result["congestionIndex"],
                "baseFrame": result["baseFrame"],
                "heatmaps": result["heatmaps"],
                "charts": result["charts"],
                "countLines": parsed_count_lines,
            }
        ],
        "directions": result["directions"],
    }

    upsert_road_analysis(payload)

    return {
        "message": "Video berhasil diupload dan diproses.",
        "road": payload,
    }