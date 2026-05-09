import json
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
ROADS_FILE = DATA_DIR / "roads.json"

DATA_DIR.mkdir(exist_ok=True)


def _read_roads():
    if not ROADS_FILE.exists():
        return []

    with open(ROADS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def _write_roads(roads):
    with open(ROADS_FILE, "w", encoding="utf-8") as file:
        json.dump(roads, file, indent=2, ensure_ascii=False)


def get_roads():
    return _read_roads()


def upsert_road_analysis(road_payload):
    roads = _read_roads()

    existing = None
    for road in roads:
        if road["id"] == road_payload["id"]:
            existing = road
            break

    if existing is None:
        roads.append(road_payload)
    else:
        existing.update(road_payload)

    _write_roads(roads)
    return road_payload


def make_road_id(road_name):
    safe = road_name.lower().strip()
    safe = safe.replace(" ", "-")
    safe = "".join(ch for ch in safe if ch.isalnum() or ch == "-")
    return safe or f"road-{int(datetime.now().timestamp())}"