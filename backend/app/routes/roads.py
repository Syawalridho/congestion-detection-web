from fastapi import APIRouter
from app.services.road_store import get_roads

router = APIRouter()


@router.get("")
def list_roads():
    return get_roads()