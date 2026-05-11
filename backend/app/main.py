from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.routes import roads, uploads

app = FastAPI(title="Traffic Congestion Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

app.include_router(roads.router, prefix="/api/roads", tags=["roads"])
app.include_router(uploads.router, prefix="/api/uploads", tags=["uploads"])


@app.get("/")
def root():
    return {"message": "Traffic Congestion Backend is running"}