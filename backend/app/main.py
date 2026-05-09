from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from app.routes import roads, uploads

app = FastAPI(title="Traffic Congestion Backend")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://100.124.208.79:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(roads.router, prefix="/api/roads", tags=["roads"])
app.include_router(uploads.router, prefix="/api/uploads", tags=["uploads"])


@app.get("/")
def root():
    return {"message": "Traffic Congestion Backend is running"}