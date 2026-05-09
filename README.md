# Traffic Congestion System

Project awal untuk sistem analisis kemacetan jalan berbasis video drone.

Struktur dibuat dari awal sebagai sistem betulan:

```text
traffic-congestion-system/
├── frontend/   # React + Tailwind
├── backend/    # FastAPI + database + API
└── processing/ # tempat integrasi script Python YOLO/heatmap
```

Tahap saat ini:
- Frontend landing page sudah dibuat.
- Backend masih skeleton agar nanti mudah dilanjutkan.
- Processing masih placeholder untuk menghubungkan script Python yang sudah ada.

## Jalankan frontend

```bash
cd frontend
npm install
npm run dev
```

## Jalankan backend skeleton

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Backend akan jalan di:

```text
http://127.0.0.1:8000
```
