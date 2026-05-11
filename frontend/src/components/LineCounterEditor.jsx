import React, { useEffect, useRef, useState } from "react";

function getDefaultLines() {
  return [
    {
      id: "line_1",
      name: "Garis 1",
      p1: [80, 190],
      p2: [360, 190],
    },
    {
      id: "line_2",
      name: "Garis 2",
      p1: [520, 190],
      p2: [820, 190],
    },
  ];
}

function makeNewLine(index) {
  const y = 120 + (index % 5) * 60;

  return {
    id: `line_${Date.now()}`,
    name: `Garis ${index + 1}`,
    p1: [180, y],
    p2: [720, y],
  };
}

export default function LineCounterEditor({
  videoFile,
  lines,
  onChangeLines,
}) {
  const canvasRef = useRef(null);
  const [frameSrc, setFrameSrc] = useState(null);
  const [dragInfo, setDragInfo] = useState(null);

  useEffect(() => {
    if (!videoFile) return;

    const url = URL.createObjectURL(videoFile);
    const video = document.createElement("video");

    video.src = url;
    video.crossOrigin = "anonymous";
    video.muted = true;
    video.currentTime = 0.2;

    video.addEventListener("loadeddata", () => {
      const canvas = canvasRef.current;
      if (!canvas) return;

      canvas.width = video.videoWidth || 960;
      canvas.height = video.videoHeight || 540;

      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      setFrameSrc(canvas.toDataURL("image/jpeg", 0.9));

      if (!lines || lines.length === 0) {
        onChangeLines(getDefaultLines());
      }

      URL.revokeObjectURL(url);
    });
  }, [videoFile]);

  function addLine() {
    const next = [...(lines || []), makeNewLine((lines || []).length)];
    onChangeLines(next);
  }

  function deleteLine(lineId) {
    const next = (lines || []).filter((line) => line.id !== lineId);
    onChangeLines(next);
  }

  function renameLine(lineId, name) {
    const next = (lines || []).map((line) =>
      line.id === lineId ? { ...line, name } : line
    );

    onChangeLines(next);
  }

  function updatePoint(lineIndex, pointName, x, y) {
    const next = lines.map((line, index) => {
      if (index !== lineIndex) return line;

      return {
        ...line,
        [pointName]: [x, y],
      };
    });

    onChangeLines(next);
  }

  function handlePointerDown(event, lineIndex, pointName) {
    event.preventDefault();
    setDragInfo({ lineIndex, pointName });
  }

  function handlePointerMove(event) {
    if (!dragInfo) return;

    const svg = event.currentTarget;
    const rect = svg.getBoundingClientRect();

    const x = ((event.clientX - rect.left) / rect.width) * 900;
    const y = ((event.clientY - rect.top) / rect.height) * 520;

    updatePoint(
      dragInfo.lineIndex,
      dragInfo.pointName,
      Math.round(x),
      Math.round(y)
    );
  }

  function handlePointerUp() {
    setDragInfo(null);
  }

  return (
    <div>
      <canvas ref={canvasRef} className="hidden" />

      <div className="mb-3 flex items-center justify-between gap-3">
        <div>
          <p className="text-xs font-semibold text-slate-500">
            Tambahkan garis sesuai jumlah ujung ruas jalan. Untuk pertigaan,
            bisa gunakan 6 garis atau sesuai kebutuhan.
          </p>
        </div>

        <button
          type="button"
          onClick={addLine}
          disabled={!videoFile}
          className="shrink-0 rounded-xl bg-slate-900 px-3 py-2 text-xs font-bold text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
        >
          + Tambah Garis
        </button>
      </div>

      <div className="relative aspect-video overflow-hidden rounded-2xl bg-slate-200">
        {frameSrc ? (
          <img
            src={frameSrc}
            alt="Preview frame"
            className="absolute inset-0 h-full w-full object-cover"
          />
        ) : (
          <div className="flex h-full items-center justify-center text-sm font-semibold text-slate-400">
            Pilih video untuk menampilkan frame pertama
          </div>
        )}

        <svg
          viewBox="0 0 900 520"
          className="absolute inset-0 h-full w-full"
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={handlePointerUp}
        >
          {(lines || []).map((line, lineIndex) => {
            const [x1, y1] = line.p1;
            const [x2, y2] = line.p2;

            return (
              <g key={line.id}>
                <line
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke="#facc15"
                  strokeWidth="5"
                />

                <circle
                  cx={x1}
                  cy={y1}
                  r="12"
                  fill="#0f172a"
                  stroke="white"
                  strokeWidth="3"
                  className="cursor-grab"
                  onPointerDown={(event) =>
                    handlePointerDown(event, lineIndex, "p1")
                  }
                />

                <circle
                  cx={x2}
                  cy={y2}
                  r="12"
                  fill="#0f172a"
                  stroke="white"
                  strokeWidth="3"
                  className="cursor-grab"
                  onPointerDown={(event) =>
                    handlePointerDown(event, lineIndex, "p2")
                  }
                />

                <rect
                  x={(x1 + x2) / 2 - 55}
                  y={(y1 + y2) / 2 - 32}
                  width="110"
                  height="24"
                  rx="8"
                  fill="white"
                  opacity="0.9"
                />

                <text
                  x={(x1 + x2) / 2}
                  y={(y1 + y2) / 2 - 15}
                  textAnchor="middle"
                  fontSize="12"
                  fontWeight="700"
                  fill="#0f172a"
                >
                  {line.name}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="mt-3 rounded-2xl bg-slate-50 p-3 text-xs font-semibold text-slate-500">
        Tarik titik hitam di ujung garis agar sejajar dengan ujung ruas jalan.
        Garis ini nanti dipakai sebagai counter kendaraan.
      </div>

      {(lines || []).length > 0 && (
        <div className="mt-3 grid gap-2 sm:grid-cols-2">
          {(lines || []).map((line, index) => (
            <div
              key={line.id}
              className="flex items-center gap-2 rounded-2xl border border-slate-200 bg-white p-2"
            >
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-slate-100 text-xs font-black text-slate-500">
                {index + 1}
              </span>

              <input
                value={line.name}
                onChange={(event) => renameLine(line.id, event.target.value)}
                className="min-w-0 flex-1 rounded-xl bg-slate-50 px-3 py-2 text-xs font-bold text-slate-700 outline-none focus:bg-white focus:ring-2 focus:ring-slate-200"
              />

              <button
                type="button"
                onClick={() => deleteLine(line.id)}
                className="rounded-xl bg-red-50 px-3 py-2 text-xs font-bold text-red-600 hover:bg-red-100"
              >
                Hapus
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}