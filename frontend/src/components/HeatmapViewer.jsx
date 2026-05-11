import React from "react";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://100.120.91.103:8000";

function toAssetUrl(path) {
  if (!path) return null;
  if (path.startsWith("http")) return path;
  return `${API_BASE_URL}${path}`;
}

function DummyHeatmap({ status, heatmapMode, alpha }) {
  const congestionColors = {
    Macet: ["#ef4444", "#f97316", "#facc15"],
    "Agak Macet": ["#f97316", "#facc15", "#fde68a"],
    Lancar: ["#22c55e", "#bbf7d0", "#facc15"],
  };

  const speedColors = {
    Macet: ["#ef4444", "#fb7185", "#fda4af"],
    "Agak Macet": ["#f97316", "#fdba74", "#fed7aa"],
    Lancar: ["#22c55e", "#86efac", "#bbf7d0"],
  };

  const dwellColors = {
    Macet: ["#7c3aed", "#a78bfa", "#ddd6fe"],
    "Agak Macet": ["#2563eb", "#60a5fa", "#bfdbfe"],
    Lancar: ["#0891b2", "#67e8f9", "#cffafe"],
  };

  const palette =
    heatmapMode === "speed"
      ? speedColors[status]
      : heatmapMode === "dwell"
        ? dwellColors[status]
        : congestionColors[status];

  return (
    <svg
      viewBox="0 0 900 520"
      className="absolute inset-0 h-full w-full"
      style={{ opacity: alpha / 100 }}
    >
      <ellipse cx="420" cy="260" rx="250" ry="95" fill={palette[0]} opacity="0.72" />
      <ellipse cx="280" cy="260" rx="150" ry="58" fill={palette[1]} opacity="0.62" />
      <ellipse cx="620" cy="275" rx="130" ry="48" fill={palette[2]} opacity="0.58" />
    </svg>
  );
}

export default function HeatmapViewer({
  selectedTime,
  heatmapMode,
  alpha,
  showHeatmap,
}) {
  const baseFrameSrc = toAssetUrl(selectedTime.baseFrame);
  const heatmapSrc = toAssetUrl(selectedTime.heatmaps?.[heatmapMode]);

  return (
    <div className="relative h-full w-full overflow-hidden rounded-[1.5rem] bg-slate-200">
      {baseFrameSrc ? (
        <img
          src={baseFrameSrc}
          alt="Frame jalan"
          className="absolute inset-0 h-full w-full object-cover"
        />
      ) : (
        <div className="absolute inset-0 bg-slate-200" />
      )}

      {showHeatmap && heatmapSrc && (
        <img
          src={heatmapSrc}
          alt={`Heatmap ${heatmapMode} ${selectedTime.label}`}
          className="absolute inset-0 h-full w-full object-cover"
          style={{ opacity: alpha / 100 }}
        />
      )}

      {showHeatmap && !heatmapSrc && (
        <DummyHeatmap
          status={selectedTime.status}
          heatmapMode={heatmapMode}
          alpha={alpha}
        />
      )}

      {!heatmapSrc && (
        <div className="absolute bottom-4 left-4 rounded-xl bg-white/80 px-3 py-2 text-[11px] font-bold text-slate-500 backdrop-blur">
          Dummy visual • hasil heatmap belum tersedia
        </div>
      )}
    </div>
  );
}