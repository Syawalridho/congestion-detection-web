import React from "react";

const modes = [
  { key: "congestion", label: "Kemacetan" },
  { key: "speed", label: "Kecepatan" },
  { key: "dwell", label: "Dwell" },
];

export default function HeatmapModeSelector({ value, onChange }) {
  return (
    <div className="flex flex-wrap gap-2">
      {modes.map((mode) => (
        <button
          key={mode.key}
          onClick={() => onChange(mode.key)}
          className={`rounded-xl px-3 py-2 text-xs font-bold transition ${
            value === mode.key
              ? "bg-slate-700 text-white"
              : "bg-slate-100 text-slate-500 hover:bg-slate-200"
          }`}
        >
          {mode.label}
        </button>
      ))}
    </div>
  );
}