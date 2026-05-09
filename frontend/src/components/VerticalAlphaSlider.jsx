import React from "react";

export default function VerticalAlphaSlider({ value, onChange }) {
  return (
    <div className="relative flex h-full min-h-[260px] items-center justify-center">
      <div className="h-56 w-1.5 rounded-full bg-slate-200" />

      <input
        type="range"
        min="0"
        max="100"
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="absolute h-56 w-2 rotate-[-90deg] accent-slate-400"
        aria-label="Alpha heatmap"
      />
    </div>
  );
}