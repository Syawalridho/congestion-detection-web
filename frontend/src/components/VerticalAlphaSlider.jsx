import React from "react";

export default function VerticalAlphaSlider({ value, onChange }) {
  return (
    <div className="flex h-full min-h-[260px] items-center justify-center">
      <input
        type="range"
        min="0"
        max="100"
        step="1"
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="h-56 w-6 accent-slate-500"
        style={{
          writingMode: "vertical-lr",
          direction: "rtl",
        }}
        aria-label="Alpha heatmap"
      />
    </div>
  );
}