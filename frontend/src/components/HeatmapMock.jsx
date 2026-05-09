import React from "react";

export default function HeatmapMock({ status, alpha, showHeatmap }) {
  return (
    <div className="relative h-full w-full overflow-hidden rounded-[1.5rem] bg-slate-200">
      <div className="absolute inset-0 bg-slate-200" />

      {showHeatmap && (
        <svg viewBox="0 0 900 520" className="absolute inset-0 h-full w-full" style={{ opacity: alpha / 100 }}>
          {status === "Macet" && (
            <g>
              <ellipse cx="420" cy="260" rx="250" ry="95" fill="#ef4444" opacity="0.8" />
              <ellipse cx="280" cy="260" rx="150" ry="58" fill="#f97316" opacity="0.7" />
              <ellipse cx="620" cy="275" rx="130" ry="48" fill="#facc15" opacity="0.65" />
            </g>
          )}

          {status === "Agak Macet" && (
            <g>
              <ellipse cx="420" cy="260" rx="220" ry="80" fill="#f97316" opacity="0.75" />
              <ellipse cx="590" cy="275" rx="120" ry="44" fill="#facc15" opacity="0.68" />
            </g>
          )}

          {status === "Lancar" && (
            <g>
              <ellipse cx="450" cy="265" rx="210" ry="75" fill="#22c55e" opacity="0.42" />
              <ellipse cx="500" cy="275" rx="100" ry="42" fill="#facc15" opacity="0.22" />
            </g>
          )}
        </svg>
      )}
    </div>
  );
}
