import React, { useState } from "react";
import { ArrowLeft, Eye, EyeOff } from "lucide-react";
import HeatmapViewer from "../components/HeatmapViewer.jsx";
import TimeSelector from "../components/TimeSelector.jsx";
import VerticalAlphaSlider from "../components/VerticalAlphaSlider.jsx";
import AnalysisSummaryPanel from "../components/AnalysisSummaryPanel.jsx";
import HeatmapModeSelector from "../components/HeatmapModeSelector.jsx";

export default function RoadAnalysisPage({ road, onBack }) {
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [alpha, setAlpha] = useState(75);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [heatmapMode, setHeatmapMode] = useState("congestion");

  const selectedTime = road.times[selectedIndex];

  return (
    <main className="min-h-screen bg-white text-slate-900">
      <div className="mx-auto max-w-6xl px-6 py-6">
        <header className="relative mb-5 flex items-center justify-center">
          <button
            onClick={onBack}
            className="absolute left-0 flex h-11 w-11 items-center justify-center rounded-full text-slate-500 transition hover:bg-slate-100"
            title="Kembali"
          >
            <ArrowLeft className="h-7 w-7" />
          </button>

          <div className="text-center">
            <h1 className="text-sm font-bold text-slate-800">{road.name}</h1>
            <p className="mt-1 text-[11px] font-medium text-slate-400">
              Terakhir update map: {road.lastUpdated}
            </p>
          </div>
        </header>

        <section className="grid items-start gap-8 lg:grid-cols-[1fr_290px]">
          <div>
            <div className="mb-4 flex items-center justify-between gap-3">
              <HeatmapModeSelector
                value={heatmapMode}
                onChange={setHeatmapMode}
              />

              <button
                onClick={() => setShowHeatmap((current) => !current)}
                className="flex items-center gap-2 rounded-xl bg-slate-100 px-3 py-2 text-xs font-bold text-slate-500 hover:bg-slate-200"
                title="Tampilkan/sembunyikan heatmap"
              >
                {showHeatmap ? (
                  <Eye className="h-4 w-4" />
                ) : (
                  <EyeOff className="h-4 w-4" />
                )}
                {showHeatmap ? "Heatmap ON" : "Heatmap OFF"}
              </button>
            </div>

            <div className="grid grid-cols-[1fr_44px] gap-7">
              <div className="aspect-[16/9] min-h-[260px]">
                <HeatmapViewer
                  selectedTime={selectedTime}
                  heatmapMode={heatmapMode}
                  alpha={alpha}
                  showHeatmap={showHeatmap}
                />
              </div>

              <div className="relative flex items-center justify-center">
                <VerticalAlphaSlider value={alpha} onChange={setAlpha} />
              </div>
            </div>

            <div className="mt-5">
              <TimeSelector
                times={road.times}
                selectedIndex={selectedIndex}
                onSelect={setSelectedIndex}
              />
            </div>
          </div>

          <AnalysisSummaryPanel selectedTime={selectedTime} road={road} />
        </section>
      </div>
    </main>
  );
}