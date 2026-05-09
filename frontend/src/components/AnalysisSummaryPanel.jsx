import React from "react";
import { BarChart3, Car, Gauge } from "lucide-react";
import { getStatusBadgeClass } from "../utils/status.js";

export default function AnalysisSummaryPanel({ selectedTime, road }) {
  return (
    <aside className="rounded-[1.6rem] border border-slate-100 bg-white p-5 shadow-sm">
      <div className="mb-5 flex items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-bold text-slate-900">Ringkasan Analisis</h2>
          <p className="text-xs font-medium text-slate-400">{selectedTime.label}</p>
        </div>

        <span
          className={`rounded-full px-3 py-1 text-xs font-bold ${getStatusBadgeClass(
            selectedTime.status
          )}`}
        >
          {selectedTime.status}
        </span>
      </div>

      <div className="space-y-3">
        <div className="rounded-2xl bg-slate-50 p-4">
          <div className="mb-1 flex items-center gap-2 text-xs font-bold text-slate-400">
            <Gauge className="h-4 w-4" />
            Rata-rata kecepatan
          </div>

          <div className="text-2xl font-black text-slate-800">
            {selectedTime.avgSpeed}
            <span className="ml-1 text-xs font-bold text-slate-400">km/jam</span>
          </div>
        </div>

        <div className="rounded-2xl bg-slate-50 p-4">
          <div className="mb-1 flex items-center gap-2 text-xs font-bold text-slate-400">
            <Car className="h-4 w-4" />
            Jumlah kendaraan
          </div>

          <div className="text-2xl font-black text-slate-800">
            {selectedTime.vehicleCount}
          </div>
        </div>

        <div className="rounded-2xl bg-slate-50 p-4">
          <div className="mb-2 flex items-center gap-2 text-xs font-bold text-slate-400">
            <BarChart3 className="h-4 w-4" />
            Indeks kemacetan
          </div>

          <div className="mb-2 text-2xl font-black text-slate-800">
            {selectedTime.congestionIndex}%
          </div>

          <div className="h-2 rounded-full bg-slate-200">
            <div
              className="h-2 rounded-full bg-slate-500"
              style={{ width: `${selectedTime.congestionIndex}%` }}
            />
          </div>
        </div>
      </div>

      <div className="mt-5 border-t border-slate-100 pt-4">
        <h3 className="mb-3 text-xs font-black uppercase tracking-wide text-slate-400">
          Arah kendaraan
        </h3>

        <div className="space-y-2">
          {road.directions.map((direction) => (
            <div key={direction.name} className="rounded-2xl bg-slate-50 px-4 py-3">
              <div className="text-xs font-bold text-slate-700">
                {direction.name}
              </div>

              <div className="mt-1 text-[11px] font-medium text-slate-400">
                {direction.count} kendaraan • {direction.avgSpeed} km/jam
              </div>
            </div>
          ))}
        </div>
      </div>
    </aside>
  );
}