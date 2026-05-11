import React from "react";
import { Trash2 } from "lucide-react";
import RoadThumbnail from "./RoadThumbnail.jsx";
import { getStatusDotClass } from "../utils/status.js";

export default function RoadCard({ road, isAdmin, onOpen, onDelete }) {
  const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://100.120.91.103:8000";

  function toAssetUrl(path) {
    if (!path) return null;
    if (path.startsWith("http")) return path;
    return `${API_BASE_URL}${path}`;
  }
  
  const thumbnail = toAssetUrl(
    road.thumbnail ||
      road.times?.[0]?.heatmaps?.congestion ||
      road.times?.[0]?.heatmaps?.dwell ||
      road.times?.[0]?.heatmaps?.speed
  );

  return (
    <div className="group relative">
      <button onClick={() => onOpen(road)} className="block w-full text-left">
        <RoadThumbnail src={thumbnail} />

        <div className="mt-3 px-1">
          <div className="flex items-center gap-2">
            <span className={`h-2.5 w-2.5 rounded-full ${getStatusDotClass(road.status)}`} />
            <h2 className="text-sm font-bold text-slate-800 md:text-base">
              {road.name}
            </h2>
          </div>

          <p className="mt-1 text-xs font-medium text-slate-400">
            Terakhir update map: {road.lastUpdated || "-"}
          </p>
        </div>
      </button>

      {isAdmin && (
        <button
          onClick={() => onDelete(road)}
          className="absolute right-3 top-3 hidden rounded-full bg-white/90 p-2 text-red-500 shadow-sm backdrop-blur transition hover:bg-red-50 group-hover:block"
          title="Hapus jalan"
        >
          <Trash2 className="h-4 w-4" />
        </button>
      )}
    </div>
  );
}