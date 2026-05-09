import React, { useEffect, useMemo, useState } from "react";
import { Plus, RefreshCcw } from "lucide-react";
import RoadCard from "../components/RoadCard.jsx";
import AddDataModal from "../components/AddDataModal.jsx";
import { fetchRoads } from "../services/api.js";

export default function LandingPage({ onOpenRoad }) {
  const [roads, setRoads] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [showAddDataModal, setShowAddDataModal] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");

  const totalRoads = useMemo(() => roads.length, [roads]);

  async function loadRoads() {
    try {
      setIsLoading(true);
      setErrorMessage("");

      const data = await fetchRoads();
      setRoads(data);
    } catch (error) {
      setErrorMessage(error.message || "Gagal mengambil data jalan.");
    } finally {
      setIsLoading(false);
    }
  }

  useEffect(() => {
    loadRoads();
  }, []);

  return (
    <main className="min-h-screen bg-white text-slate-900">
      <div className="mx-auto max-w-6xl px-8 py-8">
        <header className="mb-8 flex items-center justify-between">
          <div>
            <h1 className="text-lg font-bold text-slate-800 md:text-xl">
              Pilih Jalan
            </h1>
            <p className="text-xs font-medium text-slate-400">
              {totalRoads} jalan sudah memiliki analisis kemacetan
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={loadRoads}
              className="flex items-center gap-2 rounded-2xl bg-slate-100 px-4 py-2 text-sm font-bold text-slate-700 hover:bg-slate-200"
            >
              <RefreshCcw className="h-4 w-4" />
              Refresh
            </button>

            <button
              onClick={() => setShowAddDataModal(true)}
              className="flex items-center gap-2 rounded-2xl bg-slate-900 px-4 py-2 text-sm font-bold text-white hover:bg-slate-800"
            >
              <Plus className="h-4 w-4" />
              Tambah Data
            </button>
          </div>
        </header>

        {isLoading && (
          <div className="rounded-[2rem] bg-slate-50 p-10 text-center text-sm font-semibold text-slate-500">
            Mengambil data jalan...
          </div>
        )}

        {!isLoading && errorMessage && (
          <div className="rounded-[2rem] bg-red-50 p-10 text-center text-sm font-semibold text-red-600">
            {errorMessage}
          </div>
        )}

        {!isLoading && !errorMessage && roads.length === 0 && (
          <div className="rounded-[2rem] bg-slate-50 p-10 text-center">
            <h2 className="text-lg font-bold text-slate-800">
              Belum ada data jalan
            </h2>
            <p className="mt-2 text-sm text-slate-400">
              Klik Tambah Data untuk upload video pertama.
            </p>
          </div>
        )}

        {!isLoading && !errorMessage && roads.length > 0 && (
          <section className="grid gap-x-16 gap-y-12 sm:grid-cols-2 lg:grid-cols-3">
            {roads.map((road) => (
              <RoadCard
                key={road.id}
                road={road}
                isAdmin={false}
                onOpen={onOpenRoad}
                onDelete={() => {}}
              />
            ))}
          </section>
        )}
      </div>

      {showAddDataModal && (
        <AddDataModal
          onClose={() => setShowAddDataModal(false)}
          onUploaded={loadRoads}
        />
      )}
    </main>
  );
}