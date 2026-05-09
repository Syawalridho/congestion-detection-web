import React from "react";
import { Plus } from "lucide-react";

export default function FloatingAddButton({ onClick }) {
  return (
    <button
      onClick={onClick}
      className="fixed bottom-9 right-9 flex h-20 w-20 items-center justify-center rounded-full bg-slate-200 text-slate-700 shadow-lg transition hover:scale-105 hover:bg-slate-300"
      title="Tambah jalan / waktu"
    >
      <Plus className="h-9 w-9" />
    </button>
  );
}
