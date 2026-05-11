import React, { useState } from "react";
import { Upload, X, Loader2 } from "lucide-react";
import { uploadRoadVideo } from "../services/api.js";
import LineCounterEditor from "./LineCounterEditor.jsx";

export default function AddDataModal({ onClose, onUploaded }) {
  const [roadName, setRoadName] = useState("");
  const [takenTime, setTakenTime] = useState("");
  const [videoFile, setVideoFile] = useState(null);
  const [countLines, setCountLines] = useState([]);
  const [isUploading, setIsUploading] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");

  async function handleSubmit(event) {
    event.preventDefault();

    if (!roadName.trim()) {
      setErrorMessage("Nama jalan wajib diisi.");
      return;
    }

    if (!takenTime) {
      setErrorMessage("Waktu video wajib dipilih.");
      return;
    }

    if (!videoFile) {
      setErrorMessage("Video wajib diupload.");
      return;
    }

    if (!countLines || countLines.length === 0) {
      setErrorMessage("Garis counter wajib dibuat.");
      return;
    }

    try {
      setIsUploading(true);
      setErrorMessage("");

      await uploadRoadVideo({
        roadName,
        takenTime,
        videoFile,
        countLines,
      });

      await onUploaded();
      onClose();
    } catch (error) {
      setErrorMessage(error.message || "Upload gagal.");
    } finally {
      setIsUploading(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/35 p-5 backdrop-blur-sm">
      <form
        onSubmit={handleSubmit}
        className="max-h-[92vh] w-full max-w-5xl overflow-y-auto rounded-[2rem] bg-white p-6 shadow-2xl"
      >
        <div className="mb-5 flex items-start justify-between gap-4">
          <div>
            <h2 className="text-2xl font-bold text-slate-900">
              Tambah Data Jalan
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              Upload video, atur garis counter, lalu backend menjalankan
              program deteksi dan membuat output heatmap.
            </p>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="rounded-full bg-slate-100 p-2 text-slate-500 hover:bg-slate-200"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
          <div className="space-y-4">
            <label className="block text-sm font-bold text-slate-700">
              Nama jalan
              <input
                value={roadName}
                onChange={(event) => setRoadName(event.target.value)}
                placeholder="Contoh: Jl. Ahmad Yani"
                className="mt-2 w-full rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 outline-none focus:border-slate-800"
              />
            </label>

            <label className="block text-sm font-bold text-slate-700">
              Waktu pengambilan video
              <input
                type="time"
                value={takenTime}
                onChange={(event) => setTakenTime(event.target.value)}
                className="mt-2 w-full rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 outline-none focus:border-slate-800"
              />
            </label>

            <label className="block text-sm font-bold text-slate-700">
              Upload video
              <div className="mt-2 rounded-2xl border border-dashed border-slate-300 bg-slate-50 p-5 text-center">
                <Upload className="mx-auto mb-2 h-8 w-8 text-slate-400" />

                <input
                  type="file"
                  accept="video/*"
                  onChange={(event) => {
                    setVideoFile(event.target.files?.[0] || null);
                    setCountLines([]);
                  }}
                  className="mx-auto block text-sm"
                />

                {videoFile && (
                  <p className="mt-2 text-xs font-semibold text-slate-500">
                    File dipilih: {videoFile.name}
                  </p>
                )}
              </div>
            </label>

            {errorMessage && (
              <div className="rounded-2xl bg-red-50 px-4 py-3 text-sm font-semibold text-red-600">
                {errorMessage}
              </div>
            )}
          </div>

          <div>
            <h3 className="mb-2 text-sm font-bold text-slate-800">
              Garis Counter Kendaraan
            </h3>

            <LineCounterEditor
              videoFile={videoFile}
              lines={countLines}
              onChangeLines={setCountLines}
            />
          </div>
        </div>

        <div className="mt-6 flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            disabled={isUploading}
            className="rounded-2xl border border-slate-200 bg-white px-4 py-3 text-sm font-bold text-slate-600 hover:bg-slate-50 disabled:opacity-60"
          >
            Batal
          </button>

          <button
            type="submit"
            disabled={isUploading}
            className="flex items-center gap-2 rounded-2xl bg-slate-900 px-4 py-3 text-sm font-bold text-white hover:bg-slate-800 disabled:opacity-60"
          >
            {isUploading && <Loader2 className="h-4 w-4 animate-spin" />}
            {isUploading ? "Memproses..." : "Upload & Proses"}
          </button>
        </div>
      </form>
    </div>
  );
}