import React from "react";

export default function TimeSelector({ times, selectedIndex, onSelect }) {
  const maxIndex = Math.max(0, times.length - 1);

  if (times.length === 1) {
    return (
      <div className="flex justify-center">
        <button className="rounded-lg bg-slate-300 px-3 py-1 text-xs font-bold text-slate-700">
          {times[0].label}
        </button>
      </div>
    );
  }

  return (
    <div className="w-full">
      <div className="relative mx-auto h-8 max-w-xl">
        <div className="absolute left-3 right-3 top-1/2 h-1 -translate-y-1/2 rounded-full bg-slate-200" />

        <div className="absolute left-3 right-3 top-1/2 flex -translate-y-1/2 justify-between">
          {times.map((time, index) => (
            <button
              key={time.label}
              onClick={() => onSelect(index)}
              className={`h-3.5 w-3.5 rounded-full transition ${
                selectedIndex === index
                  ? "scale-125 bg-slate-500"
                  : "bg-slate-300 hover:bg-slate-400"
              }`}
              title={time.label}
            />
          ))}
        </div>

        <input
          type="range"
          min="0"
          max={maxIndex}
          step="1"
          value={selectedIndex}
          onChange={(event) => onSelect(Number(event.target.value))}
          className="absolute left-3 right-3 top-1/2 z-10 h-6 -translate-y-1/2 cursor-pointer opacity-0"
          aria-label="Pilih waktu"
        />
      </div>

      <div className="mx-auto mt-1 flex max-w-xl justify-between">
        {times.map((time, index) => (
          <button
            key={time.label}
            onClick={() => onSelect(index)}
            className={`rounded-lg px-2 py-1 text-[11px] font-semibold transition ${
              selectedIndex === index
                ? "bg-slate-300 text-slate-700"
                : "bg-slate-100 text-slate-500"
            }`}
          >
            {time.label}
          </button>
        ))}
      </div>
    </div>
  );
}