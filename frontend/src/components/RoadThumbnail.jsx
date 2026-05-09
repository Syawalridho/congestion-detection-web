import React from "react";

export default function RoadThumbnail({ src }) {
  return (
    <div className="h-36 overflow-hidden rounded-[1.7rem] bg-slate-200 transition group-hover:-translate-y-1 group-hover:bg-slate-300 md:h-40">
      {src ? (
        <img
          src={src}
          alt="Road preview"
          className="h-full w-full object-cover"
        />
      ) : null}
    </div>
  );
}