const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://100.120.91.103:8000";

export async function fetchRoads() {
  const response = await fetch(`${API_BASE_URL}/api/roads`);

  if (!response.ok) {
    throw new Error("Gagal mengambil data jalan.");
  }

  return response.json();
}

export async function uploadRoadVideo({
  roadName,
  takenTime,
  videoFile,
  countLines,
}) {
  const formData = new FormData();

  formData.append("road_name", roadName);
  formData.append("taken_time", takenTime);
  formData.append("video", videoFile);
  formData.append("count_lines", JSON.stringify(countLines || []));

  const response = await fetch(`${API_BASE_URL}/api/uploads/video`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    throw new Error("Gagal upload video.");
  }

  return response.json();
}