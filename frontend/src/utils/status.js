export function getStatusDotClass(status) {
  if (status === "Macet") return "bg-red-500";
  if (status === "Agak Macet") return "bg-yellow-500";
  return "bg-green-500";
}

export function getStatusBadgeClass(status) {
  if (status === "Macet") return "bg-red-100 text-red-700";
  if (status === "Agak Macet") return "bg-yellow-100 text-yellow-700";
  return "bg-green-100 text-green-700";
}