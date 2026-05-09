export const initialRoads = [
  {
    id: "ahmad-yani",
    name: "Jl. Ahmad Yani",
    lastUpdated: "Hari ini, 16:00",
    status: "Macet",

    times: [
      {
        label: "12:00",
        status: "Macet",
        avgSpeed: 9.6,
        vehicleCount: 121,
        congestionIndex: 82,
        heatmaps: {
          congestion: "../../public/heatmaps/heatmap-1200-congestion.png",
          speed: "../../public/heatmaps/heatmap-1200-speed.png",
          dwell: "../../public/heatmaps/heatmap-1200-dwell.png",
        },
      },
      {
        label: "09:00",
        status: "Agak Macet",
        avgSpeed: 18.4,
        vehicleCount: 103,
        congestionIndex: 55,
        heatmaps: {
          // congestion: "/heatmaps/ahmad-yani-0900-congestion.png",
          // speed: "/heatmaps/ahmad-yani-0900-speed.png",
          // dwell: "/heatmaps/ahmad-yani-0900-dwell.png",
        },
      },
      {
        label: "12:00",
        status: "Macet",
        avgSpeed: 9.6,
        vehicleCount: 121,
        congestionIndex: 82,
        heatmaps: {},
      },
      {
        label: "16:00",
        status: "Macet",
        avgSpeed: 8.1,
        vehicleCount: 139,
        congestionIndex: 88,
        heatmaps: {},
      },
      {
        label: "18:00",
        status: "Agak Macet",
        avgSpeed: 15.9,
        vehicleCount: 112,
        congestionIndex: 62,
        heatmaps: {},
      },
    ],

    directions: [
      { name: "Barat → Timur", count: 241, avgSpeed: 8.9 },
      { name: "Timur → Barat", count: 187, avgSpeed: 10.4 },
    ],
  },

  {
    id: "manyar",
    name: "Jl. Manyar Kertoarjo",
    lastUpdated: "Kemarin, 17:00",
    status: "Agak Macet",

    times: [
      {
        label: "12:00",
        status: "Agak Macet",
        avgSpeed: 17.8,
        vehicleCount: 94,
        congestionIndex: 58,
        heatmaps: {},
      },
      {
        label: "17:00",
        status: "Macet",
        avgSpeed: 11.2,
        vehicleCount: 109,
        congestionIndex: 73,
        heatmaps: {},
      },
    ],

    directions: [
      { name: "Utara → Selatan", count: 142, avgSpeed: 16.5 },
      { name: "Selatan → Utara", count: 119, avgSpeed: 19.1 },
    ],
  },

  {
    id: "bundaran-its",
    name: "Bundaran ITS",
    lastUpdated: "2 hari lalu, 13:00",
    status: "Lancar",

    times: [
      {
        label: "09:00",
        status: "Lancar",
        avgSpeed: 30.1,
        vehicleCount: 82,
        congestionIndex: 24,
        heatmaps: {},
      },
      {
        label: "13:00",
        status: "Lancar",
        avgSpeed: 27.4,
        vehicleCount: 91,
        congestionIndex: 31,
        heatmaps: {},
      },
    ],

    directions: [
      { name: "Masuk Barat → Keluar Timur", count: 73, avgSpeed: 28.2 },
      { name: "Masuk Timur → Keluar Barat", count: 61, avgSpeed: 26.9 },
      { name: "Masuk Selatan → Keluar Utara", count: 39, avgSpeed: 27.1 },
    ],
  },
];