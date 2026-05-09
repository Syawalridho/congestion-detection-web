WORLD_BOUNDS = (-30, 30, -30, 30)

GRID_SIZE_M = 1.5
SLOW_SPEED_KMH = 10.0
ANALYTICS_OUTPUT_DIR = "outputs/analytics"

# ZONA BERBASIS WORLD/METER
# Dipakai untuk hitung count, speed histogram, turning movement
ZONES = {
    "east_in":  [(8, -5), (30, -5), (30, 0), (8, 0)],
    "east_out": [(8, 1), (30, 1), (30, 6), (8, 6)],

    "west_in":  [(-30, -6), (-8, -6), (-8, -1), (-30, -1)],
    "west_out": [(-30, 0), (-8, 0), (-8, 5), (-30, 5)],
}

ENTRY_ZONES = {"east_in", "west_in"}
EXIT_ZONES = {"east_out", "west_out"}
COUNT_ZONES = set(ZONES.keys())


# ZONA BERBASIS PIXEL FRAME
# Dipakai untuk menggambar angka di atas gambar asli.
# Karena RESIZE kamu 960x540, koordinat ini mengikuti ukuran itu.
# NANTI kamu wajib sesuaikan dengan jalan asli.
PIXEL_ZONES = {
    "east_in": [
        (710, 250),
        (940, 250),
        (940, 285),
        (710, 285),
    ],

    "east_out": [
        (710, 285),
        (940, 285),
        (940, 325),
        (710, 325),
    ],

    "west_in": [
        (20, 220),
        (250, 220),
        (250, 260),
        (20, 260),
    ],

    "west_out": [
        (20, 260),
        (250, 260),
        (250, 300),
        (20, 300),
    ],
}