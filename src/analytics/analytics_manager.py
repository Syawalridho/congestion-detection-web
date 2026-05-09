from pathlib import Path
try:
  from src.analytics.vehicle_state import VehicleState
  from src.heatmap.frame_heatmap_builder import FrameHeatmapBuilder
  from src.heatmap.heatmap_builder import HeatmapBuilder
  from src.analytics.zone_counter import ZoneCounter
  from src.analytics.speed_stats import SpeedStatistics
  from src.analytics.turning_overlay import TurningOverlay
  from src.analytics.turning_movement import TurningMovement
  from src.analytics.chart import ChartGenerator
  from src.analytics.export_json import JsonExporter
  from src.analytics.utils import ensure_dir

except ImportError:
  from .vehicle_state import VehicleState
  from src.heatmap.frame_heatmap_builder import FrameHeatmapBuilder
  from src.heatmap.heatmap_builder import HeatmapBuilder
  from .zone_counter import ZoneCounter
  from .speed_stats import SpeedStatistics
  from .turning_movement import TurningMovement
  from .turning_overlay import TurningOverlay
  from .chart import ChartGenerator
  from .export_json import JsonExporter
  from .utils import ensure_dir


class AnalyticsManager:
    def __init__(
        self,
        fps,
        world_bounds,
        zones,
        entry_zones,
        exit_zones,
        count_zones,
        grid_size_m=1.5,
        slow_speed_kmh=15.0,
        sample_speed_every_sec=1.0,
        output_dir="outputs/analytics",
        frame_size=None,
        pixel_zones=None,
    ):
        self.fps = fps
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

        self.vehicles = {}

        self.heatmap = HeatmapBuilder(
            world_bounds=world_bounds,
            grid_size_m=grid_size_m,
            slow_speed_kmh=slow_speed_kmh,
        )

        self.zone_counter = ZoneCounter(
            zones=zones,
            count_zones=count_zones,
        )

        self.speed_stats = SpeedStatistics(
            sample_every_sec=sample_speed_every_sec,
        )

        self.turning = TurningMovement(
            entry_zones=entry_zones,
            exit_zones=exit_zones,
        )

        self.chart = ChartGenerator()
        self.exporter = JsonExporter()

        self.frame_heatmap = None
        if frame_size is not None:
            self.frame_heatmap = FrameHeatmapBuilder(
                frame_size=frame_size,
                slow_speed_kmh=slow_speed_kmh,
                alpha=0.45,
                blur_sigma=5,
                roi_mask=None,
                use_bbox_area=True,
                min_speed_for_freeflow=35.0,
            )

        self.turning_overlay = None
        if pixel_zones is not None:
            self.turning_overlay = TurningOverlay(pixel_zones)

    def _get_track_id(self, obj):
        return obj.get("track_id", obj.get("id", None))

    def _get_world(self, obj):
        if obj.get("world_smooth") is not None:
            return obj["world_smooth"]

        if obj.get("world") is not None:
            return obj["world"]

        if "world_x" in obj and "world_y" in obj:
            return obj["world_x"], obj["world_y"]

        return None

    def _get_speed(self, obj):
        if obj.get("speed_kmh") is not None:
            return obj["speed_kmh"]

        if obj.get("speed_mps") is not None:
            return obj["speed_mps"] * 3.6

        return None

    def update(self, objects, frame_idx):
        time_sec = frame_idx / self.fps

        for obj in objects:
            track_id = self._get_track_id(obj)
            world = self._get_world(obj)
            speed_kmh = self._get_speed(obj)

            if track_id is None:
                continue

            state = self.vehicles.setdefault(int(track_id), VehicleState())

            if state.last_time is None:
                dt = 1.0 / self.fps
            else:
                dt = max(1.0 / self.fps, time_sec - state.last_time)

            # heatmap pixel-frame untuk overlay gambar asli
            if self.frame_heatmap is not None:
                self.frame_heatmap.update(obj, dt)

            # analytics berbasis world coordinate
            if world is not None:
                x, y = world

                self.heatmap.update(x, y, speed_kmh, dt)

                inside_zones = self.zone_counter.get_inside_zones(x, y)
                entered_zones = self.zone_counter.update(state, inside_zones, time_sec)

                self.speed_stats.update(state, inside_zones, speed_kmh, time_sec)
                self.turning.update(state, entered_zones)

                state.history.append({
                    "time_sec": time_sec,
                    "x": x,
                    "y": y,
                    "speed_kmh": speed_kmh,
                })

            state.last_time = time_sec

    def save_outputs(self, base_frame=None):
        # heatmap lama berbasis world/grid
        self.heatmap.save_heatmap_image(
            str(self.output_dir / "heatmap_congestion_grid.png"),
            mode="slow",
        )

        self.heatmap.save_heatmap_image(
            str(self.output_dir / "heatmap_dwell_grid.png"),
            mode="dwell",
        )

        self.heatmap.save_heatmap_image(
            str(self.output_dir / "heatmap_speed_grid.png"),
            mode="speed",
        )

        # heatmap baru overlay ke frame asli
        if base_frame is not None and self.frame_heatmap is not None:
            self.frame_heatmap.save_overlay(
                base_frame,
                str(self.output_dir / "overlay_congestion.png"),
                mode="slow",
            )

            self.frame_heatmap.save_overlay(
                base_frame,
                str(self.output_dir / "overlay_dwell.png"),
                mode="dwell",
            )

            self.frame_heatmap.save_overlay(
                base_frame,
                str(self.output_dir / "overlay_speed.png"),
                mode="speed",
            )

        self.chart.save_zone_count_bar(
            self.zone_counter.zone_total_counts,
            str(self.output_dir / "zone_counts.png"),
        )

        for zone_name in self.speed_stats.zone_speed_samples.keys():
            self.chart.save_speed_histogram(
                self.speed_stats.zone_speed_samples,
                zone_name,
                str(self.output_dir / f"speed_hist_{zone_name}.png"),
            )

        # overlay angka masuk-keluar ke frame
        if base_frame is not None and self.turning_overlay is not None:
            self.turning_overlay.save_zone_counts_overlay(
                base_frame,
                self.zone_counter.zone_total_counts,
                str(self.output_dir / "zone_counts_overlay.png"),
            )

            self.turning_overlay.save_turning_overlay(
                base_frame,
                self.turning.turn_counts,
                str(self.output_dir / "turning_overlay.png"),
            )

        self.exporter.save(
            str(self.output_dir / "summary.json"),
            {
                "zone_total_counts": self.zone_counter.zone_total_counts,
                "zone_counts_by_minute": self.zone_counter.zone_counts_by_minute,
                "turn_counts": self.turning.turn_counts,
                "dwell_heat": self.heatmap.dwell_heat,
                "slow_heat": self.heatmap.slow_heat,
                "avg_speed_grid": self.heatmap.get_average_speed_grid(),
            },
        )