import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import argparse


try:
    from src.visual.label import LabelDrawer
    
    #from src.calculation.speed import SpeedEstimator
    from src.calculation.speed_flow import SpeedEstimator
    #from src.calculation.speed2 import SpeedEstimator
    
    from src.config import (
        VIDEO_PATH,
        RESIZE,
        SHOW_BINARY_MASK,
        MODE,
        USE_ROI,
        FORCE_FPS,
    )

    from src.analytics.analytics_manager import AnalyticsManager
    from src.analytics.analytics_config import (
        WORLD_BOUNDS,
        GRID_SIZE_M,
        SLOW_SPEED_KMH,
        ANALYTICS_OUTPUT_DIR,
        ZONES,
        ENTRY_ZONES,
        EXIT_ZONES,
        COUNT_ZONES,
        PIXEL_ZONES,
    )

    from src.segmentasi.seg import SegROI
    from src.detection.Detection import VehicleDetector
    
    from src.Tracking.track import VehicleTracker
    #from src.Tracking.track_old import VehicleTracker
    
    #from src.triangulasi.triangulasi import Triangulator
    from src.triangulasi.triangulasi2 import Triangulator

    from src.analytics.analytics_manager import AnalyticsManager

except ImportError:
    from visual.label import LabelDrawer
    
    #from calculation.speed import SpeedEstimator
    from calculation.speed_flow import SpeedEstimator
    #from calculation.speed2 import SpeedEstimator
    
    from config import (
        VIDEO_PATH,
        RESIZE,
        SHOW_BINARY_MASK,
        MODE,
        USE_ROI,
        FORCE_FPS,
    )

    from analytics.analytics_manager import AnalyticsManager
    from analytics.analytics_config import (
        WORLD_BOUNDS,
        GRID_SIZE_M,
        SLOW_SPEED_KMH,
        ANALYTICS_OUTPUT_DIR,
        ZONES,
        ENTRY_ZONES,
        EXIT_ZONES,
        COUNT_ZONES,
        PIXEL_ZONES,
    )

    from segmentasi.seg import SegROI
    from detection.Detection import VehicleDetector
    
    from Tracking.track import VehicleTracker
    #from Tracking.track_old import VehicleTracker

    #from triangulasi.triangulasi import Triangulator
    from triangulasi.triangulasi2 import Triangulator

    from analytics.analytics_manager import AnalyticsManager


def main(video_path_override=None, output_dir_override=None):
    VIDEO_PATH = (
        video_path_override
        if video_path_override is not None
        else VIDEO_PATH
    )

    output_dir = (
        output_dir_override
        if output_dir_override is not None
        else ANALYTICS_OUTPUT_DIR
    )


    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {VIDEO_PATH}")

    detector = VehicleDetector()
    tracker = VehicleTracker()
    triangulator = Triangulator()
    speed_estimator = SpeedEstimator()
    label_drawer = LabelDrawer()

    if USE_ROI:
        seg_roi = SegROI()
        roi_mask = seg_roi.build_static_roi_mask(cap)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    else:
        seg_roi = None
        roi_mask = None

    if RESIZE is not None:
        frame_w, frame_h = RESIZE
    else:
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    triangulator.setup(frame_w, frame_h)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = FORCE_FPS if FORCE_FPS is not None else 30.0

    analytics = AnalyticsManager(
        fps=fps,
        world_bounds=WORLD_BOUNDS,
        zones=ZONES,
        entry_zones=ENTRY_ZONES,
        exit_zones=EXIT_ZONES,
        count_zones=COUNT_ZONES,
        grid_size_m=GRID_SIZE_M,
        slow_speed_kmh=SLOW_SPEED_KMH,
        output_dir=output_dir,
        frame_size=(frame_w, frame_h),
        pixel_zones=PIXEL_ZONES,
    )

    if roi_mask is not None and analytics.frame_heatmap is not None:
        analytics.frame_heatmap.set_roi_mask(roi_mask)

    print(f"[INFO] Mode jalan: {MODE}")
    print("[INFO] Tekan q untuk keluar.")
    print("[INFO] Analytics aktif.")

    frame_idx = 0
    base_frame_for_overlay = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if seg_roi is not None:
            frame = seg_roi.resize_frame(frame, RESIZE)
        elif RESIZE is not None:
            frame = cv2.resize(frame, RESIZE, interpolation=cv2.INTER_LINEAR)
        
        if base_frame_for_overlay is None:
            base_frame_for_overlay = frame.copy()

        if MODE == "tracking":
            vis, objects = tracker.run_on_frame(frame, roi_mask, seg_roi)

        elif MODE == "detection":
            result = detector.run_on_frame(frame)

            # Kalau detection kamu belum return objects,
            # analytics tidak bisa jalan dari mode detection.
            if isinstance(result, tuple):
                vis, objects = result
            else:
                vis = result
                objects = []

        else:
            raise ValueError("MODE harus 'detection' atau 'tracking'")

        objects = triangulator.add_world_coordinates(objects)

        time_sec = frame_idx / fps
        objects = speed_estimator.update(objects, time_sec)

        stable_objects = []

        for obj in objects:
            speed_kmh = obj.get("speed_kmh", None)
            hits = obj.get("hits", obj.get("track_age", 0))
            lost_frames = obj.get("lost_frames", 0)

            # Track baru sering speed 0 / belum stabil
            if hits < 8:
                continue

            # Baru muncul ulang setelah hilang jangan langsung dihitung
            if lost_frames > 0:
                continue

            # Jangan masukkan speed kosong atau sangat kecil ke heatmap kemacetan
            if speed_kmh is None:
                continue

            speed_kmh = float(speed_kmh)

            if speed_kmh <= 1.0:
                continue

            stable_objects.append(obj)
            
        analytics.update(objects, frame_idx)

        vis = label_drawer.draw(vis, objects)

        if SHOW_BINARY_MASK and roi_mask is not None:
            cv2.imshow("ROI Mask (Frozen)", (roi_mask * 255).astype("uint8"))

        cv2.imshow("Main Output", vis)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    print("[INFO] Video selesai. Menyimpan hasil analytics...")
    analytics.save_outputs(base_frame=base_frame_for_overlay)
    print(f"[INFO] Hasil analytics tersimpan di: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", default=None)
    parser.add_argument("--output", default=None)

    args = parser.parse_args()

    main(
        video_path_override=args.video,
        output_dir_override=args.output,
    )