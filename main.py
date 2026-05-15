"""
main.py — Entry point for Pedestrian Detection System

Usage examples
--------------
  # Webcam — sauvegarde automatique dans outputs/
  python main.py

  # Image
  python main.py --source assets/image1.jpg

  # Vidéo avec sauvegarde explicite
  python main.py --source assets/video.mp4 --output outputs/result.mp4

  # Sauvegarde auto (timestamp) sans affichage
  python main.py --source assets/video.mp4 --no-display

  # Modèle plus précis
  python main.py --source assets/image1.jpg --model yolov5m --conf 0.60
"""

import argparse
import sys
import csv
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.detector import PedestrianDetector


def parse_args():
    p = argparse.ArgumentParser(
        description="Real-time pedestrian detection — YOLOv5 + OpenCV"
    )
    p.add_argument("--source", default="0",
                   help="0=webcam, chemin image ou vidéo")
    p.add_argument("--model", default="yolov5s",
                   choices=["yolov5n", "yolov5s", "yolov5m", "yolov5l", "yolov5x"])
    p.add_argument("--conf",   type=float, default=0.45)
    p.add_argument("--iou",    type=float, default=0.45)
    p.add_argument("--output", default=None,
                   help="Chemin de sauvegarde (auto si non spécifié)")
    p.add_argument("--no-display",  action="store_true")
    p.add_argument("--no-track",    action="store_true")
    p.add_argument("--no-save",     action="store_true",
                   help="Désactive la sauvegarde automatique")
    p.add_argument("--device", default=None)
    return p.parse_args()


def auto_output_path(source, ext: str) -> str:
    """Génère un nom de fichier avec timestamp dans outputs/."""
    Path("outputs").mkdir(exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(source).stem if isinstance(source, str) else "webcam"
    return str(Path("outputs") / f"{stem}_{ts}{ext}")


def save_csv(stats: list, csv_path: str):
    """Sauvegarde les stats frame par frame dans un CSV."""
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "pedestrians", "fps"])
        writer.writeheader()
        writer.writerows(stats)
    print(f"[Main] Stats CSV  → {csv_path}")


def main():
    args = parse_args()

    detector = PedestrianDetector(
        model_name     = args.model,
        conf_threshold = args.conf,
        iou_threshold  = args.iou,
        device         = args.device,
        track          = not args.no_track,
    )

    source = args.source
    if source.isdigit():
        source = int(source)

    img_exts   = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}

    # ── Résolution du chemin de sortie ────────────────────────────────
    save_path = None
    csv_path  = None

    if not args.no_save:
        if args.output:
            save_path = args.output
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            # Sauvegarde automatique avec timestamp
            if isinstance(source, int):
                ext = ".mp4"
            else:
                src_ext = Path(source).suffix.lower()
                ext = src_ext if src_ext in img_exts | video_exts else ".mp4"
            save_path = auto_output_path(source, ext)

        # CSV uniquement pour vidéo/webcam
        is_video = isinstance(source, int) or (
                isinstance(source, str) and Path(source).suffix.lower() in video_exts
        )
        if is_video:
            csv_path = save_path.replace(Path(save_path).suffix, "_stats.csv")

    # ── Dispatch ──────────────────────────────────────────────────────
    if isinstance(source, int):
        print(f"[Main] Webcam {source}  →  sauvegarde : {save_path or 'désactivée'}")
        detector.detect_video(
            source    = source,
            save_path = save_path,
            display   = not args.no_display,
        )

    elif isinstance(source, str) and Path(source).suffix.lower() in img_exts:
        print(f"[Main] Image : {source}  →  sauvegarde : {save_path or 'désactivée'}")
        detector.detect_image(
            image_path = source,
            show       = not args.no_display,
            save_path  = save_path,
        )
        if save_path:
            print(f"[Main] Image  → {save_path}")

    elif isinstance(source, str) and Path(source).suffix.lower() in video_exts:
        print(f"[Main] Vidéo : {source}  →  sauvegarde : {save_path or 'désactivée'}")
        detector.detect_video(
            source    = source,
            save_path = save_path,
            display   = not args.no_display,
        )

    else:
        print(f"[Main] Source inconnue : {source}")
        sys.exit(1)

    # ── Sauvegarde CSV des stats ──────────────────────────────────────
    if csv_path and detector.fps_history:
        stats = [
            {"frame": i, "pedestrians": "N/A", "fps": round(fps, 2)}
            for i, fps in enumerate(detector.fps_history)
        ]
        save_csv(stats, csv_path)

    # ── Résumé final ──────────────────────────────────────────────────
    if detector.fps_history:
        avg = sum(detector.fps_history) / len(detector.fps_history)
        print(f"[Main] FPS moyen : {avg:.1f}")
    if save_path:
        print(f"[Main] Résultat  → {save_path}")


if __name__ == "__main__":
    main()