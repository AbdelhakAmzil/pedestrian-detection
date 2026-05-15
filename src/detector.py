"""
detector.py — Pedestrian Detection Core Module
Uses YOLOv5 for detection + OpenCV for post-processing
"""

import cv2
import torch
import numpy as np
import time
from typing import List, Dict

PALETTE = [
    (0, 200, 255), (0, 255, 150), (255, 100, 0),
    (200, 0, 255), (255, 220, 0), (0, 150, 255),
    (255, 60, 120), (80, 255, 80),
]


class PedestrianDetector:
    """Real-time pedestrian detector using YOLOv5 + OpenCV post-processing."""

    PERSON_CLASS_ID = 0

    def __init__(
            self,
            model_name: str = "yolov5s",
            conf_threshold: float = 0.45,
            iou_threshold: float = 0.45,
            device: str = None,
            track: bool = True,
            max_disappeared: int = 30,
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold  = iou_threshold
        self.track          = track

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"[Detector] Loading {model_name} on {self.device} …")
        self.model = torch.hub.load(
            "ultralytics/yolov5",
            model_name,
            pretrained=True,
            verbose=False,
        )
        self.model.to(self.device)
        self.model.conf = conf_threshold
        self.model.iou  = iou_threshold
        self.model.classes = [self.PERSON_CLASS_ID]
        print("[Detector] Model ready ✓")

        self._next_id: int = 0
        self._tracked: Dict[int, np.ndarray] = {}
        self._disappeared: Dict[int, int] = {}
        self._max_gone = max_disappeared
        self.fps_history: List[float] = []

    def detect_image(self, image_path: str, show: bool = True, save_path: str = None):
        """Run detection on a single image file."""
        frame = cv2.imread(image_path)
        if frame is None:
            raise FileNotFoundError(f"Cannot open image: {image_path}")
        result = self._process_frame(frame)
        if show:
            cv2.imshow("Pedestrian Detection", result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        if save_path is not None:
            cv2.imwrite(save_path, result)
            print(f"[Detector] Saved to {save_path}")
        return result

    def detect_video(
            self,
            source=0,
            save_path: str = None,
            display: bool = True,
            max_frames: int = None,
    ):
        """Run detection on a video stream or file.
        source: int (webcam index) or str (video file path)
        """
        if isinstance(source, str):
            cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(int(source))

        if not cap.isOpened():
            raise IOError(f"Cannot open video source: {source}")

        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0

        writer = None
        if save_path is not None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(save_path, fourcc, fps_in, (width, height))

        frame_count = 0
        print("[Detector] Processing video – press  q  to quit …")

        try:
            while True:
                t0 = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    break
                if max_frames is not None and frame_count >= max_frames:
                    break

                result = self._process_frame(frame)
                elapsed = time.perf_counter() - t0
                fps = 1.0 / max(elapsed, 1e-6)
                self.fps_history.append(fps)

                cv2.putText(
                    result, f"FPS: {fps:.1f}",
                    (10, height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2,
                )

                if writer is not None:
                    writer.write(result)
                if display:
                    cv2.imshow("Pedestrian Detection", result)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_count += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()

        avg_fps = float(np.mean(self.fps_history)) if self.fps_history else 0.0
        print(f"\n[Detector] Done — {frame_count} frames | avg FPS: {avg_fps:.1f}")
        if save_path is not None:
            print(f"[Detector] Video saved → {save_path}")

    def _infer(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model(rgb, size=640)
        dets = results.xyxy[0].cpu().numpy()
        dets = dets[dets[:, 5] == self.PERSON_CLASS_ID]
        return dets[:, :5]

    def _centroid(self, box: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = box[:4].astype(int)
        return np.array([(x1 + x2) // 2, (y1 + y2) // 2])

    def _update_tracker(self, boxes: np.ndarray) -> Dict[int, int]:
        """Minimal centroid tracker. Returns box_index -> track_id mapping."""
        if len(boxes) == 0:
            for tid in list(self._disappeared):
                self._disappeared[tid] += 1
                if self._disappeared[tid] > self._max_gone:
                    del self._tracked[tid]
                    del self._disappeared[tid]
            return {}

        centroids = np.array([self._centroid(b) for b in boxes])

        if not self._tracked:
            for c in centroids:
                self._tracked[self._next_id] = c
                self._disappeared[self._next_id] = 0
                self._next_id += 1
            return {i: i for i in range(len(boxes))}

        track_ids = list(self._tracked.keys())
        old_ctrs  = np.array(list(self._tracked.values()))
        dist_matrix = np.linalg.norm(old_ctrs[:, None] - centroids[None, :], axis=2)

        matched_rows, matched_cols = set(), set()
        assignment: Dict[int, int] = {}

        rows = dist_matrix.min(axis=1).argsort()
        cols = dist_matrix.argmin(axis=1)
        for r in rows:
            c = int(cols[r])
            if r in matched_rows or c in matched_cols:
                continue
            if dist_matrix[r, c] > 80:
                continue
            # ligne 190 — tid vient de track_ids[r] qui est une clé de dict
            tid = int(track_ids[r])
            assignment[c] = tid
            self._tracked[tid] = centroids[c]
            self._disappeared[tid] = 0
            matched_rows.add(r)
            matched_cols.add(c)

        # ligne 198 — tid vient du enumerate(), même problème
        for r, tid in enumerate(track_ids):
            tid = int(tid)
            if r not in matched_rows:
                self._disappeared[tid] += 1
                if self._disappeared[tid] > self._max_gone:
                    del self._tracked[tid]
                    del self._disappeared[tid]

        for c in range(len(boxes)):
            if c not in matched_cols:
                assignment[c] = self._next_id
                self._tracked[self._next_id] = centroids[c]
                self._disappeared[self._next_id] = 0
                self._next_id += 1

        return assignment

    def _draw(self, frame: np.ndarray, boxes: np.ndarray, assignment: Dict[int, int]) -> np.ndarray:
        """Draw bounding boxes, IDs and count on frame."""
        overlay = frame.copy()
        count   = len(boxes)

        for i, box in enumerate(boxes):
            x1, y1, x2, y2, conf = box
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            tid   = assignment.get(i, -1)
            color = PALETTE[tid % len(PALETTE)] if tid >= 0 else (200, 200, 200)

            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            alpha = 0.12
            frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
            overlay = frame.copy()

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"ID {tid}  {conf:.0%}" if tid >= 0 else f"{conf:.0%}"
            (lw, lh), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - lh - bl - 4), (x1 + lw + 6, y1), color, -1)
            cv2.putText(
                frame, label,
                (x1 + 3, y1 - bl - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA,
            )

            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.circle(frame, (cx, cy), 4, color, -1)

        banner = f"Pedestrians: {count}"
        cv2.rectangle(frame, (0, 0), (260, 38), (20, 20, 20), -1)
        cv2.putText(
            frame, banner,
            (10, 27),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 220, 255), 2, cv2.LINE_AA,
        )

        return frame

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        boxes = self._infer(frame)
        assignment = self._update_tracker(boxes) if self.track else {i: -1 for i in range(len(boxes))}
        return self._draw(frame, boxes, assignment)