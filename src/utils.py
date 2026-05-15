"""
utils.py — Shared utilities for the pedestrian detection pipeline.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

PALETTE = [
    (0, 200, 255), (0, 255, 150), (255, 100, 0),
    (200, 0, 255), (255, 220, 0), (0, 150, 255),
    (255, 60, 120), (80, 255, 80),
]


def color_for_id(track_id: int) -> Tuple[int, int, int]:
    return PALETTE[track_id % len(PALETTE)]


def draw_bounding_box(
        frame: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        track_id: int,
        conf: float,
        alpha: float = 0.12,
) -> np.ndarray:
    color   = color_for_id(track_id)
    overlay = frame.copy()

    # Filled transparent rect
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    # Solid border
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Corner accents (L-shaped corners for a modern look)
    corner_len = 12
    thickness  = 3
    # Top-left
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, thickness)
    # Top-right
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, thickness)
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, thickness)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness)

    # Label
    label = f"ID {track_id}  {conf:.0%}"
    (lw, lh), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - lh - bl - 4), (x1 + lw + 6, y1), color, -1)
    cv2.putText(
        frame, label, (x1 + 3, y1 - bl - 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA,
    )

    # Centroid dot
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.circle(frame, (cx, cy), 4, color, -1)

    return frame


def draw_trace(frame: np.ndarray, trace: List, track_id: int) -> np.ndarray:
    """Draw the motion trail of a tracked object."""
    color = color_for_id(track_id)
    for i in range(1, len(trace)):
        thickness = max(1, int(3 * i / len(trace)))
        cv2.line(
            frame,
            tuple(trace[i - 1]),
            tuple(trace[i]),
            color,
            thickness,
        )
    return frame


def draw_count_banner(frame: np.ndarray, count: int) -> np.ndarray:
    cv2.rectangle(frame, (0, 0), (280, 42), (15, 15, 15), -1)
    cv2.putText(
        frame, f"Pedestrians: {count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2, cv2.LINE_AA,
    )
    return frame


def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    h, w = frame.shape[:2]
    cv2.putText(
        frame, f"FPS: {fps:.1f}",
        (10, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 2,
    )
    return frame


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────

def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def get_video_writer(
        output_path: str,
        width: int,
        height: int,
        fps: float = 30.0,
) -> cv2.VideoWriter:
    ensure_dir(str(Path(output_path).parent))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(output_path, fourcc, fps, (width, height))