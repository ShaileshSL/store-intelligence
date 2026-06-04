"""
tracker.py — ByteTrack wrapper with Re-ID support.

ByteTrack is preferred over DeepSORT for crowded scenes because it uses
IoU + Kalman filter without requiring a separate Re-ID model per frame,
which keeps latency low. Re-ID is handled post-hoc in detect.py using
appearance embeddings for cross-clip matching.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    # pip install ultralytics already ships ByteTrack internally
    # We use it via the YOLO tracker= parameter, but can also wrap manually.
    from ultralytics.trackers.byte_tracker import BYTETracker
    from types import SimpleNamespace
    _BT_AVAILABLE = True
except ImportError:
    _BT_AVAILABLE = False
    logger.warning("ByteTrack not available — falling back to centroid tracker")


class ByteTrackWrapper:
    """
    Thin wrapper around BYTETracker that normalises input/output
    to our internal dict format.
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        frame_rate: int = 30,
    ):
        if _BT_AVAILABLE:
            args = SimpleNamespace(
                track_thresh=track_thresh,
                track_buffer=track_buffer,
                match_thresh=match_thresh,
                mot20=False,
            )
            self.tracker = BYTETracker(args, frame_rate=frame_rate)
        else:
            self.tracker = None
            self._fallback = CentroidTracker()

    def update(self, detections: list[dict], frame: np.ndarray) -> list[dict]:
        if self.tracker is None:
            return self._fallback.update(detections)

        if not detections:
            self.tracker.update(np.empty((0, 5)), frame.shape[:2], frame.shape[:2])
            return []

        # Build [x1, y1, x2, y2, conf] array
        dets_np = np.array([
            [d["bbox"][0], d["bbox"][1], d["bbox"][2], d["bbox"][3], d["confidence"]]
            for d in detections
        ], dtype=np.float32)

        tracks = self.tracker.update(dets_np, frame.shape[:2], frame.shape[:2])
        if tracks is None or len(tracks) == 0:
            return []

        results = []
        for track in tracks:
            tid = int(track.track_id)
            x1, y1, x2, y2 = track.tlbr
            conf = float(track.score)

            # Try to match back to original detection for is_staff flag
            is_staff = _match_staff_flag(detections, (x1, y1, x2, y2))

            results.append({
                "track_id": tid,
                "bbox": (x1, y1, x2, y2),
                "confidence": conf,
                "is_staff": is_staff,
            })
        return results


class CentroidTracker:
    """
    Simple fallback centroid tracker when ByteTrack is unavailable.
    Good enough for unit tests; not for production use.
    """

    def __init__(self, max_disappeared: int = 30):
        self.next_id = 0
        self.objects: dict[int, tuple] = {}     # id → centroid
        self.disappeared: dict[int, int] = {}
        self.max_disappeared = max_disappeared

    def update(self, detections: list[dict]) -> list[dict]:
        if not detections:
            for tid in list(self.disappeared):
                self.disappeared[tid] += 1
                if self.disappeared[tid] > self.max_disappeared:
                    del self.objects[tid]
                    del self.disappeared[tid]
            return []

        centroids = [_bbox_centroid(d["bbox"]) for d in detections]
        if not self.objects:
            for c, det in zip(centroids, detections):
                self.objects[self.next_id] = c
                self.disappeared[self.next_id] = 0
                self.next_id += 1
            return [{"track_id": i, **d} for i, d in enumerate(detections)]

        # Match existing tracks to new centroids via minimum distance
        obj_ids = list(self.objects.keys())
        obj_cents = list(self.objects.values())

        D = np.linalg.norm(
            np.array(obj_cents)[:, None, :] - np.array(centroids)[None, :, :],
            axis=2,
        )
        rows = D.min(1).argsort()
        cols = D.argmin(1)[rows]

        used_rows, used_cols = set(), set()
        matched: dict[int, int] = {}   # track_id → detection_idx

        for r, c in zip(rows, cols):
            if r in used_rows or c in used_cols:
                continue
            if D[r, c] > 50:   # pixel distance threshold
                continue
            tid = obj_ids[r]
            matched[tid] = c
            self.objects[tid] = centroids[c]
            self.disappeared[tid] = 0
            used_rows.add(r)
            used_cols.add(c)

        # Unmatched tracks
        for r in range(len(obj_ids)):
            if r not in used_rows:
                tid = obj_ids[r]
                self.disappeared[tid] += 1
                if self.disappeared[tid] > self.max_disappeared:
                    del self.objects[tid]
                    del self.disappeared[tid]

        # New tracks for unmatched detections
        results = []
        for c, (cent, det) in enumerate(zip(centroids, detections)):
            # Find matching track
            track_id = None
            for tid, ci in matched.items():
                if ci == c:
                    track_id = tid
                    break
            if track_id is None:
                track_id = self.next_id
                self.objects[track_id] = cent
                self.disappeared[track_id] = 0
                self.next_id += 1
            results.append({"track_id": track_id, **det})

        return results


def _bbox_centroid(bbox: tuple) -> tuple:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def _match_staff_flag(detections: list[dict], bbox: tuple) -> bool:
    """Find the detection that best overlaps this track bbox and return its staff flag."""
    best_iou = 0.0
    best_staff = False
    for det in detections:
        iou = _iou(det["bbox"], bbox)
        if iou > best_iou:
            best_iou = iou
            best_staff = det.get("is_staff", False)
    return best_staff


def _iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0
