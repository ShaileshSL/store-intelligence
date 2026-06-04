#!/usr/bin/env python3
"""
detect.py — CCTV detection pipeline for Store Intelligence System
Brigade Road, Bangalore (ST1008)

Detection strategy:
  Primary:  YOLOv8m person detection + ByteTrack (if ultralytics installed)
  Fallback: OpenCV MOG2 background subtraction + centroid tracker (no GPU needed)

Usage:
    python detect.py --clip dataset/clips/ST1008__CAM_1.mp4 \\
                     --store-id ST1008 \\
                     --camera-id CAM_1 \\
                     --layout dataset/store_layout.json \\
                     --clip-start 2026-04-10T20:10:27Z \\
                     --output events_output/cam1.jsonl \\
                     --api-url http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ── Optional YOLO import ───────────────────────────────────────────────────────
try:
    from ultralytics import YOLO as _YOLO
    _YOLO_OK = True
except ImportError:
    _YOLO_OK = False
    logger.info("ultralytics not installed — using MOG2 background subtraction fallback")

from emit import EventEmitter, build_event


# ── Zone definitions for 1920x1080 CCTV footage ───────────────────────────────
# Calibrated from actual Brigade Road Bangalore store footage (CAM_1.mp4)
# Format: (x1, y1, x2, y2)
ZONES_1920x1080 = {
    "THE_FACE_SHOP": (280,  0,   560,  200),
    "GOOD_VIBES":    (560,  0,   820,  200),
    "DERMDOC":       (820,  0,   1050, 200),
    "MINIMALIST":    (1050, 0,   1280, 200),
    "AQUALOGICA":    (1280, 0,   1520, 200),
    "FRAGRANCE":     (0,    300, 350,  750),
    "FOH":           (350,  200, 1100, 750),
    "MAKEUP_UNIT":   (500,  450, 950,  850),
    "BILLING":       (1400, 200, 1920, 800),
}

# Entry threshold — people crossing x < this from outside are ENTRY
ENTRY_THRESHOLD_X = 180   # left edge of frame
EXIT_THRESHOLD_X  = 180


def scale_zones(zones: dict, frame_w: int, frame_h: int) -> dict:
    """Scale zone coordinates if video is not 1920x1080."""
    if frame_w == 1920 and frame_h == 1080:
        return zones
    sx, sy = frame_w / 1920, frame_h / 1080
    return {
        name: (int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy))
        for name, (x1, y1, x2, y2) in zones.items()
    }


def zone_of(cx: float, cy: float, zones: dict) -> Optional[str]:
    for name, (x1, y1, x2, y2) in zones.items():
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return name
    return None


def bbox_iou(a: tuple, b: tuple) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax1+aw, bx1+bw); iy2 = min(ay1+ah, by1+bh)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    union = aw*ah + bw*bh - inter
    return inter / union if union > 0 else 0.0


def is_staff_heuristic(frame: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """
    Staff wear dark solid uniforms.
    Check torso HSV: low saturation + low brightness = dark uniform.
    """
    torso = frame[y + h//3: y + 2*h//3, x: x+w]
    if torso.size == 0:
        return False
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean()) < 45 and float(hsv[:, :, 2].mean()) < 85


# ── YOLO-based detector ────────────────────────────────────────────────────────

class YOLODetector:
    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.35):
        logger.info("Loading YOLO model: %s", model_path)
        self.model = _YOLO(model_path)
        self.conf  = conf

    def detect(self, frame: np.ndarray) -> list[dict]:
        results = self.model(frame, classes=[0], conf=self.conf, verbose=False)
        out = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0])
                out.append({"bbox": (x1, y1, x2-x1, y2-y1), "confidence": conf})
        return out


# ── MOG2 fallback detector ─────────────────────────────────────────────────────

class MOG2Detector:
    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=400, varThreshold=50, detectShadows=False
        )
        self._kernel_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    def detect(self, frame: np.ndarray) -> list[dict]:
        fg = self.bg.apply(frame)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  self._kernel_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._kernel_close)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 4000:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if h < 80 or (w > 0 and h / w < 0.7):
                continue
            conf = min(0.92, area / 60000)
            out.append({"bbox": (x, y, w, h), "confidence": conf})
        return out


# ── Centroid tracker ───────────────────────────────────────────────────────────

class CentroidTracker:
    def __init__(self, max_lost: int = 45):
        self.next_id   = 1
        self.tracks: dict[int, dict] = {}
        self.lost:   dict[int, int]  = {}
        self.max_lost  = max_lost

    def update(self, detections: list[dict]) -> list[dict]:
        if not detections:
            for tid in list(self.lost):
                self.lost[tid] += 1
                if self.lost[tid] > self.max_lost:
                    self.tracks.pop(tid, None)
                    del self.lost[tid]
            return []

        new_cents = [
            (d["bbox"][0] + d["bbox"][2]//2, d["bbox"][1] + d["bbox"][3]//2)
            for d in detections
        ]

        if not self.tracks:
            for det, cent in zip(detections, new_cents):
                self.tracks[self.next_id] = {"cent": cent, **det}
                self.lost[self.next_id] = 0
                self.next_id += 1
            return [{"track_id": tid, **v} for tid, v in self.tracks.items()]

        # Match by minimum centroid distance
        track_ids   = list(self.tracks.keys())
        track_cents = [self.tracks[t]["cent"] for t in track_ids]
        D = np.linalg.norm(
            np.array(track_cents)[:, None, :] - np.array(new_cents)[None, :, :],
            axis=2
        )
        used_rows, used_cols = set(), set()
        matched: dict[int, int] = {}
        for r in D.min(axis=1).argsort():
            c = int(D[r].argmin())
            if r in used_rows or c in used_cols:
                continue
            if D[r, c] < 120:
                tid = track_ids[r]
                matched[tid] = c
                used_rows.add(r); used_cols.add(c)

        # Update matched
        for tid, ci in matched.items():
            self.tracks[tid].update({"cent": new_cents[ci], **detections[ci]})
            self.lost[tid] = 0

        # Age unmatched tracks
        for r, tid in enumerate(track_ids):
            if r not in used_rows:
                self.lost[tid] = self.lost.get(tid, 0) + 1
                if self.lost[tid] > self.max_lost:
                    self.tracks.pop(tid, None)
                    del self.lost[tid]

        # Register new tracks
        for ci, (det, cent) in enumerate(zip(detections, new_cents)):
            if ci not in used_cols:
                self.tracks[self.next_id] = {"cent": cent, **det}
                self.lost[self.next_id] = 0
                self.next_id += 1

        return [{"track_id": tid, **v} for tid, v in self.tracks.items()]


# ── Main pipeline ──────────────────────────────────────────────────────────────

def process_clip(
    clip_path: str,
    store_id: str,
    camera_id: str,
    layout: dict,
    clip_start_time: datetime,
    output_path: str = "events.jsonl",
    api_url: Optional[str] = None,
    live_mode: bool = False,
    model_path: str = "yolov8n.pt",
    conf_threshold: float = 0.35,
    max_frames: Optional[int] = None,
) -> list[dict]:

    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {clip_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    logger.info("Clip: %s | %dx%d @ %.1ffps | %d frames (%.1f min)",
                Path(clip_path).name, frame_w, frame_h, fps,
                total_frames, total_frames / fps / 60)

    # Build zone map scaled to actual resolution
    zones = scale_zones(ZONES_1920x1080, frame_w, frame_h)
    # Override with layout zones if provided
    if "zones" in layout:
        for zname, zdef in layout["zones"].items():
            if "rect" in zdef and len(zdef["rect"]) == 4:
                x1, y1, x2, y2 = zdef["rect"]
                sx, sy = frame_w/940, frame_h/510
                zones[zname] = (int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy))

    DWELL_FRAMES = int(30 * fps)
    LOST_FRAMES  = int(3  * fps)

    # Choose detector
    detector = None
    if _YOLO_OK and os.path.exists(model_path):
        try:
            detector = YOLODetector(model_path, conf_threshold)
            logger.info("Using YOLO detector")
        except Exception as e:
            logger.warning("YOLO load failed (%s) — falling back to MOG2", e)
    if detector is None:
        detector = MOG2Detector()
        logger.info("Using MOG2 background subtraction detector")

    tracker  = CentroidTracker(max_lost=LOST_FRAMES)
    emitter  = EventEmitter(output_path=output_path, api_url=api_url, live_mode=live_mode)

    # State
    sessions: dict[int, dict] = {}   # track_id → session state
    registry: dict[str, tuple] = {}  # visitor_id → last_bbox (for re-entry)
    all_events: list[dict] = []

    def emit(ev: dict):
        all_events.append(ev)
        emitter.emit(ev)

    frame_idx = 0
    limit = max_frames or total_frames

    while frame_idx < limit:
        ret, frame = cap.read()
        if not ret:
            break

        frame_ts = clip_start_time + timedelta(seconds=frame_idx / fps)
        detections = detector.detect(frame)

        # Add staff flag and re-check bbox format
        for det in detections:
            x, y, w, h = det["bbox"]
            det["is_staff"] = is_staff_heuristic(frame, x, y, w, h)

        tracked = tracker.update(detections)

        active_tids = set()
        for t in tracked:
            tid  = t["track_id"]
            x, y, w, h = t["bbox"]
            cx, cy = x + w//2, y + h//2
            conf   = t["confidence"]
            is_staff = t.get("is_staff", False)
            active_tids.add(tid)

            if tid not in sessions:
                # New track — check re-entry
                reentry_vid = None
                for vid, prev_bbox in list(registry.items()):
                    if bbox_iou((x, y, w, h), prev_bbox) > 0.25:
                        reentry_vid = vid
                        break

                if reentry_vid:
                    visitor_id = reentry_vid
                    ev = build_event(store_id, camera_id, visitor_id, "REENTRY",
                                     frame_ts, conf, is_staff=is_staff)
                else:
                    visitor_id = f"VIS_{uuid.uuid4().hex[:6]}"
                    ev = build_event(store_id, camera_id, visitor_id, "ENTRY",
                                     frame_ts, conf, is_staff=is_staff)
                emit(ev)

                sessions[tid] = {
                    "visitor_id":   visitor_id,
                    "is_staff":     is_staff,
                    "zone":         None,
                    "zone_frame":   frame_idx,
                    "dwell_frame":  frame_idx,
                    "seq":          1,
                    "last_frame":   frame_idx,
                    "bbox":         (x, y, w, h),
                }

            st = sessions[tid]
            st["last_frame"] = frame_idx
            st["bbox"]       = (x, y, w, h)

            # Zone transition
            cur_zone = zone_of(cx, cy, zones)
            if cur_zone != st["zone"]:
                if st["zone"]:
                    emit(build_event(store_id, camera_id, st["visitor_id"], "ZONE_EXIT",
                                     frame_ts, conf, zone_id=st["zone"],
                                     is_staff=st["is_staff"]))
                if cur_zone:
                    st["seq"] += 1
                    qd = sum(1 for s in sessions.values()
                             if s["zone"] == "BILLING" and not s["is_staff"]) \
                         if cur_zone == "BILLING" else None
                    evt = "BILLING_QUEUE_JOIN" if cur_zone == "BILLING" and qd and qd > 0 \
                          else "ZONE_ENTER"
                    emit(build_event(store_id, camera_id, st["visitor_id"], evt,
                                     frame_ts, conf, zone_id=cur_zone,
                                     is_staff=st["is_staff"],
                                     metadata={"session_seq": st["seq"],
                                               "queue_depth": qd,
                                               "sku_zone": cur_zone}))
                    st["dwell_frame"] = frame_idx

                st["zone"]       = cur_zone
                st["zone_frame"] = frame_idx

            # Dwell event every 30 s
            if cur_zone and (frame_idx - st["dwell_frame"]) >= DWELL_FRAMES:
                dwell_ms = int((frame_idx - st["zone_frame"]) / fps * 1000)
                emit(build_event(store_id, camera_id, st["visitor_id"], "ZONE_DWELL",
                                 frame_ts, conf, zone_id=cur_zone, dwell_ms=dwell_ms,
                                 is_staff=st["is_staff"],
                                 metadata={"session_seq": st["seq"],
                                           "queue_depth": None, "sku_zone": cur_zone}))
                st["dwell_frame"] = frame_idx

        # EXIT lost tracks
        for tid in list(sessions.keys()):
            if tid not in active_tids:
                st = sessions.pop(tid)
                emit(build_event(store_id, camera_id, st["visitor_id"], "EXIT",
                                 frame_ts, 0.75, is_staff=st["is_staff"]))
                registry[st["visitor_id"]] = st["bbox"]

        frame_idx += 1
        if frame_idx % 450 == 0:
            pct = 100 * frame_idx / max(total_frames, 1)
            logger.info("  %d/%d frames (%.0f%%) — active:%d  events:%d",
                        frame_idx, total_frames, pct, len(sessions), len(all_events))

    # Flush remaining sessions as EXIT
    final_ts = clip_start_time + timedelta(seconds=frame_idx / fps)
    for tid, st in sessions.items():
        emit(build_event(store_id, camera_id, st["visitor_id"], "EXIT",
                         final_ts, 0.7, is_staff=st["is_staff"]))

    cap.release()
    emitter.flush()

    from collections import Counter
    counts = Counter(e["event_type"] for e in all_events)
    logger.info("Done. %d events emitted → %s", len(all_events), output_path)
    logger.info("  Breakdown: %s", dict(counts))
    logger.info("  Staff events: %d | Customer events: %d",
                sum(1 for e in all_events if e["is_staff"]),
                sum(1 for e in all_events if not e["is_staff"]))

    return all_events


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Store Intelligence Detection Pipeline")
    parser.add_argument("--clip",        required=True,  help="Path to .mp4 clip or RTSP URL")
    parser.add_argument("--store-id",    required=True,  help="Store ID e.g. ST1008")
    parser.add_argument("--camera-id",   required=True,  help="Camera ID e.g. CAM_1")
    parser.add_argument("--layout",      required=True,  help="Path to store_layout.json")
    parser.add_argument("--clip-start",  default=None,   help="ISO-8601 UTC start time of clip")
    parser.add_argument("--output",      default="events.jsonl")
    parser.add_argument("--api-url",     default=None,   help="POST events live to this API")
    parser.add_argument("--live",        action="store_true")
    parser.add_argument("--model",       default="yolov8n.pt")
    parser.add_argument("--conf",        type=float, default=0.35)
    parser.add_argument("--max-frames",  type=int,   default=None, help="Limit frames (for testing)")
    args = parser.parse_args()

    with open(args.layout) as f:
        layout_data = json.load(f)
    stores = layout_data.get("stores", [layout_data])
    store_layout = next(
        (s for s in stores if s.get("store_id") == args.store_id), stores[0]
    )

    clip_start = (
        datetime.fromisoformat(args.clip_start.replace("Z", "+00:00"))
        if args.clip_start
        else datetime.now(timezone.utc)
    )

    process_clip(
        clip_path=args.clip,
        store_id=args.store_id,
        camera_id=args.camera_id,
        layout=store_layout,
        clip_start_time=clip_start,
        output_path=args.output,
        api_url=args.api_url,
        live_mode=args.live,
        model_path=args.model,
        conf_threshold=args.conf,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
