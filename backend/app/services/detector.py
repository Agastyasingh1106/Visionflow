import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO

from app.core.config import BACKEND_DIR, settings

logger = logging.getLogger(__name__)

# COCO classes relevant for retail video analytics
RETAIL_CLASSES: tuple[str, ...] = (
    "person",
    "backpack",
    "handbag",
    "suitcase",
    "cell phone",
    "laptop",
)

# Anonymous, video-scoped ID prefixes per object class
CLASS_TRACK_PREFIX: dict[str, str] = {
    "person": "P",
    "backpack": "B",
    "handbag": "B",
    "suitcase": "B",
    "cell phone": "PH",
    "laptop": "L",
}


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


TRACKER_CONFIG_PATH = "ultralytics-tracker.yaml"


def _resolve_model_path(model_name: str) -> str:
    candidate = Path(model_name)
    if candidate.is_absolute():
        return str(candidate)
    return str(BACKEND_DIR / model_name)


def _resolve_tracker_config() -> str:
    return TRACKER_CONFIG_PATH


class VideoTrackIdMapper:
    """Maps raw ByteTrack integer IDs to clean video-scoped IDs (P-001, B-001, ...)."""

    def __init__(self) -> None:
        self._raw_to_label: dict[int, str] = {}
        self._prefix_counts: dict[str, int] = {}

    def map_id(self, raw_id: int, object_class: str) -> str:
        existing = self._raw_to_label.get(raw_id)
        if existing is not None:
            return existing

        prefix = CLASS_TRACK_PREFIX.get(object_class, "O")
        next_num = self._prefix_counts.get(prefix, 0) + 1
        self._prefix_counts[prefix] = next_num
        label = f"{prefix}-{next_num:03d}"
        self._raw_to_label[raw_id] = label
        return label


class YOLODetector:
    """ByteTrack detector + YOLO11-Pose estimator optimized for RTX 3050 (FP16)."""

    def __init__(
        self,
        model_name: str = settings.MODEL_NAME,
        pose_model_name: str = settings.POSE_MODEL_NAME,
        conf_threshold: float = settings.CONF_THRESHOLD,
        pose_conf_threshold: float = settings.POSE_CONF_THRESHOLD,
        target_classes: tuple[str, ...] = RETAIL_CLASSES,
    ) -> None:
        self.model_name = model_name
        self.pose_model_name = pose_model_name
        self.conf_threshold = conf_threshold
        self.pose_conf_threshold = pose_conf_threshold
        self.target_classes = set(target_classes)

        self.use_cuda = torch.cuda.is_available()
        self.device = "cuda:0" if self.use_cuda else "cpu"
        # Use FP16 half precision on CUDA to stay well inside 4GB VRAM
        self.use_half = self.use_cuda

        det_path = _resolve_model_path(model_name)
        pose_path = _resolve_model_path(pose_model_name)

        logger.info(
            "Loading detection model '%s' on %s (half=%s, conf=%.2f)",
            det_path,
            self.device,
            self.use_half,
            self.conf_threshold,
        )
        self.model = YOLO(det_path)
        self.names: dict[int, str] = self.model.names
        self.target_class_ids: list[int] = [
            class_id
            for class_id, class_name in self.names.items()
            if class_name in self.target_classes
        ]

        logger.info(
            "Loading pose model '%s' on %s (half=%s, conf=%.2f)",
            pose_path,
            self.device,
            self.use_half,
            self.pose_conf_threshold,
        )
        self.pose_model = YOLO(pose_path)

        # Serialize ByteTrack stateful calls so concurrent jobs never collide
        self.track_lock = threading.Lock()

        logger.info(
            "Filtering tracked classes: %s",
            {cid: self.names[cid] for cid in self.target_class_ids},
        )

    def reset_tracker(self) -> None:
        """Reset Ultralytics ByteTrack state so every video starts fresh at P-001."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None:
            if hasattr(predictor, "trackers"):
                predictor.trackers = []
            if hasattr(predictor, "vid_path"):
                predictor.vid_path = None
        # Clearing predictor safely guarantees zero ID carryover across videos
        self.model.predictor = None

    def _extract_person_poses(
        self, frame: np.ndarray, width: int, height: int
    ) -> list[tuple[tuple[float, float, float, float], list[list[float]]]]:
        pose_results = self.pose_model.predict(
            source=frame,
            conf=self.pose_conf_threshold,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )
        if not pose_results:
            return []

        res = pose_results[0]
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return []

        boxes_xyxy = res.boxes.xyxy.cpu().tolist()
        kpts_data = res.keypoints.data.cpu().tolist()  # shape: (N, 17, 3) -> x, y, conf

        poses: list[tuple[tuple[float, float, float, float], list[list[float]]]] = []
        for box, kpts in zip(boxes_xyxy, kpts_data):
            norm_box = (
                _clamp01(float(box[0]) / width),
                _clamp01(float(box[1]) / height),
                _clamp01(float(box[2]) / width),
                _clamp01(float(box[3]) / height),
            )
            norm_kpts = [
                [
                    round(_clamp01(float(x) / width), 5),
                    round(_clamp01(float(y) / height), 5),
                    round(_clamp01(float(c)), 4),
                ]
                for x, y, c in kpts
            ]
            poses.append((norm_box, norm_kpts))

        return poses

    def _match_poses_to_persons(
        self,
        detections: list[dict[str, Any]],
        poses: list[tuple[tuple[float, float, float, float], list[list[float]]]],
        min_iou: float = 0.35,
    ) -> None:
        if not poses:
            return

        person_indices = [
            idx for idx, det in enumerate(detections) if det["object_class"] == "person"
        ]
        if not person_indices:
            return

        candidates: list[tuple[float, int, int]] = []
        for det_idx in person_indices:
            det = detections[det_idx]
            det_box = (det["bbox_x1"], det["bbox_y1"], det["bbox_x2"], det["bbox_y2"])
            for pose_idx, (pose_box, _kpts) in enumerate(poses):
                iou = _compute_iou(det_box, pose_box)
                if iou >= min_iou:
                    candidates.append((iou, det_idx, pose_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_dets: set[int] = set()
        matched_poses: set[int] = set()

        for _iou, det_idx, pose_idx in candidates:
            if det_idx in matched_dets or pose_idx in matched_poses:
                continue
            detections[det_idx]["keypoints_json"] = poses[pose_idx][1]
            matched_dets.add(det_idx)
            matched_poses.add(pose_idx)

    def track_and_pose_frame(
        self,
        frame: np.ndarray,
        id_mapper: VideoTrackIdMapper,
        conf_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run ByteTrack detection + conditional YOLO11-Pose on a single frame.

        Caller should hold `self.track_lock` for the duration of a video stream.
        """
        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            return []

        conf = self.conf_threshold if conf_threshold is None else conf_threshold
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=_resolve_tracker_config(),
            conf=conf,
            classes=self.target_class_ids if self.target_class_ids else None,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )

        detections: list[dict[str, Any]] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        ids_list = (
            boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(xyxy_list)
        )

        has_person = False
        for (x1, y1, x2, y2), confidence, class_id_float, raw_id in zip(
            xyxy_list, conf_list, cls_list, ids_list
        ):
            class_id = int(class_id_float)
            class_name = self.names.get(class_id, str(class_id))
            if class_name not in self.target_classes:
                continue

            if class_name == "person":
                has_person = True

            track_label = (
                id_mapper.map_id(int(raw_id), class_name) if raw_id is not None else None
            )

            detections.append(
                {
                    "track_id": track_label,
                    "object_class": class_name,
                    "confidence": float(confidence),
                    "bbox_x1": _clamp01(float(x1) / width),
                    "bbox_y1": _clamp01(float(y1) / height),
                    "bbox_x2": _clamp01(float(x2) / width),
                    "bbox_y2": _clamp01(float(y2) / height),
                    "keypoints_json": None,
                }
            )

        if has_person:
            poses = self._extract_person_poses(frame, width, height)
            self._match_poses_to_persons(detections, poses)

        return detections

    def release_cuda_cache(self) -> None:
        if self.use_cuda:
            torch.cuda.empty_cache()


_detector_instance: YOLODetector | None = None
_detector_lock = threading.Lock()


def get_detector() -> YOLODetector:
    global _detector_instance
    if _detector_instance is None:
        with _detector_lock:
            if _detector_instance is None:
                _detector_instance = YOLODetector()
    return _detector_instance
