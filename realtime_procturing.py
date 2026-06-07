# realtime_proctoring.py
# Practical real-time cheating detection pipeline:
# - OpenCV webcam
# - MediaPipe Face Detection + Face Mesh (gaze/head-pose cues)
# - YOLOv8 object detection (cell phone)
# - Structured feature vector -> scaler -> ML model (Random Forest)
#
# Install (example):
# pip install opencv-python mediapipe ultralytics joblib numpy

import time
import math
import sys
from collections import deque
from contextlib import nullcontext

import cv2
import joblib
import numpy as np
from ultralytics import YOLO

MEDIAPIPE_AVAILABLE = False
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = hasattr(mp, "solutions")
except Exception:
    MEDIAPIPE_AVAILABLE = False

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def patch_numpy_pickle_compat():
    """
    Compatibility patch for older joblib/sklearn artifacts that pickle NumPy
    BitGenerator using class objects instead of string names.
    """
    try:
        import numpy.random._pickle as np_pickle_mod

        original_ctor = np_pickle_mod.__bit_generator_ctor

        def _compat_ctor(bit_generator_name="MT19937"):
            if isinstance(bit_generator_name, type):
                bit_generator_name = bit_generator_name.__name__
            return original_ctor(bit_generator_name)

        np_pickle_mod.__bit_generator_ctor = _compat_ctor
        print("[INIT] Applied NumPy pickle compatibility patch.")
    except Exception as exc:
        print(f"[INIT] NumPy pickle compatibility patch skipped: {exc}")


def patch_numpy_module_aliases():
    """
    Some artifacts are serialized with numpy._core.* import paths while current
    environment may only expose numpy.core.* modules (or vice-versa).
    """
    try:
        import numpy.core as np_core
        import numpy.core.numeric as np_core_numeric
        import numpy.core.multiarray as np_core_multiarray

        sys.modules.setdefault("numpy._core", np_core)
        sys.modules.setdefault("numpy._core.numeric", np_core_numeric)
        sys.modules.setdefault("numpy._core.multiarray", np_core_multiarray)
        print("[INIT] Applied NumPy module alias patch.")
    except Exception as exc:
        print(f"[INIT] NumPy module alias patch skipped: {exc}")


# ----------------------------- Config -----------------------------
MODEL_PATH = "cheating_model.pkl"
SCALER_PATH = "scaler.pkl"
YOLO_WEIGHTS = "yolov8n.pt"  # COCO-pretrained, class 67 = cell phone
CAM_INDEX = 0

# Feature names expected by your model (fallback if scaler has no names)
DEFAULT_FEATURE_ORDER = [
    "face_present",
    "face_conf",
    "no_of_face",
    "face_area",
    "face_center_x",
    "face_center_y",
    "looking_away",
    "phone_detected",
]

# MediaPipe landmark indexes
# Eye corners / iris points
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

# Head pose points
NOSE_TIP = 1
CHIN = 152
LEFT_MOUTH = 61
RIGHT_MOUTH = 291

# Simple thresholds
YAW_AWAY_DEG = 18
PITCH_AWAY_DEG = 16
GAZE_CENTER_MIN = 0.35
GAZE_CENTER_MAX = 0.65
EYE_DOWN_RATIO_THR = 0.22  # heuristic for "down"


# ----------------------------- Utils -----------------------------
def clip(v, lo, hi):
    return float(max(lo, min(hi, v)))


def lm_to_px(lm, w, h):
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)


def mean_pt(points):
    return np.mean(np.array(points, dtype=np.float32), axis=0)


# ----------------------------- Feature Extraction -----------------------------
def estimate_head_pose(face_lms, w, h):
    """
    SolvePnP with 2D image points from face landmarks + approximate 3D face model points.
    Returns yaw, pitch, roll in degrees.
    """
    image_points = np.array(
        [
            lm_to_px(face_lms[NOSE_TIP], w, h),
            lm_to_px(face_lms[CHIN], w, h),
            lm_to_px(face_lms[LEFT_EYE_OUTER], w, h),
            lm_to_px(face_lms[RIGHT_EYE_OUTER], w, h),
            lm_to_px(face_lms[LEFT_MOUTH], w, h),
            lm_to_px(face_lms[RIGHT_MOUTH], w, h),
        ],
        dtype=np.float64,
    )

    model_points = np.array(
        [
            (0.0, 0.0, 0.0),          # nose tip
            (0.0, -63.6, -12.5),      # chin
            (-43.3, 32.7, -26.0),     # left eye corner
            (43.3, 32.7, -26.0),      # right eye corner
            (-28.9, -28.9, -24.1),    # left mouth
            (28.9, -28.9, -24.1),     # right mouth
        ],
        dtype=np.float64,
    )

    focal = w
    cam_matrix = np.array(
        [[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]],
        dtype=np.float64,
    )
    dist = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, _ = cv2.solvePnP(model_points, image_points, cam_matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0, 0.0

    R, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        yaw = math.degrees(math.atan2(-R[2, 0], sy))
        roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
        yaw = math.degrees(math.atan2(-R[2, 0], sy))
        roll = 0.0

    return float(yaw), float(pitch), float(roll)


def estimate_gaze(face_lms, w, h):
    """
    Iris-center based horizontal gaze:
    - ratio in [0,1] for each eye from outer->inner corners
    - center if ratio in [GAZE_CENTER_MIN, GAZE_CENTER_MAX]
    Also estimates "down" from eye opening ratio.
    """
    l_outer = lm_to_px(face_lms[LEFT_EYE_OUTER], w, h)
    l_inner = lm_to_px(face_lms[LEFT_EYE_INNER], w, h)
    r_inner = lm_to_px(face_lms[RIGHT_EYE_INNER], w, h)
    r_outer = lm_to_px(face_lms[RIGHT_EYE_OUTER], w, h)

    l_iris = mean_pt([lm_to_px(face_lms[i], w, h) for i in LEFT_IRIS])
    r_iris = mean_pt([lm_to_px(face_lms[i], w, h) for i in RIGHT_IRIS])

    l_ratio = np.linalg.norm(l_iris - l_outer) / (np.linalg.norm(l_inner - l_outer) + 1e-6)
    r_ratio = np.linalg.norm(r_iris - r_inner) / (np.linalg.norm(r_outer - r_inner) + 1e-6)
    gaze_ratio = float((l_ratio + r_ratio) / 2.0)

    # Rough down-gaze heuristic using average eyelid opening for one eye
    # Eye top/bottom approximate points
    left_top = lm_to_px(face_lms[159], w, h)
    left_bottom = lm_to_px(face_lms[145], w, h)
    eye_h = np.linalg.norm(left_top - left_bottom)
    eye_w = np.linalg.norm(l_inner - l_outer) + 1e-6
    eye_open_ratio = float(eye_h / eye_w)

    gaze_dir = "center"
    if gaze_ratio < GAZE_CENTER_MIN:
        gaze_dir = "left"
    elif gaze_ratio > GAZE_CENTER_MAX:
        gaze_dir = "right"
    if eye_open_ratio < EYE_DOWN_RATIO_THR:
        gaze_dir = "down"

    return gaze_dir, gaze_ratio, eye_open_ratio


def detect_phone_yolo(frame, yolo_model):
    """
    Returns phone_detected (0/1), best_conf, bbox list for class 'cell phone' (COCO class id 67).
    """
    result = yolo_model(frame, verbose=False, imgsz=640)[0]
    phone_boxes = []
    best_conf = 0.0

    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, cls_id in zip(boxes, confs, clss):
            if cls_id == 67:  # cell phone in COCO
                phone_boxes.append((int(x1), int(y1), int(x2), int(y2), float(conf)))
                best_conf = max(best_conf, float(conf))

    return int(len(phone_boxes) > 0), best_conf, phone_boxes


def extract_features_from_frame(
    frame,
    face_detector,
    face_mesh,
    yolo_model,
):
    """
    Build feature dict exactly in your structured style.
    """
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Defaults
    feats = {
        "face_present": 0.0,
        "face_conf": 0.0,
        "no_of_face": 0.0,
        "face_area": 0.0,
        "face_center_x": 0.0,
        "face_center_y": 0.0,
        "looking_away": 0.0,
        "phone_detected": 0.0,
    }

    debug = {
        "gaze_dir": "unknown",
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0,
        "warnings": [],
        "face_boxes": [],
        "phone_boxes": [],
    }

    # ---------- Face Detection ----------
    if face_detector is not None:
        fd_res = face_detector.process(rgb)
        detections = fd_res.detections if fd_res and fd_res.detections else []
        feats["no_of_face"] = float(len(detections))

        if len(detections) > 1:
            debug["warnings"].append("Multiple Faces")

        if len(detections) > 0:
            # pick largest face by area
            best = None
            best_area = -1
            for det in detections:
                b = det.location_data.relative_bounding_box
                x = int(max(0, b.xmin * w))
                y = int(max(0, b.ymin * h))
                bw = int(min(w - x, b.width * w))
                bh = int(min(h - y, b.height * h))
                area = max(0, bw * bh)
                if area > best_area:
                    best_area = area
                    best = (det, x, y, bw, bh)

            det, x, y, bw, bh = best
            conf = float(det.score[0]) if det.score else 0.0
            cx = x + bw / 2.0
            cy = y + bh / 2.0

            feats["face_present"] = 1.0
            feats["face_conf"] = conf
            feats["face_area"] = float(best_area)
            feats["face_center_x"] = float(cx)
            feats["face_center_y"] = float(cy)
            debug["face_boxes"].append((x, y, x + bw, y + bh, conf))
        else:
            debug["warnings"].append("No Face")
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
        feats["no_of_face"] = float(len(faces))
        if len(faces) > 1:
            debug["warnings"].append("Multiple Faces")
        if len(faces) > 0:
            x, y, bw, bh = max(faces, key=lambda b: b[2] * b[3])
            area = float(bw * bh)
            conf = 0.65
            feats["face_present"] = 1.0
            feats["face_conf"] = conf
            feats["face_area"] = area
            feats["face_center_x"] = float(x + bw / 2.0)
            feats["face_center_y"] = float(y + bh / 2.0)
            debug["face_boxes"].append((x, y, x + bw, y + bh, conf))
        else:
            debug["warnings"].append("No Face")

    # ---------- Face Mesh for gaze/head pose ----------
    fm_res = face_mesh.process(rgb) if face_mesh is not None else None
    if fm_res and fm_res.multi_face_landmarks:
        lms = fm_res.multi_face_landmarks[0].landmark
        yaw, pitch, roll = estimate_head_pose(lms, w, h)
        gaze_dir, gaze_ratio, eye_open = estimate_gaze(lms, w, h)

        debug["yaw"], debug["pitch"], debug["roll"] = yaw, pitch, roll
        debug["gaze_dir"] = gaze_dir

        head_away = abs(yaw) > YAW_AWAY_DEG or abs(pitch) > PITCH_AWAY_DEG
        gaze_away = gaze_dir in ("left", "right", "down")
        looking_away = int(head_away or gaze_away)

        feats["looking_away"] = float(looking_away)

        if looking_away:
            debug["warnings"].append("Looking Away")
    else:
        # Fallback: estimate "looking away" from face-center displacement.
        if feats["face_present"] > 0.5:
            cx = feats["face_center_x"] / max(w, 1)
            cy = feats["face_center_y"] / max(h, 1)
            looking_away = int(cx < 0.28 or cx > 0.72 or cy < 0.22 or cy > 0.78)
            feats["looking_away"] = float(looking_away)
            debug["gaze_dir"] = "fallback"
            if looking_away:
                debug["warnings"].append("Looking Away")

    # ---------- YOLO phone detection ----------
    phone_detected, phone_conf, phone_boxes = detect_phone_yolo(frame, yolo_model)
    feats["phone_detected"] = float(phone_detected)
    debug["phone_boxes"] = phone_boxes

    if phone_detected:
        debug["warnings"].append("Phone Detected")

    return feats, debug


# ----------------------------- Prediction -----------------------------
def build_feature_vector(feat_dict, scaler):
    if hasattr(scaler, "feature_names_in_"):
        order = list(scaler.feature_names_in_)
        row = [float(feat_dict.get(col, 0.0)) for col in order]
        present = sum(1 for col in order if col in feat_dict)
        coverage = present / max(len(order), 1)
        return np.array([row], dtype=np.float64), order, coverage

    # Fallback when feature names are unavailable:
    # ensure exact feature count expected by scaler.
    n_expected = int(getattr(scaler, "n_features_in_", len(DEFAULT_FEATURE_ORDER)))
    order = DEFAULT_FEATURE_ORDER[:]
    row = [float(feat_dict.get(col, 0.0)) for col in order]

    if n_expected > len(row):
        pad = n_expected - len(row)
        row.extend([0.0] * pad)
        order.extend([f"extra_feature_{i}" for i in range(1, pad + 1)])
    elif n_expected < len(row):
        row = row[:n_expected]
        order = order[:n_expected]

    x = np.array([row], dtype=np.float64)
    # In fallback-order mode we only truly compute DEFAULT_FEATURE_ORDER fields.
    coverage = len(DEFAULT_FEATURE_ORDER) / max(len(order), 1)
    return x, order, coverage


def _cheating_class_index(clf):
    """
    Resolve which class corresponds to 'cheating'.
    Returns index in clf.classes_.
    """
    classes = list(getattr(clf, "classes_", []))
    if not classes:
        return 1  # safe fallback for binary classifier

    normalized = [str(c).strip().lower() for c in classes]
    for i, name in enumerate(normalized):
        if name in ("1", "true", "cheating", "suspicious", "fraud"):
            return i
    # If no obvious match, fall back to last class.
    return len(classes) - 1


def predict_status(feat_dict, scaler, clf):
    x_raw, order, coverage = build_feature_vector(feat_dict, scaler)
    if hasattr(scaler, "n_features_in_"):
        print(
            f"[PREDICT] Input features: {x_raw.shape[1]} | "
            f"Scaler expects: {scaler.n_features_in_} | "
            f"Coverage: {coverage:.2f}"
        )
    x_scaled = scaler.transform(x_raw)

    # Prefer probability with correct class mapping.
    cheating_idx = _cheating_class_index(clf)
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(x_scaled)
        cheating_idx = min(max(cheating_idx, 0), proba.shape[1] - 1)
        cheat_score = float(proba[0][cheating_idx])
        pred = int(cheat_score >= 0.5)
    else:
        pred_label = clf.predict(x_scaled)[0]
        classes = list(getattr(clf, "classes_", []))
        pred = int(classes.index(pred_label) == cheating_idx) if classes else int(pred_label == 1)
        cheat_score = float(pred)

    # Guardrail: low feature coverage should not produce overconfident output.
    if coverage < 0.55:
        status = "Uncertain"
    else:
        status = "Cheating" if pred == 1 else "Normal"
    return status, cheat_score, order, coverage


# ----------------------------- Visualization -----------------------------
def draw_overlay(frame, status, score, feats, debug, fps, coverage):
    # face boxes
    for x1, y1, x2, y2, conf in debug["face_boxes"]:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.putText(frame, f"Face {conf:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

    # phone boxes
    for x1, y1, x2, y2, conf in debug["phone_boxes"]:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"Phone {conf:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    # top panel
    panel = frame.copy()
    cv2.rectangle(panel, (10, 10), (620, 190), (20, 20, 20), -1)
    cv2.addWeighted(panel, 0.45, frame, 0.55, 0, frame)

    color = (0, 255, 0) if status == "Normal" else (0, 180, 255) if status == "Uncertain" else (0, 0, 255)
    cv2.putText(frame, f"Status: {status} ({score:.3f})", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)

    cv2.putText(frame, f"Gaze: {debug['gaze_dir']}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
    cv2.putText(frame, f"Yaw/Pitch/Roll: {debug['yaw']:.1f}/{debug['pitch']:.1f}/{debug['roll']:.1f}", (20, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
    cv2.putText(frame, f"Faces: {int(feats['no_of_face'])}  FaceConf: {feats['face_conf']:.2f}  FPS: {fps:.1f}", (20, 126),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
    cv2.putText(frame, f"Feature coverage: {coverage:.2f}", (20, 182),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

    warn_text = " | ".join(debug["warnings"]) if debug["warnings"] else "No Warnings"
    cv2.putText(frame, f"Warnings: {warn_text}", (20, 156),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2)


# ----------------------------- Main Loop -----------------------------
def main():
    patch_numpy_pickle_compat()
    patch_numpy_module_aliases()
    # Load ML artifacts
    scaler = joblib.load(SCALER_PATH)
    clf = joblib.load(MODEL_PATH)

    # Load detectors
    yolo_model = YOLO(YOLO_WEIGHTS)

    if MEDIAPIPE_AVAILABLE:
        mp_face_detection = mp.solutions.face_detection
        mp_face_mesh = mp.solutions.face_mesh
        print("MediaPipe mode: full (Face Detection + Face Mesh)")
    else:
        mp_face_detection = None
        mp_face_mesh = None
        print("MediaPipe mode: fallback (OpenCV face only)")

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    cv2.namedWindow("AI Proctoring", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("AI Proctoring", 1280, 720)

    # Performance helpers
    t_prev = time.time()
    fps_hist = deque(maxlen=20)

    # YOLO can be heavy; optionally run every N frames and reuse last result
    yolo_every_n = 2
    frame_idx = 0
    last_phone_result = (0, 0.0, [])

    face_det_ctx = (
        mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.55)
        if mp_face_detection is not None
        else None
    )
    face_mesh_ctx = (
        mp_face_mesh.FaceMesh(
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        if mp_face_mesh is not None
        else None
    )

    with (face_det_ctx if face_det_ctx is not None else nullcontext()) as face_detector, \
         (face_mesh_ctx if face_mesh_ctx is not None else nullcontext()) as face_mesh:

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            frame_idx += 1

            # Extract all features except phone first
            feats, debug = extract_features_from_frame(
                frame=frame,
                face_detector=face_detector,
                face_mesh=face_mesh,
                yolo_model=yolo_model,  # will be overridden below for optimization
            )

            # Override YOLO with staggered inference for FPS
            if frame_idx % yolo_every_n == 0:
                last_phone_result = detect_phone_yolo(frame, yolo_model)
            phone_detected, _, phone_boxes = last_phone_result
            feats["phone_detected"] = float(phone_detected)
            debug["phone_boxes"] = phone_boxes

            if phone_detected and "Phone Detected" not in debug["warnings"]:
                debug["warnings"].append("Phone Detected")

            # Predict
            status, score, feature_order, coverage = predict_status(feats, scaler, clf)

            # FPS
            now = time.time()
            fps = 1.0 / max(1e-6, (now - t_prev))
            t_prev = now
            fps_hist.append(fps)
            fps_smooth = float(np.mean(fps_hist))

            # Draw
            if coverage < 0.55 and "Low Feature Coverage" not in debug["warnings"]:
                debug["warnings"].append("Low Feature Coverage")
            draw_overlay(frame, status, score, feats, debug, fps_smooth, coverage)

            cv2.imshow("AI Proctoring", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):  # ESC / q
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()