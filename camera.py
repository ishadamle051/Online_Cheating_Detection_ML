
# import cv2
# import mediapipe as mp
# import numpy as np
# import requests
# import time

# mp_face_mesh = mp.solutions.face_mesh
# face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# cap = cv2.VideoCapture(0)

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     results = face_mesh.process(rgb_frame)

#     # Simple feature extraction (improve this later)
#     gaze_on_script = 1 if results.multi_face_landmarks else 0
#     head_movement = np.random.uniform(0.01, 0.15)  # Replace with real head pose later
#     phone_present = 0  # You can add phone detection logic
#     phone_conf = 0.0
#     gaze_distance = np.random.uniform(50, 600)

#     try:
#         response = requests.post("http://127.0.0.1:5000/analyze", json={
#             "gaze_on_script": int(gaze_on_script),
#             "head_movement": float(head_movement),
#             "phone_present": int(phone_present),
#             "phone_conf": float(phone_conf),
#             "gaze_distance": float(gaze_distance)
#             # Add more features here if your model needs them
#         }, timeout=2)
        
#         result = response.json()
#         status = result["status"]
#         score = result["score"]
        
#         color = (0, 255, 0) if status == "Safe" else (0, 165, 255) if status == "Suspicious" else (0, 0, 255)
        
#         cv2.putText(frame, f"{status} ({score:.2f})", (30, 50),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
#     except:
#         cv2.putText(frame, "Backend Error", (30, 50),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

#     cv2.imshow("AI Proctoring System", frame)

#     if cv2.waitKey(1) & 0xFF == 27:  # Press ESC to exit
#         break

# cap.release()
# cv2.destroyAllWindows()




# import cv2
# import numpy as np
# import requests

# print("Starting AI Proctoring Camera (Simple Version)")
# print("Make sure app.py is running in another terminal!")
# print("Press ESC to quit\n")

# cap = cv2.VideoCapture(0)

# if not cap.isOpened():
#     print("ERROR: Could not open webcam!")
#     exit()

# frame_count = 0

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Failed to grab frame")
#         break

#     frame_count += 1

#     # Simulate realistic changes using your Top 10 features
#     payload = {
#         "phone_distance": np.random.uniform(80, 550),
#         "head_pose_forward": 1 if np.random.random() > 0.25 else 0,
#         "gaze_direction_center": 1 if np.random.random() > 0.3 else 0,
#         "head_movement": np.random.uniform(0.02, 0.28),
#         "gaze_on_script": 1 if np.random.random() > 0.35 else 0,
#         "head_yaw": np.random.uniform(-0.25, 0.25),
#         "face_area": np.random.uniform(18000, 26000),
#         "head_roll": np.random.uniform(-0.1, 0.1),
#         "face_conf": np.random.uniform(70, 95),
#         "head_pitch": np.random.uniform(-0.15, 0.15),
#     }

#     try:
#         response = requests.post("http://127.0.0.1:5000/analyze", json=payload, timeout=2)
        
#         if response.status_code == 200:
#             result = response.json()
#             score = result.get("score", 0)
#             status = result.get("status", "Error")

#             color = (0, 255, 0) if status == "Safe" else (0, 165, 255) if status == "Suspicious" else (0, 0, 255)
            
#             cv2.putText(frame, f"{status} ({score:.3f})", (40, 80),
#                         cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
            
#             # Show key feature for debugging
#             cv2.putText(frame, f"Phone: {payload['phone_distance']:.0f}  Gaze: {payload['gaze_on_script']}", 
#                         (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
#         else:
#             cv2.putText(frame, "Backend Error", (40, 80),
#                         cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
#     except:
#         cv2.putText(frame, "Cannot connect to backend", (40, 80),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

#     cv2.imshow("AI Proctoring System", frame)

#     if cv2.waitKey(1) & 0xFF == 27:   # ESC key
#         break

# cap.release()
# cv2.destroyAllWindows()
# print("Camera stopped.")


# import cv2
# import numpy as np
# import requests

# print("Starting AI Proctoring Camera...")
# print("Press ESC to quit\n")

# cap = cv2.VideoCapture(0)
# if not cap.isOpened():
#     print("ERROR: Could not open webcam!")
#     exit()

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # Payload using your Top 10 features
#     payload = {
#         "phone_distance": np.random.uniform(100, 550),
#         "head_pose_forward": 1 if np.random.random() > 0.3 else 0,
#         "gaze_direction_center": 1 if np.random.random() > 0.35 else 0,
#         "head_movement": np.random.uniform(0.03, 0.25),
#         "gaze_on_script": 1 if np.random.random() > 0.4 else 0,
#         "head_yaw": np.random.uniform(-0.2, 0.2),
#         "face_area": np.random.uniform(19000, 25000),
#         "head_roll": np.random.uniform(-0.05, 0.05),
#         "face_conf": np.random.uniform(75, 92),
#         "head_pitch": np.random.uniform(-0.1, 0.1),
#     }

#     try:
#         response = requests.post("http://127.0.0.1:5000/analyze", json=payload, timeout=3)
        
#         if response.status_code == 200:
#             result = response.json()
#             score = result.get("score", 0)
#             status = result.get("status", "Unknown")

#             color = (0, 255, 0) if status == "Safe" else (0, 165, 255) if status == "Suspicious" else (0, 0, 255)
#             cv2.putText(frame, f"{status} ({score:.3f})", (30, 70),
#                         cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
#         else:
#             cv2.putText(frame, "Backend returned error", (30, 70),
#                         cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
#     except Exception as e:
#         cv2.putText(frame, "Cannot connect to backend", (30, 70),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

#     cv2.imshow("AI Proctoring System", frame)

#     if cv2.waitKey(1) & 0xFF == 27:
#         break

# cap.release()
# cv2.destroyAllWindows()



import math
from contextlib import nullcontext
import cv2
import numpy as np
import requests

BACKEND_URL = "http://127.0.0.1:5000/analyze"
WINDOW_NAME = "AI Proctoring System"

TOP10_FEATURES = [
    "phone_distance",
    "head_pose_forward",
    "gaze_direction_center",
    "head_movement",
    "gaze_on_script",
    "head_yaw",
    "face_area",
    "head_roll",
    "face_conf",
    "head_pitch",
]

# MediaPipe import compatibility:
# If unavailable, we fall back to OpenCV-only heuristics instead of crashing.
MEDIAPIPE_AVAILABLE = False
mp_face_mesh = None
mp_hands = None
try:
    import mediapipe as mp
    if hasattr(mp, "solutions"):
        _mp_solutions = mp.solutions
        mp_face_mesh = _mp_solutions.face_mesh
        mp_hands = _mp_solutions.hands
        MEDIAPIPE_AVAILABLE = True
except Exception:
    MEDIAPIPE_AVAILABLE = False

# OpenCV fallback detectors (used when MediaPipe is unavailable).
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
EYE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# Landmark indices (MediaPipe Face Mesh)
NOSE_TIP = 1
CHIN = 152
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
LEFT_MOUTH = 61
RIGHT_MOUTH = 291

LEFT_EYE_INNER = 133
RIGHT_EYE_INNER = 362
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]


def clip(v, lo, hi):
    return float(max(lo, min(hi, v)))


def lm_to_px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)


def mean_point(points):
    arr = np.array(points, dtype=np.float32)
    return np.mean(arr, axis=0)


def get_face_bbox(landmarks, w, h):
    pts = np.array([(int(p.x * w), int(p.y * h)) for p in landmarks], dtype=np.int32)
    x, y, bw, bh = cv2.boundingRect(pts)
    return x, y, bw, bh


def estimate_head_pose(landmarks, w, h):
    image_points = np.array(
        [
            lm_to_px(landmarks[NOSE_TIP], w, h),
            lm_to_px(landmarks[CHIN], w, h),
            lm_to_px(landmarks[LEFT_EYE_OUTER], w, h),
            lm_to_px(landmarks[RIGHT_EYE_OUTER], w, h),
            lm_to_px(landmarks[LEFT_MOUTH], w, h),
            lm_to_px(landmarks[RIGHT_MOUTH], w, h),
        ],
        dtype=np.float64,
    )
    model_points = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, -63.6, -12.5),
            (-43.3, 32.7, -26.0),
            (43.3, 32.7, -26.0),
            (-28.9, -28.9, -24.1),
            (28.9, -28.9, -24.1),
        ],
        dtype=np.float64,
    )

    focal_length = w
    camera_matrix = np.array(
        [[focal_length, 0, w / 2], [0, focal_length, h / 2], [0, 0, 1]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1))

    ok, rvec, tvec = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return 0.0, 0.0, 0.0

    rot_mtx, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(rot_mtx[0, 0] * rot_mtx[0, 0] + rot_mtx[1, 0] * rot_mtx[1, 0])
    singular = sy < 1e-6

    if not singular:
        pitch = math.degrees(math.atan2(rot_mtx[2, 1], rot_mtx[2, 2]))
        yaw = math.degrees(math.atan2(-rot_mtx[2, 0], sy))
        roll = math.degrees(math.atan2(rot_mtx[1, 0], rot_mtx[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-rot_mtx[1, 2], rot_mtx[1, 1]))
        yaw = math.degrees(math.atan2(-rot_mtx[2, 0], sy))
        roll = 0.0

    return float(yaw), float(pitch), float(roll)


def estimate_gaze_center(landmarks, w, h):
    # Horizontal ratio in each eye: 0 means looking left edge, 1 means right edge.
    left_corner = np.array(lm_to_px(landmarks[LEFT_EYE_OUTER], w, h), dtype=np.float32)
    left_inner = np.array(lm_to_px(landmarks[LEFT_EYE_INNER], w, h), dtype=np.float32)
    right_inner = np.array(lm_to_px(landmarks[RIGHT_EYE_INNER], w, h), dtype=np.float32)
    right_corner = np.array(lm_to_px(landmarks[RIGHT_EYE_OUTER], w, h), dtype=np.float32)

    left_iris_center = mean_point([lm_to_px(landmarks[i], w, h) for i in LEFT_IRIS])
    right_iris_center = mean_point([lm_to_px(landmarks[i], w, h) for i in RIGHT_IRIS])

    left_den = np.linalg.norm(left_inner - left_corner) + 1e-6
    right_den = np.linalg.norm(right_corner - right_inner) + 1e-6
    left_ratio = np.linalg.norm(left_iris_center - left_corner) / left_den
    right_ratio = np.linalg.norm(right_iris_center - right_inner) / right_den
    gaze_ratio = float((left_ratio + right_ratio) / 2.0)

    # Typical center range with webcam noise.
    center = 0.35 <= gaze_ratio <= 0.65
    return int(center), gaze_ratio


def detect_phone_heuristic(frame, face_bbox, hands_result):
    """
    Basic phone heuristic:
    1) Look for strong rectangular contour near face.
    2) Boost confidence if hand landmarks are close to face ROI.
    """
    h, w = frame.shape[:2]
    x, y, bw, bh = face_bbox

    # Wider ROI so side-held phones are still considered.
    pad = int(0.85 * max(bw, bh))
    rx1 = max(0, x - pad)
    ry1 = max(0, y - pad)
    rx2 = min(w, x + bw + pad)
    ry2 = min(h, y + bh + pad)
    roi = frame[ry1:ry2, rx1:rx2]

    if roi.size == 0:
        return False, 0.0, 600.0, (rx1, ry1, rx2, ry2)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 55, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_phone_score = 0.0
    best_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 1200:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) not in (4, 5):
            continue
        x2, y2, w2, h2 = cv2.boundingRect(approx)
        if w2 <= 0 or h2 <= 0:
            continue
        ar = w2 / float(h2)
        rectangular = (0.35 <= ar <= 0.85) or (1.15 <= ar <= 2.8)
        if not rectangular:
            continue

        rect_extent = area / float(w2 * h2 + 1e-6)
        # Dark-object boost (many phones appear dark in webcam feed).
        patch = gray[y2 : y2 + h2, x2 : x2 + w2]
        dark_ratio = 0.0
        if patch.size > 0:
            dark_ratio = float(np.mean(patch < 70))
        score = clip((0.65 * rect_extent) + (0.35 * dark_ratio), 0.0, 1.0)
        if score > best_phone_score:
            best_phone_score = score
            best_area = float(area)

    hand_near_face = False
    if hands_result is not None and hasattr(hands_result, "multi_hand_landmarks") and hands_result.multi_hand_landmarks:
        for hand_landmarks in hands_result.multi_hand_landmarks:
            hand_pts = [lm_to_px(lm, w, h) for lm in hand_landmarks.landmark]
            hx, hy, hw, hh = cv2.boundingRect(np.array(hand_pts, dtype=np.int32))
            cx = hx + hw // 2
            cy = hy + hh // 2
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                hand_near_face = True
                break

    # Decision rule tuned for noisy webcams and fallback mode.
    phone_detected = (
        best_phone_score > 0.44
        or (best_phone_score > 0.34 and hand_near_face)
        or best_area > 9000.0
    )

    if phone_detected and best_area > 1.0:
        # Larger contour area means phone is closer.
        phone_distance = clip(24000.0 / math.sqrt(best_area), 80.0, 600.0)
    elif hand_near_face:
        phone_distance = 230.0
    else:
        phone_distance = 600.0

    phone_conf = clip((best_phone_score * 100.0) + (20.0 if hand_near_face else 0.0), 0.0, 99.0)
    return phone_detected, phone_conf, phone_distance, (rx1, ry1, rx2, ry2)


def detect_phone_global(frame):
    """
    Global phone detector used when no face is visible.
    Looks for a large rectangular dark object anywhere in frame.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 55, 145)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = frame.shape[:2]
    min_area = (w * h) * 0.02  # large object threshold
    best_score = 0.0
    best_rect = None
    best_area = 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) not in (4, 5):
            continue
        x, y, bw, bh = cv2.boundingRect(approx)
        if bw <= 0 or bh <= 0:
            continue

        ar = bw / float(bh)
        rectangular = (0.35 <= ar <= 0.90) or (1.10 <= ar <= 2.90)
        if not rectangular:
            continue

        rect_extent = area / float((bw * bh) + 1e-6)
        patch = gray[y : y + bh, x : x + bw]
        dark_ratio = float(np.mean(patch < 85)) if patch.size > 0 else 0.0
        score = clip((0.60 * rect_extent) + (0.40 * dark_ratio), 0.0, 1.0)

        if score > best_score:
            best_score = score
            best_rect = (x, y, bw, bh)
            best_area = float(area)

    detected = best_score > 0.34 or best_area > (w * h * 0.05)
    if detected and best_area > 1.0:
        distance = clip(45000.0 / math.sqrt(best_area), 80.0, 600.0)
    else:
        distance = 600.0
    conf = clip(best_score * 100.0, 0.0, 99.0)
    return detected, conf, distance, best_rect


def draw_status(frame, lines, start_y=32):
    # Semi-transparent info panel for readability.
    line_h = 32
    panel_x1 = 10
    panel_y1 = 8
    panel_x2 = min(frame.shape[1] - 10, 760)
    panel_y2 = panel_y1 + (len(lines) * line_h) + 16

    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
    cv2.rectangle(frame, (panel_x1, panel_y1), (panel_x2, panel_y2), (130, 130, 130), 1)

    y = start_y
    for text, color in lines:
        cv2.putText(frame, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2)
        y += line_h


def main():
    print("Starting AI Proctoring Camera...")
    print(f"Backend URL: {BACKEND_URL}")
    if MEDIAPIPE_AVAILABLE:
        print("Detection mode: MediaPipe FaceMesh + Hands")
    else:
        print("Detection mode: OpenCV fallback (MediaPipe unavailable)")
        print("Install full MediaPipe for best accuracy: pip install --upgrade mediapipe")
    print("Keys: ESC=exit, F=toggle fullscreen")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
    except Exception:
        pass

    fullscreen = False
    prev_angles = None
    last_backend_error = ""
    session = requests.Session()

    face_mesh_ctx = (
        mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        if MEDIAPIPE_AVAILABLE
        else None
    )
    hands_ctx = (
        mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        if MEDIAPIPE_AVAILABLE
        else None
    )

    with (face_mesh_ctx if face_mesh_ctx is not None else nullcontext()) as face_mesh, (
        hands_ctx if hands_ctx is not None else nullcontext()
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[CAMERA] Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            face_result = face_mesh.process(rgb) if face_mesh is not None else None
            hands_result = hands.process(rgb) if hands is not None else None

            # Safe defaults for all top-10 features.
            payload = {
                "phone_distance": 600.0,
                "head_pose_forward": 1.0,
                "gaze_direction_center": 1.0,
                "head_movement": 0.02,
                "gaze_on_script": 1.0,
                "head_yaw": 0.0,
                "face_area": 22000.0,
                "head_roll": 0.0,
                "face_conf": 0.0,
                "head_pitch": 0.0,
            }

            gaze_text = "Gaze: Unknown"
            head_text = "Head: Unknown"
            phone_text = "Phone: Not Detected"
            extra_dbg = ""

            if face_result is not None and face_result.multi_face_landmarks:
                face_landmarks = face_result.multi_face_landmarks[0].landmark
                x, y, bw, bh = get_face_bbox(face_landmarks, w, h)
                face_area = float(bw * bh)

                yaw, pitch, roll = estimate_head_pose(face_landmarks, w, h)
                gaze_center, gaze_ratio = estimate_gaze_center(face_landmarks, w, h)

                if prev_angles is None:
                    head_movement = 0.02
                else:
                    dy = yaw - prev_angles[0]
                    dp = pitch - prev_angles[1]
                    dr = roll - prev_angles[2]
                    head_movement = clip(math.sqrt(dy * dy + dp * dp + dr * dr) / 60.0, 0.0, 1.0)
                prev_angles = (yaw, pitch, roll)

                head_forward = int(abs(yaw) < 16 and abs(pitch) < 16 and abs(roll) < 20)
                gaze_on_script = int(gaze_center == 1 and head_forward == 1)

                phone_detected, phone_conf, phone_distance, roi_box = detect_phone_heuristic(
                    frame, (x, y, bw, bh), hands_result
                )

                payload.update(
                    {
                        "phone_distance": float(phone_distance),
                        "head_pose_forward": float(head_forward),
                        "gaze_direction_center": float(gaze_center),
                        "head_movement": float(head_movement),
                        "gaze_on_script": float(gaze_on_script),
                        "head_yaw": float(yaw),
                        "face_area": float(face_area),
                        "head_roll": float(roll),
                        "face_conf": float(clip(65.0 + (phone_conf * 0.2), 50.0, 99.0)),
                        "head_pitch": float(pitch),
                    }
                )

                # Overlay debug geometry.
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 220, 0), 2)
                rx1, ry1, rx2, ry2 = roi_box
                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (120, 120, 120), 1)

                gaze_text = f"Gaze: {'Center' if gaze_center else 'Away'}  ratio={gaze_ratio:.2f}"
                head_text = f"Head: {'Forward' if head_forward else 'Turned'} yaw={yaw:.1f} pitch={pitch:.1f} roll={roll:.1f}"
                phone_text = f"Phone: {'Detected' if phone_detected else 'Not Detected'} dist={phone_distance:.0f} conf={phone_conf:.0f}"
                extra_dbg = f"FaceArea={face_area:.0f} HeadMove={head_movement:.3f}"
            else:
                prev_angles = None
                # OpenCV fallback path when MediaPipe is missing.
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
                if len(faces) > 0:
                    # Pick the largest face.
                    x, y, bw, bh = max(faces, key=lambda b: b[2] * b[3])
                    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 220, 0), 2)
                    face_area = float(bw * bh)
                    payload["face_area"] = face_area
                    payload["face_conf"] = 65.0

                    # Head orientation heuristic from face center offset.
                    cx = x + bw // 2
                    cy = y + bh // 2
                    yaw = ((cx - (w / 2.0)) / max(w, 1)) * 60.0
                    pitch = ((cy - (h / 2.0)) / max(h, 1)) * 45.0
                    roll = 0.0
                    payload["head_yaw"] = float(yaw)
                    payload["head_pitch"] = float(pitch)
                    payload["head_roll"] = float(roll)

                    if prev_angles is None:
                        head_movement = 0.02
                    else:
                        dy = yaw - prev_angles[0]
                        dp = pitch - prev_angles[1]
                        dr = roll - prev_angles[2]
                        head_movement = clip(math.sqrt(dy * dy + dp * dp + dr * dr) / 60.0, 0.0, 1.0)
                    prev_angles = (yaw, pitch, roll)
                    payload["head_movement"] = float(head_movement)

                    head_forward = int(abs(yaw) < 14 and abs(pitch) < 12)
                    payload["head_pose_forward"] = float(head_forward)

                    # Eye-based coarse gaze heuristic.
                    face_roi = gray[y : y + bh, x : x + bw]
                    eyes = EYE_CASCADE.detectMultiScale(face_roi, scaleFactor=1.1, minNeighbors=8, minSize=(18, 18))
                    gaze_center = 1
                    if len(eyes) >= 1:
                        # Average eye center relative to face center.
                        eye_cx_vals = [ex + ew / 2.0 for (ex, ey, ew, eh) in eyes[:2]]
                        eye_cx = sum(eye_cx_vals) / len(eye_cx_vals)
                        norm = eye_cx / max(bw, 1)
                        gaze_center = int(0.35 <= norm <= 0.65)
                    payload["gaze_direction_center"] = float(gaze_center)
                    payload["gaze_on_script"] = float(int(gaze_center == 1 and head_forward == 1))

                    # Phone heuristic without hands in fallback mode.
                    phone_detected, phone_conf, phone_distance, roi_box = detect_phone_heuristic(
                        frame, (x, y, bw, bh), None
                    )
                    payload["phone_distance"] = float(phone_distance)

                    rx1, ry1, rx2, ry2 = roi_box
                    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (120, 120, 120), 1)

                    gaze_text = f"Gaze: {'Center' if gaze_center else 'Away'} (fallback)"
                    head_text = f"Head: {'Forward' if head_forward else 'Turned'} yaw={yaw:.1f} pitch={pitch:.1f}"
                    phone_text = f"Phone: {'Detected' if phone_detected else 'Not Detected'} dist={phone_distance:.0f} conf={phone_conf:.0f}"
                    extra_dbg = f"FaceArea={face_area:.0f} HeadMove={head_movement:.3f} Mode=Fallback"
                else:
                    payload["face_conf"] = 0.0
                    gaze_text = "Gaze: No Face"
                    head_text = "Head: No Face"
                    # If face is blocked, still try global phone detection.
                    phone_detected, phone_conf, phone_distance, global_rect = detect_phone_global(frame)
                    payload["phone_distance"] = float(phone_distance)
                    if phone_detected:
                        phone_text = f"Phone: Detected dist={phone_distance:.0f} conf={phone_conf:.0f}"
                        extra_dbg = "Mode=Fallback GlobalPhone"
                        if global_rect is not None:
                            gx, gy, gw, gh = global_rect
                            cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), (0, 215, 255), 2)
                    else:
                        phone_text = f"Phone: Not Detected dist={phone_distance:.0f} conf={phone_conf:.0f}"

            # Ensure exact payload keys for top-10.
            payload = {k: float(payload.get(k, 0.0)) for k in TOP10_FEATURES}

            backend_status = "Error"
            backend_score = 0.0
            backend_msg = "Backend not reached"

            try:
                response = session.post(BACKEND_URL, json=payload, timeout=2.5)
                if response.ok:
                    out = response.json()
                    backend_status = str(out.get("status", "Unknown"))
                    backend_score = float(out.get("score", 0.0))
                    backend_msg = "Backend OK"
                else:
                    backend_msg = f"Backend returned {response.status_code}"
                    print(f"[CAMERA] {backend_msg}: {response.text}")
            except requests.exceptions.ConnectionError:
                backend_msg = "Cannot connect to backend"
            except requests.exceptions.Timeout:
                backend_msg = "Backend timeout"
            except Exception as exc:
                backend_msg = f"Request failed: {type(exc).__name__}"
                print("[CAMERA] Request exception:", exc)

            if backend_msg != "Backend OK" and backend_msg != last_backend_error:
                print("[CAMERA]", backend_msg)
                last_backend_error = backend_msg
            if backend_msg == "Backend OK":
                last_backend_error = ""

            pred_color = (0, 255, 0) if backend_status == "Safe" else (0, 165, 255) if backend_status == "Suspicious" else (0, 0, 255)
            phone_is_detected = "Detected" in phone_text
            draw_status(
                frame,
                [
                    (f"Prediction: {backend_status} ({backend_score:.3f})", pred_color),
                    (gaze_text, (230, 230, 230)),
                    (head_text, (230, 230, 230)),
                    (phone_text, (0, 215, 255) if phone_is_detected else (180, 180, 180)),
                    (f"Backend: {backend_msg}", (255, 255, 255)),
                    (extra_dbg, (180, 180, 180)),
                ],
            )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            if key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                try:
                    cv2.setWindowProperty(
                        WINDOW_NAME,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                    )
                except Exception:
                    pass

    cap.release()
    cv2.destroyAllWindows()
    session.close()
    print("Camera stopped.")


if __name__ == "__main__":
    main()