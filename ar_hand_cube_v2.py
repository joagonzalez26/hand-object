"""
AR Hand Object v2 - PNG Assets + Two-Hand 3D Lock :)

INSTALACIÓN:
  pip install opencv-python mediapipe numpy

EJECUTAR:
  python ar_hand_cube_v2.py

CONTROLES:
  Pellizcar índice + pulgar cerca del objeto → agarrar con una mano
  Poner el objeto entre las dos manos → queda insertado entre ambas
  Mover las dos manos → moverlo como figura 3D
  Separar/juntar manos → agrandar/achicar
  Cerrar puño → alternar Cubo ↔ Globo
  ESPACIO → cambiar modo manual: Cubo / Globo / Wireframe / Pirámide
  R → resetear objeto al centro
  Q / ESC → salir

NOTA:
  Dejá estos PNG en la misma carpeta que este archivo:
  - cube_asset_transparent_512.png
  - sphere_asset_transparent_512.png

"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time
from pathlib import Path

# ── MediaPipe setup ────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands

hand_det = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.67,
    min_tracking_confidence=0.58,
)

# ── Assets PNG ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
CUBE_ASSET_PATH = BASE_DIR / "cube_asset_transparent_512.png"
SPHERE_ASSET_PATH = BASE_DIR / "sphere_asset_transparent_512.png"

USE_PNG_ASSETS = True
CUBE_ASSET = None
SPHERE_ASSET = None

# Optimización: cache de assets escalados/rotados/deformados.
ASSET_SCALE = 1.95
ASSET_CACHE = {}
MAX_ASSET_CACHE = 70

# ── Estado general ─────────────────────────────────────────────────────────────
MODES = ["Cube mode.", "Balloon mode.", "Wireframe mode.", "Pyramid mode."]
mode_idx = 0

# Cubo + bola. El puño vuelve a alternar entre ambos.
balloon_mode = False
fist_was_active = False
last_toggle_time = 0.0
TOGGLE_COOLDOWN = 0.80

# Pinch / grab de una mano
grabbed_by = None
grab_offset_x = 0.0
grab_offset_y = 0.0
grab_vx = 0.0
grab_vy = 0.0
pinch_was_active = {}
last_pinch_points = {}

# Lock entre dos manos
two_hand_locked = False
lock_release_frames = 0
lock_cooldown = 0  # evita que vuelva a pegarse apenas lo sacás del medio
object_tilt_x = 0.0
object_tilt_y = 0.0

# Rotación
rot_x = 0.42
rot_y = 0.40
rot_z = 0.0

# Física del objeto
object_x = None
object_y = None
object_vx = 0.0
object_vy = 0.0
object_size = 82
base_object_size = 82

# Centro de descanso
rest_x = None
rest_y = None

# Seguimiento de manos
last_hand_centers = {}
last_hit_time = 0.0

# Cámara: natural y liviana
CAMERA_CONTRAST = 1.03
CAMERA_BRIGHTNESS = -1

# ── Helpers matemáticos ────────────────────────────────────────────────────────
def clamp(value, min_value, max_value):
    return max(min_value, min(value, max_value))


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_angle(a, b, t):
    diff = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + diff * t


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def normalize(vx, vy):
    length = math.hypot(vx, vy)
    if length < 0.0001:
        return 0.0, -1.0
    return vx / length, vy / length


def gray(level):
    level = int(clamp(level, 0, 255))
    return (level, level, level)


def point_segment_distance(px, py, ax, ay, bx, by):
    abx = bx - ax
    aby = by - ay
    apx = px - ax
    apy = py - ay

    ab_len2 = abx * abx + aby * aby
    if ab_len2 < 0.0001:
        return math.hypot(px - ax, py - ay)

    t = (apx * abx + apy * aby) / ab_len2
    t = clamp(t, 0.0, 1.0)

    cx = ax + t * abx
    cy = ay + t * aby
    return math.hypot(px - cx, py - cy)


# ── Cámara / estética ──────────────────────────────────────────────────────────
def add_camera_grade(frame):
    return cv2.convertScaleAbs(frame, alpha=CAMERA_CONTRAST, beta=CAMERA_BRIGHTNESS)


# ── Carga y limpieza de assets ─────────────────────────────────────────────────
def load_rgba_asset(path):
    """Carga PNG con transparencia y limpia halos blancos de borde."""
    if not path.exists():
        print(f"No encontré el asset: {path.name}")
        return None

    asset = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if asset is None or len(asset.shape) < 3 or asset.shape[2] != 4:
        print(f"No pude cargar bien el PNG con alpha: {path.name}")
        return None

    bgr = asset[:, :, :3].astype(np.float32)
    alpha = asset[:, :, 3].astype(np.float32) / 255.0

    # Quita halo blanco típico de PNG recortado desde fondo claro.
    visible = alpha > 0.0
    safe_alpha = np.maximum(alpha, 1e-5)
    for c in range(3):
        channel = bgr[:, :, c]
        channel[visible] = np.clip(
            (channel[visible] - (1.0 - alpha[visible]) * 255.0) / safe_alpha[visible],
            0,
            255,
        )
        bgr[:, :, c] = channel

    alpha_u8 = asset[:, :, 3].copy()
    alpha_u8 = cv2.erode(alpha_u8, np.ones((2, 2), np.uint8), iterations=1)
    alpha_u8 = cv2.GaussianBlur(alpha_u8, (3, 3), 0)
    alpha_u8[alpha_u8 < 8] = 0

    # Limpieza extra del borde blanco del cubo.
    if "cube" in path.stem.lower():
        bgr_u8 = bgr.astype(np.uint8)
        white_edge = (
            (bgr_u8[:, :, 0] > 218) &
            (bgr_u8[:, :, 1] > 218) &
            (bgr_u8[:, :, 2] > 218) &
            (alpha_u8 > 20)
        )
        alpha_u8[white_edge] = 0

    return np.dstack([bgr.astype(np.uint8), alpha_u8])


# ── Overlay PNG con pseudo 3D ──────────────────────────────────────────────────
def get_transformed_asset(asset, size, angle_deg, tilt_x=0.0, tilt_y=0.0):
    """Devuelve asset escalado/rotado/deformado desde cache para rendimiento."""
    if asset is None:
        return None

    h, w = asset.shape[:2]

    target = max(24, int(round((size * ASSET_SCALE) / 6) * 6))
    angle_q = int(round(angle_deg / 7) * 7)
    tilt_x_q = round(clamp(tilt_x, -0.45, 0.45) / 0.08) * 0.08
    tilt_y_q = round(clamp(tilt_y, -0.45, 0.45) / 0.08) * 0.08

    key = (id(asset), target, angle_q, tilt_x_q, tilt_y_q)
    if key in ASSET_CACHE:
        return ASSET_CACHE[key]

    scale = target / max(w, h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    img = cv2.resize(asset, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Pseudo perspectiva: hace que el PNG se comporte más como figura 3D.
    if abs(tilt_x_q) > 0.001 or abs(tilt_y_q) > 0.001:
        ww, hh = new_w, new_h
        tx = float(tilt_x_q)
        ty = float(tilt_y_q)

        inset_left = max(0.0, -ty) * ww * 0.16
        inset_right = max(0.0, ty) * ww * 0.16
        top_shift_l = max(0.0, tx) * hh * 0.10
        top_shift_r = max(0.0, -tx) * hh * 0.10
        bottom_shift_l = max(0.0, -tx) * hh * 0.10
        bottom_shift_r = max(0.0, tx) * hh * 0.10

        src = np.float32([[0, 0], [ww - 1, 0], [ww - 1, hh - 1], [0, hh - 1]])
        dst = np.float32([
            [inset_left, top_shift_l],
            [ww - 1 - inset_right, top_shift_r],
            [ww - 1 - inset_right, hh - 1 - bottom_shift_r],
            [inset_left, hh - 1 - bottom_shift_l],
        ])

        matrix = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(
            img,
            matrix,
            (ww, hh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

    # Rotación 2D final.
    if abs(angle_q) > 0:
        hh, ww = img.shape[:2]
        center = (ww / 2, hh / 2)
        matrix = cv2.getRotationMatrix2D(center, angle_q, 1.0)
        cos = abs(matrix[0, 0])
        sin = abs(matrix[0, 1])
        bound_w = int((hh * sin) + (ww * cos))
        bound_h = int((hh * cos) + (ww * sin))
        matrix[0, 2] += bound_w / 2 - center[0]
        matrix[1, 2] += bound_h / 2 - center[1]
        img = cv2.warpAffine(
            img,
            matrix,
            (bound_w, bound_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

    if len(ASSET_CACHE) > MAX_ASSET_CACHE:
        ASSET_CACHE.pop(next(iter(ASSET_CACHE)))

    ASSET_CACHE[key] = img
    return img


def overlay_rgba_center(frame, asset, cx, cy, size, angle_deg=0.0, tilt_x=0.0, tilt_y=0.0, opacity=1.0):
    """Dibuja PNG transparente centrado con transformación pseudo 3D."""
    transformed = get_transformed_asset(asset, size, angle_deg, tilt_x, tilt_y)
    if transformed is None:
        return False

    new_h, new_w = transformed.shape[:2]
    x0 = int(cx - new_w / 2)
    y0 = int(cy - new_h / 2)
    x1 = x0 + new_w
    y1 = y0 + new_h

    frame_h, frame_w = frame.shape[:2]
    if x1 <= 0 or y1 <= 0 or x0 >= frame_w or y0 >= frame_h:
        return True

    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    sx1 = new_w - max(0, x1 - frame_w)
    sy1 = new_h - max(0, y1 - frame_h)

    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = dx0 + (sx1 - sx0)
    dy1 = dy0 + (sy1 - sy0)

    cut = transformed[sy0:sy1, sx0:sx1]
    rgb = cut[:, :, :3].astype(np.float32)
    alpha = (cut[:, :, 3:4].astype(np.float32) / 255.0) * opacity

    roi = frame[dy0:dy1, dx0:dx1].astype(np.float32)
    blended = rgb * alpha + roi * (1.0 - alpha)
    frame[dy0:dy1, dx0:dx1] = blended.astype(np.uint8)
    return True


# ── Fallback OpenCV: figuras dibujadas ─────────────────────────────────────────
CUBE_VERTS = np.array([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
], dtype=float)

CUBE_FACES = [
    ([4, 5, 6, 7], 0),
    ([0, 1, 2, 3], 1),
    ([0, 1, 5, 4], 2),
    ([3, 2, 6, 7], 3),
    ([0, 3, 7, 4], 4),
    ([1, 2, 6, 5], 5),
]


def rot3d(pts, rx, ry, rz):
    out = []
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    for x, y, z in pts:
        x1 = x * cy + z * sy
        z1 = -x * sy + z * cy
        y1 = y
        y2 = y1 * cx - z1 * sx
        z2 = y1 * sx + z1 * cx
        x2 = x1
        x3 = x2 * cz - y2 * sz
        y3 = x2 * sz + y2 * cz
        out.append([x3, y3, z2])
    return out


def project(pts3d, cx, cy, size):
    fov = 4.2
    out2d = []
    for x, y, z in pts3d:
        scale = fov / (fov + z)
        sx = int(cx + x * size * scale)
        sy = int(cy + y * size * scale)
        out2d.append((sx, sy))
    return out2d


def draw_cube_bw(img, cx, cy, size, rx, ry, rz, alpha=0.90):
    verts3d = rot3d(CUBE_VERTS * 0.88, rx, ry, rz)
    pts2d = project(verts3d, cx, cy, size)

    face_order = []
    for indices, face_id in CUBE_FACES:
        avgz = sum(verts3d[i][2] for i in indices) / 4
        face_order.append((avgz, indices, face_id))
    face_order.sort(key=lambda f: f[0])

    overlay = img.copy()
    for avgz, indices, face_id in face_order:
        pts = np.array([pts2d[i] for i in indices], dtype=np.int32)
        depth = clamp((avgz + 1.25) / 2.5, 0.0, 1.0)
        level = 48 + depth * 168
        if face_id == 3:
            level += 34
        elif face_id == 0:
            level += 18
        elif face_id == 1:
            level -= 42
        cv2.fillConvexPoly(overlay, pts, gray(level), cv2.LINE_AA)
        cv2.polylines(overlay, [pts], True, gray(248), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def draw_balloon_bw(img, cx, cy, radius, alpha=0.91):
    overlay = img.copy()
    for r in range(radius, 0, -2):
        q = 1.0 - r / radius
        cv2.circle(overlay, (cx, cy), r, gray(54 + q * 186), -1, cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), radius, gray(250), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def draw_wire_sphere_bw(img, cx, cy, r):
    for ri in range(1, 8):
        phi = (ri / 8) * math.pi
        yr = int(cy + r * math.cos(phi))
        xr = int(r * math.sin(phi))
        ry_e = max(1, int(xr * 0.38))
        cv2.ellipse(img, (cx, yr), (xr, ry_e), 0, 0, 360, gray(238), 1, cv2.LINE_AA)

    for si in range(12):
        theta = (si / 12) * math.pi * 2
        prev = None
        for ri in range(24):
            phi = (ri / 23) * math.pi
            x = int(cx + r * math.sin(phi) * math.cos(theta))
            y = int(cy + r * math.cos(phi))
            if prev:
                cv2.line(img, prev, (x, y), gray(224), 1, cv2.LINE_AA)
            prev = (x, y)


PYR_VERTS = np.array([
    [0, -1.55, 0],
    [-1, 0.75, -1],
    [1, 0.75, -1],
    [1, 0.75, 1],
    [-1, 0.75, 1],
], dtype=float)

PYR_FACES = [
    ([1, 2, 3, 4], 0),
    ([0, 1, 2], 1),
    ([0, 2, 3], 2),
    ([0, 3, 4], 3),
    ([0, 4, 1], 4),
]


def draw_pyramid_bw(img, cx, cy, size, rx, ry, rz, alpha=0.90):
    verts3d = rot3d(PYR_VERTS * 0.86, rx, ry, rz)
    pts2d = project(verts3d, cx, cy, size)

    face_order = []
    for indices, face_id in PYR_FACES:
        avgz = sum(verts3d[i][2] for i in indices) / len(indices)
        face_order.append((avgz, indices, face_id))
    face_order.sort(key=lambda f: f[0])

    overlay = img.copy()
    for avgz, indices, face_id in face_order:
        pts = np.array([pts2d[i] for i in indices], dtype=np.int32)
        depth = clamp((avgz + 1.2) / 2.4, 0, 1)
        cv2.fillPoly(overlay, [pts], gray(42 + depth * 188), cv2.LINE_AA)
        cv2.polylines(overlay, [pts], True, gray(250), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


# ── Mano: dibujo y gestos ──────────────────────────────────────────────────────
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

FINGER_TIPS = [4, 8, 12, 16, 20]
COLLISION_POINTS = [0, 4, 8, 12, 16, 20]


def landmark_to_px(lm, W, H):
    return int(lm.x * W), int(lm.y * H)


def draw_hand_minimal(img, landmarks, W, H, pinch=False):
    pts = [landmark_to_px(lm, W, H) for lm in landmarks.landmark]

    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], (10, 10, 10), 4, cv2.LINE_AA)

    line_color = gray(246) if not pinch else gray(255)
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], line_color, 2, cv2.LINE_AA)

    for i, p in enumerate(pts):
        if i in (4, 8) and pinch:
            radius = 6
            color = gray(255)
        elif i == 0:
            radius = 5
            color = gray(245)
        elif i in FINGER_TIPS:
            radius = 4
            color = gray(238)
        else:
            radius = 3
            color = gray(205)
        cv2.circle(img, p, radius + 1, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(img, p, radius, color, -1, cv2.LINE_AA)

    if pinch:
        cv2.line(img, pts[4], pts[8], gray(255), 2, cv2.LINE_AA)
        mx = int((pts[4][0] + pts[8][0]) / 2)
        my = int((pts[4][1] + pts[8][1]) / 2)
        cv2.circle(img, (mx, my), 8, gray(255), -1, cv2.LINE_AA)
        cv2.circle(img, (mx, my), 11, gray(0), 1, cv2.LINE_AA)


def norm_dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def is_fist(landmarks):
    lm = landmarks.landmark
    palm_ids = [0, 5, 9, 13, 17]
    palm_x = sum(lm[i].x for i in palm_ids) / len(palm_ids)
    palm_y = sum(lm[i].y for i in palm_ids) / len(palm_ids)

    class Point:
        pass

    palm = Point()
    palm.x = palm_x
    palm.y = palm_y

    folded = 0
    for tip, mcp in [(8, 5), (12, 9), (16, 13), (20, 17)]:
        tip_to_palm = norm_dist(lm[tip], palm)
        mcp_to_palm = norm_dist(lm[mcp], palm)
        if tip_to_palm < mcp_to_palm * 1.55:
            folded += 1

    if norm_dist(lm[4], palm) < norm_dist(lm[5], palm) * 1.75:
        folded += 1

    return folded >= 4


def get_hand_center(landmarks, W, H):
    lm = landmarks.landmark
    palm_ids = [0, 5, 9, 13, 17]
    x = sum(lm[i].x for i in palm_ids) / len(palm_ids)
    y = sum(lm[i].y for i in palm_ids) / len(palm_ids)
    return int(x * W), int(y * H)


def get_collision_points(landmarks, W, H):
    lm = landmarks.landmark
    pts = [landmark_to_px(lm[i], W, H) for i in COLLISION_POINTS]
    pts.append(get_hand_center(landmarks, W, H))
    return pts


def get_pinch_info(landmarks, W, H):
    lm = landmarks.landmark
    thumb = lm[4]
    index = lm[8]
    wrist = lm[0]
    middle_mcp = lm[9]

    thumb_px = landmark_to_px(thumb, W, H)
    index_px = landmark_to_px(index, W, H)
    pinch_x = int((thumb_px[0] + index_px[0]) / 2)
    pinch_y = int((thumb_px[1] + index_px[1]) / 2)

    pinch_distance = dist(thumb_px, index_px)
    palm_size = dist(landmark_to_px(wrist, W, H), landmark_to_px(middle_mcp, W, H))
    threshold = clamp(palm_size * 0.42, 24, 54)

    return pinch_distance < threshold, (pinch_x, pinch_y), pinch_distance, threshold


# ── Física / control ───────────────────────────────────────────────────────────
def reset_object(W, H):
    global object_x, object_y, object_vx, object_vy, object_size, rot_x, rot_y, rot_z
    global grabbed_by, rest_x, rest_y, two_hand_locked, lock_release_frames, lock_cooldown, object_tilt_x, object_tilt_y

    rest_x = W * 0.5
    rest_y = H * 0.46
    object_x = rest_x
    object_y = rest_y
    object_vx = 0.0
    object_vy = 0.0
    object_size = base_object_size
    rot_x = 0.42
    rot_y = 0.40
    rot_z = 0.0
    object_tilt_x = 0.0
    object_tilt_y = 0.0
    grabbed_by = None
    two_hand_locked = False
    lock_release_frames = 0
    lock_cooldown = 0


def is_object_between_hands(obj_x, obj_y, left_hand, right_hand):
    lx, ly = left_hand
    rx, ry = right_hand
    hand_dist = math.hypot(rx - lx, ry - ly)
    if hand_dist < 60:
        return False

    mid_x = (lx + rx) * 0.5
    mid_y = (ly + ry) * 0.5
    dist_to_segment = point_segment_distance(obj_x, obj_y, lx, ly, rx, ry)
    dist_to_mid = math.hypot(obj_x - mid_x, obj_y - mid_y)

    corridor_radius = max(60, hand_dist * 0.34)
    mid_limit = hand_dist * 0.90
    return dist_to_segment < corridor_radius and dist_to_mid < mid_limit


def apply_two_hand_lock(hand_centers, active_pinch_points, W, H):
    """Control 3D entre dos manos. Si hay dos pellizcos activos, esos pellizcos achican/agrandan."""
    global two_hand_locked, lock_release_frames, lock_cooldown, grabbed_by
    global object_x, object_y, object_vx, object_vy, object_size
    global rot_x, rot_y, rot_z, object_tilt_x, object_tilt_y

    # Prioridad: dos pellizcos activos. Eso es lo que va a controlar tamaño.
    using_two_pinches = len(active_pinch_points) >= 2

    # Si hay dos pellizcos, dejamos que tome control aunque antes una mano lo haya agarrado.
    # Este era el problema: el primer pellizco quedaba como grabbed_by='hand_0' y bloqueaba el escalado.
    if grabbed_by is not None and grabbed_by != "two_hands" and using_two_pinches:
        grabbed_by = "two_hands"
        object_vx = 0.0
        object_vy = 0.0

    if lock_cooldown > 0 and not two_hand_locked and not using_two_pinches:
        return False

    if grabbed_by is not None and grabbed_by != "two_hands" and not using_two_pinches:
        return False

    if using_two_pinches:
        control_points = list(active_pinch_points.values())[:2]
    else:
        if len(hand_centers) < 2:
            if two_hand_locked:
                lock_release_frames += 1
                if lock_release_frames > 8:
                    two_hand_locked = False
                    lock_release_frames = 0
                    grabbed_by = None
            return False

        centers = list(hand_centers)
        best_pair = (centers[0], centers[1])
        best_d = -1
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                d = dist(centers[i], centers[j])
                if d > best_d:
                    best_d = d
                    best_pair = (centers[i], centers[j])
        control_points = [best_pair[0], best_pair[1]]

    p1, p2 = control_points[0], control_points[1]
    if p1[0] <= p2[0]:
        left_hand, right_hand = p1, p2
    else:
        left_hand, right_hand = p2, p1

    lx, ly = left_hand
    rx, ry = right_hand
    control_dist = math.hypot(rx - lx, ry - ly)
    mid_x = (lx + rx) * 0.5
    mid_y = (ly + ry) * 0.5
    hand_angle = math.atan2(ry - ly, rx - lx)

    if control_dist < 35:
        return False

    # Captura: si hay dos pellizcos, es más fácil insertar el objeto.
    if not two_hand_locked:
        if using_two_pinches:
            capture_ok = dist((mid_x, mid_y), (object_x, object_y)) < object_size * 3.4
        else:
            capture_ok = is_object_between_hands(object_x, object_y, left_hand, right_hand)

        if capture_ok:
            two_hand_locked = True
            lock_release_frames = 0
            grabbed_by = "two_hands"
            object_vx = 0.0
            object_vy = 0.0
            print("Objeto insertado/controlado entre las dos manos.")

    if not two_hand_locked:
        return False

    # Cuando está bloqueado, se queda entre las manos.
    object_x = lerp(object_x, mid_x, 0.42)
    object_y = lerp(object_y, mid_y, 0.42)
    object_vx = 0.0
    object_vy = 0.0
    grabbed_by = "two_hands"

    # CLAVE: dos pellizcos = control de tamaño.
    # Juntar pellizcos achica, separar pellizcos agranda.
    if using_two_pinches:
        # Dos pellizcos = tamaño directo. Juntar achica, separar agranda.
        # Un poco más sensible para que se note claramente.
        target_size = clamp(control_dist * 0.46, 34, 220)
        object_size = lerp(object_size, target_size, 0.34)
    else:
        target_size = clamp(control_dist * 0.38, 60, 205)
        object_size = lerp(object_size, target_size, 0.18)

    # Rotación/tilt para sensación 3D, no imagen plana.
    rot_z = lerp_angle(rot_z, hand_angle, 0.22)
    height_diff = (ly - ry)
    rot_x = lerp(rot_x, height_diff * 0.010, 0.16)
    rot_y = lerp(rot_y, (control_dist - 170) * 0.004, 0.14)

    object_tilt_x = lerp(object_tilt_x, clamp(height_diff * 0.006, -0.42, 0.42), 0.18)
    object_tilt_y = lerp(object_tilt_y, clamp((control_dist - 170) * 0.0022, -0.40, 0.40), 0.14)

    # Si hay dos pellizcos, no lo soltamos mientras existan: queda controlado.
    if using_two_pinches:
        lock_release_frames = 0
    else:
        if control_dist < 45 or control_dist > W * 0.88:
            lock_release_frames += 1
        else:
            lock_release_frames = 0

    if lock_release_frames > 10:
        two_hand_locked = False
        lock_release_frames = 0
        grabbed_by = None
        print("Objeto liberado de las dos manos.")
        return False

    return True


def apply_pinch_grab(hand_key, pinch_active, pinch_point):
    """Agarra con una mano. Si está insertado entre dos manos, el pellizco lo despega."""
    global grabbed_by, grab_offset_x, grab_offset_y, grab_vx, grab_vy
    global object_x, object_y, object_vx, object_vy, rot_x, rot_y, rot_z
    global two_hand_locked, lock_cooldown

    previous_pinch = pinch_was_active.get(hand_key, False)
    pinch_was_active[hand_key] = pinch_active

    prev_point = last_pinch_points.get(hand_key, pinch_point)
    pvx = pinch_point[0] - prev_point[0]
    pvy = pinch_point[1] - prev_point[1]
    last_pinch_points[hand_key] = pinch_point

    grab_radius = object_size * 2.05

    # NUEVO: si el objeto está insertado entre las dos manos,
    # un pellizco de una sola mano sobre el objeto lo saca del lock.
    if two_hand_locked:
        if pinch_active and not previous_pinch and dist(pinch_point, (object_x, object_y)) < grab_radius:
            two_hand_locked = False
            lock_cooldown = 18
            grabbed_by = hand_key
            grab_offset_x = object_x - pinch_point[0]
            grab_offset_y = object_y - pinch_point[1]
            grab_vx = 0.0
            grab_vy = 0.0
            object_vx = 0.0
            object_vy = 0.0
            print("Objeto sacado del lock de dos manos.")
        else:
            return

    # Agarre normal con una mano.
    if pinch_active and not previous_pinch and grabbed_by is None:
        if dist(pinch_point, (object_x, object_y)) < grab_radius:
            grabbed_by = hand_key
            grab_offset_x = object_x - pinch_point[0]
            grab_offset_y = object_y - pinch_point[1]
            grab_vx = 0.0
            grab_vy = 0.0
            object_vx = 0.0
            object_vy = 0.0
            print("Objeto agarrado con pinch.")

    # Mientras está agarrado, sigue el punto de pellizco.
    if pinch_active and grabbed_by == hand_key:
        target_x = pinch_point[0] + grab_offset_x
        target_y = pinch_point[1] + grab_offset_y
        dx = target_x - object_x
        dy = target_y - object_y

        object_vx = dx * 0.32 + pvx * 0.12
        object_vy = dy * 0.32 + pvy * 0.12
        object_x += object_vx
        object_y += object_vy

        grab_vx = object_vx
        grab_vy = object_vy

        rot_y += pvx * 0.006
        rot_x += pvy * 0.006
        rot_z += (pvx - pvy) * 0.002

    # Al soltar, queda libre y flotando. El cooldown evita que se pegue otra vez al instante.
    if not pinch_active and previous_pinch and grabbed_by == hand_key:
        grabbed_by = None
        object_vx = clamp(grab_vx * 0.20, -10, 10)
        object_vy = clamp(grab_vy * 0.20, -10, 10)
        lock_cooldown = 14
        print("Objeto soltado.")


def apply_hand_push(landmarks, hand_key, W, H):
    """Empuje suave con mano abierta si no está agarrado ni insertado."""
    global object_x, object_y, object_vx, object_vy, rot_x, rot_y, rot_z, last_hit_time

    if grabbed_by is not None or two_hand_locked:
        return

    center = get_hand_center(landmarks, W, H)
    prev_center = last_hand_centers.get(hand_key, center)
    hvx = center[0] - prev_center[0]
    hvy = center[1] - prev_center[1]
    speed = math.hypot(hvx, hvy)
    last_hand_centers[hand_key] = center

    points = get_collision_points(landmarks, W, H)
    collision_radius = object_size * 0.94 + 24

    for p in points:
        d = dist(p, (object_x, object_y))
        if d < collision_radius:
            away_x = object_x - p[0]
            away_y = object_y - p[1]
            nx, ny = normalize(away_x, away_y)

            penetration = collision_radius - d
            impulse = 1.3 + penetration * 0.045 + min(speed, 42) * 0.18

            object_vx += nx * impulse + hvx * 0.22
            object_vy += ny * impulse + hvy * 0.22

            rot_y += hvx * 0.006
            rot_x += hvy * 0.006
            rot_z += (hvx - hvy) * 0.002

            object_x += nx * max(1.0, penetration * 0.12)
            object_y += ny * max(1.0, penetration * 0.12)
            last_hit_time = time.time()
            break


def update_object_physics(W, H):
    global object_x, object_y, object_vx, object_vy, object_size, rot_x, rot_y, rot_z, object_tilt_x, object_tilt_y

    if two_hand_locked:
        return

    if grabbed_by is None:
        object_size += (base_object_size - object_size) * 0.025

        float_t = time.time()
        target_x = rest_x + math.sin(float_t * 1.15) * 8
        target_y = rest_y + math.cos(float_t * 1.35) * 7

        object_vx += (target_x - object_x) * 0.004
        object_vy += (target_y - object_y) * 0.004

        object_x += object_vx
        object_y += object_vy

        object_vx *= 0.900
        object_vy *= 0.900

        # Volver la deformación pseudo 3D a neutro cuando no está entre manos.
        object_tilt_x = lerp(object_tilt_x, 0.0, 0.05)
        object_tilt_y = lerp(object_tilt_y, 0.0, 0.05)
    else:
        object_vx *= 0.70
        object_vy *= 0.70

    if abs(object_vx) < 0.030:
        object_vx = 0.0
    if abs(object_vy) < 0.030:
        object_vy = 0.0

    rot_y += object_vx * 0.0030 + 0.006
    rot_x += object_vy * 0.0030 + 0.004
    rot_z += object_vx * 0.0010

    margin = object_size * 1.12
    if object_x < margin:
        object_x = margin
        object_vx = abs(object_vx) * 0.62
    elif object_x > W - margin:
        object_x = W - margin
        object_vx = -abs(object_vx) * 0.62

    if object_y < margin + 45:
        object_y = margin + 45
        object_vy = abs(object_vy) * 0.62
    elif object_y > H - margin:
        object_y = H - margin
        object_vy = -abs(object_vy) * 0.62

    object_vx = clamp(object_vx, -26, 26)
    object_vy = clamp(object_vy, -26, 26)


def update_fist_toggle(any_fist):
    """Puño cerrado: alterna entre cubo y bola."""
    global balloon_mode, fist_was_active, last_toggle_time, mode_idx

    now = time.time()
    rising_edge = any_fist and not fist_was_active

    if rising_edge and (now - last_toggle_time) > TOGGLE_COOLDOWN:
        balloon_mode = not balloon_mode
        last_toggle_time = now
        if not balloon_mode:
            mode_idx = 0
        print("Modo bola ON" if balloon_mode else "Modo cubo ON")

    fist_was_active = any_fist


# ── UI ────────────────────────────────────────────────────────────────────────
def draw_ui(frame, fps, mode_name, any_fist, any_pinch):
    H, W = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (W, 52), (18, 18, 18), -1)
    cv2.addWeighted(bar, 0.45, frame, 0.55, 0, frame)

    cv2.putText(frame, "AR Hand Object v2", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, gray(245), 1, cv2.LINE_AA)
    cv2.putText(frame, mode_name, (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.52, gray(238), 1, cv2.LINE_AA)
    cv2.putText(frame, "1 hand pinch = grab  |  2-hand pinch = shrink/scale  |  Fist = Cube/Ball", (14, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, gray(235), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:.0f} fps", (W - 78, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, gray(218), 1, cv2.LINE_AA)

    status = "BALLOON" if balloon_mode else "CUBE"
    cv2.putText(frame, status, (W - 178, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gray(245), 1, cv2.LINE_AA)
    if two_hand_locked:
        cv2.putText(frame, "LOCKED", (W - 285, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gray(255), 1, cv2.LINE_AA)
    elif grabbed_by is not None:
        cv2.putText(frame, "GRABBED", (W - 305, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gray(255), 1, cv2.LINE_AA)
    if any_fist:
        cv2.putText(frame, "FIST", (W - 395, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gray(245), 1, cv2.LINE_AA)
    if any_pinch:
        cv2.putText(frame, "PINCH", (W - 485, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gray(255), 1, cv2.LINE_AA)


# ── Main ──────────────────────────────────────────────────────────────────────
CUBE_ASSET = load_rgba_asset(CUBE_ASSET_PATH)
SPHERE_ASSET = load_rgba_asset(SPHERE_ASSET_PATH)
if CUBE_ASSET is None or SPHERE_ASSET is None:
    print("Aviso: si faltan los PNG, el programa usa las figuras dibujadas por OpenCV.")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
cap.set(cv2.CAP_PROP_FPS, 30)

print("=" * 82)
print("AR Hand Object v2 — cube/ball + two-hand pinch scale")
print("1 hand pinch: agarrar | 2-hand pinch: achicar/agrandar | Puño: cubo/bola | R: reset")
print("=" * 82)

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    H, W = frame.shape[:2]

    if object_x is None or object_y is None:
        reset_object(W, H)

    frame = add_camera_grade(frame)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    hand_res = hand_det.process(rgb)
    any_fist = False
    any_pinch = False
    seen_hand_keys = set()
    hand_centers = []
    active_pinch_points = {}

    if hand_res.multi_hand_landmarks:
        for idx, landmarks in enumerate(hand_res.multi_hand_landmarks):
            hand_key = f"hand_{idx}"
            seen_hand_keys.add(hand_key)

            center = get_hand_center(landmarks, W, H)
            hand_centers.append(center)

            pinch_active, pinch_point, _, _ = get_pinch_info(landmarks, W, H)
            fist_now = is_fist(landmarks)
            if fist_now:
                any_fist = True
                pinch_active = False

            any_pinch = any_pinch or pinch_active
            if pinch_active:
                active_pinch_points[hand_key] = pinch_point

            # Si hay dos pellizcos activos, NO usamos el agarre de una mano:
            # el control principal pasa a ser achicar/agrandar entre ambas manos.
            if len(active_pinch_points) < 2:
                apply_pinch_grab(hand_key, pinch_active, pinch_point)
            draw_hand_minimal(frame, landmarks, W, H, pinch=pinch_active)
            apply_hand_push(landmarks, hand_key, W, H)
    else:
        last_hand_centers.clear()

    # Limpiar manos no visibles
    for key in list(last_pinch_points.keys()):
        if key not in seen_hand_keys:
            pinch_was_active[key] = False
            last_pinch_points.pop(key, None)
            last_hand_centers.pop(key, None)
            if grabbed_by == key:
                grabbed_by = None

    if lock_cooldown > 0:
        lock_cooldown -= 1

    locked_now = apply_two_hand_lock(hand_centers, active_pinch_points, W, H)
    update_fist_toggle(any_fist)
    update_object_physics(W, H)

    draw_x = int(object_x)
    draw_y = int(object_y)
    sz = int(object_size)

    asset_angle = math.degrees(rot_z)
    if not two_hand_locked:
        asset_angle += math.sin(time.time() * 1.2) * 1.5

    # Render
    # Render: cubo o bola según el modo actual.
    if balloon_mode:
        if USE_PNG_ASSETS and SPHERE_ASSET is not None:
            overlay_rgba_center(
                frame,
                SPHERE_ASSET,
                draw_x,
                draw_y,
                sz,
                angle_deg=asset_angle * 0.30,
                tilt_x=object_tilt_x * 0.35,
                tilt_y=object_tilt_y * 0.35,
                opacity=0.98,
            )
        else:
            draw_balloon_bw(frame, draw_x, draw_y, sz)
        mode_name = "Ball mode — 2-hand pinch controls size."
    else:
        mode_name = MODES[mode_idx]
        if mode_idx == 0:
            if USE_PNG_ASSETS and CUBE_ASSET is not None:
                overlay_rgba_center(
                    frame,
                    CUBE_ASSET,
                    draw_x,
                    draw_y,
                    sz,
                    angle_deg=asset_angle,
                    tilt_x=object_tilt_x,
                    tilt_y=object_tilt_y,
                    opacity=0.98,
                )
            else:
                draw_cube_bw(frame, draw_x, draw_y, sz, rot_x, rot_y, rot_z)
        elif mode_idx == 1:
            if USE_PNG_ASSETS and SPHERE_ASSET is not None:
                overlay_rgba_center(
                    frame,
                    SPHERE_ASSET,
                    draw_x,
                    draw_y,
                    sz,
                    angle_deg=asset_angle * 0.30,
                    tilt_x=object_tilt_x * 0.35,
                    tilt_y=object_tilt_y * 0.35,
                    opacity=0.98,
                )
            else:
                draw_balloon_bw(frame, draw_x, draw_y, sz)
        elif mode_idx == 2:
            draw_wire_sphere_bw(frame, draw_x, draw_y, sz)
        elif mode_idx == 3:
            draw_pyramid_bw(frame, draw_x, draw_y, sz, rot_x, rot_y, rot_z)

    now = time.time()
    fps = 1.0 / max(now - prev_time, 0.001)
    prev_time = now
    draw_ui(frame, fps, mode_name, any_fist, any_pinch)

    cv2.imshow("AR Hand Object", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        break
    elif key == ord(" "):
        mode_idx = (mode_idx + 1) % len(MODES)
        if not balloon_mode:
            print(f"Modo: {MODES[mode_idx]}")
    elif key == ord("r"):
        reset_object(W, H)
        print("Objeto reseteado.")

cap.release()
cv2.destroyAllWindows()
