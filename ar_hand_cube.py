"""
AR Hand Object - Black & White 3D + Pinch Grab + Floating Center :D

INSTALACIÓN:
  pip install opencv-python mediapipe numpy

EJECUTAR:
  python ar_hand_cube.py

CONTROLES:
  Pellizcar índice + pulgar cerca del objeto → agarrar
  Mover la mano pellizcando → mover el objeto en círculo / arriba / abajo
  Soltar el pellizco → el objeto queda flotando suavemente
  Cerrar puño → alternar Cubo ↔ Globo
  ESPACIO → cambiar modo manual: Cubo / Globo / Wireframe / Pirámide
  R → resetear objeto al centro
  Q / ESC → salir

OBJETIVO VISUAL:
  - Objeto negro/blanco 3D aesthetic.
  - Aparece flotando en el centro.
  - Se puede agarrar con pellizco y mover en círculo con la mano.
  - Si no lo agarrás, queda flotando suave en el medio.
  - Mantiene la cámara natural, sin arruinar la imagen.
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time

# ── MediaPipe setup ────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands

hand_det = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.67,
    min_tracking_confidence=0.58,
)

# ── Estado general ─────────────────────────────────────────────────────────────
MODES = ["Cube mode.", "Balloon mode.", "Wireframe mode.", "Pyramid mode."]
mode_idx = 0

# Puño: alterna cubo/globo
balloon_mode = False
fist_was_active = False
last_toggle_time = 0.0
TOGGLE_COOLDOWN = 0.80

# Pinch/grab
pinch_was_active = {}
last_pinch_points = {}
grabbed_by = None
grab_offset_x = 0.0
grab_offset_y = 0.0
grab_vx = 0.0
grab_vy = 0.0

# Rotación del objeto
rot_x = 0.42
rot_y = 0.40
rot_z = 0.0

# Física del objeto
object_x = None
object_y = None
object_vx = 0.0
object_vy = 0.0
object_size = 68
base_object_size = 68

# Centro ideal para que siempre nazca y descanse flotando en el medio
rest_x = None
rest_y = None

# Seguimiento de manos
last_hand_centers = {}
last_hit_time = 0.0

# Cámara: natural con apenas contraste
CAMERA_CONTRAST = 1.03
CAMERA_BRIGHTNESS = -1

# ── Helpers matemáticos ────────────────────────────────────────────────────────
def clamp(value, min_value, max_value):
    return max(min_value, min(value, max_value))


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def normalize(vx, vy):
    length = math.hypot(vx, vy)
    if length < 0.0001:
        return 0.0, -1.0
    return vx / length, vy / length


def lerp_color(c1, c2, t):
    t = clamp(t, 0.0, 1.0)
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def shade_bgr(color, factor):
    return tuple(max(0, min(255, int(c * factor))) for c in color)


def gray(level):
    level = int(clamp(level, 0, 255))
    return (level, level, level)


# ── Proyección 3D ──────────────────────────────────────────────────────────────
def rot3d(pts, rx, ry, rz):
    out = []
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    for x, y, z in pts:
        # Y
        x1 = x * cy + z * sy
        z1 = -x * sy + z * cy
        y1 = y

        # X
        y2 = y1 * cx - z1 * sx
        z2 = y1 * sx + z1 * cx
        x2 = x1

        # Z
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


# ── Cámara / estética ──────────────────────────────────────────────────────────
def add_camera_grade(frame):
    """Cámara natural: no blanco y negro, no filtro fuerte."""
    return cv2.convertScaleAbs(frame, alpha=CAMERA_CONTRAST, beta=CAMERA_BRIGHTNESS)


def add_soft_shadow(img, cx, cy, size, strength=0.24, color=(0, 0, 0)):
    shadow = img.copy()
    cv2.ellipse(
        shadow,
        (cx + int(size * 0.14), cy + int(size * 0.82)),
        (int(size * 1.05), int(size * 0.24)),
        0,
        0,
        360,
        color,
        -1,
        cv2.LINE_AA,
    )
    cv2.addWeighted(shadow, strength, img, 1 - strength, 0, img)


def add_white_glow(img, cx, cy, radius, strength=0.18):
    """Glow blanco/gris suave alrededor del objeto."""
    glow = np.zeros_like(img)
    cv2.circle(glow, (cx, cy), max(8, int(radius * 1.18)), gray(245), -1, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=max(8, radius * 0.30), sigmaY=max(8, radius * 0.30))
    cv2.addWeighted(glow, strength, img, 1.0, 0, img)


# ── Geometría: cubo ────────────────────────────────────────────────────────────
CUBE_VERTS = np.array([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
], dtype=float)

CUBE_FACES = [
    ([4, 5, 6, 7], 0),  # front
    ([0, 1, 2, 3], 1),  # back
    ([0, 1, 5, 4], 2),  # bottom
    ([3, 2, 6, 7], 3),  # top
    ([0, 3, 7, 4], 4),  # left
    ([1, 2, 6, 5], 5),  # right
]


def draw_cube_bw(img, cx, cy, size, rx, ry, rz, alpha=0.90):
    """Cubo negro/blanco 3D aesthetic con bordes, sombra y brillo."""
    verts3d = rot3d(CUBE_VERTS * 0.88, rx, ry, rz)
    pts2d = project(verts3d, cx, cy, size)

    add_white_glow(img, cx, cy, size, strength=0.10)
    add_soft_shadow(img, cx, cy, size, strength=0.22, color=(0, 0, 0))

    face_order = []
    for indices, face_id in CUBE_FACES:
        avgz = sum(verts3d[i][2] for i in indices) / 4
        face_order.append((avgz, indices, face_id))
    face_order.sort(key=lambda f: f[0])

    overlay = img.copy()
    for avgz, indices, face_id in face_order:
        pts = np.array([pts2d[i] for i in indices], dtype=np.int32)
        depth = clamp((avgz + 1.25) / 2.5, 0.0, 1.0)

        # Blanco/negro realista: profundidad + cara específica
        level = 48 + depth * 168
        if face_id == 3:      # top claro
            level += 34
        elif face_id == 0:    # frente medio claro
            level += 18
        elif face_id == 1:    # fondo oscuro
            level -= 42
        elif face_id in (4, 5):
            level -= 8

        fill = gray(level)
        cv2.fillConvexPoly(overlay, pts, fill, cv2.LINE_AA)

        # Bordes blancos premium
        cv2.polylines(overlay, [pts], True, gray(248), 2, cv2.LINE_AA)

        # Línea interna para más profundidad
        center = np.mean(pts, axis=0).astype(int)
        inner = ((pts - center) * 0.70 + center).astype(np.int32)
        cv2.polylines(overlay, [inner], True, gray(170 + depth * 55), 1, cv2.LINE_AA)

        # Reflejo diagonal blanco
        p1 = tuple(((pts[0] * 0.72 + pts[1] * 0.28)).astype(int))
        p2 = tuple(((pts[3] * 0.35 + pts[2] * 0.65)).astype(int))
        cv2.line(overlay, p1, p2, gray(245), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


# ── Geometría: globo/esfera ────────────────────────────────────────────────────
def draw_balloon_bw(img, cx, cy, radius, alpha=0.91):
    """Globo blanco/negro 3D con volumen, sombra, brillo y nudo."""
    overlay = img.copy()

    add_white_glow(img, cx, cy, radius, strength=0.08)
    add_soft_shadow(overlay, cx, cy, radius, strength=0.16, color=(0, 0, 0))

    # Gradiente radial B/N
    for r in range(radius, 0, -2):
        q = 1.0 - r / radius
        level = 54 + q * 186
        cv2.circle(overlay, (cx, cy), r, gray(level), -1, cv2.LINE_AA)

    # Viñeta lateral oscura para 3D
    side = overlay.copy()
    cv2.circle(side, (cx + int(radius * 0.30), cy + int(radius * 0.16)), int(radius * 0.82), gray(42), -1, cv2.LINE_AA)
    mask = np.zeros_like(img[:, :, 0])
    cv2.circle(mask, (cx, cy), radius, 255, -1, cv2.LINE_AA)
    overlay[mask > 0] = cv2.addWeighted(side, 0.20, overlay, 0.80, 0)[mask > 0]

    # Brillo principal
    shine_center = (cx - int(radius * 0.30), cy - int(radius * 0.34))
    cv2.ellipse(
        overlay,
        shine_center,
        (max(5, int(radius * 0.18)), max(7, int(radius * 0.30))),
        -28,
        0,
        360,
        gray(255),
        -1,
        cv2.LINE_AA,
    )

    cv2.circle(overlay, (cx, cy), radius, gray(250), 2, cv2.LINE_AA)

    # Nudo inferior del globo
    knot = np.array([
        (cx - int(radius * 0.11), cy + int(radius * 0.92)),
        (cx + int(radius * 0.11), cy + int(radius * 0.92)),
        (cx, cy + int(radius * 1.12)),
    ], dtype=np.int32)
    cv2.fillPoly(overlay, [knot], gray(78), cv2.LINE_AA)
    cv2.polylines(overlay, [knot], True, gray(245), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


# ── Geometría: esfera wireframe ────────────────────────────────────────────────
def draw_wire_sphere_bw(img, cx, cy, r):
    add_white_glow(img, cx, cy, r, strength=0.06)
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


# ── Geometría: pirámide B/N ────────────────────────────────────────────────────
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

    add_white_glow(img, cx, cy, size, strength=0.10)
    add_soft_shadow(img, cx, cy, size, strength=0.22, color=(0, 0, 0))

    face_order = []
    for indices, face_id in PYR_FACES:
        avgz = sum(verts3d[i][2] for i in indices) / len(indices)
        face_order.append((avgz, indices, face_id))
    face_order.sort(key=lambda f: f[0])

    overlay = img.copy()
    for avgz, indices, face_id in face_order:
        pts = np.array([pts2d[i] for i in indices], dtype=np.int32)
        depth = clamp((avgz + 1.2) / 2.4, 0, 1)
        level = 42 + depth * 188
        cv2.fillPoly(overlay, [pts], gray(level), cv2.LINE_AA)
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

    # sombra del skeleton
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


# ── Física / control del objeto ────────────────────────────────────────────────
def reset_object(W, H):
    global object_x, object_y, object_vx, object_vy, object_size, rot_x, rot_y, rot_z, grabbed_by, rest_x, rest_y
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
    grabbed_by = None


def apply_pinch_grab(hand_key, pinch_active, pinch_point):
    """Agarra el objeto con pellizco. Así podés moverlo en círculo con la mano."""
    global grabbed_by, grab_offset_x, grab_offset_y, grab_vx, grab_vy
    global object_x, object_y, object_vx, object_vy, rot_x, rot_y, rot_z

    previous_pinch = pinch_was_active.get(hand_key, False)
    pinch_was_active[hand_key] = pinch_active

    prev_point = last_pinch_points.get(hand_key, pinch_point)
    pvx = pinch_point[0] - prev_point[0]
    pvy = pinch_point[1] - prev_point[1]
    last_pinch_points[hand_key] = pinch_point

    grab_radius = object_size * 1.80

    # Inicio del agarre: pellizco cerca del objeto.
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

    # Mientras está agarrado: sigue el pinch de manera precisa y suave.
    if pinch_active and grabbed_by == hand_key:
        target_x = pinch_point[0] + grab_offset_x
        target_y = pinch_point[1] + grab_offset_y

        dx = target_x - object_x
        dy = target_y - object_y

        # Más control, menos movimiento raro.
        object_vx = dx * 0.50 + pvx * 0.26
        object_vy = dy * 0.50 + pvy * 0.26
        object_x += object_vx
        object_y += object_vy

        grab_vx = object_vx
        grab_vy = object_vy

        # Al moverlo en círculo, rota lindo.
        rot_y += pvx * 0.010
        rot_x += pvy * 0.010
        rot_z += (pvx - pvy) * 0.003

    # Soltar: conserva apenas impulso, pero no sale volando.
    if not pinch_active and previous_pinch and grabbed_by == hand_key:
        grabbed_by = None
        object_vx = clamp(grab_vx * 0.45, -18, 18)
        object_vy = clamp(grab_vy * 0.45, -18, 18)
        print("Objeto soltado.")


def apply_hand_push(landmarks, hand_key, W, H):
    """Empuje suave con mano abierta si no está agarrado."""
    global object_x, object_y, object_vx, object_vy, rot_x, rot_y, rot_z, last_hit_time

    if grabbed_by is not None:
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
            impulse = 1.8 + penetration * 0.060 + min(speed, 42) * 0.25

            object_vx += nx * impulse + hvx * 0.34
            object_vy += ny * impulse + hvy * 0.34

            rot_y += hvx * 0.008
            rot_x += hvy * 0.008
            rot_z += (hvx - hvy) * 0.003

            object_x += nx * max(1.0, penetration * 0.12)
            object_y += ny * max(1.0, penetration * 0.12)
            last_hit_time = time.time()
            break


def update_object_physics(W, H):
    global object_x, object_y, object_vx, object_vy, rot_x, rot_y, rot_z

    if grabbed_by is None:
        # Flotación hacia el centro: suave, no invasiva.
        float_t = time.time()
        target_x = rest_x + math.sin(float_t * 1.15) * 8
        target_y = rest_y + math.cos(float_t * 1.35) * 7

        object_vx += (target_x - object_x) * 0.006
        object_vy += (target_y - object_y) * 0.006

        object_x += object_vx
        object_y += object_vy

        object_vx *= 0.925
        object_vy *= 0.925
    else:
        # Cuando está agarrado, ya se actualiza en apply_pinch_grab.
        object_vx *= 0.70
        object_vy *= 0.70

    if abs(object_vx) < 0.030:
        object_vx = 0.0
    if abs(object_vy) < 0.030:
        object_vy = 0.0

    # Giro continuo elegante
    rot_y += object_vx * 0.0030 + 0.006
    rot_x += object_vy * 0.0030 + 0.004
    rot_z += object_vx * 0.0010

    # Bordes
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


# ── Toggle con puño ────────────────────────────────────────────────────────────
def update_fist_toggle(any_fist):
    global balloon_mode, fist_was_active, last_toggle_time, mode_idx

    now = time.time()
    rising_edge = any_fist and not fist_was_active

    if rising_edge and (now - last_toggle_time) > TOGGLE_COOLDOWN:
        balloon_mode = not balloon_mode
        last_toggle_time = now
        if not balloon_mode:
            mode_idx = 0
        print("Modo globo ON" if balloon_mode else "Modo cubo ON")

    fist_was_active = any_fist


# ── UI ────────────────────────────────────────────────────────────────────────
def draw_ui(frame, fps, mode_name, any_fist, any_pinch):
    H, W = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (W, 52), (18, 18, 18), -1)
    cv2.addWeighted(bar, 0.45, frame, 0.55, 0, frame)

    cv2.putText(frame, "AR Hand Object", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, gray(245), 1, cv2.LINE_AA)
    cv2.putText(frame, mode_name, (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.52, gray(238), 1, cv2.LINE_AA)
    cv2.putText(frame, "Pinch = grab and move in circles  |  Open hand = soft push  |  Fist = Cube/Balloon", (14, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, gray(235), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:.0f} fps", (W - 78, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, gray(218), 1, cv2.LINE_AA)

    status = "BALLOON" if balloon_mode else "CUBE"
    cv2.putText(frame, status, (W - 178, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gray(245), 1, cv2.LINE_AA)
    if any_fist:
        cv2.putText(frame, "FIST", (W - 265, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gray(245), 1, cv2.LINE_AA)
    if any_pinch:
        cv2.putText(frame, "PINCH", (W - 355, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gray(255), 1, cv2.LINE_AA)
    if grabbed_by is not None:
        cv2.putText(frame, "GRABBED", (W - 470, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gray(255), 1, cv2.LINE_AA)


# ── Main loop ─────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

print("=" * 76)
print("AR Hand Object — black/white 3D + centered floating + pinch grab")
print("Pinch: agarrar/mover en círculo | Puño: cubo/globo | R: reset")
print("=" * 76)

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

    if hand_res.multi_hand_landmarks:
        for idx, landmarks in enumerate(hand_res.multi_hand_landmarks):
            hand_key = f"hand_{idx}"
            seen_hand_keys.add(hand_key)

            pinch_active, pinch_point, _, _ = get_pinch_info(landmarks, W, H)
            fist_now = is_fist(landmarks)

            if fist_now:
                any_fist = True
                pinch_active = False

            any_pinch = any_pinch or pinch_active

            apply_pinch_grab(hand_key, pinch_active, pinch_point)
            draw_hand_minimal(frame, landmarks, W, H, pinch=pinch_active)
            apply_hand_push(landmarks, hand_key, W, H)
    else:
        last_hand_centers.clear()

    # Limpieza de manos no visibles
    for key in list(last_pinch_points.keys()):
        if key not in seen_hand_keys:
            pinch_was_active[key] = False
            last_pinch_points.pop(key, None)
            last_hand_centers.pop(key, None)
            if grabbed_by == key:
                grabbed_by = None

    update_fist_toggle(any_fist)
    update_object_physics(W, H)

    draw_x = int(object_x)
    draw_y = int(object_y)
    sz = int(object_size)

    if balloon_mode:
        draw_balloon_bw(frame, draw_x, draw_y, sz)
        mode_name = "Balloon mode — pinch to grab and move it in circles."
    else:
        mode_name = MODES[mode_idx]
        if mode_idx == 0:
            draw_cube_bw(frame, draw_x, draw_y, sz, rot_x, rot_y, rot_z)
        elif mode_idx == 1:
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
