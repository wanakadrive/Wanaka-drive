import cv2
import numpy as np

mode = "RESET"
fail_count = 0

# =========================
# Memory (temporal smoothing)
# =========================
left_fit = None
right_fit = None


# =========================
# Contrast enhancement
# =========================
def enhance(gray):
    clahe = cv2.createCLAHE(2.0, (8, 8))
    return clahe.apply(gray)


# =========================
# Perspective transform
# =========================
def get_matrices(w, h):

    src = np.float32([
        [w * 0.45, h * 0.60],
        [w * 0.55, h * 0.60],
        [w * 0.95, h],
        [w * 0.05, h]
    ])

    dst = np.float32([
        [w * 0.2, 0],
        [w * 0.8, 0],
        [w * 0.8, h],
        [w * 0.2, h]
    ])

    M = cv2.getPerspectiveTransform(src, dst)
    Minv = cv2.getPerspectiveTransform(dst, src)

    return M, Minv
def region_of_interest(img):

    h, w = img.shape

    mask = np.zeros_like(img)

    polygon = np.array([[
        (int(w*0.15), h),
        (int(w*0.40), int(h*0.60)),
        (int(w*0.80), int(h*0.60)),
        (int(w*0.85), h)
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(img, mask)

def warp(img, M, w, h):
    return cv2.warpPerspective(img, M, (w, h))


# =========================
# CLEAN lane signal extraction (IMPORTANT FIX)
# =========================
def lane_binary(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = enhance(gray)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Sobel X gradient (key fix)
    sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    sobelx = np.absolute(sobelx)

    if np.max(sobelx) > 0:
        sobelx = np.uint8(255 * sobelx / np.max(sobelx))

    _, binary = cv2.threshold(sobelx, 40, 255, cv2.THRESH_BINARY)

    return binary


# =========================
# Sliding window lane search
# =========================
def find_lane_pixels(binary):

    h, w = binary.shape

    histogram = np.sum(binary[h//2:, :], axis=0)

    mid = w // 2

    left_peak = np.argmax(histogram[:mid])

    left_start = max(0, left_peak - 20)
    left_end = min(mid, left_peak + 20)

    weights = histogram[left_start:left_end]
    positions = np.arange(left_start, left_end)

    left_base = int(
        np.sum(weights * positions)
        /
        max(np.sum(weights), 1)
    )
    right_peak = np.argmax(histogram[mid:]) + mid

    right_start = max(mid, right_peak - 20)
    right_end = min(w, right_peak + 20)

    weights = histogram[right_start:right_end]
    positions = np.arange(right_start, right_end)

    right_base = int(
        np.sum(weights * positions)
        /
        max(np.sum(weights), 1)
    )

    nonzero = binary.nonzero()
    ny = np.array(nonzero[0])
    nx = np.array(nonzero[1])

    nwindows = 9
    margin = 90
    minpix = 25

    window_h = h // nwindows

    left_current = left_base
    right_current = right_base

    left_inds = []
    right_inds = []

    for i in range(nwindows):

        y_low = h - (i + 1) * window_h
        y_high = h - i * window_h

        lx_low = left_current - margin
        lx_high = left_current + margin

        rx_low = right_current - margin
        rx_high = right_current + margin

        good_left = ((ny >= y_low) & (ny < y_high) &
                     (nx >= lx_low) & (nx < lx_high)).nonzero()[0]

        good_right = ((ny >= y_low) & (ny < y_high) &
                      (nx >= rx_low) & (nx < rx_high)).nonzero()[0]

        left_inds.append(good_left)
        right_inds.append(good_right)

        if len(good_left) > minpix:
            left_current = int(np.mean(nx[good_left]))

        if len(good_right) > minpix:
            right_current = int(np.mean(nx[good_right]))

    left_inds = np.concatenate(left_inds, axis=0) if len(left_inds) > 0 else np.array([], dtype=np.int64)
    right_inds = np.concatenate(right_inds, axis=0) if len(right_inds) > 0 else np.array([], dtype=np.int64)

    # remove duplicates (VERY important)
    left_inds = np.unique(left_inds)
    right_inds = np.unique(right_inds)

    leftx = nx[left_inds] if len(left_inds) > 0 else np.array([])
    lefty = ny[left_inds] if len(left_inds) > 0 else np.array([])

    rightx = nx[right_inds] if len(right_inds) > 0 else np.array([])
    righty = ny[right_inds] if len(right_inds) > 0 else np.array([])

    return leftx, lefty, rightx, righty


def search_around_poly(binary, left_fit, right_fit):

    margin = 120

    nonzero = binary.nonzero()
    ny = np.array(nonzero[0])
    nx = np.array(nonzero[1])

    left_lane_inds = (
        (nx >
         (left_fit[0]*ny**2 +
          left_fit[1]*ny +
          left_fit[2] - margin))
        &
        (nx <
         (left_fit[0]*ny**2 +
          left_fit[1]*ny +
          left_fit[2] + margin))
    )

    right_lane_inds = (
        (nx >
         (right_fit[0]*ny**2 +
          right_fit[1]*ny +
          right_fit[2] - margin))
        &
        (nx <
         (right_fit[0]*ny**2 +
          right_fit[1]*ny +
          right_fit[2] + margin))
    )

    leftx = nx[left_lane_inds]
    lefty = ny[left_lane_inds]

    rightx = nx[right_lane_inds]
    righty = ny[right_lane_inds]

    return leftx, lefty, rightx, righty


# =========================
# Polynomial fitting with stability
# =========================
def fit_poly(lx, ly, rx, ry):

    global left_fit, right_fit

    left_confidence = len(lx)
    right_confidence = len(rx)

    if left_confidence > 200:
        new_left = np.polyfit(ly, lx, 2)
        if left_fit is not None:

            old_bottom = (
                left_fit[0]*480*480 +
                left_fit[1]*480 +
                left_fit[2]
            )

            new_bottom = (
            new_left[0]*480*480 +
            new_left[1]*480 +
            new_left[2]
            )

            if abs(new_bottom - old_bottom) > 80:
                new_left = left_fit
        left_fit = new_left if left_fit is None else 0.75 * left_fit + 0.25 * new_left

    if right_confidence > 200:
        new_right = np.polyfit(ry, rx, 2)
        if right_fit is not None:

            old_bottom = (
                right_fit[0]*480*480 +
                right_fit[1]*480 +
                right_fit[2]
            )

            new_bottom = (
            new_right[0]*480*480 +
            new_right[1]*480 +
            new_right[2]
            )

            if abs(new_bottom - old_bottom) > 80:
                new_right = right_fit
        right_fit = new_right if right_fit is None else 0.75 * right_fit + 0.25 * new_right

    return left_fit, right_fit


# =========================
# Draw lanes
# =========================
def draw_lane(img, left_fit, right_fit,lx=None, ly=None,rx=None, ry=None):

    h = img.shape[0]
    ploty = np.linspace(0, h - 1, h)

    overlay = np.zeros_like(img)

    # Draw detected lane pixels

    if lx is not None:
        for x, y in zip(lx, ly):
            cv2.circle(
                overlay,
                (int(x), int(y)),
                1,
                (0, 255, 0),
                -1
            )

    if rx is not None:
        for x, y in zip(rx, ry):
            cv2.circle(
                overlay,
                (int(x), int(y)),
                1,
                (0, 255, 255),
                -1
            )

    if left_fit is not None:
        lx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
        pts = np.array([np.transpose(np.vstack([lx, ploty]))], dtype=np.int32)
        cv2.polylines(overlay, pts, False, (255, 0, 0), 6)

    if right_fit is not None:
        rx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]
        pts = np.array([np.transpose(np.vstack([rx, ploty]))], dtype=np.int32)
        cv2.polylines(overlay, pts, False, (0, 0, 255), 6)

    return overlay

def compute_confidence(lx, ly, rx, ry):

    if len(lx) < 50 or len(rx) < 50:
        return 0

    lane_width = np.mean(rx) - np.mean(lx)

    # sanity check: lane width must be realistic
    if lane_width < 80 or lane_width > 800:
        return 0

    # spread check (lane should not be chaotic)
    left_spread = np.std(lx)
    right_spread = np.std(rx)

    if left_spread > 80 or right_spread > 80:
        return 0

    return len(lx) + len(rx)
#==========================
# STEERING
#==========================
def compute_steering(offset):
    return 0

# =========================
# MAIN
# =========================
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Camera error")
    exit()

while True:

    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # -------------------------
    # Lane signal extraction
    # -------------------------
    binary = lane_binary(frame)
    binary = region_of_interest(binary)

    # -------------------------
    # Perspective transform
    # -------------------------
    M, Minv = get_matrices(w, h)

    warped = warp(binary, M, w, h)

    # -------------------------
    # Lane detection
    # -------------------------
    # =========================
    # MODE DECISION SYSTEM
    # =========================

    CONF_THRESHOLD = 1500
    FAIL_LIMIT = 3

    if mode == "RESET":
        lx, ly, rx, ry = find_lane_pixels(warped)

    elif mode == "TRACK":
        lx, ly, rx, ry = search_around_poly(
            warped,
            left_fit,
            right_fit
        )

    else:  # RECOVER
        lx, ly, rx, ry = find_lane_pixels(warped)

    left_fit, right_fit = fit_poly(lx, ly, rx, ry)

    confidence = compute_confidence(lx, ly, rx, ry)

    # =========================
    # STATE MACHINE UPDATE
    # =========================

    if confidence > 2500:
        mode = "TRACK"
        fail_count = 0

    elif confidence > 800:
        mode = "RECOVER"
        fail_count = 0

    else:
        fail_count += 1

        if fail_count > 2:
            mode = "RESET"
            left_fit = None
            right_fit = None
            fail_count = 0
    
    

    lane_overlay = draw_lane(
        cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR),
        left_fit,
        right_fit,
        lx, ly,
        rx, ry
    )

    # -------------------------
    # Warp back
    # -------------------------
    lane_back = warp(lane_overlay, Minv, w, h)

    lane_back = cv2.resize(lane_back, (w, h))

    if len(lane_back.shape) == 2:
        lane_back = cv2.cvtColor(lane_back, cv2.COLOR_GRAY2BGR)

    # -------------------------
    # Final output
    # -------------------------
    output = cv2.addWeighted(frame, 1.0, lane_back, 0.6, 0)

    # -------------------------
    # Lane center (for control later)
    # -------------------------
    if left_fit is not None and right_fit is not None:

        y = h

        left_bottom_x = (
            left_fit[0] * y * y +
            left_fit[1] * y +
            left_fit[2]
        )

        right_bottom_x = (
            right_fit[0] * y * y +
            right_fit[1] * y +
            right_fit[2]
        )

        lane_center = (left_bottom_x + right_bottom_x) / 2
        frame_center = w / 2

        offset = lane_center - frame_center

        cv2.putText(
            output,
            f"Offset: {int(offset)} px",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

    # -------------------------
    # Debug views
    # -------------------------
    cv2.putText(
        output,
        f"L:{len(lx)} R:{len(rx)}",
        (30,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )
    cv2.imshow("Lane Detection", output)
    cv2.imshow("Warped View", warped)
    cv2.imshow("Lane Overlay", lane_overlay)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
