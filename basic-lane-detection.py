import cv2
import numpy as np

# -----------------------------
# Memory for smoothing
# -----------------------------
left_fit = None
right_fit = None


# -----------------------------
# Contrast enhancement
# -----------------------------
def enhance_contrast(gray):
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    return clahe.apply(gray)


# -----------------------------
# ROI: bottom road area
# -----------------------------
def region_of_interest(img):
    height, width = img.shape[:2]

    mask = np.zeros_like(img)

    polygon = np.array([[
        (0, height),
        (width, height),
        (int(width * 0.6), int(height * 0.55)),
        (int(width * 0.4), int(height * 0.55))
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(img, mask)


# -----------------------------
# Weighted average of lines
# -----------------------------
def weighted_avg(lines):
    if len(lines) == 0:
        return None

    slopes = np.array([l[0] for l in lines])
    intercepts = np.array([l[1] for l in lines])
    weights = np.array([l[2] for l in lines])

    slope = np.average(slopes, weights=weights)
    intercept = np.average(intercepts, weights=weights)

    return np.array([slope, intercept])


# -----------------------------
# Temporal smoothing
# -----------------------------
def smooth(old, new):
    if new is None:
        return old

    if old is None:
        return new

    return 0.8 * old + 0.2 * new


# -----------------------------
# Process detected lines
# -----------------------------
def process_lines(lines):
    global left_fit, right_fit

    left_lines = []
    right_lines = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]

            if x1 == x2:
                continue

            slope = (y2 - y1) / (x2 - x1)

            # Reject near-horizontal lines
            if abs(slope) < 0.5:
                continue

            intercept = y1 - slope * x1

            length = np.sqrt(
                (x2 - x1) ** 2 +
                (y2 - y1) ** 2
            )

            if slope < 0:
                left_lines.append(
                    (slope, intercept, length)
                )
            else:
                right_lines.append(
                    (slope, intercept, length)
                )

    left_avg = weighted_avg(left_lines)
    right_avg = weighted_avg(right_lines)

    left_fit = smooth(left_fit, left_avg)
    right_fit = smooth(right_fit, right_avg)

    return left_fit, right_fit


# -----------------------------
# Convert slope/intercept to line
# -----------------------------
def make_line(line_params, height):
    if line_params is None:
        return None

    slope, intercept = line_params

    if abs(slope) < 1e-6:
        return None

    y1 = height
    y2 = int(height * 0.60)

    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)

    return (x1, y1, x2, y2)


# -----------------------------
# Camera setup
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    height, width = frame.shape[:2]

    # -------------------------
    # Preprocessing
    # -------------------------
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    enhanced = enhance_contrast(gray)

    blur = cv2.GaussianBlur(
        enhanced,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blur,
        60,
        160
    )

    # -------------------------
    # ROI
    # -------------------------
    cropped = region_of_interest(edges)

    # -------------------------
    # Hough Transform
    # -------------------------
    lines = cv2.HoughLinesP(
        cropped,
        rho=1,
        theta=np.pi / 180,
        threshold=40,
        minLineLength=40,
        maxLineGap=20
    )

    # -------------------------
    # Lane fitting
    # -------------------------
    left_line, right_line = process_lines(lines)

    left_draw = make_line(
        left_line,
        height
    )

    right_draw = make_line(
        right_line,
        height
    )

    # -------------------------
    # Draw lanes
    # -------------------------
    line_img = np.zeros_like(frame)

    if left_draw is not None:
        cv2.line(
            line_img,
            (left_draw[0], left_draw[1]),
            (left_draw[2], left_draw[3]),
            (0, 255, 0),
            6
        )

    if right_draw is not None:
        cv2.line(
            line_img,
            (right_draw[0], right_draw[1]),
            (right_draw[2], right_draw[3]),
            (0, 255, 0),
            6
        )

    # -------------------------
    # Overlay result
    # -------------------------
    output = cv2.addWeighted(
        frame,
        0.8,
        line_img,
        1.0,
        1
    )

    # -------------------------
    # Display
    # -------------------------
    cv2.imshow(
        "Lane Detection (Stable)",
        output
    )

    cv2.imshow(
        "Edges",
        cropped
    )

    # -------------------------
    # Exit
    # -------------------------
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
