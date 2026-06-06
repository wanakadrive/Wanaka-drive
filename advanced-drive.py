import cv2
import numpy as np

left_fit = None
right_fit = None


def lane_color_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # More forgiving white detection
    white_lower = np.array([0, 0, 120])
    white_upper = np.array([180, 80, 255])

    white_mask = cv2.inRange(hsv, white_lower, white_upper)

    # Yellow detection
    yellow_lower = np.array([15, 60, 60])
    yellow_upper = np.array([40, 255, 255])

    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)

    mask = cv2.bitwise_or(white_mask, yellow_mask)

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    return mask


def region_of_interest(img):
    height, width = img.shape[:2]

    mask = np.zeros_like(img)

    # Wider ROI
    polygon = np.array([[
        (0, height),
        (width, height),
        (width, int(height * 0.4)),
        (0, int(height * 0.4))
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(img, mask)


def weighted_avg(lines):
    if len(lines) == 0:
        return None

    slopes = np.array([x[0] for x in lines])
    intercepts = np.array([x[1] for x in lines])
    weights = np.array([x[2] for x in lines])

    slope = np.average(slopes, weights=weights)
    intercept = np.average(intercepts, weights=weights)

    return np.array([slope, intercept])


def smooth(old, new):
    if new is None:
        return old

    if old is None:
        return new

    return 0.8 * old + 0.2 * new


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

            if abs(slope) < 0.4:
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


def make_line(params, height):
    if params is None:
        return None

    slope, intercept = params

    if abs(slope) < 1e-6:
        return None

    y1 = height
    y2 = int(height * 0.60)

    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)

    return (x1, y1, x2, y2)


cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Press Q to quit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    height, width = frame.shape[:2]

    # Lane mask
    lane_mask = lane_color_mask(frame)

    # Blur
    blur = cv2.GaussianBlur(
        lane_mask,
        (5, 5),
        0
    )

    # Edges
    edges = cv2.Canny(
        blur,
        50,
        150
    )

    # ROI
    cropped = region_of_interest(edges)

    # Hough
    lines = cv2.HoughLinesP(
        cropped,
        1,
        np.pi / 180,
        threshold=30,
        minLineLength=30,
        maxLineGap=30
    )

    left_line, right_line = process_lines(lines)

    left_draw = make_line(left_line, height)
    right_draw = make_line(right_line, height)

    overlay = np.zeros_like(frame)

    # Fill lane
    if left_draw is not None and right_draw is not None:

        polygon = np.array([[
            (left_draw[0], left_draw[1]),
            (left_draw[2], left_draw[3]),
            (right_draw[2], right_draw[3]),
            (right_draw[0], right_draw[1])
        ]], dtype=np.int32)

        cv2.fillPoly(
            overlay,
            polygon,
            (0, 255, 0)
        )

    # Draw left lane
    if left_draw is not None:
        cv2.line(
            overlay,
            (left_draw[0], left_draw[1]),
            (left_draw[2], left_draw[3]),
            (255, 0, 0),
            6
        )

    # Draw right lane
    if right_draw is not None:
        cv2.line(
            overlay,
            (right_draw[0], right_draw[1]),
            (right_draw[2], right_draw[3]),
            (0, 0, 255),
            6
        )

    output = cv2.addWeighted(
        frame,
        1.0,
        overlay,
        0.35,
        0
    )

    # Show windows
    cv2.imshow("Raw Camera", frame)

    # Enlarged mask for easier viewing
    big_mask = cv2.resize(
        lane_mask,
        None,
        fx=2,
        fy=2
    )

    cv2.imshow("Mask", big_mask)
    cv2.imshow("Lane Detection", output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
