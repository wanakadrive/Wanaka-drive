import cv2
import numpy as np

cap = cv2.VideoCapture(1)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Blur
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edges
    edges = cv2.Canny(blur, 50, 150)

    # Blank image same size as frame
    line_image = np.zeros_like(frame)
    output = cv2.addWeighted(frame, 0.8, line_image, 1, 1)
    cv2.imshow("Lane Detection", output)

    # Hough Line Transform
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=50,
        minLineLength=50,
        maxLineGap=10
    )

    # Draw only the detected lines
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]

            cv2.line(
                line_image,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                1
            )

    cv2.imshow("Detected Lines", line_image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
