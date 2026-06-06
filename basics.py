import cv2

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    h, w = frame.shape[:2]

    center_x = w // 2
    center_y = h // 2

    cv2.line(frame,
             (w - 40, 0),
             (w + 40, 0),
             (255, 255, 255),
             5)

    cv2.line(frame,
             (w - 40, h),
             (w + 40, h),
             (255, 255, 255),
             5)

    cv2.line(frame,
             (h - 40, w),
             (h + 40, w),
             (255, 255, 255),
             5)
    
    cv2.line(frame,
             (center_x - 20, center_y),
             (center_x + 20, center_y),
             (255, 255, 255),
             2)

    cv2.line(frame,
             (center_x, center_y - 20),
             (center_x, center_y + 20),
             (255, 255, 255),
             2)

    cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
