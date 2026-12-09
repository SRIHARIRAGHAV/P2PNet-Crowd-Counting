import cv2


for index in range(5):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    try:
        if cap.isOpened():
            ret, _frame = cap.read()
            if ret:
                print(f"Camera detected at index: {index}")
            else:
                print(f"Camera {index} opened but no frame received")
    finally:
        cap.release()
