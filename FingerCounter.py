"""Standalone webcam finger-counting demo."""
import time
import cv2
import HandTrackingModule as htm


def main():
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open webcam (camera index 0).')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        previous = time.perf_counter()
        with htm.handDetector(detectionCon=0.75, maxHands=1) as detector:
            while True:
                success, img = cap.read()
                if not success or img is None:
                    raise RuntimeError('Webcam frame could not be read.')
                img = cv2.flip(img, 1)
                detector.findHands(img)
                lmList = detector.findPosition(img, draw=False)
                fingers = htm.finger_states(lmList, detector.handedness())
                if fingers:
                    cv2.putText(img, f'Fingers: {sum(fingers)}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                    print('Coordinates of Index Finger:', lmList[8])
                now = time.perf_counter()
                fps = 1 / max(now - previous, 1e-9)
                previous = now
                cv2.putText(img, f'FPS: {int(fps)}', (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                cv2.imshow('Image', img)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
