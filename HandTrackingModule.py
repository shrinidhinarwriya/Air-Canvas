"""MediaPipe hand detection and finger-state helpers."""
import time
import cv2
import mediapipe as mp

TIP_IDS = (4, 8, 12, 16, 20)


def finger_states(landmarks, handedness='Right'):
    """Finger extension heuristic for an upright hand in a mirrored image."""
    if len(landmarks) < 21:
        return []
    thumb_x, joint_x = landmarks[4][1], landmarks[3][1]
    thumb = thumb_x > joint_x if handedness == 'Left' else thumb_x < joint_x
    return [int(thumb)] + [int(landmarks[i][2] < landmarks[i - 2][2]) for i in TIP_IDS[1:]]


class handDetector:
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        if not hasattr(mp, 'solutions'):
            raise RuntimeError('Legacy MediaPipe Hands is unavailable. Install the pinned requirements in a clean virtual environment.')
        self.mpHands = mp.solutions.hands
        self.mpDraw = mp.solutions.drawing_utils
        self.hands = self.mpHands.Hands(
            static_image_mode=mode, max_num_hands=maxHands,
            min_detection_confidence=detectionCon,
            min_tracking_confidence=trackCon,
        )
        self.results = None

    def findHands(self, img, draw=True):
        if img is None or img.size == 0:
            raise ValueError('Cannot detect hands in an empty frame.')
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        imgRGB.flags.writeable = False
        self.results = self.hands.process(imgRGB)
        if draw and self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img

    def findPosition(self, img, handNo=0, draw=True):
        hands = self.results.multi_hand_landmarks if self.results is not None else None
        if not hands or not 0 <= handNo < len(hands):
            return []
        h, w = img.shape[:2]
        lmList = []
        for idx, lm in enumerate(hands[handNo].landmark):
            cx = max(0, min(w - 1, int(lm.x * w)))
            cy = max(0, min(h - 1, int(lm.y * h)))
            lmList.append([idx, cx, cy])
            if draw:
                cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)
        return lmList

    def handedness(self, handNo=0):
        labels = self.results.multi_handedness if self.results is not None else None
        if labels and 0 <= handNo < len(labels):
            return labels[handNo].classification[0].label
        return 'Right'

    def close(self):
        self.hands.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open webcam (camera index 0).')
        previous = time.perf_counter()
        with handDetector() as detector:
            while True:
                success, img = cap.read()
                if not success or img is None:
                    raise RuntimeError('Webcam frame could not be read.')
                img = cv2.flip(img, 1)
                detector.findHands(img)
                landmarks = detector.findPosition(img)
                if landmarks:
                    print(landmarks[4])
                now = time.perf_counter()
                fps = 1 / max(now - previous, 1e-9)
                previous = now
                cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)
                cv2.imshow('Image', img)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
