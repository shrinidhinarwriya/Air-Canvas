"""Draw in the air with one extended finger, and recognise drawn letters."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import HandTrackingModule as htm
from detection import CharacterDetector

BASE_DIR = Path(__file__).resolve().parent
WIDTH, HEIGHT = 640, 480
COLORS = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]


def button_at(center):
    x, y = center
    if x <= 60:
        for action, cy in [('clear', 90), (0, 140), (1, 190), (2, 240), (3, 290)]:
            if abs(y - cy) <= 20:
                return action
        return 'margin'
    if 520 < x < 630 and 1 < y < 65:
        return 'recognise'
    return None


def draw_controls(frame):
    cv2.circle(frame, (40, 90), 20, (255, 255, 255), -1)
    for color, y in zip(COLORS, (140, 190, 240, 290)):
        cv2.circle(frame, (40, y), 20, color, -1)
    cv2.putText(frame, 'C', (32, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.rectangle(frame, (520, 1), (630, 65), (0, 0, 0), -1)
    cv2.putText(frame, 'Recognise', (530, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 2, cv2.LINE_AA)


class Canvas:
    def __init__(self):
        self.image = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
        self.mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        self.color = 0
        self.previous = None
        self.last_button = None

    def clear(self):
        self.image.fill(255)
        self.mask.fill(0)
        self.previous = None

    def update(self, center):
        """Draw only the newest segment; return a recognition event once per visit."""
        if center is None:
            self.previous = None
            self.last_button = None
            return False
        action = button_at(center)
        if action is not None:
            self.previous = None
            changed = action != self.last_button
            self.last_button = action
            if action == 'clear' and changed:
                self.clear()
            elif isinstance(action, int):
                self.color = action
            return action == 'recognise' and changed and bool(self.mask.any())
        self.last_button = None
        start = self.previous if self.previous is not None else center
        cv2.line(self.image, start, center, COLORS[self.color], 20)
        cv2.line(self.mask, start, center, 255, 20)
        self.previous = center
        return False

    def overlay(self, frame):
        cv2.copyTo(self.image, self.mask, frame)
        return frame


def main(camera=0):
    det = CharacterDetector(loadFile=BASE_DIR / 'model_hand.h5')
    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open webcam (index {camera}). Check camera permissions or try --camera 1.')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        canvas = Canvas()
        with htm.handDetector(detectionCon=0.75, maxHands=1) as detector:
            cv2.namedWindow('Paint', cv2.WINDOW_AUTOSIZE)
            cv2.namedWindow('Tracking', cv2.WINDOW_AUTOSIZE)
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    raise RuntimeError('Could not read a webcam frame. Check camera availability.')
                frame = cv2.resize(cv2.flip(frame, 1), (WIDTH, HEIGHT))
                detector.findHands(frame)
                lmList = detector.findPosition(frame, draw=False)
                fingers = htm.finger_states(lmList, detector.handedness())
                center = None
                if sum(fingers) == 1:
                    _, x, y = lmList[htm.TIP_IDS[fingers.index(1)]]
                    center = (x, y)
                if canvas.update(center):
                    print('Prediction:', det.predict(canvas.image, ink_mask=canvas.mask))
                canvas.overlay(frame)
                draw_controls(frame)
                if center is not None:
                    cv2.circle(frame, center, 20, (0, 255, 255), 2)
                cv2.imshow('Tracking', frame)
                cv2.imshow('Paint', canvas.image)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                if cv2.getWindowProperty('Tracking', cv2.WND_PROP_VISIBLE) < 1 or cv2.getWindowProperty('Paint', cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0, help='Webcam index (default: 0)')
    args = parser.parse_args()
    main(args.camera)
