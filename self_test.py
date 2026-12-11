"""Headless smoke test for the installed environment; no webcam required."""
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from google.protobuf import __version__ as protobuf_version
from detection import CharacterDetector, BASE_DIR
from aircanvas import Canvas, HEIGHT, WIDTH
from HandTrackingModule import handDetector, finger_states


def main():
    print('TensorFlow:', tf.__version__, '| MediaPipe:', mp.__version__, '| Protobuf:', protobuf_version, '| OpenCV:', cv2.__version__)
    blank = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    with handDetector(maxHands=1) as detector:
        assert detector.findPosition(blank) == []
        detector.findHands(blank.copy(), draw=False)
        assert detector.findPosition(blank, draw=False) == []
    assert finger_states([]) == []
    canvas = Canvas()
    assert not canvas.update((200, 200))
    canvas.update((220, 240))
    assert canvas.mask.any()
    assert canvas.update((550, 30))
    assert not canvas.update((550, 30))
    canvas.update(None)
    assert canvas.update((550, 30))
    frame = blank.copy()
    canvas.overlay(frame)
    assert np.array_equal(frame, canvas.image)
    for name in ('model_hand.h5', 'model_hand_old.h5'):
        det = CharacterDetector(loadFile=BASE_DIR / name)
        letter = det.predict(canvas.image, show=False, ink_mask=canvas.mask)
        assert letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        print(f'{name}: inference passed ({letter}; synthetic input, not an accuracy test)')
    canvas.update((40, 90))
    assert not canvas.mask.any() and np.all(canvas.image == 255)
    print('All smoke tests passed. Webcam and recognition accuracy still require manual testing.')


if __name__ == '__main__':
    main()
