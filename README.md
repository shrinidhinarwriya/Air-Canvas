# Air Canvas

Draw with one extended finger using a webcam, change marker colour, clear the canvas and recognise A–Z letters with the supplied TensorFlow/Keras CNN.

## Windows setup (Python 3.12, 64-bit)

Extract this ZIP into a new folder. **Do not reuse the existing global package environment.** TensorFlow 2.21 requires Protobuf 6+, whereas legacy MediaPipe 0.10.21 requires Protobuf 4.x. The pinned versions use the compatible older TensorFlow 2.18.1 stack and just one OpenCV distribution. Your global Python packages are not changed.

1. Double-click `setup_windows.bat` to create `.venv`, install dependencies, check for conflicts, and run a webcam-free smoke test.
2. Double-click `run_aircanvas.bat` to launch. It uses the new virtual environment explicitly.

Alternatively, open PowerShell in this folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe self_test.py
.\.venv\Scripts\python.exe aircanvas.py
```

No PowerShell execution-policy changes or environment activation are required. Make sure `python --version` reports Python 3.12 and use a fresh `.venv` if you already have one with conflicting packages. In VS Code select `.venv\Scripts\python.exe` as your interpreter. The setup downloads Python libraries from PyPI; an internet connection is required. On Windows TensorFlow may require the Microsoft Visual C++ x64 redistributable.

## Usage

- Hold one finger extended and move its tip to draw. Close or extend more fingers to lift the pen. Keep your hand upright and facing the camera; the finger-state heuristic is orientation dependent.
- Point at the left-hand colour buttons to change ink (black, blue, green, red). The white C button clears the canvas.
- Point at Recognise to predict the current drawing. Move away and return for another prediction. Draw a single uppercase letter. All four ink colours are converted to monochrome for CNN recognition, while the displayed drawing retains its original colours.
- Press Q or Esc to exit. If needed, choose another camera with `run_aircanvas.bat --camera 1`.
- For standalone demos, run `.\.venv\Scripts\python.exe FingerCounter.py` or `.\.venv\Scripts\python.exe HandTrackingModule.py`.

## Models and optional training

`model_hand.h5` and `model_hand_old.h5` are unchanged original trained models. The app loads the former from its own directory. The CNN architecture and original pixel preprocessing are preserved. No dataset is required for recognition. Training needs the separate `A_Z Handwritten Data.csv` (not supplied). `CharacterDetector(train=True).train()` trains and saves a new `model_hand_trained.keras` without overwriting the original models.

## Maintenance notes

The legacy MediaPipe Hands API is deliberately retained and pinned to avoid breaking the original implementation; this is a compatibility restoration, not a migration to MediaPipe Tasks. Do not blindly upgrade packages. The included smoke test checks imports, blank-frame hand tracking, canvas actions, and both models without opening a webcam. Actual camera operation and recognition accuracy must be checked on your machine.

## Team Members

- Suraj Shukla (206301046)
- Somnath Tiwari (206301016)
- Shrinidhi Narwriya (206301047)
- Rupesh Pratap Singh (206330074)
