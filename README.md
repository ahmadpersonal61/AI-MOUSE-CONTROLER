# AI Virtual Mouse: Real-Time Hand Landmark Computer Vision Interface

This repository contains a professional, high-performance, real-time AI Virtual Mouse application. Using a standard laptop webcam or USB PC camera, the system detects hand landmarks and translates them into system-level mouse movements and click actions.

Designed with advanced mathematical smoothing and customizable boundaries, this utility offers a stable, fluid human-computer interaction (HCI) experience that operates as a real system driver substitute rather than a simple demonstration.

---

## Features

1. **Precision Coordinate Mapping**: Converts the 2D bounding space of webcam coordinates into absolute desktop screen dimensions, using an active zone bounding box (Frame Reduction) to make screen edges easily reachable.
2. **Jitter Mitigation**: Implements exponential moving average smoothing:
   $$x_{\text{smoothed}} = x_{\text{prev}} + \frac{x_{\text{target}} - x_{\text{prev}}}{\text{smoothing\_factor}}$$
   which filters high-frequency finger tremors while retaining low-latency movement.
3. **Advanced Click Cooldowns**: Restricts immediate click triggers to prevent accidental double clicks and bounce clicks.
4. **State Machine Controls**: Smoothly translates finger coordinates and finger-up binary classifications into specific gestures.
5. **Interactive HUD Overlay**: Displays a sleek, semi-transparent top status bar showing real-time FPS, detected action states, and quick escape instructions.

---

## Directory Structure

```text
AI-Virtual-Mouse/
│
├── main.py                 # Core executable, manages camera feed, HUD, loop orchestration
├── hand_detector.py        # Wrapper class for MediaPipe hand tracking & landmark distance calculation
├── gesture_controller.py   # State machine mapping positions & distances to mouse operations
├── requirements.txt        # Specified python library requirements
└── README.md               # Detailed system setup and documentation
```

---

## Gestures Reference

| Action | Hand Gesture | Internal Metric Details |
| :--- | :--- | :--- |
| **Move Cursor** | Raise Index Finger only (all other fingers down). | `index == 1` and all others `0`. Index tip landmark (8) tracks cursor. |
| **Left Click / Drag** | Pinch index finger tip and thumb tip together. | Distance between 4 & 8 $< 28$ pixels. Sustained pinch triggers `mouseDown`, release triggers `mouseUp`. |
| **Right Click** | Pinch middle finger tip and thumb tip together. | Distance between 4 & 12 $< 28$ pixels. Action protected by `click_cooldown`. |
| **Double Click** | Touch index finger tip and middle finger tip together. | Distance between 8 & 12 $< 30$ pixels. Action protected by `click_cooldown`. |
| **Scroll Up/Down** | Raise Index and Middle fingers together and move hand vertically. | Both `index == 1` and `middle == 1` with separation $> 30$ px. Vertically tracks index tip Y displacement. |

---

## Installation & Setup

### Prerequisites

Ensure you have Python 3.8 to Python 3.11 installed. MediaPipe may have compatibility constraints with newer python versions (e.g. 3.12+), so 3.8-3.11 is recommended.

### Step 1: Clone or copy the folder
Ensure you have the files organized as shown in the directory structure.

### Step 2: Install dependencies
Open your command terminal (Command Prompt / PowerShell / Bash), navigate to the directory, and execute:

```bash
pip install -r requirements.txt
```

This will automatically install:
* **OpenCV** (`opencv-python`): Used to capture webcam frames, apply transformations, and render UI.
* **MediaPipe** (`mediapipe`): Google's machine learning framework used for high-fidelity hand skeleton and landmark tracking.
* **PyAutoGUI** (`pyautogui`): Cross-platform GUI automation package used to emulate mouse motion, clicking, dragging, and scrolling.
* **NumPy** (`numpy`): Used for linear coordinate interpolation.

---

## How to Run

Launch the application by running:

```bash
python main.py
```

### Safety Abort Mechanisms
1. **PyAutoGUI Fail-Safe**: If the cursor becomes unresponsive or acts erratically, physically move your mouse cursor to the absolute top-left, top-right, bottom-left, or bottom-right corner of your screen. This triggers a `pyautogui.FailSafeException` and safely terminates execution.
2. **Quit Key**: Pressing `q` or `Q` in the active webcam preview window releases resources and closes the process.

---

## Customizing Sensitivity and Thresholds

You can tune the system's sensitivity, responsiveness, and trigger thresholds in [gesture_controller.py](file:///c:/Users/BEST%20BUY%20COMPUTERS/Pictures/Camera%20Roll/AI-Virtual-Mouse/gesture_controller.py) inside its constructor (`__init__`):

1. **Jitter vs Latency (`smooth_factor`)**:
   * *Location*: `self.smooth_factor = 5.0`
   * *Tuning*: Increase it (e.g., `8.0`) for smoother, slower movement. Decrease it (e.g., `2.0` or `3.0`) for faster response with minor jitter.
2. **Active Zone (`frame_reduction_x`, `frame_reduction_y`)**:
   * *Location*: `self.frame_reduction_x = 100`, `self.frame_reduction_y = 80`
   * *Tuning*: Increase these bounds to make the mouse move faster across the screen with less physical hand movement (increases speed, but reduces precision).
3. **Pinch Threshold (`pinch_threshold`)**:
   * *Location*: `self.pinch_threshold = 28`
   * *Tuning*: Increase if clicks are hard to trigger. Decrease if you trigger accidental clicks when your fingers are close but not touching.
4. **Scroll Sensitivity (`scroll_threshold`, `scroll_speed`)**:
   * *Location*: `self.scroll_threshold = 12`, `self.scroll_speed = 35`
   * *Tuning*: Decrease `scroll_threshold` to make scrolling trigger with smaller hand movements. Increase `scroll_speed` to scroll more lines per movement step.
