"""
AI Virtual Mouse - Hand Detector Module (Modern Tasks API)
-----------------------------------------------------------
Author: Antigravity AI Assistant
Role: Senior Machine Learning & Computer Vision Engineer

This module encapsulates all computer vision and hand tracking logic using MediaPipe's modern Tasks API.
Since legacy 'solutions' is deprecated and omitted from modern python wheels (e.g. on Python 3.14),
we use HandLandmarker and manually render the skeleton overlays using OpenCV.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import os
import urllib.request

# Joint connections for drawing hand skeletons manually
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


class HandDetector:
    """
    Tracks hand landmarks using MediaPipe HandLandmarker Tasks API and draws custom overlays.
    """
    def __init__(self, mode=False, max_hands=1, detection_con=0.7, track_con=0.7):
        """
        Initializes the model, downloading the binary asset if it is not present.
        """
        model_path = "hand_landmarker.task"
        
        # Download the pretrained MediaPipe Hand Landmarker model if missing
        if not os.path.exists(model_path):
            print("[INFO] Model 'hand_landmarker.task' not found. Downloading (approx. 5.6 MB)...")
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            try:
                # Use urllib to pull the model binary
                urllib.request.urlretrieve(url, model_path)
                print("[INFO] Model downloaded successfully.")
            except Exception as e:
                print(f"[ERROR] Failed to download model asset from storage: {e}")
                raise e
        
        # Configure the modern HandLandmarker pipeline options
        base_options = python.BaseOptions(model_asset_path=model_path)
        self.options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_con,
            min_hand_presence_confidence=track_con,
            min_tracking_confidence=track_con
        )
        
        # Create the detector instance
        self.landmarker = vision.HandLandmarker.create_from_options(self.options)
        self.tip_ids = [4, 8, 12, 16, 20]
        self.results = None

    def find_hands(self, img, draw=True):
        """
        Feeds BGR frames into the HandLandmarker and draws custom skeleton overlays.
        """
        # Convert BGR frame to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Wrap the frame into a MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        
        # Detect hand landmarks synchronously
        self.results = self.landmarker.detect(mp_image)
        
        # Draw connections manually
        if draw and self.results and self.results.hand_landmarks:
            for hand_lms in self.results.hand_landmarks:
                h, w, c = img.shape
                lm_pts = []
                for lm in hand_lms:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lm_pts.append((cx, cy))
                
                # Draw skeleton links
                for connection in HAND_CONNECTIONS:
                    p1, p2 = connection
                    if p1 < len(lm_pts) and p2 < len(lm_pts):
                        cv2.line(img, lm_pts[p1], lm_pts[p2], (255, 0, 0), 2)
                
                # Draw landmark joints
                for pt in lm_pts:
                    cv2.circle(img, pt, 4, (0, 255, 0), cv2.FILLED)
                    
        return img

    def find_position(self, img, hand_no=0, draw=True):
        """
        Extracts pixel coordinates of landmarks.
        """
        lm_list = []
        bbox = (0, 0, 0, 0)
        
        if self.results and self.results.hand_landmarks:
            if len(self.results.hand_landmarks) > hand_no:
                hand_lms = self.results.hand_landmarks[hand_no]
                h, w, c = img.shape
                x_list = []
                y_list = []
                
                for id, lm in enumerate(hand_lms):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lm_list.append([id, cx, cy])
                    x_list.append(cx)
                    y_list.append(cy)
                    
                xmin, xmax = min(x_list), max(x_list)
                ymin, ymax = min(y_list), max(y_list)
                bbox = (xmin, ymin, xmax, ymax)
                
                if draw:
                    cv2.rectangle(img, (xmin - 20, ymin - 20), (xmax + 20, ymax + 20), (0, 255, 255), 2)
                    
        return lm_list, bbox

    def fingers_up(self, lm_list, hand_no=0):
        """
        Decides which fingers are extended (1) or folded (0).
        """
        fingers = []
        if not lm_list or len(lm_list) < 21:
            return [0, 0, 0, 0, 0]

        # Determine hand label ("Left" or "Right")
        handedness = "Right"
        if self.results and self.results.handedness:
            try:
                handedness = self.results.handedness[hand_no][0].category_name
            except (AttributeError, IndexError):
                try:
                    handedness = self.results.handedness[hand_no][0].label
                except (AttributeError, IndexError):
                    pass
        
        # Thumb: compare horizontal coordinates relative to hand side
        # - Mirrored physical Right hand is classified as "Left"
        # - Mirrored physical Left hand is classified as "Right"
        if handedness == "Left":
            if lm_list[self.tip_ids[0]][1] > lm_list[self.tip_ids[0] - 1][1]:
                fingers.append(1)
            else:
                fingers.append(0)
        else:
            if lm_list[self.tip_ids[0]][1] < lm_list[self.tip_ids[0] - 1][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        # 4 Fingers: compare Y-coordinates of tips and joints
        for id in range(1, 5):
            tip_idx = self.tip_ids[id]
            pip_idx = tip_idx - 2
            if lm_list[tip_idx][2] < lm_list[pip_idx][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    def find_distance(self, p1, p2, lm_list, img=None, draw=True, r=8, t=2):
        """
        Calculates distance between two landmarks.
        """
        if not lm_list or len(lm_list) < max(p1, p2) + 1:
            return 0, img, [0, 0, 0, 0, 0, 0]

        x1, y1 = lm_list[p1][1], lm_list[p1][2]
        x2, y2 = lm_list[p2][1], lm_list[p2][2]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        length = math.hypot(x2 - x1, y2 - y1)

        if draw and img is not None:
            cv2.circle(img, (x1, y1), r, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), r, (0, 0, 255), cv2.FILLED)
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), t)
            cv2.circle(img, (cx, cy), r, (0, 255, 0), cv2.FILLED)

        return length, img, [x1, y1, x2, y2, cx, cy]

    def __del__(self):
        """
        Closes the landmarker session to release C++ memory handlers.
        """
        try:
            self.landmarker.close()
        except:
            pass
