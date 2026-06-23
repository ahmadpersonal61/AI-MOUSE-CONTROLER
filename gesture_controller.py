"""
AI Virtual Mouse - Gesture Controller Module
-------------------------------------------
Author: Antigravity AI Assistant
Role: Senior Machine Learning & Human-Computer Interaction Engineer

This module processes hand landmarks and translates them into system-level mouse events.
It features:
- Frame reduction mapping for full-screen coverage.
- Exponential coordinate smoothing to eliminate jitter.
- Click cooldowns to prevent accidental double actions.
- Drag and drop functionality using sustained pinches.
- Smooth scrolling by tracking vertical motion.
"""

import time
import numpy as np
import pyautogui
import cv2

# Set PyAutoGUI settings for high-performance real-time execution
pyautogui.PAUSE = 0.0  # Remove the default 0.1s delay after every PyAutoGUI call
pyautogui.FAILSAFE = True  # Enable fail-safe (move mouse to corner to abort)


class GestureController:
    """
    Translates hand landmarks into smooth mouse movements and gestures.
    """
    def __init__(self, frame_w=640, frame_h=480, smooth_factor=5.0):
        """
        Initializes the controller with frame dimensions and configuration parameters.
        """
        self.frame_w = frame_w
        self.frame_h = frame_h
        
        # Get screen width and height
        self.screen_w, self.screen_h = pyautogui.size()
        
        # Frame reduction margin (Bounding Box active area in pixels)
        # Helps reach the corners of the screen without stretching the hand out of the camera's view
        self.frame_reduction_x = 100
        self.frame_reduction_y = 80
        
        # Coordinate smoothing settings
        self.smooth_factor = smooth_factor
        self.prev_x, self.prev_y = None, None
        self.curr_x, self.curr_y = 0, 0
        
        # Gesture parameters
        self.pinch_threshold = 28          # Distance threshold (pixels) for index-thumb & middle-thumb pinch
        self.double_click_threshold = 30   # Distance threshold for index-middle touch
        
        # Scroll configurations for smooth scrolling
        self.scroll_threshold = 5          # Noise threshold for vertical movement (in pixels)
        self.scroll_sensitivity = 0.25     # Sensitivity factor (maps camera pixels to scroll ticks)
        self.scroll_step_size = 15         # Pixels scrolled per scroll tick in PyAutoGUI
        self.scroll_cooldown = 0.05        # Cooldown in seconds to prevent rapid scrolling
        self.scroll_accumulator = 0.0      # Accumulator for smooth scrolling fractional steps
        self.last_scroll_time = 0          # Time of the last scroll execution
        
        # Time management for click cooldown
        self.click_cooldown = 0.35         # Cooldown period in seconds
        self.last_click_time = 0
        
        # State trackers
        self.drag_active = False
        self.scroll_prev_y = None

    def map_coordinates(self, index_x, index_y):
        """
        Maps raw webcam coordinates to screen resolution using frame reduction.
        """
        # Interpolate coordinates from the active bounding box area to the full screen
        x_mapped = np.interp(
            index_x, 
            (self.frame_reduction_x, self.frame_w - self.frame_reduction_x), 
            (0, self.screen_w)
        )
        y_mapped = np.interp(
            index_y, 
            (self.frame_reduction_y, self.frame_h - self.frame_reduction_y), 
            (0, self.screen_h)
        )
        return x_mapped, y_mapped

    def smooth_coordinates(self, target_x, target_y):
        """
        Applies exponential smoothing to eliminate high-frequency hand jitter.
        """
        if self.prev_x is None or self.prev_y is None:
            self.prev_x, self.prev_y = target_x, target_y
            
        curr_x = self.prev_x + (target_x - self.prev_x) / self.smooth_factor
        curr_y = self.prev_y + (target_y - self.prev_y) / self.smooth_factor
        
        self.prev_x, self.prev_y = curr_x, curr_y
        return curr_x, curr_y

    def process_hand(self, lm_list, detector, img):
        """
        Interprets hand landmarks and triggers the appropriate PyAutoGUI command.
        
        Returns:
        - img: The processed frame with visualizations drawn.
        - action_text: A string description of the current action for HUD overlay.
        """
        current_time = time.time()
        
        # Draw active tracking zone on the camera feed
        cv2.rectangle(
            img, 
            (self.frame_reduction_x, self.frame_reduction_y),
            (self.frame_w - self.frame_reduction_x, self.frame_h - self.frame_reduction_y),
            (255, 0, 255), 
            2
        )
        
        # Guard clause: if no hand is detected
        if not lm_list or len(lm_list) < 21:
            if self.drag_active:
                pyautogui.mouseUp(button='left')
                self.drag_active = False
            self.scroll_prev_y = None
            self.scroll_accumulator = 0.0
            return img, "No hand in frame"

        # Determine which fingers are extended
        fingers = detector.fingers_up(lm_list)
        thumb, index, middle, ring, pinky = fingers
        
        # 8 is the index finger tip landmark
        x8, y8 = lm_list[8][1], lm_list[8][2]
        
        # Map and smooth coordinates
        x_mapped, y_mapped = self.map_coordinates(x8, y8)
        self.curr_x, self.curr_y = self.smooth_coordinates(x_mapped, y_mapped)
        
        action_text = "Idle"
        
        # ----------------------------------------------------
        # State 1: Cursor Movement & Left Click / Drag and Drop
        # ----------------------------------------------------
        # Triggered when index finger is up, middle and other fingers are down.
        if index == 1 and middle == 0 and ring == 0 and pinky == 0:
            # Measure index-thumb tip distance (Landmark 4: Thumb Tip, 8: Index Tip)
            dist_thumb_index, img, _ = detector.find_distance(4, 8, lm_list, img, draw=True)
            
            if dist_thumb_index < self.pinch_threshold:
                # Pinch detected: Dragging / Clicking state
                if not self.drag_active:
                    # Mouse down initiates drag (or registers as click upon quick release)
                    pyautogui.mouseDown(button='left')
                    self.drag_active = True
                    action_text = "Left Click / Drag Start"
                else:
                    # Dragging mouse to new position
                    try:
                        pyautogui.moveTo(self.curr_x, self.curr_y)
                    except pyautogui.FailSafeException:
                        raise  # Re-raise to let main loop handle fail-safe exit if needed
                    action_text = "Dragging Mouse"
            else:
                # Pinch released or not pinched: Normal movement
                if self.drag_active:
                    pyautogui.mouseUp(button='left')
                    self.drag_active = False
                    self.last_click_time = current_time
                    action_text = "Drop / Left Click Release"
                else:
                    try:
                        pyautogui.moveTo(self.curr_x, self.curr_y)
                    except pyautogui.FailSafeException:
                        raise
                    action_text = "Moving Cursor"

        # ----------------------------------------------------
        # State 2: Right Click
        # ----------------------------------------------------
        # Triggered when Middle finger is up and other fingers (except thumb) are down.
        elif index == 0 and middle == 1 and ring == 0 and pinky == 0:
            # Measure middle-thumb distance (Landmark 4: Thumb Tip, 12: Middle Tip)
            dist_thumb_middle, img, _ = detector.find_distance(4, 12, lm_list, img, draw=True)
            
            if dist_thumb_middle < self.pinch_threshold:
                if current_time - self.last_click_time > self.click_cooldown:
                    pyautogui.click(button='right')
                    self.last_click_time = current_time
                    action_text = "Right Click"
            else:
                action_text = "Middle Finger Mode"

        # ----------------------------------------------------
        # State 3: Double Click & Vertical Scroll
        # ----------------------------------------------------
        # Triggered when both Index and Middle fingers are up.
        elif index == 1 and middle == 1 and ring == 0 and pinky == 0:
            # Measure distance between index tip (8) and middle tip (12)
            dist_index_middle, img, _ = detector.find_distance(8, 12, lm_list, img, draw=True)
            
            if dist_index_middle < self.double_click_threshold:
                # Tips touch: double-click
                if current_time - self.last_click_time > self.click_cooldown:
                    pyautogui.doubleClick()
                    self.last_click_time = current_time
                    action_text = "Double Click"
                self.scroll_prev_y = None
                self.scroll_accumulator = 0.0
            else:
                # Fingers separated: Scroll Mode
                action_text = "Scroll Mode"
                scroll_y = y8
                
                if self.scroll_prev_y is None:
                    self.scroll_prev_y = scroll_y
                    self.scroll_accumulator = 0.0
                else:
                    diff_y = scroll_y - self.scroll_prev_y
                    # Scroll only when vertical movement crosses a small threshold to filter noise
                    if abs(diff_y) > self.scroll_threshold:
                        # Accumulate fractional scroll steps
                        # Moving up (diff_y < 0) -> scroll up (positive value in pyautogui)
                        # Moving down (diff_y > 0) -> scroll down (negative value in pyautogui)
                        self.scroll_accumulator += (-diff_y) * self.scroll_sensitivity
                        self.scroll_prev_y = scroll_y
                        
                        # Cooldown check to prevent runaway high-frequency scrolling
                        if current_time - self.last_scroll_time > self.scroll_cooldown:
                            scroll_steps = int(self.scroll_accumulator)
                            if scroll_steps != 0:
                                pyautogui.scroll(scroll_steps * self.scroll_step_size)
                                self.scroll_accumulator -= scroll_steps
                                self.last_scroll_time = current_time
                                if scroll_steps > 0:
                                    action_text = "Scroll Up"
                                else:
                                    action_text = "Scroll Down"
        
        # ----------------------------------------------------
        # State 4: Any Other Finger Configuration (Reset States)
        # ----------------------------------------------------
        else:
            self.scroll_prev_y = None
            self.scroll_accumulator = 0.0
            if self.drag_active:
                pyautogui.mouseUp(button='left')
                self.drag_active = False
                self.last_click_time = current_time
                action_text = "Drag Released (Safety)"
                
        return img, action_text
