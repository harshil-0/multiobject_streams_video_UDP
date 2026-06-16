# src/tracker.py
import cv2
from collections import defaultdict, deque

class TrajectoryTracker:
    def __init__(self, history_len=30):
        # Dictionary that automatically creates a 30-frame deque for any new track_id
        self.history = defaultdict(lambda: deque(maxlen=history_len))

    def update_and_draw(self, frame, detections):
        """
        Takes the frame and the detections list from detector.py.
        Updates the coordinate history and draws the trailing lines.
        """
        for track_id, center in detections:
            # Add the new center point to this ID's history
            self.history[track_id].append(center)
            
            # Draw the trajectory tail
            points = list(self.history[track_id])
            for i in range(1, len(points)):
                # Optional: Make the tail taper off visually by adjusting thickness
                thickness = int(3 * (i / len(points)) + 1) 
                
                # Draw a green line connecting the historical points
                cv2.line(frame, points[i - 1], points[i], (0, 255, 0), thickness)
        
        return frame