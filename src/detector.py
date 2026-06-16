import cv2
import yaml
from ultralytics import YOLO

class ObjectTracker:
    def __init__(self, config_path="config/settings.yaml"):
        # Load settings
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
            
        # Initialize the YOLO model (it will download yolov8n.pt automatically the first time)
        self.model = YOLO(self.config['model']['name'])
        
        self.classes = self.config['model']['classes']
        self.conf = self.config['model']['confidence']
        self.tracker_type = self.config['tracking']['tracker_type']
        
    def process_frame(self, frame):
        """
        Takes a raw BGR frame, runs detection + tracking, and returns 
        the annotated frame along with tracking metadata.
        """
        # The .track() method handles both detection and state association (IDs)
        results = self.model.track(
            frame,
            persist=self.config['tracking']['persist'],
            tracker=self.tracker_type,
            classes=self.classes,
            conf=self.conf,
            verbose=False # Set to True if you want to see per-frame logs in the terminal
        )
        
        # YOLO's .plot() method automatically draws boxes, confidence, and track IDs
        annotated_frame = results[0].plot()
        
        # Extract bounding box centers and IDs for trajectory drawing (which we will build next)
        detections = []
        if results[0].boxes.id is not None:
            # xywh = x_center, y_center, width, height
            boxes = results[0].boxes.xywh.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            
            for box, track_id in zip(boxes, track_ids):
                x_center, y_center = int(box[0]), int(box[1])
                detections.append((track_id, (x_center, y_center)))
                
        return annotated_frame, detections