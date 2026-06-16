# stream_server.py
import cv2
import socket
import struct
import time
import yaml
from src.detector import ObjectTracker
from src.tracker import TrajectoryTracker

def load_config():
    with open("config/settings.yaml", 'r') as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    
    # Initialize our custom modules
    detector = ObjectTracker()
    tracker = TrajectoryTracker(history_len=config['tracking']['trajectory_history'])
    
    # Setup UDP Socket
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server_ip = config['streaming']['server_ip']
    server_port = config['streaming']['server_port']
    
    # Open Video Source (0 for webcam, or path to an mp4 file)
    # Using a sample video is usually better for testing tracking consistency
    video_path = "data/sample_video(2).mp4"
    cap = cv2.VideoCapture(video_path) # Change to 'data/sample_video.mp4' if you downloaded one

    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return 
    
    frame_id = 0
    target_width = config['streaming']['target_width']
    target_height = config['streaming']['target_height']
    jpeg_quality = config['streaming']['jpeg_quality']

    print(f"Server streaming to {server_ip}:{server_port}...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            # Rewind the video to the beginning if it ends
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # detector = ObjectTracker()
        # tracker = TrajectoryTracker(history_len=config['tracking']['trajectory_history'])
            
        # 1. Resize frame to ensure compressed size stays under UDP limits
        frame = cv2.resize(frame, (target_width, target_height))
        
        # 2. Run Detection & Tracking
        # ... (Inference and tracking remain identical)
        annotated_frame, detections = detector.process_frame(frame)
        final_frame = tracker.update_and_draw(annotated_frame, detections)
        
        # Count objects detected in the current frame
        object_count = len(detections)  
        
        # Compress to JPEG
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
        _, buffer = cv2.imencode('.jpg', final_frame, encode_param)
        image_data = buffer.tobytes()
        data_size = len(image_data)
        
        # Max packet size check safely under 65507 bytes [To meet payload limits]
        if data_size > 65507 - 18: # Updated header footprint is 18 bytes now
            print(f"Warning: Frame {frame_id} payload too large. Dropping frame.")
            continue
            
        # Updated Header Format: 
        # ! = Network Endian, I = uint32 (4B), d = double (8B), I = uint32 (4B), H = uint16 (2B)
        timestamp = time.time()
        header = struct.pack("!IdIH", frame_id, timestamp, data_size, object_count)
        
        # Stream over UDP socket [Core Requirement #3]
        packet = header + image_data
        server_socket.sendto(packet, (server_ip, server_port))
        
        frame_id += 1
        
        # Optional: Show server-side window for debugging
        cv2.imshow("Server View", final_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    server_socket.close()

if __name__ == "__main__":
    main()