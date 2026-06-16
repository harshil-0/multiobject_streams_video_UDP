# stream_client.py
import cv2
import socket
import struct
import time
import numpy as np

def main():
    # Configuration (Must match the server)
    host_ip = '127.0.0.1'
    port = 5005
    
    # Setup UDP socket and bind it to listen
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client_socket.bind((host_ip, port))
    
    # Timeout so the client doesn't freeze forever if the server stops
    client_socket.settimeout(2.0) 
    
    print(f"Client listening on {host_ip}:{port}...")
    
    # Variables for FPS calculation
    fps_start_time = time.time()
    fps_counter = 0
    current_fps = 0
    
    while True:
        try:
            # Capture the UDP stream buffer up to max bounds
            packet, _ = client_socket.recvfrom(65536)
            
            # The header is now 18 bytes long 
            header = packet[:18]
            image_data = packet[18:]
            
            # Unpack: frame_id, timestamp, data_size, object_count
            frame_id, timestamp, data_size, object_count = struct.unpack("!IdIH", header)
            
            # Metric Calculation
            latency = (time.time() - timestamp) * 1000 
            
            # Decode image matrix back to pixels
            nparr = np.frombuffer(image_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is not None:
                fps_counter += 1
                if (time.time() - fps_start_time) > 1.0:
                    current_fps = fps_counter
                    fps_counter = 0
                    fps_start_time = time.time()
                    
                # RENDER ALL MANDATORY METRICS 
                cv2.putText(frame, f"FPS: {current_fps}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"Latency: {latency:.1f} ms", (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                # Fixed: Displaying object count explicitly on client view
                cv2.putText(frame, f"Objects Tracked: {object_count}", (10, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"Packet Size: {data_size} B", (10, 120), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                            
                cv2.imshow("Client Receiver", frame)
                
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        except socket.timeout:
            print("Waiting for server stream...")
            continue
        except Exception as e:
            print(f"Stream error: {e}")
            break

    cv2.destroyAllWindows()
    client_socket.close()

if __name__ == "__main__":
    main()