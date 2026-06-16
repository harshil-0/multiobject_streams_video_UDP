# Real-Time Object Detection, Tracking, and UDP Streaming System

A high-performance real-time computer vision pipeline that performs object detection, multi-object tracking, and low-latency UDP video streaming. The system follows a client-server architecture, where the server performs inference and tracking while the client receives and displays the processed video stream with minimal latency.

---

## Table of Contents

* [Overview](#overview)
* [Features](#features)
* [Project Structure](#project-structure)
* [System Architecture](#system-architecture)
* [Setup Instructions](#setup-instructions)
* [Model Download](#model-download)
* [Running the Project](#running-the-project)
* [Configuration](#configuration)
* [Design Decisions](#design-decisions)

  * [Object Detection](#object-detection)
  * [Multi-Object Tracking](#multi-object-tracking)
  * [UDP Streaming](#udp-streaming)
  * [Custom UDP Packet Format](#custom-udp-packet-format)
* [Performance](#performance)
* [Challenges Faced](#challenges-faced)
* [Technologies Used](#technologies-used)
* [Future Improvements](#future-improvements)
* [Troubleshooting](#troubleshooting)
* [License](#license)

---

## Overview

This project implements a real-time computer vision pipeline capable of:

* Detecting objects using YOLOv8 Nano
* Tracking objects across frames using ByteTrack
* Maintaining persistent object identities
* Visualizing object trajectories
* Streaming processed video over UDP with low latency

The architecture is optimized for GPU acceleration and achieves real-time performance while maintaining low communication overhead.

---

## Features

* Real-time object detection using YOLOv8 Nano
* Multi-object tracking with ByteTrack
* Persistent object IDs across frames
* Live trajectory visualization
* Low-latency UDP video streaming
* Configurable detection, tracking, and streaming parameters
* CUDA GPU acceleration
* Lightweight architecture capable of maintaining **22+ FPS**

---

## Project Structure

```text
.
├── config/
│   └── settings.yaml          # System configuration
├── stream_server.py           # Detection, tracking and UDP streaming server
├── stream_client.py           # UDP client for receiving and displaying frames
├── requirements.txt
└── README.md
```

---

## System Architecture

```text
                    Input Video / Webcam
                            │
                            ▼
                  YOLOv8 Object Detection
                            │
                            ▼
                  ByteTrack Multi-Object Tracking
                            │
              Assign Persistent Track IDs
                            │
                            ▼
              Draw Bounding Boxes + Trajectories
                            │
                            ▼
                 JPEG Compression (640×480)
                            │
                            ▼
              Custom UDP Packet Serialization
                            │
                    UDP Network Socket
                            │
                            ▼
                    Client UDP Receiver
                            │
                            ▼
              Decode JPEG & Display Stream
```

---

## Setup Instructions

### 1. Clone Repository

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Create Virtual Environment

```bash
python -m venv cv_env
```

#### Windows

```bash
cv_env\Scripts\activate.bat
```

#### Linux / macOS

```bash
source cv_env/bin/activate
```

### 3. Install PyTorch (CUDA 11.8)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 4. Install Dependencies

```bash
pip install ultralytics==8.2.0 opencv-python==4.9.0.80 PyYAML==6.0.1 "numpy<2"
```

> **Note:** `numpy<2` is explicitly pinned because OpenCV and Ultralytics currently depend on NumPy 1.x compiled extensions.

---

## Model Download

The project uses **YOLOv8 Nano (`yolov8n.pt`)**.

No manual download is required.

When the server runs for the first time, Ultralytics automatically downloads and caches the pretrained model locally.

---

## Running the Project

Run the server and client in separate terminals.

### Terminal 1 — Start Server

```bash
python stream_server.py
```

### Terminal 2 — Start Client

```bash
python stream_client.py
```

Press **Q** in either display window to terminate the application gracefully.

---

## Configuration

All configurable parameters are located in:

```text
config/settings.yaml
```

Example configuration:

```yaml
model:
  name: "yolov8n.pt"
  confidence: 0.5
  classes: [0, 2, 3, 5, 7]

tracking:
  tracker_type: "bytetrack.yaml"
  persist: true
  trajectory_history: 30

streaming:
  server_ip: "127.0.0.1"
  server_port: 5005
  jpeg_quality: 75
  target_width: 640
  target_height: 480
```

---

## Design Decisions

### Object Detection

The system uses **YOLOv8 Nano** because it provides an excellent balance between:

* Detection accuracy
* Computational efficiency
* Low inference latency

The Nano model consistently delivers **22+ FPS** on a CUDA-enabled GPU while satisfying real-time performance requirements.

---

### Multi-Object Tracking

**ByteTrack** was selected due to its robust tracking capabilities.

Key advantages:

* Persistent object IDs
* Robust handling of temporary occlusions
* Stable identity assignment
* Reduced ID switching
* Kalman Filter-based motion prediction

Trajectory history is maintained using a bounded FIFO deque storing the previous **30 center points** for each tracked object.

---

### UDP Streaming

UDP was selected instead of TCP because real-time video prioritizes low latency over guaranteed packet delivery.

Benefits include:

* No retransmission delays
* Lower protocol overhead
* Smooth live streaming
* Immediate recovery after packet loss

Frames are:

* Resized to **512×480**
* JPEG compressed at **60% quality**

Average payload size remains approximately:

```text
44 KB/frame
```

which is safely below the UDP payload limit of:

```text
65,507 bytes
```

avoiding fragmentation and simplifying packet handling.

---

### Custom UDP Packet Format

Each transmitted frame contains an **18-byte header** followed by JPEG image data.

| Field        | Size    |
| ------------ | ------- |
| Frame ID     | 4 Bytes |
| Timestamp    | 8 Bytes |
| Payload Size | 4 Bytes |
| Object Count | 2 Bytes |

This lightweight protocol enables efficient frame reconstruction while keeping transmission overhead minimal.

---

## Performance

| Metric            | Value       |
| ----------------- | ----------- |
| Detection Model   | YOLOv8 Nano |
| Tracking          | ByteTrack   |
| Average FPS       | 22+ FPS     |
| Stream Resolution | 512 × 480   |
| JPEG Quality      | 60          |
| Protocol          | UDP         |
| Maximum Payload   | ~44 KB      |

---

## Challenges Faced

### 1. NumPy Compatibility Issue

#### Problem

The latest NumPy 2.x releases introduced compatibility issues with OpenCV and Ultralytics.

#### Solution

Pinned NumPy to:

```bash
numpy<2
```

to ensure compatibility with compiled extensions.

---

### 2. Tracker ID Inflation

#### Problem

When replaying a looping video, ByteTrack continued assigning new IDs instead of reusing previous ones.

#### Solution

At the end of each video loop, the tracker is fully reinitialized, clearing all previous tracking states before restarting the stream.

---

## Technologies Used

* Python
* PyTorch
* CUDA
* YOLOv8
* Ultralytics
* ByteTrack
* OpenCV
* NumPy
* PyYAML
* UDP Socket Programming

---

## Troubleshooting

### OpenCV Import Errors

Ensure NumPy is pinned correctly:

```bash
pip install "numpy<2"
```

### CUDA Not Detected

Verify GPU support:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Stream Not Received

Check:

* Server and client IP configuration
* UDP port availability
* Local firewall settings
* Network connectivity

### Low FPS

Possible causes:

* Running on CPU instead of GPU
* High-resolution input video
* Excessive network congestion
* Insufficient hardware resources

---

## Future Improvements

* RTSP/IP camera stream support
* Multi-camera tracking
* TensorRT optimization
* Adaptive bitrate streaming
* Web dashboard for remote monitoring
* Object counting and analytics
* MQTT/WebSocket integration
* Docker deployment
* Edge deployment on NVIDIA Jetson devices

---

## License

This project is intended for educational and research purposes.

Feel free to modify and extend the project for learning, experimentation, and academic use.
