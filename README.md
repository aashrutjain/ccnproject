# Real-Time Edge Object Detection over UDP

Aashrut Jain and Tyler Lammey, CCN Fall 2026.

A client streams webcam frames over UDP to an edge server running YOLOv8, and the server
sends detections back for a live overlay. We compare UDP and TCP versions on latency, frame
rate, and detection coverage under injected packet loss.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m shared.protocol   # self-test
```

## Structure
- `shared/` packet format used by both sides
- `server/` UDP/TCP server, frame reassembly, YOLOv8 inference (Aashrut)
- `client/` capture, sending, GUI, metrics (Tyler)
- `tools/` test utilities
- `experiments/` netem scripts and results
