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

## Running
```bash
python -m server.main                                    # start the server
python -m tools.test_sender --video sample.mp4           # stream over UDP
python -m tools.test_sender --video sample.mp4 --transport tcp
python -m tools.send_control --conf 0.6                  # change settings live
python -m unittest server.test_reassembler -v            # unit tests
```

## Two clients
- `client.main` is the live GUI (webcam video, boxes, latency graphs). Used for the demo.
- `tools.test_sender` is a headless, scriptable client. `run_experiments.sh` uses it to
  produce the numbers in the report, since every run has to be identical and automatic.

## Experiments (Linux, needs sudo for tc/netem)
```bash
python -m server.main                                    # terminal 1
sudo PYTHON=$(which python) ./experiments/run_experiments.sh sample.mp4   # terminal 2
python experiments/plot_results.py
```

## Structure
- `shared/` packet format used by both sides
- `server/` UDP/TCP server, frame reassembly, YOLOv8 inference (Aashrut)
- `client/` capture, sending, GUI, metrics (Tyler)
- `tools/` test utilities
- `experiments/` netem scripts and results
