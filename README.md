# FPGA-Accelerated Handwritten Digit Recognition on PYNQ-Z2

A complete end-to-end system that trains a CNN on MNIST, deploys it on a PYNQ-Z2 FPGA board, and runs real-time inference through a web application — with live CPU vs FPGA performance comparison and binary LED output.

---

## Project Overview

This project implements a Convolutional Neural Network (CNN) for MNIST digit recognition that runs inference directly on the **FPGA programmable logic (PL)** of a PYNQ-Z2 board. The ARM CPU (PS) handles the web interface and preprocessing, while the FPGA fabric executes all CNN multiply-accumulate operations in hardware.

**Key highlights:**
- CNN trained in PyTorch on MNIST dataset
- Hardware CNN accelerator synthesized in Vivado HLS
- ~42x speedup over ARM CPU software inference
- Real-time web interface with live timing comparison graph
- Predicted digit displayed on onboard LEDs in 4-bit binary

---

## System Architecture

```
Your PC (Browser)
      │
      │  HTTP POST (base64 image)
      ▼
PYNQ-Z2 Board
  ┌─────────────────────────────────────────────┐
  │  PS — ARM Cortex-A9 (Processing System)     │
  │  ┌─────────────────────────────────────┐    │
  │  │  Flask Web App (Python)             │    │
  │  │  ├── PIL preprocessing → 28×28      │    │
  │  │  ├── CPU inference (numpy, ~360ms)  │    │
  │  │  └── Controls DMA via AXI-Lite      │    │
  │  └──────────────┬──────────────────────┘    │
  │                 │  PS-PL Interface           │
  │  ┌──────────────▼──────────────────────┐    │
  │  │  PL — FPGA Fabric (Programmable     │    │
  │  │        Logic)                       │    │
  │  │  ┌──────────────────────────────┐   │    │
  │  │  │  axi_dma_0                   │   │    │
  │  │  │  784 bytes in → 1 byte out   │   │    │
  │  │  └──────────┬───────────────────┘   │    │
  │  │             │  AXI Stream           │    │
  │  │  ┌──────────▼───────────────────┐   │    │
  │  │  │  axis_cnn_mnist_0            │   │    │
  │  │  │  Hardware CNN @ 50MHz        │   │    │
  │  │  │  Inference time: ~8ms        │   │    │
  │  │  └──────────────────────────────┘   │    │
  │  └─────────────────────────────────────┘    │
  │                                             │
  │  LEDs LD0–LD3 → binary digit display        │
  └─────────────────────────────────────────────┘
```

---

## Block Design (Vivado)


The Vivado block design contains the following IPs connected together:

<img width="1563" height="715" alt="Vivado Block Design" src="https://github.com/user-attachments/assets/84ffa50b-000d-49ad-8fa3-eee53ce66d8b" />

### IPs and Their Roles

**`processing_system7_0` — ZYNQ7 Processing System**
The ARM Cortex-A9 CPU. It runs the Python/Flask application, handles image preprocessing, and controls the FPGA fabric through two AXI ports:
- `M_AXI_GP0` — General Purpose port used to send control signals to the DMA (start/stop, buffer addresses)
- `S_AXI_HP0` — High Performance port used for fast bulk data transfer (the 784-byte pixel array in, 1-byte result out)
- `FCLK_CLK0` — Generates the 50MHz clock that drives all PL logic

**`axi_dma_0` — AXI Direct Memory Access**
The data mover between DDR RAM (PS) and the CNN accelerator (PL). It has two channels:
- **MM2S (Memory-Map to Stream):** Reads 784 bytes from DDR RAM and streams them pixel-by-pixel to `axis_cnn_mnist_0` via AXI Stream
- **S2MM (Stream to Memory-Map):** Receives the 1-byte predicted digit from `axis_cnn_mnist_0` and writes it back to DDR RAM
- Connected to PS control via `axi_smc` on `S_AXI_LITE`
- Connected to PS data path via `axi_smc_hp0` on `M_AXI`

**`axis_cnn_mnist_0` — AXI Stream CNN MNIST Accelerator**
The synthesized hardware CNN. This is the core of the project — the entire CNN runs in programmable logic gates at 50MHz:
- Receives pixels one byte at a time on `s_axis` interface
- Runs Conv1 → MaxPool → ReLU → Conv2 → MaxPool → ReLU → FC layers in hardware
- Outputs the predicted digit (0–9) as a single byte on `m_axis`
- `TDATA_NUM_BYTES = 1` — 1 byte per transaction on both input and output

**`axi_smc` — AXI SmartConnect (Control Path)**
Routes AXI-Lite control signals from `PS.M_AXI_GP0` to `axi_dma_0.S_AXI_LITE`. Used by the ARM CPU to program DMA registers (buffer addresses, transfer length, start commands).

**`axi_smc_hp0` — AXI SmartConnect (Data Path)**
Bridges between `axi_dma_0.M_AXI` (AXI4) and `PS.S_AXI_HP0` (AXI3). Handles protocol conversion for the high-speed data transfer port.

**`rst_ps7_0_50M` — Processor System Reset**
Generates all reset signals for PL components, synchronized to the 50MHz clock from the PS.

### Signal Flow Summary

```
ARM CPU writes DMA registers (control)
  PS.M_AXI_GP0 → axi_smc → axi_dma_0.S_AXI_LITE

DMA reads pixel data from DDR (MM2S)
  DDR → PS.S_AXI_HP0 → axi_smc_hp0 → axi_dma_0.M_AXI

DMA streams pixels to CNN
  axi_dma_0.M_AXIS_MM2S → axis_cnn_mnist_0.s_axis
  (s_axis_tdata, s_axis_tvalid, s_axis_tready, s_axis_tlast)

CNN streams result back to DMA
  axis_cnn_mnist_0.m_axis → axi_dma_0.S_AXIS_S2MM
  (m_axis_tdata, m_axis_tvalid, m_axis_tready, m_axis_tlast)

DMA writes result to DDR (S2MM)
  axi_dma_0.M_AXI → axi_smc_hp0 → PS.S_AXI_HP0 → DDR
```

---

## CNN Architecture

```
Input: 28×28 grayscale image (784 bytes, uint8)

Conv1:  1→3 channels, 5×5 kernel  → 24×24×3
MaxPool: 2×2                       → 12×12×3
ReLU

Conv2:  3→3 channels, 5×5 kernel  → 8×8×3
MaxPool: 2×2                       → 4×4×3
ReLU

Flatten                            → 48 values
FC:     48→10                      → 10 class scores
Softmax

Output: argmax → digit 0–9 (1 byte)
```

The hardware CNN (`axis_cnn_mnist_0`) implements this exact architecture in Verilog/HLS. All weights are compiled into the bitstream ROM at synthesis time. The counter FSM controls timing:
- Cycles 1–784: accept pixels
- Cycles 785–1278: pipeline processing
- Cycle 1279: result valid, `m_axis_tvalid=HIGH`
- Cycle 1280: reset, ready for next image

---



## Setup and Installation

### Requirements

**PC (for training):**
- Python 3.8+
- PyTorch, torchvision, numpy, Pillow

**PYNQ-Z2 board:**
- PYNQ image v2.5+
- Python 3.6 (pre-installed)
- Flask, numpy, Pillow (pre-installed or via pip)

### Install dependencies on PC

```bash
pip install torch torchvision numpy pillow
```

### Install Flask on PYNQ (if not present)

```bash
pip3 install flask
```

---

## Training the Model

Run on your PC:

```bash
cd training/
python train.py
```

This trains the CNN on MNIST for ~10 epochs and saves `cnn_mnist.pt`.

### Export weights for PYNQ (CPU inference)

Since PyTorch is not available on PYNQ-Z2's 32-bit ARM, extract weights as numpy arrays:

```bash
python save_weights.py
```

This creates `cnn_weights.npz` which the Flask app uses for software inference.

### `save_weights.py`

```python
import torch
import numpy as np
from cnn_mnist import CNN

model = torch.load("cnn_mnist.pt", map_location='cpu', weights_only=False)
model.eval()

weights = {}
for name, param in model.state_dict().items():
    weights[name] = param.numpy()
    print(f"Saved: {name} -> {param.shape}")

np.savez("cnn_weights.npz", **weights)
print("Done! cnn_weights.npz created")
```

---

## Deploying on PYNQ-Z2

### 1. Transfer files to PYNQ

```bash
scp -r fpga_web/ xilinx@<PYNQ_IP>:/home/xilinx/jupyter_notebooks/
scp cnn_weights.npz xilinx@<PYNQ_IP>:/home/xilinx/jupyter_notebooks/fpga_web/
```

Password: `xilinx`

### 2. Verify files on PYNQ

```
fpga_web/
├── app.py
├── cnn_weights.npz
├── modifieddesign_wrapper.bit
├── modifieddesign_wrapper.hwh
├── templates/index.html
└── static/...
```

---

## Running the Web App

<img width="1600" height="803" alt="Prediction Pipeline" src="https://github.com/user-attachments/assets/64fdf830-9f2d-4882-ad2a-6c7b3bf6f0ef" />

SSH into PYNQ or use the Jupyter terminal:

```bash
cd /home/xilinx/jupyter_notebooks/fpga_web
python3 app.py
```

Expected output:
```
 * Loading weights...
 * Weights loaded OK
 * Loading weights done
 * FPGA Overlay loaded!
 * LEDs ready!
 * Running on http://0.0.0.0:5000/
```

Open your browser and go to:
```
http://<PYNQ_IP>:5000
```

### Web App Features

- Draw any digit (0–9) on the canvas
- Click **Predict** to run inference
- See CPU prediction (~360ms, pure numpy) and FPGA prediction (~8ms, hardware)
- Bar chart updates live showing CPU vs FPGA inference time
- Speedup factor displayed (typically 40–50x)
- Onboard LEDs LD0–LD3 show predicted digit in 4-bit binary

### LED Binary Encoding

| Digit | Binary | LED3 | LED2 | LED1 | LED0 |
|-------|--------|------|------|------|------|
| 0 | 0000 | OFF | OFF | OFF | OFF |
| 1 | 0001 | OFF | OFF | OFF | ON |
| 2 | 0010 | OFF | OFF | ON | OFF |
| 3 | 0011 | OFF | OFF | ON | ON |
| 4 | 0100 | OFF | ON | OFF | OFF |
| 5 | 0101 | OFF | ON | OFF | ON |
| 6 | 0110 | OFF | ON | ON | OFF |
| 7 | 0111 | OFF | ON | ON | ON |
| 8 | 1000 | ON | OFF | OFF | OFF |
| 9 | 1001 | ON | OFF | OFF | ON |

---

## Jupyter Notebook Testing

The notebook `notebooks/finalcheck.ipynb` tests the FPGA directly with clean and noisy images.

### Cell order

**Cell 1 — Load overlay**
```python
from pynq import Overlay, allocate
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

ol  = Overlay("modifieddesign_wrapper.bit")
dma = ol.axi_dma_0
print("Overlay loaded!")
```

**Cell 2 — Load image, add noise, show all versions**
```python
IMAGE_PATH = "/home/xilinx/jupyter_notebooks/your_image.png"
NOISE_TYPE  = "gaussian"   # gaussian / salt_pepper / speckle
NOISE_LEVEL = 30

# ... preprocessing + noise addition + display
```

**Cell 3 — Allocate DMA buffers (always free first)**
```python
try:
    input_buf.freebuffer()
    output_buf.freebuffer()
except: pass

input_buf  = allocate(shape=(784,), dtype=np.uint8)
output_buf = allocate(shape=(1,),   dtype=np.uint8)
```

**Cell 4 — Run FPGA inference on both clean and noisy**

**Cell 5 — Display results side by side**

**Cell 6 — Set LEDs for predicted digit**
```python
from pynq.overlays.base import BaseOverlay
base = BaseOverlay("base.bit")
bits = format(result & 0x0F, '04b')
for i, bit in enumerate(reversed(bits)):
    base.leds[i].on() if bit == '1' else base.leds[i].off()
```

**Cell 7 — Free buffers** ← Always run this when done!
```python
input_buf.freebuffer()
output_buf.freebuffer()
```

> **Important:** If you skip Cell 7 and re-run Cell 3, the kernel will crash due to DMA memory exhaustion. Always free buffers between runs.

---

## Results

| Metric | Value |
|--------|-------|
| MNIST Test Accuracy | ~98% |
| CPU Inference Time (numpy/ARM) | ~360ms |
| FPGA Inference Time (hardware) | ~8ms |
| Speedup | ~42x |
| FPGA Clock | 50MHz |
| CNN Pipeline Cycles | 1280 |
| Input Size | 784 bytes (28×28 uint8) |
| Output Size | 1 byte (digit 0–9) |

---

## How It Works — Complete Data Flow

### Stage 1 — Browser to Flask
The user draws a digit on an HTML5 canvas (280×280). JavaScript captures it as a base64 PNG and sends it via HTTP POST to Flask running on the ARM CPU.

### Stage 2 — Preprocessing (ARM CPU)
Flask decodes the base64 image, converts it to grayscale, resizes from 280×280 to 28×28, normalizes to uint8 (0–255), and stores the resulting 784-byte array in DDR RAM.

### Stage 3 — DMA Transfer (PS → PL)
The ARM CPU programs `axi_dma_0` registers via `M_AXI_GP0`: sets the DDR source address, transfer length (784), and issues a start command. The DMA reads 784 bytes from DDR through the `S_AXI_HP0` high-performance port and streams them one byte per clock cycle to `axis_cnn_mnist_0` via AXI Stream (`M_AXIS_MM2S`).

### Stage 4 — Hardware CNN Inference (FPGA Fabric @ 50MHz)
`axis_cnn_mnist_0` receives 784 pixels sequentially. A counter FSM controls the pipeline:
- **Cycles 1–784:** accept pixels, feed into Conv1 layer
- **Conv1:** 3 filters, 5×5 kernel → 24×24×3 feature maps
- **MaxPool+ReLU:** 2×2 pooling → 12×12×3
- **Conv2:** 3 filters, 5×5 kernel → 8×8×3
- **MaxPool+ReLU:** 2×2 pooling → 4×4×3 (48 values)
- **Fully Connected:** 48→10, weights stored in ROM
- **Comparator:** finds maximum score
- **Cycle 1279:** `m_axis_tvalid=HIGH`, outputs predicted digit (0–9) as 1 byte

### Stage 5 — Result Transfer (PL → PS)
`axi_dma_0` receives the 1-byte result via `S_AXIS_S2MM` and writes it to the DDR output buffer. The ARM CPU reads `out_buf[0]` — this is the final prediction.

### Stage 6 — Response + LEDs
Flask sends a JSON response to the browser with the prediction and timing. The browser updates the UI and chart. Simultaneously, the ARM CPU loads `base.bit` to access the LED controller and sets LD0–LD3 to the 4-bit binary representation of the predicted digit.

---

## Acknowledgements

- PYNQ framework by Xilinx/AMD
- MNIST dataset by LeCun et al.
- PyTorch for model training
