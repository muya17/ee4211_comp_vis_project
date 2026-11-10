# Project Blueprint: Off-Grid Edge AI Maize Robot

## 1. Project Motivation & Domain Context

* **Food Security:** Maize is a vital staple crop across Southern Africa. Disease outbreaks directly threaten regional food supplies and subsistence livelihoods.
* **Smallholder Agriculture:** Small-scale farmers operate manually (using hand hoes/*jembes*) with tight resource constraints around water, labor, and fertilizer costs.
* **Target Diseases:**
* **Northern Leaf Blight (NLB):** Cigar-shaped, tan/grayish lesions parallel to leaf margins.
* **Gray Leaf Spot (GLS):** Rectangular tan-to-gray lesions bounded by leaf veins.
* **Common Rust (CR):** Powdery, cinnamon-brown pustules on leaf surfaces.
* **Maize Streak Virus (MSV):** Broken, yellow-to-white streaks running along leaves.


* **Intervention Window:** Early-to-mid vegetative stages (Weeks 2–8, from emergence through top-dressing) present the most effective timeframe for early removal of infected stalks or micro-targeted liquid fertilization.

---

## 2. Why Smartphone Apps Fail (And Why a Robot Wins)

* **Background & Lighting Issues:** Mobile vision apps fail under real field conditions (soil noise, shadows, intense midday sun glare) and often rely on laboratory-style single-leaf photos (e.g., PlantVillage plain gray backgrounds).
* **Lack of Scale/Context:** 2D phone photos cannot measure overall stalk diameter or plant height, making precise fertilizer dosing impossible.
* **Connectivity & Battery:** Cloud reliance fails off-grid; running local inference on smartphones causes rapid thermal throttling and battery drain.
* **The Robotic Solution:** A physical robot controls lighting via a camera shroud, integrates multi-sensor depth perception, and directly triggers precision hardware actuators for micro-dosing liquid fertilizer.

---

## 3. Computer Vision & Hardware System Architecture

### DIY Stereo Depth Sensing

* **Sensor Choice:** Dual independent MIPI cameras mounted on a rigid baseline rather than expensive commercial units or spinning Lidars (which struggle with thin leaf geometries and dust).
* **Hardware Triggering:** Left and right cameras are hardware-synchronized via shared trigger pins directly to the FPGA logic to eliminate temporal disparity artifacts.
* **Depth Calibration & Geometry:** Rectification uses camera rotation ($R$) and translation ($T$) matrices. Depth is derived from pixel disparity ($d$), focal length ($f$), and baseline ($B$):

$$Depth = \frac{f \times B}{d}$$

### FPGA Edge Compute Platform

* **Hardware Prototyping:** AMD Kria KV260 Vision AI Kit (K26 System-on-Module) migrating to the KR260 Robotics Kit for ROS 2 motor integration.
* **Power Efficiency:** Operates at ~5W peak power on a 12V Li-Ion battery pack, providing up to 10+ hours of continuous field operation. Real-time telemetry is monitored programmatically or via `platformstats` using the onboard INA260 $I^2C$ power-monitor chip at address `0x40`.
* **Domain-Specific Architecture (DSA):** Instantiates AMD's Vitis AI DPU (Deep Learning Processing Unit) in the programmable logic for deterministic, low-latency INT8 inference.

```
[ Dual MIPI Cameras ]
        │
        ▼
[ 1. Stereo Depth Engine ] (FPGA Logic: Semi-Global Matching / Disparity)
        │
        ▼
[ 2. Vitis AI DPU Engine ] (INT8 ConvNet / Object Detection)
        │
        ▼
[ 3. Decision & Control ]  (ARM CPU: Stalk Depth + Health Matrix -> Micro-Fertilization)

```

---

## 4. Dataset Aggregation & Computer Vision Pipeline

### Data Sourcing Strategy

1. **Core Disease Baseline:** Kaggle *"Corn or Maize Leaf Disease Dataset"* (Clean, labeled classes for Healthy, Common Rust, Gray Leaf Spot, and Blight).
2. **Real-World Field Noise:** Mendeley *"Maize Leaf Disease Dataset"* (Arun Pandian) for farm backgrounds, occlusion, and varied field lighting.
3. **Controlled Benchmarks:** PlantVillage Corn subset for baseline feature extraction.
4. **Augmentation:** Heavy application of contrast shifts, synthetic shadows, and brightness variations to simulate sub-Saharan sunlight conditions.

### Model Architecture Choices

* **Object Detection (Stalks, Leaves, Lesions):** YOLOv8-Nano / YOLOv8-Small.
* **Leaf-Level Classification:** Quantized MobileNetV3-Large.

### Training & Deployment Flow

$$\text{PyTorch (FP32)} \longrightarrow \text{Vitis AI Quantizer (INT8)} \longrightarrow \text{Vitis AI Compiler (.xmodel)} \longrightarrow \text{KV260 DPU Execution}$$

1. **Training (FP32):** Train the model using PyTorch with heavy field augmentation.
2. **Quantization (INT8):** Convert weights from 32-bit floating point to 8-bit integers to cut power consumption by ~80% with negligible accuracy loss.
3. **Compilation:** Compile the quantized model into a `.xmodel` file containing hardware instructions for the Vitis AI DPU.

---

## 5. Later Exploratory Notes

These are reminders for possible future investigation, not commitments to the original hardware plan. The current coursework scope is recorded in [the maize CV project brief](./maize_cv_project_brief.md).

* **Video and consecutive frames:** potentially extend image-based recognition to video, exploring spatial lesion/texture patterns within frames and temporal consistency across frames. Start by comparing frame-wise classification with simple aggregation of predictions from the same leaf or plant.
* **Temporal interpretation:** short clips show motion, changing viewpoints, lighting, and occlusion rather than disease progression. Progression would need longer-term observations of the same plant.
* **Video feasibility:** suitable labelled video data still needs investigation. Keep frames from the same source video or plant in one split to prevent leakage; video is optional and does not create a requirement to collect new data.
* **Summer LBP idea:** previously considered Local Binary Patterns (LBP) as a cheap texture-based prefilter before heavier model inference. Revisit experimentally, measuring filtering overhead, net compute savings, and missed diseased examples rather than assuming it will help.