---
title: YOLO26 vs YOLOv5 Comparison
comments: true
description: Compare Ultralytics YOLO26 and YOLOv5 — NMS-free vs anchor-based design, COCO mAP and speed benchmarks, MuSGD training, and when to migrate legacy systems.
keywords: YOLO26, YOLOv5, object detection, real-time detection, Ultralytics, NMS-free, MuSGD, edge AI, CPU inference, benchmarks, small object detection, pose estimation, OBB, ONNX, TensorRT, model comparison
---

# YOLO26 vs YOLOv5

Choosing the right architecture is critical to the success of any computer vision project. This guide compares two major Ultralytics releases: the widely adopted [YOLOv5](https://platform.ultralytics.com/ultralytics/yolov5) and the current [YOLO26](https://platform.ultralytics.com/ultralytics/yolo26). Both have shaped real-time [object detection](https://www.ultralytics.com/glossary/object-detection), but their underlying designs reflect more than five years of progress in how neural networks process visual data.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLO26", "YOLOv5"]'></canvas>

## Model Overview

The key details of both models are summarized below.

**YOLO26 Details:**

- **Authors:** Glenn Jocher and Jing Qiu
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2026-01-14
- **GitHub:** [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Docs:** [YOLO26 Documentation](https://docs.ultralytics.com/models/yolo26)

[Learn more about YOLO26](https://platform.ultralytics.com/ultralytics/yolo26){ .md-button }

**YOLOv5 Details:**

- **Authors:** Glenn Jocher
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2020-06-26
- **GitHub:** [https://github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5)
- **Docs:** [YOLOv5 Documentation](https://docs.ultralytics.com/models/yolov5)

[Learn more about YOLOv5](https://platform.ultralytics.com/ultralytics/yolov5){ .md-button }

!!! tip "Exploring Other Options"

    While this guide focuses on YOLO26 and YOLOv5, developers migrating legacy systems might also be interested in comparing [YOLO11](https://docs.ultralytics.com/models/yolo11) or the NMS-free architecture of [YOLOv10](https://docs.ultralytics.com/models/yolov10). Both offer excellent stepping stones for specific deployment environments.

## Architectural Innovations

The gap of more than five years between YOLOv5 and YOLO26 spans major advances in deep learning research. YOLOv5 helped popularize [PyTorch](https://pytorch.org/)-based YOLO training, offering an optimized, anchor-based detection mechanism that became an industry standard. However, it relied on [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) during post-processing, which could introduce latency bottlenecks on resource-constrained devices.

YOLO26 redesigns the inference pipeline with an **End-to-End NMS-Free Design**. Its optional one-to-one head (`nms=False`) removes the need for NMS post-processing, delivering faster and simpler deployment logic, a concept introduced to YOLO models by YOLOv10. YOLO26 also features **DFL Removal** (Distribution Focal Loss), which simplifies the output head. This makes exporting the model to formats like [ONNX](https://onnx.ai/) and [TensorRT](https://developer.nvidia.com/tensorrt) more straightforward and improves compatibility with edge and low-power devices.

During training, YOLO26 uses the **MuSGD Optimizer**, a hybrid of SGD and Muon inspired by [Moonshot AI's Kimi K2](https://www.moonshot.ai). This brings LLM training ideas into computer vision, providing more stable training and faster convergence than the plain SGD optimizer YOLOv5 uses by default.

## Performance and Metrics

When evaluating models, the balance between mean Average Precision (mAP) and inference speed determines real-world viability. YOLO26 is optimized for both high-end GPUs and edge CPUs.

| Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------------------------------------------------------------------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) | 640                         | **40.9**                          | 5.49                                         | 0.447                                               | 2.4                      | 5.5                     |
| [YOLO26s](https://platform.ultralytics.com/ultralytics/yolo26/yolo26s) | 640                         | **48.6**                          | 15.83                                        | 0.592                                               | 9.5                      | 20.9                    |
| [YOLO26m](https://platform.ultralytics.com/ultralytics/yolo26/yolo26m) | 640                         | **53.1**                          | 47.82                                        | 0.924                                               | **20.4**                 | 68.4                    |
| [YOLO26l](https://platform.ultralytics.com/ultralytics/yolo26/yolo26l) | 640                         | **55.0**                          | **59.54**                                    | 1.251                                               | **24.8**                 | **86.8**                |
| [YOLO26x](https://platform.ultralytics.com/ultralytics/yolo26/yolo26x) | 640                         | **57.5**                          | 125.82                                       | 1.859                                               | **55.7**                 | **194.4**               |
|                                                                        |                             |                                   |                                              |                                                     |                          |                         |
| YOLOv5n                                                                | 640                         | 28.0                              | **4.53**                                     | **0.266**                                           | **1.9**                  | **4.5**                 |
| YOLOv5s                                                                | 640                         | 37.4                              | **11.02**                                    | **0.367**                                           | **7.2**                  | **16.5**                |
| YOLOv5m                                                                | 640                         | 45.4                              | **30.16**                                    | **0.674**                                           | 21.2                     | **49.0**                |
| YOLOv5l                                                                | 640                         | 49.0                              | 63.42                                        | **1.104**                                           | 46.5                     | 109.1                   |
| YOLOv5x                                                                | 640                         | 50.7                              | **123.80**                                   | **1.688**                                           | 86.7                     | 205.7                   |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded. YOLO26 uses its default head.

YOLOv5n reaches 28.0 mAP at 0.266 ms per image on the RTX PRO 6000. YOLO26n reaches 40.9 mAP at 0.447 ms per image.

## Training Ecosystem and Ease of Use

Both models benefit from the well-maintained Ultralytics ecosystem, with a simple Python API, extensive documentation, and active community support. YOLO26 adds further training improvements.

Ultralytics models typically need less [CUDA memory](https://developer.nvidia.com/cuda) during training than transformer-heavy alternatives. YOLO26 adds **ProgLoss + STAL** (Progressive Loss and Small-Target-Aware Label Assignment), which improve small-object recognition without adding memory overhead.

```python
from ultralytics import YOLO

# Initialize the YOLO26 Nano model
model = YOLO("yolo26n.pt")

# Train the model (optimizer='auto' selects MuSGD for longer training runs)
results = model.train(data="coco8.yaml", epochs=100, imgsz=640, batch=16, device=0)

# Run fast, NMS-free inference on a test image
predictions = model("https://ultralytics.com/images/bus.jpg", nms=False)
predictions[0].show()
```

This script lets developers iterate quickly on [custom datasets](https://docs.ultralytics.com/datasets), moving from data ingestion to a production-ready model.

!!! note "Deployment Made Easy"

    Using [Ultralytics Platform](https://platform.ultralytics.com), you can export your trained YOLO26 models to formats like [CoreML](https://developer.apple.com/documentation/coreml/) or [LiteRT](https://developers.google.com/edge/litert) without writing a single line of conversion code.

## Versatility and Ideal Use Cases

### When to Use YOLOv5

YOLOv5 remains a reliable workhorse for legacy systems. If you have an existing industrial pipeline tightly coupled to anchor-based outputs, or if you are running inference on older [NVIDIA Jetson](https://developer.nvidia.com/embedded-computing) devices with mature, frozen TensorRT stacks, YOLOv5 provides a stable, well-documented solution.

### When to Use YOLO26

YOLO26 is the recommended choice for new computer vision projects, and it covers more tasks than its predecessor. While YOLOv5 primarily focuses on detection (with segmentation and classification added later), YOLO26 natively supports [Instance Segmentation](https://docs.ultralytics.com/tasks/segment), semantic segmentation, depth estimation, [Image Classification](https://docs.ultralytics.com/tasks/classify), [Pose Estimation](https://docs.ultralytics.com/tasks/pose), and [Oriented Bounding Boxes (OBB)](https://docs.ultralytics.com/tasks/obb).

YOLO26 introduces **Task-Specific Improvements**, such as a specialized semantic segmentation loss, Residual Log-Likelihood Estimation (RLE) for more precise pose keypoints, and a specialized angle loss for OBB that resolves boundary issues.

- **Edge IoT and Robotics:** YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).
- **Aerial Imagery:** The ProgLoss + STAL enhancements make detecting tiny objects from drones—like vehicles in parking lots or crops in agricultural fields—more reliable.
- **Real-Time Video Analytics:** Whether tracking athletes in sports broadcasts or monitoring traffic flows, YOLO26 balances accuracy and speed for real-time video.

Because both models share the Ultralytics ecosystem, moving from YOLOv5 to YOLO26 is straightforward and gives researchers and developers access to the latest Ultralytics capabilities.
