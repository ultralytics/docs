---
title: YOLOv5 vs YOLO26 Comparison
comments: true
description: Compare Ultralytics YOLOv5 and YOLO26 for object detection, covering NMS-free inference, DFL removal, MuSGD training, COCO benchmarks, and migration tips.
keywords: YOLOv5, YOLO26, object detection, model comparison, computer vision, benchmarks, architecture, real-time detection
---

# YOLOv5 vs YOLO26

The evolution of computer vision has been defined by the continuous push for faster, more accurate, and more accessible models. [Ultralytics YOLOv5](https://platform.ultralytics.com/ultralytics/yolov5) and [Ultralytics YOLO26](https://platform.ultralytics.com/ultralytics/yolo26) mark two points in that progression: a widely deployed legacy model and the current recommended Ultralytics model.

This guide provides a comprehensive technical breakdown of both architectures, highlighting their performance metrics, structural differences, and ideal deployment scenarios.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv5", "YOLO26"]'></canvas>

## Model Overviews

### YOLOv5: The Industry Workhorse

Released in 2020, YOLOv5 made object detection far more accessible. By implementing the architecture natively in the [PyTorch](https://pytorch.org/) framework, it gave developers a simple path from installation to training and deployment.

- **Authors:** Glenn Jocher
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2020-06-26
- **GitHub:** [https://github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5)
- **Docs:** [YOLOv5 Documentation](https://docs.ultralytics.com/models/yolov5)

YOLOv5 established the foundation for the actively maintained Ultralytics ecosystem. It introduced strong data augmentation techniques, efficient training loops, and highly optimized export paths to edge formats like [CoreML](https://developer.apple.com/documentation/coreml) and [ONNX](https://onnx.ai/). Its ease of use and low memory requirements during training made it a staple for startups and researchers worldwide.

[Learn more about YOLOv5](https://platform.ultralytics.com/ultralytics/yolov5){ .md-button }

### YOLO26: The Next-Gen Vision AI Standard

Released in January 2026, **Ultralytics YOLO26** is the latest generation of Ultralytics YOLO. It integrates lessons learned from intervening generations like [YOLOv8](https://platform.ultralytics.com/ultralytics/yolov8) and [YOLO11](https://platform.ultralytics.com/ultralytics/yolo11), while introducing training techniques inspired by Large Language Model (LLM) training.

- **Authors:** Glenn Jocher and Jing Qiu
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2026-01-14
- **GitHub:** [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Docs:** [YOLO26 Documentation](https://docs.ultralytics.com/models/yolo26)

YOLO26 offers a strong balance of accuracy and speed and was designed specifically for edge computing scenarios.

[Learn more about YOLO26](https://platform.ultralytics.com/ultralytics/yolo26){ .md-button }

!!! tip "Other Ultralytics Models"

    If you are migrating an older codebase, you might also be interested in [comparing YOLOv5 with YOLO11](https://docs.ultralytics.com/compare/yolov5-vs-yolo11), the previous generation model supporting diverse tasks like pose estimation and oriented bounding boxes (OBB).

## Architectural Innovations in YOLO26

While YOLOv5 relies on anchor-based detection heads and standard loss functions, YOLO26 reworks the head, loss functions, and optimizer to remove deployment bottlenecks.

1. **End-to-End NMS-Free Design:** The most significant difference is YOLO26's native end-to-end inference option. Unlike YOLOv5, which requires Non-Maximum Suppression (NMS) to filter redundant bounding boxes, YOLO26's optional one-to-one head (`nms=False`) skips this post-processing step. This keeps inference latency more predictable and simplifies integration into C++ or embedded hardware.
2. **DFL Removal:** YOLO26 removes Distribution Focal Loss (DFL). This architectural choice simplifies model export and improves compatibility with low-power edge devices and accelerators that often struggle with complex operators.
3. **MuSGD Optimizer:** Taking cues from Moonshot AI's Kimi K2, YOLO26 utilizes the **MuSGD Optimizer**, a hybrid of SGD and Muon. This brings the stability and fast convergence seen in LLM training to computer vision.
4. **ProgLoss + STAL:** YOLO26 uses ProgLoss and STAL to improve detection of small and dense objects, a historical challenge for YOLOv5.

## Performance Comparison

When comparing the models on the [COCO dataset](https://cocodataset.org/), YOLO26 shows higher accuracy (mAP) at every scale while using fewer parameters from the medium variant upward.

| Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------------------------------------------------------------------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| YOLOv5n                                                                | 640                         | 28.0                              | **4.53**                                     | **0.266**                                           | **1.9**                  | **4.5**                 |
| YOLOv5s                                                                | 640                         | 37.4                              | **11.02**                                    | **0.367**                                           | **7.2**                  | **16.5**                |
| YOLOv5m                                                                | 640                         | 45.4                              | **30.16**                                    | **0.674**                                           | 21.2                     | **49.0**                |
| YOLOv5l                                                                | 640                         | 49.0                              | 63.42                                        | **1.104**                                           | 46.5                     | 109.1                   |
| YOLOv5x                                                                | 640                         | 50.7                              | **123.80**                                   | **1.688**                                           | 86.7                     | 205.7                   |
|                                                                        |                             |                                   |                                              |                                                     |                          |                         |
| [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) | 640                         | **40.9**                          | 5.49                                         | 0.447                                               | 2.4                      | 5.5                     |
| [YOLO26s](https://platform.ultralytics.com/ultralytics/yolo26/yolo26s) | 640                         | **48.6**                          | 15.83                                        | 0.592                                               | 9.5                      | 20.9                    |
| [YOLO26m](https://platform.ultralytics.com/ultralytics/yolo26/yolo26m) | 640                         | **53.1**                          | 47.82                                        | 0.924                                               | **20.4**                 | 68.4                    |
| [YOLO26l](https://platform.ultralytics.com/ultralytics/yolo26/yolo26l) | 640                         | **55.0**                          | **59.54**                                    | 1.251                                               | **24.8**                 | **86.8**                |
| [YOLO26x](https://platform.ultralytics.com/ultralytics/yolo26/yolo26x) | 640                         | **57.5**                          | 125.82                                       | 1.859                                               | **55.7**                 | **194.4**               |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded. YOLO26 uses its default head.

_Note: The YOLO26 Nano (YOLO26n) achieves 40.9 mAP compared to YOLOv5n's 28.0 mAP, a 12.9-point gain for only 0.5M additional parameters, while DFL removal and the NMS-free head simplify CPU and edge deployment._

## Versatility and Task Support

The original YOLOv5 repository supports [object detection](https://docs.ultralytics.com/tasks/detect), instance segmentation, and image classification. YOLO26 covers all three tasks and adds semantic segmentation, depth estimation, pose estimation, and oriented detection.

Beyond object detection, YOLO26 has the following task heads.

- **Instance Segmentation:** Featuring task-specific multi-scale protos and semantic segmentation loss.
- **[Semantic Segmentation](https://docs.ultralytics.com/tasks/semantic):** Dense per-pixel class labeling.
- **[Depth Estimation](https://docs.ultralytics.com/tasks/depth):** Per-pixel depth prediction from a single image.
- **Image Classification:** Standard full-image categorization.
- **Pose Estimation:** Utilizing Residual Log-Likelihood Estimation (RLE) for more accurate keypoint localization.
- **Oriented Bounding Boxes (OBB):** Including specialized angle loss to resolve boundary discontinuity issues, critical for [satellite image analysis](https://www.ultralytics.com/glossary/satellite-image-analysis).

!!! info "Ecosystem Integration"

    Both models benefit from the [Ultralytics Platform](https://platform.ultralytics.com), which provides data annotation, cloud training, and one-click deployment.

## Usage and Code Examples

The table compares the original anchor-based YOLOv5 with YOLO26. The `ultralytics` Python package loads the anchor-free YOLOv5u instead. To migrate the training and prediction example below from YOLOv5u to YOLO26, change `yolov5su.pt` to `yolo26n.pt`.

### Python Example

```python
from ultralytics import YOLO

# For YOLOv5u, substitute "yolov5su.pt"
model = YOLO("yolo26n.pt")

# Train a short COCO8 example with either checkpoint
results = model.train(
    data="coco8.yaml",
    epochs=3,
    imgsz=640,
    batch=4,
)

# With YOLO26, add nms=False to the call below to use its NMS-free head
predictions = model("https://ultralytics.com/images/bus.jpg")
predictions[0].show()
```

### CLI Example

On the target NVIDIA GPU, build a [TensorRT](https://developer.nvidia.com/tensorrt) engine and run it on a short video. The commands below export the pretrained checkpoint. To export your training run, substitute the path to `best.pt` and use the engine path printed by the export command.

```bash
# Export the model to TensorRT format
yolo export model=yolo26n.pt format=engine

# Run inference with the compiled engine
yolo predict model=yolo26n.engine source=https://ultralytics.com/assets/solutions_ci_demo.mp4
```

## Ideal Use Cases

### When to choose YOLO26

For new computer vision projects, **YOLO26 is the recommended choice**.

- **Edge AI and IoT:** YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).
- **High-Speed Pipelines:** The optional NMS-free head provides more predictable latency, which matters for autonomous robotics and real-time [security alarm systems](https://docs.ultralytics.com/guides/security-alarm-system).
- **Complex Scenarios:** If your application requires detecting small objects (e.g., [drone monitoring](https://docs.ultralytics.com/datasets/detect/visdrone)) or rotated objects (OBB), YOLO26's training improvements (ProgLoss + STAL, plus a dedicated angle loss for OBB) improve accuracy.

### When to choose YOLOv5

- **Legacy Systems:** If your production environment has hardcoded dependencies on YOLOv5's specific anchor generation or NMS parsing logic, migrating might require a brief refactoring period.
- **Specific Academic Baselines:** Researchers often use YOLOv5 as a classic baseline to demonstrate the historical progression of [object detection architectures](https://www.ultralytics.com/glossary/object-detection-architectures).

## Summary

The transition from YOLOv5 to YOLO26 is more than an iterative update: it changes how object detection models are trained and deployed. With the MuSGD optimizer, an optional NMS-free head that drops post-processing, and faster CPU inference, **Ultralytics YOLO26** delivers a strong balance of speed and accuracy.

While YOLOv5 remains the model that made vision AI accessible to a broad developer community, developers building new production applications should start with YOLO26.
