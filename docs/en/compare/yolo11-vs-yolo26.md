---
title: YOLO11 vs YOLO26 Comparison
comments: true
description: Compare Ultralytics YOLO11 and YOLO26 for real-time object detection, covering COCO mAP, CPU and TensorRT speed, NMS-free inference, MuSGD, and edge deployment.
keywords: Ultralytics, YOLO11, YOLO26, YOLO, NMS-free, CPU-optimized, MuSGD, object detection, real-time detection, edge AI, edge deployment, Raspberry Pi, ONNX, TensorRT, mAP, small object detection, robotics
---

# YOLO11 vs YOLO26

Each [Ultralytics](https://www.ultralytics.com) YOLO generation aims to improve speed, accuracy, and deployment efficiency for real-time [object detection](https://www.ultralytics.com/glossary/object-detection). This technical comparison covers the transition from the widely used **YOLO11** to the current **YOLO26**, analyzing their architectures, performance metrics, and ideal deployment scenarios.

Whether you are building [drone delivery systems](https://www.ultralytics.com/blog/computer-vision-applications-ai-drone-uav-operations) or optimizing a global [smart manufacturing pipeline](https://www.ultralytics.com/solutions/computer-vision-in-manufacturing), understanding the differences between these two models will help you pick the right one.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLO11", "YOLO26"]'></canvas>

## Model Lineage and Ecosystem

Both models benefit from the [Ultralytics ecosystem](https://github.com/ultralytics/ultralytics), with a straightforward API, continuous maintenance, and an active community. Both support [object detection](https://docs.ultralytics.com/tasks/detect), [instance segmentation](https://docs.ultralytics.com/tasks/segment), [image classification](https://docs.ultralytics.com/tasks/classify), [pose estimation](https://docs.ultralytics.com/tasks/pose), and [Oriented Bounding Box (OBB)](https://docs.ultralytics.com/tasks/obb) tasks out of the box, and YOLO26 adds [semantic segmentation](https://docs.ultralytics.com/tasks/semantic) and [depth estimation](https://docs.ultralytics.com/tasks/depth).

### YOLO11: The Established Standard

Released in late 2024, YOLO11 refined the advancements of earlier generations, cementing its place as a reliable workhorse for production environments.

- **Authors:** Glenn Jocher and Jing Qiu
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2024-09-27
- **GitHub:** [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Docs:** [YOLO11 Documentation](https://docs.ultralytics.com/models/yolo11)

[Learn more about YOLO11](https://platform.ultralytics.com/ultralytics/yolo11){ .md-button }

### YOLO26: The Next Generation

Introduced in January 2026, YOLO26 focuses on edge deployment and optional end-to-end inference, improving CPU speed and ease of integration.

- **Authors:** Glenn Jocher and Jing Qiu
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2026-01-14
- **GitHub:** [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Docs:** [YOLO26 Documentation](https://docs.ultralytics.com/models/yolo26)

[Learn more about YOLO26](https://platform.ultralytics.com/ultralytics/yolo26){ .md-button }

!!! note "Managing Data and Deployments"

    Both YOLO11 and YOLO26 are fully integrated with the [Ultralytics Platform](https://platform.ultralytics.com), providing no-code workflows for dataset annotation, cloud training, and deployment monitoring.

## Architectural Innovations

While YOLO11 relies on traditional post-processing methods that have powered computer vision for years, YOLO26 introduces several structural changes that remove deployment bottlenecks.

### End-to-End NMS-Free Design

One of the most significant upgrades in YOLO26 is its natively end-to-end architecture. Its optional one-to-one head (`nms=False`) eliminates [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) post-processing, a concept introduced to YOLO models by [YOLOv10](https://docs.ultralytics.com/models/yolov10). Bypassing NMS simplifies the deployment pipeline and keeps latency consistent, which is essential for real-time applications like autonomous driving algorithms.

### DFL Removal for Edge Optimization

YOLO26 removes Distribution Focal Loss (DFL). While DFL was useful in YOLO11 for fine-grained localization, removing it simplifies the network's export graph. This improves compatibility with low-power hardware, making YOLO26 well suited to edge devices like the [Raspberry Pi](https://docs.ultralytics.com/guides/raspberry-pi) or the [NVIDIA Jetson](https://docs.ultralytics.com/guides/nvidia-jetson).

### MuSGD Optimizer

Drawing inspiration from large language model (LLM) training methods, specifically [Moonshot AI's Kimi K2](https://www.moonshot.cn/), YOLO26 uses the **MuSGD Optimizer**. This hybrid of Stochastic Gradient Descent (SGD) and Muon provides more stable training and faster convergence; with `optimizer=auto`, Ultralytics selects MuSGD for longer training runs.

### Loss and Label Assignment

YOLO26 incorporates **ProgLoss + STAL** (Progressive Loss and Small-Target-Aware Label Assignment). This combination improves the detection of small and densely packed objects. Furthermore, YOLO26 introduces task-specific enhancements: semantic segmentation loss and a multi-scale proto module for instance segmentation, Residual Log-Likelihood Estimation (RLE) for pose estimation, and a specialized angle loss to mitigate boundary issues in OBB detection tasks.

## Performance Comparison

The balance between accuracy (mAP), parameter count, computational complexity (FLOPs), and speed drives hardware selection. YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).

| Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------------------------------------------------------------------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| [YOLO11n](https://platform.ultralytics.com/ultralytics/yolo11/yolo11n) | 640                         | 39.5                              | 8.66                                         | **0.399**                                           | 2.6                      | 6.5                     |
| [YOLO11s](https://platform.ultralytics.com/ultralytics/yolo11/yolo11s) | 640                         | 47.0                              | 19.01                                        | **0.523**                                           | **9.4**                  | 21.6                    |
| [YOLO11m](https://platform.ultralytics.com/ultralytics/yolo11/yolo11m) | 640                         | 51.5                              | 48.47                                        | **0.898**                                           | **20.1**                 | **68.1**                |
| [YOLO11l](https://platform.ultralytics.com/ultralytics/yolo11/yolo11l) | 640                         | 53.4                              | 60.03                                        | 1.269                                               | 25.3                     | 87.2                    |
| [YOLO11x](https://platform.ultralytics.com/ultralytics/yolo11/yolo11x) | 640                         | 54.7                              | 127.95                                       | **1.854**                                           | 56.9                     | 195.3                   |
|                                                                        |                             |                                   |                                              |                                                     |                          |                         |
| [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) | 640                         | **40.9**                          | **5.49**                                     | 0.447                                               | **2.4**                  | **5.5**                 |
| [YOLO26s](https://platform.ultralytics.com/ultralytics/yolo26/yolo26s) | 640                         | **48.6**                          | **15.83**                                    | 0.592                                               | 9.5                      | **20.9**                |
| [YOLO26m](https://platform.ultralytics.com/ultralytics/yolo26/yolo26m) | 640                         | **53.1**                          | **47.82**                                    | 0.924                                               | 20.4                     | 68.4                    |
| [YOLO26l](https://platform.ultralytics.com/ultralytics/yolo26/yolo26l) | 640                         | **55.0**                          | **59.54**                                    | **1.251**                                           | **24.8**                 | **86.8**                |
| [YOLO26x](https://platform.ultralytics.com/ultralytics/yolo26/yolo26x) | 640                         | **57.5**                          | **125.82**                                   | 1.859                                               | **55.7**                 | **194.4**               |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded. YOLO26 uses its default head.

YOLO11n reaches 39.5 mAP at 0.399 ms per image on the RTX PRO 6000. YOLO26n reaches 40.9 mAP at 0.447 ms per image.

!!! tip "Exporting for Maximum Speed"

    For maximum performance, export these models to [TensorRT](https://docs.ultralytics.com/integrations/tensorrt) on NVIDIA hardware or [OpenVINO](https://docs.ultralytics.com/integrations/openvino) for Intel CPUs. YOLO26's optional NMS-free head (`nms=False`) further simplifies the exported pipeline.

## Use Cases and Real-World Applications

Choosing between YOLO11 and YOLO26 largely depends on your specific infrastructure and project goals.

### Edge Computing and IoT

For applications constrained by power and hardware, such as smart agriculture monitoring via drones or local [security alarm systems](https://docs.ultralytics.com/guides/security-alarm-system), **YOLO26** is the better fit. Use the CPU column to compare inference time at the listed input resolution.

### Cloud and Enterprise Scale

**YOLO11** remains a good choice for existing enterprise deployments built around it, such as cloud-based video analytics and large-scale media processing pipelines already integrated with its output formats.

### Small Object Detection

If your project requires high accuracy on small objects, such as detecting defects on a circuit board or tracking distant vehicles in [aerial imagery](https://docs.ultralytics.com/datasets/detect/visdrone), the **ProgLoss + STAL** implementation in **YOLO26** improves recall and precision on those difficult cases.

## Training Efficiency and Memory Requirements

A major advantage of the Ultralytics framework is its low memory footprint during training. Unlike transformer-based detectors such as [RT-DETR](https://docs.ultralytics.com/models/rtdetr), which can consume large amounts of CUDA memory, both YOLO11 and YOLO26 are optimized to train efficiently on consumer-grade hardware.

The integration of the MuSGD optimizer in YOLO26 further helps by converging faster, reducing overall GPU compute hours and cloud computing costs.

Here is a simple example of training YOLO26 with the Python API:

```python
from ultralytics import YOLO

# Initialize the YOLO26 Nano model
model = YOLO("yolo26n.pt")

# Train the model on the COCO8 dataset
# Optimizer selection (MuSGD for longer runs) and memory management are handled automatically
results = model.train(data="coco8.yaml", epochs=100, imgsz=640, device=0)

# Run a quick validation to verify the mAP metrics
metrics = model.val()

# Export the trained model to ONNX for fast CPU inference
model.export(format="onnx")
```

## Exploring Alternative Architectures

YOLO26 is the recommended starting point, but other models in the Ultralytics documentation may fit specific needs. For users tied to legacy environments, earlier architectures like [YOLOv5](https://platform.ultralytics.com/ultralytics/yolov5) still perform reliably. For zero-shot capabilities where defining classes beforehand isn't possible, [YOLO-World](https://docs.ultralytics.com/models/yolo-world) offers open-vocabulary detection powered by text prompts.

## Conclusion

The move from YOLO11 to YOLO26 is more than an incremental update: it changes how real-time detection models run in production. With optional NMS-free inference and edge-first optimizations, **YOLO26** is the recommended choice for new projects. Backed by the Ultralytics documentation, upgrading to YOLO26 brings simpler deployment, stable training, and higher accuracy across supported vision tasks.
