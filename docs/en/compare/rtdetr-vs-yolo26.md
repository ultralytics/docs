---
title: RTDETRv2 vs YOLO26 Comparison
comments: true
description: Compare RTDETRv2 and Ultralytics YOLO26 for real-time object detection, covering COCO mAP, CPU and TensorRT speed, model size, and NMS-free deployment.
keywords: RTDETRv2, YOLO26, object detection, model comparison, deep learning, computer vision, performance benchmark, Ultralytics
---

# RTDETRv2 vs YOLO26

Real-time object detection models are judged on speed, accuracy, and deployment efficiency. This page compares two current approaches: the transformer-based RTDETRv2 and [Ultralytics YOLO26](https://platform.ultralytics.com/ultralytics/yolo26), a convolutional neural network (CNN) designed for edge deployment. It covers their architectures, performance metrics, and ideal use cases to help you choose the right model for your next [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) project.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["RTDETRv2", "YOLO26"]'></canvas>

## RTDETRv2: Real-Time Detection Transformers

RTDETRv2 builds upon the original [RT-DETR](https://docs.ultralytics.com/models/rtdetr) architecture, combining the global context awareness of vision transformers with the speed required for real-time applications.

**Key Characteristics:**

- **Authors:** Wenyu Lv, Yian Zhao, Qinyao Chang, Kui Huang, Guanzhong Wang, and Yi Liu
- **Organization:** [Baidu](https://www.baidu.com/)
- **Date:** 2024-07-24
- **Links:** [arXiv](https://arxiv.org/abs/2407.17140), [GitHub](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch), [Docs](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch#readme)

### Architecture and Strengths

Unlike traditional anchor-based detectors, RTDETRv2 uses a transformer-based approach that removes the need for [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) during post-processing. Its attention mechanism helps it handle complex scenes and overlapping objects. Its "Bag-of-Freebies" training improvements raise accuracy on the [COCO dataset](https://docs.ultralytics.com/datasets/detect/coco) while keeping inference speeds practical on high-end GPUs.

### Limitations

RTDETRv2 achieves strong benchmark results, but it can be harder to run in production. Transformer architectures generally use more memory during training and inference than CNNs, which can make deployment on resource-constrained [edge AI](https://www.ultralytics.com/glossary/edge-ai) devices difficult. Training transformers also typically requires larger batch sizes and more CUDA memory, which can be a bottleneck on limited hardware.

## YOLO26: Edge-First Vision AI

Released in January 2026, **Ultralytics YOLO26** is the latest Ultralytics YOLO model and the recommended choice for new projects. Its design targets simple production deployment and efficient inference on edge hardware.

**Key Characteristics:**

- **Authors:** Glenn Jocher and Jing Qiu
- **Organization:** [Ultralytics](https://www.ultralytics.com/about)
- **Date:** January 14, 2026
- **Links:** [GitHub](https://github.com/ultralytics/ultralytics), [Docs](https://docs.ultralytics.com/models/yolo26)

### Architectural Innovations

YOLO26 introduces several changes that address common pain points in model deployment:

- **End-to-End NMS-Free Design:** Building on the NMS-free training that [YOLOv10](https://docs.ultralytics.com/models/yolov10) introduced to YOLO models, YOLO26 supports native end-to-end inference. Its optional one-to-one head (`nms=False`) skips NMS post-processing, which reduces latency variability and makes inference times more predictable in production.
- **CPU inference** — YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).
- **MuSGD Optimizer:** Inspired by large language model (LLM) training techniques such as Moonshot AI's Kimi K2, YOLO26 uses the MuSGD optimizer, a hybrid of SGD and Muon, for more stable training and faster convergence.
- **ProgLoss + STAL:** Progressive Loss and Small-Target-Aware Label Assignment (STAL) improve small-object recognition, which matters for applications involving [aerial imagery](https://www.ultralytics.com/blog/12-aerial-imagery-use-cases-powered-by-computer-vision) and drone-based surveillance.

!!! tip "Task-Specific Enhancements in YOLO26"

    Beyond standard detection, YOLO26 includes task-specific improvements: a semantic segmentation loss and multi-scale proto module for [segmentation tasks](https://docs.ultralytics.com/tasks/segment), Residual Log-Likelihood Estimation (RLE) for [pose estimation](https://docs.ultralytics.com/tasks/pose), and a specialized angle loss that resolves boundary issues in [Oriented Bounding Box (OBB)](https://docs.ultralytics.com/tasks/obb) detection.

[Learn more about YOLO26](https://platform.ultralytics.com/ultralytics/yolo26){ .md-button }

## Performance Comparison

The table below compares accuracy (mAP) and computational efficiency on the COCO validation set. At each comparable size, YOLO26 reaches higher mAP than RTDETRv2 with lower TensorRT latency.

| Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------------------------------------------------------------------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| RTDETRv2-s                                                             | 640                         | 48.1                              | 45.25                                        | 0.770                                               | 20                       | 60                      |
| RTDETRv2-m                                                             | 640                         | 51.9                              | 69.75                                        | 1.065                                               | 36                       | 100                     |
| RTDETRv2-l                                                             | 640                         | 53.4                              | 97.84                                        | 1.416                                               | 42                       | 136                     |
| RTDETRv2-x                                                             | 640                         | 54.3                              | 156.33                                       | 1.999                                               | 76                       | 259                     |
|                                                                        |                             |                                   |                                              |                                                     |                          |                         |
| [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) | 640                         | 40.9                              | **5.49**                                     | **0.447**                                           | **2.4**                  | **5.5**                 |
| [YOLO26s](https://platform.ultralytics.com/ultralytics/yolo26/yolo26s) | 640                         | 48.6                              | 15.83                                        | 0.592                                               | 9.5                      | 20.9                    |
| [YOLO26m](https://platform.ultralytics.com/ultralytics/yolo26/yolo26m) | 640                         | 53.1                              | 47.82                                        | 0.924                                               | 20.4                     | 68.4                    |
| [YOLO26l](https://platform.ultralytics.com/ultralytics/yolo26/yolo26l) | 640                         | 55.0                              | 59.54                                        | 1.251                                               | 24.8                     | 86.8                    |
| [YOLO26x](https://platform.ultralytics.com/ultralytics/yolo26/yolo26x) | 640                         | **57.5**                          | 125.82                                       | 1.859                                               | 55.7                     | 194.4                   |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded. YOLO26 uses its default head.

YOLO26x reaches 57.5 mAP at 1.859 ms per image on the RTX PRO 6000. RTDETRv2-x reaches 54.3 mAP at 1.999 ms per image.

## Ecosystem and Ease of Use

Beyond raw performance, the surrounding ecosystem determines how quickly a model moves from research to production. [Ultralytics Platform](https://platform.ultralytics.com) brings dataset annotation, training, and deployment for Ultralytics models into one place.

### A Well-Maintained, Unified Ecosystem

RTDETRv2 is primarily a research repository, which can require complex environment setup and manual scripting for custom tasks. Ultralytics YOLO26 ships in a mature, well-tested Python package with a simple API for training, validation, prediction, and export.

Use [Ultralytics Platform logging](https://docs.ultralytics.com/platform/train/cloud-training#remote-training) or [Weights & Biases](https://docs.ultralytics.com/integrations/weights-biases) to track training metrics in the Ultralytics package. While RTDETRv2 focuses on object detection, YOLO26 also supports instance segmentation, semantic segmentation, depth estimation, image classification, pose estimation, and OBB detection within the same framework.

### Code Example: Simplicity in Action

This example uses the original RT-DETR-L checkpoint and YOLO26. It saves each model’s predictions on the same image. The benchmark table reports RTDETRv2. The final line exports YOLO26n to ONNX.

```python
from ultralytics import RTDETR, YOLO

image = "https://ultralytics.com/images/bus.jpg"
RTDETR("rtdetr-l.pt")(image)[0].save(filename="rtdetr.jpg")
model = YOLO("yolo26n.pt")
model(image)[0].save(filename="yolo26.jpg")

model.export(format="onnx")
```

## Use Cases and Recommendations

Choosing between RT-DETR and YOLO26 depends on your specific project requirements, deployment constraints, and ecosystem preferences.

### RT-DETR Use Cases

- **Transformer-Based Detection Research:** Projects exploring attention mechanisms and transformer architectures for end-to-end object detection without NMS.
- **High-Accuracy Scenarios with Flexible Latency:** Applications where detection accuracy is the top priority and slightly higher inference latency is acceptable.
- **Large Object Detection:** Scenes with primarily medium-to-large objects where the global attention mechanism of transformers provides a natural advantage.

### When to Choose YOLO26

YOLO26 is recommended for:

- **NMS-Free Edge Deployment:** Applications requiring consistent, low-latency inference without the complexity of Non-Maximum Suppression post-processing.
- **CPU-only deployment** — Benchmark the exported ONNX model on your target processor with the thread count you plan to use.
- **Small Object Detection:** Challenging scenarios like [aerial drone imagery](https://docs.ultralytics.com/datasets/detect/visdrone) or IoT sensor analysis where ProgLoss and STAL improve accuracy on small objects.

## Exploring Other Architectures

YOLO26 is the recommended starting point, but earlier models remain useful. [YOLO11](https://platform.ultralytics.com/ultralytics/yolo11) is still fully supported and a good fit for existing systems built on it; see the [RT-DETR vs YOLO11 comparison](https://docs.ultralytics.com/compare/rtdetr-vs-yolo11) for details. For older architectures, the [EfficientDet vs YOLO26 comparison](https://docs.ultralytics.com/compare/efficientdet-vs-yolo26) shows how far [object detection architectures](https://www.ultralytics.com/glossary/object-detection-architectures) have progressed.

## Final Thoughts

Both RTDETRv2 and YOLO26 advance real-time object detection. For teams prioritizing a smooth path to production, a small memory footprint, and broad task support, **Ultralytics YOLO26** is the recommended choice. Its optional NMS-free inference, fast CPU speeds, and the Ultralytics ecosystem help vision AI projects scale, whether they run on a cloud server or a resource-limited [Raspberry Pi](https://docs.ultralytics.com/guides/raspberry-pi).
