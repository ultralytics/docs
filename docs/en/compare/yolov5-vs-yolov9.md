---
title: YOLOv5 vs YOLOv9 Comparison
comments: true
description: Compare YOLOv5 and YOLOv9 for real-time object detection, covering PGI and GELAN vs CSPNet, COCO benchmarks, training workflows, and use cases.
keywords: YOLOv5, YOLOv9, object detection, model comparison, performance metrics, real-time detection, computer vision, Ultralytics, machine learning
---

# YOLOv5 vs YOLOv9

The landscape of [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) and real-time object detection has advanced considerably over the past few years. Navigating the choice between established, battle-tested models and newer research architectures is a common challenge for machine learning engineers. This guide provides a comprehensive technical comparison between two highly influential models in the YOLO family: **YOLOv5** and **YOLOv9**.

Whether you are deploying to constrained edge devices, researching high-fidelity feature extraction, or building complex [object detection](https://docs.ultralytics.com/tasks/detect) pipelines, understanding the architectural differences, performance metrics, and ecosystem support of these models is important.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv5", "YOLOv9"]'></canvas>

## Model Overviews

Before diving into the architectural comparisons, it is helpful to understand the origins and primary objectives of each model.

### Ultralytics YOLOv5

Developed by Glenn Jocher and released by [Ultralytics](https://www.ultralytics.com) on June 26, 2020, YOLOv5 changed how developers interacted with vision models. By fully embracing the [PyTorch](https://pytorch.org/) framework, YOLOv5 traded the complex compilation steps of earlier Darknet-based models for an intuitive, Python-first user experience.

- **Author:** Glenn Jocher
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2020-06-26
- **GitHub:** [YOLOv5 Repository](https://github.com/ultralytics/yolov5)
- **Docs:** [YOLOv5 Documentation](https://docs.ultralytics.com/models/yolov5)

YOLOv5 is known for its **Ease of Use** and stable performance across diverse hardware environments. It supports not just detection, but also [instance segmentation](https://docs.ultralytics.com/tasks/segment) and [image classification](https://docs.ultralytics.com/tasks/classify).

[Learn more about YOLOv5](https://platform.ultralytics.com/ultralytics/yolov5){ .md-button }

### YOLOv9

Introduced by Chien-Yao Wang and Hong-Yuan Mark Liao from the Institute of Information Science at Academia Sinica, Taiwan, YOLOv9 focuses heavily on architectural theory to mitigate information bottleneck issues in deep neural networks.

- **Authors:** Chien-Yao Wang and Hong-Yuan Mark Liao
- **Organization:** Institute of Information Science, Academia Sinica, Taiwan
- **Date:** 2024-02-21
- **arXiv:** [2402.13616](https://arxiv.org/abs/2402.13616)
- **GitHub:** [YOLOv9 Repository](https://github.com/WongKinYiu/yolov9)
- **Docs:** [YOLOv9 Documentation](https://docs.ultralytics.com/models/yolov9)

The core of YOLOv9 relies on two major theoretical innovations: Programmable Gradient Information (PGI) and the Generalized Efficient Layer Aggregation Network (GELAN). These concepts help the model retain critical spatial features through deep network layers.

[Learn more about YOLOv9](https://docs.ultralytics.com/models/yolov9){ .md-button }

!!! tip "Future-Proof Your Deployments"

    While YOLOv5 and YOLOv9 are powerful, the newer [YOLO26](https://platform.ultralytics.com/ultralytics/yolo26) offers a strong balance of speed and accuracy. YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).

## Architectural and Technical Differences

Understanding what powers these vision models under the hood is vital for optimizing [model deployment](https://docs.ultralytics.com/guides/model-deployment-options) strategies.

### Feature Extraction and Information Retention

YOLOv5 utilizes a Cross Stage Partial Network (CSPNet) backbone, which effectively reduces computation overhead while maintaining accurate gradient flow during backpropagation. This design is highly optimized for traditional [GPU operations](https://www.ultralytics.com/glossary/gpu-graphics-processing-unit) and ensures lower memory requirements during training compared to heavy transformer alternatives.

YOLOv9 introduces GELAN, a generic architecture that extends CSPNet principles. Coupled with PGI—an auxiliary reversible branch—YOLOv9 helps deep layers retain the semantic information needed to compute reliable gradients. This allows YOLOv9 to achieve high [accuracy](https://www.ultralytics.com/glossary/accuracy), particularly on smaller objects.

### Memory Requirements and Training Efficiency

When it comes to training efficiency, YOLOv5 remains strong. The well-maintained [Ultralytics ecosystem](https://docs.ultralytics.com) ensures that YOLOv5 models consume significantly less CUDA memory, allowing researchers to maximize [batch sizes](https://www.ultralytics.com/glossary/batch-size) on consumer-grade GPUs. While YOLOv9 achieves excellent parameter efficiency (high accuracy relative to its size), its training process can be more resource-intensive if not utilizing optimized frameworks. Fortunately, integrating YOLOv9 into the Ultralytics API brings it closer to parity with YOLOv5's streamlined resource management.

## Performance and Metrics

The table below compares their performance on the COCO dataset, including mAP (Mean Average Precision), inference speed, and parameter counts.

| Model   | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| YOLOv5n | 640                         | 28.0                              | **4.53**                                     | **0.266**                                           | **1.9**                  | **4.5**                 |
| YOLOv5s | 640                         | 37.4                              | 11.02                                        | 0.367                                               | 7.2                      | 16.5                    |
| YOLOv5m | 640                         | 45.4                              | 30.16                                        | 0.674                                               | 21.2                     | 49.0                    |
| YOLOv5l | 640                         | 49.0                              | 63.42                                        | 1.104                                               | 46.5                     | 109.1                   |
| YOLOv5x | 640                         | 50.7                              | 123.80                                       | 1.688                                               | 86.7                     | 205.7                   |
|         |                             |                                   |                                              |                                                     |                          |                         |
| YOLOv9t | 640                         | 38.3                              | 11.19                                        | 0.767                                               | 2.0                      | 7.7                     |
| YOLOv9s | 640                         | 46.8                              | 23.50                                        | 0.890                                               | 7.2                      | 26.7                    |
| YOLOv9m | 640                         | 51.4                              | 60.96                                        | 1.107                                               | 20.1                     | 76.8                    |
| YOLOv9c | 640                         | 53.0                              | 73.07                                        | 1.188                                               | 25.5                     | 102.8                   |
| YOLOv9e | 640                         | **55.6**                          | 174.56                                       | 2.459                                               | 58.1                     | 192.5                   |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded.

YOLOv5n reaches 28.0 mAP at 0.266 ms per image on the RTX PRO 6000. YOLOv9t reaches 38.3 mAP at 0.767 ms per image.

## Training Methodologies and Ease of Use

The table compares the original anchor-based YOLOv5s and YOLOv9s, both with 7.2M parameters. The Ultralytics package uses the anchor-free [YOLOv5su](https://docs.ultralytics.com/models/yolov5#performance-metrics) with 9.1M parameters. Benchmark that checkpoint separately on your target device.

### The Ultralytics Advantage

Both small detectors use the same [Ultralytics Python API](https://docs.ultralytics.com/usage/python) for training and export. Change only the checkpoint name to repeat the run with YOLOv5su.

```python
from ultralytics import YOLO

# Repeat with "yolov5su.pt"
model = YOLO("yolov9s.pt")
model.train(data="coco8.yaml", epochs=1, imgsz=640, batch=2)
model.export(format="onnx")
```

One epoch on COCO8 checks the workflow. For an accuracy comparison, train longer on your dataset with the same image size, training budget, and validation split. Track training metrics with [Ultralytics Platform logging](https://docs.ultralytics.com/platform/train/cloud-training#remote-training) or [Weights & Biases](https://docs.ultralytics.com/integrations/weights-biases).

YOLOv5u supports detection only. For [instance segmentation](https://docs.ultralytics.com/tasks/segment), use `yolov9c-seg.pt` or `yolov9e-seg.pt`. For [pose estimation](https://docs.ultralytics.com/tasks/pose) or [oriented bounding boxes (OBB)](https://docs.ultralytics.com/tasks/obb), use `yolo26n-pose.pt` or `yolo26n-obb.pt`, respectively.

## Ideal Use Cases and Real-World Applications

Choosing between these architectures depends largely on the constraints of your hardware and the precision required by your application domain.

### When to Choose YOLOv5

YOLOv5 is a mature model that suits deployments prioritizing stability, low memory footprints, and broad export compatibility.

- **Mobile Deployments:** Exporting YOLOv5 to [LiteRT](https://docs.ultralytics.com/integrations/litert) or CoreML for on-device inference on older smartphones is straightforward.
- **Legacy Edge Hardware:** For devices like the Raspberry Pi or early generation NVIDIA Jetson Nanos, the straightforward convolutions of YOLOv5 help maintain consistent frame rates for applications like [smart parking management](https://docs.ultralytics.com/guides/parking-management).
- **Rapid Prototyping:** The extensive availability of community tutorials, custom [pretrained weights](https://www.ultralytics.com/glossary/model-weights), and broad dataset compatibility makes it the fastest way to validate a proof-of-concept.

### YOLOv9 Use Cases

- **Aerial and Satellite Imagery:** For drone-based [agricultural monitoring](https://www.ultralytics.com/solutions/computer-vision-in-agriculture), compare recall on small objects at the flight altitudes used in the field.
- **Medical Imaging Diagnostics:** When detecting minute anomalies or lesions in high-resolution scans, the accurate gradient flow of GELAN provides a necessary edge in recall.
- **High-End Retail Analytics:** Tracking overlapping products on dense shelves benefits from YOLOv9's stronger feature retention.

## Expanding Your Horizons

While comparing YOLOv5 and YOLOv9 offers a clear view of how architectures have evolved from 2020 to 2024, the field continues to move quickly. For developers who want the latest performance, the [YOLO26 models](https://platform.ultralytics.com/ultralytics/yolo26) are the recommended choice. By offering a native **End-to-End NMS-Free Design** (`nms=False`) as an alternative to traditional Non-Maximum Suppression and utilizing the advanced **MuSGD Optimizer**, YOLO26 bridges the gap between research-level accuracy and production-level speed. Use the CPU column to compare inference time at the listed input resolution. Additionally, **ProgLoss + STAL** pairs a progressive loss with small-target-aware label assignment for notable improvements in small-object recognition, critical for IoT, robotics, and aerial imagery.

You might also be interested in comparing these architectures against other models, such as [YOLOv5 vs RT-DETR](https://docs.ultralytics.com/compare/yolov5-vs-rtdetr) or [YOLOv5 vs YOLO11](https://docs.ultralytics.com/compare/yolov5-vs-yolo11). The unified Ultralytics framework keeps your development pipeline consistent whichever model you choose.
