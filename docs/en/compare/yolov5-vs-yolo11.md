---
title: YOLOv5 vs YOLO11 Comparison
comments: true
description: Compare Ultralytics YOLOv5 and YOLO11 for object detection, covering architecture changes, COCO mAP, CPU and GPU speeds, code examples, and use cases.
keywords: YOLOv5, YOLO11, object detection, Ultralytics, YOLO comparison, performance metrics, computer vision, real-time detection, model architecture
---

# YOLOv5 vs YOLO11

When choosing the right computer vision architecture for a new project, understanding how state-of-the-art models have evolved is important. The progression from earlier architectures to modern unified frameworks highlights significant leaps in both algorithmic efficiency and developer experience. This guide provides a technical comparison between two widely used models developed by Ultralytics: YOLOv5 and its successor YOLO11.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv5", "YOLO11"]'></canvas>

## Introduction to the Models

Both of these architectures represent significant milestones in the field of real-time object detection, offering distinct advantages depending on your deployment environment and legacy requirements.

### YOLOv5: The Industry Workhorse

Released in the summer of 2020, YOLOv5 quickly became an industry standard due to its native [PyTorch](https://pytorch.org/) implementation, which lowered the barrier to entry for training and deployment. It moved away from the complex Darknet C frameworks of its predecessors, offering a Pythonic approach to model building.

- **Authors:** Glenn Jocher
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2020-06-26
- **GitHub:** [ultralytics/yolov5](https://github.com/ultralytics/yolov5)
- **Docs:** [YOLOv5 Documentation](https://docs.ultralytics.com/models/yolov5)

YOLOv5 established a strong baseline for ease of use and introduced powerful training methodologies, including mosaic data augmentation and auto-anchoring. It remains popular with researchers building upon a well-documented, heavily tested codebase.

[Learn more about YOLOv5](https://platform.ultralytics.com/ultralytics/yolov5){ .md-button }

### YOLO11: The Unified Vision Framework

Building upon years of feedback and architectural research, YOLO11 was introduced as a part of a unified framework capable of handling multiple vision tasks natively. Moving beyond just bounding boxes, it was designed from the ground up for maximum versatility and efficiency.

- **Authors:** Glenn Jocher and Jing Qiu
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2024-09-27
- **GitHub:** [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Docs:** [YOLO11 Documentation](https://docs.ultralytics.com/models/yolo11)

YOLO11 offers a streamlined user experience through the `ultralytics` Python package, boasting a simple API that unifies [object detection](https://docs.ultralytics.com/tasks/detect), instance segmentation, classification, pose estimation, and oriented bounding boxes (OBB). It achieves a highly favorable trade-off between speed and accuracy, making it ideal for diverse real-world deployment scenarios.

[Learn more about YOLO11](https://platform.ultralytics.com/ultralytics/yolo11){ .md-button }

!!! tip "Integrated Platform"

    Both models benefit from the well-maintained ecosystem provided by the [Ultralytics Platform](https://platform.ultralytics.com). This integrated environment simplifies dataset annotation, cloud training, and model export across various hardware targets.

## Performance and Metrics Comparison

A direct comparison of these models reveals how architectural refinements translate to tangible performance gains. The table below shows the mean Average Precision (mAP) evaluated on the [COCO dataset](https://cocodataset.org/), alongside CPU and GPU inference speeds and parameter counts.

| Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------------------------------------------------------------------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| YOLOv5n                                                                | 640                         | 28.0                              | **4.53**                                     | **0.266**                                           | **1.9**                  | **4.5**                 |
| YOLOv5s                                                                | 640                         | 37.4                              | **11.02**                                    | **0.367**                                           | **7.2**                  | **16.5**                |
| YOLOv5m                                                                | 640                         | 45.4                              | **30.16**                                    | **0.674**                                           | 21.2                     | **49.0**                |
| YOLOv5l                                                                | 640                         | 49.0                              | 63.42                                        | **1.104**                                           | 46.5                     | 109.1                   |
| YOLOv5x                                                                | 640                         | 50.7                              | **123.80**                                   | **1.688**                                           | 86.7                     | 205.7                   |
|                                                                        |                             |                                   |                                              |                                                     |                          |                         |
| [YOLO11n](https://platform.ultralytics.com/ultralytics/yolo11/yolo11n) | 640                         | **39.5**                          | 8.66                                         | 0.399                                               | 2.6                      | 6.5                     |
| [YOLO11s](https://platform.ultralytics.com/ultralytics/yolo11/yolo11s) | 640                         | **47.0**                          | 19.01                                        | 0.523                                               | 9.4                      | 21.6                    |
| [YOLO11m](https://platform.ultralytics.com/ultralytics/yolo11/yolo11m) | 640                         | **51.5**                          | 48.47                                        | 0.898                                               | **20.1**                 | 68.1                    |
| [YOLO11l](https://platform.ultralytics.com/ultralytics/yolo11/yolo11l) | 640                         | **53.4**                          | **60.03**                                    | 1.269                                               | **25.3**                 | **87.2**                |
| [YOLO11x](https://platform.ultralytics.com/ultralytics/yolo11/yolo11x) | 640                         | **54.7**                          | 127.95                                       | 1.854                                               | **56.9**                 | **195.3**               |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded.

### Analyzing the Results

The metrics highlight a clear improvement in the **performance balance** achieved by YOLO11. For instance, the YOLO11n (nano) model achieves a 39.5% mAP compared to YOLOv5n's 28.0%, an 11.5-point gain for only 0.7M additional parameters. YOLO11 also keeps memory requirements during training lower than transformer-based models, making it practical to train on consumer hardware and deploy on edge devices.

## Architectural Differences

The performance improvements in YOLO11 stem from several key architectural evolutions. While YOLOv5 utilized a standard CSPNet backbone with C3 modules, newer Ultralytics models introduced more efficient feature extraction blocks like C2f (YOLOv8) and C3k2 (YOLO11), which optimize gradient flow and reduce computational overhead.

YOLO11 also features a heavily refined head. Moving away from the anchor-based design of older models, newer Ultralytics architectures adopt an anchor-free approach. This reduces the number of box predictions, streamlining the post-processing pipeline and improving the model's ability to generalize across different scales and aspect ratios. Additionally, these models offer better [training efficiency](https://docs.ultralytics.com/guides/model-training-tips) and readily available pretrained weights that speed up convergence when fine-tuning on custom datasets.

## Implementation and Code Examples

One of the standout features of the Ultralytics ecosystem is its simplicity. While YOLOv5 popularized the use of `torch.hub` for quick inference, YOLO11 takes this a step further with the unified `ultralytics` Python package.

### Training with YOLO11

Loading, training, and validating a model requires minimal boilerplate code. The API provides sensible training defaults and handles checkpoints and logging automatically.

```python
from ultralytics import YOLO

# Load a pretrained YOLO11 model
model = YOLO("yolo11s.pt")

# Train on a custom dataset for 50 epochs
results = model.train(data="coco8.yaml", epochs=50, imgsz=640)

# Run fast inference and display results
predictions = model("https://ultralytics.com/images/bus.jpg")
predictions[0].show()

# Easily export the model to TensorRT for hardware acceleration
model.export(format="engine")
```

### Legacy Inference with YOLOv5

If you are maintaining an older pipeline, YOLOv5 integrates directly with PyTorch's native loading mechanism, making it easy to drop into existing inference scripts.

```python
import torch

# Load a custom or pretrained YOLOv5 model from PyTorch Hub
model = torch.hub.load("ultralytics/yolov5", "yolov5s")

# Perform inference on an image URL
results = model("https://ultralytics.com/images/zidane.jpg")

# Print prediction details to the console
results.print()
```

!!! info "Deployment Flexibility"

    Both models support extensive export formats. Whether you are targeting an [NVIDIA Jetson](https://developer.nvidia.com/embedded-computing) using [TensorRT](https://docs.ultralytics.com/integrations/tensorrt) or an iOS application using CoreML, the deployment process is thoroughly documented and supported by the community.

## Ideal Use Cases

Choosing between these models depends largely on your project's lifecycle stage and specific requirements.

### When to Choose YOLOv5

- **Maintaining Legacy Codebases:** If your production environment is heavily customized around the YOLOv5 repository structure or specific [hyperparameter evolution](https://docs.ultralytics.com/yolov5/tutorials/hyperparameter-evolution) techniques.
- **Academic Baselines:** When publishing research that requires direct benchmarking against established 2020-2022 computer vision standards.

### When to Choose YOLO11

- **Multi-Task Projects:** When your application requires a mix of tasks such as [pose estimation](https://docs.ultralytics.com/tasks/pose) and [instance segmentation](https://docs.ultralytics.com/tasks/segment) using a single, unified API.
- **Edge Deployments:** For [edge computing](https://www.ultralytics.com/glossary/edge-computing) scenarios where squeezing out maximum mAP for a given computational budget (FLOPs) is critical.
- **Commercial AI Solutions:** Ideal for enterprise applications in retail and security, with support from the [Ultralytics Platform](https://platform.ultralytics.com).

## The Next Generation: Ultralytics YOLO26

While YOLO11 offers a strong balance of speed and accuracy, the field evolves rapidly. For developers starting new projects today, Ultralytics recommends its latest model: **[Ultralytics YOLO26](https://platform.ultralytics.com/ultralytics/yolo26)**.

Released in January 2026, YOLO26 introduces several advancements designed for modern deployment needs:

- **End-to-End NMS-Free Design:** Building on the NMS-free training that YOLOv10 introduced to YOLO models, YOLO26 supports native end-to-end inference. Its optional one-to-one head (`nms=False`) removes the need for Non-Maximum Suppression (NMS) post-processing, simplifying deployment pipelines and reducing latency.
- **MuSGD Optimizer:** Inspired by LLM training innovations from models like Moonshot AI's Kimi K2, this hybrid of SGD and Muon provides more stable training and faster convergence.
- **Faster CPU Inference:** YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).
- **Advanced Training Methods:** The integration of ProgLoss and STAL yields notable improvements in small-object recognition, which is critical for drone analytics, IoT, and robotics.
- **Task-Specific Enhancements:** It introduces specialized optimizations, such as Residual Log-Likelihood Estimation (RLE) for Pose and specialized angle loss for [oriented bounding boxes](https://docs.ultralytics.com/tasks/obb), improving accuracy across supported tasks.

[Learn more about YOLO26](https://platform.ultralytics.com/ultralytics/yolo26){ .md-button }

For users interested in specialized architectures beyond standard object detection, you might also explore models like [RT-DETR](https://docs.ultralytics.com/models/rtdetr) for transformer-based detection, or [YOLO-World](https://docs.ultralytics.com/models/yolo-world) for open-vocabulary tracking and detection. These well-maintained tools help keep your computer vision pipelines efficient and scalable.
