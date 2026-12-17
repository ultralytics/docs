---
title: YOLOv8 vs RTDETRv2 Comparison
comments: true
description: Compare Ultralytics YOLOv8 and Baidu RTDETRv2 for object detection, from CNN versus transformer designs to COCO mAP, RTX PRO 6000 speed, training memory, and use cases.
keywords: YOLOv8, RTDETRv2, object detection, model comparison, performance metrics, real-time detection, transformer-based models, computer vision, Ultralytics
---

# YOLOv8 vs RTDETRv2

The landscape of computer vision is constantly evolving, with new architectures expanding what is possible in real-time object detection. Two prominent models that have garnered significant attention are Ultralytics YOLOv8 and Baidu's RTDETRv2. This guide provides a technical comparison of the two models, exploring their architectures, performance metrics, and ideal deployment scenarios.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv8", "RTDETRv2"]'></canvas>

## YOLOv8 Overview

Ultralytics YOLOv8 is a major milestone in the YOLO (You Only Look Once) family of models, combining speed, accuracy, and ease of use across a wide variety of tasks.

**Key Characteristics:**

- **Authors:** Glenn Jocher, Ayush Chaurasia, and Jing Qiu
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** January 10, 2023
- **GitHub:** [Ultralytics Repository](https://github.com/ultralytics/ultralytics)
- **Docs:** [YOLOv8 Documentation](https://docs.ultralytics.com/models/yolov8)

### Architecture and Strengths

YOLOv8 introduces a streamlined architecture that optimizes both feature extraction and bounding box regression. It is an [anchor-free detector](https://www.ultralytics.com/glossary/anchor-free-detectors), which simplifies the prediction head and reduces the number of hyperparameter tweaks required during training. This gives YOLOv8 a strong balance between inference speed and [mean average precision (mAP)](https://docs.ultralytics.com/guides/yolo-performance-metrics), making it well suited for real-world deployment on both edge devices and cloud servers.

YOLOv8 also has lower [memory requirements](https://docs.ultralytics.com/guides/model-training-tips) during training than transformer-based architectures, so developers can train models on standard consumer GPUs without running out of memory.

### Versatility

One of the defining strengths of YOLOv8 is its native versatility. While many models focus solely on bounding boxes, YOLOv8 provides out-of-the-box support for [object detection](https://docs.ultralytics.com/tasks/detect), [instance segmentation](https://docs.ultralytics.com/tasks/segment), [image classification](https://docs.ultralytics.com/tasks/classify), [pose estimation](https://docs.ultralytics.com/tasks/pose), and [oriented bounding box (OBB)](https://docs.ultralytics.com/tasks/obb) detection.

[Learn more about YOLOv8](https://platform.ultralytics.com/ultralytics/yolov8){ .md-button }

## RTDETRv2 Overview

RTDETRv2 (Real-Time Detection Transformer version 2) builds on the original [RT-DETR](https://docs.ultralytics.com/models/rtdetr), aiming to bring the attention mechanisms of [Vision Transformers](https://www.ultralytics.com/glossary/vision-transformer-vit) to real-time object detection applications.

**Key Characteristics:**

- **Authors:** Wenyu Lv, Yian Zhao, Qinyao Chang, Kui Huang, Guanzhong Wang, and Yi Liu
- **Organization:** [Baidu](https://www.baidu.com/)
- **Date:** 2024-07-24
- **arXiv:** [2407.17140](https://arxiv.org/abs/2407.17140)
- **GitHub:** [RT-DETR Repository](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch)
- **Docs:** [RTDETRv2 README](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch#readme)

### Architecture and Strengths

RTDETRv2 uses a hybrid architecture that combines a Convolutional Neural Network (CNN) backbone with a transformer encoder-decoder structure. This allows the model to capture complex spatial relationships and global context through self-attention mechanisms. By utilizing a set of "bag-of-freebies" training strategies, RTDETRv2 achieves competitive mAP scores on standard benchmark datasets like the [COCO dataset](https://cocodataset.org/).

### Weaknesses

Despite its high accuracy, the transformer-based nature of RTDETRv2 introduces higher memory consumption and slower training times compared to pure CNN architectures. Transformers typically require more VRAM, making them challenging to train on resource-constrained hardware. Additionally, while RTDETRv2 is strong in detection, it lacks the multi-task support (such as segmentation and pose estimation) built into the Ultralytics ecosystem.

## Performance Comparison

When evaluating models for production, the trade-off between model size, inference speed, and accuracy is critical. The table below provides a direct comparison of YOLOv8 and RTDETRv2 variants.

| Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------------------------------------------------------------------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| [YOLOv8n](https://platform.ultralytics.com/ultralytics/yolov8/yolov8n) | 640                         | 37.3                              | **9.54**                                     | **0.328**                                           | **3.2**                  | **8.7**                 |
| [YOLOv8s](https://platform.ultralytics.com/ultralytics/yolov8/yolov8s) | 640                         | 44.9                              | 20.86                                        | 0.492                                               | 11.2                     | 28.6                    |
| [YOLOv8m](https://platform.ultralytics.com/ultralytics/yolov8/yolov8m) | 640                         | 50.2                              | 52.42                                        | 0.836                                               | 25.9                     | 78.9                    |
| [YOLOv8l](https://platform.ultralytics.com/ultralytics/yolov8/yolov8l) | 640                         | 52.9                              | 101.19                                       | 1.295                                               | 43.7                     | 165.1                   |
| [YOLOv8x](https://platform.ultralytics.com/ultralytics/yolov8/yolov8x) | 640                         | 53.9                              | 164.01                                       | 1.744                                               | 68.2                     | 257.8                   |
|                                                                        |                             |                                   |                                              |                                                     |                          |                         |
| RTDETRv2-s                                                             | 640                         | 48.1                              | 45.25                                        | 0.770                                               | 20                       | 60                      |
| RTDETRv2-m                                                             | 640                         | 51.9                              | 69.75                                        | 1.065                                               | 36                       | 100                     |
| RTDETRv2-l                                                             | 640                         | 53.4                              | 97.84                                        | 1.416                                               | 42                       | 136                     |
| RTDETRv2-x                                                             | 640                         | **54.3**                          | 156.33                                       | 1.999                                               | 76                       | 259                     |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded.

!!! note "Hardware and Metrics"

    Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded.

## Use Cases and Recommendations

Choosing between YOLOv8 and RT-DETR depends on your specific project requirements, deployment constraints, and ecosystem preferences.

### When to Choose YOLOv8

YOLOv8 is a strong choice for:

- **Versatile Multi-Task Deployment:** Projects requiring a proven model for detection, segmentation, classification, and pose estimation within the Ultralytics ecosystem.
- **Established Production Systems:** Existing production environments already built on the YOLOv8 architecture with stable, well-tested deployment pipelines.
- **Broad Community and Ecosystem Support:** Applications benefiting from YOLOv8's extensive tutorials, third-party integrations, and active community resources.

### RT-DETR Use Cases

- **Transformer-Based Detection Research:** Projects exploring attention mechanisms and transformer architectures for end-to-end object detection without [NMS](https://www.ultralytics.com/glossary/non-maximum-suppression-nms).
- **High-Accuracy Scenarios with Flexible Latency:** Applications where detection accuracy is the top priority and slightly higher inference latency is acceptable.
- **Large Object Detection:** Scenes with primarily medium-to-large objects where the global attention mechanism of transformers provides a natural advantage.

### When to Choose Ultralytics (YOLO26)

For most new projects, [Ultralytics YOLO26](https://platform.ultralytics.com/ultralytics/yolo26) offers the best combination of performance and developer experience:

- **NMS-Free Edge Deployment:** Applications requiring consistent, low-latency inference without the complexity of Non-Maximum Suppression post-processing.
- **CPU-only deployment** — Benchmark the exported ONNX model on your target processor with the thread count you plan to use.
- **Small Object Detection:** Challenging scenarios like [aerial drone imagery](https://docs.ultralytics.com/datasets/detect/visdrone) or IoT sensor analysis where ProgLoss and STAL improve accuracy on tiny objects.

## The Ultralytics Advantage

Choosing a model goes beyond raw metrics; the surrounding software ecosystem is crucial for developer productivity. The [Ultralytics ecosystem](https://docs.ultralytics.com/platform) is designed for ease of use, providing a unified Python API that simplifies the entire machine learning lifecycle.

From dataset management to distributed training, Ultralytics handles complex boilerplate code. Developers benefit from readily available pretrained weights and integrations with platforms like [Hugging Face](https://huggingface.co/) and experiment-monitoring tools. The ecosystem is actively developed, frequently updated, and backed by a large community.

Ultralytics YOLO models are also optimized for fast convergence and lower memory use during the [training process](https://docs.ultralytics.com/modes/train), which speeds up experimentation compared to transformer-based detectors like RTDETRv2.

## Looking Ahead: The Power of YOLO26

YOLOv8 remains a strong model, but for new projects Ultralytics recommends YOLO26, released in January 2026, which adds several improvements:

- **End-to-End NMS-Free Design:** YOLO26's optional one-to-one head (`nms=False`) [eliminates Non-Maximum Suppression (NMS) post-processing](https://www.ultralytics.com/blog/why-ultralytics-yolo26-removes-nms-and-how-that-changes-deployment), resulting in faster and more deterministic deployment workflows.
- **DFL Removal:** Removing Distribution Focal Loss streamlines the model for better edge and low-power device compatibility.
- **MuSGD Optimizer:** Inspired by LLM training, MuSGD (a hybrid of SGD and Muon) provides more stable training runs and faster convergence.
- **CPU inference** — YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).
- **ProgLoss + STAL:** Progressive Loss and Small-Target-Aware Label Assignment yield notable improvements in small-object recognition, which is critical for aerial imagery and robotics.

Other modern alternatives worth exploring within the Ultralytics suite include [YOLO11](https://platform.ultralytics.com/ultralytics/yolo11), which remains a solid option for existing projects, though YOLO26 is recommended for new deployments.

## Code Example: Training and Inference

The simplicity of the Ultralytics API means you can load, train, and deploy models in just a few lines of [Python](https://www.python.org/) code. Ensure you have [PyTorch](https://pytorch.org/get-started/locally/) installed before running the following example.

```python
from ultralytics import YOLO

# Load a pretrained YOLOv8 small model
model = YOLO("yolov8s.pt")

# Train the model on your custom dataset
# Memory efficient training allows for larger batch sizes
train_results = model.train(data="coco8.yaml", epochs=50, imgsz=640, batch=16)

# Run inference on a test image
results = model("https://ultralytics.com/images/bus.jpg")

# Display the results
results[0].show()

# Export for edge deployment
export_path = model.export(format="onnx")
```

!!! tip "Deployment Ready"

    Ultralytics supports single-command exports to numerous formats, including ONNX, TensorRT, and CoreML, simplifying [model deployment options](https://docs.ultralytics.com/guides/model-deployment-options) across varying hardware architectures.

## Conclusion

Both YOLOv8 and RTDETRv2 offer compelling capabilities for real-time object detection. RTDETRv2 shows how transformers capture global context, making it suitable for complex spatial reasoning tasks where inference speed and memory overhead are not the primary constraints.

For developers who prioritize a balance of speed, accuracy, and resource efficiency, however, Ultralytics YOLO models are the more practical choice. YOLOv8's lightweight design, ease of use, multi-task support, and active open-source ecosystem make it well suited to scalable production environments. For the best edge performance, YOLO26 adds NMS-free inference and faster CPU speeds.
