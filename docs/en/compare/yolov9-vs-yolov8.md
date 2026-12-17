---
title: YOLOv9 vs YOLOv8 Comparison
comments: true
description: Compare YOLOv9 and Ultralytics YOLOv8 for object detection, from PGI and GELAN versus anchor-free C2f designs to COCO mAP, TensorRT speed, and use cases.
keywords: YOLOv9, YOLOv8, object detection, computer vision, YOLO comparison, deep learning, machine learning, Ultralytics models, AI models, real-time detection
---

# YOLOv9 vs YOLOv8

The landscape of real-time computer vision has evolved quickly over the last few years, with each new model improving what is possible on edge devices and cloud servers alike. When comparing the newer [YOLOv9 architecture](https://docs.ultralytics.com/models/yolov9) to the popular [Ultralytics YOLOv8](https://platform.ultralytics.com/ultralytics/yolov8) framework, developers often face a choice between novel gradient-path research and a battle-tested, production-ready ecosystem.

This guide compares the two models, analyzing their architectural innovations, performance metrics, and ideal deployment scenarios to help you choose the right model for your next artificial intelligence project.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv9", "YOLOv8"]'></canvas>

## Technical Specifications and Authorship

Understanding the lineage of these models provides essential context for their respective design choices.

**YOLOv9**
Authored by Chien-Yao Wang and Hong-Yuan Mark Liao at the Institute of Information Science, Academia Sinica, Taiwan, YOLOv9 was released on February 21, 2024. The core research focuses on solving the information bottleneck in deep neural networks. You can explore the original [YOLOv9 research paper](https://arxiv.org/abs/2402.13616) on arXiv or view the source code in the [official YOLOv9 GitHub repository](https://github.com/WongKinYiu/yolov9).

[Learn more about YOLOv9](https://docs.ultralytics.com/models/yolov9){ .md-button }

**Ultralytics YOLOv8**
Developed by Glenn Jocher, Ayush Chaurasia, and Jing Qiu at Ultralytics, YOLOv8 launched on January 10, 2023. It established itself as an industry standard for versatility, offering a unified API for a wide variety of vision tasks. The source code is maintained within the main [Ultralytics GitHub repository](https://github.com/ultralytics/ultralytics), ensuring continuous updates and long-term stability.

[Learn more about YOLOv8](https://platform.ultralytics.com/ultralytics/yolov8){ .md-button }

## Architectural Innovations

### YOLOv9: Programmable Gradient Information

The defining feature of YOLOv9 is its introduction of **Programmable Gradient Information (PGI)** and the Generalized Efficient Layer Aggregation Network (GELAN). As [convolutional neural networks](https://www.ultralytics.com/glossary/convolutional-neural-network-cnn) become deeper, they typically lose crucial feature information during the feed-forward process. PGI addresses this information bottleneck by retaining accurate gradients used to update weights, supporting reliable feature extraction. This architecture maximizes parameter efficiency, allowing YOLOv9 to achieve high accuracy with fewer Floating Point Operations (FLOPs).

### YOLOv8: The Versatile Workhorse

YOLOv8 introduced a streamlined [anchor-free](https://www.ultralytics.com/glossary/anchor-free-detectors) detection mechanism, which reduces the number of box predictions and speeds up [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) during post-processing. Its C2f module (Cross-Stage Partial Bottleneck with two convolutions) improves gradient flow across the network compared to older models. More importantly, YOLOv8 was designed with **versatility** in mind, natively supporting [object detection](https://docs.ultralytics.com/tasks/detect), [instance segmentation](https://docs.ultralytics.com/tasks/segment), [image classification](https://docs.ultralytics.com/tasks/classify), [pose estimation](https://docs.ultralytics.com/tasks/pose), and [oriented bounding box (OBB)](https://docs.ultralytics.com/tasks/obb) extraction out of the box.

!!! tip "Ecosystem Integration"

    While YOLOv9 offers strong raw detection metrics, integrating it natively into complex pipelines can be challenging. Using YOLOv9 through the Ultralytics framework bridges this gap, providing access to Ultralytics export and deployment tools.

## Performance Balance and Benchmarks

The trade-off between speed and accuracy is the most critical factor when deploying vision models. Below is a detailed comparison of model sizes, latency, and mean Average Precision (mAP) evaluated on the standard [COCO dataset](https://cocodataset.org/).

| Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------------------------------------------------------------------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| YOLOv9t                                                                | 640                         | 38.3                              | 11.19                                        | 0.767                                               | **2.0**                  | **7.7**                 |
| YOLOv9s                                                                | 640                         | 46.8                              | 23.50                                        | 0.890                                               | 7.2                      | 26.7                    |
| YOLOv9m                                                                | 640                         | 51.4                              | 60.96                                        | 1.107                                               | 20.1                     | 76.8                    |
| YOLOv9c                                                                | 640                         | 53.0                              | 73.07                                        | 1.188                                               | 25.5                     | 102.8                   |
| YOLOv9e                                                                | 640                         | **55.6**                          | 174.56                                       | 2.459                                               | 58.1                     | 192.5                   |
|                                                                        |                             |                                   |                                              |                                                     |                          |                         |
| [YOLOv8n](https://platform.ultralytics.com/ultralytics/yolov8/yolov8n) | 640                         | 37.3                              | **9.54**                                     | **0.328**                                           | 3.2                      | 8.7                     |
| [YOLOv8s](https://platform.ultralytics.com/ultralytics/yolov8/yolov8s) | 640                         | 44.9                              | 20.86                                        | 0.492                                               | 11.2                     | 28.6                    |
| [YOLOv8m](https://platform.ultralytics.com/ultralytics/yolov8/yolov8m) | 640                         | 50.2                              | 52.42                                        | 0.836                                               | 25.9                     | 78.9                    |
| [YOLOv8l](https://platform.ultralytics.com/ultralytics/yolov8/yolov8l) | 640                         | 52.9                              | 101.19                                       | 1.295                                               | 43.7                     | 165.1                   |
| [YOLOv8x](https://platform.ultralytics.com/ultralytics/yolov8/yolov8x) | 640                         | 53.9                              | 164.01                                       | 1.744                                               | 68.2                     | 257.8                   |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded.

YOLOv9c reaches 53.0 mAP at 1.188 ms per image on the RTX PRO 6000. YOLOv8l reaches 52.9 mAP at 1.295 ms per image.

On the RTX PRO 6000, the fastest variants are YOLOv8n (0.328 ms) and YOLOv9t (0.767 ms).

## The Ultralytics Ecosystem Advantage

Use the same dataset split and training settings for YOLOv9t and YOLOv8n. Both use the same Python API for training, [data augmentation](https://docs.ultralytics.com/guides/yolo-data-augmentation), and [ONNX](https://onnx.ai/) export.

### Training Code Example

Run this example with `yolov8n.pt`, then use `yolov9t.pt` to repeat it. COCO8 is a small sample for checking the workflow. Use your own validation set to choose a model.

```python
from ultralytics import YOLO

# Use "yolov9t.pt" for the second run with the same settings
model = YOLO("yolov8n.pt")

# Train the model on your custom dataset
results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

# Validate the model's performance metrics
metrics = model.val()

# Export to ONNX for production deployment
model.export(format="onnx")
```

## Use Cases and Recommendations

Choosing between YOLOv9 and YOLOv8 depends on your specific project requirements, deployment constraints, and ecosystem preferences.

### YOLOv9 Use Cases

- **Information Bottleneck Research:** Academic projects studying Programmable Gradient Information (PGI) and Generalized Efficient Layer Aggregation Network (GELAN) architectures.
- **Gradient Flow Optimization Studies:** Research focused on understanding and mitigating information loss in deep network layers during training.
- **High-Accuracy Detection Benchmarking:** Scenarios where YOLOv9's strong COCO benchmark performance is needed as a reference point for architectural comparisons.

### When to Choose YOLOv8

YOLOv8 is recommended for:

- **Versatile Multi-Task Deployment:** Projects requiring a proven model for detection, segmentation, classification, and pose estimation within the Ultralytics ecosystem.
- **Established Production Systems:** Existing production environments already built on the YOLOv8 architecture with stable, well-tested deployment pipelines.
- **Broad Community and Ecosystem Support:** Applications benefiting from YOLOv8's extensive tutorials, third-party integrations, and active community resources.

### When to Choose Ultralytics (YOLO26)

For most new projects, [Ultralytics YOLO26](https://platform.ultralytics.com/ultralytics/yolo26) offers the best combination of performance and developer experience:

- **NMS-Free Edge Deployment:** Applications requiring consistent, low-latency inference without the complexity of Non-Maximum Suppression post-processing.
- **CPU-only deployment** — Benchmark the exported ONNX model on your target processor with the thread count you plan to use.
- **Small Object Detection:** Challenging scenarios like [aerial drone imagery](https://docs.ultralytics.com/datasets/detect/visdrone) or IoT sensor analysis where ProgLoss and STAL improve accuracy on tiny objects.

## Looking Forward: The Arrival of YOLO26

While YOLOv8 and YOLOv9 are both capable, the computer vision landscape moves quickly. For modern deployments, Ultralytics recommends **Ultralytics YOLO26**, released in January 2026.

YOLO26 changes how object detectors run in production. It features a native **End-to-End NMS-Free Design** (optional via `nms=False`), [eliminating NMS post-processing](https://www.ultralytics.com/blog/why-ultralytics-yolo26-removes-nms-and-how-that-changes-deployment) latency and its variability. To better support edge and low-power hardware, YOLO26 features **DFL Removal** (Distribution Focal Loss), simplifying mobile exports.

For training, YOLO26 uses the **MuSGD Optimizer**, a hybrid of SGD and Muon that brings LLM-inspired training stability to vision tasks and speeds up convergence. YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).

[Learn more about YOLO26](https://platform.ultralytics.com/ultralytics/yolo26){ .md-button }

!!! info "Alternative Architectures"

    Depending on your hardware constraints, you may also be interested in comparing these models with [Ultralytics YOLO11](https://platform.ultralytics.com/ultralytics/yolo11) for balanced general-purpose tasks, or exploring transformer-based models like [RT-DETR](https://docs.ultralytics.com/models/rtdetr) for specialized high-fidelity research.

## Real-World Applications and Use Cases

The choice between YOLOv8 and YOLOv9 largely depends on your project constraints and target hardware.

- **Healthcare and Medical Imaging:** When every pixel counts, such as in [tumor detection systems](https://www.ultralytics.com/blog/using-yolo11-for-tumor-detection-in-medical-imaging), YOLOv9's GELAN architecture helps preserve fine-grained details, which can reduce false negatives in critical diagnoses.
- **Retail and Inventory Analytics:** For [smart supermarket systems](https://www.ultralytics.com/solutions/computer-vision-in-retail) tracking densely packed shelves, YOLOv9 provides the necessary mAP to separate overlapping items reliably.
- **Smart Cities and Traffic Monitoring:** In fast-paced [logistics and traffic management](https://www.ultralytics.com/solutions/computer-vision-in-logistics), the low latency and proven robustness of YOLOv8 make it well suited to tracking vehicles across multiple camera streams simultaneously.
- **Edge Deployments:** If you are deploying to constrained devices like a [Raspberry Pi](https://docs.ultralytics.com/guides/raspberry-pi) or [mobile hardware](https://docs.ultralytics.com/integrations/litert), the efficient C2f blocks of YOLOv8 (and the CPU optimizations of YOLO26) provide a smoother, battery-friendly inference pipeline.
