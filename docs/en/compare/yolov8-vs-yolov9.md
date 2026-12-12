---
title: YOLOv8 vs YOLOv9 Comparison
comments: true
description: Compare Ultralytics YOLOv8 and YOLOv9 for object detection, from C2f and decoupled heads versus PGI and GELAN to COCO mAP, TensorRT speed, and use cases.
keywords: YOLOv8, YOLOv9, object detection, model comparison, Ultralytics, performance metrics, real-time AI, computer vision, YOLO series
---

# YOLOv8 vs YOLOv9

The evolution of real-time object detection has been characterized by a constant push for better accuracy, lower latency, and improved hardware utilization. Two major milestones in this journey are [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8) and [YOLOv9](https://docs.ultralytics.com/models/yolov9). While both models represent state-of-the-art capabilities in [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv), they cater to different deployment needs, architectural philosophies, and developer ecosystems.

This guide breaks down the technical differences, architectural innovations, and practical deployment considerations to help you choose the right model for your next artificial intelligence project.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv8", "YOLOv9"]'></canvas>

## Model Lineage and Core Philosophies

Before looking at the metrics, it helps to understand the origins and primary design goals behind each model.

### Ultralytics YOLOv8: The Versatile Ecosystem Standard

Released by the team at [Ultralytics](https://www.ultralytics.com/about), YOLOv8 was designed not just as a standalone object detector, but as a unified, multi-task framework. It prioritizes a smooth developer experience, low memory requirements, and broad hardware compatibility.

- **Authors:** Glenn Jocher, Ayush Chaurasia, and Jing Qiu
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2023-01-10
- **GitHub:** [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Documentation:** [YOLOv8 Docs](https://docs.ultralytics.com/models/yolov8)

[Learn more about YOLOv8](https://platform.ultralytics.com/ultralytics/yolov8){ .md-button }

### YOLOv9: Programmable Gradient Information

Developed independently by researchers at Academia Sinica, YOLOv9 focuses heavily on architectural theory, specifically addressing the information bottleneck phenomenon in deep neural networks.

- **Authors:** Chien-Yao Wang and Hong-Yuan Mark Liao
- **Organization:** Institute of Information Science, Academia Sinica, Taiwan
- **Date:** 2024-02-21
- **arXiv:** [2402.13616](https://arxiv.org/abs/2402.13616)
- **GitHub:** [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9)

[Learn more about YOLOv9](https://docs.ultralytics.com/models/yolov9){ .md-button }

!!! tip "Enterprise Deployment"

    If you are planning a large-scale commercial deployment, consider exploring the [Ultralytics Platform](https://platform.ultralytics.com) for simplified cloud training, dataset management, and dedicated API endpoints.

## Architectural Deep Dive

The architectural choices in deep learning dictate how efficiently a model learns and how fast it runs on target hardware like an [NVIDIA Jetson](https://developer.nvidia.com/embedded-computing) or an [Intel CPU](https://www.intel.com/content/www/us/en/developer/topic-technology/artificial-intelligence/overview.html).

### YOLOv8 Architecture: C2f and Decoupled Heads

YOLOv8 introduced the **C2f module** (Cross-Stage Partial bottleneck with two convolutions), which replaced the older C3 module. This change improves gradient flow and allows the network to learn richer feature representations without heavily taxing [GPU memory](https://www.ultralytics.com/glossary/gpu-graphics-processing-unit).

YOLOv8 also uses an **[anchor-free](https://www.ultralytics.com/glossary/anchor-free-detectors)** design with a **decoupled head**. By processing classification and regression through separate pathways, the model converges faster during training and generalizes better to diverse [custom datasets](https://docs.ultralytics.com/datasets).

### YOLOv9 Architecture: PGI and GELAN

YOLOv9 introduces **Programmable Gradient Information (PGI)** and the **Generalized Efficient Layer Aggregation Network (GELAN)**. PGI ensures that crucial data is not lost as it passes through the network's layers, providing reliable gradients for weight updates. GELAN maximizes parameter efficiency, allowing the model to achieve high [accuracy](https://www.ultralytics.com/glossary/accuracy) while keeping FLOPs manageable.

However, YOLOv9's auxiliary reversible branches, used only during training, can make the training code more complex to customize than standard pipelines.

## Performance Metrics and Benchmarks

The table below provides a direct comparison of the models across different sizes. Performance is measured on the [MS COCO dataset](https://cocodataset.org/), a standard benchmark for object detection.

| Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Speed<br><sup>CPU ONNX<br>(ms)</sup> | Speed<br><sup>T4 TensorRT10<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------------------------------------------------------------------- | --------------------------- | --------------------------------- | ------------------------------------ | ----------------------------------------- | ------------------------ | ----------------------- |
| [YOLOv8n](https://platform.ultralytics.com/ultralytics/yolov8/yolov8n) | 640                         | 37.3                              | **80.4**                             | **1.47**                                  | 3.2                      | 8.7                     |
| [YOLOv8s](https://platform.ultralytics.com/ultralytics/yolov8/yolov8s) | 640                         | 44.9                              | 128.4                                | 2.66                                      | 11.2                     | 28.6                    |
| [YOLOv8m](https://platform.ultralytics.com/ultralytics/yolov8/yolov8m) | 640                         | 50.2                              | 234.7                                | 5.86                                      | 25.9                     | 78.9                    |
| [YOLOv8l](https://platform.ultralytics.com/ultralytics/yolov8/yolov8l) | 640                         | 52.9                              | 375.2                                | 9.06                                      | 43.7                     | 165.1                   |
| [YOLOv8x](https://platform.ultralytics.com/ultralytics/yolov8/yolov8x) | 640                         | 53.9                              | 479.1                                | 14.37                                     | 68.2                     | 257.8                   |
|                                                                        |                             |                                   |                                      |                                           |                          |                         |
| YOLOv9t                                                                | 640                         | 38.3                              | -                                    | 2.3                                       | **2.0**                  | **7.7**                 |
| YOLOv9s                                                                | 640                         | 46.8                              | -                                    | 3.54                                      | 7.2                      | 26.7                    |
| YOLOv9m                                                                | 640                         | 51.4                              | -                                    | 6.43                                      | 20.1                     | 76.8                    |
| YOLOv9c                                                                | 640                         | 53.0                              | -                                    | 7.16                                      | 25.5                     | 102.8                   |
| YOLOv9e                                                                | 640                         | **55.6**                          | -                                    | 16.77                                     | 58.1                     | 192.5                   |

_Note: Best values in each column are highlighted in **bold**._

### Analyzing the Trade-offs

YOLOv8 runs faster on the T4 in four of the five size pairs (n/t, s/s, m/m, l/c, x/e). Only YOLOv8l trails its counterpart at 9.06 ms per image compared with 7.16 ms for YOLOv9c. YOLOv9 has higher COCO mAP and fewer parameters in all five pairs.

For example, YOLOv9s reaches 46.8 [mAP](https://www.ultralytics.com/glossary/mean-average-precision-map) with 7.2M parameters, compared with 44.9 mAP and 11.2M for YOLOv8s. On a T4 with [TensorRT](https://docs.ultralytics.com/integrations/tensorrt), YOLOv8s takes 2.66 ms per image and YOLOv9s takes 3.54 ms. For a [Raspberry Pi](https://www.raspberrypi.org/) or mobile CPU, benchmark YOLOv8n, YOLOv8s, and YOLOv9t on the device using your target runtime, such as [ONNX](https://docs.ultralytics.com/integrations/onnx) Runtime.

## Training Efficiency and Ecosystem Integration

For a training comparison, keep the dataset split, image size, batch size, and epoch count fixed.

### The Ultralytics Advantage: Ease of Use

Run the example with `yolov8s.pt`, then change the checkpoint to [`yolov9s.pt`](https://docs.ultralytics.com/models/yolov9) for a second run. Both checkpoints load directly in the Ultralytics package and use the same training API.

The Ultralytics Python API handles data augmentation and multi-GPU training. Compare runs with [Ultralytics Platform logging](https://docs.ultralytics.com/platform/train/cloud-training#remote-training) or [Weights & Biases](https://docs.ultralytics.com/integrations/weights-biases).

```python
from ultralytics import YOLO

# Load a pre-trained YOLOv8 small model
model = YOLO("yolov8s.pt")

# Train the model efficiently on custom data
results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

# Optional FP16 export on a machine with an NVIDIA GPU and TensorRT
model.export(format="engine", quantize=16)  # TensorRT export
```

Use COCO8 to check that training and validation run. Compare accuracy on a representative validation split and measure inference latency on the target device.

### Task Versatility

Both families support detection and [instance segmentation](https://docs.ultralytics.com/tasks/segment). YOLOv8 also provides checkpoints for [Image Classification](https://docs.ultralytics.com/tasks/classify), [Pose Estimation](https://docs.ultralytics.com/tasks/pose), and [Oriented Bounding Boxes (OBB)](https://docs.ultralytics.com/tasks/obb). Using a single framework for multiple tasks reduces software complexity and maintenance overhead.

!!! note "Looking Forward"

    If you are starting a new project, you might also want to evaluate [Ultralytics YOLO11](https://platform.ultralytics.com/ultralytics/yolo11) or [YOLO26](https://platform.ultralytics.com/ultralytics/yolo26), the current recommended model, which offers optional end-to-end NMS-free inference.

## Real-World Use Cases

How do these models fare in production?

### Autonomous Drones and Robotics

For robotics requiring rapid obstacle avoidance, **YOLOv8** is the preferred choice. The low latency of `YOLOv8n` helps autonomous systems react to their environments in real time and avoid collisions. Native export to [OpenVINO](https://docs.ultralytics.com/integrations/openvino) and CoreML makes it straightforward to deploy on the low-power chips typical of commercial drones.

### High-Resolution Defect Detection

In specialized manufacturing settings where detecting microscopic anomalies is critical and offline processing is acceptable, **YOLOv9** can be effective. The PGI architecture helps the network retain the fine-grained visual details necessary to identify hairline cracks or PCB soldering errors.

### Smart Retail and Security Analytics

For tracking customers across store aisles or managing [automated checkout systems](https://www.ultralytics.com/solutions/computer-vision-in-retail), **YOLOv8** provides the best balance. Its ability to simultaneously run detection and [multi-object tracking](https://docs.ultralytics.com/modes/track) using standard algorithms like BoT-SORT makes it a robust solution for multi-camera retail deployments.

## Use Cases and Recommendations

Choosing between YOLOv8 and YOLOv9 depends on your specific project requirements, deployment constraints, and ecosystem preferences.

### When to Choose YOLOv8

YOLOv8 is a strong choice for:

- **Versatile Multi-Task Deployment:** Projects requiring a proven model for [detection](https://docs.ultralytics.com/tasks/detect), segmentation, classification, and pose estimation within the Ultralytics ecosystem.
- **Established Production Systems:** Existing production environments already built on the YOLOv8 architecture with stable, well-tested deployment pipelines.
- **Broad Community and Ecosystem Support:** Applications benefiting from YOLOv8's extensive tutorials, third-party integrations, and active community resources.

### When to Choose YOLOv9

YOLOv9 is recommended for:

- **Information Bottleneck Research:** Academic projects studying Programmable Gradient Information (PGI) and Generalized Efficient Layer Aggregation Network (GELAN) architectures.
- **Gradient Flow Optimization Studies:** Research focused on understanding and mitigating information loss in deep network layers during training.
- **High-Accuracy Detection Benchmarking:** Scenarios where YOLOv9's strong COCO benchmark performance is needed as a reference point for architectural comparisons.

### When to Choose Ultralytics (YOLO26)

For most new projects, Ultralytics YOLO26 offers the best combination of performance and developer experience:

- **NMS-Free Edge Deployment:** Applications requiring consistent, low-latency inference without the complexity of [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) post-processing.
- **CPU-Only Environments:** Devices without dedicated GPU acceleration, where YOLO26n's up to 43% faster CPU inference than YOLO11n provides a decisive advantage.
- **Small Object Detection:** Challenging scenarios like [aerial drone imagery](https://docs.ultralytics.com/datasets/detect/visdrone) or IoT sensor analysis where ProgLoss and STAL improve accuracy on tiny objects.

## The Next Evolution: YOLO26

While YOLOv8 and YOLOv9 are capable models, the AI landscape moves rapidly. For new projects, **YOLO26**, released in January 2026, builds on the strengths of these previous generations.

YOLO26 introduces an optional **end-to-end NMS-free design** (`nms=False`), which [eliminates NMS post-processing](https://www.ultralytics.com/blog/why-ultralytics-yolo26-removes-nms-and-how-that-changes-deployment), making deployment simpler and latency more predictable. With the **MuSGD Optimizer**, **ProgLoss + STAL** (Progressive Loss and Small-Target-Aware Label Assignment), and **DFL Removal** (Distribution Focal Loss removed for simplified export and better edge/low-power device compatibility), YOLO26n achieves up to **43% faster CPU inference** than YOLO11n while improving small-object detection. For edge computing projects, YOLO26 is the recommended starting point.

In summary, while YOLOv9 offers valuable architectural research and excellent peak accuracy, **Ultralytics YOLOv8** remains a practical, well-supported, and versatile choice for most computer vision engineers aiming to ship reliable software quickly.
