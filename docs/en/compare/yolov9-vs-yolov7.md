---
title: YOLOv9 vs YOLOv7 Comparison
comments: true
description: Compare YOLOv9 and YOLOv7 for object detection, from PGI and GELAN versus E-ELAN and bag-of-freebies to COCO mAP, parameter efficiency, speed, and use cases.
keywords: YOLOv9, YOLOv7, object detection, AI models, technical comparison, neural networks, deep learning, Ultralytics, real-time detection, performance metrics
---

# YOLOv9 vs YOLOv7

The evolution of real-time [object detection](https://www.ultralytics.com/glossary/object-detection) has been driven by a continuous effort to balance computational efficiency with high accuracy. Two landmark architectures in this journey are YOLOv9 and YOLOv7, both developed by researchers at the Institute of Information Science, Academia Sinica in Taiwan. While YOLOv7 introduced the trainable bag-of-freebies approach, the newer YOLOv9 tackles deep learning information bottlenecks head-on.

This technical comparison explores the architectural differences, [performance metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics), and ideal deployment scenarios for both models, helping ML engineers and researchers choose the right tool for their computer vision pipelines.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv9", "YOLOv7"]'></canvas>

## Performance and Metrics Comparison

When comparing these models, raw performance and efficiency are critical factors. The following table details the mean Average Precision (mAP) and computational requirements on the standard COCO dataset benchmark.

| Model   | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| YOLOv9t | 640                         | 38.3                              | **11.19**                                    | **0.767**                                           | **2.0**                  | **7.7**                 |
| YOLOv9s | 640                         | 46.8                              | 23.50                                        | 0.890                                               | 7.2                      | 26.7                    |
| YOLOv9m | 640                         | 51.4                              | 60.96                                        | 1.107                                               | 20.1                     | 76.8                    |
| YOLOv9c | 640                         | 53.0                              | 73.07                                        | 1.188                                               | 25.5                     | 102.8                   |
| YOLOv9e | 640                         | **55.6**                          | 174.56                                       | 2.459                                               | 58.1                     | 192.5                   |
|         |                             |                                   |                                              |                                                     |                          |                         |
| YOLOv7l | 640                         | 51.4                              | 69.16                                        | 1.074                                               | 36.9                     | 104.7                   |
| YOLOv7x | 640                         | 53.1                              | 125.26                                       | 1.610                                               | 71.3                     | 189.9                   |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded.

!!! tip "Performance Balance"

    Notice how YOLOv9c achieves roughly the same accuracy (53.0 mAP) as YOLOv7x (53.1 mAP) while using about 64% fewer parameters (25.5M vs 71.3M) and roughly half the FLOPs (102.8B vs 189.9B), showing how much modern architectures have improved the accuracy-efficiency balance.

## YOLOv9: Solving the Information Bottleneck

Introduced in early 2024, YOLOv9 changed how deep neural networks retain information throughout their layers.

- **Authors:** Chien-Yao Wang and Hong-Yuan Mark Liao
- **Organization:** [Institute of Information Science, Academia Sinica](https://www.iis.sinica.edu.tw/en/index.html)
- **Date:** February 21, 2024
- **Resources:** [arXiv Paper](https://arxiv.org/abs/2402.13616) | [GitHub Repository](https://github.com/WongKinYiu/yolov9)

### Architecture Innovations

YOLOv9 introduces the Generalized Efficient Layer Aggregation Network (GELAN) and Programmable Gradient Information (PGI). GELAN combines the strengths of CSPNet and ELAN to optimize parameter efficiency and computational cost, delivering high accuracy with a lower parameter count. PGI is an auxiliary supervision framework designed to prevent data loss in deep networks, generating reliable gradients for updating weights during the training process.

### Strengths and Limitations

The main strength of YOLOv9 is its ability to extract subtle features without heavy computational overhead, making it well suited to tasks requiring high feature fidelity, like [medical image analysis](https://www.ultralytics.com/glossary/medical-image-analysis). However, the complex PGI structure during training can make custom architectural modifications more challenging for beginners compared to more unified frameworks.

[Learn more about YOLOv9](https://docs.ultralytics.com/models/yolov9){ .md-button }

## YOLOv7: The Bag-of-Freebies Pioneer

Released in 2022, YOLOv7 set a new benchmark for real-time detection, introducing structural innovations that significantly improved [real-time inference](https://www.ultralytics.com/glossary/real-time-inference) speeds.

- **Authors:** Chien-Yao Wang, Alexey Bochkovskiy, and Hong-Yuan Mark Liao
- **Organization:** [Institute of Information Science, Academia Sinica](https://www.iis.sinica.edu.tw/en/index.html)
- **Date:** July 6, 2022
- **Resources:** [arXiv Paper](https://arxiv.org/abs/2207.02696) | [GitHub Repository](https://github.com/WongKinYiu/yolov7)

### Architecture Innovations

YOLOv7's core contribution is the Extended Efficient Layer Aggregation Network (E-ELAN). This architecture enables the model to learn more diverse features continuously. Additionally, YOLOv7 employs "trainable bag-of-freebies"—techniques like planned re-parameterized convolutions and dynamic label assignment. These methods improve the model's accuracy during training without adding inference costs during deployment.

### Strengths and Limitations

YOLOv7 is highly optimized for real-time edge processing and remains a staple in legacy systems and older [CUDA environments](https://developer.nvidia.com/cuda/toolkit). Its primary limitation today is its larger parameter size compared to newer models. As shown in the performance table, achieving top-tier accuracy requires the larger YOLOv7x model, which demands substantially more GPU memory than equivalent modern architectures.

[Learn more about YOLOv7](https://docs.ultralytics.com/models/yolov7){ .md-button }

## The Ultralytics Advantage: Streamlined Deployment

While the original research repositories for YOLOv9 and YOLOv7 provide excellent academic foundations, deploying these models in production environments can be complex. Integrating YOLOv9 through the `ultralytics` package (YOLOv7 is supported only via exported ONNX or TensorRT models) makes deployment much easier.

With [Ultralytics Platform](https://platform.ultralytics.com), developers benefit from a well-maintained ecosystem featuring an intuitive Python API, active community support, and robust [experiment tracking](https://www.ultralytics.com/glossary/experiment-tracking).

### Future-Proofing with YOLO26

If you are starting a new computer vision project, Ultralytics recommends **[YOLO26](https://platform.ultralytics.com/ultralytics/yolo26)**, released in January 2026, over both YOLOv9 and YOLOv7. YOLO26 brings several advancements:

- **End-to-End NMS-Free Design:** An optional one-to-one head (`nms=False`) skips [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) post-processing, reducing deployment complexity and latency.
- **CPU inference** — YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).
- **MuSGD Optimizer:** A hybrid of SGD and Muon inspired by LLM training, delivering stable convergence and shorter training time.
- **DFL Removal:** Simplified model export by removing Distribution Focal Loss, enhancing compatibility with low-power mobile devices.
- **ProgLoss + STAL:** Progressive Loss and Small-Target-Aware Label Assignment (STAL) improve small-object detection, which benefits [aerial imagery](https://docs.ultralytics.com/datasets/detect/visdrone) and surveillance.

Other popular alternatives within the ecosystem include [Ultralytics YOLOv8](https://platform.ultralytics.com/ultralytics/yolov8) and [YOLO11](https://platform.ultralytics.com/ultralytics/yolo11), both of which support multiple tasks like [instance segmentation](https://docs.ultralytics.com/tasks/segment) and [pose estimation](https://docs.ultralytics.com/tasks/pose).

### Implementation Example

Training and exporting YOLOv9 or YOLO26 is simple with the unified API, as the code below shows.

```python
from ultralytics import YOLO

# Initialize YOLOv9 or the recommended YOLO26 model
model = YOLO("yolov9c.pt")  # Swap with "yolo26n.pt" for faster edge performance

# Train on a custom dataset with built-in data augmentation
results = model.train(data="coco8.yaml", epochs=100, imgsz=640, batch=16, device=0)

# Export the trained model to ONNX format for deployment
model.export(format="onnx")
```

!!! note "Memory Requirements"

    When training on consumer-grade hardware, memory efficiency is crucial. Ultralytics implementations of YOLOv9 and YOLO26 are optimized to reduce VRAM use, unlike transformer-based models (such as RT-DETR), which often require much more memory during training.

## Real-World Applications and Ideal Use Cases

Choosing between these architectures often comes down to the specific constraints of your production environment.

**When to use YOLOv9:**
YOLOv9 excels in environments where retaining fine detail is necessary. Its robust feature extraction makes it well suited to [retail analytics](https://www.ultralytics.com/solutions/computer-vision-in-retail) to count densely packed products on shelves or for agricultural applications where identifying early-stage crop disease on small leaves is critical.

**When to use YOLOv7:**
If your YOLOv7 deployment uses a specialized accelerator such as the [Google Coral Edge TPU](https://developers.google.com/coral), verify that the compiler supports the model's operators before comparing inference speed.

**When to use YOLO26 (Recommended):**
For any modern deployment—from autonomous drones to smart city [traffic management](https://www.ultralytics.com/blog/optimizingtraffic-management-with-ultralytics-yolo11)—YOLO26 is the stronger choice. Its NMS-free architecture provides more predictable inference times, which matters for safety-critical robotics, and its accuracy exceeds both YOLOv9 and YOLOv7 at comparable sizes.
