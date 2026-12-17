---
title: YOLOv9 vs YOLOv10 Comparison
comments: true
description: Compare YOLOv9 and YOLOv10 for object detection, from PGI and GELAN versus NMS-free consistent dual assignments to COCO mAP, RTX PRO 6000 latency, and use cases.
keywords: YOLOv9, YOLOv10, object detection, Ultralytics, computer vision, model comparison, AI models, deep learning, efficiency, accuracy, real-time
---

# YOLOv9 vs YOLOv10

The landscape of real-time computer vision has advanced rapidly as researchers continue to improve the performance-efficiency trade-off. In the evolution of state-of-the-art vision models, **YOLOv9** and **YOLOv10** are two important milestones. Released in early 2024, both models introduced significant architectural changes to address long-standing challenges in deep neural networks, from information bottlenecks to post-processing latency.

This technical comparison explores their architectures, performance metrics, and ideal deployment scenarios to help you choose the right [object detection](https://docs.ultralytics.com/tasks/detect) model.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv9", "YOLOv10"]'></canvas>

## Model Origins and Architecture

Understanding the lineage and theoretical foundations of these models is crucial for selecting the right architecture for your specific [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) project.

### YOLOv9: Mastering Information Flow

Introduced on February 21, 2024, YOLOv9 tackles the theoretical issue of information loss as data passes through deep neural networks.

- **Authors:** Chien-Yao Wang and Hong-Yuan Mark Liao
- **Organization:** [Institute of Information Science, Academia Sinica, Taiwan](https://www.iis.sinica.edu.tw/en/index.html)
- **Reference:** [YOLOv9 arXiv Paper](https://arxiv.org/abs/2402.13616)
- **Repository:** [YOLOv9 GitHub](https://github.com/WongKinYiu/yolov9)

YOLOv9 combines CSPNet and ELAN in its **Generalized Efficient Layer Aggregation Network (GELAN)**. **Programmable Gradient Information (PGI)** provides auxiliary supervision during training. For tasks such as [medical image analysis](https://www.ultralytics.com/glossary/medical-image-analysis), evaluate recall by object size.

[Learn more about YOLOv9](https://docs.ultralytics.com/models/yolov9){ .md-button }

### YOLOv10: Real-Time End-to-End Efficiency

Released shortly after on May 23, 2024, YOLOv10 simplifies the deployment pipeline by eliminating a well-known latency bottleneck in object detection: [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms).

- **Authors:** Ao Wang, Hui Chen, Lihao Liu, et al.
- **Organization:** [Tsinghua University](https://www.tsinghua.edu.cn/en/)
- **Reference:** [YOLOv10 arXiv Paper](https://arxiv.org/abs/2405.14458)
- **Repository:** [YOLOv10 GitHub](https://github.com/THU-MIG/yolov10)

YOLOv10 utilizes **consistent dual assignments** during training, allowing for a natively **NMS-free design**. This removes post-processing overhead during inference and reduces latency. Combined with a holistic efficiency-accuracy driven model design, YOLOv10 achieves a strong balance, lowering computational overhead (FLOPs) while maintaining competitive accuracy, which makes it attractive for [edge computing](https://www.ultralytics.com/glossary/edge-computing) applications.

[Learn more about YOLOv10](https://docs.ultralytics.com/models/yolov10){ .md-button }

## Performance and Metrics Comparison

When benchmarking these two model families on the standard MS COCO dataset, distinct trade-offs emerge between pure accuracy and inference latency.

| Model    | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| -------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| YOLOv9t  | 640                         | 38.3                              | 11.19                                        | 0.767                                               | **2.0**                  | 7.7                     |
| YOLOv9s  | 640                         | 46.8                              | 23.50                                        | 0.890                                               | 7.2                      | 26.7                    |
| YOLOv9m  | 640                         | 51.4                              | 60.96                                        | 1.107                                               | 20.1                     | 76.8                    |
| YOLOv9c  | 640                         | 53.0                              | 73.07                                        | 1.188                                               | 25.5                     | 102.8                   |
| YOLOv9e  | 640                         | **55.6**                          | 174.56                                       | 2.459                                               | 58.1                     | 192.5                   |
|          |                             |                                   |                                              |                                                     |                          |                         |
| YOLOv10n | 640                         | 38.5                              | **9.08**                                     | **0.433**                                           | 2.3                      | **6.7**                 |
| YOLOv10s | 640                         | 46.3                              | 17.32                                        | 0.575                                               | 7.2                      | 21.6                    |
| YOLOv10m | 640                         | 51.1                              | 41.81                                        | 0.952                                               | 15.4                     | 59.1                    |
| YOLOv10b | 640                         | 52.5                              | 64.40                                        | 1.089                                               | 19.1                     | 92.0                    |
| YOLOv10l | 640                         | 53.2                              | 83.23                                        | 1.303                                               | 24.4                     | 120.3                   |
| YOLOv10x | 640                         | 54.4                              | 119.55                                       | 1.705                                               | 29.5                     | 160.4                   |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded. YOLOv10 uses its NMS-free head.

### Analyzing the Data

1. **Latency vs. Accuracy:** YOLOv10s reaches 46.3 mAP at 0.575 ms per image on the RTX PRO 6000. YOLOv9s reaches 46.8 mAP at 0.890 ms per image.
2. **Accuracy:** YOLOv9e reaches 55.6% mAP.
3. **Efficiency:** YOLOv10 excels in [FLOPs efficiency](https://www.ultralytics.com/glossary/flops). This translates directly into lower power consumption, a crucial metric for battery-operated devices running vision AI models.

!!! tip "Deployment Tip"

    If you are deploying to CPUs or resource-constrained edge hardware like a Raspberry Pi, YOLOv10's NMS-free architecture will usually provide a smoother pipeline by eliminating variable-latency post-processing steps.

## The Ultralytics Advantage: Training and Ecosystem

While architectural differences are critical, the surrounding software ecosystem often determines a project's success. Both YOLOv9 and YOLOv10 are fully integrated into the [Ultralytics ecosystem](https://docs.ultralytics.com), providing a consistent developer experience.

### Ease of Use and Memory Efficiency

Unlike complex transformer-based architectures that can require large amounts of memory, Ultralytics YOLO models are designed for efficient [GPU memory](https://www.ultralytics.com/glossary/gpu-graphics-processing-unit) usage. This allows researchers to utilize larger [batch sizes](https://www.ultralytics.com/glossary/batch-size) on consumer-grade hardware, making state-of-the-art AI accessible.

The unified Python API handles the complexities of [data augmentation](https://docs.ultralytics.com/guides/yolo-data-augmentation) and [hyperparameter tuning](https://www.ultralytics.com/glossary/hyperparameter-tuning). You can switch between architectures by changing the weight file string.

```python
from ultralytics import YOLO

# Load a YOLOv10 model (Easily swap to "yolov9c.pt" for YOLOv9)
model = YOLO("yolov10n.pt")

# Train the model on the COCO8 dataset
results = model.train(data="coco8.yaml", epochs=50, imgsz=640, device=0)

# Validate the model's performance
metrics = model.val()

# Export the trained model to ONNX format for deployment
model.export(format="onnx")
```

Whether you need to log metrics to [MLflow](https://docs.ultralytics.com/integrations/mlflow) or export to [TensorRT](https://docs.ultralytics.com/integrations/tensorrt) for high-speed hardware deployment, the Ultralytics Python package handles it natively.

## Ideal Use Cases

Choosing between these models depends on your deployment constraints:

- **YOLOv9:** For [small object detection](https://www.ultralytics.com/blog/exploring-small-object-detection-with-ultralytics-yolo11), such as finding objects in aerial imagery or [detecting small tumors](https://www.ultralytics.com/blog/using-yolo11-for-tumor-detection-in-medical-imaging), compare recall at the smallest relevant object sizes.
- **YOLOv10:** Its NMS-free design removes a postprocessing step. For [real-time inference](https://www.ultralytics.com/blog/real-time-inferences-in-vision-ai-solutions-are-making-an-impact) in robotics, traffic monitoring, or [smart surveillance](https://www.ultralytics.com/blog/smart-surveillance-ultralytics-yolo11), measure the full time from frame capture to prediction.

## Future-Proofing: The Shift to YOLO26

While YOLOv8, YOLOv9, and YOLOv10 are excellent models, developers looking to build modern AI solutions should consider **[Ultralytics YOLO26](https://platform.ultralytics.com/ultralytics/yolo26)**, released in January 2026.

YOLO26 builds on previous generations, combining YOLOv10's NMS-free efficiency with higher accuracy than either model in this comparison.

### Key YOLO26 Innovations

- **End-to-End NMS-Free Design:** Building on the foundations laid by YOLOv10, YOLO26's optional one-to-one head (`nms=False`) skips NMS post-processing for simpler deployment.
- **MuSGD Optimizer:** A hybrid of SGD and Muon, bringing LLM training innovations to computer vision for stable training and fast convergence.
- **CPU inference** — YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).
- **DFL Removal:** Distribution Focal Loss was removed to simplify [model export](https://docs.ultralytics.com/modes/export) and boost low-power device compatibility.
- **ProgLoss + STAL:** Progressive Loss and Small-Target-Aware Label Assignment (STAL) improve small-object detection.

For researchers evaluating other architectures, [RT-DETR](https://docs.ultralytics.com/models/rtdetr) and [YOLO11](https://platform.ultralytics.com/ultralytics/yolo11) are also well-documented alternatives within the Ultralytics ecosystem. For versatility across all vision tasks, however, YOLO26 on [Ultralytics Platform](https://platform.ultralytics.com) is the recommended path for new projects.
