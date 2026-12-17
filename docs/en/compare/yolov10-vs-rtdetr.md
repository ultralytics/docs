---
title: YOLOv10 vs RTDETRv2 Comparison
comments: true
description: Compare YOLOv10 and RTDETRv2, two NMS-free real-time object detectors, covering CNN vs transformer design, COCO mAP, RTX PRO 6000 TensorRT latency, parameters, and FLOPs.
keywords: YOLOv10, RTDETRv2, object detection, model comparison, AI, computer vision, Ultralytics, real-time detection, transformer-based models, YOLO series
---

# YOLOv10 vs RTDETRv2

[Computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) moves quickly, and new architectures regularly raise the state of the art in real-time [object detection](https://www.ultralytics.com/glossary/object-detection). Two notable milestones are YOLOv10 and RTDETRv2. Both models remove a bottleneck in traditional detection pipelines by eliminating the need for [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) post-processing, but they approach this challenge with entirely different architectures.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv10", "RTDETRv2"]'></canvas>

This technical comparison analyzes their architectures, training methodologies, and ideal deployment scenarios to help developers and researchers choose the right tool for their next vision AI project.

## YOLOv10: NMS-Free Real-Time Detection

Developed by researchers at Tsinghua University, YOLOv10 focuses on architectural efficiency and the removal of post-processing bottlenecks. By introducing consistent dual assignments for NMS-free training, it achieves competitive accuracy with lower inference latency.

### Technical Specifications

- **Authors:** Ao Wang, Hui Chen, Lihao Liu, et al.
- **Organization:** [Tsinghua University](https://www.tsinghua.edu.cn/en/)
- **Date:** 2024-05-23
- **arXiv:** [YOLOv10 Paper](https://arxiv.org/abs/2405.14458)
- **GitHub:** [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10)
- **Docs:** [YOLOv10 Documentation](https://docs.ultralytics.com/models/yolov10)

### Architecture and Methodologies

YOLOv10's primary contribution is its holistic efficiency-accuracy driven model design. It optimizes various components from both perspectives, reducing computational overhead. The consistent dual assignments strategy allows the model to train without relying on NMS, which translates to a streamlined, end-to-end deployment pipeline. This is particularly beneficial when exporting models to edge formats like [ONNX](https://docs.ultralytics.com/integrations/onnx) or [TensorRT](https://docs.ultralytics.com/integrations/tensorrt), where post-processing operations can introduce unexpected latency.

### Strengths and Weaknesses

The model offers strong speed-accuracy trade-offs, especially in the smaller variants (N and S). Its low latency makes it well suited to high-speed edge environments. However, while YOLOv10 excels at raw detection speed, it remains a specialized detection-only model. Teams requiring [instance segmentation](https://docs.ultralytics.com/tasks/segment) or [pose estimation](https://docs.ultralytics.com/tasks/pose) will need to look towards more versatile frameworks.

[Learn more about YOLOv10](https://docs.ultralytics.com/models/yolov10){ .md-button }

## RTDETRv2: Refining the Detection Transformer

Building upon the original Real-Time Detection Transformer, RTDETRv2 incorporates a "bag of freebies" to improve upon its baseline, showcasing that transformers can compete with CNNs in real-time scenarios.

### Technical Specifications

- **Authors:** Wenyu Lv, Yian Zhao, Qinyao Chang, Kui Huang, Guanzhong Wang, and Yi Liu
- **Organization:** [Baidu](https://www.baidu.com/)
- **Date:** 2024-07-24
- **arXiv:** [RTDETRv2 Paper](https://arxiv.org/abs/2407.17140)
- **GitHub:** [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch)
- **Docs:** [RTDETRv2 README](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch#readme)

### Architecture and Methodologies

RTDETRv2 uses a hybrid architecture, combining a convolutional neural network (CNN) backbone for visual feature extraction with a transformer encoder-decoder for scene-level understanding. The transformer's self-attention mechanism allows the model to view the image globally, making it effective at handling complex scenes, overlapping objects, and dense crowds.

### Strengths and Weaknesses

The transformer architecture provides excellent accuracy, particularly on larger parameter scales, and natively outputs final detections without NMS. However, this comes at a cost. Transformer models traditionally require more CUDA memory during training and can be slower to converge compared to pure CNN architectures. While RTDETRv2 has improved inference speeds, it generally consumes more memory than lightweight YOLO variants.

## Performance Comparison

Evaluating the performance metrics provides a clearer picture of where each model excels. The following table highlights their capabilities on the [COCO dataset](https://docs.ultralytics.com/datasets/detect/coco):

| Model      | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| YOLOv10n   | 640                         | 38.5                              | **9.08**                                     | **0.433**                                           | **2.3**                  | **6.7**                 |
| YOLOv10s   | 640                         | 46.3                              | 17.32                                        | 0.575                                               | 7.2                      | 21.6                    |
| YOLOv10m   | 640                         | 51.1                              | 41.81                                        | 0.952                                               | 15.4                     | 59.1                    |
| YOLOv10b   | 640                         | 52.5                              | 64.40                                        | 1.089                                               | 19.1                     | 92.0                    |
| YOLOv10l   | 640                         | 53.2                              | 83.23                                        | 1.303                                               | 24.4                     | 120.3                   |
| YOLOv10x   | 640                         | **54.4**                          | 119.55                                       | 1.705                                               | 29.5                     | 160.4                   |
|            |                             |                                   |                                              |                                                     |                          |                         |
| RTDETRv2-s | 640                         | 48.1                              | 45.25                                        | 0.770                                               | 20                       | 60                      |
| RTDETRv2-m | 640                         | 51.9                              | 69.75                                        | 1.065                                               | 36                       | 100                     |
| RTDETRv2-l | 640                         | 53.4                              | 97.84                                        | 1.416                                               | 42                       | 136                     |
| RTDETRv2-x | 640                         | 54.3                              | 156.33                                       | 1.999                                               | 76                       | 259                     |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded. YOLOv10 uses its NMS-free head.

YOLOv10x reaches 54.4 mAP at 1.705 ms per image on the RTX PRO 6000. RTDETRv2-x reaches 54.3 mAP at 1.999 ms per image.

## Use Cases and Recommendations

Choosing between YOLOv10 and RT-DETR depends on your specific project requirements, deployment constraints, and ecosystem preferences.

### YOLOv10 Use Cases

- **NMS-Free Real-Time Detection:** Applications that benefit from end-to-end detection without Non-Maximum Suppression, reducing deployment complexity.
- **Balanced Speed-Accuracy Tradeoffs:** Projects requiring a strong balance between inference speed and detection accuracy across various model scales.
- **Consistent-Latency Applications:** Deployment scenarios where predictable inference times are critical, such as [robotics](https://www.ultralytics.com/glossary/robotics) or autonomous systems.

### RT-DETR Use Cases

- **Transformer-Based Detection Research:** Projects exploring attention mechanisms and transformer architectures for end-to-end object detection without NMS.
- **High-Accuracy Scenarios with Flexible Latency:** Applications where detection accuracy is the top priority and slightly higher inference latency is acceptable.
- **Large Object Detection:** Scenes with primarily medium-to-large objects where the global attention mechanism of transformers provides a natural advantage.

### When to Choose Ultralytics (YOLO26)

For most new projects, [Ultralytics YOLO26](https://platform.ultralytics.com/ultralytics/yolo26) offers the best combination of performance and developer experience:

- **NMS-Free Edge Deployment:** Applications requiring consistent, low-latency inference without the complexity of Non-Maximum Suppression post-processing.
- **CPU-only deployment** — Benchmark the exported ONNX model on your target processor with the thread count you plan to use.
- **Small Object Detection:** Challenging scenarios like [aerial drone imagery](https://docs.ultralytics.com/datasets/detect/visdrone) or IoT sensor analysis where ProgLoss and STAL improve accuracy on small objects.

## The Ultralytics Advantage: Ecosystem and Innovation

YOLOv10 and RTDETRv2 are both capable detectors, but choosing a model is often about the surrounding software ecosystem. [Ultralytics Platform](https://platform.ultralytics.com) provides a unified interface that hides much of the complexity of deep learning workflows.

### The New Standard: Ultralytics YOLO26

For developers seeking the best performance, Ultralytics YOLO26 brings together recent architectural advances. Released in January 2026, YOLO26 inherits YOLOv10's end-to-end NMS-free design as an optional head (`nms=False`), eliminating NMS post-processing for faster, simpler deployment.

!!! tip "Why Choose YOLO26?"

    YOLO26 brings large language model (LLM) training methods to computer vision via the **MuSGD Optimizer** (a hybrid of SGD and Muon), resulting in more stable training and faster convergence. YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).

Furthermore, YOLO26 introduces **ProgLoss + STAL** for notable improvements in small-object recognition, and unlike the detection-only YOLOv10, it supports [object detection](https://docs.ultralytics.com/tasks/detect), instance segmentation, semantic segmentation, depth estimation, image classification, pose estimation, and [oriented bounding boxes (OBB)](https://docs.ultralytics.com/tasks/obb), with task-specific improvements like a semantic segmentation loss and Residual Log-Likelihood Estimation (RLE) for pose. The removal of Distribution Focal Loss (DFL) also simplifies export and improves low-power device compatibility.

[Learn more about YOLO26](https://platform.ultralytics.com/ultralytics/yolo26){ .md-button }

### Ease of Use and Training Efficiency

Whether you are working with earlier models like [Ultralytics YOLO11](https://platform.ultralytics.com/ultralytics/yolo11) or the newer YOLO26, the Python API keeps training memory usage low and workflows short. The same API also runs YOLOv10 and RT-DETR:

```python
from ultralytics import RTDETR, YOLO

# Train the end-to-end YOLOv10 model
model_yolo = YOLO("yolov10n.pt")
model_yolo.train(data="coco8.yaml", epochs=100, imgsz=640)

# Alternatively, evaluate RTDETR within the same API
model_rtdetr = RTDETR("rtdetr-l.pt")
results = model_rtdetr.predict("https://ultralytics.com/images/bus.jpg")
```

The well-maintained ecosystem provides tools for easy [hyperparameter tuning](https://docs.ultralytics.com/guides/hyperparameter-tuning) and integrates with experiment tracking tools and [model deployment options](https://docs.ultralytics.com/guides/model-deployment-options).

## Conclusion

Both YOLOv10 and RTDETRv2 are important milestones in NMS-free object detection. RTDETRv2 proves that transformers can achieve real-time latency with excellent global context comprehension, albeit with higher memory requirements. YOLOv10 provides an efficient, fast CNN alternative tailored for resource-constrained detection tasks.

For balanced performance, multi-task versatility, and a mature ecosystem, we recommend **Ultralytics YOLO26**. It combines the architectural ideas of its predecessors with user-friendly tooling that simplifies deploying vision AI.
