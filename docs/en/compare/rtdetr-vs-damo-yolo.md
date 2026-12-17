---
title: RTDETRv2 vs DAMO-YOLO Comparison
comments: true
description: "RTDETRv2 vs DAMO-YOLO: compare an NMS-free real-time detection transformer with a NAS-designed CNN on COCO mAP, RTX PRO 6000 latency, parameters, and use cases."
keywords: RTDETRv2, DAMO-YOLO, object detection, model comparison, Ultralytics, computer vision, real-time detection, AI models, deep learning
---

# RTDETRv2 vs DAMO-YOLO

Computer vision keeps evolving as researchers and engineers build models that balance speed, accuracy, and efficiency. Two prominent architectures in this space are RTDETRv2, developed by Baidu, and DAMO-YOLO, created by Alibaba Group. Both models advance real-time [object detection](https://www.ultralytics.com/glossary/object-detection), yet they adopt fundamentally different architectural philosophies.

This technical comparison covers their architectures, training methods, and real-world deployment capabilities. It also explains how these models compare with the broader ecosystem, particularly the [Ultralytics Platform](https://platform.ultralytics.com) and the [YOLO26](https://platform.ultralytics.com/ultralytics/yolo26) model family.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["RTDETRv2", "DAMO-YOLO"]'></canvas>

## Architectural Innovations

Understanding the core mechanics of these models is crucial for machine learning engineers tasked with selecting the right tool for production environments.

### RTDETRv2: The Transformer Approach

Building on the success of the original RT-DETR, RTDETRv2 utilizes a hybrid encoder and a [transformer decoder](https://arxiv.org/abs/1706.03762). This design allows the model to process global context effectively, making it very good at distinguishing between overlapping objects in dense scenes. The most significant advantage of this architecture is its native [NMS-free (Non-Maximum Suppression)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) design. By eliminating the NMS post-processing step, RTDETRv2 streamlines the inference pipeline and ensures more stable latency across varying hardware configurations.

### DAMO-YOLO: Advancing CNN Efficiency

DAMO-YOLO, on the other hand, remains rooted in the CNN-based YOLO lineage but introduces several notable enhancements. It uses Neural Architecture Search ([NAS](https://www.ultralytics.com/glossary/neural-architecture-search-nas)) to optimize its backbone for feature extraction efficiency. It also incorporates an efficient RepGFPN (Reparameterized Generalized Feature Pyramid Network) and a ZeroHead design, alongside AlignedOTA and [knowledge distillation](https://www.ultralytics.com/glossary/knowledge-distillation) techniques. These innovations allow DAMO-YOLO to achieve rapid inference speeds while maintaining a competitive mAP<sup>val</sup><sub>50-95</sub> score.

!!! note "Architectural Divergence"

    While RTDETRv2 focuses on leveraging attention mechanisms for global feature understanding without NMS, DAMO-YOLO maximizes traditional CNN efficiency through NAS and advanced distillation, requiring standard post-processing but offering distinct speed advantages on certain hardware.

## Performance and Metrics Comparison

When evaluating models for deployment, [performance metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics) such as mean Average Precision (mAP), inference speed, and parameter count are paramount. The table below compares the two model families.

| Model      | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| RTDETRv2-s | 640                         | 48.1                              | 45.25                                        | 0.770                                               | 20                       | 60                      |
| RTDETRv2-m | 640                         | 51.9                              | 69.75                                        | 1.065                                               | 36                       | 100                     |
| RTDETRv2-l | 640                         | 53.4                              | 97.84                                        | 1.416                                               | 42                       | 136                     |
| RTDETRv2-x | 640                         | **54.3**                          | 156.33                                       | 1.999                                               | 76                       | 259                     |
|            |                             |                                   |                                              |                                                     |                          |                         |
| DAMO-YOLOt | 640                         | 42.0                              | **15.84**                                    | **0.452**                                           | **8.5**                  | **18.1**                |
| DAMO-YOLOs | 640                         | 46.0                              | 27.06                                        | 0.616                                               | 16.3                     | 37.8                    |
| DAMO-YOLOm | 640                         | 49.2                              | 39.82                                        | 0.937                                               | 28.2                     | 61.8                    |
| DAMO-YOLOl | 640                         | 50.8                              | 59.50                                        | 1.301                                               | 42.1                     | 97.3                    |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded.

### Analysis of Results

As seen in the table, the **RTDETRv2-x** achieves the highest accuracy with an mAP<sup>val</sup><sub>50-95</sub> of 54.3, showing the strength of the transformer architecture on challenging benchmarks like the [COCO dataset](https://docs.ultralytics.com/datasets/detect/coco). However, this comes at the cost of significantly higher parameters (76M) and FLOPs.

**DAMO-YOLOt** (Tiny), by contrast, is very lightweight, requiring only 8.5M parameters, making it a fast option for environments where CUDA memory is severely restricted. DAMO-YOLO generally provides a favorable trade-off between speed and accuracy for legacy edge devices.

## Ecosystem, Usability, and The Ultralytics Advantage

While independent repositories like the official RT-DETR and DAMO-YOLO GitHub projects offer the raw code to train these models, integrating them into production pipelines often requires extensive boilerplate code and manual optimization.

This is where the [Ultralytics ecosystem](https://www.ultralytics.com) greatly simplifies the developer experience. Ultralytics integrates transformer detectors like the original [RT-DETR](https://docs.ultralytics.com/models/rtdetr) directly into its unified API, allowing users to train, validate, and export models with a single line of code. Ultralytics models are also known for their low memory requirements during training compared to heavy transformer-based standalone repositories.

### Code Example: Integration

Here is how to run inference with the Ultralytics Python library. The API remains consistent whether you are using a transformer model or a modern CNN.

```python
from ultralytics import RTDETR, YOLO

# Load an RT-DETR model for complex scene understanding
model_rtdetr = RTDETR("rtdetr-l.pt")

# Load the latest Ultralytics YOLO26 model
model_yolo26 = YOLO("yolo26n.pt")

# Run inference on a sample image
results_rtdetr = model_rtdetr("https://ultralytics.com/images/bus.jpg")
results_yolo = model_yolo26("https://ultralytics.com/images/bus.jpg")

# Display the results
results_yolo[0].show()
```

!!! tip "Exporting Models for Production"

    Using the Ultralytics API, you can [export your trained models](https://docs.ultralytics.com/modes/export) to formats like TensorRT, ONNX, or CoreML with a simple command such as `model.export(format="engine")`, greatly reducing deployment friction.

## Ideal Use Cases

Choosing between these architectures depends on your specific project requirements:

- **RTDETRv2** performs best in server-side processing where VRAM is abundant. Its global context awareness suits [medical imaging](https://www.ultralytics.com/glossary/medical-image-analysis) and dense crowd analysis where occlusions are frequent.
- **DAMO-YOLO** is highly suitable for [embedded IoT applications](https://en.wikipedia.org/wiki/Internet_of_things) and fast-moving industrial inspection lines where low parameter counts and high FPS are strict requirements.

## The Future: Ultralytics YOLO26

While both RTDETRv2 and DAMO-YOLO have their merits, the field of computer vision advances rapidly. For new projects, the latest **Ultralytics YOLO26** combines speed, accuracy, and developer experience.

YOLO26 adopts an [End-to-End NMS-Free Design](https://docs.ultralytics.com/guides/end2end-detection), capturing the primary benefit of transformers without their heavy computational overhead. It incorporates the **MuSGD Optimizer**, inspired by [Large Language Model](https://www.ultralytics.com/glossary/large-language-model-llm) training, for stable, fast convergence. YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms). **[ProgLoss + STAL](https://www.ultralytics.com/blog/how-ultralytics-yolo26-trains-smarter-with-progloss-stal-and-musgd)** (Progressive Loss and small-target-aware label assignment) also yields notable improvements in small-object recognition, critical for IoT, robotics, and aerial imagery.

Unlike models limited strictly to bounding boxes, the YOLO26 family supports tasks ranging from [instance segmentation](https://docs.ultralytics.com/tasks/segment) and [pose estimation](https://docs.ultralytics.com/tasks/pose) to [oriented bounding boxes (OBB)](https://docs.ultralytics.com/tasks/obb), all managed through the Ultralytics Platform.

[Explore YOLO26 on Platform](https://platform.ultralytics.com/ultralytics/yolo26){ .md-button }

## Model Details and References

### RTDETRv2

- **Authors:** Wenyu Lv, Yian Zhao, Qinyao Chang, Kui Huang, Guanzhong Wang, and Yi Liu
- **Organization:** [Baidu](https://www.baidu.com/)
- **Date:** 2024-07-24
- **arXiv:** [2407.17140](https://arxiv.org/abs/2407.17140)
- **GitHub:** [RT-DETR Repository](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch)

### DAMO-YOLO

- **Authors:** Xianzhe Xu, Yiqi Jiang, Weihua Chen, Yilun Huang, Yuan Zhang, and Xiuyu Sun
- **Organization:** [Alibaba Group](https://www.alibabagroup.com/)
- **Date:** 2022-11-23
- **arXiv:** [2211.15444v2](https://arxiv.org/abs/2211.15444v2)
- **GitHub:** [DAMO-YOLO Repository](https://github.com/tinyvision/DAMO-YOLO)

For other comparisons, see the guides on [RTDETRv2 vs. YOLO11](https://docs.ultralytics.com/compare/rtdetr-vs-yolo11) or [DAMO-YOLO vs. YOLOv8](https://docs.ultralytics.com/compare/damo-yolo-vs-yolov8) to see how these models perform against previous generations of the Ultralytics family.
