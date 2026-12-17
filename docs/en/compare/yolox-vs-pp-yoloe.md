---
title: YOLOX vs PP-YOLOE+ Comparison
comments: true
description: Compare YOLOX and Baidu PP-YOLOE+, two anchor-free object detectors, covering decoupled heads, SimOTA and TAL label assignment, COCO mAP, and RTX PRO 6000 speed.
keywords: YOLOX, PP-YOLOE, object detection, anchor-free models, AI comparison, YOLO models, computer vision, performance metrics, YOLOX features, PP-YOLOE+ use cases
---

# YOLOX vs PP-YOLOE+

When designing a robust [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) pipeline, selecting the appropriate [object detection](https://www.ultralytics.com/glossary/object-detection) model is a critical decision. The landscape of real-time object detectors is highly competitive, with numerous architectures aiming for the best balance between inference speed and detection accuracy. This technical comparison evaluates two prominent models, YOLOX and PP-YOLOE+, examining their architectural designs, training methodologies, and performance metrics to help developers and researchers choose the right tool for their deployment environments.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOX", "PP-YOLOE+"]'></canvas>

## Architectural Innovations and Design

Both models were designed to address specific pain points in earlier YOLO iterations, yet they take different approaches to the speed-accuracy trade-off.

### YOLOX: Bridging Research and Industry

Developed by Zheng Ge, Songtao Liu, Feng Wang, Zeming Li, and Jian Sun at [Megvii](https://en.megvii.com/), YOLOX was released on July 18, 2021. It marked a significant shift in the YOLO family by fully adopting an [anchor-free](https://www.ultralytics.com/glossary/anchor-free-detectors) design. You can explore the foundational research in their official [arXiv paper](https://arxiv.org/abs/2107.08430) and the original source code in the [YOLOX GitHub repository](https://github.com/Megvii-BaseDetection/YOLOX).

YOLOX integrates a decoupled head, separating classification and regression tasks, which significantly improves convergence speed during training. Additionally, it introduced advanced label assignment strategies like SimOTA to dynamically assign positive samples. This makes the model efficient, and its smallest variants suit [edge AI](https://www.ultralytics.com/glossary/edge-ai) environments where computational resources are strictly limited.

### PP-YOLOE+: High-Performance Industrial Detection

Introduced by the PaddlePaddle Authors at [Baidu](https://www.baidu.com/) on April 2, 2022, PP-YOLOE+ is an optimized evolution of the PP-YOLO series. Detailed in their [arXiv publication](https://arxiv.org/abs/2203.16250), PP-YOLOE+ is deeply integrated into the Baidu ecosystem and requires the PaddlePaddle framework. The model's configurations can be found in the [PaddleDetection GitHub repository](https://github.com/PaddlePaddle/PaddleDetection/).

PP-YOLOE+ relies on a CSPRepResNet backbone and uses an Efficient Task-aligned head (ET-head) alongside Task Alignment Learning (TAL). This architecture achieves strong [mean Average Precision (mAP)](https://www.ultralytics.com/glossary/mean-average-precision-map) on the [COCO dataset](https://docs.ultralytics.com/datasets/detect/coco), making it a solid choice for industrial defect detection and heavy server-side processing where accuracy is prioritized over minimal dependencies.

## Performance Benchmarks

Understanding how these models perform across different scales is essential for deployment. The table below outlines key metrics, including [mAP](https://docs.ultralytics.com/guides/yolo-performance-metrics) and inference speeds when exported to [TensorRT](https://docs.ultralytics.com/integrations/tensorrt).

| Model      | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| YOLOXnano  | 416                         | 25.8                              | **1.77**                                     | **0.292**                                           | **0.91**                 | **1.08**                |
| YOLOXtiny  | 416                         | 32.8                              | 5.16                                         | 0.346                                               | 5.06                     | 6.45                    |
| YOLOXs     | 640                         | 40.5                              | 17.46                                        | 0.515                                               | 9.0                      | 26.8                    |
| YOLOXm     | 640                         | 46.9                              | 43.78                                        | 0.848                                               | 25.3                     | 73.8                    |
| YOLOXl     | 640                         | 49.7                              | 87.49                                        | 1.407                                               | 54.2                     | 155.6                   |
| YOLOXx     | 640                         | 51.1                              | 164.15                                       | 2.074                                               | 99.1                     | 281.9                   |
|            |                             |                                   |                                              |                                                     |                          |                         |
| PP-YOLOE+t | 640                         | 39.9                              | 20.03                                        | 0.584                                               | 4.85                     | 19.15                   |
| PP-YOLOE+s | 640                         | 43.7                              | 17.00                                        | 0.537                                               | 7.93                     | 17.36                   |
| PP-YOLOE+m | 640                         | 49.8                              | 40.97                                        | 1.021                                               | 23.43                    | 49.91                   |
| PP-YOLOE+l | 640                         | 52.9                              | 68.45                                        | 1.470                                               | 52.2                     | 110.07                  |
| PP-YOLOE+x | 640                         | **54.7**                          | 132.92                                       | 2.183                                               | 98.42                    | 206.59                  |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded.

!!! note "Deployment Considerations"

    PP-YOLOE+ is more accurate than YOLOX at every comparable size and uses fewer FLOPs from the s size up, with PP-YOLOE+x achieving the highest accuracy overall. YOLOX, however, provides very lightweight variants (Nano and Tiny) that are well suited to low-power microcontrollers and legacy mobile hardware.

## Use Cases and Recommendations

Choosing between YOLOX and PP-YOLOE+ depends on your specific project requirements, deployment constraints, and ecosystem preferences.

### YOLOX Use Cases

- **Anchor-Free Detection Research:** Academic research using YOLOX's clean, anchor-free architecture as a baseline for experimenting with new detection heads or loss functions.
- **Ultra-Lightweight Edge Devices:** Deploying on microcontrollers or legacy mobile hardware where the YOLOX-Nano variant's extremely small footprint (0.91M parameters) is critical.
- **SimOTA Label Assignment Studies:** Research projects investigating optimal transport-based label assignment strategies and their impact on training convergence.

### PP-YOLOE+ Use Cases

- **PaddlePaddle Ecosystem Integration:** Organizations with existing infrastructure built on [Baidu's PaddlePaddle](https://www.paddlepaddle.org.cn/) framework and tooling.
- **Paddle Lite Edge Deployment:** Deploying to hardware with highly optimized inference kernels specifically for the Paddle Lite or Paddle inference engine.
- **High-Accuracy Server-Side Detection:** Scenarios prioritizing maximum detection accuracy on powerful GPU servers where framework dependency is not a concern.

### When to Choose Ultralytics (YOLO26)

For most new projects, [Ultralytics YOLO26](https://platform.ultralytics.com/ultralytics/yolo26) offers the best combination of performance and developer experience:

- **NMS-Free Edge Deployment:** Applications requiring consistent, low-latency inference without the complexity of [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) post-processing.
- **CPU-only deployment** — Benchmark the exported ONNX model on your target processor with the thread count you plan to use.
- **Small Object Detection:** Challenging scenarios like [aerial drone imagery](https://docs.ultralytics.com/datasets/detect/visdrone) or IoT sensor analysis where ProgLoss and STAL improve accuracy on tiny objects.

## The Ultralytics Advantage: Introducing YOLO26

While both YOLOX and PP-YOLOE+ offer distinct advantages, the rapid evolution of AI calls for tools that combine high accuracy with ease of use. This is where [Ultralytics](https://www.ultralytics.com) models, especially Ultralytics YOLO26, stand out from older research repositories.

Released in January 2026, YOLO26 sets a new standard for modern [object detection](https://docs.ultralytics.com/tasks/detect) and other vision tasks, with a streamlined developer experience.

### Why Developers Choose YOLO26

1. **End-to-End NMS-Free Design:** Building on the NMS-free training that [YOLOv10](https://docs.ultralytics.com/models/yolov10) introduced to YOLO models, YOLO26 supports native end-to-end inference. By skipping NMS post-processing with its optional one-to-one head (`nms=False`), it provides consistent latency and simplifies export pipelines for edge environments.
2. **Training Optimization:** The **MuSGD Optimizer**, a hybrid of SGD and Muon (inspired by LLM methodologies like Moonshot AI's Kimi K2), improves training stability and convergence speed. YOLO26 also uses **ProgLoss + STAL** (Progressive Loss and Small-Target-Aware Label Assignment) to improve small-object detection, a crucial feature for applications involving aerial imagery and robotics.
3. **Hardware Efficiency:** By removing Distribution Focal Loss (DFL), YOLO26 simplifies its detection head and export graph. YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).
4. **Versatility:** Unlike PP-YOLOE+, which focuses strictly on detection, YOLO26 offers unified support across numerous tasks. It incorporates a specialized semantic segmentation loss for [instance segmentation](https://docs.ultralytics.com/tasks/segment), Residual Log-Likelihood Estimation (RLE) for accurate [pose estimation](https://docs.ultralytics.com/tasks/pose), and a specialized angle loss for [Oriented Bounding Boxes (OBB)](https://docs.ultralytics.com/tasks/obb).

[Learn more about YOLO26](https://platform.ultralytics.com/ultralytics/yolo26){ .md-button }

### Ecosystem Integration

Ultralytics avoids complex framework installations. Using the unified Python API or the intuitive [Ultralytics Platform](https://platform.ultralytics.com), you can train, validate, and export models with just a few lines of code.

```python
from ultralytics import YOLO

# Load the YOLO26 small model
model = YOLO("yolo26s.pt")

# Train on a custom dataset with minimal CUDA memory overhead
results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

# Run inference
predictions = model("https://ultralytics.com/images/bus.jpg")

# Export to ONNX natively, fully benefiting from the NMS-free architecture
model.export(format="onnx", nms=False)
```

For users evaluating other robust architectures within the Ultralytics ecosystem, [YOLO11](https://platform.ultralytics.com/ultralytics/yolo11) remains a reliable choice for existing deployments, while the transformer-based [RT-DETR](https://docs.ultralytics.com/models/rtdetr) provides strong capabilities for those seeking attention-based solutions.

## Summary

Choosing between YOLOX and PP-YOLOE+ often comes down to your primary framework constraints—whether you prefer PyTorch-based flexibility or deep integration with Baidu's PaddlePaddle. For organizations planning new AI infrastructure, however, Ultralytics YOLO26 is the recommended alternative. With optional NMS-free inference, a lightweight memory footprint, and broad task support, YOLO26 helps teams build fast, efficient computer vision applications.
