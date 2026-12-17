---
title: PP-YOLOE+ vs YOLOv9 Comparison
comments: true
description: "PP-YOLOE+ vs YOLOv9: compare an anchor-free CSPRepResNet detector with PGI and GELAN on COCO mAP, RTX PRO 6000 TensorRT latency, parameter efficiency, and use cases."
keywords: PP-YOLOE+, YOLOv9, object detection, model comparison, computer vision, anchor-free detector, programmable gradient information, AI models, benchmarking
---

# PP-YOLOE+ vs YOLOv9

Real-time computer vision keeps advancing as researchers and developers improve accuracy and inference speed. When comparing [PP-YOLOE+](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8.1/configs/ppyoloe/README.md) and [YOLOv9](https://docs.ultralytics.com/models/yolov9), you are looking at two distinct philosophies in model architecture and ecosystem design.

This technical comparison analyzes their architectural innovations, performance metrics, training methodologies, and ideal use cases to help you choose the right [object detection](https://docs.ultralytics.com/tasks/detect) model for your next deployment.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["PP-YOLOE+", "YOLOv9"]'></canvas>

## Model Lineage and Technical Foundations

Understanding the origins and architectural choices of these models is crucial for determining their fit within your [computer vision projects](https://docs.ultralytics.com/guides/steps-of-a-cv-project).

### PP-YOLOE+ Overview

Developed by the PaddlePaddle Authors at Baidu, PP-YOLOE+ was introduced on April 2, 2022. It builds upon previous iterations within the PaddleDetection framework to deliver high-performance object detection.

- **Authors:** PaddlePaddle Authors
- **Organization:** [Baidu](https://github.com/PaddlePaddle/PaddleDetection/)
- **Date:** 2022-04-02
- **arXiv:** [2203.16250](https://arxiv.org/abs/2203.16250)
- **GitHub:** [PaddleDetection Repository](https://github.com/PaddlePaddle/PaddleDetection/)

PP-YOLOE+ introduces a robust anchor-free architecture, heavily optimized for deployment within the PaddlePaddle ecosystem. It utilizes a modified CSPRepResNet backbone and an ET-head to improve feature extraction and bounding box regression. While it achieves high [mean Average Precision (mAP)](https://www.ultralytics.com/glossary/mean-average-precision-map), its reliance on the PaddlePaddle framework can sometimes introduce integration friction for developers accustomed to PyTorch or TensorFlow.

### YOLOv9 Overview

Introduced by Chien-Yao Wang and Hong-Yuan Mark Liao from the Institute of Information Science, Academia Sinica, Taiwan, YOLOv9 is a significant step forward in handling information bottlenecks in deep networks.

- **Authors:** Chien-Yao Wang and Hong-Yuan Mark Liao
- **Organization:** Institute of Information Science, Academia Sinica, Taiwan
- **Date:** 2024-02-21
- **arXiv:** [2402.13616](https://arxiv.org/abs/2402.13616)
- **GitHub:** [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9)

YOLOv9's main contribution is Programmable Gradient Information (PGI), which mitigates information loss as features pass through deep neural networks. Combined with the Generalized Efficient Layer Aggregation Network (GELAN), YOLOv9 maximizes parameter efficiency and computational flow. It is also natively integrated into the [Ultralytics ecosystem](https://docs.ultralytics.com), making it highly accessible for both research and commercial applications.

[Learn more about YOLOv9](https://docs.ultralytics.com/models/yolov9){ .md-button }

!!! note "Other Ultralytics Models"

    If you are exploring the latest options, you might also be interested in [YOLO11](https://platform.ultralytics.com/ultralytics/yolo11) and [RT-DETR](https://docs.ultralytics.com/models/rtdetr), which offer varying balances of transformer-based precision and real-time edge performance.

## Performance and Metrics Comparison

When analyzing raw performance, YOLOv9 demonstrates strong parameter efficiency. It achieves comparable or better accuracy while requiring fewer parameters and FLOPs, translating to lower VRAM requirements during [model training](https://docs.ultralytics.com/modes/train).

| Model      | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| PP-YOLOE+t | 640                         | 39.9                              | 20.03                                        | 0.584                                               | 4.85                     | 19.15                   |
| PP-YOLOE+s | 640                         | 43.7                              | 17.00                                        | **0.537**                                           | 7.93                     | 17.36                   |
| PP-YOLOE+m | 640                         | 49.8                              | 40.97                                        | 1.021                                               | 23.43                    | 49.91                   |
| PP-YOLOE+l | 640                         | 52.9                              | 68.45                                        | 1.470                                               | 52.2                     | 110.07                  |
| PP-YOLOE+x | 640                         | 54.7                              | 132.92                                       | 2.183                                               | 98.42                    | 206.59                  |
|            |                             |                                   |                                              |                                                     |                          |                         |
| YOLOv9t    | 640                         | 38.3                              | **11.19**                                    | 0.767                                               | **2.0**                  | **7.7**                 |
| YOLOv9s    | 640                         | 46.8                              | 23.50                                        | 0.890                                               | 7.2                      | 26.7                    |
| YOLOv9m    | 640                         | 51.4                              | 60.96                                        | 1.107                                               | 20.1                     | 76.8                    |
| YOLOv9c    | 640                         | 53.0                              | 73.07                                        | 1.188                                               | 25.5                     | 102.8                   |
| YOLOv9e    | 640                         | **55.6**                          | 174.56                                       | 2.459                                               | 58.1                     | 192.5                   |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded.

As seen in the table, YOLOv9c achieves a strong 53.0 mAP with significantly fewer parameters (25.5M) than the comparable PP-YOLOE+l (52.2M).

## Ecosystem, Versatility, and Ease of Use

The defining advantage of YOLOv9 lies in its integration with the well-maintained Ultralytics ecosystem. While PP-YOLOE+ requires navigating complex PaddlePaddle configuration files, YOLOv9 benefits from a streamlined Python API.

The [Ultralytics Python API](https://docs.ultralytics.com/usage/python) allows developers to load pre-trained weights, manage [data augmentation](https://docs.ultralytics.com/guides/yolo-data-augmentation), and start training with minimal boilerplate code.

```python
from ultralytics import YOLO

# Load a pretrained YOLOv9 model
model = YOLO("yolov9c.pt")

# Train the model on the COCO8 dataset
results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

# Run inference on an image
results = model("https://ultralytics.com/images/bus.jpg")

# Export the model to ONNX format
model.export(format="onnx")
```

The Ultralytics ecosystem also provides broad versatility. Beyond bounding box detection, the framework natively supports [Instance Segmentation](https://docs.ultralytics.com/tasks/segment), [Pose Estimation](https://docs.ultralytics.com/tasks/pose), and [Oriented Bounding Box (OBB)](https://docs.ultralytics.com/tasks/obb) detection. This makes adapting your model to complex real-world pipelines efficient.

!!! tip "Export Options"

    Models trained using the Ultralytics framework can be exported to multiple formats, including [TensorRT](https://docs.ultralytics.com/integrations/tensorrt) and [OpenVINO](https://docs.ultralytics.com/integrations/openvino), ensuring highly optimized inference across diverse hardware.

## Use Cases and Recommendations

Choosing between PP-YOLOE+ and YOLOv9 depends on your specific project requirements, deployment constraints, and ecosystem preferences.

### PP-YOLOE+ Use Cases

- **PaddlePaddle Ecosystem Integration:** Organizations with existing infrastructure built on [Baidu's PaddlePaddle](https://www.paddlepaddle.org.cn/) framework and tooling.
- **Paddle Lite Edge Deployment:** Deploying to hardware with highly optimized inference kernels specifically for the Paddle Lite or Paddle inference engine.
- **High-Accuracy Server-Side Detection:** Scenarios prioritizing maximum detection accuracy on powerful GPU servers where framework dependency is not a concern.

### YOLOv9 Use Cases

- **Information Bottleneck Research:** Academic projects studying Programmable Gradient Information (PGI) and Generalized Efficient Layer Aggregation Network (GELAN) architectures.
- **Gradient Flow Optimization Studies:** Research focused on understanding and mitigating information loss in deep network layers during training.
- **High-Accuracy Detection Benchmarking:** Scenarios where YOLOv9's strong COCO benchmark performance is needed as a reference point for architectural comparisons.

### When to Choose Ultralytics (YOLO26)

For most new projects, [Ultralytics YOLO26](https://platform.ultralytics.com/ultralytics/yolo26) offers the best combination of performance and developer experience:

- **NMS-Free Edge Deployment:** Applications requiring consistent, low-latency inference without the complexity of Non-Maximum Suppression post-processing.
- **CPU-only deployment** — Benchmark the exported ONNX model on your target processor with the thread count you plan to use.
- **Small Object Detection:** Challenging scenarios like [aerial drone imagery](https://docs.ultralytics.com/datasets/detect/visdrone) or IoT sensor analysis where ProgLoss and STAL significantly boost accuracy on tiny objects.

## Looking Forward: The YOLO26 Advantage

While both PP-YOLOE+ and YOLOv9 are powerful, the newly released YOLO26 is the natural next step for production environments. Released in January 2026, YOLO26 is designed for both edge computing and cloud deployments, and it is the recommended model for new computer vision projects thanks to these innovations:

- **End-to-End NMS-Free Design:** YOLO26 supports [native end-to-end inference](https://docs.ultralytics.com/guides/end2end-detection), removing the need for [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) post-processing when run with `nms=False`. This significantly simplifies deployment pipelines and reduces latency.
- **CPU inference** — YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).
- **DFL Removal:** Distribution Focal Loss has been removed, making exports simpler and improving compatibility with low-power edge devices.
- **MuSGD Optimizer:** Inspired by large language model training techniques (like those behind Moonshot AI's Kimi K2), this hybrid of SGD and Muon provides stable training dynamics and rapid convergence.
- **ProgLoss + STAL:** Progressive Loss and small-target-aware label assignment yield notable improvements in small-object recognition, an essential upgrade for [aerial imagery](https://www.ultralytics.com/blog/12-aerial-imagery-use-cases-powered-by-computer-vision) and [robotics](https://www.ultralytics.com/blog/from-algorithms-to-automation-ais-role-in-robotics).
- **Task-Specific Improvements:** YOLO26 includes customized architectures for specific tasks, such as multi-scale proto for segmentation and Residual Log-Likelihood Estimation (RLE) for pose estimation.

You can easily train and deploy YOLO26 models through the [Ultralytics Platform](https://platform.ultralytics.com), an all-in-one solution for dataset annotation, cloud training, and model monitoring.

## Real-World Applications

Choosing between these architectures often comes down to your target deployment environment.

**PP-YOLOE+** is often deployed in industrial manufacturing settings where the PaddlePaddle framework and Baidu's hardware stack are deeply embedded in enterprise infrastructure. It performs well in static image analysis where maximum precision is prioritized over strict real-time constraints.

**YOLOv9** performs well in dynamic environments requiring rapid [real-time inference](https://www.ultralytics.com/blog/real-time-inferences-in-vision-ai-solutions-are-making-an-impact). Its parameter efficiency makes it well suited to autonomous drone navigation and edge-based security systems. Furthermore, its lower VRAM consumption lowers the barrier to entry for researchers training on consumer-grade GPUs.

For the best performance across [smart city traffic management](https://www.ultralytics.com/blog/computer-vision-ai-in-smart-cities) and high-speed robotics, the newer **YOLO26** is the recommended choice, offering optional end-to-end inference without NMS overhead.
