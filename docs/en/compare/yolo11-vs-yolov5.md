---
title: YOLO11 vs YOLOv5 Comparison
comments: true
description: Compare Ultralytics YOLO11 and YOLOv5 for object detection, covering anchor-free vs anchor-based design, COCO mAP, TensorRT speed, model size, and training.
keywords: YOLO11 vs YOLOv5, YOLO comparison, YOLO models, object detection, YOLO performance, YOLO benchmarks, Ultralytics, YOLO architecture
---

# YOLO11 vs YOLOv5

Selecting the right neural network architecture is a key decision for any [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) project. As [artificial intelligence](https://www.ultralytics.com/glossary/artificial-intelligence-ai) evolves, so do the tools available to developers and researchers. This guide provides a technical comparison between two widely used models from the [Ultralytics](https://www.ultralytics.com) ecosystem: the long-established YOLOv5 and the newer YOLO11.

Whether you are deploying lightweight models for [edge AI](https://www.ultralytics.com/glossary/edge-ai) applications or processing high-resolution video streams on cloud GPUs, understanding the architectural nuances, [performance metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics), and ideal use cases for these models will ensure you make a data-driven choice for your specific deployment constraints.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLO11", "YOLOv5"]'></canvas>

## Model Lineage and Technical Details

Both models reflect Ultralytics' focus on open-source collaboration, reliable performance, and ease of use, and both are widely adopted by the machine learning community.

### YOLO11 Details

- **Authors:** Glenn Jocher and Jing Qiu
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2024-09-27
- **GitHub:** [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Docs:** [YOLO11 Documentation](https://docs.ultralytics.com/models/yolo11)

[Learn more about YOLO11](https://platform.ultralytics.com/ultralytics/yolo11){ .md-button }

### YOLOv5 Details

- **Authors:** Glenn Jocher
- **Organization:** [Ultralytics](https://www.ultralytics.com)
- **Date:** 2020-06-26
- **GitHub:** [ultralytics/yolov5](https://github.com/ultralytics/yolov5)
- **Docs:** [YOLOv5 Documentation](https://docs.ultralytics.com/models/yolov5)

[Learn more about YOLOv5](https://platform.ultralytics.com/ultralytics/yolov5){ .md-button }

## Architectural Differences

The evolution from YOLOv5 to YOLO11 introduces several architectural changes that improve accuracy and parameter efficiency.

YOLOv5 was an early YOLO model built natively in [PyTorch](https://pytorch.org/), with a CSPNet (Cross Stage Partial Network) backbone and a PANet (Path Aggregation Network) neck. It relied on [anchor-based detection](https://www.ultralytics.com/glossary/anchor-based-detectors), which required predefined [anchor boxes](https://www.ultralytics.com/glossary/anchor-boxes) to predict object boundaries. While highly effective, tuning these anchors for custom [computer vision datasets](https://docs.ultralytics.com/datasets) could be cumbersome.

In contrast, YOLO11 uses an anchor-free detection approach. This eliminates the need for manual anchor box tuning, streamlining the training process and improving generalization across diverse datasets like the [COCO dataset](https://cocodataset.org/). Additionally, YOLO11 features a decoupled head, meaning classification and bounding box regression tasks are processed in separate branches. This separation improves convergence speed and [mean Average Precision (mAP)](https://www.ultralytics.com/glossary/mean-average-precision-map), particularly for complex [object detection](https://docs.ultralytics.com/tasks/detect) scenarios.

## Performance Metrics and Benchmarks

The table below contrasts key metrics across different model sizes. Both are Ultralytics models with low memory requirements, typically consuming less CUDA memory during training than transformer-based alternatives, which lowers the hardware barrier to entry.

| Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Latency<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Latency<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ---------------------------------------------------------------------- | --------------------------- | --------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------ | ----------------------- |
| [YOLO11n](https://platform.ultralytics.com/ultralytics/yolo11/yolo11n) | 640                         | **39.5**                          | 8.66                                         | 0.399                                               | 2.6                      | 6.5                     |
| [YOLO11s](https://platform.ultralytics.com/ultralytics/yolo11/yolo11s) | 640                         | **47.0**                          | 19.01                                        | 0.523                                               | 9.4                      | 21.6                    |
| [YOLO11m](https://platform.ultralytics.com/ultralytics/yolo11/yolo11m) | 640                         | **51.5**                          | 48.47                                        | 0.898                                               | **20.1**                 | 68.1                    |
| [YOLO11l](https://platform.ultralytics.com/ultralytics/yolo11/yolo11l) | 640                         | **53.4**                          | **60.03**                                    | 1.269                                               | **25.3**                 | **87.2**                |
| [YOLO11x](https://platform.ultralytics.com/ultralytics/yolo11/yolo11x) | 640                         | **54.7**                          | 127.95                                       | 1.854                                               | **56.9**                 | **195.3**               |
|                                                                        |                             |                                   |                                              |                                                     |                          |                         |
| YOLOv5n                                                                | 640                         | 28.0                              | **4.53**                                     | **0.266**                                           | **1.9**                  | **4.5**                 |
| YOLOv5s                                                                | 640                         | 37.4                              | **11.02**                                    | **0.367**                                           | **7.2**                  | **16.5**                |
| YOLOv5m                                                                | 640                         | 45.4                              | **30.16**                                    | **0.674**                                           | 21.2                     | **49.0**                |
| YOLOv5l                                                                | 640                         | 49.0                              | 63.42                                        | **1.104**                                           | 46.5                     | 109.1                   |
| YOLOv5x                                                                | 640                         | 50.7                              | **123.80**                                   | **1.688**                                           | 86.7                     | 205.7                   |

Latency measures batch-one inference at the listed input size. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Preprocessing and external NMS are excluded.

YOLOv5m reaches 45.4 mAP at 0.674 ms per image on the RTX PRO 6000. YOLO11m reaches 51.5 mAP at 0.898 ms per image.

## Training Methodologies and Usability

A core principle of Ultralytics is ease of use, supported by a well-maintained ecosystem and extensive community support.

YOLOv5 historically relied on command-line interface (CLI) scripts (`train.py`, `detect.py`) for execution. While powerful, integrating these scripts directly into custom Python applications often required workarounds.

YOLO11 is built on the streamlined `ultralytics` Python package (introduced with YOLOv8). This unified API handles everything from training to [exporting models](https://docs.ultralytics.com/modes/export) to formats like [ONNX](https://onnx.ai/), [OpenVINO](https://docs.ultralytics.com/integrations/openvino), and [TensorRT](https://developer.nvidia.com/tensorrt) natively.

!!! tip "Streamlined Deployment with Ultralytics Platform"

    For a no-code workflow, developers can use [Ultralytics Platform](https://platform.ultralytics.com) to annotate data, train models in the cloud, and deploy them to edge devices.

### Code Comparison

Here is how to train YOLO11 with the Python API:

```python
from ultralytics import YOLO

# Load a pretrained YOLO11 small model
model = YOLO("yolo11s.pt")

# Train the model on custom data
results = model.train(data="coco8.yaml", epochs=50, imgsz=640, device=0)

# Export the model to ONNX for deployment
model.export(format="onnx")
```

For legacy systems using the YOLOv5 repository, training via CLI looks like this:

```bash
# Clone the repository and run the training script
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt

python train.py --img 640 --batch 16 --epochs 50 --data coco128.yaml --weights yolov5s.pt
```

## Ideal Use Cases and Real-World Applications

Both models possess distinct strengths tailored to different operational environments.

### When to Use YOLOv5

Despite the newer generation, YOLOv5 remains a reliable option for:

- **Legacy Systems Integration:** Environments deeply integrated with YOLOv5's specific tensor structures or deployment pipelines that cannot easily be refactored.
- **Academic Baselines:** Researchers needing established, long-standing baselines for reproducible academic studies in [medical image analysis](https://www.ultralytics.com/glossary/medical-image-analysis).

### When to Use YOLO11

YOLO11 is the better choice for modern production pipelines due to its versatility:

- **Multi-Task Environments:** YOLOv5 added [instance segmentation](https://docs.ultralytics.com/tasks/segment) and [image classification](https://docs.ultralytics.com/tasks/classify) in later releases, while YOLO11 supports detection, segmentation, classification, [pose estimation](https://docs.ultralytics.com/tasks/pose), and [Oriented Bounding Box (OBB)](https://docs.ultralytics.com/tasks/obb) detection out of the box.
- **High-Density Video Analytics:** Ideal for intelligent traffic systems or [retail inventory management](https://www.ultralytics.com/solutions/computer-vision-in-retail) where high precision in complex scenes is critical.

## Looking Forward: The YOLO26 Architecture

YOLO11 remains a strong standard, but computer vision continues to advance. Developers starting new projects should also consider [Ultralytics YOLO26](https://platform.ultralytics.com/ultralytics/yolo26) (released January 2026), the current recommended model.

YOLO26 is designed for both edge optimization and enterprise scale. Key changes include:

- **End-to-End NMS-Free Design:** YOLO26 supports native end-to-end inference, skipping [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) post-processing with `nms=False` for faster, simpler deployment.
- **DFL Removal:** Distribution Focal Loss has been removed for simplified model export and enhanced low-power device compatibility.
- **MuSGD Optimizer:** A hybrid of SGD and Muon that brings large language model (LLM) training stability to computer vision for faster convergence.
- **CPU inference** — YOLO26n takes 5.49 ms per image on eight AMD EPYC 9655 cores with ONNX Runtime, 37% less time than YOLO11n (8.66 ms).
- **ProgLoss + STAL:** Progressive Loss and Small-Target-Aware Label Assignment (STAL) improve small-object recognition, which is vital for aerial drone imagery.

[Learn more about YOLO26](https://platform.ultralytics.com/ultralytics/yolo26){ .md-button }

## Summary

Choosing between YOLO11 and YOLOv5 ultimately depends on your project's lifecycle stage. YOLOv5 offers proven stability and a large community. Between the two, **YOLO11** is the better choice for new work, combining higher accuracy, a simpler Python API, and support for more tasks. For the best accuracy and CPU speed today, start with YOLO26, which you can also train and deploy on Ultralytics Platform.
