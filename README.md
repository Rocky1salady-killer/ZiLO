# ZiLO: A Lightweight, Stackable and Scalable Framework for Dense Pedestrian Detection

ZiLO is a lightweight detector for dense pedestrian scenes on edge devices. This repository contains the training code and model architecture. For inference only, use [zilo-det on PyPI](https://pypi.org/project/zilo-det/).

## Quick start

The Python package runs **ZiLO-Base COCO (80 classes)**, not a pedestrian-only checkpoint. It downloads the [ONNX weights](https://huggingface.co/Rocky-129/zilo-base-coco) on first use and caches them locally. No Git checkout or PyTorch required.

```bash
pip install zilo-det
```

```python
from zilo_det import Detector

model = Detector()
result = model("https://ultralytics.com/images/bus.jpg", save=True)
print(model.device, result.saved_path)
```

For a live webcam preview, run `model.predict(0, show=True)` or use `zilo predict source=0` in a terminal. Press **q** or **Esc** to quit. The preview does not record by default.

ZiLO uses CUDA when available and otherwise runs on CPU. On Windows or Linux x64 with an NVIDIA driver but no CUDA libraries, install `pip install "zilo-det[cuda]"` instead. Use `Detector(device="cuda")` to require GPU inference.

![ZiLO detection examples](gitimg/all_results.jpg)

## Architecture

![ZiLO architecture](gitimg/pipeline.png)

[ZiLO-Base](ultralytics/cfg/cfg/zilobase.yaml) uses [`EfficientMobileNetBlock`](ultralytics/nn/modules/block.py) in both the backbone and neck. The block combines three changes to the mobile inverted bottleneck:

- **Channel expansion:** the input channel count `c1` determines the intermediate width: `c_mid = max(c1, int(4 * c1 * (1 - c1 / 320)))`.
- **Channel attention:** after the depthwise convolution, the block skips attention for `c_mid <= 8`, uses Squeeze-and-Excitation (SE) for 9 to 24 channels, and uses Efficient Channel Attention (ECA) above 24.
- **Residual projection:** at stride 1, the shortcut is an identity when channel counts match and a learned 1×1 convolution with batch normalization otherwise.

## Training and evaluation

For training, validation or TensorRT export, run the following from the repository root. The editable install uses this repository's modified Ultralytics code.

```bash
conda create -n zilo python=3.10 -y
conda activate zilo
python -m pip install -e . huggingface_hub timm "numpy<2"
```

### Train ZiLO-Base

Set the dataset paths in [coco.yaml](ultralytics/cfg/datasets/coco.yaml) and the GPU IDs in [train.py](train.py). The default uses two GPUs (`device="0,1"`); use `device="0"` for one GPU.

```bash
python train.py
```

The default COCO recipe uses 640×640 images, a batch size of 32, SGD, and up to 500 epochs with 3 warmup epochs. See [train.py](train.py) for the full configuration.

### Validate the COCO checkpoint

```python
from ultralytics import YOLO

model = YOLO("weights/ZiLOBase-coco.pt")
model.val(data="ultralytics/cfg/datasets/coco.yaml", imgsz=640, max_det=300)
```

### Pedestrian datasets

The repository includes dataset configurations for [CrowdHuman](ultralytics/cfg/datasets/crowdhuman.yaml), [CityPersons](ultralytics/cfg/datasets/cityperson.yaml), [WiderPerson](ultralytics/cfg/datasets/widerperson.yaml) and [Caltech](ultralytics/cfg/datasets/caltech.yaml). The datasets themselves are not included.

Update the paths in the selected YAML and use it for both training and validation. For a custom dataset, copy a YAML and adjust the paths and class names. **Validate with a checkpoint trained for the same classes.** Changing the dataset YAML alone does not convert the COCO model into a single-class detector.

## Edge deployment

### TensorRT

On an NVIDIA device with TensorRT installed, set `model_dirs` in [exportmodel.py](exportmodel.py) to the directories containing your `best.pt` files, then run:

```bash
python exportmodel.py
```

The script exports each checkpoint to `best.engine` using FP16, a fixed 640×640 input and batch size 1.

### Jetson Docker

The [Dockerfile](Dockerfile) installs [the Jetson dependencies](requirements-jetson.txt). On a compatible Jetson device, build and run the container from the repository root:

```bash
docker build -t zilo:edge .
docker run --rm -it --runtime=nvidia --ipc=host -v "$PWD:/workspace/zilo-main" zilo:edge
```

## Acknowledgements

ZiLO builds on [Ultralytics](https://github.com/ultralytics/ultralytics) and [LeYOLO](https://github.com/LilianHollard/LeYOLO). We thank their authors for sharing their work.

<details>
<summary>LeYOLO citation</summary>

```bibtex
@article{hollard2024leyolo,
  title={LeYOLO, New Embedded Architecture for Object Detection},
  author={Hollard, Lilian and Mohimont, Lucas and Gaveau, Nathalie and Steffenel, Luiz Angelo},
  journal={arXiv preprint arXiv:2406.14239},
  year={2024}
}
```

</details>
