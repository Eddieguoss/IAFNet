# IAFNet

 *IAFNet: Interference-Aware Adaptive Fusion Network for Maritime Visible-Infrared Object Detection* 

[Model configuration](./project/config/IAFNet.yaml) · [Core modules](./project/models/common.py) · [Training script](./project/train.py) · [Testing script](./project/test.py)

Built on YOLOv5, IAFNet uses a dual-stream backbone to extract features separately from visible and infrared images and fuses them at three scales. The network adapts visible features to lighting conditions and uses interference-aware cross-attention to suppress interference from the sea surface. It then incorporates aligned edge information from the visible images into the fused features to help localize object boundaries.

## Maritime Obstacle Dataset (MOD)

**Dataset download**　

link: https://pan.baidu.com/s/1Jxtcb3h1W5TUdm5BEh0jUQ 

Access code: iafn 

 [Terms of Use and License](./Term%20of%20Use%20and%20License.md)

We created the Maritime Obstacle Dataset (MOD) by capturing synchronized images with shipborne visible and infrared cameras during real-world voyages. The dataset covers harbors, docks, nearshore waters, and open waters and includes images captured in sunny weather, at night, in rain, in fog, and under backlighting. Future updates will be available through the download link above.

### Directory structure and annotations

With the default settings in the [MOD dataset configuration](./project/data/MOD.yaml), place the data in the `project/datasets/MOD/` directory of this repository.

```text
project/datasets/MOD/
├── visible/       # Visible images
│   ├── train/
│   └── test/
├── infrared/      # Infrared images
│   ├── train/
│   └── test/
└── labels/        # Annotations shared by both modalities
    ├── train/
    └── test/
```

All objects, including buoys, fishing boats, cargo ships, and floating debris, are annotated as a single class (`Obstacle`, class ID `0`). Annotations use the YOLO format for horizontal bounding boxes. Each line represents one object and lists the class ID, x-coordinate of the box center, y-coordinate of the box center, width, and height, in that order.

If you store the data elsewhere, update `path`, `train_rgb`, `val_rgb`, `train_ir`, and `val_ir` in `MOD.yaml` accordingly. Both `val_rgb` and `val_ir` point to the MOD test set.

## Training and testing

The following examples use a single GPU on Linux. First, set up your environment using the [dependency list](./project/requirements.txt) and prepare the MOD dataset.

### Training

From the repository root, change to the `project/` directory. This example uses the same input size (640 × 640), batch size (16), and number of training epochs (150) as the MOD experiments in the paper.

```bash
cd project
python train.py --cfg config/IAFNet.yaml --data data/MOD.yaml \
  --img-size 640 --batch-size 16 --epochs 150 --device 0 --name MOD
```

### Testing

From the same `project/` directory, evaluate the model on the MOD test set using the weights obtained during training.

```bash
python test.py --data data/MOD.yaml --task test \
  --weights runs/IAFNet/MOD/weights/best.pt \
  --img-size 640 --device 0 --project runs/test --name MOD
```
