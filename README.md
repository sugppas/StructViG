# StructViG

This repository provides the PyTorch implementation of **StructViG** for soil species recognition.

The implementation includes the model definition, graph learning components, training script and evaluation mode used in the paper:

**StructViG for soil species recognition: Graded field graph learning with progressive propagation**

## Repository structure

```text
StructViG/
├── structvig.py                  # StructViG model definitions
├── gcn_lib/                      # graph learning components
│   ├── torch_edge.py
│   ├── torch_vertex.py
│   ├── torch_nn.py
│   └── pos_embed.py
├── train.py                      # training and evaluation entry
├── requirements.txt
├── License.txt
└── THIRD PARTY OPEN SOURCE SOFTWARE NOTICE.txt
```

## Requirements

```bash
pip install -r requirements.txt
```

The experiments in the paper were tested with Python 3.10 and PyTorch 2.1.

## Dataset format

The code uses the standard `ImageFolder` layout:

```text
/path/to/soil_dataset/
├── train/
│   ├── class_1/
│   ├── class_2/
│   └── ...
├── val/
│   ├── class_1/
│   ├── class_2/
│   └── ...
└── test/
    ├── class_1/
    ├── class_2/
    └── ...
```

## Training

Example training command:

```bash
python train.py \
    --data-path /path/to/soil_dataset \
    --model structvig_ti_224_gelu \
    --num-classes 16 \
    --batch-size 32 \
    --epochs 100 \
    --lr 0.01 \
    --weight-decay 1e-4 \
    --k 7 \
    --gfsa-groups 3 \
    --lambda-dis 0.5 \
    --output-dir ./outputs/structvig_ti
```

The public model entries are:

```text
structvig_ti_224_gelu
structvig_s_224_gelu
```

Training outputs are saved to `--output-dir`.

## Resume training

```bash
python train.py \
    --data-path /path/to/soil_dataset \
    --model structvig_ti_224_gelu \
    --num-classes 16 \
    --resume ./outputs/structvig_ti/last.pth \
    --output-dir ./outputs/structvig_ti
```

## Evaluation

Run evaluation through `train.py`:

```bash
python train.py \
    --data-path /path/to/soil_dataset \
    --model structvig_ti_224_gelu \
    --num-classes 16 \
    --checkpoint ./outputs/structvig_ti/best.pth \
    --eval-only \
    --eval-split test
```

## Acknowledgement

This codebase reuses and adapts components from the Vision GNN implementation and `timm`. Please keep the license and third-party notice files when redistributing this code.
