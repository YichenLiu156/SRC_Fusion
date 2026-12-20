# Pretrained Weights

The pretrained SRC-Fusion weights used for testing and reproduction are available from the official GitHub release:

https://github.com/YichenLiu156/SRC_Fusion/releases/tag/Weights

## Usage

1. Download the released SRC-Fusion weight file from the link above.
2. Place the weight file in `weights/anonymous_review_materials/`.
3. If necessary, rename the released file to:

```text
weights_src_fusion_best.pth
```

The expected directory layout is:

```text
weights/
├── README.md
└── anonymous_review_materials/
    └── weights_src_fusion_best.pth
```

Then set the testing configuration to:

```json
{
  "fusion_weight_path": "../weights/anonymous_review_materials/weights_src_fusion_best.pth"
}
```


