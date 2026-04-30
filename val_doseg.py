#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""PestCamouflage DOSeg 验证脚本"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.models.yolo.model import DOSeg

MODEL_WEIGHTS = "doseg_best.pt"
DATA_CFG = "datasets/PestCamouflage-seg/PestCamouflage_seg.yaml"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--weights", type=str, default=MODEL_WEIGHTS, help="模型权重路径")
    parser.add_argument("--class_proto_num", type=int, default=1)
    parser.add_argument("--ture_predict", default=False, help="验证时使用caption匹配原型替换文本槽位")
    return parser.parse_args()


def main():
    args = parse_args()

    os.environ.setdefault("PYTHONHASHSEED", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    model = DOSeg(args.weights)

    metrics = model.val(
        data=DATA_CFG,
        imgsz=640,
        batch=args.batch,
        device=args.device,
        use_image_embedding=True,
        image_embedding_prob=1.0,
        class_proto_num=args.class_proto_num,
        class_proto_file=None,
        class_proto_sampling="uniform",
        ture_predict=args.ture_predict,
    )

    print(metrics.box.map)
    print(metrics.box.map50)
    print(metrics.box.map75)
    print(metrics.box.maps)
    print(metrics.seg.map)
    print(metrics.seg.map50)
    print(metrics.seg.map75)
    print(metrics.seg.maps)


if __name__ == "__main__":
    main()
