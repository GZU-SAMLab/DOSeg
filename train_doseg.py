#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""PestCamouflage DOSeg 分割训练脚本"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.models.yolo import DOSeg
from ultralytics.nn.tasks import guess_model_scale
from ultralytics.utils import yaml_load, LOGGER

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

DATA_CFG = "datasets/PestCamouflage-seg/PestCamouflage_seg.yaml"
CFG_DIR = "ultralytics/cfg"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", type=str, default="m", choices=["n", "s", "m", "l", "x"], help="模型尺寸 (n, s, m, l, x)")
    parser.add_argument("--num_gpus", type=int, default=1, help="使用的GPU数量")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--imgsz", type=int, default=640, help="训练/验证输入边长，显存紧张时可改为 512")
    parser.add_argument("--workers", type=int, default=4, help="每块 GPU 的 DataLoader worker 数，OOM 时可改为 2")
    parser.add_argument("--class_proto_num", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_gpus > 1 and args.batch % args.num_gpus != 0:
        raise SystemExit(
            f"batch={args.batch} 必须能被 GPU 数量 {args.num_gpus} 整除（DDP 按卡均分总 batch）。"
        )

    # 根据命令行参数构建模型配置文件路径
    model_cfg = f"ultralytics/cfg/models/11/dosegyolo11{args.model_size}-seg.yaml"
    LOGGER.info(f"Using model config: {model_cfg}")

    data_dict = yaml_load(DATA_CFG)

    scale = guess_model_scale(model_cfg)
    defaults = yaml_load(f"{CFG_DIR}/default.yaml")
    scale_cfg_path = Path(f"{CFG_DIR}/{scale}_train.yaml") if scale else None
    extends = yaml_load(scale_cfg_path) if scale_cfg_path and scale_cfg_path.exists() else {}
    if extends:
        assert all(k in defaults for k in extends)
        LOGGER.info(f"Extends: {extends}")

    model = DOSeg(model_cfg, task="segment")

    device = ','.join(str(i) for i in range(args.num_gpus)) if args.num_gpus > 1 else '0'

    model.train(
        data=DATA_CFG,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        **extends,
        workers=args.workers,
        val=True,
        val_interval=1,
        project="runs/doseg",
        name=f"pestcamouflage-seg-{args.model_size}-{args.class_proto_num}-turepredict-k2",
        device=device,
        use_image_embedding=True,
        image_embedding_prob=1.0,
        class_proto_num=args.class_proto_num,
        class_proto_file=None,
        class_proto_sampling='uniform',
        # class_proto_list='14, 4, 14, 6, 3, 14, 9, 2, 7, 13, 2, 10, 13, 11, 11, 12, 14, 9, 10, 8, 8, 11, 8, 9, 7',
    )

if __name__ == "__main__":
    main()

