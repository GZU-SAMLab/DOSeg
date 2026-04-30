# Ultralytics YOLO 🚀, AGPL-3.0 license

from ultralytics.models import yolo
from ultralytics.nn.tasks import DOSegSegModel
from ultralytics.utils import DEFAULT_CFG, RANK
from ultralytics.utils.torch_utils import de_parallel
from copy import copy
from .train import DOSegTrainer
from .val import DOSegSegValidator


class DOSegSegTrainer(DOSegTrainer, yolo.segment.SegmentationTrainer):
    """
    DOSeg分割训练器
    参考YOLOESegTrainer的实现，多继承DOSegTrainer和yolo.segment.SegmentationTrainer

    注意：build_dataset会继承DOSegTrainer的实现，使用DOSegDataset
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        if overrides is None:
            overrides = {}
        super().__init__(cfg, overrides, _callbacks)

    def get_model(self, cfg=None, weights=None, verbose=True):
        """返回DOSegSegModel"""
        model = DOSegSegModel(
            cfg["yaml_file"] if isinstance(cfg, dict) else cfg,
            ch=3,
            nc=self.data.get("nc", 25),
            verbose=verbose and RANK == -1,
        )
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        """返回DOSeg分割验证器"""
        self.loss_names = "box", "seg", "cls", "dfl"
        return DOSegSegValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

