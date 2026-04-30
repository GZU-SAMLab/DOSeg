# Ultralytics YOLO 🚀, AGPL-3.0 license

from ultralytics.models import yolo
from ultralytics.nn.tasks import DOSegModel
from ultralytics.utils import DEFAULT_CFG, RANK
from ultralytics.utils.torch_utils import de_parallel
from copy import copy


class DOSegTrainer(yolo.detect.DetectionTrainer):
    """
    DOSeg训练器
    参考YOLOETrainer的实现，继承yolo.detect.DetectionTrainer
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        if overrides is None:
            overrides = {}
        super().__init__(cfg, overrides, _callbacks)

    def get_model(self, cfg=None, weights=None, verbose=True):
        """返回DOSegModel"""
        model = DOSegModel(
            cfg["yaml_file"] if isinstance(cfg, dict) else cfg,
            ch=3,
            nc=self.data.get("nc", 25),  # ✅ 动态获取nc，避免硬编码
            verbose=verbose and RANK == -1,
        )
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        """返回DOSeg检测验证器"""
        from .val import DOSegDetectValidator
        self.loss_names = "box", "cls", "dfl"
        return DOSegDetectValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def build_dataset(self, img_path, mode="train", batch=None):
        """
        构建DOSeg数据集

        Args:
            img_path (str): 图像文件夹路径
            mode (str): train或val模式
            batch (int): batch大小

        Returns:
            DOSegDataset

        说明：
            - DOSegDataset继承自YOLODataset，只在label中加了3个字段
            - train和val都使用DOSegDataset，根据mode自动加载对应的嵌入文件
            - train: pestcamouflage_segm_train.pt
            - val: pestcamouflage_segm_val.pt
            - use_image_embedding: 从配置中读取，默认True（向后兼容）
        """
        from ultralytics.data import build_doseg_dataset
        from ultralytics.utils.torch_utils import de_parallel

        gs = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)
        # 从配置中读取use_image_embedding参数，默认True（向后兼容）
        use_image_embedding = getattr(self.args, 'use_image_embedding', True)
        # 从配置中读取image_embedding_prob参数，默认1.0（向后兼容）
        image_embedding_prob = getattr(self.args, 'image_embedding_prob', 1.0)
        # 从配置中读取class_proto_num参数，默认1（向后兼容）
        class_proto_num = getattr(self.args, 'class_proto_num', 1)
        # 从配置中读取class_proto_file参数，默认None（向后兼容）
        class_proto_file = getattr(self.args, 'class_proto_file', None)
        # 从配置中读取class_proto_sampling参数，默认'uniform'（向后兼容）
        class_proto_sampling = getattr(self.args, 'class_proto_sampling', 'uniform')
        # 从配置中读取class_proto_list参数，默认None
        class_proto_list = getattr(self.args, 'class_proto_list', None)
        # 使用build_doseg_dataset，train和val都用DOSegDataset
        # mode参数会传递给DOSegDataset.__init__，用于加载对应的嵌入文件
        return build_doseg_dataset(
            self.args, img_path, batch, self.data, mode=mode, rect=mode == "val", stride=gs,
            use_image_embedding=use_image_embedding,
            image_embedding_prob=image_embedding_prob,
            class_proto_num=class_proto_num,
            class_proto_file=class_proto_file,
            class_proto_sampling=class_proto_sampling,
            class_proto_list=class_proto_list
        )

    def preprocess_batch(self, batch):
        """
        预处理批次，提取texts字段

        参考YOLOETrainer.preprocess_batch的实现（第58-60行）
        """
        batch = super().preprocess_batch(batch)
        if "texts" in batch:
            # 确保txt_feats的dtype和device与img保持一致
            batch["txt_feats"] = batch["texts"].to(self.device, dtype=batch["img"].dtype)
        return batch

    def plot_training_labels(self):
        """跳过绘制训练标签（可选实现）"""
        pass

    def final_eval(self):
        """
        最终评估方法

        说明：
        - YOLOE中用于设置评估数据的yolo_data配置
        - DOSeg使用doseg_data配置，可能不需要重写
        - 如需要，可以参考YOLOE的实现（第101-105行）
        """
        return super().final_eval()

