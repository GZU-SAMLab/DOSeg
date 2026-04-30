# Ultralytics YOLO 🚀, AGPL-3.0 license

from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.models.yolo.segment import SegmentationPredictor
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.tasks import DOSegModel, DOSegSegModel


class DOSegDetectPredictor(DetectionPredictor):
    """
    DOSeg检测推理器
    支持文本嵌入的推理
    
    注意：DOSeg使用标准的DetectionPredictor
    文本嵌入通过model.predict的tpe参数传递
    """

    pass


class DOSegSegPredictor(SegmentationPredictor):
    """
    DOSeg分割推理器
    支持文本嵌入的推理
    
    注意：DOSeg使用标准的SegmentationPredictor
    文本嵌入通过tpe属性传递
    """
    
    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        """初始化DOSeg分割推理器"""
        super().__init__(cfg, overrides, _callbacks)
        self.tpe = None  # 存储文本嵌入
        self.fuse = True  # 默认启用fuse（与model.predict保持一致）
    
    def set_tpe(self, tpe):
        """
        设置文本嵌入
        
        Args:
            tpe (torch.Tensor): 文本嵌入，形状为 [batch, num_classes, embed_dim]
        """
        self.tpe = tpe
    
    def inference(self, im, *args, **kwargs):
        """
        执行推理，传递文本嵌入给模型
        
        参考验证代码的实现方式：
        1. 如果是AutoBackend，获取实际模型（model.model）
        2. 直接调用actual_model.predict()传递tpe参数
        
        Args:
            im (torch.Tensor): 预处理后的图像
            *args: 其他位置参数
            **kwargs: 其他关键字参数
        """
        # 获取实际模型（如果是AutoBackend，使用model.model；否则直接使用model）
        actual_model = self.model.model if isinstance(self.model, AutoBackend) else self.model
        is_doseg = isinstance(actual_model, (DOSegModel, DOSegSegModel))
        
        # 如果有文本嵌入且是DOSeg模型，直接调用predict方法传递tpe
        if is_doseg and self.tpe is not None:
            # DOSeg模型且有文本嵌入，使用predict传递tpe
            return actual_model.predict(im, augment=self.args.augment, tpe=self.tpe)
        elif is_doseg and self.tpe is None:
            # DOSeg模型但txt_feats为None，尝试不使用txt_feats（模型内部会使用默认值）
            return actual_model.predict(im, augment=self.args.augment, tpe=None)
        else:
            # 回退到标准调用（非DOSeg模型或没有文本嵌入）
            return super().inference(im, *args, **kwargs)

