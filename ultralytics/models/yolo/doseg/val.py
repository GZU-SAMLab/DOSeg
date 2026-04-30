# Ultralytics YOLO 🚀, AGPL-3.0 license

import json
from pathlib import Path

import torch

from ultralytics.data.utils import check_cls_dataset, check_det_dataset
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.models import yolo
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.nn.tasks import DOSegModel, DOSegSegModel
from ultralytics.utils import LOGGER, TQDM, callbacks, colorstr, emojis
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.ops import Profile
from ultralytics.utils.torch_utils import de_parallel, select_device, smart_inference_mode


class DOSegValidatorMixin:
    """
    DOSeg验证器Mixin
    参考YOLOEValidatorMixin的实现，添加texts预处理
    """

    def preprocess(self, batch):
        """
        预处理batch，提取txt_feats

        参考YOLOEValidatorMixin.preprocess的实现
        """
        batch = super().preprocess(batch)
        if "texts" in batch:
            # 关键修复：确保txt_feats的dtype和device与img保持一致
            # 这在使用half精度验证时特别重要
            batch["txt_feats"] = batch["texts"].to(batch["img"].device, dtype=batch["img"].dtype)
        return batch

    @smart_inference_mode()
    def __call__(self, trainer=None, model=None):
        """
        重写__call__方法，完全参考BaseValidator.__call__的实现

        唯一修改：在Inference部分支持传递txt_feats给model.predict

        参考：BaseValidator.__call__的完整实现（ultralytics/engine/validator.py第106-230行）
        """
        # 完全复制BaseValidator的逻辑
        self.training = trainer is not None
        augment = self.args.augment and (not self.training)
        if self.training:
            self.device = trainer.device
            self.data = trainer.data
            # force FP16 val during training
            self.args.half = self.device.type != "cpu" and trainer.amp
            model = trainer.ema.ema or trainer.model
            model = model.half() if self.args.half else model.float()
            self.loss = torch.zeros_like(trainer.loss_items, device=trainer.device)
            self.args.plots &= trainer.stopper.possible_stop or (trainer.epoch == trainer.epochs - 1)
            model.eval()
        else:
            if str(self.args.model).endswith(".yaml"):
                LOGGER.warning("WARNING ⚠️ validating an untrained model YAML will result in 0 mAP.")
            callbacks.add_integration_callbacks(self)
            model = AutoBackend(
                weights=model or self.args.model,
                device=select_device(self.args.device, self.args.batch),
                dnn=self.args.dnn,
                data=self.args.data,
                fp16=self.args.half,
            )
            self.device = model.device
            self.args.half = model.fp16
            stride, pt, jit, engine = model.stride, model.pt, model.jit, model.engine
            imgsz = check_imgsz(self.args.imgsz, stride=stride)
            if engine:
                self.args.batch = model.batch_size
            elif not pt and not jit:
                self.args.batch = model.metadata.get("batch", 1)
                LOGGER.info(f"Setting batch={self.args.batch} input of shape ({self.args.batch}, 3, {imgsz}, {imgsz})")

            if str(self.args.data).split(".")[-1] in {"yaml", "yml"}:
                self.data = check_det_dataset(self.args.data)
            elif self.args.task == "classify":
                self.data = check_cls_dataset(self.args.data, split=self.args.split)
            else:
                raise FileNotFoundError(emojis(f"Dataset '{self.args.data}' for task={self.args.task} not found ❌"))

            if self.device.type in {"cpu", "mps"}:
                self.args.workers = 0
            if not pt:
                self.args.rect = False
            self.stride = model.stride
            self.dataloader = self.dataloader or self.get_dataloader(self.data.get(self.args.split), self.args.batch)

            model.eval()
            model.warmup(imgsz=(1 if pt else self.args.batch, 3, imgsz, imgsz))

        self.run_callbacks("on_val_start")
        dt = (
            Profile(device=self.device),
            Profile(device=self.device),
            Profile(device=self.device),
            Profile(device=self.device),
        )
        bar = TQDM(self.dataloader, desc=self.get_desc(), total=len(self.dataloader))
        self.init_metrics(de_parallel(model))
        self.jdict = []
        for batch_i, batch in enumerate(bar):
            self.run_callbacks("on_val_batch_start")
            self.batch_i = batch_i
            # Preprocess
            with dt[0]:
                batch = self.preprocess(batch)

            # Inference - 关键修复：支持传递txt_feats，包括AutoBackend情况
            with dt[1]:
                txt_feats = batch.get("txt_feats", None)
                
                # 获取实际模型（如果是AutoBackend，使用model.model；如果是训练过程，model已经是实际模型）
                actual_model = model.model if isinstance(model, AutoBackend) else model
                is_doseg = isinstance(actual_model, (DOSegModel, DOSegSegModel))
                
                # 关键修复：确保DOSeg模型使用txt_feats
                if is_doseg and txt_feats is not None:
                    # DOSeg模型且有文本嵌入，使用predict传递tpe
                    preds = actual_model.predict(batch["img"], augment=augment, tpe=txt_feats)
                elif is_doseg and txt_feats is None:
                    # DOSeg模型但txt_feats为None，尝试不使用txt_feats（模型内部会使用默认值）
                    preds = actual_model.predict(batch["img"], augment=augment, tpe=None)
                elif hasattr(model, "predict") and txt_feats is not None:
                    # 其他有predict方法的模型（非AutoBackend情况）
                    preds = model.predict(batch["img"], augment=augment, tpe=txt_feats)
                else:
                    # 回退到标准调用（非DOSeg模型）
                    preds = model(batch["img"], augment=augment)

            # Loss
            with dt[2]:
                if self.training:
                    # 训练过程中使用actual_model计算loss（如果是AutoBackend需要获取实际模型）
                    loss_model = actual_model if isinstance(model, AutoBackend) else model
                    self.loss += loss_model.loss(batch, preds)[1]

            # Postprocess
            with dt[3]:
                preds = self.postprocess(preds)

            self.update_metrics(preds, batch)
            if self.args.plots and batch_i < 3:
                self.plot_val_samples(batch, batch_i)
                self.plot_predictions(batch, preds, batch_i)

            self.run_callbacks("on_val_batch_end")
        stats = self.get_stats()
        self.check_stats(stats)
        self.speed = dict(zip(self.speed.keys(), (x.t / len(self.dataloader.dataset) * 1e3 for x in dt)))
        self.finalize_metrics()
        if not (self.args.save_json and self.jdict):
            LOGGER.info("\n")
            self.print_results()
        self.run_callbacks("on_val_end")
        if self.training:
            model.float()

            if self.args.save_json and self.jdict:
                with open(str(self.save_dir / "predictions.json"), "w") as f:
                    LOGGER.info(f"Saving {f.name}...")
                    json.dump(self.jdict, f)
                stats = self.eval_json(stats)
                stats["fitness"] = stats["metrics/mAP50-95(B)"]

            results = {**stats, **trainer.label_loss_items(self.loss.cpu() / len(self.dataloader), prefix="val")}
            return {k: round(float(v), 5) for k, v in results.items()}
        else:
            LOGGER.info(
                "Speed: {:.1f}ms preprocess, {:.1f}ms inference, {:.1f}ms loss, {:.1f}ms postprocess per image".format(
                    *tuple(self.speed.values())
                )
            )
            if self.args.save_json and self.jdict:
                with open(str(self.save_dir / "predictions.json"), "w") as f:
                    LOGGER.info(f"Saving {f.name}...")
                    json.dump(self.jdict, f)
                stats = self.eval_json(stats)
            if self.args.plots or self.args.save_json:
                LOGGER.info(f"Results saved to {colorstr('bold', self.save_dir)}")
            return stats


class DOSegDetectValidator(DOSegValidatorMixin, DetectionValidator):
    """
    DOSeg检测验证器
    参考YOLOEDetectValidator的实现
    """
    
    def build_dataset(self, img_path, mode="val", batch=None):
        """
        构建DOSeg数据集用于验证
        
        Args:
            img_path (str): 图像文件夹路径
            mode (str): train或val模式
            batch (int): batch大小
            
        Returns:
            DOSegDataset
            
        说明：
            - 重写父类方法，使用build_doseg_dataset而不是build_yolo_dataset
            - 这样可以确保验证时加载文本嵌入（texts字段）
        """
        from ultralytics.data import build_doseg_dataset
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
        # ture_predict: 验证时使用caption匹配原型替换文本槽位
        ture_predict = getattr(self.args, 'ture_predict', False)
        return build_doseg_dataset(
            self.args, img_path, batch, self.data, mode=mode, stride=self.stride, load_vp=False,
            use_image_embedding=use_image_embedding,
            image_embedding_prob=image_embedding_prob,
            class_proto_num=class_proto_num,
            class_proto_file=class_proto_file,
            class_proto_sampling=class_proto_sampling,
            class_proto_list=class_proto_list,
            ture_predict=ture_predict,
        )


class DOSegSegValidator(DOSegValidatorMixin, SegmentationValidator):
    """
    DOSeg分割验证器
    参考YOLOESegValidator的实现
    """
    
    def build_dataset(self, img_path, mode="val", batch=None):
        """
        构建DOSeg数据集用于验证
        
        Args:
            img_path (str): 图像文件夹路径
            mode (str): train或val模式
            batch (int): batch大小
            
        Returns:
            DOSegDataset
            
        说明：
            - 重写父类方法，使用build_doseg_dataset而不是build_yolo_dataset
            - 这样可以确保验证时加载文本嵌入（texts字段）
        """
        from ultralytics.data import build_doseg_dataset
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
        # ture_predict: 验证时使用caption匹配原型替换文本槽位
        ture_predict = getattr(self.args, 'ture_predict', False)
        return build_doseg_dataset(
            self.args, img_path, batch, self.data, mode=mode, stride=self.stride, load_vp=False,
            use_image_embedding=use_image_embedding,
            image_embedding_prob=image_embedding_prob,
            class_proto_num=class_proto_num,
            class_proto_file=class_proto_file,
            class_proto_sampling=class_proto_sampling,
            class_proto_list=class_proto_list,
            ture_predict=ture_predict,
        )

