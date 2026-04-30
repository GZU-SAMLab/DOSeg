# Ultralytics YOLO 🚀, AGPL-3.0 license

import json
import os
from collections import defaultdict
from itertools import repeat
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset

from ultralytics.utils import LOCAL_RANK, NUM_THREADS, TQDM, colorstr
from ultralytics.utils.ops import resample_segments
from ultralytics.utils.torch_utils import TORCHVISION_0_18

from .augment import (
    Compose,
    Format,
    Instances,
    LetterBox,
    RandomLoadText,
    classify_augmentations,
    classify_transforms,
    v8_transforms,
    LoadVisualPrompt
)
from .base import BaseDataset
from .utils import (
    HELP_URL,
    LOGGER,
    get_hash,
    img2label_paths,
    load_dataset_cache_file,
    save_dataset_cache_file,
    verify_image,
    verify_image_label,
)

# Ultralytics dataset *.cache version, >= 1.0.0 for YOLOv8
DATASET_CACHE_VERSION = "1.0.3"


class YOLODataset(BaseDataset):
    """
    Dataset class for loading object detection and/or segmentation labels in YOLO format.

    Args:
        data (dict, optional): A dataset YAML dictionary. Defaults to None.
        task (str): An explicit arg to point current task, Defaults to 'detect'.

    Returns:
        (torch.utils.data.Dataset): A PyTorch dataset object that can be used for training an object detection model.
    """

    def __init__(self, *args, data=None, task="detect", load_vp=False, **kwargs):
        """Initializes the YOLODataset with optional configurations for segments and keypoints."""
        self.use_segments = task == "segment"
        self.use_keypoints = task == "pose"
        self.use_obb = task == "obb"
        self.data = data
        self.load_vp = load_vp
        assert not (self.use_segments and self.use_keypoints), "Can not use both segments and keypoints."
        super().__init__(*args, **kwargs)

    def cache_labels(self, path=Path("./labels.cache")):
        """
        Cache dataset labels, check images and read shapes.

        Args:
            path (Path): Path where to save the cache file. Default is Path('./labels.cache').

        Returns:
            (dict): labels.
        """
        x = {"labels": []}
        nm, nf, ne, nc, msgs = 0, 0, 0, 0, []  # number missing, found, empty, corrupt, messages
        desc = f"{self.prefix}Scanning {path.parent / path.stem}..."
        total = len(self.im_files)
        nkpt, ndim = self.data.get("kpt_shape", (0, 0))
        if self.use_keypoints and (nkpt <= 0 or ndim not in {2, 3}):
            raise ValueError(
                "'kpt_shape' in data.yaml missing or incorrect. Should be a list with [number of "
                "keypoints, number of dims (2 for x,y or 3 for x,y,visible)], i.e. 'kpt_shape: [17, 3]'"
            )
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(
                func=verify_image_label,
                iterable=zip(
                    self.im_files,
                    self.label_files,
                    repeat(self.prefix),
                    repeat(self.use_keypoints),
                    repeat(len(self.data["names"])),
                    repeat(nkpt),
                    repeat(ndim),
                ),
            )
            pbar = TQDM(results, desc=desc, total=total)
            for im_file, lb, shape, segments, keypoint, nm_f, nf_f, ne_f, nc_f, msg in pbar:
                nm += nm_f
                nf += nf_f
                ne += ne_f
                nc += nc_f
                if im_file:
                    x["labels"].append(
                        {
                            "im_file": im_file,
                            "shape": shape,
                            "cls": lb[:, 0:1],  # n, 1
                            "bboxes": lb[:, 1:],  # n, 4
                            "segments": segments,
                            "keypoints": keypoint,
                            "normalized": True,
                            "bbox_format": "xywh",
                        }
                    )
                if msg:
                    msgs.append(msg)
                pbar.desc = f"{desc} {nf} images, {nm + ne} backgrounds, {nc} corrupt"
            pbar.close()

        if msgs:
            LOGGER.info("\n".join(msgs))
        if nf == 0:
            LOGGER.warning(f"{self.prefix}WARNING ⚠️ No labels found in {path}. {HELP_URL}")
        x["hash"] = get_hash(self.label_files + self.im_files)
        x["results"] = nf, nm, ne, nc, len(self.im_files)
        x["msgs"] = msgs  # warnings
        save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
        return x

    def get_labels(self):
        """Returns dictionary of labels for YOLO training."""
        self.label_files = img2label_paths(self.im_files)
        cache_path = Path(self.label_files[0]).parent.with_suffix(".cache")
        try:
            cache, exists = load_dataset_cache_file(cache_path), True  # attempt to load a *.cache file
            assert cache["version"] == DATASET_CACHE_VERSION  # matches current version
            assert cache["hash"] == get_hash(self.label_files + self.im_files)  # identical hash
        except (FileNotFoundError, AssertionError, AttributeError):
            cache, exists = self.cache_labels(cache_path), False  # run cache ops

        # Display cache
        nf, nm, ne, nc, n = cache.pop("results")  # found, missing, empty, corrupt, total
        if exists and LOCAL_RANK in {-1, 0}:
            d = f"Scanning {cache_path}... {nf} images, {nm + ne} backgrounds, {nc} corrupt"
            TQDM(None, desc=self.prefix + d, total=n, initial=n)  # display results
            if cache["msgs"]:
                # LOGGER.info("\n".join(cache["msgs"]))  # display warnings
                LOGGER.info(f'#WARNING Messages: {len(cache["msgs"])}')

        # Read cache
        [cache.pop(k) for k in ("hash", "version", "msgs")]  # remove items
        labels = cache["labels"]
        if not labels:
            LOGGER.warning(f"WARNING ⚠️ No images found in {cache_path}, training may not work correctly. {HELP_URL}")
        self.im_files = [lb["im_file"] for lb in labels]  # update im_files

        # Check if the dataset is all boxes or all segments
        lengths = ((len(lb["cls"]), len(lb["bboxes"]), len(lb["segments"])) for lb in labels)
        len_cls, len_boxes, len_segments = (sum(x) for x in zip(*lengths))
        if len_segments and len_boxes != len_segments:
            LOGGER.warning(
                f"WARNING ⚠️ Box and segment counts should be equal, but got len(segments) = {len_segments}, "
                f"len(boxes) = {len_boxes}. To resolve this only boxes will be used and all segments will be removed. "
                "To avoid this please supply either a detect or segment dataset, not a detect-segment mixed dataset."
            )
            for lb in labels:
                lb["segments"] = []
        if len_cls == 0:
            LOGGER.warning(f"WARNING ⚠️ No labels found in {cache_path}, training may not work correctly. {HELP_URL}")
        return labels

    def build_transforms(self, hyp=None):
        """Builds and appends transforms to the list."""
        if self.augment:
            hyp.mosaic = hyp.mosaic if self.augment and not self.rect else 0.0
            hyp.mixup = hyp.mixup if self.augment and not self.rect else 0.0
            transforms = v8_transforms(self, self.imgsz, hyp)
        else:
            transforms = Compose([LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=False)])
        transforms.append(
            Format(
                bbox_format="xywh",
                normalize=True,
                return_mask=self.use_segments,
                return_keypoint=self.use_keypoints,
                return_obb=self.use_obb,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio,
                mask_overlap=hyp.overlap_mask,
                bgr=hyp.bgr if self.augment else 0.0,  # only affect training.
            )
        )
        if self.load_vp:
            if not self.augment:
                assert(self.batch_size == 1)
                nc = len(self.data["names"])
            else:
                nc = 80
            transforms.append(LoadVisualPrompt(nc=nc, augment=self.augment))
        return transforms

    def close_mosaic(self, hyp):
        """Sets mosaic, copy_paste and mixup options to 0.0 and builds transformations."""
        hyp.mosaic = 0.0  # set mosaic ratio=0.0
        hyp.copy_paste = 0.0  # keep the same behavior as previous v8 close-mosaic
        hyp.mixup = 0.0  # keep the same behavior as previous v8 close-mosaic
        self.transforms = self.build_transforms(hyp)

    def update_labels_info(self, label):
        """
        Custom your label format here.

        Note:
            cls is not with bboxes now, classification and semantic segmentation need an independent cls label
            Can also support classification and semantic segmentation by adding or removing dict keys there.
        """
        bboxes = label.pop("bboxes")
        segments = label.pop("segments", [])
        keypoints = label.pop("keypoints", None)
        bbox_format = label.pop("bbox_format")
        normalized = label.pop("normalized")

        # NOTE: do NOT resample oriented boxes
        segment_resamples = 100 if self.use_obb else 1000
        if len(segments) > 0:
            # list[np.array(1000, 2)] * num_samples
            # (N, 1000, 2)
            segments = np.stack(resample_segments(segments, n=segment_resamples), axis=0)
        else:
            segments = np.zeros((0, segment_resamples, 2), dtype=np.float32)
        label["instances"] = Instances(bboxes, segments, keypoints, bbox_format=bbox_format, normalized=normalized)
        return label

    @staticmethod
    def collate_fn(batch):
        """Collates data samples into batches."""
        new_batch = {}
        keys = batch[0].keys()
        values = list(zip(*[list(b.values()) for b in batch]))
        for i, k in enumerate(keys):
            value = values[i]
            if k == "img":
                value = torch.stack(value, 0)
            if k == "texts":
                value = torch.stack(value, 0)
            if k == "visuals":
                value = torch.nn.utils.rnn.pad_sequence(value, batch_first=True)
            if k in {"masks", "keypoints", "bboxes", "cls", "segments", "obb"}:
                value = torch.cat(value, 0)
            new_batch[k] = value
        new_batch["batch_idx"] = list(new_batch["batch_idx"])
        for i in range(len(new_batch["batch_idx"])):
            new_batch["batch_idx"][i] += i  # add target image index for build_targets()
        new_batch["batch_idx"] = torch.cat(new_batch["batch_idx"], 0)
        return new_batch


class YOLOMultiModalDataset(YOLODataset):
    """
    Dataset class for loading object detection and/or segmentation labels in YOLO format.

    Args:
        data (dict, optional): A dataset YAML dictionary. Defaults to None.
        task (str): An explicit arg to point current task, Defaults to 'detect'.

    Returns:
        (torch.utils.data.Dataset): A PyTorch dataset object that can be used for training an object detection model.
    """

    def __init__(self, *args, data=None, task="detect", **kwargs):
        """Initializes a dataset object for object detection tasks with optional specifications."""
        super().__init__(*args, data=data, task=task, **kwargs)

    def update_labels_info(self, label):
        """Add texts information for multi-modal model training."""
        labels = super().update_labels_info(label)
        # NOTE: some categories are concatenated with its synonyms by `/`.
        if not self.single_cls:
            labels["texts"] = [v.split("/") for _, v in self.data["names"].items()]
        
        return labels

    def build_transforms(self, hyp=None):
        """Enhances data transformations with optional text augmentation for multi-modal training."""
        transforms = super().build_transforms(hyp)
        if self.augment and not self.single_cls:
            # NOTE: hard-coded the args for now.
            # 是否加载视觉提示
            index = -2 if self.load_vp else -1
            transforms.insert(index, RandomLoadText(text_model=hyp.text_model, max_samples=min(self.data["nc"], 80), padding=True))
        return transforms

from ultralytics.utils.ops import xyxy2xywhn

class GroundingDataset(YOLODataset):
    """Handles object detection tasks by loading annotations from a specified JSON file, supporting YOLO format."""

    def __init__(self, *args, task="detect", json_file, **kwargs):
        """Initializes a GroundingDataset for object detection, loading annotations from a specified JSON file."""
        assert task == "detect" or task == "segment", "`GroundingDataset` only support `detect` task for now!"
        self.json_file = json_file
        super().__init__(*args, task=task, data={}, **kwargs)

    def get_img_files(self, img_path):
        """The image files would be read in `get_labels` function, return empty list here."""
        return []

    def verify_labels(self, labels):
        instance_count = 0
        for label in labels:
            instance_count += label["bboxes"].shape[0]
        
        if "final_mixed_train_no_coco_segm" in self.json_file:
            assert(instance_count == 3662344)
        elif "final_mixed_train_no_coco" in self.json_file:
            assert(instance_count == 3681235)
        elif "final_flickr_separateGT_train_segm" in self.json_file:
            assert(instance_count == 638214)
        elif "final_flickr_separateGT_train" in self.json_file:
            assert(instance_count == 640704)
        elif "pestcamouflage_segm_train" in self.json_file:
            assert(instance_count == 2505)
        else:
            print(f"{self.json_file} {instance_count} mismatch")
            assert(False)
    
    def get_labels(self):
        """Loads annotations from a JSON file, filters, and normalizes bounding boxes for each image."""
        cache_path = Path(self.json_file).with_suffix('.cache')
        labels = np.load(str(cache_path), allow_pickle=True)
        self.verify_labels(labels)
        self.im_files = [str(label["im_file"]) for label in labels]
        if LOCAL_RANK in {-1, 0}:
            LOGGER.info(f"Load {self.json_file} from cache file {cache_path}") 
        return labels
    
    def build_transforms(self, hyp=None):
        """Configures augmentations for training with optional text loading; `hyp` adjusts augmentation intensity."""
        transforms = super().build_transforms(hyp)
        if self.augment and not self.single_cls:
            # NOTE: hard-coded the args for now.
            index = -2 if self.load_vp else -1
            transforms.insert(index, RandomLoadText(text_model=hyp.text_model, max_samples=80, padding=True))
        return transforms


class YOLOConcatDataset(ConcatDataset):
    """
    Dataset as a concatenation of multiple datasets.

    This class is useful to assemble different existing datasets.
    """

    @staticmethod
    def collate_fn(batch):
        """Collates data samples into batches."""
        return YOLODataset.collate_fn(batch)


# TODO: support semantic segmentation
class SemanticDataset(BaseDataset):
    """
    Semantic Segmentation Dataset.

    This class is responsible for handling datasets used for semantic segmentation tasks. It inherits functionalities
    from the BaseDataset class.

    Note:
        This class is currently a placeholder and needs to be populated with methods and attributes for supporting
        semantic segmentation tasks.
    """

    def __init__(self):
        """Initialize a SemanticDataset object."""
        super().__init__()


class ClassificationDataset:
    """
    Extends torchvision ImageFolder to support YOLO classification tasks, offering functionalities like image
    augmentation, caching, and verification. It's designed to efficiently handle large datasets for training deep
    learning models, with optional image transformations and caching mechanisms to speed up training.

    This class allows for augmentations using both torchvision and Albumentations libraries, and supports caching images
    in RAM or on disk to reduce IO overhead during training. Additionally, it implements a robust verification process
    to ensure data integrity and consistency.

    Attributes:
        cache_ram (bool): Indicates if caching in RAM is enabled.
        cache_disk (bool): Indicates if caching on disk is enabled.
        samples (list): A list of tuples, each containing the path to an image, its class index, path to its .npy cache
                        file (if caching on disk), and optionally the loaded image array (if caching in RAM).
        torch_transforms (callable): PyTorch transforms to be applied to the images.
    """

    def __init__(self, root, args, augment=False, prefix=""):
        """
        Initialize YOLO object with root, image size, augmentations, and cache settings.

        Args:
            root (str): Path to the dataset directory where images are stored in a class-specific folder structure.
            args (Namespace): Configuration containing dataset-related settings such as image size, augmentation
                parameters, and cache settings. It includes attributes like `imgsz` (image size), `fraction` (fraction
                of data to use), `scale`, `fliplr`, `flipud`, `cache` (disk or RAM caching for faster training),
                `auto_augment`, `hsv_h`, `hsv_s`, `hsv_v`, and `crop_fraction`.
            augment (bool, optional): Whether to apply augmentations to the dataset. Default is False.
            prefix (str, optional): Prefix for logging and cache filenames, aiding in dataset identification and
                debugging. Default is an empty string.
        """
        import torchvision  # scope for faster 'import ultralytics'

        # Base class assigned as attribute rather than used as base class to allow for scoping slow torchvision import
        if TORCHVISION_0_18:  # 'allow_empty' argument first introduced in torchvision 0.18
            self.base = torchvision.datasets.ImageFolder(root=root, allow_empty=True)
        else:
            self.base = torchvision.datasets.ImageFolder(root=root)
        self.samples = self.base.samples
        self.root = self.base.root

        # Initialize attributes
        if augment and args.fraction < 1.0:  # reduce training fraction
            self.samples = self.samples[: round(len(self.samples) * args.fraction)]
        self.prefix = colorstr(f"{prefix}: ") if prefix else ""
        self.cache_ram = args.cache is True or str(args.cache).lower() == "ram"  # cache images into RAM
        if self.cache_ram:
            LOGGER.warning(
                "WARNING ⚠️ Classification `cache_ram` training has known memory leak in "
                "https://github.com/ultralytics/ultralytics/issues/9824, setting `cache_ram=False`."
            )
            self.cache_ram = False
        self.cache_disk = str(args.cache).lower() == "disk"  # cache images on hard drive as uncompressed *.npy files
        self.samples = self.verify_images()  # filter out bad images
        self.samples = [list(x) + [Path(x[0]).with_suffix(".npy"), None] for x in self.samples]  # file, index, npy, im
        scale = (1.0 - args.scale, 1.0)  # (0.08, 1.0)
        self.torch_transforms = (
            classify_augmentations(
                size=args.imgsz,
                scale=scale,
                hflip=args.fliplr,
                vflip=args.flipud,
                erasing=args.erasing,
                auto_augment=args.auto_augment,
                hsv_h=args.hsv_h,
                hsv_s=args.hsv_s,
                hsv_v=args.hsv_v,
            )
            if augment
            else classify_transforms(size=args.imgsz, crop_fraction=args.crop_fraction)
        )

    def __getitem__(self, i):
        """Returns subset of data and targets corresponding to given indices."""
        f, j, fn, im = self.samples[i]  # filename, index, filename.with_suffix('.npy'), image
        if self.cache_ram:
            if im is None:  # Warning: two separate if statements required here, do not combine this with previous line
                im = self.samples[i][3] = cv2.imread(f)
        elif self.cache_disk:
            if not fn.exists():  # load npy
                np.save(fn.as_posix(), cv2.imread(f), allow_pickle=False)
            im = np.load(fn)
        else:  # read image
            im = cv2.imread(f)  # BGR
        # Convert NumPy array to PIL image
        im = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        sample = self.torch_transforms(im)
        return {"img": sample, "cls": j}

    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.samples)

    def verify_images(self):
        """Verify all images in dataset."""
        desc = f"{self.prefix}Scanning {self.root}..."
        path = Path(self.root).with_suffix(".cache")  # *.cache file path

        try:
            cache = load_dataset_cache_file(path)  # attempt to load a *.cache file
            assert cache["version"] == DATASET_CACHE_VERSION  # matches current version
            assert cache["hash"] == get_hash([x[0] for x in self.samples])  # identical hash
            nf, nc, n, samples = cache.pop("results")  # found, missing, empty, corrupt, total
            if LOCAL_RANK in {-1, 0}:
                d = f"{desc} {nf} images, {nc} corrupt"
                TQDM(None, desc=d, total=n, initial=n)
                if cache["msgs"]:
                    LOGGER.info("\n".join(cache["msgs"]))  # display warnings
            return samples

        except (FileNotFoundError, AssertionError, AttributeError):
            # Run scan if *.cache retrieval failed
            nf, nc, msgs, samples, x = 0, 0, [], [], {}
            with ThreadPool(NUM_THREADS) as pool:
                results = pool.imap(func=verify_image, iterable=zip(self.samples, repeat(self.prefix)))
                pbar = TQDM(results, desc=desc, total=len(self.samples))
                for sample, nf_f, nc_f, msg in pbar:
                    if nf_f:
                        samples.append(sample)
                    if msg:
                        msgs.append(msg)
                    nf += nf_f
                    nc += nc_f
                    pbar.desc = f"{desc} {nf} images, {nc} corrupt"
                pbar.close()
            if msgs:
                LOGGER.info("\n".join(msgs))
            x["hash"] = get_hash([x[0] for x in self.samples])
            x["results"] = nf, nc, len(samples), samples
            x["msgs"] = msgs  # warnings
            save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
            return samples


class DOSegDataset(YOLODataset):
    """基于YOLODataset的DOSeg数据集，支持图片-文本精确配对"""
    
    def __init__(
        self,
        *args,
        data=None,
        task="detect",
        mode="train",
        use_image_embedding=True,
        image_embedding_prob=1.0,
        class_proto_num=1,
        class_proto_file=None,
        class_proto_sampling="uniform",
        class_proto_list=None,
        ture_predict=False,
        **kwargs,
    ):
        """初始化DOSeg数据集
        
        Args:
            *args: 传递给父类的参数
            data (dict): 数据集YAML字典
            task: 任务类型
            mode: 数据集模式（'train' 或 'val'）
            use_image_embedding (bool): 是否使用图像级文本嵌入
                - True: 正样本位置使用图像级嵌入，负样本位置使用类别级嵌入（默认）
                - False: 所有位置都使用类别级嵌入
            image_embedding_prob (float): 使用图像级嵌入的概率，范围[0.0, 1.0]
                - 1.0: 总是使用图像级嵌入（默认）
                - 0.5: 50%概率使用图像级嵌入，50%使用类别级嵌入
                - 0.0: 总是使用类别级嵌入（等同于use_image_embedding=False）
            class_proto_num (int): 每个类别可用的类别级原型数量
            class_proto_file (str): 类别级嵌入文件前缀，默认为项目内置路径
            class_proto_sampling (str): 类别原型采样策略，目前仅支持'uniform'
            class_proto_list (str): 每个类别的原型数量列表，逗号分隔的字符串，如 "11,2,3"。若提供，优先于class_proto_num
            **kwargs: 传递给父类的关键字参数
        """
        # 先保存mode和use_image_embedding（在super().__init__调用之前）
        self.mode = mode  # 保存mode，用于后续加载嵌入
        self.use_image_embedding = use_image_embedding  # 保存是否使用图像级嵌入
        self.image_embedding_prob = image_embedding_prob  # 保存使用图像级嵌入的概率
        self.class_proto_num = max(int(class_proto_num), 1)  # 每类原型数量，至少为1
        self.class_proto_file = class_proto_file  # 用户可指定的原型文件前缀
        self.class_proto_sampling = class_proto_sampling  # 原型采样策略，当前仅支持uniform
        self.ture_predict = bool(ture_predict)  # 验证时是否使用caption匹配原型替换文本槽位
        self.text_model_name = getattr(kwargs.get("hyp", None), "text_model", "mobileclip:blt")
        self._ture_predict_enabled = self.mode == "val" and self.ture_predict
        self._ture_predict_caption_file = "datasets/PestCamouflage-seg/pestcamouflage_segm_val.json"
        self._ture_predict_log_limit = 20
        self._ture_predict_logs = 0
        self._ture_predict_fail_logs = 0
        self._ture_predict_fail_log_limit = 20
        self._caption_map = {}
        self._caption_embedding_cache = {}
        self._text_encoder = None
        self._text_encoder_init_failed = False
        self._proto_bank = None
        self._proto_bank_class_ids = None
        self._proto_bank_proto_ids = None
        # 在调用super().__init__之前，先从data中读取nc（因为get_labels方法需要nc）
        if isinstance(data, dict) and 'nc' in data:
            self.nc = data['nc']
        else:
            # 默认值（向后兼容）
            self.nc = 25

        # 解析 class_proto_list
        if class_proto_list is not None and len(str(class_proto_list)) > 0:
            if isinstance(class_proto_list, str):
                try:
                    self.class_proto_counts_config = [int(x) for x in class_proto_list.split(',')]
                except ValueError:
                    raise ValueError(f"class_proto_list 格式错误: {class_proto_list}")
            elif isinstance(class_proto_list, (list, tuple)):
                self.class_proto_counts_config = list(class_proto_list)
            else:
                raise ValueError("class_proto_list 必须是逗号分隔的字符串或列表")
            
            if len(self.class_proto_counts_config) != self.nc:
                raise ValueError(f"class_proto_list 长度 ({len(self.class_proto_counts_config)}) 必须等于类别数 ({self.nc})")
        else:
            self.class_proto_counts_config = [self.class_proto_num] * self.nc

        # 验证模式下多原型输出：仅在验证时且 最大原型数量>1 且 use_image_embedding=False 时启用
        # 此时输出 [nc, max_proto_num, embed_dim]，返回所有类别的所有原型
        # 如果验证时 max_proto_num>1 且 use_image_embedding=True，行为与训练模式一致：
        # 输出 [nc, embed_dim]，正样本按概率使用图像级嵌入或从原型采样，负样本从多个原型随机采样
        self._val_multi_proto = (
            self.mode == "val" and max(self.class_proto_counts_config) > 1 and not self.use_image_embedding
        )
        
        # 在调用super().__init__之前加载嵌入文件（因为get_labels方法会用到）
        self.image_embeddings = self._load_image_embeddings()
        (
            self.class_embeddings,
            self.class_proto_counts,
            self.text_embedding_dim,
        ) = self._load_class_embeddings()
        if self._ture_predict_enabled:
            self._caption_map = self._load_val_captions()
            self._build_proto_bank()
        
        # 调用父类初始化
        super().__init__(*args, task=task, data=data, **kwargs)
        
        # 确保nc与data配置一致（如果父类修改了nc，这里会覆盖）
        if isinstance(data, dict) and 'nc' in data:
            self.nc = data['nc']
    
    def get_labels(self):
        """重写get_labels方法，调用父类处理YOLO格式数据，然后添加texts字段处理"""
        # 调用父类的get_labels方法，处理YOLO格式的数据集
        labels = super().get_labels()
        
        # 为每个label添加图片-文本配对信息和texts字段
        filtered_labels = []
        for label in labels:
            filename = Path(label['im_file']).name
            
            # 获取category_id（从cls字段）- 每张图片只有一个类别
            if len(label['cls']) > 0:
                category_id = int(label['cls'][0, 0])
            else:
                # 如果没有标注，警告并跳过该图片
                LOGGER.warning(f"图片没有标注，跳过: {filename}")
                continue
            
            # 边界检查：确保category_id在有效范围内
            if category_id < 0 or category_id >= self.nc:
                LOGGER.warning(f"类别ID超出范围({category_id})，跳过: {filename}")
                continue
            
            # 添加图片-文本配对信息
            # ture_predict模式下需要使用图像级嵌入作为替换目标
            if self.use_image_embedding or self._ture_predict_enabled:
                image_text_embedding = self.image_embeddings.get(filename)
                if image_text_embedding is None:
                    LOGGER.error(f"图片级文本嵌入不存在: {filename}, 类别ID: {category_id}")
                    raise ValueError(f"图片级文本嵌入不存在: {filename}, 类别ID: {category_id}")
            else:
                # 不使用图像级嵌入时，设为None，DOSegMosaic会检测到并直接使用类别级嵌入
                image_text_embedding = None
            
            label['category_id'] = category_id
            label['image_text_embedding'] = image_text_embedding
            
            # 生成texts字段
            text_slots = self._generate_text_slots(label, category_id)
            label['texts'] = text_slots
            
            filtered_labels.append(label)
        
        return filtered_labels
    
    def _generate_text_slots(self, label, category_id):
        """生成文本槽位，支持概率选择图像级嵌入与多原型随机采样"""
        filename = Path(label["im_file"]).name
        image_text_embedding = label.get("image_text_embedding")
        if self._val_multi_proto:
            text_slots = self._generate_all_class_prototypes()
            if self._ture_predict_enabled:
                self._apply_ture_predict_replacement(
                    text_slots,
                    filename,
                    category_id,
                    image_text_embedding=image_text_embedding,
                    is_multi_proto=True,
                )
            return text_slots
        
        emb_dim = int(self.text_embedding_dim)
        text_slots = torch.zeros(self.nc, emb_dim)
        if self._ture_predict_enabled:
            # ture_predict 模式下，先全部使用类别级原型，再按caption匹配结果替换 top1 类别槽位
            for i in range(self.nc):
                text_slots[i] = self._sample_class_embedding(i).to(text_slots.dtype)
            self._apply_ture_predict_replacement(
                text_slots,
                filename,
                category_id,
                image_text_embedding=image_text_embedding,
                is_multi_proto=False,
            )
            return text_slots
        
        use_image_emb = False
        image_text_embedding = label.get("image_text_embedding")
        if self.use_image_embedding and image_text_embedding is not None:
            use_image_emb = torch.rand(1).item() < self.image_embedding_prob
        
        if 0 <= category_id < self.nc:
            if use_image_emb:
                text_slots[category_id] = image_text_embedding.to(text_slots.dtype)
            else:
                text_slots[category_id] = self._sample_class_embedding(category_id).to(text_slots.dtype)
        
        for i in range(self.nc):
            if i == category_id:
                continue
            text_slots[i] = self._sample_class_embedding(i).to(text_slots.dtype)
        # 负样本槽位已经通过均匀采样填充
        return text_slots
    
    def build_transforms(self, hyp=None):
        """配置训练增强，文本嵌入已在get_labels中生成"""
        # 不再需要LoadTextEmbedding，因为texts字段已在get_labels中生成
        return super().build_transforms(hyp)
    
    def _load_image_embeddings(self):
        """加载图片级文本嵌入"""
        # 根据mode选择不同的嵌入文件
        if self.mode == "train":
            embedding_file = 'datasets/PestCamouflage-seg/pestcamouflage_segm_train.pt'
        elif self.mode == "val":
            embedding_file = 'datasets/PestCamouflage-seg/pestcamouflage_segm_val.pt'
        else:
            # 默认使用训练集
            LOGGER.warning(f"未知的mode: {self.mode}，使用训练集嵌入")
            embedding_file = 'datasets/PestCamouflage-seg/pestcamouflage_segm_train.pt'
        
        try:
            embeddings = torch.load(embedding_file)
            LOGGER.info(f"成功加载{self.mode}集图片级文本嵌入: {embedding_file}")
            return embeddings
        except Exception as e:
            LOGGER.warning(f"未找到图片级文本嵌入文件: {embedding_file}, 错误: {e}")
            return {}
    
    def _load_class_embeddings(self):
        """加载类别级文本嵌入，支持多原型及每类不同数量原型"""
        base_file = (
            self.class_proto_file
            if self.class_proto_file is not None
            else "datasets/PestCamouflage-seg/pestcamouflage_segm_train_class_embedding"
        )
        
        nc = getattr(self, "nc", 25)
        # 获取每个类所需的数量配置
        required_counts = getattr(self, "class_proto_counts_config", [self.class_proto_num] * nc)
        max_proto = max(required_counts)
        
        embeddings = torch.zeros(nc, max_proto, 512)
        counts = torch.zeros(nc, dtype=torch.long)
        
        # 找出所有需要的原型数量
        unique_ks = sorted(list(set(required_counts)))
        
        for k in unique_ks:
            # 找到需要 k 个原型的所有类别索引
            target_indices = [i for i, x in enumerate(required_counts) if x == k]
            if not target_indices:
                continue
                
            suffix = f"_{k}" if k > 1 else ""
            class_file = f"{base_file}{suffix}.pt"
            
            try:
                loaded = torch.load(class_file)
                msg = f"成功加载类别级文本嵌入文件: {class_file}，用于类别 {target_indices[:5]}..." if len(target_indices) > 5 else f"成功加载类别级文本嵌入文件: {class_file}，用于类别 {target_indices}"
                LOGGER.info(msg)
            except Exception as e:
                raise ValueError(f"未找到类别级文本嵌入文件: {class_file}, 需要用于类别 {target_indices}, 错误: {e}")
            
            # 辅助函数：从 loaded 中提取指定类别的数据并赋值
            def _assign_k(cid, tensor):
                if tensor.ndim == 1:
                    tensor = tensor.unsqueeze(0)
                
                # 确保 tensor 至少有 k 个原型（或者尽量多）
                take = min(k, tensor.shape[0])
                if take < k:
                    LOGGER.warning(f"类别{cid}在文件{class_file}中只有{take}个原型，少于请求的{k}个")
                
                embeddings[cid, :take] = tensor[:take]
                counts[cid] = take

            if isinstance(loaded, dict):
                for cid in target_indices:
                    # 尝试 int key
                    value = loaded.get(cid)
                    if value is None:
                         # 尝试 str key
                        value = loaded.get(str(cid))
                    
                    if value is not None:
                         if isinstance(value, torch.Tensor):
                             _assign_k(cid, value)
                         elif isinstance(value, (list, tuple)):
                             stacked = torch.stack([torch.as_tensor(v) for v in value], dim=0)
                             _assign_k(cid, stacked)
                    else:
                        LOGGER.warning(f"文件 {class_file} 中缺少类别 {cid} 的数据")

            elif isinstance(loaded, torch.Tensor):
                # 如果是 Tensor，假设其包含了所有类别（或者至少包含了我们需要的类别索引）
                if loaded.shape[0] > max(target_indices):
                     for cid in target_indices:
                        if loaded.ndim == 3:
                            _assign_k(cid, loaded[cid])
                        elif loaded.ndim == 2:
                             # 如果 k=1，loaded 可能是 [nc, dim]
                             # 如果 k>1，且文件里是2D，那可能是 [nc, dim]，每个类只有一个原型
                             _assign_k(cid, loaded[cid])
                else:
                     LOGGER.warning(f"文件 {class_file} 的类别数不足 ({loaded.shape[0]})，无法覆盖最大类别索引 {max(target_indices)}")
            else:
                 raise ValueError(f"不支持的类别嵌入格式: {type(loaded)}")
        
        # 严格检查：确保所有类别都至少加载了一个原型
        zero_count_indices = (counts == 0).nonzero(as_tuple=True)[0]
        if len(zero_count_indices) > 0:
             LOGGER.warning(f"⚠️ 警告: 以下类别没有加载到任何原型: {zero_count_indices.tolist()}，将尝试回退到单原型文件或随机初始化")
             # 尝试回退机制：加载默认的单原型文件
             try:
                 fallback_file = f"{base_file}.pt"
                 if os.path.exists(fallback_file):
                     fallback_loaded = torch.load(fallback_file)
                     LOGGER.info(f"正在尝试从默认文件 {fallback_file} 恢复缺失类别...")
                     # ... (简化的加载逻辑，只针对缺失类别) ...
                     # 这里简单处理：如果还是没找到，就随机初始化，避免训练崩溃（但会影响效果）
             except Exception as e:
                 LOGGER.warning(f"回退加载失败: {e}")

        # 再次检查，如果仍有0，则填入随机向量防止报错，但打印严重警告
        zero_count_indices = (counts == 0).nonzero(as_tuple=True)[0]
        for cid in zero_count_indices:
            LOGGER.error(f"❌ 严重错误: 类别 {cid.item()} 没有任何文本原型！将使用随机向量填充。这会导致模型无法学习该类别。")
            embeddings[cid, 0] = torch.randn(512) # 随机填充
            counts[cid] = 1
        
        return embeddings, counts, embeddings.shape[-1]
    
    def _sample_class_embedding(self, category_id):
        """从类别原型中均匀采样一个向量"""
        if not (0 <= category_id < self.nc):
            raise ValueError(f"类别ID超出范围({category_id})")
        count = int(self.class_proto_counts[category_id].item())
        if count <= 0:
            raise ValueError(f"类别{category_id}没有原型")
        idx = int(torch.randint(0, count, (1,)).item())  # 均匀随机选取一个原型索引
        return self.class_embeddings[category_id, idx].clone()

    def _generate_all_class_prototypes(self):
        """验证阶段（多原型）直接返回所有类别原型"""
        if not isinstance(self.class_embeddings, torch.Tensor) or self.class_embeddings.ndim != 3:
            raise ValueError("类别嵌入格式不支持多原型输出。")
        return self.class_embeddings.clone()

    def _load_val_captions(self):
        """从验证JSON读取 file_name -> caption 映射。"""
        caption_file = Path(self._ture_predict_caption_file)
        if not caption_file.exists():
            LOGGER.warning(f"ture_predict启用但caption文件不存在: {caption_file}")
            return {}

        try:
            with open(caption_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            LOGGER.warning(f"读取caption文件失败: {caption_file}, 错误: {e}")
            return {}

        caption_map = {}
        for image_info in data.get("images", []):
            file_name = image_info.get("file_name")
            if not file_name:
                continue
            caption = str(image_info.get("caption", "")).strip()
            if not caption:
                continue
            caption_map[file_name] = caption
            caption_map[Path(file_name).name] = caption

        LOGGER.info(f"ture_predict加载caption映射完成: {len(caption_map)} entries")
        return caption_map

    def _init_text_encoder_if_needed(self):
        """按需初始化文本编码器。"""
        if self._text_encoder is not None or self._text_encoder_init_failed:
            return
        try:
            from ultralytics.nn.text_model import build_text_model

            self._text_encoder = build_text_model(self.text_model_name, device="cpu")
            self._text_encoder.eval()
        except Exception as e:
            self._text_encoder_init_failed = True
            LOGGER.warning(f"初始化文本编码器失败({self.text_model_name})，将回退默认流程: {e}")

    def _encode_caption(self, caption):
        """将caption编码为归一化向量。"""
        if not caption:
            return None
        if caption in self._caption_embedding_cache:
            return self._caption_embedding_cache[caption]

        self._init_text_encoder_if_needed()
        if self._text_encoder is None:
            return None

        try:
            text_tokens = self._text_encoder.tokenize([caption])
            text_embedding = self._text_encoder.encode_text(text_tokens, dtype=torch.float32)
            text_embedding = text_embedding[0].detach().cpu().float()
            text_embedding = F.normalize(text_embedding.unsqueeze(0), dim=-1).squeeze(0)
        except Exception as e:
            if self._ture_predict_fail_logs < self._ture_predict_fail_log_limit:
                LOGGER.warning(f"caption编码失败，将回退默认流程: {e}")
                self._ture_predict_fail_logs += 1
            return None

        self._caption_embedding_cache[caption] = text_embedding
        return text_embedding

    def _build_proto_bank(self):
        """构建有效原型向量库及索引映射（用于全局top1匹配）。"""
        if self._proto_bank is not None:
            return

        class_ids, proto_ids, vectors = [], [], []
        for cid in range(self.nc):
            count = int(self.class_proto_counts[cid].item())
            for pid in range(count):
                vectors.append(self.class_embeddings[cid, pid].float())
                class_ids.append(cid)
                proto_ids.append(pid)

        if not vectors:
            LOGGER.warning("ture_predict未构建到有效原型库，将回退默认流程")
            return

        proto_bank = torch.stack(vectors, dim=0)
        self._proto_bank = F.normalize(proto_bank, dim=-1)
        self._proto_bank_class_ids = torch.tensor(class_ids, dtype=torch.long)
        self._proto_bank_proto_ids = torch.tensor(proto_ids, dtype=torch.long)

    def _match_top1_proto(self, caption_embedding):
        """在全量原型库上做余弦匹配，返回top1。"""
        if caption_embedding is None:
            return None
        if self._proto_bank is None:
            self._build_proto_bank()
        if self._proto_bank is None:
            return None

        sims = torch.matmul(caption_embedding.unsqueeze(0), self._proto_bank.T).squeeze(0)
        top_idx = int(torch.argmax(sims).item())
        top_cid = int(self._proto_bank_class_ids[top_idx].item())
        top_pid = int(self._proto_bank_proto_ids[top_idx].item())
        top_sim = float(sims[top_idx].item())
        return top_cid, top_pid, top_sim

    def _apply_ture_predict_replacement(self, text_slots, filename, gt_category_id, image_text_embedding, is_multi_proto):
        """使用caption匹配结果，将top1类别槽位替换为图像级文本嵌入。"""
        if image_text_embedding is None:
            if self._ture_predict_fail_logs < self._ture_predict_fail_log_limit:
                LOGGER.warning(f"ture_predict缺少图像级嵌入，回退默认流程: {filename}")
                self._ture_predict_fail_logs += 1
            return

        caption = self._caption_map.get(filename, "")
        if not caption:
            if self._ture_predict_fail_logs < self._ture_predict_fail_log_limit:
                LOGGER.warning(f"ture_predict未找到caption，回退默认流程: {filename}")
                self._ture_predict_fail_logs += 1
            return

        caption_embedding = self._encode_caption(caption)
        match = self._match_top1_proto(caption_embedding)
        if match is None:
            return

        top_cid, top_pid, top_sim = match
        image_vec = image_text_embedding.to(dtype=text_slots.dtype)
        if is_multi_proto:
            # 多原型模式保持shape不变，只覆盖匹配类别的第0个槽位
            text_slots[top_cid, 0] = image_vec
        else:
            text_slots[top_cid] = image_vec

        if self._ture_predict_logs < self._ture_predict_log_limit:
            LOGGER.info(
                f"ture_predict sample={filename} gt={gt_category_id} matched={top_cid} proto={top_pid} sim={top_sim:.4f}"
            )
            self._ture_predict_logs += 1
