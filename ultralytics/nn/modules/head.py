# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Model head modules."""

import copy
import math

import torch
import torch.nn as nn
from torch.nn.init import constant_, xavier_uniform_
import torch.nn.functional as F

from ultralytics.utils.tal import TORCH_1_10, dist2bbox, dist2rbox, make_anchors
from ultralytics.utils.torch_utils import fuse_conv_and_bn, smart_inference_mode

from .block import DFL, BNContrastiveHead, ContrastiveHead, Proto
from .conv import Conv, DWConv
from .transformer import MLP, DeformableTransformerDecoder, DeformableTransformerDecoderLayer
from .utils import bias_init_with_prob, linear_init
from torch.nn import functional as F

__all__ = "Detect", "Segment", "Pose", "Classify", "OBB", "RTDETRDecoder", "v10Detect", "YOLOEDetect", "YOLOESegment", "DOSegDetect", "DOSeg"


class Detect(nn.Module):
    """YOLO Detect head for detection models."""

    dynamic = False  # force grid reconstruction强制网格重构
    export = False  # export mode导出模式
    format = None  # export format导出格式
    end2end = False  # end2end是否端到端模式
    max_det = 300  # max_det每张图像的最大检测数
    shape = None  # 输入图像的形状
    anchors = torch.empty(0)  # init锚点，初始化为空张量
    strides = torch.empty(0)  # init步长，初始化为空张量
    legacy = False  # backward compatibility for v3/v5/v8/v9 models是否向后兼容v3/v5/v8/v9模型

    def __init__(self, nc=80, ch=()):
        """Initializes the YOLO detection layer with specified number of classes and channels."""
        super().__init__()
        self.nc = nc  # number of classes类别数
        self.nl = len(ch)  # number of detection layers检测阶段数（即跟ch一个长度）
        # DFL通道（ch[0]//16至4/8/12/16/20，适用于n/s/m/l/x）
        self.reg_max = 16  # DFL channels (ch[0] // 16 to scale 4/8/12/16/20 for n/s/m/l/x)
        self.no = nc + self.reg_max * 4  # number of outputs per anchor每个锚点的输出数，等于类别数加上 4 倍的 reg_max

        self.stride = torch.zeros(self.nl)  # strides computed during build
        # 计算合适的通道
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))  # channels
        # 不同阶段的输出，经过不同的cv2、cv3
        # cv2为conv3x3(x,c2)->conv3x3(c2,c2)->conv1x1(c2,4 * self.reg_max)
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        """
        v3/v5/v8/v9:cv3为conv3x3(x,c3)->conv3x3(c3,c3)->conv1x1(c3,nc)
        v11：dwconv3x3(x,x)->conv1x1(x,c3)->dwconv3x3(c3,c3)->conv1x1(c3,c3)->conv1x1(c3,nc)
        """
        self.cv3 = (
            nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch)
            if self.legacy
            else nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, self.nc, 1),
                )
                for x in ch
            )
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        # 启用end2end,则复制cv2、cv3
        if self.end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    def forward(self, x):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        # 默认self.end2end=false
        if self.end2end:
            return self.forward_end2end(x)

        # 第i阶段输出xi, 通过各自cv2、cv3，并以通道dim=1连接在一起
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        if self.training:  # Training path# Training path训练模式
            return x
        
        # 求y的过程，没有梯度计算，纯粹的计算+转换
        # (B,4+nc,H*W[0]+H*W[1]+……+H*W[nl-1]),4代表框中心点x、y、框h、w,nc代表框的类别
        y = self._inference(x)
        # self.export=false
        return y if self.export else (y, x)

    def forward_end2end(self, x):
        """
        Performs forward pass of the v10Detect module.
        执行v10Detect模块的前向传递。

        Args:
        参数：
            x (tensor): Input tensor.
            x（张量）：输入张量

        Returns:
            (dict, tensor): If not in training mode, returns a dictionary containing the outputs of both one2many and one2one detections.
            （dict，tensor）：如果不处于训练模式，则返回一个字典，其中包含one2many和one2one检测的输出。
                           If in training mode, returns a dictionary containing the outputs of one2many and one2one detections separately.
                           如果处于训练模式，则返回一个字典，其中分别包含one2many和one2one检测的输出。
        """
        # x_detach与x共享数据，但x_detach不会反向传播
        x_detach = [xi.detach() for xi in x]
        # 列表，元素为第i阶段输出xi_detach, 通过各自one2one_cv2、one2one_cv3，并以通道dim=1连接在一起
        one2one = [
            torch.cat((self.one2one_cv2[i](x_detach[i]), self.one2one_cv3[i](x_detach[i])), 1) for i in range(self.nl)
        ]
        # 第i阶段输出xi, 通过各自cv2、cv3，并以通道dim=1连接在一起
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        # 处于训练模式
        if self.training:  # Training path
            # x是可训练的，one2one是不可训练的
            return {"one2many": x, "one2one": one2one}
        # (B,4+nl,H*W[0]+H*W[1]+……+H*W[nl-1])
        y = self._inference(one2one)
        # y.permute(0, 2, 1):(B,4+nl,H*W[0]+H*W[1]+……+H*W[nl-1]) -> (B,H*W[0]+H*W[1]+……+H*W[nl-1],4+nl)
        # self.max_det:300 每张图像的最大检测数
        # self.nc 类别数
        y = self.postprocess(y.permute(0, 2, 1), self.max_det, self.nc)
        # self.export=false
        return y if self.export else (y, {"one2many": x, "one2one": one2one})

    def _inference(self, x):
        """Decode predicted bounding boxes and class probabilities based on multiple-level feature maps."""
        # Inference path
        # 第1个阶段的形状
        shape = x[0].shape  # BCHW
        # 各个阶段x的B、C都是一样的，B=batch_size，C为nc + self.reg_max * 4
        # 不同阶段的xi的H、W不同
        # 先将每个阶段的x形状(B, C, H, W)->(B, C, H*W),再按照dim=2去拼接(B,C,H*W[0]+H*W[1]+……+H*W[nl-1])
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        # 导出格式不是"imx" 并且 [是否重构网格 or 初始化图像形状self.shape != x[0].shape]
        # if None != "imx" and (false or None != shape):则执行
        if self.format != "imx" and (self.dynamic or self.shape != shape):
            # 锚点(2,h*w[0]+h*w[1]+……+h*w[阶段数-1])
            # 步幅(1,h*w[0]+h*w[1]+……+h*w[阶段数-1])
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        # self.export=false
        if self.export and self.format in {"saved_model", "pb", "tflite", "edgetpu", "tfjs"}:  # avoid TF FlexSplitV ops
            box = x_cat[:, : self.reg_max * 4]
            cls = x_cat[:, self.reg_max * 4 :]
        # 执行
        else:
            # 将通道维度dim=1,分开nc + self.reg_max * 4为nc、self.reg_max * 4
            box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)

        # self.export=false
        if self.export and self.format in {"tflite", "edgetpu"}:
            # Precompute normalization factor to increase numerical stability
            # See https://github.com/ultralytics/ultralytics/issues/7371
            grid_h = shape[2]
            grid_w = shape[3]
            grid_size = torch.tensor([grid_w, grid_h, grid_w, grid_h], device=box.device).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * grid_size)
            dbox = self.decode_bboxes(self.dfl(box) * norm, self.anchors.unsqueeze(0) * norm[:, :2])
        # self.export=false
        elif self.export and self.format == "imx":
            dbox = self.decode_bboxes(
                self.dfl(box) * self.strides, self.anchors.unsqueeze(0) * self.strides, xywh=False
            )
            return dbox.transpose(1, 2), cls.sigmoid().permute(0, 2, 1)
        # 执行
        else:
            # self.dfl(box):(B,self.reg_max * 4,H*W[0]+H*W[1]+……+H*W[nl-1])->(B,4,H*W[0]+H*W[1]+……+H*W[nl-1])
            # 锚点(2, h*w[0]+h*w[1]+……+h*w[阶段数-1]).unsqueeze(0)->(1, 2, h*w[0]+h*w[1]+……+h*w[阶段数-1])
            # self.decode_bboxes(self.dfl(box), self.anchors.unsqueeze(0))获得(B,4,H*W[0]+H*W[1]+……+H*W[nl-1])，其4，代表框中心点x、y、框h、w
            # self.strides,步幅(1,h*w[0]+h*w[1]+……+h*w[阶段数-1])
            # * self.strides其缩放步长，其让这些框返回到最初的图片的大小
            dbox = self.decode_bboxes(self.dfl(box), self.anchors.unsqueeze(0)) * self.strides
        # cls.sigmoid():(B,nc,H*W[0]+H*W[1]+……+H*W[nl-1])
        return torch.cat((dbox, cls.sigmoid()), 1)

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self  # self.model[-1]  # Detect() module
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1
        # ncf = math.log(0.6 / (m.nc - 0.999999)) if cf is None else torch.log(cf / cf.sum())  # nominal class frequency
        for a, b, s in zip(m.cv2, m.cv3, m.stride):  # from
            a[-1].bias.data[:] = 1.0  # box
            b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (640 / s) ** 2)  # cls (.01 objects, 80 classes, 640 img)
        if self.end2end:
            for a, b, s in zip(m.one2one_cv2, m.one2one_cv3, m.stride):  # from
                a[-1].bias.data[:] = 1.0  # box
                b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (640 / s) ** 2)  # cls (.01 objects, 80 classes, 640 img)

    def decode_bboxes(self, bboxes, anchors, xywh=True):
        """Decode bounding boxes."""
        return dist2bbox(bboxes, anchors, xywh=xywh and (not self.end2end), dim=1)

    @staticmethod
    def  postprocess(preds: torch.Tensor, max_det: int, nc: int = 80):
        """
        Post-processes YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc) with last dimension
                format [x, y, w, h, class_probs].
            max_det (int): Maximum detections per image.
            nc (int, optional): Number of classes. Default: 80.

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6) and last
                dimension format [x, y, w, h, max_class_prob, class_index].
        """
        """
        1、先通过每个最大预测值，获得其下标，再通过下标获得框
        2、max_det个框，每个框都有nc个预测值，一共有max_det*nc个预测值
        3、从max_det*nc个预测值中，找到最大的max_det个预测值，并获得其下标
        4、通过下标获得框，再通过框获得最大预测值，再通过最大预测值获得类别
        5、将框、最大预测值、类别拼接在一起
        6、返回(batch_size, min(max_det, num_anchors), 6)
        
        Post-processes YOLO model predictions.
        后处理YOLO模型预测。

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc) with last dimension
            preds (torch.Tensor): 具有最后一个维度的形状（batch_size，num_anchors，4+nc）的原始预测
                format [x, y, w, h, class_probs].
            max_det (int): Maximum detections per image.
                每张图像的最大检测数。
            nc (int, optional): Number of classes. Default: 80.
                类别数。默认：80。

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6) and last
                dimension format [x, y, w, h, max_class_prob, class_index].
                使用形状（batch_size，min（max_det，num_anchors），6）和最后一个维度格式[x，y，w，h，max_class_prob，class_index]处理预测。
        """
        # 批次、锚点数
        batch_size, anchors, _ = preds.shape  # i.e. shape(16,8400,84)
        # (batch_size, num_anchors, 4 + nc)->(batch_size, num_anchors, 4)、(batch_size, num_anchors, nc)
        boxes, scores = preds.split([4, nc], dim=-1)
        """
        scores.amax(dim=-1):获得每个锚点中类别nc中最大预测值(batch_size, num_anchors, nc) -> (batch_size, num_anchors)
        .topk(min(max_det, anchors)):选取每张图像中最大预测值的前min(max_det, anchors)名,获得分值scores:(batch_size, min(max_det, anchors)), 下标indices:(batch_size, min(max_det, anchors))
        [1]:这里取其下标(batch_size, min(max_det, anchors))
        .unsqueeze(-1):(batch_size, min(max_det, anchors),1)
        """
        index = scores.amax(dim=-1).topk(min(max_det, anchors))[1].unsqueeze(-1)
        """
        index.repeat(1, 1, 4)：在最后一个维度重复4次与boxes的dim=-1维匹配(batch_size, min(max_det, anchors),1)->(batch_size, min(max_det, anchors),4)
        boxes.gather(dim=1, index=index.repeat(1, 1, 4))，在dim=1上获取min(max_det, anchors)个锚点，依据index最后一维来获取哪一个,获得(batch_size, min(max_det, anchors),4)
        
        """
        boxes = boxes.gather(dim=1, index=index.repeat(1, 1, 4))
        # 同理，获得scores在dim=1上获取min(max_det, anchors)个锚点，获得(batch_size, min(max_det, anchors),nc)
        scores = scores.gather(dim=1, index=index.repeat(1, 1, nc))
        """
        scores.flatten(1):(batch_size, min(max_det, anchors),nc) -> (batch_size, min(max_det, anchors)*nc)
        .topk(min(max_det, anchors)从每张图像min(max_det, anchors)*nc个类别预测值中找到最大的min(max_det, anchors)的分值scores:(batch_size, min(max_det, anchors)), 下标indices:(batch_size, min(max_det, anchors))
        """
        scores, index = scores.flatten(1).topk(min(max_det, anchors))
        # 获得[[0],[1],...,[batch_sieze-1]]
        i = torch.arange(batch_size)[..., None]  # batch indices
        """
        boxes：(batch_size, min(max_det, anchors),4)
        i:[[0],[1],...,[batch_sieze-1]]
        index // nc:[batch_size, min(max_det, anchors)]维度dim=1代表最大预测类别前min(max_det, anchors)个框
        boxes[i, index // nc]：(batch_size, min(max_det, anchors),4)中间的预测框可能重复，因为一个框的预测值大小有两个进了前min(max_det, anchors)名
        
        scores[..., None]：(batch_size, min(max_det, anchors))每张照片预测框的所有预测值前min(max_det, anchors)名，与boxes一一对应
        
        (index % nc)[..., None].float()：(batch_size, min(max_det, anchors))每张图像预测框对应类别下标
        """
        # [batch_size, min(max_det, anchors),4框+1置信度+1类别]
        return torch.cat([boxes[i, index // nc], scores[..., None], (index % nc)[..., None].float()], dim=-1)


class Segment(Detect):
    """YOLO Segment head for segmentation models."""

    def __init__(self, nc=80, nm=32, npr=256, ch=()):
        """Initialize the YOLO model attributes such as the number of masks, prototypes, and the convolution layers."""
        super().__init__(nc, ch)
        self.nm = nm  # number of masks
        self.npr = npr  # number of protos
        self.proto = Proto(ch[0], self.npr, self.nm)  # protos

        c4 = max(ch[0] // 4, self.nm)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nm, 1)) for x in ch)

    def forward(self, x):
        """Return model outputs and mask coefficients if training, otherwise return outputs and mask coefficients."""
        p = self.proto(x[0])  # mask protos
        bs = p.shape[0]  # batch size

        mc = torch.cat([self.cv4[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2)  # mask coefficients
        x = Detect.forward(self, x)
        if self.training:
            return x, mc, p
        return (torch.cat([x, mc], 1), p) if self.export else (torch.cat([x[0], mc], 1), (x[1], mc, p))


class OBB(Detect):
    """YOLO OBB detection head for detection with rotation models."""

    def __init__(self, nc=80, ne=1, ch=()):
        """Initialize OBB with number of classes `nc` and layer channels `ch`."""
        super().__init__(nc, ch)
        self.ne = ne  # number of extra parameters

        c4 = max(ch[0] // 4, self.ne)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.ne, 1)) for x in ch)

    def forward(self, x):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        bs = x[0].shape[0]  # batch size
        angle = torch.cat([self.cv4[i](x[i]).view(bs, self.ne, -1) for i in range(self.nl)], 2)  # OBB theta logits
        # NOTE: set `angle` as an attribute so that `decode_bboxes` could use it.
        angle = (angle.sigmoid() - 0.25) * math.pi  # [-pi/4, 3pi/4]
        # angle = angle.sigmoid() * math.pi / 2  # [0, pi/2]
        if not self.training:
            self.angle = angle
        x = Detect.forward(self, x)
        if self.training:
            return x, angle
        return torch.cat([x, angle], 1) if self.export else (torch.cat([x[0], angle], 1), (x[1], angle))

    def decode_bboxes(self, bboxes, anchors):
        """Decode rotated bounding boxes."""
        return dist2rbox(bboxes, self.angle, anchors, dim=1)


class Pose(Detect):
    """YOLO Pose head for keypoints models."""

    def __init__(self, nc=80, kpt_shape=(17, 3), ch=()):
        """Initialize YOLO network with default parameters and Convolutional Layers."""
        super().__init__(nc, ch)
        self.kpt_shape = kpt_shape  # number of keypoints, number of dims (2 for x,y or 3 for x,y,visible)
        self.nk = kpt_shape[0] * kpt_shape[1]  # number of keypoints total

        c4 = max(ch[0] // 4, self.nk)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nk, 1)) for x in ch)

    def forward(self, x):
        """Perform forward pass through YOLO model and return predictions."""
        bs = x[0].shape[0]  # batch size
        kpt = torch.cat([self.cv4[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], -1)  # (bs, 17*3, h*w)
        x = Detect.forward(self, x)
        if self.training:
            return x, kpt
        pred_kpt = self.kpts_decode(bs, kpt)
        return torch.cat([x, pred_kpt], 1) if self.export else (torch.cat([x[0], pred_kpt], 1), (x[1], kpt))

    def kpts_decode(self, bs, kpts):
        """Decodes keypoints."""
        ndim = self.kpt_shape[1]
        if self.export:
            if self.format in {
                "tflite",
                "edgetpu",
            }:  # required for TFLite export to avoid 'PLACEHOLDER_FOR_GREATER_OP_CODES' bug
                # Precompute normalization factor to increase numerical stability
                y = kpts.view(bs, *self.kpt_shape, -1)
                grid_h, grid_w = self.shape[2], self.shape[3]
                grid_size = torch.tensor([grid_w, grid_h], device=y.device).reshape(1, 2, 1)
                norm = self.strides / (self.stride[0] * grid_size)
                a = (y[:, :, :2] * 2.0 + (self.anchors - 0.5)) * norm
            else:
                # NCNN fix
                y = kpts.view(bs, *self.kpt_shape, -1)
                a = (y[:, :, :2] * 2.0 + (self.anchors - 0.5)) * self.strides
            if ndim == 3:
                a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
            return a.view(bs, self.nk, -1)
        else:
            y = kpts.clone()
            if ndim == 3:
                y[:, 2::3] = y[:, 2::3].sigmoid()  # sigmoid (WARNING: inplace .sigmoid_() Apple MPS bug)
            y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
            y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
            return y


class Classify(nn.Module):
    """YOLO classification head, i.e. x(b,c1,20,20) to x(b,c2)."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        """Initializes YOLO classification head to transform input tensor from (b,c1,20,20) to (b,c2) shape."""
        super().__init__()
        c_ = 1280  # efficientnet_b0 size
        self.conv = Conv(c1, c_, k, s, p, g)
        self.pool = nn.AdaptiveAvgPool2d(1)  # to x(b,c_,1,1)
        self.drop = nn.Dropout(p=0.0, inplace=True)
        self.linear = nn.Linear(c_, c2)  # to x(b,c2)

    def forward(self, x):
        """Performs a forward pass of the YOLO model on input image data."""
        if isinstance(x, list):
            x = torch.cat(x, 1)
        x = self.linear(self.drop(self.pool(self.conv(x)).flatten(1)))
        return x

class SAVPE(nn.Module):
    def __init__(self, ch, c3, embed):
        super().__init__()
        self.cv1 = nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3)) for x in ch)
        self.cv1[1].append(nn.Upsample(scale_factor=2))
        self.cv1[2].append(nn.Upsample(scale_factor=4))
        
        self.cv2 = nn.ModuleList(nn.Sequential(Conv(x, c3, 1)) for x in ch)
        self.cv2[1].append(nn.Upsample(scale_factor=2))
        self.cv2[2].append(nn.Upsample(scale_factor=4))
        
        self.c = 16
        self.cv3 = nn.Conv2d(3 * c3, embed, 1)
        self.cv4 = nn.Conv2d(3 * c3, self.c, 3, padding=1)
        self.cv5 = nn.Conv2d(1, self.c, 3, padding=1)
        self.cv6 = nn.Sequential(Conv(2 * self.c, self.c, 3), nn.Conv2d(self.c, self.c, 3, padding=1))

    def forward(self, x, vp):
        y = [self.cv2[i](xi) for i, xi in enumerate(x)]
        y = self.cv4(torch.cat(y, dim=1))
        
        x = [self.cv1[i](xi) for i, xi in enumerate(x)]
        x = self.cv3(torch.cat(x, dim=1))
        
        B, C, H, W = x.shape 

        Q = vp.shape[1]
        
        x = x.view(B, C, -1)

        y = y.reshape(B, 1, self.c, H, W).expand(-1, Q, -1, -1, -1).reshape(B * Q, self.c, H, W)
        vp = vp.reshape(B, Q, 1, H, W).reshape(B * Q, 1, H, W)
        
        y = self.cv6(torch.cat((y, self.cv5(vp)), dim=1))
        
        y = y.reshape(B, Q, self.c, -1)
        vp = vp.reshape(B, Q, 1, -1)

        score = y * vp + torch.logical_not(vp) * torch.finfo(y.dtype).min
 
        score = F.softmax(score, dim=-1, dtype=torch.float).to(score.dtype)

        aggregated = score.transpose(-2, -3) @ x.reshape(B, self.c, C // self.c, -1).transpose(-1, -2)
        
        return F.normalize(aggregated.transpose(-2, -3).reshape(B, Q, -1), dim=-1, p=2)


class LRPCHead(nn.Module):
    def __init__(self, vocab, pf, loc, enabled=True):
        super().__init__()
        if enabled:
            self.vocab = self.conv2linear(vocab)
        else:
            self.vocab = vocab
        self.pf = pf
        self.loc = loc
        self.enabled = enabled
    
    def conv2linear(self, conv):
        assert isinstance(conv, nn.Conv2d) and conv.kernel_size == (1, 1)
        linear = nn.Linear(conv.in_channels, conv.out_channels)
        linear.weight.data = conv.weight.view(conv.out_channels, -1).data
        linear.bias.data = conv.bias.data
        return linear
    
    def forward(self, cls_feat, loc_feat, conf, max_det):
        if self.enabled:
            pf_score = self.pf(cls_feat)[0, 0].flatten(0)
            mask = pf_score.sigmoid() > conf
            
            cls_feat = self.vocab(cls_feat.flatten(2).transpose(-1, -2)[:, mask])
            return (self.loc(loc_feat), cls_feat.transpose(-1, -2)), mask
        else:
            cls_feat = self.vocab(cls_feat)
            loc_feat = self.loc(loc_feat)
            return (loc_feat, cls_feat.flatten(2)), torch.ones(cls_feat.shape[2] * cls_feat.shape[3], device=cls_feat.device, dtype=torch.bool)

class YOLOEDetect(Detect):
    is_fused = False
    
    """Head for integrating YOLO detection models with semantic understanding from text embeddings."""

    def __init__(self, nc=80, embed=512, with_bn=False, ch=()):
        """Initialize YOLO detection layer with nc classes and layer channels ch."""
        super().__init__(nc, ch)
        c3 = max(ch[0], min(self.nc, 100))
        assert(c3 <= embed)
        assert(with_bn == True)
        self.cv3 = (
            nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, embed, 1)) for x in ch)
            if self.legacy
            else nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, embed, 1),
                )
                for x in ch
            )
        )
        
        self.cv4 = nn.ModuleList(BNContrastiveHead(embed) if with_bn else ContrastiveHead() for _ in ch)
        
        self.reprta = Residual(SwiGLUFFN(embed, embed))
        self.savpe = SAVPE(ch, c3, embed)
        self.embed = embed
    
    @smart_inference_mode()
    def fuse(self, txt_feats):
        if self.is_fused:
            return
        
        assert(not self.training)
        txt_feats = txt_feats.to(torch.float32).squeeze(0)
        for cls_head, bn_head in zip(self.cv3, self.cv4):
            assert(isinstance(cls_head, nn.Sequential))
            assert(isinstance(bn_head, BNContrastiveHead))
            conv = cls_head[-1]
            assert(isinstance(conv, nn.Conv2d))
            logit_scale = bn_head.logit_scale
            bias = bn_head.bias
            norm = bn_head.norm
            
            t = (txt_feats * logit_scale.exp())
            conv: nn.Conv2d = fuse_conv_and_bn(conv, norm)
            
            w = conv.weight.data.squeeze(-1).squeeze(-1)
            b = conv.bias.data
            
            w = t @ w
            b1 = (t @ b.reshape(-1).unsqueeze(-1)).squeeze(-1)
            b2 = torch.ones_like(b1) * bias
            
            conv = nn.Conv2d(
                conv.in_channels,
                w.shape[0],
                kernel_size=1,
            ).requires_grad_(False).to(conv.weight.device)
            
            conv.weight.data.copy_(w.unsqueeze(-1).unsqueeze(-1))
            conv.bias.data.copy_(b1 + b2)
            cls_head[-1] = conv
            
            bn_head.fuse()
        
        del self.reprta
        self.reprta = nn.Identity()
        self.is_fused = True
    
    def get_tpe(self, tpe):
        if tpe is None:
            return None
        return F.normalize(self.reprta(tpe), dim=-1, p=2)
    
    def get_vpe(self, x, vpe):
        if vpe.ndim == 4:
            vpe = self.savpe(x, vpe)
        assert(vpe.ndim == 3)
        return vpe
    
    def forward(self, x, cls_pe, return_mask=False):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        has_lrpc = hasattr(self, "lrpc")
        masks = [] if has_lrpc else None
        for i in range(self.nl):
            if not has_lrpc:
                x[i] = torch.cat((self.cv2[i](x[i]), self.cv4[i](self.cv3[i](x[i]), cls_pe)), 1)
            else:
                assert(self.is_fused)
                cls_feat = self.cv3[i](x[i])
                loc_feat = self.cv2[i](x[i])
                assert(isinstance(self.lrpc[i], LRPCHead))
                x[i], mask = self.lrpc[i](cls_feat, loc_feat, self.conf, self.max_det)
                masks.append(mask)
        if self.training:
            return x

        # Inference path
        if not has_lrpc:
            shape = x[0].shape  # BCHW
            x_cat = torch.cat([xi.view(shape[0], self.nc + self.reg_max * 4, -1) for xi in x], 2)
            if (self.dynamic or self.shape != shape):
                self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5))
                self.shape = shape

            if self.export and self.format in {"saved_model", "pb", "tflite", "edgetpu", "tfjs"}:  # avoid TF FlexSplitV ops
                box = x_cat[:, : self.reg_max * 4]
                cls = x_cat[:, self.reg_max * 4 :]
            else:
                box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        else:
            shape = x[0][0].shape
            if (self.dynamic or self.shape != shape):
                self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors([b[0] for b in x], self.stride, 0.5))
                self.shape = shape
            box = torch.cat([xi[0].view(shape[0], self.reg_max * 4, -1) for xi in x], 2)
            cls = torch.cat([xi[1] for xi in x], 2)

        if self.export and self.format in {"tflite", "edgetpu"}:
            # Precompute normalization factor to increase numerical stability
            # See https://github.com/ultralytics/ultralytics/issues/7371
            grid_h = shape[2]
            grid_w = shape[3]
            grid_size = torch.tensor([grid_w, grid_h, grid_w, grid_h], device=box.device).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * grid_size)
            dbox = self.decode_bboxes(self.dfl(box) * norm, self.anchors.unsqueeze(0) * norm[:, :2])
        else:
            dbox = self.decode_bboxes(self.dfl(box), self.anchors.unsqueeze(0)) * self.strides

        if has_lrpc:
            mask = torch.cat(masks)
            dbox = dbox[:, :, mask]
        y = torch.cat((dbox, cls.sigmoid()), 1)
        
        if not has_lrpc or not return_mask:
            return y if self.export else (y, x)
        else:
            return (y, mask) if self.export else ((y, x), mask)

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self  # self.model[-1]  # Detect() module
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1
        # ncf = math.log(0.6 / (m.nc - 0.999999)) if cf is None else torch.log(cf / cf.sum())  # nominal class frequency
        for a, b, c, s in zip(m.cv2, m.cv3, m.cv4, m.stride):  # from
            a[-1].bias.data[:] = 1.0  # box
            # b[-1].bias.data[:] = math.log(5 / m.nc / (640 / s) ** 2)  # cls (.01 objects, 80 classes, 640 img)
            b[-1].bias.data[:] = 0.0
            c.bias.data[:] = math.log(5 / m.nc / (640 / s) ** 2)  


class GNEBlock_HNO(nn.Module):
    """
    HNO: Instance-Prototype Orthogonalization (实例-原型正交化)

    [来源]: 参考 "Learning to Separate: Feature Disentanglement via Orthogonalization" (理论基础) 及 "Null Space Projection for Continual Learning" (方法论)
    [理论]: 线性代数中的正交投影理论。如果负样本是高质量的类别原型（Prototypes），那么正样本（Instance）应该完全不包含这些原型的方向分量。理想情况下，正样本应位于所有负原型的零空间（Null Space）中。
    [机制]: 专门针对“负样本即原型”的场景。
            1. 计算当前实例与 Batch 内其他特征（被视为负原型）的相似度。
            2. 使用 Top-K 策略挖掘最难负样本（Hardest Negative Prototypes）。
            3. 基于 Gram-Schmidt 正交化思想，计算实例在负原型方向上的投影分量。
            4. 从实例特征中减去该投影分量，强制特征与负原型正交，实现特征纯化。
    gamma：0.5->0.0->-6.0
    """

    def __init__(self, gc: int, ec: int, e: int = 4, proj_strength: float = -6.0, topk: int = 2) -> None:
        super().__init__()
        self.w12 = nn.Linear(gc, e * ec)
        self.w3 = nn.Linear(e * ec // 2, ec)
        # 控制投影的强度，防止训练初期梯度消失
        self.gamma = nn.Parameter(torch.tensor(float(proj_strength)))
        self.topk = topk
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        假设 x 的 shape 为 [B, N, C]
        在你的场景下，Batch 里通常混合了正样本(Instance)和负样本(Prototypes)。
        这里的自注意力机制会自动寻找最相似的“原型”并进行正交化。
        """
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        out = self.w3(hidden)

        if self.training:
            # 1. 归一化
            normed = F.normalize(out, dim=-1)

            # 2. 计算相似度矩阵 (Cosine Similarity)
            # sim[i, j] 表示第 i 个样本与第 j 个样本的相似度
            sim = torch.matmul(normed, normed.transpose(-1, -2))

            # 3. 屏蔽对角线（自己不排斥自己）
            mask = torch.eye(sim.size(-2), sim.size(-1), device=sim.device).bool()
            sim = sim.masked_fill(mask, 0.0)

            # 4. 寻找最难负样本（Hardest Negative Mining）
            # 只针对与当前样本最相似的那些"原型"进行正交化，避免噪声干扰
            # 这里的 topk 可以是 1 或 2，表示只剔除最像的那个负类的特征
            topk_sim, _ = sim.topk(k=self.topk, dim=-1)  # [B, N, k]

            # 创建硬阈值掩码，只有相似度足够高才进行投影
            # 当 topk=1 时，直接使用 topk_sim；当 topk>1 时，取最小值（第 k 大的值）作为阈值
            if self.topk == 1:
                threshold = topk_sim  # [B, N, 1]
            else:
                threshold = topk_sim.min(dim=-1, keepdim=True)[0]  # [B, N, 1]
            
            valid_mask = (sim >= threshold) & (sim > 0.0)

            # 5. 计算投影分量 (Projection Component)
            # Projection_v(u) = (u . v) * v
            # 我们要计算 sum( (x . proto) * proto )

            # 这里的 weights 实际上就是相似度 sim，但我们只保留 topk
            weights = torch.where(valid_mask, sim, torch.zeros_like(sim))

            # 计算需要被剔除的“负特征方向”
            # [B, N, N] @ [B, N, C] -> [B, N, C]
            negative_component = torch.matmul(weights, out)

            # 6. 正交化更新 (Orthogonal Update)
            # x_new = x - gamma * x_projected_on_negative
            out = out - self.gamma.sigmoid() * negative_component

        return out


class Residual(nn.Module):
    def __init__(self, m) -> None:
        super().__init__()
        self.m = m
        nn.init.zeros_(self.m.w3.bias)
        # For models with l/x scale, zero initialization is recommended to avoid fp16 underflow and ensure identity mapping at init
        nn.init.constant_(self.m.w3.weight, 1e-6)
        # nn.init.zeros_(self.m.w3.weight)
        
    def forward(self, x):
        return x + self.m(x)
    
class YOLOESegment(YOLOEDetect):
    def __init__(self, nc=80, nm=32, npr=256, embed=512, with_bn=False, ch=()):
        super().__init__(nc, embed, with_bn, ch)
        self.nm = nm
        self.npr = npr
        self.proto = Proto(ch[0], self.npr, self.nm)
        
        c5 = max(ch[0] // 4, self.nm)
        self.cv5 = nn.ModuleList(nn.Sequential(Conv(x, c5, 3), Conv(c5, c5, 3), nn.Conv2d(c5, self.nm, 1)) for x in ch)

    def forward(self, x, text):
        """Return model outputs and mask coefficients if training, otherwise return outputs and mask coefficients."""
        p = self.proto(x[0])  # mask protos
        bs = p.shape[0]  # batch size

        mc = torch.cat([self.cv5[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2)  # mask coefficients
        has_lrpc = hasattr(self, "lrpc")
        
        if not has_lrpc:
            x = YOLOEDetect.forward(self, x, text)
        else:
            x, mask = YOLOEDetect.forward(self, x, text, return_mask=True)
            
        if self.training:
            return x, mc, p

        if has_lrpc:
            mc = mc[:, :, mask]
        
        return (torch.cat([x, mc], 1), p) if self.export else (torch.cat([x[0], mc], 1), (x[1], mc, p))


class DOSegDetect(Detect):
    """
    仅支持文本提示的YOLO检测头
    去除了视觉提示和LRPCHead功能，专注于文本-视觉融合
    """
    is_fused = False
    _cached_cls_pe = None
    
    def __init__(self, nc=80, embed=512, with_bn=False, ch=()):
        """
        初始化文本融合检测头
        
        Args:
            nc (int): 类别数量，默认80
            embed (int): 文本嵌入维度，默认512
            with_bn (bool): 是否使用BNContrastiveHead，默认False
            ch (tuple): 输入特征图的通道数，例如(256, 512, 1024)对应P3,P4,P5
        """
        super().__init__(nc, ch)
        c3 = max(ch[0], min(self.nc, 100))  # 确保c3不超过100
        assert(c3 <= embed)  # 验证嵌入维度兼容性
        assert(with_bn == True)  # 强制使用BatchNorm
        
        # cv3: 文本特征提取网络
        # 输入: [batch, ch[i], H, W] 例如P3的[batch, 256, H/8, W/8]
        # 输出: [batch, embed, H, W] 例如[batch, 512, H/8, W/8]
        self.cv3 = (
            nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, embed, 1)) for x in ch)
            if self.legacy
            else nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, embed, 1),
                )
                for x in ch
            )
        )
        
        # cv4: 对比学习头，计算文本-视觉相似度
        # 输入: 视觉特征[batch, 512, H, W] + 文本特征[batch, nc, 512]
        # 输出: [batch, nc, H, W] 每个位置对每个类别的相似度
        self.cv4 = nn.ModuleList(
            BNContrastiveHead(embed) if with_bn else ContrastiveHead() 
            for _ in ch
        )
        
        # reprta: 文本表示增强模块
        # 使用Residual + SwiGLUFFN增强文本特征
        self.reprta = Residual(GNEBlock_HNO(embed, embed))
        
        self.embed = embed
    
    def get_tpe(self, tpe):
        """
        获取文本位置编码，并处理Padding引起的噪声。
        
        Args:
            tpe (torch.Tensor): 文本嵌入，形状为[batch, nc, 512]
        
        Returns:
            torch.Tensor: 处理后的文本位置编码
        """
        if tpe is None:
            return None
            
        # 1. 识别 Padding (全零向量)
        # 这是一个物理性质：输入为0表示该位置无信息
        is_padding = (tpe.abs().sum(dim=-1, keepdim=True) == 0)
        
        # 2. 特征增强
        # reprta 可能会给 0 向量引入 Bias，导致它们变成非零噪声
        t = self.reprta(tpe)
        
        # 3. 修正特征空间
        # 强制将 Padding 位置的特征重置为 0，消除 Bias 引入的噪声
        # 这确保了后续计算相似度时，这些位置的点积严格为 0，便于 ContrastiveHead 识别
        if is_padding.any():
            t = t.masked_fill(is_padding, 0.0)
            
        # 4. 归一化
        # 0 向量归一化后仍为 0 (F.normalize 有 eps 保护)
        return F.normalize(t, dim=-1, p=2)


    def _ensure_cls_pe(self, cls_pe, device, dtype, batch):
        """
        确保 cls_pe 兼容对比头的输入格式。
        
        支持以下形状：
            - [batch, nc, embed]
            - [batch, nc, prototype_num, embed]
        
        返回统一的四维张量 [batch, nc, prototype_num, embed]。
        """
        if cls_pe is None:
            cls_pe = torch.zeros(batch, self.nc, 1, self.embed, device=device, dtype=dtype)
            return cls_pe

        cls_pe = cls_pe.to(device=device, dtype=dtype)

        if cls_pe.dim() == 3:
            cls_pe = cls_pe.unsqueeze(2)
        elif cls_pe.dim() != 4:
            raise ValueError(f"cls_pe 期望为3或4维张量，收到 {cls_pe.dim()} 维。")

        if cls_pe.shape[0] != batch:
            raise ValueError(f"cls_pe batch 维度应为 {batch}，收到 {cls_pe.shape[0]}。")

        if cls_pe.shape[1] != self.nc:
            raise ValueError(
                f"cls_pe 的类别维度应为 {self.nc}，收到 {cls_pe.shape[1]}。"
            )

        if cls_pe.shape[2] < 1:
            raise ValueError("cls_pe 的 prototype_num 维度应至少为1。")

        if cls_pe.shape[3] != self.embed:
            raise ValueError(
                f"cls_pe 的嵌入维度应为 {self.embed}，收到 {cls_pe.shape[3]}。"
            )

        return cls_pe
    
    @smart_inference_mode()
    def fuse(self, txt_feats):
        """
        推理时融合：将文本特征融合到模型中，加速推理
        注意：这是可选的优化功能，适合固定类别推理
        
        Args:
            txt_feats (torch.Tensor): 文本特征，形状为[1, nc, 512]
        """
        if self.is_fused:
            return
        
        assert(not self.training)  # 只在推理时调用
        txt_feats = txt_feats.to(torch.float32).squeeze(0)
        
        for cls_head, bn_head in zip(self.cv3, self.cv4):
            assert(isinstance(cls_head, nn.Sequential))
            assert(isinstance(bn_head, BNContrastiveHead))
            conv = cls_head[-1]  # 获取最后一层卷积
            
            logit_scale = bn_head.logit_scale
            bias = bn_head.bias
            norm = bn_head.norm
            
            # 文本特征缩放
            t = (txt_feats * logit_scale.exp())
            
            # 融合卷积和批归一化
            conv = fuse_conv_and_bn(conv, norm)
            
            w = conv.weight.data.squeeze(-1).squeeze(-1)
            b = conv.bias.data
            
            # 将文本特征融合到权重中
            w = t @ w  # [nc, 512] @ [512, in_channels] = [nc, in_channels]
            b1 = (t @ b.reshape(-1).unsqueeze(-1)).squeeze(-1)
            b2 = torch.ones_like(b1) * bias
            
            # 创建新的融合卷积层
            conv = nn.Conv2d(
                conv.in_channels,
                w.shape[0],
                kernel_size=1,
            ).requires_grad_(False).to(conv.weight.device)
            
            conv.weight.data.copy_(w.unsqueeze(-1).unsqueeze(-1))
            conv.bias.data.copy_(b1 + b2)
            cls_head[-1] = conv  # 替换原卷积层
            
            bn_head.fuse()  # 标记已融合
        
        # 删除reprta，用Identity替换
        del self.reprta
        self.reprta = nn.Identity()
        self.is_fused = True
    
    def forward(self, x, cls_pe=None):
        """
        前向传播（简化版，不含LRPC和视觉提示）
        
        Args:
            x (List[torch.Tensor]): 输入特征图列表，包含P3, P4, P5三个尺度
            cls_pe (torch.Tensor): 文本位置编码，形状为[batch, nc, 512]
        
        Returns:
            torch.Tensor 或 List[torch.Tensor]: 检测结果
        """
        sample = x[0] if isinstance(x, (list, tuple)) else x
        batch = sample.shape[0]
        device = sample.device
        dtype = sample.dtype
        cls_pe = self._ensure_cls_pe(cls_pe, device, dtype, batch)
        
        # 计算无效原型的Mask（基于原始cls_pe的模长）
        # 如果是多原型模式 [B, NC, Proto, 512]，计算模长并判断是否为0
        # 如果是单原型模式 [B, NC, 512]，norm后 dim=-1 消失，结果为 [B, NC]，不需要Mask（或者说全有效）
        mask = None
        if cls_pe.ndim == 4: # [B, NC, Proto, Dim]
            # norm < 1e-6 视为 Padding (无效)
            # 注意：此时cls_pe已经是get_tpe处理过的，Padding处严格为0
            mask = cls_pe.norm(dim=-1) < 1e-6
            # 如果全是False（没有Padding），则不需要传mask，节省计算
            if not mask.any():
                mask = None

        # 遍历三个检测层（P3, P4, P5）
        for i in range(self.nl):
            # 标准前向传播：拼接位置回归和文本融合分类特征
            # self.cv2[i]: 位置回归分支 → [batch, 4*reg_max, H, W]
            # self.cv3[i]: 文本特征提取 → [batch, 512, H, W]
            # self.cv4[i]: 对比学习 → [batch, nc, H, W]，传入 mask
            x[i] = torch.cat((
                self.cv2[i](x[i]),  # 位置回归
                self.cv4[i](self.cv3[i](x[i]), cls_pe, mask=mask)  # 文本融合分类，传入Mask
            ), 1)
        
        if self.training:
            return x
        
        # 求y的过程，没有梯度计算，纯粹的计算+转换
        # (B,4+nc,H*W[0]+H*W[1]+……+H*W[nl-1]),4代表框中心点x、y、框h、w,nc代表框的类别
        y = self._inference(x)
        # self.export=false
        return y if self.export else (y, x)
    
    def bias_init(self):
        """初始化检测头偏置"""
        m = self
        for a, b, c, s in zip(m.cv2, m.cv3, m.cv4, m.stride):
            a[-1].bias.data[:] = 1.0  # 位置回归偏置
            b[-1].bias.data[:] = 0.0  # 卷积偏置

            c.bias.data[:] = math.log(5 / m.nc / (640 / s) ** 2)


class DOSeg(DOSegDetect):
    """
    仅支持文本提示的YOLO分割头
    继承DOSegDetect，添加分割功能
    """
    
    def __init__(self, nc=80, nm=32, npr=256, embed=512, with_bn=False, ch=()):
        """
        初始化文本融合分割头
        
        Args:
            nc (int): 类别数量
            nm (int): 掩码通道数，默认32
            npr (int): 原型通道数，默认256
            embed (int): 文本嵌入维度，默认512
            with_bn (bool): 是否使用BN，默认False
            ch (tuple): 输入特征图的通道数
        """
        super().__init__(nc, embed, with_bn, ch)
        self.nm = nm  # 掩码通道数
        self.npr = npr  # 原型通道数
        
        # proto: 原型网络，用于生成分割掩码的原型特征
        # 输入: P3特征图 [batch, ch[0], H/8, W/8]
        # 输出: [batch, nm, H/8, W/8]
        self.proto = Proto(ch[0], self.npr, self.nm)
        
        # cv5: 掩码系数生成网络
        # 为每个检测框生成对应的掩码系数
        c5 = max(ch[0] // 4, self.nm)
        self.cv5 = nn.ModuleList(
            nn.Sequential(Conv(x, c5, 3), Conv(c5, c5, 3), nn.Conv2d(c5, self.nm, 1)) 
            for x in ch
        )
    
    def forward(self, x, cls_pe=None):
        """
        前向传播
        
        Args:
            x (List[torch.Tensor]): 输入特征图列表
            cls_pe (torch.Tensor): 文本位置编码
        
        Returns:
            tuple: 训练时返回 (检测结果, 掩码系数, 原型特征)
                   推理时根据export模式返回不同格式
        """
        # 生成分割原型特征
        # proto: [batch, nm, H/8, W/8]
        p = self.proto(x[0])
        bs = p.shape[0]
        
        # 生成掩码系数
        # mc: [batch, nm, total_anchors]
        mc = torch.cat([self.cv5[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2)
        
        # 调用父类的forward获取检测结果
        x = super().forward(x, cls_pe)
        
        if self.training:
            # 训练时返回检测结果、掩码系数和原型
            return x, mc, p
        
        # 推理时拼接检测结果和掩码系数
        return (torch.cat([x, mc], 1), p) if self.export else (torch.cat([x[0], mc], 1), (x[1], mc, p))


# 旧版 checkpoint 以 TextFusionYOLOSegment 名义 pickle，需保留别名
TextFusionYOLOSegment = DOSeg


class RTDETRDecoder(nn.Module):
    """
    Real-Time Deformable Transformer Decoder (RTDETRDecoder) module for object detection.

    This decoder module utilizes Transformer architecture along with deformable convolutions to predict bounding boxes
    and class labels for objects in an image. It integrates features from multiple layers and runs through a series of
    Transformer decoder layers to output the final predictions.
    """

    export = False  # export mode

    def __init__(
        self,
        nc=80,
        ch=(512, 1024, 2048),
        hd=256,  # hidden dim
        nq=300,  # num queries
        ndp=4,  # num decoder points
        nh=8,  # num head
        ndl=6,  # num decoder layers
        d_ffn=1024,  # dim of feedforward
        dropout=0.0,
        act=nn.ReLU(),
        eval_idx=-1,
        # Training args
        nd=100,  # num denoising
        label_noise_ratio=0.5,
        box_noise_scale=1.0,
        learnt_init_query=False,
    ):
        """
        Initializes the RTDETRDecoder module with the given parameters.

        Args:
            nc (int): Number of classes. Default is 80.
            ch (tuple): Channels in the backbone feature maps. Default is (512, 1024, 2048).
            hd (int): Dimension of hidden layers. Default is 256.
            nq (int): Number of query points. Default is 300.
            ndp (int): Number of decoder points. Default is 4.
            nh (int): Number of heads in multi-head attention. Default is 8.
            ndl (int): Number of decoder layers. Default is 6.
            d_ffn (int): Dimension of the feed-forward networks. Default is 1024.
            dropout (float): Dropout rate. Default is 0.
            act (nn.Module): Activation function. Default is nn.ReLU.
            eval_idx (int): Evaluation index. Default is -1.
            nd (int): Number of denoising. Default is 100.
            label_noise_ratio (float): Label noise ratio. Default is 0.5.
            box_noise_scale (float): Box noise scale. Default is 1.0.
            learnt_init_query (bool): Whether to learn initial query embeddings. Default is False.
        """
        super().__init__()
        self.hidden_dim = hd
        self.nhead = nh
        self.nl = len(ch)  # num level
        self.nc = nc
        self.num_queries = nq
        self.num_decoder_layers = ndl

        # Backbone feature projection
        self.input_proj = nn.ModuleList(nn.Sequential(nn.Conv2d(x, hd, 1, bias=False), nn.BatchNorm2d(hd)) for x in ch)
        # NOTE: simplified version but it's not consistent with .pt weights.
        # self.input_proj = nn.ModuleList(Conv(x, hd, act=False) for x in ch)

        # Transformer module
        decoder_layer = DeformableTransformerDecoderLayer(hd, nh, d_ffn, dropout, act, self.nl, ndp)
        self.decoder = DeformableTransformerDecoder(hd, decoder_layer, ndl, eval_idx)

        # Denoising part
        self.denoising_class_embed = nn.Embedding(nc, hd)
        self.num_denoising = nd
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale

        # Decoder embedding
        self.learnt_init_query = learnt_init_query
        if learnt_init_query:
            self.tgt_embed = nn.Embedding(nq, hd)
        self.query_pos_head = MLP(4, 2 * hd, hd, num_layers=2)

        # Encoder head
        self.enc_output = nn.Sequential(nn.Linear(hd, hd), nn.LayerNorm(hd))
        self.enc_score_head = nn.Linear(hd, nc)
        self.enc_bbox_head = MLP(hd, hd, 4, num_layers=3)

        # Decoder head
        self.dec_score_head = nn.ModuleList([nn.Linear(hd, nc) for _ in range(ndl)])
        self.dec_bbox_head = nn.ModuleList([MLP(hd, hd, 4, num_layers=3) for _ in range(ndl)])

        self._reset_parameters()

    def forward(self, x, batch=None):
        """Runs the forward pass of the module, returning bounding box and classification scores for the input."""
        from ultralytics.models.utils.ops import get_cdn_group

        # Input projection and embedding
        feats, shapes = self._get_encoder_input(x)

        # Prepare denoising training
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch,
            self.nc,
            self.num_queries,
            self.denoising_class_embed.weight,
            self.num_denoising,
            self.label_noise_ratio,
            self.box_noise_scale,
            self.training,
        )

        embed, refer_bbox, enc_bboxes, enc_scores = self._get_decoder_input(feats, shapes, dn_embed, dn_bbox)

        # Decoder
        dec_bboxes, dec_scores = self.decoder(
            embed,
            refer_bbox,
            feats,
            shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            attn_mask=attn_mask,
        )
        x = dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta
        if self.training:
            return x
        # (bs, 300, 4+nc)
        y = torch.cat((dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid()), -1)
        return y if self.export else (y, x)

    def _generate_anchors(self, shapes, grid_size=0.05, dtype=torch.float32, device="cpu", eps=1e-2):
        """Generates anchor bounding boxes for given shapes with specific grid size and validates them."""
        anchors = []
        for i, (h, w) in enumerate(shapes):
            sy = torch.arange(end=h, dtype=dtype, device=device)
            sx = torch.arange(end=w, dtype=dtype, device=device)
            grid_y, grid_x = torch.meshgrid(sy, sx, indexing="ij") if TORCH_1_10 else torch.meshgrid(sy, sx)
            grid_xy = torch.stack([grid_x, grid_y], -1)  # (h, w, 2)

            valid_WH = torch.tensor([w, h], dtype=dtype, device=device)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / valid_WH  # (1, h, w, 2)
            wh = torch.ones_like(grid_xy, dtype=dtype, device=device) * grid_size * (2.0**i)
            anchors.append(torch.cat([grid_xy, wh], -1).view(-1, h * w, 4))  # (1, h*w, 4)

        anchors = torch.cat(anchors, 1)  # (1, h*w*nl, 4)
        valid_mask = ((anchors > eps) & (anchors < 1 - eps)).all(-1, keepdim=True)  # 1, h*w*nl, 1
        anchors = torch.log(anchors / (1 - anchors))
        anchors = anchors.masked_fill(~valid_mask, float("inf"))
        return anchors, valid_mask

    def _get_encoder_input(self, x):
        """Processes and returns encoder inputs by getting projection features from input and concatenating them."""
        # Get projection features
        x = [self.input_proj[i](feat) for i, feat in enumerate(x)]
        # Get encoder inputs
        feats = []
        shapes = []
        for feat in x:
            h, w = feat.shape[2:]
            # [b, c, h, w] -> [b, h*w, c]
            feats.append(feat.flatten(2).permute(0, 2, 1))
            # [nl, 2]
            shapes.append([h, w])

        # [b, h*w, c]
        feats = torch.cat(feats, 1)
        return feats, shapes

    def _get_decoder_input(self, feats, shapes, dn_embed=None, dn_bbox=None):
        """Generates and prepares the input required for the decoder from the provided features and shapes."""
        bs = feats.shape[0]
        # Prepare input for decoder
        anchors, valid_mask = self._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
        features = self.enc_output(valid_mask * feats)  # bs, h*w, 256

        enc_outputs_scores = self.enc_score_head(features)  # (bs, h*w, nc)

        # Query selection
        # (bs, num_queries)
        topk_ind = torch.topk(enc_outputs_scores.max(-1).values, self.num_queries, dim=1).indices.view(-1)
        # (bs, num_queries)
        batch_ind = torch.arange(end=bs, dtype=topk_ind.dtype).unsqueeze(-1).repeat(1, self.num_queries).view(-1)

        # (bs, num_queries, 256)
        top_k_features = features[batch_ind, topk_ind].view(bs, self.num_queries, -1)
        # (bs, num_queries, 4)
        top_k_anchors = anchors[:, topk_ind].view(bs, self.num_queries, -1)

        # Dynamic anchors + static content
        refer_bbox = self.enc_bbox_head(top_k_features) + top_k_anchors

        enc_bboxes = refer_bbox.sigmoid()
        if dn_bbox is not None:
            refer_bbox = torch.cat([dn_bbox, refer_bbox], 1)
        enc_scores = enc_outputs_scores[batch_ind, topk_ind].view(bs, self.num_queries, -1)

        embeddings = self.tgt_embed.weight.unsqueeze(0).repeat(bs, 1, 1) if self.learnt_init_query else top_k_features
        if self.training:
            refer_bbox = refer_bbox.detach()
            if not self.learnt_init_query:
                embeddings = embeddings.detach()
        if dn_embed is not None:
            embeddings = torch.cat([dn_embed, embeddings], 1)

        return embeddings, refer_bbox, enc_bboxes, enc_scores

    # TODO
    def _reset_parameters(self):
        """Initializes or resets the parameters of the model's various components with predefined weights and biases."""
        # Class and bbox head init
        bias_cls = bias_init_with_prob(0.01) / 80 * self.nc
        # NOTE: the weight initialization in `linear_init` would cause NaN when training with custom datasets.
        # linear_init(self.enc_score_head)
        constant_(self.enc_score_head.bias, bias_cls)
        constant_(self.enc_bbox_head.layers[-1].weight, 0.0)
        constant_(self.enc_bbox_head.layers[-1].bias, 0.0)
        for cls_, reg_ in zip(self.dec_score_head, self.dec_bbox_head):
            # linear_init(cls_)
            constant_(cls_.bias, bias_cls)
            constant_(reg_.layers[-1].weight, 0.0)
            constant_(reg_.layers[-1].bias, 0.0)

        linear_init(self.enc_output[0])
        xavier_uniform_(self.enc_output[0].weight)
        if self.learnt_init_query:
            xavier_uniform_(self.tgt_embed.weight)
        xavier_uniform_(self.query_pos_head.layers[0].weight)
        xavier_uniform_(self.query_pos_head.layers[1].weight)
        for layer in self.input_proj:
            xavier_uniform_(layer[0].weight)


class v10Detect(Detect):
    """
    v10 Detection head from https://arxiv.org/pdf/2405.14458.

    Args:
        nc (int): Number of classes.
        ch (tuple): Tuple of channel sizes.

    Attributes:
        max_det (int): Maximum number of detections.

    Methods:
        __init__(self, nc=80, ch=()): Initializes the v10Detect object.
        forward(self, x): Performs forward pass of the v10Detect module.
        bias_init(self): Initializes biases of the Detect module.

    """

    end2end = True

    def __init__(self, nc=80, ch=()):
        """Initializes the v10Detect object with the specified number of classes and input channels."""
        super().__init__(nc, ch)
        c3 = max(ch[0], min(self.nc, 100))  # channels
        # Light cls head
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(Conv(x, x, 3, g=x), Conv(x, c3, 1)),
                nn.Sequential(Conv(c3, c3, 3, g=c3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )
        self.one2one_cv3 = copy.deepcopy(self.cv3)
