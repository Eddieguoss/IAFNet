import math
from copy import copy
from pathlib import Path
import warnings

import cv2
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from torch import einsum
from PIL import Image
from torch.cuda import amp
import torch.nn.functional as F
from torch.autograd import Function
from torch.nn.modules.utils import _triple, _pair, _single
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from utils.datasets import letterbox
from utils.general import non_max_suppression, make_divisible, scale_coords, increment_path, xyxy2xywh, save_one_box
from utils.plots import colors, plot_one_box
from utils.torch_utils import time_synchronized

from torch.nn import init, Sequential
import math
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.utils import save_image
import numpy as np

def autopad(k, p=None):  # kernel, padding
    # Pad to 'same'
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


def DWConv(c1, c2, k=1, s=1, act=True):
    # Depthwise convolution
    return Conv(c1, c2, k, s, g=math.gcd(c1, c2), act=act)


class Conv(nn.Module):
    # Standard convolution
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):  # ch_in, ch_out, kernel, stride, padding, groups
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        return self.act(self.conv(x))


class TransformerLayer(nn.Module):
    # Transformer layer https://arxiv.org/abs/2010.11929 (LayerNorm layers removed for better performance)
    def __init__(self, c, num_heads):
        super().__init__()
        self.q = nn.Linear(c, c, bias=False)
        self.k = nn.Linear(c, c, bias=False)
        self.v = nn.Linear(c, c, bias=False)
        self.ma = nn.MultiheadAttention(embed_dim=c, num_heads=num_heads)
        self.fc1 = nn.Linear(c, c, bias=False)
        self.fc2 = nn.Linear(c, c, bias=False)

    def forward(self, x):
        x = self.ma(self.q(x), self.k(x), self.v(x))[0] + x
        x = self.fc2(self.fc1(x)) + x
        return x


class TransformerBlock(nn.Module):
    # Vision Transformer https://arxiv.org/abs/2010.11929
    def __init__(self, c1, c2, num_heads, num_layers):
        super().__init__()
        self.conv = None
        if c1 != c2:
            self.conv = Conv(c1, c2)
        self.linear = nn.Linear(c2, c2)  # learnable position embedding
        self.tr = nn.Sequential(*[TransformerLayer(c2, num_heads) for _ in range(num_layers)])
        self.c2 = c2

    def forward(self, x):
        if self.conv is not None:
            x = self.conv(x)
        b, _, w, h = x.shape
        p = x.flatten(2)
        p = p.unsqueeze(0)
        p = p.transpose(0, 3)
        p = p.squeeze(3)
        e = self.linear(p)
        x = p + e

        x = self.tr(x)
        x = x.unsqueeze(3)
        x = x.transpose(0, 3)
        x = x.reshape(b, self.c2, w, h)
        return x


class VGGblock(nn.Module):
    def __init__(self, num_convs, c1, c2):
        super(VGGblock, self).__init__()
        self.blk = []
        for num in range(num_convs):
            if num == 0:
                self.blk.append(nn.Sequential(nn.Conv2d(in_channels=c1, out_channels=c2, kernel_size=3, padding=1),
                                              nn.ReLU(),
                                              ))
            else:
                self.blk.append(nn.Sequential(nn.Conv2d(in_channels=c2, out_channels=c2, kernel_size=3, padding=1),
                                              nn.ReLU(),
                                              ))
        self.blk.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.vggblock = nn.Sequential(*self.blk)

    def forward(self, x):
        out = self.vggblock(x)

        return out


class ResNetblock(nn.Module):
    expansion = 4

    def __init__(self, c1, c2, stride=1):
        super(ResNetblock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=c1, out_channels=c2, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c2)
        self.conv2 = nn.Conv2d(in_channels=c2, out_channels=c2, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(in_channels=c2, out_channels=self.expansion*c2, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*c2)

        self.shortcut = nn.Sequential()
        if stride != 1 or c1 != self.expansion*c2:
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels=c1, out_channels=self.expansion*c2, kernel_size=1, stride=stride, bias=False),
                                          nn.BatchNorm2d(self.expansion*c2),
                                          )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)

        return out


class ResNetlayer(nn.Module):
    expansion = 4

    def __init__(self, c1, c2, stride=1, is_first=False, num_blocks=1):
        super(ResNetlayer, self).__init__()
        self.blk = []
        self.is_first = is_first

        if self.is_first:
            self.layer = nn.Sequential(nn.Conv2d(in_channels=c1, out_channels=c2, kernel_size=7, stride=2, padding=3, bias=False),
                                        nn.BatchNorm2d(c2),
                                        nn.ReLU(),
                                        nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
        else:
            self.blk.append(ResNetblock(c1, c2, stride))
            for i in range(num_blocks - 1):
                self.blk.append(ResNetblock(self.expansion*c2, c2, 1))
            self.layer = nn.Sequential(*self.blk)

    def forward(self, x):
        out = self.layer(x)

        return out


class Bottleneck(nn.Module):
    # Standard bottleneck
    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, shortcut, groups, expansion
        super(Bottleneck, self).__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, 3, 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    # CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super(BottleneckCSP, self).__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.m = nn.Sequential(*[Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)])

    def forward(self, x):
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), dim=1))))


class C3(nn.Module):
    # CSP Bottleneck with 3 convolutions
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super(C3, self).__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # act=FReLU(c2)
        self.m = nn.Sequential(*[Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)])

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class C3TR(C3):
    # C3 module with TransformerBlock()
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class SPP(nn.Module):
    # Spatial pyramid pooling layer used in YOLOv3-SPP
    def __init__(self, c1, c2, k=(5, 9, 13)):
        super(SPP, self).__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):  # equivalent to SPP(k=(5, 9, 13))
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.cv1(x)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # suppress torch 1.9.0 max_pool2d() warning
            y1 = self.m(x)
            y2 = self.m(y1)
            return self.cv2(torch.cat([x, y1, y2, self.m(y2)], 1))


class Focus(nn.Module):
    # Focus wh information into c-space
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):  # ch_in, ch_out, kernel, stride, padding, groups
        super(Focus, self).__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act)


    def forward(self, x):  # x(b,c,w,h) -> y(b,4c,w/2,h/2)

        return self.conv(torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1))


class Contract(nn.Module):
    # Contract width-height into channels, i.e. x(1,64,80,80) to x(1,256,40,40)
    def __init__(self, gain=2):
        super().__init__()
        self.gain = gain

    def forward(self, x):
        N, C, H, W = x.size()  # assert (H / s == 0) and (W / s == 0), 'Indivisible gain'
        s = self.gain
        x = x.view(N, C, H // s, s, W // s, s)  # x(1,64,40,2,40,2)
        x = x.permute(0, 3, 5, 1, 2, 4).contiguous()  # x(1,2,2,64,40,40)
        return x.view(N, C * s * s, H // s, W // s)  # x(1,256,40,40)


class Expand(nn.Module):
    # Expand channels into width-height, i.e. x(1,64,80,80) to x(1,16,160,160)
    def __init__(self, gain=2):
        super().__init__()
        self.gain = gain

    def forward(self, x):
        N, C, H, W = x.size()  # assert C / s ** 2 == 0, 'Indivisible gain'
        s = self.gain
        x = x.view(N, s, s, C // s ** 2, H, W)  # x(1,2,2,16,80,80)
        x = x.permute(0, 3, 4, 1, 5, 2).contiguous()  # x(1,16,80,2,80,2)
        return x.view(N, C // s ** 2, H * s, W * s)  # x(1,16,160,160)


class Concat(nn.Module):
    # Concatenate a list of tensors along dimension
    def __init__(self, dimension=1):
        super(Concat, self).__init__()
        self.d = dimension

    def forward(self, x):
        return torch.cat(x, self.d)


class Add(nn.Module):
    # Add a list of tensors and averge
    def __init__(self, weight=0.5):
        super().__init__()
        self.w = weight

    def forward(self, x):
        return x[0] * self.w + x[1] * (1 - self.w)


class Add2(nn.Module):
    #  x + transformer[0] or x + transformer[1]
    def __init__(self, c1, index):
        super().__init__()
        self.index = index

    def forward(self, x):
        if self.index == 0:
            return torch.add(x[0], x[1][0])
        elif self.index == 1:
            return torch.add(x[0], x[1][1])
        # return torch.add(x[0], x[1])


class NiNfusion(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        super(NiNfusion, self).__init__()

        self.concat = Concat(dimension=1)
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        y = self.concat(x)
        y = self.act(self.conv(y))

        return y


class DMAF(nn.Module):
    def __init__(self, c2):
        super(DMAF, self).__init__()


    def forward(self, x):
        x1 = x[0]
        x2 = x[1]

        subtract_vis = x1 - x2
        avgpool_vis = nn.AvgPool2d(kernel_size=(subtract_vis.size(2), subtract_vis.size(3)))
        weight_vis = torch.tanh(avgpool_vis(subtract_vis))

        subtract_ir = x2 - x1
        avgpool_ir = nn.AvgPool2d(kernel_size=(subtract_ir.size(2), subtract_ir.size(3)))
        weight_ir = torch.tanh(avgpool_ir(subtract_ir))

        x1_weight = subtract_vis * weight_ir
        x2_weight = subtract_ir * weight_vis

        return x1_weight, x2_weight


class NMS(nn.Module):
    # Non-Maximum Suppression (NMS) module
    conf = 0.25  # confidence threshold
    iou = 0.45  # IoU threshold
    classes = None  # (optional list) filter by class

    def __init__(self):
        super(NMS, self).__init__()

    def forward(self, x):
        return non_max_suppression(x[0], conf_thres=self.conf, iou_thres=self.iou, classes=self.classes)


class autoShape(nn.Module):
    # input-robust model wrapper for passing cv2/np/PIL/torch inputs. Includes preprocessing, inference and NMS
    conf = 0.25  # NMS confidence threshold
    iou = 0.45  # NMS IoU threshold
    classes = None  # (optional list) filter by class

    def __init__(self, model):
        super(autoShape, self).__init__()
        self.model = model.eval()

    def autoshape(self):
        print('autoShape already enabled, skipping... ')  # model already converted to model.autoshape()
        return self

    @torch.no_grad()
    def forward(self, imgs, size=640, augment=False, profile=False):

        t = [time_synchronized()]
        p = next(self.model.parameters())  # for device and type
        if isinstance(imgs, torch.Tensor):  # torch
            with amp.autocast(enabled=p.device.type != 'cpu'):
                return self.model(imgs.to(p.device).type_as(p), augment, profile)  # inference

        # Pre-process
        n, imgs = (len(imgs), imgs) if isinstance(imgs, list) else (1, [imgs])  # number of images, list of images
        shape0, shape1, files = [], [], []  # image and inference shapes, filenames
        for i, im in enumerate(imgs):
            f = f'image{i}'  # filename
            if isinstance(im, str):  # filename or uri
                im, f = np.asarray(Image.open(requests.get(im, stream=True).raw if im.startswith('http') else im)), im
            elif isinstance(im, Image.Image):  # PIL Image
                im, f = np.asarray(im), getattr(im, 'filename', f) or f
            files.append(Path(f).with_suffix('.jpg').name)
            if im.shape[0] < 5:  # image in CHW
                im = im.transpose((1, 2, 0))  # reverse dataloader .transpose(2, 0, 1)
            im = im[:, :, :3] if im.ndim == 3 else np.tile(im[:, :, None], 3)  # enforce 3ch input
            s = im.shape[:2]  # HWC
            shape0.append(s)  # image shape
            g = (size / max(s))  # gain
            shape1.append([y * g for y in s])
            imgs[i] = im if im.data.contiguous else np.ascontiguousarray(im)  # update
        shape1 = [make_divisible(x, int(self.stride.max())) for x in np.stack(shape1, 0).max(0)]  # inference shape
        x = [letterbox(im, new_shape=shape1, auto=False)[0] for im in imgs]  # pad
        x = np.stack(x, 0) if n > 1 else x[0][None]  # stack
        x = np.ascontiguousarray(x.transpose((0, 3, 1, 2)))  # BHWC to BCHW
        x = torch.from_numpy(x).to(p.device).type_as(p) / 255.  # uint8 to fp16/32
        t.append(time_synchronized())

        with amp.autocast(enabled=p.device.type != 'cpu'):
            # Inference
            y = self.model(x, augment, profile)[0]  # forward
            t.append(time_synchronized())

            # Post-process
            y = non_max_suppression(y, conf_thres=self.conf, iou_thres=self.iou, classes=self.classes)  # NMS
            for i in range(n):
                scale_coords(shape1, y[i][:, :4], shape0[i])

            t.append(time_synchronized())
            return Detections(imgs, y, files, t, self.names, x.shape)


class Detections:
    def __init__(self, imgs, pred, files, times=None, names=None, shape=None):
        super(Detections, self).__init__()
        d = pred[0].device  # device
        gn = [torch.tensor([*[im.shape[i] for i in [1, 0, 1, 0]], 1., 1.], device=d) for im in imgs]  # normalizations
        self.imgs = imgs  
        self.pred = pred  
        self.names = names  
        self.files = files  
        self.xyxy = pred  
        self.xywh = [xyxy2xywh(x) for x in pred] 
        self.xyxyn = [x / g for x, g in zip(self.xyxy, gn)] 
        self.xywhn = [x / g for x, g in zip(self.xywh, gn)]  
        self.n = len(self.pred) 
        self.t = tuple((times[i + 1] - times[i]) * 1000 / self.n for i in range(3)) 
        self.s = shape  

    def display(self, pprint=False, show=False, save=False, crop=False, render=False, save_dir=Path('')):
        for i, (im, pred) in enumerate(zip(self.imgs, self.pred)):
            str = f'image {i + 1}/{len(self.pred)}: {im.shape[0]}x{im.shape[1]} '
            if pred is not None:
                for c in pred[:, -1].unique():
                    n = (pred[:, -1] == c).sum()  
                    str += f"{n} {self.names[int(c)]}{'s' * (n > 1)}, " 
                if show or save or render or crop:
                    for *box, conf, cls in pred:  
                        label = f'{self.names[int(cls)]} {conf:.2f}'
                        if crop:
                            save_one_box(box, im, file=save_dir / 'crops' / self.names[int(cls)] / self.files[i])
                        else:  # all others
                            plot_one_box(box, im, label=label, color=colors(cls))

            im = Image.fromarray(im.astype(np.uint8)) if isinstance(im, np.ndarray) else im  # from np
            if pprint:
                print(str.rstrip(', '))
            if show:
                im.show(self.files[i])  # show
            if save:
                f = self.files[i]
                im.save(save_dir / f)  # save
                print(f"{'Saved' * (i == 0)} {f}", end=',' if i < self.n - 1 else f' to {save_dir}\n')
            if render:
                self.imgs[i] = np.asarray(im)

    def print(self):
        self.display(pprint=True) 
        print(f'Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS per image at shape {tuple(self.s)}' % self.t)

    def show(self):
        self.display(show=True) 

    def save(self, save_dir='runs/hub/exp'):
        save_dir = increment_path(save_dir, exist_ok=save_dir != 'runs/hub/exp', mkdir=True)  # increment save_dir
        self.display(save=True, save_dir=save_dir)  # save results

    def crop(self, save_dir='runs/hub/exp'):
        save_dir = increment_path(save_dir, exist_ok=save_dir != 'runs/hub/exp', mkdir=True)  # increment save_dir
        self.display(crop=True, save_dir=save_dir)  # crop results
        print(f'Saved results to {save_dir}\n')

    def render(self):
        self.display(render=True)  # render results
        return self.imgs

    def pandas(self):
        new = copy(self)  # return copy
        ca = 'xmin', 'ymin', 'xmax', 'ymax', 'confidence', 'class', 'name'  # xyxy columns
        cb = 'xcenter', 'ycenter', 'width', 'height', 'confidence', 'class', 'name'  # xywh columns
        for k, c in zip(['xyxy', 'xyxyn', 'xywh', 'xywhn'], [ca, ca, cb, cb]):
            a = [[x[:5] + [int(x[5]), self.names[int(x[5])]] for x in x.tolist()] for x in getattr(self, k)]  # update
            setattr(new, k, [pd.DataFrame(x, columns=c) for x in a])
        return new

    def tolist(self):
        x = [Detections([self.imgs[i]], [self.pred[i]], self.names, self.s) for i in range(self.n)]
        for d in x:
            for k in ['imgs', 'pred', 'xyxy', 'xyxyn', 'xywh', 'xywhn']:
                setattr(d, k, getattr(d, k)[0])  # pop out of list
        return x

    def __len__(self):
        return self.n


class Classify(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):  # ch_in, ch_out, kernel, stride, padding, groups
        super(Classify, self).__init__()
        self.aap = nn.AdaptiveAvgPool2d(1)  # to x(b,c1,1,1)
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g)  # to x(b,c2,1,1)
        self.flat = nn.Flatten()

    def forward(self, x):
        z = torch.cat([self.aap(y) for y in (x if isinstance(x, list) else [x])], 1)  # cat if list
        return self.flat(self.conv(z))  # flatten to x(b,c2)


class LearnableWeights(nn.Module):
    def __init__(self):
        super(LearnableWeights, self).__init__()
        self.w1 = nn.Parameter(torch.tensor([0.5]), requires_grad=True)
        self.w2 = nn.Parameter(torch.tensor([0.5]), requires_grad=True)

    def forward(self, x1, x2):
        out = x1 * self.w1 + x2 * self.w2
        return out


class InterferenceAwareCrossAttention(nn.Module):
    def __init__(self, d_model, h=8, attn_pdrop=0.1, resid_pdrop=0.1):
        super(InterferenceAwareCrossAttention, self).__init__()
        assert d_model % h == 0
        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h
        self.d_v = d_model // h

        self.que_proj_vis = nn.Linear(d_model, d_model)
        self.key_proj_vis = nn.Linear(d_model, d_model)
        self.val_proj_vis = nn.Linear(d_model, d_model)
        self.que_proj_ir  = nn.Linear(d_model, d_model)
        self.key_proj_ir  = nn.Linear(d_model, d_model)
        self.val_proj_ir  = nn.Linear(d_model, d_model)
        self.out_proj_vis = nn.Linear(d_model, d_model)
        self.out_proj_ir  = nn.Linear(d_model, d_model)

        # ── Layer Norm ────────────────────────────────────────────
        self.LN_vis = nn.LayerNorm(d_model)
        self.LN_ir  = nn.LayerNorm(d_model)

        # ── Dropout ───────────────────────────────────────────────
        self.attn_drop  = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)

        corr_dim = max(d_model // 4, 32)
        self.vis_corr_proj = nn.Sequential(
            nn.Linear(d_model, corr_dim),
            nn.LayerNorm(corr_dim)
        )
        self.ir_corr_proj = nn.Sequential(
            nn.Linear(d_model, corr_dim),
            nn.LayerNorm(corr_dim)
        )

        self.corr_temperature = nn.Parameter(
            torch.tensor(float(corr_dim) ** 0.5)
        )

        self.gamma_vis = nn.Parameter(torch.ones(1))
        self.gamma_ir  = nn.Parameter(torch.ones(1))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.zeros_(m.bias)
                nn.init.ones_(m.weight)

    def _split_heads(self, x, B, N):
        """(B, N, C) → (B, h, N, d_k)"""
        return x.view(B, N, self.h, self.d_k).permute(0, 2, 1, 3)

    def _compute_correspondence(self, vis_norm, ir_norm):
        vis_proj = self.vis_corr_proj(vis_norm)  # (B, N, corr_dim)
        ir_proj  = self.ir_corr_proj(ir_norm)    # (B, N, corr_dim)

        vis_proj = F.normalize(vis_proj, dim=-1, p=2)
        ir_proj  = F.normalize(ir_proj,  dim=-1, p=2)

        # ir_proj: (B,N,corr_dim) @ vis_proj.T: (B,corr_dim,N)
        sim_ir2vis = torch.matmul(
            ir_proj,
            vis_proj.transpose(-1, -2)
        ) / (self.corr_temperature + 1e-6)        # (B, N, N)

        sim_vis2ir = torch.matmul(
            vis_proj,
            ir_proj.transpose(-1, -2)
        ) / (self.corr_temperature + 1e-6)        # (B, N, N)

        M_vis = torch.sigmoid(sim_ir2vis)
        M_ir  = torch.sigmoid(sim_vis2ir)

        return M_vis, M_ir

    def forward(self, x):
        vis_tokens = x[0]
        ir_tokens  = x[1]
        B, N, C = vis_tokens.shape

        vis_norm = self.LN_vis(vis_tokens)
        ir_norm  = self.LN_ir(ir_tokens)

        M_vis, M_ir = self._compute_correspondence(
            vis_norm, ir_norm
        )

        Q_ir  = self._split_heads(
            self.que_proj_ir(ir_norm),   B, N
        )                                          # (B,h,N,d_k)
        K_vis = self._split_heads(
            self.key_proj_vis(vis_norm), B, N
        )                                          # (B,h,N,d_k)
        V_vis = self._split_heads(
            self.val_proj_vis(vis_norm), B, N
        )                                          # (B,h,N,d_v)

        Q_vis = self._split_heads(
            self.que_proj_vis(vis_norm), B, N
        )                                          # (B,h,N,d_k)
        K_ir  = self._split_heads(
            self.key_proj_ir(ir_norm),  B, N
        )                                          # (B,h,N,d_k)
        V_ir  = self._split_heads(
            self.val_proj_ir(ir_norm),  B, N
        )                                          # (B,h,N,d_v)

        raw_att_vis = torch.matmul(
            Q_ir,
            K_vis.permute(0, 1, 3, 2)
        ) / (self.d_k ** 0.5)                      # (B,h,N,N)

        raw_att_ir = torch.matmul(
            Q_vis,
            K_ir.permute(0, 1, 3, 2)
        ) / (self.d_k ** 0.5)                      # (B,h,N,N)

        M_vis_h = M_vis.unsqueeze(1).expand_as(raw_att_vis)
        M_ir_h  = M_ir.unsqueeze(1).expand_as(raw_att_ir)

        eps = 1e-6
        masked_att_vis = self.attn_drop(
            F.softmax(
                raw_att_vis + torch.log(M_vis_h + eps),
                dim=-1
            )
        )                                          # (B,h,N,N)

        masked_att_ir = self.attn_drop(
            F.softmax(
                raw_att_ir + torch.log(M_ir_h + eps),
                dim=-1
            )
        )                                          # (B,h,N,N)

        out_vis = torch.matmul(
            masked_att_vis, V_vis
        ).permute(0, 2, 1, 3).contiguous().view(B, N, C)
        out_vis = self.resid_drop(self.out_proj_vis(out_vis))

        out_ir = torch.matmul(
            masked_att_ir, V_ir
        ).permute(0, 2, 1, 3).contiguous().view(B, N, C)
        out_ir = self.resid_drop(self.out_proj_ir(out_ir))

        new_vis = vis_tokens + out_vis * self.gamma_vis
        new_ir  = ir_tokens  + out_ir  * self.gamma_ir

        return [new_vis, new_ir]


class ICP_Module(nn.Module):
    """公开版保留 ICP 接口，直接传递输入特征，不执行光照校正。"""

    def __init__(self, c1, c2, num_prototypes=4, raw_ch=3):
        super().__init__()
        warnings.warn(
            "This public version of IAFNet bypasses ICP. "
            "Use checkpoints trained with this version.",
            stacklevel=2,
        )

    def forward(self, x, raw_img=None):
        return x, None


class AdaptiveCFEA(nn.Module):
    def __init__(self, channels, use_flow=True):
        super(AdaptiveCFEA, self).__init__()
        self.use_flow = use_flow

        self.edge_extractor = nn.Sequential(
            nn.Conv2d(
                channels, channels,
                kernel_size=3, padding=1,
                groups=channels, bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.Tanh()
        )

        if use_flow:
            self.flow_estimator = nn.Sequential(
                nn.Conv2d(
                    channels * 2, channels // 2,
                    kernel_size=3, padding=1, bias=False
                ),
                nn.BatchNorm2d(channels // 2),
                nn.SiLU(inplace=True),
                nn.Conv2d(
                    channels // 2, 2,
                    kernel_size=3, padding=1
                )
            )
            nn.init.zeros_(self.flow_estimator[-1].weight)
            nn.init.zeros_(self.flow_estimator[-1].bias)

        else:
            self.channel_align = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),   # (B, C*2, 1, 1)
                nn.Flatten(),              # (B, C*2)
                nn.Linear(channels * 2, channels),
                nn.Sigmoid()
            )

    def forward(self, x):
        rgb_fea, ir_fea = x[0], x[1]
        B, C, H, W = rgb_fea.shape

        raw_edge = self.edge_extractor(rgb_fea)   # (B, C, H, W)

        if self.use_flow:

            cat_feat = torch.cat([rgb_fea, ir_fea], dim=1)
            flow = self.flow_estimator(cat_feat)   # (B, 2, H, W)

            y_grid, x_grid = torch.meshgrid(
                torch.arange(H, device=flow.device),
                torch.arange(W, device=flow.device),
                indexing='ij'
            )
            grid = torch.stack(
                (x_grid, y_grid), dim=0
            ).to(flow.dtype)                       # (2, H, W)
            grid = grid.unsqueeze(0).expand(
                B, -1, -1, -1
            )                                      # (B, 2, H, W)

            vgrid = grid + flow
            vgrid[:, 0, :, :] = (
                2.0 * vgrid[:, 0, :, :] / max(W - 1, 1) - 1.0
            )
            vgrid[:, 1, :, :] = (
                2.0 * vgrid[:, 1, :, :] / max(H - 1, 1) - 1.0
            )
            vgrid = vgrid.permute(0, 2, 3, 1)

            aligned_edge = F.grid_sample(
                raw_edge,
                vgrid,
                mode='bilinear',
                padding_mode='zeros',
                align_corners=True
            )                                      # (B, C, H, W)

        else:
            cat_feat = torch.cat([rgb_fea, ir_fea], dim=1)
            ch_weight = self.channel_align(
                cat_feat
            ).view(B, C, 1, 1)                     # (B, C, 1, 1)
            aligned_edge = raw_edge * ch_weight     # (B, C, H, W)

        return aligned_edge



class TransformerFusionBlock(nn.Module):
    def __init__(
        self,
        d_model,
        vert_anchors=16,
        horz_anchors=16,
        h=8,
        block_exp=4,
        n_layer=1,
        attn_pdrop=0.1,
        resid_pdrop=0.1
    ):
        super(TransformerFusionBlock, self).__init__()

        self.n_embd       = d_model
        self.vert_anchors = vert_anchors
        self.horz_anchors = horz_anchors

        self.pos_emb_vis = nn.Parameter(
            torch.zeros(1, vert_anchors * horz_anchors, d_model)
        )
        self.pos_emb_ir = nn.Parameter(
            torch.zeros(1, vert_anchors * horz_anchors, d_model)
        )

        self.avgpool = AdaptivePool2d(vert_anchors, horz_anchors, 'avg')
        self.maxpool = AdaptivePool2d(vert_anchors, horz_anchors, 'max')
        self.vis_coefficient = LearnableWeights()
        self.ir_coefficient  = LearnableWeights()

        self.iaca_layers = nn.ModuleList([
            InterferenceAwareCrossAttention(
                d_model, h, attn_pdrop, resid_pdrop
            )
            for _ in range(n_layer)
        ])

        self.ffn_vis = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, block_exp * d_model),
            nn.GELU(),
            nn.Linear(block_exp * d_model, d_model),
            nn.Dropout(resid_pdrop)
        )
        self.ffn_ir = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, block_exp * d_model),
            nn.GELU(),
            nn.Linear(block_exp * d_model, d_model),
            nn.Dropout(resid_pdrop)
        )

        self.concat      = Concat(dimension=1)
        self.conv1x1_out = Conv(
            c1=d_model * 2, c2=d_model,
            k=1, s=1, p=0, g=1, act=True
        )

        self.edge_gate = nn.Sequential(
            nn.Conv2d(
                d_model * 2, d_model // 2,
                kernel_size=1, bias=False
            ),
            nn.BatchNorm2d(d_model // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                d_model // 2, 1,
                kernel_size=3, padding=1
            ),
            nn.Sigmoid()
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_() 
            module.weight.data.fill_(1.0)

    def forward(self, x):
        rgb_fea      = x[0]
        ir_fea       = x[1]
        aligned_edge = x[2]

        assert rgb_fea.shape[0] == ir_fea.shape[0]
        bs, _, h, w = rgb_fea.shape

        new_rgb = self.vis_coefficient(
            self.avgpool(rgb_fea), self.maxpool(rgb_fea)
        )                                          # (B, C, nh, nw)
        new_ir = self.ir_coefficient(
            self.avgpool(ir_fea), self.maxpool(ir_fea)
        )                                          # (B, C, nh, nw)

        new_c = new_rgb.shape[1]
        new_h = new_rgb.shape[2]
        new_w = new_rgb.shape[3]

        vis_flat = (
            new_rgb.contiguous()
                   .view(bs, new_c, -1)
                   .permute(0, 2, 1)
            + self.pos_emb_vis
        )                                          # (B, N, C)
        ir_flat = (
            new_ir.contiguous()
                  .view(bs, new_c, -1)
                  .permute(0, 2, 1)
            + self.pos_emb_ir
        )                                          # (B, N, C)

        for iaca in self.iaca_layers:
            result = iaca([vis_flat, ir_flat])
            vis_flat = result[0]
            ir_flat  = result[1]

        vis_flat = vis_flat + self.ffn_vis(vis_flat)
        ir_flat  = ir_flat  + self.ffn_ir(ir_flat)

        vis_2d = vis_flat.contiguous().view(
            bs, new_h, new_w, new_c
        ).permute(0, 3, 1, 2)                      # (B,C,new_h,new_w)

        interp_mode = 'nearest' if self.training else 'bilinear'
        vis_2d = F.interpolate(vis_2d, size=(h, w), mode=interp_mode)
        new_rgb_fea = vis_2d + rgb_fea

        ir_2d = ir_flat.contiguous().view(
            bs, new_h, new_w, new_c
        ).permute(0, 3, 1, 2)
        ir_2d = F.interpolate(ir_2d, size=(h, w), mode=interp_mode)
        new_ir_fea = ir_2d + ir_fea

        new_fea = self.conv1x1_out(
            self.concat([new_rgb_fea, new_ir_fea])
        )                                          # (B, C, H, W)

        gate_weight = self.edge_gate(
            torch.cat([new_fea, aligned_edge], dim=1)
        )                                          # (B,1,H,W) 0~1
        new_fea = new_fea + aligned_edge * gate_weight

        return new_fea


class AdaptivePool2d(nn.Module):
    def __init__(self, output_h, output_w, pool_type='avg'):
        super(AdaptivePool2d, self).__init__()

        self.output_h = output_h
        self.output_w = output_w
        self.pool_type = pool_type

    def forward(self, x):
        _, _, input_h, input_w = x.shape

        if (input_h > self.output_h) or (input_w > self.output_w):
            self.stride_h = input_h // self.output_h
            self.stride_w = input_w // self.output_w
            self.kernel_size = (input_h - (self.output_h - 1) * self.stride_h, input_w - (self.output_w - 1) * self.stride_w)

            if self.pool_type == 'avg':
                y = nn.AvgPool2d(kernel_size=self.kernel_size, stride=(self.stride_h, self.stride_w), padding=0)(x)
            else:
                y = nn.MaxPool2d(kernel_size=self.kernel_size, stride=(self.stride_h, self.stride_w), padding=0)(x)
        else:
            y = x

        return y

class SE_Block(nn.Module):
    def __init__(self, inchannel, ratio=16):
        super(SE_Block, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(inchannel, inchannel // ratio, bias=False),
            nn.ReLU(),
            nn.Linear(inchannel // ratio, inchannel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.gap(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)

        return x * y.expand_as(x)


class Channel_Attention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16, pool_types=['avg', 'max']):

        super(Channel_Attention, self).__init__()

        self.pool_types = pool_types
        self.in_channels = in_channels
        self.shared_mlp = nn.Sequential(nn.Flatten(),
                                        nn.Linear(in_features=in_channels, out_features=in_channels//reduction_ratio),
                                        nn.ReLU(),
                                        nn.Linear(in_features=in_channels//reduction_ratio, out_features=in_channels)
                                        )

    def forward(self, x):
        channel_attentions = []

        for pool_types in self.pool_types:
            if pool_types == 'avg':
                pool_init = nn.AvgPool2d(kernel_size=(x.size(2), x.size(3)))
                avg_pool = pool_init(x)
                channel_attentions.append(self.shared_mlp(avg_pool))
            elif pool_types == 'max':
                pool_init = nn.MaxPool2d(kernel_size=(x.size(2), x.size(3)))
                max_pool = pool_init(x)
                channel_attentions.append(self.shared_mlp(max_pool))

        pooling_sums = torch.stack(channel_attentions, dim=0).sum(dim=0)
        output = nn.Sigmoid()(pooling_sums).unsqueeze(2).unsqueeze(3).expand_as(x)

        return x * output

class Spatial_Attention(nn.Module):
    def __init__(self, kernel_size=7):
        super(Spatial_Attention, self).__init__()

        self.spatial_attention = nn.Sequential(nn.Conv2d(in_channels=2, out_channels=1, kernel_size=kernel_size, stride=1, dilation=1, padding=(kernel_size-1)//2, bias=False),
                                               nn.BatchNorm2d(num_features=1, eps=1e-5, momentum=0.01, affine=True)
                                               )

    def forward(self, x):
        x_compress = torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)
        x_output = self.spatial_attention(x_compress)  
        scaled = nn.Sigmoid()(x_output)

        return x * scaled  


class CBAM(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16, pool_types=['avg', 'max'], spatial=True):
        super(CBAM, self).__init__()

        self.spatial = spatial
        self.channel_attention = Channel_Attention(in_channels=in_channels, reduction_ratio=reduction_ratio, pool_types=pool_types)

        if self.spatial:
            self.spatial_attention = Spatial_Attention(kernel_size=7)

    def forward(self, x):
        x_out = self.channel_attention(x)
        if self.spatial:
            x_out = self.spatial_attention(x_out)

        return x_out
