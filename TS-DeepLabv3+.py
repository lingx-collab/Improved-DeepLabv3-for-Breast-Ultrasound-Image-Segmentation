import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from nets.xception import xception
from nets.mobilenetv2 import mobilenetv2

class MobileNetV2(nn.Module):
    def __init__(self, downsample_factor=8, pretrained=True):
        super(MobileNetV2, self).__init__()
        from functools import partial

        model           = mobilenetv2(pretrained)
        self.features   = model.features[:-1]

        self.total_idx  = len(self.features)
        self.down_idx   = [2, 4, 7, 14]

        if downsample_factor == 8:
            for i in range(self.down_idx[-2], self.down_idx[-1]):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=2)
                )
            for i in range(self.down_idx[-1], self.total_idx):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=4)
                )
        elif downsample_factor == 16:
            for i in range(self.down_idx[-1], self.total_idx):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=2)
                )

    def _nostride_dilate(self, m, dilate):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            if m.stride == (2, 2):
                m.stride = (1, 1)
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate//2, dilate//2)
                    m.padding = (dilate//2, dilate//2)
            else:
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate, dilate)
                    m.padding = (dilate, dilate)

    def forward(self, x):
        low_level_feature_4 = self.features[:4](x)  # 4倍下采样特征
        low_level_feature_8 = self.features[4:7](low_level_feature_4)  # 8倍下采样特征
        x = self.features[7:](low_level_feature_8)  # 16倍下采样特征（主干最后输出）
        return low_level_feature_4, low_level_feature_8, x


class ECA_Block(nn.Module):
    def __init__(self, in_planes, k_size=3):
        super(ECA_Block, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.avg_pool(x)
        avg_out = avg_out.squeeze(-1).transpose(-1, -2)
        avg_out = self.conv(avg_out)
        avg_out = avg_out.transpose(-1, -2).unsqueeze(-1)

        max_out = self.max_pool(x)
        max_out = max_out.squeeze(-1).transpose(-1, -2)
        max_out = self.conv(max_out)
        max_out = max_out.transpose(-1, -2).unsqueeze(-1)

        out = avg_out + max_out
        out = self.sigmoid(out)
        return x * out


#-----------------------------------------#
#   ASPP特征提取模块
#   利用不同膨胀率的膨胀卷积进行特征提取
#-----------------------------------------#
class ASPP(nn.Module):
    def __init__(self, dim_in, dim_out, rate=1, bn_mom=0.1):
        super(ASPP, self).__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, dilation=rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
            ECA_Block(dim_out),  # Replace SE Block with ECA Block
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=6*rate, dilation=6*rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=12*rate, dilation=12*rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=18*rate, dilation=18*rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch5_conv = nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=True)
        self.branch5_bn = nn.BatchNorm2d(dim_out, momentum=bn_mom)
        self.branch5_relu = nn.ReLU(inplace=True)
        self.branch5_eca = ECA_Block(dim_out)  # Replace SE Block with ECA Block

        # 1x1卷积用于调整通道数
        self.branch12_to_branch3_conv = nn.Conv2d(dim_out * 2, dim_in, 1, 1, padding=0, bias=True)
        self.branch123_to_branch4_conv = nn.Conv2d(dim_out * 3, dim_in, 1, 1, padding=0, bias=True)

        self.conv_cat = nn.Sequential(
            nn.Conv2d(dim_out * 5, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # branch1和branch2的输出
        conv1x1 = self.branch1(x)
        conv3x3_1 = self.branch2(x)

        # branch3的输入是branch1和branch2的输出拼接
        concat12 = torch.cat([conv1x1, conv3x3_1], dim=1)
        concat12 = self.branch12_to_branch3_conv(concat12)
        conv3x3_3 = self.branch3(concat12)

        # branch4的输入是branch1、branch2和branch3的输出拼接
        concat123 = torch.cat([conv1x1, conv3x3_1, conv3x3_3], dim=1)
        concat123 = self.branch123_to_branch4_conv(concat123)
        conv3x3_4 = self.branch4(concat123)

        # branch5保持不变
        global_feature = torch.mean(x, 2, keepdim=True)
        global_feature = torch.mean(global_feature, 3, keepdim=True)
        global_feature = self.branch5_conv(global_feature)
        global_feature = self.branch5_bn(global_feature)
        global_feature = self.branch5_relu(global_feature)
        global_feature = self.branch5_eca(global_feature)  # Apply ECA Block here
        global_feature = F.interpolate(global_feature, (x.size(2), x.size(3)), None, 'bilinear', True)

        # 将五个分支的内容堆叠起来
        feature_cat = torch.cat([conv1x1, conv3x3_1, conv3x3_3, conv3x3_4, global_feature], dim=1)
        result = self.conv_cat(feature_cat)
        return result

class BAM(nn.Module):
    def __init__(self, channels):
        super(BAM, self).__init__()
        # 通道注意力模块
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 16, channels, kernel_size=1),
            nn.Sigmoid()
        )
        # 空间注意力模块
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, stride=1, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力
        channel_att = self.channel_attention(x)
        x = x * channel_att

        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = torch.cat([avg_out, max_out], dim=1)
        spatial_att = self.spatial_attention(spatial_att)
        x = x * spatial_att

        return x


class CoTFusionModule(nn.Module):
    def __init__(self, shallow_channels, deep_channels, mid_channels=256):
        super(CoTFusionModule, self).__init__()

        # 上下文提取（轻量卷积）——对浅层特征进行上下文建模
        self.context_conv = nn.Sequential(
            nn.Conv2d(shallow_channels, shallow_channels, kernel_size=3, padding=1, groups=shallow_channels, bias=False),  # DW卷积
            nn.BatchNorm2d(shallow_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(shallow_channels, shallow_channels, kernel_size=1, bias=False),  # PW卷积
            nn.BatchNorm2d(shallow_channels),
            nn.ReLU(inplace=True)
        )

        # 注意力权重生成模块
        self.attention_generator = nn.Sequential(
            nn.Conv2d(shallow_channels * 2 + deep_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, shallow_channels * 2 + deep_channels, kernel_size=1),
            nn.Sigmoid()
        )

        # 最终融合卷积
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(shallow_channels * 2 + deep_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, shallow_feat, deep_feat):
        # 上下文建模
        shallow_context = self.context_conv(shallow_feat)

        # 拼接特征
        fusion = torch.cat([shallow_feat, shallow_context, deep_feat], dim=1)

        # 注意力生成
        attention = self.attention_generator(fusion)

        # 加权融合
        fusion = fusion * attention

        # 融合卷积整合
        out = self.fusion_conv(fusion)
        return out
class EdgeResidualBlock(nn.Module):
    def __init__(self, channels):
        super(EdgeResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        out = self.relu(out)
        return out

class GEM(nn.Module):
    def __init__(self, shallow_channels, deep_channels, mid_channels=256):
        super(GEM, self).__init__()
        # 经典边缘算子卷积核（Sobel）
        sobel_kernel_x = torch.tensor([[[[-1, 0, 1],
                                         [-2, 0, 2],
                                         [-1, 0, 1]]]], dtype=torch.float32)
        sobel_kernel_y = torch.tensor([[[[-1, -2, -1],
                                         [0, 0, 0],
                                         [1, 2, 1]]]], dtype=torch.float32)
        # 复制sobel卷积核到多通道输入
        self.register_buffer('sobel_kernel_x', sobel_kernel_x.repeat(shallow_channels, 1, 1, 1))
        self.register_buffer('sobel_kernel_y', sobel_kernel_y.repeat(shallow_channels, 1, 1, 1))

        # 残差块增强边缘特征
        self.edge_resblock = EdgeResidualBlock(shallow_channels * 2)

        # 门控机制（空间门控）
        self.gate_conv = nn.Sequential(
            nn.Conv2d(shallow_channels * 2, shallow_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(shallow_channels * 2),
            nn.Sigmoid()
        )

        # 上采样 + 深层特征融合卷积
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(shallow_channels * 2 + deep_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, shallow_feat, deep_feat):
        # 经典边缘算子计算（对每个通道独立计算）
        grad_x = F.conv2d(shallow_feat, self.sobel_kernel_x, padding=1, groups=shallow_feat.shape[1])
        grad_y = F.conv2d(shallow_feat, self.sobel_kernel_y, padding=1, groups=shallow_feat.shape[1])

        # 拼接边缘特征和原浅层特征
        edge_feat = torch.cat([grad_x, grad_y], dim=1)

        # 残差块增强
        edge_feat = self.edge_resblock(edge_feat)

        # 门控机制加权
        gate = self.gate_conv(edge_feat)
        gated_edge_feat = edge_feat * gate

        # 上采样至深层特征空间大小
        gated_edge_feat_upsampled = F.interpolate(gated_edge_feat, size=deep_feat.shape[2:], mode='bilinear', align_corners=True)

        # 融合浅层边缘特征与深层语义特征
        fusion = torch.cat([gated_edge_feat_upsampled, deep_feat], dim=1)
        out = self.fusion_conv(fusion)
        return out

class FCA_Block(nn.Module):
    def __init__(self, channels, reduction=16):
        super(FCA_Block, self).__init__()
        self.conv1 = nn.Conv1d(channels, channels // reduction, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(channels // reduction, channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        # 频域映射
        ffted = torch.fft.fft2(x)
        ffted = torch.abs(ffted)
        y = torch.mean(ffted.view(b, c, -1), dim=2, keepdim=True)  # [B, C, 1]
        y = self.conv1(y)
        y = self.relu(y)
        y = self.conv2(y)
        y = self.sigmoid(y)
        return x * y.view(b, c, 1, 1)

class DCTFCAFusion(nn.Module):
    def __init__(self, in_channels_aspp, in_channels_shallow, out_channels=256):
        super(DCTFCAFusion, self).__init__()
        self.fca = FCA_Block(in_channels_aspp + in_channels_shallow)
        self.out_conv = nn.Sequential(
            nn.Conv2d(in_channels_aspp + in_channels_shallow, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, aspp_feat, shallow_feat):
        # 拼接后做 FCA 注意力
        x = torch.cat([aspp_feat, shallow_feat], dim=1)
        x = self.fca(x)
        # 输出卷积处理
        return self.out_conv(x)

class CoT_GEM_FCA_Fusion(nn.Module):
    def __init__(self, shallow_channels, deep_channels, mid_channels=256, out_channels=256):
        super(CoT_GEM_FCA_Fusion, self).__init__()

        self.branch1 = CoTFusionModule(shallow_channels, deep_channels, mid_channels)
        self.branch2 = GEM(shallow_channels, deep_channels, mid_channels)
        self.branch3 = DCTFCAFusion(deep_channels, shallow_channels, mid_channels)

        # 三个分支输出后拼接的融合层
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(mid_channels * 3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, shallow_feat, deep_feat):
        out1 = self.branch1(shallow_feat, deep_feat)
        out2 = self.branch2(shallow_feat, deep_feat)
        out3 = self.branch3(deep_feat, shallow_feat)

        fused = torch.cat([out1, out2, out3], dim=1)
        out = self.fusion_conv(fused)

        # 返回三个分支结果和融合后的结果
        return out1, out2, out3, out


class DeepLab(nn.Module):
    def __init__(self, num_classes, backbone="mobilenet", pretrained=True, downsample_factor=16):
        super(DeepLab, self).__init__()

        if backbone == "mobilenet":
            self.backbone = MobileNetV2(downsample_factor=downsample_factor, pretrained=pretrained)
            backbone_out_channels = 320
            shallow_ch1, shallow_ch2 = 24, 32
        elif backbone == "xception":
            self.backbone = xception(pretrained=pretrained)
            backbone_out_channels = 2048
            shallow_ch1, shallow_ch2 = 256, 728
        else:
            raise NotImplementedError(f"Backbone {backbone} not implemented.")

        self.aspp = ASPP(dim_in=backbone_out_channels, dim_out=256)

        self.shallow_fuse_conv = nn.Sequential(
            nn.Conv2d(shallow_ch1 + shallow_ch2, 48, 3, 1, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        self.shortcut_conv = nn.Sequential(
            nn.Conv2d(48, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        self.fusion_module = CoT_GEM_FCA_Fusion(
            shallow_channels=48,
            deep_channels=256,
            mid_channels=256,
            out_channels=256
        )

        self.cls_conv = nn.Conv2d(256, num_classes, 1)

        # **新增：定义保存中间特征的字典**
        self.intermediate_features = {}

    def forward(self, x):
        H, W = x.size(2), x.size(3)

        # Backbone 特征提取
        low_level_feature_4, low_level_feature_8, x_backbone = self.backbone(x)

        if not self.training:
            self.intermediate_features['backbone'] = x_backbone.detach().cpu()

        # ASPP 处理
        x_aspp = self.aspp(x_backbone)

        if not self.training:
            self.intermediate_features['aspp'] = x_aspp.detach().cpu()

        # 融合浅层特征
        low_level_feature_8_up = F.interpolate(
            low_level_feature_8, size=low_level_feature_4.shape[2:], mode='bilinear', align_corners=True)
        shallow_fused = self.shallow_fuse_conv(torch.cat((low_level_feature_4, low_level_feature_8_up), dim=1))
        shallow_fused = self.shortcut_conv(shallow_fused)

        if not self.training:
            self.intermediate_features['shallow_fused'] = shallow_fused.detach().cpu()

        # 对齐 ASPP 输出
        x_aspp_up = F.interpolate(x_aspp, size=shallow_fused.shape[2:], mode='bilinear', align_corners=True)

        # 三个分支输出 + 融合结果
        out1, out2, out3, fused = self.fusion_module(shallow_fused, x_aspp_up)

        if not self.training:
            self.intermediate_features['cgf_branch1'] = out1.detach().cpu()
            self.intermediate_features['cgf_branch2'] = out2.detach().cpu()
            self.intermediate_features['cgf_branch3'] = out3.detach().cpu()
            self.intermediate_features['fused'] = fused.detach().cpu()

        # 分类卷积
        x_out = self.cls_conv(fused)

        # 插值回原图大小
        x_out = F.interpolate(x_out, size=(H, W), mode='bilinear', align_corners=True)

        return x_out




