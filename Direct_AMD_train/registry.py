# -*- coding: utf-8 -*-
"""补丁注册表：每条补丁的元数据。

这个库从「给 ultralytics 打补丁」升级成「给 DirectML 后端打补丁」，
补丁也就分成了两层：

  * torch 层       —— 改 torch / torch_directml 自己的算子语义，与框架无关
  * ultralytics 层 —— 改 ultralytics 的内部行为

这里把每条补丁的症状、修法、影响范围记在一处，
`python -m Direct_AMD_train patches` 可以直接打出来看，
换 torch-directml 版本时照着这张表复核即可。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

__all__ = ["PatchInfo", "list_patches", "format_patches", "LAYERS"]

LAYERS = ("torch", "ultralytics")


class PatchInfo(object):
    """一条补丁的元数据。"""

    __slots__ = ("name", "layer", "ops", "symptom", "fix", "tasks", "note")

    def __init__(self, name: str, layer: str, ops, symptom: str,
                 fix: str, tasks=("*",), note: str = ""):
        self.name = name
        self.layer = layer
        self.ops = tuple(ops)
        self.symptom = symptom
        self.fix = fix
        self.tasks = tuple(tasks)
        self.note = note

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "layer": self.layer,
            "ops": self.ops,
            "symptom": self.symptom,
            "fix": self.fix,
            "tasks": self.tasks,
            "note": self.note,
        }


_PATCHES = (
    PatchInfo(
        "patch_inference_mode", "torch", ("torch.inference_mode",),
        "BatchNorm 原地写缓冲区与 inference tensor 冲突，报 "
        "Cannot set version_counter for inference tensor",
        "降级成 no_grad（语义等价，验证阶段不再报错）",
        tasks=("*",),
    ),
    PatchInfo(
        "patch_unique", "torch", ("torch.unique",),
        "二维以上输入直接把进程打崩（0xC0000409）；return_counts 不支持；"
        "bool 输入数值错（少一个 False）",
        "按情况回 CPU；一维数值类型留在显卡上",
        tasks=("*",),
        note="ultralytics 的标签匹配用 unique(return_counts=True)，本来就要回 CPU",
    ),
    PatchInfo(
        "patch_sort", "torch", ("torch.argsort", "torch.sort", "torch.topk"),
        "待排的值全部相等时 UnicodeDecodeError（后端错误消息解不出来），"
        "sort / topk 一样，stable=True 也救不回来",
        "先试原生，炸了回 CPU 重算（.cpu() 可微，梯度与 CPU 逐位相同）",
        tasks=("*",),
    ),
    PatchInfo(
        "patch_scatter", "torch", ("Tensor.scatter_add_",),
        "不支持这个原地算子，而且原生实现不累加（数值就是错的）",
        "dim=0 且一维 index 时改走 index_put_(accumulate=True)，整段留在显卡上；"
        "其余回 CPU",
        tasks=("*",),
    ),
    PatchInfo(
        "patch_bool_ops", "torch",
        ("Tensor.__mul__", "Tensor.__add__", "Tensor.__sub__", "Tensor.__div__"),
        "float32 * bool 的结果 dtype 被判成 bool，数值被截断成全 False",
        "非浮点操作数转成对方 dtype",
        tasks=("*",),
        note="ultralytics 的 align_metric *= mask_pos 就是这个写法",
    ),
    PatchInfo(
        "patch_memory", "torch", ("torch_directml.PrivateUse1Module",),
        "没有 memory_reserved / memory_allocated 等方法，"
        "打日志时抛 AttributeError 把训练打断",
        "补一组恒为 0 的实现",
        tasks=("*",),
    ),
    PatchInfo(
        "patch_cat", "torch", ("torch.cat",),
        "拼接维上长度为 0 的张量不能参与 cat（UnicodeDecodeError）",
        "跳过空张量（语义与 CPU 等价）",
        tasks=("*",),
        note="ultralytics 的 NMS 里 mask 是 0 列张量",
    ),
    PatchInfo(
        "patch_gather", "torch", ("torch.gather",),
        "gather 的反向把散射累加做成了「取平均」（64 份贡献摊成 1）",
        "反向在 CPU 上 scatter_add_",
        tasks=("*",),
    ),
    PatchInfo(
        "patch_bce", "torch", ("torch.nn.BCEWithLogitsLoss", "F.binary_cross_entropy_with_logits"),
        "内部 log_sigmoid_forward 不支持，回落 CPU；反向梯度搬不回显卡，"
        "分类分支梯度直接是 0",
        "用 softplus 公式自己实现，整段留在显卡上算",
        tasks=("detect", "segment", "pose", "obb", "classify"),
    ),
    PatchInfo(
        "patch_addmv", "torch", ("torch.addmv",),
        "aten::addmv.out 不支持（matmul(N-D, 1-D) 在 DML 上正好被拆成它），"
        "CPU 回落且回归分支的梯度比 CPU 大 3.5 倍",
        "改写成 elementwise 形式",
        tasks=("detect", "segment", "pose", "obb"),
    ),
    PatchInfo(
        "patch_one_hot", "torch", ("torch.nn.functional.one_hot",),
        "DirectML 的 scatter 拒绝 one_hot 所需的部分维度写入",
        "用 CPU 对整数标签做独热编码及范围检查，再传回原设备",
        tasks=(),
    ),
    PatchInfo(
        "patch_max_backward", "torch", ("torch.max", "Tensor.max"),
        "沿单个维度求最大值时，原生反向 scatter 会拒绝部分维度",
        "根据前向返回的索引广播梯度，保留并列最大值的索引语义",
        tasks=(),
    ),
    PatchInfo(
        "patch_layer_norm", "torch", ("torch.nn.functional.layer_norm",),
        "DirectML 训练中部分输入维度的 LayerNorm 反向计算图编译失败",
        "连续 FP32 单轴训练优先复用原生归一化统计量，显式计算梯度，其他支持形状保留分解路径",
        tasks=(),
    ),
    PatchInfo(
        "patch_repeat", "torch", ("Tensor.repeat",),
        "四维张量重复后反向传播的中间张量超过 DirectML 维度上限",
        "沿重复轴逐次还原并求和，不产生八维中间张量",
        tasks=(),
    ),
    PatchInfo(
        "patch_lerp", "torch", ("Tensor.lerp_",),
        "AdamW 一阶矩更新的标量插值回落 CPU",
        "对连续 FP32 缓冲区用设备端差值和乘加更新",
        tasks=(),
    ),
    PatchInfo(
        "patch_conv3d", "torch", ("F.conv3d", "torch.conv3d"),
        "部分 DirectML 版本将五维视频输入传给仅支持四维输入的卷积内核",
        "仅遇到对应的维度错误时在 CPU 执行卷积并将结果传回原设备",
        tasks=(),
    ),
    PatchInfo(
        "patch_cdist", "torch", ("torch.cdist",),
        "DirectML 的 L1 距离在两个点集长度不同时可能报维度错误",
        "小型点集显式展开点对并沿特征维求和，大型点集用 CPU 控制内存开销",
        tasks=(),
    ),
    PatchInfo(
        "patch_slot_assign", "torch",
        ("Tensor.__setitem__", "Tensor.__imul__", "Tensor.__iadd__"),
        "视图的 storage_offset 恒为 0，原地赋值的反向把梯度写错槽位"
        "（致命：分类分支梯度恒为 0，训练不收敛）",
        "槽位赋值改走 index_put_，视图上的原地算子改成 out-of-place 计算 + no_grad 写回",
        tasks=("detect", "segment", "pose", "obb"),
    ),
    PatchInfo(
        "patch_flat_index", "torch", ("Tensor.__getitem__",),
        "高级索引（t[i0, i1, ...]）带梯度时不是并行 kernel，而是一串 copy_"
        "（前向 175 ms，no_grad 下只要 47 ms）",
        "折算成扁平偏移 + gather（并行 kernel），反向用 index_put_(accumulate=True) "
        "在显卡上散射累加",
        tasks=("detect", "segment", "pose", "obb"),
        note="空张量 / 空索引会回退原生（gather 表达不出空输出）",
    ),
    PatchInfo(
        "patch_empty_ops", "torch", ("Tensor.sub", "Tensor.sub_", "torch.sub"),
        "0 尺寸张量做减法时输出形状算塌（(0,4) 减 (0,4) 报 "
        "size of tensor a (0) must match the size of tensor b (4)），"
        "整轮验证被打断、训练退出",
        "结果为空的减法直接按 CPU 规则造出空结果，不去后端",
        tasks=("*",),
        note="ultralytics 的 NMS 里 xywh2xyxy 排在空判断之前，"
             "零候选帧就会踩到；模型越准越容易踩",
    ),
    PatchInfo(
        "patch_device", "ultralytics", ("ultralytics.utils.torch_utils.select_device",),
        "select_device 不认 privateuseone，传 privateuseone:0 报 Invalid CUDA device",
        "拦下 privateuseone 直通",
        tasks=("*",),
    ),
    PatchInfo(
        "patch_ultralytics_memory", "ultralytics",
        ("ultralytics.engine.trainer.BaseTrainer._get_memory",),
        "训练进度条问显存，DirectML 没有这个方法",
        "恒返回 0",
        tasks=("*",),
    ),
    PatchInfo(
        "patch_probiou", "ultralytics", ("ultralytics.utils.metrics.batch_probiou",),
        "OBB 的旋转框 IoU 在 DirectML 上不支持（UnicodeDecodeError）",
        "回 CPU 算完再搬回显卡",
        tasks=("obb",),
    ),
    PatchInfo(
        "patch_loss_on_cpu", "ultralytics",
        ("ultralytics.utils.loss.v8DetectionLoss",),
        "小模型 / 小输入上，损失在 CPU 反而更快（DirectML 每个算子有 0.2~3 ms 固定开销）",
        "可选开关：把损失计算搬回 CPU，模型前后向仍留在显卡",
        tasks=("detect",),
        note="默认关闭；实测损失前向 52 ms(显卡) vs 24 ms(CPU)",
    ),
)


def list_patches(layer: Optional[str] = None) -> List[Dict[str, Any]]:
    """返回补丁清单（layer 为 "torch" / "ultralytics" 时只给那一层）。"""
    out = []
    for p in _PATCHES:
        if layer and p.layer != layer:
            continue
        out.append(p.as_dict())
    return out


def format_patches(layer: Optional[str] = None) -> str:
    """把补丁清单渲染成一张可读的表。"""
    rows = list_patches(layer)
    if not rows:
        return "（没有补丁）"
    lines = []
    lines.append("%-24s %-12s %s" % ("补丁", "层", "修的问题"))
    lines.append("-" * 96)
    for r in rows:
        lines.append("%-24s %-12s %s" % (r["name"], r["layer"], r["symptom"]))
        lines.append("%-24s %-12s   -> %s" % ("", "", r["fix"]))
        if r["tasks"] != ("*",):
            lines.append("%-24s %-12s   适用: %s" % ("", "", ", ".join(r["tasks"])))
    return "\n".join(lines)
