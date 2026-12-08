# RGB–Radar Fusion Modules

面向 RGB 与毫米波雷达多模态目标检测的核心特征融合模块实现（基于 PyTorch）。针对跨模态特征在空间位置上存在错位、不同区域传感器可靠性不一致导致直接拼接（concat）效果不稳定的问题，本仓库将融合过程拆解为**跨尺度空间对齐**与**分组一致性门控融合**两个独立阶段，并配套无数据依赖的单元测试。

[GitHub Repository](https://github.com/swryee/rgb-radar-fusion-modules)

## 项目结构

```text
rgb-radar-fusion-modules/
├── fusion/
│   ├── reliable_spatial_align.py    # 跨尺度空间对齐模块
│   └── consistency_group_gate.py    # 分组一致性门控融合模块
├── tests/
│   └── test_modules.py              # 模块初始化、消融开关与梯度稳定性单元测试
└── requirements.txt
