# 结构感知最优传输蓝噪声采样（Structure-Aware OT Blue Noise）

本项目为 CS460 最终作业的可复现代码与原始实验结果，对应报告：
**Structure-Aware Optimal-Transport Blue Noise Sampling via Anisotropic and Entropy Regularization**（基于各向异性与熵正则的结构感知最优传输蓝噪声采样）。

## 方法概览

以 BNOT（*Blue Noise through Optimal Transport*, SIGGRAPH Asia 2012）为基础，保持其精确容量约束的 W-step（权重子步）不变，在 X-step（位置子步）中加入三个正则项：

| 标签 | 含义 |
|---|---|
| WCS | 无容量权重的 Voronoi/Lloyd 点彩基线 |
| BNOT-Raster | 交替求解容量权重与质心传输更新的基线（自实现） |
| SAOT-A | BNOT-Raster + 各向异性结构排斥 |
| SAOT-E | BNOT-Raster + 边缘感知熵正则 |
| SAOT-Full | 两个新正则项都开启 |
| SAOT-FixedEdge | 消融：边缘权重改为常数（非梯度自适应） |
| SAOT-DR | BNOT-Raster + 变分去规则化（近邻距离熵） |
| SAOT-DR-Full | 全部项：容量权重 + 各向异性 + 边缘熵 + 去规则化 |
| SAOT-Manual | 对比项：各向异性场换成手工指定的恒定方向（45°，模拟 Li et al. 手工输入），其余与 SAOT-Full 相同 |

三个正则项的核心思想：

- **各向异性排斥（SAOT-A）**：由结构张量导出局部切向场与相干度，沿结构方向排斥更弱，使采样点自动对齐成"笔画"——对应 proposal 中的 L1（各向同性限制）。
- **边缘感知熵正则（SAOT-E）**：以 cell 内密度直方图的归一化熵衡量 cell 是否"骑在边缘上"，用 |∇ρ| 加权使其只在边缘附近起作用。
- **变分去规则化（SAOT-DR）**：以近邻距离分布的软直方图熵为正则项（最小化 −λ·H_d），惩罚类晶格构型、鼓励间距多样性。常密度下仍然有效，是 BNOT 启发式抖动（jitter + 注入缺陷）的变分替代——对应 proposal 中的 L2。设计文档见 `docs/de-regularization-design.md`。

**交互式展示**：打开 `demo/index.html` 即可在浏览器中拖动滑块切换各正则项权重（点集离线预计算，前端零计算），支持方向笔画渲染与 4× 放大镜。

## 实现说明

这是独立的研究性复现实现，**不是** BNOT 原版 C++/CGAL 代码。容量约束精确到光栅求积精度，而非连续数学意义上的严格精确。BNOT 原文的启发式去规则化流程与 Li et al. 的各向异性采样器未被复现。

关键数值细节（均通过 `src/validate_solver.py` 的有限差分校验，相对误差 ~1e-9）：

- **可微软熵**（`Config.soft_entropy=True`）：像素以温度化 softmax 隶属于 power cell，cell 熵成为采样位置的光滑函数；梯度含跨 cell 项。旧版（直方图在位置子步内冻结）行为通过 `soft_entropy=False` 保留。
- **去规则化梯度**：链式求导需用逐点核权重（每点对 bin 的 softmax 隶属度）而非直方图总量。

## 环境

Python 3.12，依赖 NumPy、SciPy、pandas、Matplotlib、scikit-image、Pillow（版本见 `requirements.txt`）。八个标准输入无需联网；可选的 BSDS500 子集见下节。

## BSDS500 子集（可选）

proposal 承诺的 BSDS500 图按需加载：`data/bsds/` 目录为空时所有实验照常运行八张标准图；放入 JPG 后 `make_images()` 会自动追加 `bsds_<id>` 输入，`run_experiments.py --images bsds_<id> ...` 即可增量重跑受影响部分并合并进现有 CSV。获取方式（官方档案约 70MB，仅研究用途）：

```bash
curl -o BSR_bsds500.tgz https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz
PYTHONPATH=src python src/select_bsds.py BSR_bsds500.tgz   # 按边缘强度×相干度自动挑 3 张清晰轮廓图
PYTHONPATH=src python src/run_experiments.py --mode main --soft --out-suffix _soft --workers 4 --images bsds_XXXX bsds_YYYY bsds_ZZZZ
```

## 复现全部实验

在本目录下运行：

```bash
# 旧版（冻结直方图）行为 + 完整实验
PYTHONPATH=src python src/run_experiments.py --mode all --workers 4
PYTHONPATH=src python src/run_sweep.py
PYTHONPATH=src python src/make_figures.py

# 软熵版（fixed_edge 成为真正独立的消融）+ 去规则化
PYTHONPATH=src python src/run_experiments.py --mode all --soft --out-suffix _soft --workers 4
PYTHONPATH=src python src/run_sweep.py --soft --out-suffix _soft
PYTHONPATH=src python src/make_figures.py --suffix _soft

# 收敛过程动画（GIF）
PYTHONPATH=src python src/make_animation.py --soft --lam-dereg 32

# 三联对比图（BNOT vs 本方法自动感知 vs 手工方向场），生成 figures/triple_comparison.png
PYTHONPATH=src python src/run_extra_variants.py --soft

# 数值校验
PYTHONPATH=src python src/validate_solver.py
```

主实验默认 8 张图 × 8 个方法 × seeds 0–2（192 组，120 点，16 轮外层迭代）；均匀谱实验 256 点、20 轮、5 methods × 5 seeds。小规模冒烟测试：

```bash
PYTHONPATH=src python src/run_experiments.py --mode main --workers 1 --seeds 1 --points 60 --outer 4
```

## 目录结构

- `src/saot.py`：求解器、结构场、能量项（含软熵与去规则化）、对齐与距离指标。
- `src/datasets.py`：合成图与标准测试图。
- `src/metrics.py`：重建与频谱测量。
- `src/run_experiments.py`：主实验与均匀密度实验驱动。
- `src/run_sweep.py`：λ_a / λ_e / λ_d 权重敏感性实验。
- `src/make_figures.py`：图表与配对统计表。
- `src/make_animation.py`：收敛过程动画（随机撒点 → W-step 均匀化 → X-step 结构对齐）。
- `src/run_extra_variants.py`：三联对比图专用变体（bnot / full / manual）。
- `src/select_bsds.py`：从 BSDS500 官方档案中按边缘强度与相干度挑选清晰轮廓图。
- `src/export_demo_data.py`：为交互式 demo 预计算点集（输出到 `demo/`）。
- `src/validate_solver.py`：梯度有限差分校验与确定性/质量守恒检查。
- `results/main_metrics*.csv`：主实验逐组指标。
- `results/uniform_metrics*.csv`：均匀密度谱实验指标。
- `results/points/`：原始点集、权重、容量、标签、结构场与收敛历史。
- `results/uniform/`：点集与周期图。
- `figures/`：全部图表与收敛动画 GIF。
- `demo/`：交互式滑块 demo（纯前端，`index.html` + 预计算 JSON）。
- `data/`：基准密度输入。
- `docs/de-regularization-design.md`：去规则化方案设计与候选方案（D1 已实现，D2/D3 备选）。

## 注意事项（解读结果时）

- 带 `_soft` 后缀的结果使用可微软熵，SAOT-FixedEdge 是真正独立的消融；不带后缀的原始结果为旧版（冻结直方图）行为，FixedEdge 会退化成 SAOT-A。
- 去规则化权重 λ_d=32 由均匀密度试点确定：近邻距离变异系数 cv_nn 相对 BNOT 提升约 23%，容量 RMS 保持在 0.6% 以内；λ=128 开始损伤容量约束。
- `results/` 中的提交结果与报告 docx 对应；如需与报告数值对照请勿覆盖原始结果，先复制项目目录。
