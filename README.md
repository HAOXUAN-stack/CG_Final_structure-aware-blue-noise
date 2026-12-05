# 结构感知最优传输蓝噪声采样（Structure-Aware OT Blue Noise）

CS460 最终项目可复现代码仓库，对应报告 **Structure-Aware Optimal-Transport Blue Noise Sampling via Anisotropic and Entropy Regularization**。
仓库包含三块内容：**算法实现与实验**（`src/` + `results/` + `figures/`）、**交互式 Demo**（`demo/index.html`）、**展示物料**（收敛动画 GIF、三联对比图、放大镜细节图）。

---

# 第一部分：算法优化点解读

本项目在 **BNOT（Blue Noise through Optimal Transport, SIGGRAPH Asia 2012）** 的基础上做改进，针对原论文承认的两大固有缺陷 **L1（各向同性局限）**、**L2（规则性只能靠外部启发式打破）**，在**保持严格硬容量约束不变**的前提下做能量与优化框架升级。优化分为：**能量模型、正则项设计、优化求解框架、输出原语与评价指标**四方面，另有一个可选工程加速扩展。

## 1. 解决各向同性局限（L1）：结构驱动的各向异性正则项 R_aniso

**原有缺陷**：BNOT 能量内置各向同性假设，点只做均匀各向同性分布；做点画（stippling）时会丢失图像边缘、纹理的方向信息，采样点无法顺着图像局部结构排布。

**优化做法**：
- 用**结构张量** J = G_σ ∗ (∇ρ∇ρᵀ) 从密度场计算每个位置的局部主方向 θ 与相干度 c，给每个采样点绑定朝向 φ_i；
- 总能量中增加各向异性正则 R_aniso：**沿图像结构方向斥力更弱、垂直方向斥力更强**，采样点自动沿边缘/纹理排成笔画状；
- 与 Li et al. 2010 的区别：旧方法各向异性由**用户外部给定**且基于抛点/松弛；本方法嵌入**容量约束最优传输变分框架内部**，方向场由图像**自动**生成（代码中的 `manual` 方法即"手工给定恒定 45° 方向场"的对照版本，用于三联对比图凸显这一差异）。

**实现位置**：`src/saot.py` 的 `compute_structure`（结构张量 + 双角度复数表示稳健插值）与 `PairAnisotropy`（各向异性对排斥，配对权重 = 相干度乘积，无结构区域自动关闭）。

## 2. 替换启发式抖动：基于直方图熵的可微边缘正则 R_edge（L2）

**原有缺陷**：BNOT 为打破过度规则的网格模式，只能在变分框架**外部**做启发式抖动、人为注入 1% 缺陷点——不是能量公式内的可微优化项；原论文把"统一到完整变分定义"列为未来工作。

**优化做法**：
- 提出**归一化信息熵**边缘正则 R_edge = Σ_i s_i²·|∇ρ(x_i)|·H_i，完全放进总能量泛函，可微；
- H_i 为第 i 个 Power 单元内部密度直方图的归一化熵，衡量单元的"混合程度"：跨锐利边缘的单元直方图偏离单峰、熵值高；乘以梯度幅值 |∇ρ| 使正则**只在边缘附近生效**；
- 最小化该项使边缘附近的单元趋向单一密度区间（"纯化"），点列随之沿边缘两侧排布，等价于在边缘区域打破规则网格模式，实现变分意义下的去规则化。

> **理论口径注意（写报告/答辩时统一）**：proposal 初稿写"跨边缘单元直方图双峰 → 熵值高"，但按 Shannon 熵定义，双峰（集中）分布的归一化熵是**低**的。代码实现的是"最小化加权熵 → 边缘单元纯化"，公式与文字表述需按本节口径统一，避免答辩时被质疑符号方向。

**实现位置**：`SoftCellEntropy`（可微版本，像素以温度化 softmax 隶属于 Power Cell，熵对采样位置光滑可导，梯度含跨单元项）与 `cell_entropy`（旧版冻结直方图，`soft_entropy=False` 保留）。

## 总扩充能量

$$\mathcal{E}(X,W)=\mathcal{E}_{OT}(X,W)+\lambda_a\,\mathcal{R}_{aniso}(X,\Phi)+\lambda_e\,\mathcal{R}_{edge}(X)\;[+\;\lambda_d\,\mathcal{R}_{dr}(X)]$$

E_OT 保留 BNOT 原始最优传输能量，**严格保留每个单元的硬容量约束**，Power 图最优定理（Aurenhammer）仍然成立。第三项 R_dr 是本项目在 proposal 之上的**新增实现**，见下节。

## 2b. 超出 proposal 的加强：变分去规则化 SAOT-DR（L2 的完整答案）

R_edge 依赖 |∇ρ| 加权，常密度下为零——无法处理 BNOT 均匀采样时仍出现的伪规则晶格（这正是 L2 的核心场景）。因此我们实现了 proposal 降级预案之外的**完整方案**：

- **R_dr = −λ_d · H_d**：H_d 是近邻距离 d_i 分布的软高斯直方图熵。类晶格构型的 d_i 集中在单一值（H_d 低）被惩罚，无序蓝噪声态间距分布宽（H_d 高）被鼓励；
- **常密度下仍然有效、完全可微**，梯度（含逐点核权重与归一化交叉项）通过有限差分校验，相对误差 ~1.6e-9；
- 效果（λ_d = 32，均匀密度试点 + 11 图主实验）：近邻距离变异系数 cv_nn 相对 BNOT **+30%~35%**、H_d 0.452→0.484；谱各向异性略降（0.970→0.958）、低频功率基本持平（0.0013→0.0014，未退化），容量 RMS 保持 <0.7%；
- 方法标签 `dr` / `dr_full`；权重敏感性由 `run_sweep.py` 的 `dereg` 扫描验证。设计文档：`docs/de-regularization-design.md`（D1 已实现，D2 谱峰惩罚 / D3 ψ₆ 序参量为备选）。

## 3. 块坐标交替优化框架（求解器层面）

不改动原始 BNOT 的容量约束，交替迭代保证硬约束不被软化：

1. **W 步（权重步）**：位置 X 固定，L-BFGS-B 求解 Power 图权重（原论文为牛顿法），严格执行单元容量约束，Aurenhammer 定理依然有效；
2. **X 步（位置步）**：权重固定，对扩充总能量做 Armijo 线搜索梯度下降更新坐标 x_i；方向变量直接取自结构张量，不额外优化；
3. **核心设计：只正则化采样点位置，不碰容量约束**——不会像软约束方案那样破坏最优传输理论基础，原始求解器数学上可复用，新增正则能量被完整优化。

## 4. 输出原语与评价指标

- **带朝向的采样基元**：笔画式点画，笔画长度由相干度控制——各向同性采样做不到；
- **新指标**：相干度加权的结构对齐角度误差（`structure_alignment`），定量衡量采样方向与图像结构的对齐程度；传统蓝噪声指标（径向功率谱、最小距离）无法评估方向对齐质量。

## 5. 可选工程加速扩展（L3，非算法创新）

把 W 步替换成 cKDTree 局部松弛，移除 CGAL / SuiteSparse 依赖。**当前状态：未实现**（时间不足，按降级预案舍弃，不影响创新性主张）。

## 降级预案（风险控制）

- 自适应梯度因子 |∇ρ| 可退化为固定常数 μ₀ → 已实现为消融方法 `fixed_edge`（软熵版下它是真正独立的消融）；
- C++ 依赖链失败 → 复用自实现光栅求解器 + 公开点集对比 → 已按此路线执行全程（未依赖 CGAL）。

---

# 第二部分：实现进展（随推送持续更新）

*最后更新：2026-12-05，全部后台批次完成（主实验 264 组 + 均匀谱 25 组 + sweep 135 组）。*

| 优化点 | 状态 | 数值证据 |
|---|---|---|
| ① R_aniso 结构驱动各向异性 | ✅ 完成 | 11 图配对：对齐误差 40.93° → 40.61°（−0.78%，t 检验 p=0.0063，Wilcoxon p=0.0137，**统计显著**）；定性笔画沿结构排布 |
| ②a R_edge 可微化（软熵） | ✅ 完成 | 梯度 FD 校验 rel err ~2.5e-9；fixed_edge 成为真消融（旧版恒等于 SAOT-A，新版独立） |
| ②b 变分去规则化 SAOT-DR | ✅ 完成 | 均匀密度 cv_nn 0.062→0.084（+35%）、H_d 0.452→0.484；11 图 cv_nn 0.176→0.228（+30%）；容量无伤 |
| ③ 交替优化 + 硬容量约束 | ✅ 完成 | 11 图全方法容量 RMS 1.41–1.44%（WCS 对照 19–26%）；λ_d=128 以上才开始损伤容量 |
| ④ 笔画原语 + 相干度加权角误差 | ✅ 完成 | demo 笔画渲染 + `alignment_by_image.png` |
| ⑤ L3（cKDTree 松弛） | ❌ 按预案舍弃 | — |
| BSDS500 子集 | ✅ 完成 | 372047（强轮廓）/ 8143（高边缘强度）/ 178054（纹理），三图已并入主实验（264 组 / 11 图） |
| 软熵版全量实验 | ✅ 完成 | 264 组主实验（8 方法 × 11 图 × 3 seeds）+ `paired_full_vs_bnot.csv` / `paired_drfull_vs_bnot.csv`（11 图配对） |
| 均匀谱 + λ 敏感性 sweep | ✅ 完成 | 均匀谱 25 组（5 方法 × 5 seeds）、sweep 135 组（λ_a/λ_e/λ_d 各 45 组） |
| 展示物料 | ✅ 完成 | 收敛动画 GIF × 3、三联对比图 `triple_comparison.png`、demo 数据 JSON × 3、15 张统计图表 |

> **报告必须诚实讨论的 trade-off**（11 图配对，均已写入 `results/paired_*.csv`）：SAOT-Full 相对 BNOT 归一化最小距离 −7.0%（p=0.029）、传输代价 +3.7%（p=0.048）；SAOT-DR-Full 最小距离 −15.8%（p<0.001）。去规则化提升间距多样性（cv_nn +30%）的代价是最小间距变小，需在报告中解释为"以最小间距换去晶格化"，不能只报好消息。

**版本里程碑**：`dc07cea` 可微软熵 → `edde85b` 变分去规则化 → `ad47803` demo/动画/中文 README → `09d24c1` 手工方向基线 → `c6f3cfe` BSDS500 → `9fc55c0` 三部分结构 README → 数据/图表最终提交。

---

# 第三部分：Demo 展示

**打开方式**：直接用浏览器打开 `demo/index.html`（数据在同目录 `data_*.json`，前端零计算、纯渲染）。

| 功能 | 说明 |
|---|---|
| 方法预设 | BNOT-Raster（各向同性基线）/ SAOT-Full (ours) / 手动调节正则项 |
| λ_a / λ_e / λ_d 滑块 | 自动吸附到离线预计算的权重组合（全部求解在 Python 端完成） |
| 点 / 笔画渲染 | 笔画长度由相干度控制，直观展示"点自己长出方向感" |
| 4× 放大镜 | 点击主图设定中心，拖动平移——观察 BNOT 边缘处点团散开 vs 本方法沿轮廓成笔顺 |

**课堂演示脚本（约 5 分钟，按说服逻辑排列）**：

1. **动画开场**：`figures/convergence_*.gif`——随机撒点 → W 步均匀化 → X 步长出方向感（block-coordinate 的动态可视化）；
2. **三联对比图立 novelty**：`figures/triple_comparison.png`——BNOT（各向同性）/ 本方法（自动感知）/ 手工 45° 方向场；
3. **放大镜证细节**：demo 放大镜或 `figures/edge_power_cells.png`；
4. **频谱图堵质疑**：`figures/uniform_spectra.png`——加正则后蓝噪声特性不退化；
5. **角误差图收尾**：`figures/alignment_by_image.png` + 消融面板 `ablation_summary.png`。

---

# 第四部分：复现实验

```bash
# 软熵版全量实验（当前主结果）+ 图表
PYTHONPATH=src python src/run_experiments.py --mode all --soft --out-suffix _soft --workers 4
PYTHONPATH=src python src/run_sweep.py --soft --out-suffix _soft
PYTHONPATH=src python src/make_figures.py --suffix _soft

# 三联对比图数据（bnot / full / manual）
PYTHONPATH=src python src/run_extra_variants.py --soft

# 收敛过程动画（GIF）
PYTHONPATH=src python src/make_animation.py --soft --lam-dereg 32

# 交互式 demo 点集（输出到 demo/）
PYTHONPATH=src python src/export_demo_data.py --soft

# 数值校验（三项梯度 FD 检验 + 确定性 + 质量守恒）
PYTHONPATH=src python src/validate_solver.py

# 旧版（冻结直方图）行为复现：去掉 --soft / --out-suffix 即可
# BSDS500 子集增量重跑：
PYTHONPATH=src python src/run_experiments.py --mode main --soft --out-suffix _soft --images bsds_372047 bsds_8143 bsds_178054
```

当前主实验为 11 图（8 张标准图 + 3 张 BSDS500）× 8 方法 × seeds 0–2 = 264 组（120 点，16 轮外层迭代）；放入新的 `data/bsds/*.jpg` 后自动扩展输入集。小规模冒烟测试加 `--points 60 --outer 4 --seeds 1`。

---

# 第五部分：目录结构

- `src/saot.py`：求解器、结构场、三组正则项（R_aniso / R_edge / R_dr）、指标
- `src/datasets.py`：8 张标准图 + 可选 BSDS500 子集；`src/select_bsds.py` 从官方档案选图
- `src/run_experiments.py`：主实验与均匀谱实验（支持 `--soft --out-suffix --images`）
- `src/run_sweep.py`：λ_a / λ_e / λ_d 敏感性扫描
- `src/run_extra_variants.py`：三联对比图变体（bnot / full / manual）
- `src/make_figures.py`：全部图表 + 配对统计表
- `src/make_animation.py`：收敛动画 GIF（每轮外层迭代一帧）
- `src/export_demo_data.py`：demo 预计算点集
- `src/validate_solver.py`：数值校验
- `docs/de-regularization-design.md`：去规则化设计文档（D1 已实现）
- `demo/`：交互式滑块 demo（英文界面）
- `results/`：逐组指标 CSV、原始点集、收敛历史；`figures/`：图表与动画

## 结果解读注意事项

- 带 `_soft` 后缀的结果使用可微软熵；不带后缀为旧版行为（fixed_edge 会退化成 SAOT-A，仅作历史对照）；
- λ_d = 32 由均匀密度试点确定：cv_nn +23% 且容量 RMS <0.6%，λ=128 起损伤容量；
- proposal 原文"双峰直方图 → 高熵"的表述与 Shannon 熵定义不符，报告统一按第一部分第 2 节口径书写。
