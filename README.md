# LightGCN-AdaPool

AdaPool-LightGCN 在 LightGCN++ 骨干之上叠加两个嵌套模块：

1. **多负样本 BPR（MN-BPR）**：每个正样本配 `K` 个均匀采样的负样本，
   保持内积几何，并对原始 ID embedding 施加 L2 正则。
2. **验证集引导的静态度条件池化（degree-conditional pooling）**：一个冻结
   （无 BPR 梯度）、均保（mean-preserving）的节点自适应池化头
   `alpha_v ∈ Δ^K`，在验证集上通过坐标上升（coordinate ascent）选择。

## Architecture

BasicModel ├──
PureMF ├──
LightGCN #
LightGCN++ backbone
└── AdaPoolLightGCN : MN-BPR + degree-conditional pooling

### LightGCN++ 骨干

`LightGCN` 在 $D^-α A D^-β$ 上做行归一化传播，并按如下方式池化各层：
$E_out = γ · E(0) + (1 − γ) · (1/K) · Σ_{k=1..K} E(k)$

### AdaPoolLightGCN（model.py）

注册的缓冲区：

- `a_base` / `log_a_base` — 基线池化权重 $[γ, (1−γ)/K, …]$。
- `s_v` — 训练图的标准化对数度（固定、stop-grad）。
- $item_{mask}$ / $user_{mask}$ — 节点类型掩码。

## 关键方法

| 方法                                             | 作用                                                                                 |
| ------------------------------------------------ | ------------------------------------------------------------------------------------ |
| `__init__`                                     | 构建缓冲区，读取 $calib_* / ccl_*$ 配置                                            |
| `set_calibration(gamma, eta, lam, side_delta)` | 设置并启用静态池化头                                                                 |
| `disable_calibration()`                        | 关闭池化 → 回退到 LightGCN++ 基线                                                   |
| `calib_alpha()`                                | 计算均保的 `(N, K+1)` 节点自适应权重                                               |
| `_propagate_layers(E0)`                        | 生成 $(N, K+1, d)$ 逐层 embedding 栈（等价于 `LightGCN.computer`）               |
| `computer()`                                   | 校准时用 $einsum(nl,nld->nd, alpha, layers)$ 池化，否则回退 `super().computer()` |
| `_ccl_train_keys()` / `_ccl_negatives()`     | MN-BPR 负采样（剔除已存在的训练正样本边）                                            |
| `bpr_loss()`                                   | $ccl_w >= 0$ 走 MN-BPR，否则走单负样本 BPR                                         |
| `_diag_once()` / `set_epoch()`               | 每 50 个 epoch 打印按度分桶的池化权重与范数诊断                                      |
| `selftest()`                                   | 自检：嵌套一致性、均保性、池化头表达能力                                             |

### 池化头参数化（calib_alpha）

- `gamma`（γ）— 第 0 层（ego）的基线权重：$a0 = γ · r$。
- `eta`（η）— 度条件缩放 $r = exp(clamp(η·s))$，归一化到均值 1。
- `lam`（λ）— 度条件逐层倾斜：对 `K` 层做 $softmax(λ · s · t)$。
- `side_delta` — 用户/物品的 γ 偏移（均保，两类节点使用不同 γ）。
- 均保约束 — 迭代重中心化，保证 $mean(a0)=γ$、$mean(ak)=(1−γ)/K$，池化总质量恒为 1。

## 验证集引导校准（cap_calib.py）

| 函数                                 | 作用                                              |
| ------------------------------------ | ------------------------------------------------- |
| `alpha_of(model, gamma, eta, …)`  | `calib_alpha` 的 no-grad 镜像                   |
| `layer_stack(model)`               | 缓存 `(N, K+1, d)` 层栈                         |
| `pooled_embeddings(layers, alpha)` | `einsum` 池化                                   |
| `rank_metrics(...)`                | 在用户子集上计算 recall@k / ndcg@k                |
| `coordinate_search(...)`           | 在 `(gamma, eta, lam, side_delta)` 上做坐标上升 |
| `default_grids(...)`               | 解析网格字符串                                    |

## 训练流程（main.py）

1. `GraphCheck` — 校验 `nnz == 2 × trainDataSize`。
2. `selftest` — 启动时运行嵌套自检。
3. 校准（`cap_on=1`）— 自 `cap_start` 起每 `cap_every` 个 epoch 运行
   `coordinate_search`；当增益 ≥ `cap_tol` 且 ndcg@20 不劣化超过
   `cap_ndcg_slack` 时应用新池化头。
4. 每 5 个 epoch 做 validation + test，记录 `BEST-TEST ndcg20`（历史最佳 test ndcg@20）。
5. 早停 — 以验证集 ndcg@20 为指标，`patience` 轮无提升即停止。

## How to Run

```bash
# LightGCN++ 基线
python main.py --dataset=gowalla --model=lgn --layer 3

# AdaPool-LightGCN
python main.py --dataset=gowalla --model=adapool --layer 3 --alpha 0.6 --beta -0.1 --gamma 0.2
```

默认超参在 `parse.py`。推荐的骨干取值：`alpha=0.6`、`beta=-0.1`、`gamma=0.2`。

## 关键超参数

| 分组   | 参数                              | 默认        | 含义                             |
| ------ | --------------------------------- | ----------- | -------------------------------- |
| 骨干   | `--alpha` / `--beta`          | 0.6 / -0.1  | 邻接矩阵 `D^-α A D^-β`       |
| 骨干   | `--gamma`                       | 0.2         | ++ 池化中 ego 层权重             |
| 骨干   | `--layer`                       | 3           | 传播层数 `K`                   |
| 骨干   | `--recdim`                      | 64          | embedding 维度                   |
| 骨干   | `--ada_norm_each_layer`         | 1           | 是否逐层行归一化                 |
| MN-BPR | `--ccl_w`                       | 1.0         | `<0` 关闭 MN-BPR（退化为 BPR） |
| MN-BPR | `--ccl_neg`                     | 4           | 每个正样本的负样本数 `K`       |
| 池化   | `--cap_on`                      | 1           | 启用验证集引导池化               |
| 池化   | `--cap_start` / `--cap_every` | 300 / 100   | 校准调度                         |
| 池化   | `--cap_metric`                  | recall      | `recall` / `ndcg` / `sum`  |
| 池化   | `--cap_tol`                     | 1e-3        | 应用新池化头所需的最小增益       |
| 池化   | `--cap_grid_gamma`              | 0.05..0.40  | γ 搜索网格                      |
| 池化   | `--cap_grid_eta`                | -0.60..0.60 | η 搜索网格                      |
| 池化   | `--cap_grid_lam`                | 0.0         | λ 搜索网格（0 = v6）            |
| 池化   | `--cap_grid_side`               | 0.0         | side_delta 搜索网格              |

## Acknowledgement

基于 [LightGCN PyTorch 实现](https://github.com/gusye1234/LightGCN-PyTorch) 与 LightGCN++ 骨干。
