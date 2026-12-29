# AdaPool-LightGCN：度条件门控的节点自适应层间池化方法（完善版设计）

> 面向 LightGCN / LightGCN++ 类线性图协同过滤 backbone。核心改动只有两处：**把第 0 层嵌入做度感知的可学习范数对齐**，**把全局 / 逐层常数池化权重替换为轻量超网络生成的节点级权重**；传播规则本身不变。联合 BPR 训练，并以权重平滑、度去相关两项正则约束门控的自由度。

---

## 0. 相对现有草案的完善点（速览）

| 维度 | 现有草案（PPT / `method.tex`） | 完善后 |
|---|---|---|
| 范数对齐 | 仅定性描述「对齐到 $e^{(1)}$ 量级」 | 给出 $r_v=\bar r e^{\eta s_v}$ 的闭式参数化、$\eta_0=(1-\alpha_L)\sigma_s$ 的理论初始化、$\bar r$ 的 stop-grad/EMA 锚定与残差退火 |
| 门控输入 | $\log(1+d_v)$（+ 层号、范数比的设想） | 6–7 维结构特征向量（度、侧别、邻居度均值、度同配差、二跳可达、跨层范数比），全部由训练图统计并 stop-grad |
| 门控输出 | 2 层 MLP + Softmax | 集合式生成器 + 层式打分器两种参数化；均匀锚定 $\pi$、温度 $\tau$、谱归一化、输入 dropout 抑制高度节点过拟合 |
| 池化 | $e_v=\sum_k\alpha_{v,k}e_v^{(k)}$ | 明确矩阵形式 $E=\sum_k\operatorname{diag}(\alpha_{\cdot,k})\tilde A^k\tilde E^{(0)}$，给出「节点自适应谱滤波 / 个性化 PPR」解释与可恢复性（嵌套 LightGCN、LightGCN++） |
| 正则 | 提及「权重平滑、度去相关」 | 层轴二阶差分 + 图轴邻域一致性；带容忍带的 hinge 度去相关（并证明单纯形约束下 $\sum_k\operatorname{Cov}(\alpha_{\cdot,k},s)=0$ 的含义）、熵下界 |
| 训练 | 与 BPR 联合训练 | warm-up / 退火 / stop-grad 协议、伪代码、超参表、复杂度与失败模式清单 |
| 验证 | 总体 + 最低度桶 + Gini | 准确率 / 冷启动 / 流行度偏差 / 门控诊断四类指标的完整协议、消融矩阵、显著性检验与 go/no-go 判据 |

---

## 1. 文献依据与问题界定

### 1.1 可复用的实证与理论结论

| 来源 | 与本法直接相关的结论 | 本法如何利用 / 补足 |
|---|---|---|
| **LightGCN**（SIGIR'20） | LGC 只做对称归一化邻域和：$E^{(k+1)}=\tilde A E^{(k)}$；池化 $\alpha_k=1/(K+1)$；作者在结论中明确把「为不同用户个性化 $\alpha_k$ 以实现 adaptive-order smoothing」列为 future work；§3.3 记录「在训练集上学习全局 $\alpha_k$ 无提升，验证集调 $\alpha$ 仅 <1% 提升」，归因于信号不足 | 本法正是该 future work 的实现；用**跨节点摊薄（amortized）的超网络**而非每节点自由参数，解决「信号不足 / 不可泛化」问题。§3.2 的 SGCN 自环等价、APPNP teleport 等价是本文理论分析的出发点 |
| **Revisiting LightGCN / LightGCN++**（RecSys'24） | ① $\|\sum_{u\in N_i}d_u^{-\alpha}e_u^{(k)}\|\propto d_i$，故 $\|e_i^{(k)}\|\propto d_i^{1-\alpha}$（$k\ge1$），而 $k=0$ 无此性质 → **跨层范数缩放不一致**；② LightGCN 的有效邻居权重 $\|e_u^{(k)}\|/\sqrt{d_u}$ 在 $k\ge1$ 近均匀（因 $\|e_u^{(k)}\|\propto\sqrt{d_u}$ 抵消显式项）→ **不灵活性**，++ 显式改为 $1/d_u^{\beta}$；③ 等权池化把 $k=0$ 与 $k\ge1$ 固定为 $1:K$ → **次优**。补救为三个**全局标量** $\alpha$（左归一化指数）、$\beta$（右邻居权重指数）、$\gamma$（$k=0$ 池化比），均在验证集网格搜索 | $\gamma$ 本质就是 $\alpha_{v,0}$ 的一个**全局特例**；本法把它扩展为 $\alpha_v\in\Delta^K$ 的节点级函数，并端到端学习；范数对齐的指数初始化直接由 $1-\alpha_L$ 推出。$\alpha,\beta$ 可作为可插拔 backbone 选项保留 |
| **Dual-LightGCN**（Comput. Commun. 2023） | 指出 LightGCN 判别力不足 / 冷启动与稀疏问题；用「喜欢—不喜欢」双子图 + Top-k 集合差提升判别性，但 $\alpha_k=1/(1+K)$ 仍固定，两分支独立训练牺牲 Recall | 说明「层组合是默认选择」这一缺口在多分支扩展中同样未被处理；本法作为可插拔模块可叠加到任一分支 |
| **Embedding Enhancement**（Electronics 2024, 13:2282） | 逐层对称归一化造成嵌入衰减；加权求和使**短跳信息重叠主导**，损害准确性与多样性；改用「嵌入增强 + 非组合（只用最后一层）」 | 支持「层贡献应按节点条件化」的判断；本法不放弃层组合（保留 SGCN 自环 / APPNP 抗过平滑的等价优势），而用 $\alpha_v$ 抑制短跳主导、给低度节点更高阶权重 |
| **Verbalizing LightGCN**（SIGIR'26） | 把数值嵌入替换为文本画像、用 CoT 提示模拟消息传递；指出 LLM 侧存在流行度偏差，传统 CF 嵌入不可解释 | 与本法正交：本法只用结构统计量、不依赖属性/语义，可作为任何数值 backbone 的即插即用层；其「画像演化」思路提示门控输入应 stop-grad，避免梯度污染结构统计 |

### 1.2 三个结构性缺口与研究假设

- **G1（尺度不一致）**：$k=0$ 与 $k\ge1$ 的范数—度关系不一致，等权池化使 $\alpha_{v,0}$ 同时承担「尺度补偿」与「阶数偏好」两种角色，二者不可辨识。
- **G2（池化不灵活）**：LightGCN 固定 $1/(K+1)$；LightGCN++ 只把 $k=0$ 与 $k\ge1$ 的比例调成一个**全数据集共享**的 $\gamma$，$k\ge1$ 内部仍等权，且 $\gamma$ 由验证集网格搜索而非训练目标决定。
- **G3（结构—流行度耦合）**：度既决定信息量（低度节点更需要高阶邻域），又决定曝光（高度物品更容易被推荐）；任何以度为输入的门控若不约束，容易退化为流行度放大器。

对应假设：

- **H1**：使 $\|\tilde e_v^{(0)}\|$ 与 $\|e_v^{(k\ge1)}\|$ 的度指数一致后，池化权重的自由度可被释放，且 $\alpha_{v,0}$ 不再被尺度补偿占用。
- **H2**：最优层权重随节点局部结构系统变化——低度节点需要更大的 $\alpha_{v,k\ge2}$（高阶协同信号），高度节点需要更大的 $\alpha_{v,0},\alpha_{v,1}$（避免过平滑与流行度放大）。
- **H3**：在门控上施加「层/图平滑 + 有容忍带的度去相关」后，可在提升最低度桶 NDCG 的同时不恶化 Gini / 覆盖率。

### 1.3 符号与问题定义

用户—物品交互二部图 $\mathcal G=(\mathcal V,\mathcal E)$，$\mathcal V=\mathcal U\cup\mathcal I$，$N=|\mathcal V|$；邻接矩阵 $A=\begin{pmatrix}0&R\\R^\top&0\end{pmatrix}$，度矩阵 $D$，$\tilde A=D^{-1/2}AD^{-1/2}$。节点度 $d_v=|\mathcal N_v|$，对数度 $\ell_v=\log(1+d_v)$，标准化 $s_v=(\ell_v-\mu_s)/\sigma_s$（$\mu_s,\sigma_s$ 只在**训练图**上统计一次并固定）。$E^{(0)}\in\mathbb R^{N\times d}$ 为唯一的大规模可训练参数，$K$ 为传播层数，$\alpha_L$ 表示左归一化指数（LightGCN 取 $1/2$，LightGCN++ 可调），$\alpha_v\in\Delta^{K}$ 为节点级层权重。预测 $\hat y_{ui}=e_u^\top e_i$。

---

## 2. 方法

### 2.1 M1：度感知可学习范数对齐（Degree-Aware Norm Alignment, DANA）

**动机（可推导，不是启发式）**：Lee 等（RecSys'24, Eq.(5)(6)）给出 $\|e_v^{(k)}\|\propto_\sim d_v^{1-\alpha_L}$（$k\ge1$），而 $\|e_v^{(0)}\|$ 由 Xavier 初始化决定、与度无关。若直接加权求和，$\alpha_{v,0}$ 必然被优化器用来补偿系统性尺度差，无法表达「节点偏好哪一阶」。

**参数化**：

$$
\hat e_v^{(0)}=\frac{e_v^{(0)}}{\|e_v^{(0)}\|_2+\epsilon},\qquad
r_v=\operatorname{clip}\!\big(\bar r\,e^{\eta s_v},\,r_{\min},r_{\max}\big),\qquad
\boxed{\ \tilde e_v^{(0)}=r_v\,\hat e_v^{(0)}\ }
$$

- $\eta$ 为**可学习标量**（也可换成 1 隐层小 MLP，列为消融）；$\bar r=\operatorname{EMA}_t\big(\operatorname{median}_v\|e_v^{(1)}\|_2\big)$ 用 stop-gradient 与指数滑动平均锚定，避免「对齐→传播→再对齐」的正反馈尺度爆炸。
- 由 $s_v=(\ell_v-\mu_s)/\sigma_s$ 得 $r_v\propto(1+d_v)^{\eta/\sigma_s}$。因此令
  $$\eta_0=(1-\alpha_L)\,\sigma_s$$
  即可使 $\|\tilde e_v^{(0)}\|$ 与 $\|e_v^{(k\ge1)}\|$ 的**度指数一致**；LightGCN 下 $\alpha_L=1/2$，$\eta_0=\sigma_s/2$。这个初始化把「理论预期」写成起点，$\eta$ 再由 BPR 微调。
- **残差退火**：$\tilde e_v^{(0)}=(1-\lambda)e_v^{(0)}+\lambda r_v\hat e_v^{(0)}$，$\lambda:0\to1$ 在前 $T_w$ 轮线性增长。$\lambda<1$ 时原始 $E^{(0)}$ 的 L2 正则仍有效；$\lambda=1$ 时应把 L2 施加在 $\tilde E^{(0)}$ 上（因为方向归一化后 $\|E^{(0)}\|$ 近似常数，L2 退化）。
- **BPR 的尺度不自由**：$\hat y_{ui}$ 随 $r_u r_i$ 缩放，sigmoid 并非尺度不变，因此 $\bar r$ 必须锚定（detach + EMA）而非自由参数，$r_v$ 需 clip。

**作用边界**：DANA 只处理**度引起的尺度**，不改动传播规则，也不直接决定层权重；这为「度去相关正则」提供了合法性——度信息已由对齐模块显式承担，门控可以（也应）更多依赖局部结构而非度的单调函数。

### 2.2 M2：轻量图卷积（主干保持不变）

$$
\tilde E^{(0)}=\operatorname{DANA}(E^{(0)}),\qquad E^{(k+1)}=\tilde A\,E^{(k)},\ k=0,\dots,K-1,
\qquad \{\tilde e_v^{(0)},e_v^{(1)},\dots,e_v^{(K)}\}.
$$

保留 LightGCN 的三条性质：无特征变换、无非线性激活、无自连接（层组合隐含自连接效应）。**可插拔变体 AdaPool-LightGCN++**：把传播换成

$$
e_v^{(k+1)}=\frac{1}{d_v^{\alpha_L}}\sum_{j\in\mathcal N_v}\frac{1}{d_j^{\beta}}\frac{e_j^{(k)}}{\|e_j^{(k)}\|_2},
$$

此时 $\eta_0=(1-\alpha_L)\sigma_s$ 的对齐关系仍成立，$\alpha_L,\beta$ 可沿用验证集取值或联合学习；该变体用于验证「本法的收益与 ++ 的聚合改进正交、可叠加」。

### 2.3 M3：度条件门控超网络（Degree-Conditional Gating Hypernetwork, DCGH）

**节点级条件特征** $x_v\in\mathbb R^{p}$（$p\approx7$），全部由训练图统计、标准化、并 **stop-gradient**：

| 记号 | 定义 | 语义 |
|---|---|---|
| $s_v$ | $(\log(1+d_v)-\mu_s)/\sigma_s$ | 节点活跃度 / 流行度（对数尺度） |
| $\delta_v$ | 用户 / 物品侧别指示 | 允许单一超网络服务两侧，也可分侧 |
| $\bar s_{\mathcal N(v)}$ | $\frac{1}{d_v}\sum_{j\in\mathcal N_v}s_j$ | 邻域度水平（协同信号的「热度」） |
| $\Delta s_v$ | $s_v-\bar s_{\mathcal N(v)}$ | 度同配 / 局部异质性 |
| $c_v$ | $\log(1+\lvert\bigcup_{j\in\mathcal N_v}\mathcal N_j\setminus\{v\}\rvert)$，标准化 | 二跳可达规模，过平滑风险代理 |
| $\rho_v$ | $\log\frac{\|e_v^{(1)}\|_2+\epsilon}{\|\tilde e_v^{(0)}\|_2+\epsilon}$（stop-grad） | 跨层范数比，对应草案「范数比」输入 |
| $s_v^2$ | 可选 | 给浅层网络提供非线性 |

> 冷启动（$d_v\le1$）时邻居统计退化为缺省值并附加缺失标志位；由于门控是**跨节点共享的函数**，新节点仍能得到非均匀的 $\alpha_v$，这是相对「每节点自由权重」的本质优势。

**参数化 A（集合式生成器，推荐，与现有草案一致）**：

$$
h_v=\operatorname{GELU}(W_1x_v+b_1)\in\mathbb R^{m},\quad
z_v=W_2h_v+b_2\in\mathbb R^{K+1},
$$
$$
\boxed{\ \alpha_v=(1-\pi)\operatorname{Softmax}(z_v/\tau)+\pi\,u,\quad u=\tfrac{1}{K+1}\mathbf 1,\ \alpha_v\in\Delta^{K}\ }
$$

- $m\in\{8,16,32\}$，参数量 $O\big(m(p+K+1)\big)$；$\pi$ 为均匀锚定（初值 0.1，可学习或退火），$\tau$ 由 1.0 退火至 0.5；$W_1,W_2$ 施加**谱归一化**，$x_v$ 施加 $p_{\text{drop}}=0.1$ 的输入 dropout。
- 锚定项保证 LightGCN 始终在假设空间内（$\pi=1$ 即退化为等权），是训练稳定与公平对比的锚。

**参数化 B（层式打分器，扩展）**：$\alpha_{v,k}=\operatorname{softmax}_k\big(\operatorname{MLP}([x_v;p_k;k/K])\big)$，$p_k$ 为可学习层号嵌入，参数跨层共享，天然支持任意 $K$、便于在层轴上施加平滑先验；作为架构消融报告。

**抗过拟合设计（针对「节点级门控可能过拟合高度数节点」）**：① 摊薄共享而非每节点自由 $\alpha$；② 谱归一化给出 Lipschitz 界 $\|\alpha_v-\alpha_w\|_2\le L\|x_v-x_w\|_2$；③ 均匀锚定 $\pi$ + 熵下界；④ 输入 dropout 与门控 weight decay；⑤ 门控 warm-up（见 §4）。

### 2.4 M4：节点自适应层间池化与预测

$$
e_v=\sum_{k=0}^{K}\alpha_{v,k}\,\tilde e_v^{(k)},\qquad
\tilde e_v^{(k)}=\begin{cases}\tilde e_v^{(0)},&k=0\\ e_v^{(k)},&k\ge1\end{cases},\qquad \hat y_{ui}=e_u^{\top}e_i .
$$

矩阵形式（实现友好）：

$$
E=\sum_{k=0}^{K}\operatorname{diag}(\alpha_{\cdot,k})\,\tilde A^{k}\tilde E^{(0)}
 =\sum_{k=0}^{K}\big(\alpha_{\cdot,k}\mathbf 1^{\top}\big)\odot\big(\tilde A^{k}\tilde E^{(0)}\big).
$$

即先按标准 LightGCN 全图传播得到 $K+1$ 组嵌入，再做逐节点、逐层的广播加权（一次 `einsum`/广播乘加即可），**不改变稀疏矩阵乘法路径**。

### 2.5 联合训练目标与正则

$$
\mathcal L_{\mathrm{BPR}}=-\!\!\sum_{(u,i,j)\in\mathcal D}\!\!\ln\sigma(\hat y_{ui}-\hat y_{uj}),
$$
$$
\boxed{\ \mathcal L=\mathcal L_{\mathrm{BPR}}+\lambda_0\|\tilde E^{(0)}\|_F^2+\lambda_g\|\Theta_g\|_F^2
+\lambda_s\mathcal L_{\mathrm{smooth}}+\lambda_d\mathcal L_{\mathrm{decorr}}+\lambda_e\mathcal L_{\mathrm{ent}}\ }
$$

**(a) 权重平滑（双轴）**

$$
\mathcal L_{\mathrm{smooth}}
=\underbrace{\frac{1}{N}\sum_v\sum_{k=1}^{K-1}\big(\alpha_{v,k+1}-2\alpha_{v,k}+\alpha_{v,k-1}\big)^2}_{\text{层轴二阶差分：抑制层权重锯齿，允许单调衰减}}
+\ \mu_g\underbrace{\frac{1}{|\mathcal E_s|}\sum_{(v,w)\in\mathcal E_s}\|\alpha_v-\alpha_w\|_2^2}_{\text{图轴：相邻节点权重不应突变}}
$$

$K=2$ 时用一阶差分；$\mathcal E_s$ 为采样边集（避免 $O(|E|K)$ 全量开销）。层轴项对应「层号是有序变量」的先验，图轴项对应「结构相似的节点应有相近的传播阶数」。

**(b) 度去相关（带容忍带）**

$$
\rho_k=\frac{\widehat{\operatorname{Cov}}(\alpha_{\cdot,k},\,s)}{\hat\sigma_{\alpha_k}\sigma_s+\epsilon},
\qquad
\mathcal L_{\mathrm{decorr}}=\sum_{k=0}^{K}\max\big(0,\,|\rho_k|-\rho_0\big)^2 .
$$

- $\rho_k$ 在当前批次的节点（或每 $T$ 步全图）上估计，梯度只流向门控；$s$ 为固定结构量。推荐 $\rho_0\in[0.2,0.3]$；$\rho_0=0$ 为严格去相关（消融）。
- **为什么用 hinge 而非硬去相关**：H2 要求低度节点获得更高阶权重，即允许 $\alpha_{v,k}$ 与 $s_v$ 存在**有界**的单调趋势；硬去相关会抹掉这一有益先验。hinge 只压制「门控退化为度的线性放大器」的强相关，从而直接服务 G3 / 流行度偏差。
- **单纯形约束下的有用恒等式**：由 $\sum_k\alpha_{v,k}=1\ (\forall v)$ 得 $\sum_k\operatorname{Cov}(\alpha_{\cdot,k},s)=0$，故 $\rho_k$ 不可能同号饱和；惩罚 $|\rho_k|$ 实际是在约束「任一层的权重随度变化的幅度」，而非约束其均值。这解释了为何该项与度条件门控并不矛盾。
- **物品侧变体（面向流行度偏差）**：仅对 $k=0$ 与全部 $k$ 在 $\mathcal I$ 上计算 $\rho_k^{\mathcal I}$ 并加大 $\lambda_d$，因为高度物品主要通过 $\alpha_{i,0}$ 与 $\|e_i\|$ 放大曝光；用户侧保留弱约束以保留冷启动收益。

**(c) 熵下界（防坍缩）**

$$\mathcal L_{\mathrm{ent}}=\frac{1}{N}\sum_v\max\big(0,\,H_{\min}-H(\alpha_v)\big)^2,\qquad H_{\min}=\nu\log(K+1),\ \nu\approx0.5 .$$

**(d) 可选的曝光侧正则（诊断驱动）**：若 Gini / ARP 恶化，可追加 $\mathcal L_{\mathrm{pop}}=\big[\operatorname{Corr}(\log\|e_i\|,s_i)\big]^2$ 或度分桶曝光方差惩罚；默认不启用，以保证主消融清晰。

---

## 3. 理论性质与分析

**命题 1（范数一致性）** 设 $\|e_v^{(k)}\|\propto d_v^{1-\alpha_L}$（$k\ge1$）。取 $\eta=(1-\alpha_L)\sigma_s$ 时 $\|\tilde e_v^{(0)}\|\propto(1+d_v)^{1-\alpha_L}$，即所有 $K+1$ 层的范数—度指数一致；此时池化权重不再需要承担尺度补偿，$\alpha_{v,0}$ 与 $\alpha_{v,k\ge1}$ 可辨识地表达阶数偏好。

**命题 2（嵌套 / 可恢复性）** 本法假设空间严格包含：
- LightGCN：$\alpha_v=u=\frac{1}{K+1}\mathbf 1,\ \forall v$（取 $\pi=1$）；
- 全局可学习层权：$\alpha_v=\operatorname{Softmax}(a),\ \forall v$；
- **LightGCN++ 池化**：$\alpha_{v,0}=\gamma,\ \alpha_{v,k\ge1}=\frac{1-\gamma}{K},\ \forall v$（其 Eq.(7)）。

因此 LightGCN++ 的 $\gamma$ 是本模型在「门控输出为常数向量」处的一个点。需要强调：嵌套只给出**样本内**表达能力不劣，泛化收益仍依赖 §2.5 正则与 §4 训练协议；这也正面回应了 LightGCN §3.3「学习全局 $\alpha$ 无提升」——全局 $K+1$ 个标量只由数据集级信号决定，而摊薄超网络以 $O(m(p+K))$ 参数共享于 $N$ 个节点，等效每参数获得约 $N$ 倍结构监督。

**命题 3（节点自适应谱滤波）** 设 $\tilde A=Q\Lambda Q^{\top}$。等权/全局 $\alpha$ 时 $E=\big(\sum_k\alpha_k\tilde A^k\big)\tilde E^{(0)}=Q\,g(\Lambda)\,Q^{\top}\tilde E^{(0)}$，$g(\lambda)=\sum_k\alpha_k\lambda^k$ 是全局多项式谱滤波，这正是 LightGCN §3.2.1（SGCN 自环）与 §3.2.2（APPNP teleport，$\beta\simeq\alpha_0$）的等价基础。本法中

$$
E=\sum_k\operatorname{diag}(\alpha_{\cdot,k})\,Q\Lambda^kQ^{\top}\tilde E^{(0)},
$$

节点空间的对角阵一般不与 $Q$ 交换，故**不再存在全局标量多项式谱滤波**；等价地，每个节点拥有自己的频率响应 $g_v(\lambda)=\sum_k\alpha_{v,k}\lambda^k$（经 $Q^{\top}\operatorname{diag}(\alpha_{\cdot,k})Q$ 混合），即**节点自适应的低通滤波 / 个性化 PageRank teleport**。由 $\alpha_v\in\Delta^K$、$|\lambda|\le1$ 得 $|g_v(\lambda)|\le1$，无谱放大；又 $\|\operatorname{diag}(\alpha_{\cdot,k})\|_2\le1$、$\|\tilde A\|_2=1$，故 $\|E\|_F\le(K+1)\|\tilde E^{(0)}\|_F$，且 $|\hat y_{ui}|\le\|e_u\|\,\|e_i\|=O(r_u r_i)$——**内积量级由 $\eta$ 显式控制**，这是从对齐模块直接得到的流行度偏差把手。

**命题 4（复杂度）**

| 项 | LightGCN | LightGCN++ | AdaPool-LightGCN |
|---|---|---|---|
| 可训练参数 | $Nd$ | $Nd$ | $Nd+O\big(m(p+K)\big)+O(1)$ |
| 传播 | $O(|E|Kd)$ | $O(|E|Kd)+O(NKd)$（逐层归一化） | $O(|E|Kd)$ |
| 门控 / 池化 | $O(NKd)$ | $O(NKd)$ | $O(Nmp)+O(NKd)$ |
| 正则 | — | — | $O(NK+|\mathcal E_s|K)$ |
| BPR | $O(|E|d)$ | $O(|E|d)$ | $O(|E|d)$ |

以 $N\approx5\times10^4,d=64,m=16,p=7,K=3$ 计，新增参数约 $10^3$ 量级（相对 320 万嵌入参数 <0.05%），额外时间主要来自门控前传与正则，预计与 LightGCN++ 报告的 0.08%–5.29% 额外开销同量级。

**命题 5（外推与冷启动）** 谱归一化使 $\alpha_v$ 对 $x_v$ Lipschitz 连续；对训练度支撑内的新节点，$x_v$ 有界且 $\alpha_v$ 由共享函数给出，故无需重训即可得到个性化层权重；$d_v=0/1$ 时 $\pi u$ 提供回退先验。这是「超网络摊薄」而非「查表式节点参数」的泛化依据。

---

## 4. 训练与实现协议

**预处理**：仅在训练图上计算 $A,D,\{d_v\},\{s_v\}$、邻居度统计、二跳可达，固定 $\mu_s,\sigma_s$；$x_v$ 缓存为张量；所有结构特征 `detach()`。

**两阶段训练（对应 LightGCN §3.3 的失败教训）**：

1. **Warm-up（$T_w=10\sim20$ epoch）**：$\pi=1$（等权），仅训练 $E^{(0)}$ 与 $\eta$；先固定 $\eta=\eta_0$ 前 5 轮，再解冻；$\lambda:0\to1$ 线性退火。此阶段等价于「等权 LightGCN + 范数对齐」，给出干净的初始表示。
2. **联合训练**：$\pi$ 由 1 退火至 0.1（约 10 轮），解冻 $\Theta_g$；$\tau:1.0\to0.5$；全目标联合优化，Adam 分组学习率 $\mathrm{lr}_{E}=10^{-3},\ \mathrm{lr}_{g}=10^{-3}$，梯度裁剪 1.0，早停于验证集 NDCG@20（patience 20）。

**伪代码**

```
输入: 训练图 G, 层数 K, 维度 d, 超参 λ_0,λ_g,λ_s,λ_d,λ_e,ρ_0,π,τ
1  预计算 A~, d_v, s_v, x_v (stop-grad), 统计 μ_s,σ_s
2  初始化 E^(0) (Xavier), η=(1-α_L)σ_s, Θ_g
3  for epoch = 1..T:
4      Ẽ^(0) = (1-λ)E^(0) + λ·clip(r̄·exp(η s_v))·normalize(E^(0))   # r̄: detach + EMA
5      E^(k) = Ã^k Ẽ^(0),  k=1..K                                      # 全图传播一次
6      α = (1-π)·Softmax(W2·GELU(W1·x)/τ) + π·u                        # 全节点一次
7      E = Σ_k diag(α_·,k) E^(k) ;  ŷ_ui = e_u^T e_i
8      对 BPR 三元组 (u,i,j) 采样，计算 L_BPR
9      L += λ_s L_smooth(α) + λ_d L_decorr(α,s) + λ_e L_ent(α) + L2
10     if epoch > T_w: 更新 Θ_g；否则仅更新 E^(0), η
11 返回 E, α, η, Θ_g
```

**建议超参**：$d=64$，$K\in\{2,3\}$，$m=16$，batch=2048，$\lambda_0=\lambda_g=10^{-4}$，$\lambda_s=10^{-3}$（层轴）/$\mu_g\lambda_s=10^{-4}$（图轴），$\lambda_d\in[0.1,1]$，$\rho_0=0.25$，$\lambda_e=10^{-3}$，$\nu=0.5$，$\pi_{\min}=0.1$。所有涉及正则系数的取值在验证集上网格搜索，且**与基线共享同一搜索预算**以保证公平。

---

## 5. 评估协议（准确率 / 冷启动 / 流行度偏差三位一体）

**数据集**：MovieLens-1M、Amazon-Book、Yelp2018、Gowalla（7:1:2 划分，全物品排序，10 次独立运行取均值，配对 t 检验）。

**A. 准确率**：Recall@20、NDCG@20（主指标），补充 @10/@40。

**B. 冷启动**：
- 按 LightGCN++ Fig.5 的等度数和分桶 G1–G5（G1 最高度、G5 最低度），报告各组 NDCG@20 / Recall@20；
- 物品侧同样分桶，报告尾部物品（bottom-80% popularity）命中率；
- 严格冷启动切分：训练交互 $\le3$ 的节点单独成组；
- 高度桶**不得显著退化**（单边 t 检验）。

**C. 流行度偏差**：
| 指标 | 定义 | 期望方向 |
|---|---|---|
| Gini（推荐物品频次分布） | 基尼系数 | 不增大（↓ 更好） |
| Coverage@20 | 被推荐过的唯一物品数 / $\lvert\mathcal I\rvert$ | ↑ |
| ARP | 推荐列表中物品训练度的均值 | ↓（相对基线） |
| Pop-Corr | $\operatorname{Spearman}(d_i,\ \text{推荐频次}_i)$ | ↓ |
| Tail-Share | 来自低流行度 80% 物品的推荐占比 | ↑ |

**D. 门控诊断（验证机制而非只看分数）**：
- $\alpha_{v,k}$ 随度分桶与层号的曲线（检验 H2）；
- 平均熵 $H(\alpha_v)$、$\rho_k$（检验去相关是否生效）、$\alpha_{v,0}$ 分布；
- 各层 $\operatorname{Pearson}(\log\|e^{(k)}\|,s)$（复现 / 验证 H1 的诊断协议：$k=0$ 与 $k\ge1$ 的相关系数差距）；
- 参数量、单 epoch 时间、收敛曲线。

**E. 基线**：LightGCN；LightGCN++（$\alpha,\beta,\gamma$ 验证集调优）；全局可学习层权 LightGCN；层注意力池化；静态层权池化；Dual-LightGCN；EmbeddingEnhancement（非组合）；每节点自由 $\alpha$（过拟合参照上界）；本文变体（见 F）。

**F. 消融矩阵**（每项独立关闭一个组件）：

| 变体 | 关闭内容 | 验证假设 |
|---|---|---|
| w/o DANA | $\lambda=0$, 用原始 $E^{(0)}$ | H1 |
| w/o DCGH | $\alpha_v=\operatorname{Softmax}(a)$ 全局 | G2 / 命题 2 |
| w/o $\mathcal L_{\mathrm{smooth}}$ | 层轴 + 图轴全关 | 平滑先验 |
| w/o $\mathcal L_{\mathrm{decorr}}$ | $\lambda_d=0$ | G3 / H3 |
| w/o 图轴平滑 | 仅 $\mu_g=0$ | 结构一致性 |
| w/o 锚定 | $\pi=0$ | 坍缩防护 |
| 层式打分器 | 参数化 B | 架构选择 |
| AdaPool-LightGCN++ | 叠加 $\alpha_L,\beta$ 聚合 | 可插拔性 |
| $m\in\{8,16,32\}$, $K\in\{2,3,4\}$, $\rho_0\in\{0,0.25,0.5\}$ | 容量 / 深度 / 容忍带 | 敏感度 |

**成功判据**（与开题报告一致）：多次运行均值相对最优基线提升 $\ge3\%$ 且配对检验 $p<0.05$；最低度桶 NDCG@20 提升 $\ge2\%$；总体指标不下降；Gini 不恶化、Coverage 不下降；高度数桶无显著退化；诊断阶段 $k=0$ 与 $k\ge1$ 的范数—度相关差距可复现。

---

## 6. 最小可行验证（先做，成本最低）

1. **诊断**：在 MovieLens-1M 上复现等权 LightGCN，导出每节点各层嵌入范数与训练期度数，按度分桶计算 $\operatorname{Pearson}(\log\|e^{(k)}\|,s)$ 及范数比 $\rho_v$，确认 $k=0$ 与 $k\ge1$ 的系统性差异（对应 LightGCN++ Fig.3）。
2. **最小实现**：输入 $\log(1+d_v)$、层号、范数比；2 层 MLP 输出 $\omega_{v,k}$（softmax）；$e^{(0)}$ 可学习标量范数对齐；BPR 联合训练，对照等权 LightGCN。
3. **观察信号与 go/no-go**：最低度桶 NDCG@20、总体 NDCG@20、Gini / Coverage、高度桶退化、$\omega_{v,k}$ 随度数与层号的趋势。若最低度桶提升 $\ge2\%$、总体不降、Gini 不恶化，则扩展到完整特征、双轴平滑、度去相关与四数据集对比；若高度桶退化或 Gini 恶化，先加 $\mathcal L_{\mathrm{decorr}}$ 的物品侧变体与 $\pi$ 锚定，再排查。

---

## 7. 失败模式与对策

| 风险 | 表征 | 对策 |
|---|---|---|
| 门控坍缩到单层 | $H(\alpha_v)\to0$，$\alpha_{v,0}\approx1$ | 熵下界、$\pi$ 均匀锚定、$\tau$ 退火、warm-up |
| 高度节点过拟合 | 头部分桶泛化下降，$\rho_k$ 饱和 | 谱归一化、输入 dropout、$\lambda_g$、hinge 去相关、层式参数化 |
| 对齐尺度爆炸 | $\|E\|$、logit 逐轮增大 | $\bar r$ detach + EMA、clip $r_v$、L2 施加于 $\tilde E^{(0)}$ |
| 去相关与门控对抗 | 低度桶收益消失，$\alpha$ 趋均匀 | 用 $\rho_0>0$ 容忍带、仅物品侧重罚、降低 $\lambda_d$ |
| 正则开销过大 | 训练时间显著上升 | 图轴平滑用采样边集；$\rho_k$ 每 $T$ 步全图估计 |
| 与 ++ 聚合叠加不稳定 | 收敛震荡 | 先固定 $\alpha_L,\beta$ 为论文推荐值，仅学 $\eta$ 与门控，再联合微调 |
| 冷启动特征缺失 | $d_v\le1$ 时邻居统计无定义 | 缺省值 + 缺失标志位，$\pi u$ 回退先验 |

---

## 8. 定位、贡献与局限

**与已有工作的关系**：LightGCN 定义 backbone 与等权池化；LightGCN++ 用三个**全局标量**修正归一化不灵活与池化不一致；Dual-LightGCN / EmbeddingEnhancement 分别改图结构与组合结构；Verbalizing LightGCN 改表示模态。本法只替换**层组合这一处默认选择**，与上述方向正交且可插拔：把「各层如何贡献」与「初始嵌入如何与传播层对齐尺度」从全局常数变为**可学习、条件化、可正则化的节点级函数**。

**可声明的三点贡献**：
1. 提出度条件门控超网络 + 度感知范数对齐，实现 LightGCN 作者留下的 adaptive-order smoothing 设想，并在理论上把池化重新解释为节点自适应谱滤波（命题 3）。
2. 给出可辨识性论证（命题 1）、嵌套性论证（命题 2）与外推性论证（命题 5），解释为何「学习全局 $\alpha$ 无效」而条件化 $\alpha$ 可行。
3. 建立准确率—冷启动—流行度偏差的联合评估与门控诊断协议，并用权重平滑、度去相关把「度条件」与「流行度放大」解耦。

**局限（应在论文中如实陈述）**：门控输入为训练图结构统计，属 transductive 设定，归纳式新图需重算统计；去相关是相关度约束而非因果去偏，Gini / Coverage 的改善是经验结论而非保证；$\bar r$ 与 $\rho_k$ 依赖 stop-grad 估计，理论分析中的范数—度关系为经验近似（$\propto_\sim$）；节点级权重使 $\sum_k\alpha_k\tilde A^k$ 的标量多项式等价性不再成立，因而无法直接复用基于全局谱滤波的部分理论结论。

---

### 附：架构图说明

配套 `AdaPool-LightGCN_架构图.tex`（TikZ / XeLaTeX 可编辑）、`.pdf`（矢量）、`.png`（2383×1875）。图沿用 LightGCN SIGIR'20 Figure 2 的双侧布局：左侧 $u_1$、右侧 $i_4$，底部 `Light Graph Convolution (LGC)` 虚线框内为 `Normalized Sum` 与三层嵌套 Layer 1/2/3；中部为四层嵌入堆叠（$e^{(3)},e^{(2)},e^{(1)},\tilde e^{(0)}$）；顶部为 `Layer Combination` 的两个 $\oplus$ 与 $\otimes$ Prediction。新增部分以红色标注：原始 $e^{(0)}$ 经「度感知可学习范数对齐」得到 $\tilde e^{(0)}$；「度条件门控超网络」由结构特征 $x_v$ 生成 $\alpha_{u_1},\alpha_{i_4}$ 并送到两个 $\oplus$；底部「联合训练目标」块给出 BPR + 权重平滑 + 度去相关 + 熵/锚定，并以虚线箭头表示梯度回传至门控与对齐模块。
