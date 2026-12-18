0. 项目总览
- 目标：
本项目名为 EnerMed，旨在解决能源预测模型（如 HVAC 电耗、电网负载）在微调（Fine-tuning）过程中的“副作用”问题 。在实际应用中，为了提升模型在某一特定模式（Pattern）下的表现而进行的微调，往往会导致在其他模式上的性能意外下降（即“灾难性遗忘”或负迁移） 。
- 核心思路：
项目将“模型微调”类比为“临床医疗” ：
    1. 模式 (Patterns)：能源数据被划分为不同的运行模式（通过聚类算法），类似于不同的“疾病” 。
    2. 处方 (Prescription)：微调所用的数据配比（权重分布）即为“处方” 。
    3. 代理架构 (LLM)：构建一个基于 贝叶斯实验设计 (BED) 的 LLM Agent，通过模拟不同处方的效果，选出能最大化提升全模式性能、且副作用最小的最优数据配比 。
    4. 信念矩阵 (Belief Matrix)：系统维护一个模式相关性矩阵，记录“对 A 模式微调会如何影响 B 模式”，并根据实际结果不断更新这个认知 。
- 前置研究结果与想法 (在../ENERMED目录下)
    1. 抽取了 Genome 数据集中 Fox Edcucation 类别的数据
    2. 使用 dtw + kmeans 的聚类方法得到了 7 个聚类
    3. 将每个聚类中与聚类中心相似度最高的500条数据打包，剩下其余的数据用来预训练了三个model， iTransformer, PatchTST, DLinear
    4. 用之前保留的每个聚类500条数据，测试了这三个预训练模型分别在这七个聚类上的性能
    5. 用其中一个聚类的数据例如 c0 来 finetune 这三个预训练模型，结果表明，在 c0 上的性能提升了，但是在其他聚类上的性能下降了，出现了副作用现象
    6. 在当前项目中我们希望通过构造数据处方（各聚类数据按照各自数量搭配出一个定义好的数据总量，如500，那么可以有 300个c0+200个c1的组合）来实现与训练模型overall的性能得到最大的提升
    7. 要想构造出这种最优的数据处方，先要摸清当前的模型在各个pattern（也就是聚类）下的相关性系数（也就是我们BED中的belief），例如，用500条c0数据finetune，最后model在c0上的表现提升了10%，同时可能也会带来c1上2%的提升，以及c2上-4%的衰退，以此类推，c0 和 c0-c6 这每个pattern之间有这样一个隐含的相关性系数。可以用一个 7*7 的矩阵来表示这种相关性。当这个belief被充分探索之后，依赖这个belief，可以通过二次规划或线性规划算出一个最大化所有pattern下总性能提升收益最大的药方。


1. 项目目录结构
EnerMed/
├── data/               # 存放能源预测数据集 (如 Genome 负载数据)
├── models/             # 预训练能源预测模型 (Foundation Models/NN)
├── src/
│   ├── agents/         # EnerMed 核心代理逻辑
│   ├── bed/            # 贝叶斯实验设计 (BED) 核心算法
│   ├── knowledge/      # 知识库与信念矩阵 (Belief Matrix) 管理
│   └── utils/          # LLM API 交互、数据处理、模式识别 (Clustering)
├── config/             # 配置文件 (LLM 提示词、超参数)
└── main.py             # AmRmT 自动多轮微调主流程

2. 核心模块详细设计
模块 A: 知识库管理器 (src/knowledge/base.py)
功能：维护信念矩阵 $A$（Pattern Correlation Matrix）和微调历史 $H$ 。
- 初始化：利用 DTW (Dynamic Time Warping) 算法计算模式间的形状相似度，作为 $A$ 的先验值 。
- 更新机制：实现两步更新算法策略：
    1. 计算知识差距 $\delta_t = \hat{u}_t - u_t$ (实际效果 - LLM 预测效果) 。
    2. 按处方权重 $W$ 分配贡献：$A_{t+1} = A_{t} + \eta \cdot (U_{t}^{T} \cdot \delta_{t})$ 。
- 收敛判定：计算 Frobenius 范数 $|\|A_{t+1} - A_t\||_F < \epsilon_A$ 决定是否停止实验 。

模块 B: 处方候选构造器 (src/bed/generator.py)
功能：在连续的高维空间中寻找最具信息量的实验设计 $\xi$ 。
- 第一阶段：锚定 (Anchoring)：计算各模式在历史中的出现频率 $\rho$，选择频率最低的作为锚点模式 $m^*$ 。
- 第二阶段：正交采样 (Orthogonal Sampling)：在 $m^*$ 为主导的子空间内，通过 Max-Min 距离算法（基于余弦相似度）生成 $K$ 个互不干扰的候选处方 $U$ 。

模块 C: LLM 代理引擎 (src/agents/enermed_agent.py)
功能：将 LLM 作为“代理模拟器”，评估候选处方的预期效用 。
- 提示词工程：构建包含“场景上下文”、“历史 $K_t$”和“信念矩阵 $A$”的三段式 Prompt 。
- 预期效用估计 (Expected Utility)：
    1. 调用 LLM 采样 $J$ 个可能的结局 $u_t^{(i,j)}$ 。
    2. 计算每个候选设计带来的信念缩减 (Belief-reduction) $\mathcal{T}(U, u)$ 。
    3. 选择预期效用最大的 $U^*$ 进行实际微调 。

模块 D: 模型微调执行器 (src/models/trainer.py)
功能：执行物理层面的模型更新。
- 接收处方 $U_t$（模式及其权重分布），调整训练数据的混合比例 。
- 执行微调过程，并返回实际的性能变化向量 $\hat{u}_t$ (如 MSE 的变化) 。

3. 开发任务序列
Step 1: 基础数据结构与 DTW 知识库初始化
设计一个 KnowledgeBase 类。包含一个 $|M| \times |M|$ 的信念矩阵 A。实现一个初始化方法，输入是一组能源负载序列，输出是基于 DTW 相似度的矩阵 A。
Step 2: 实现处方采样算法 (锚定与正交)
实现 CandidateGenerator 类。需包含 get_anchor_pattern 方法找到历史最少使用的模式，并实现 orthogonal_sampling 算法，在满足权重约束的情况下，产生 $K$ 个多样性最高的候选处方 。
Step 3: 构建 LLM 评估循环
编写一个函数，将当前的知识库 $K_t$ 和候选处方封装成 Prompt 发送给 LLM。LLM 需要返回模拟的微调结果。基于这些结果计算效用公式得到期望效用，并返回最优处方 。
Step 4: 整合主循环 (AmRmT)
编写 main.py 串联整个流程：初始化模型 $M_0$ -> 开启多轮微调循环 -> 每轮调用 BED 寻找最优处方 -> 执行微调 -> 更新 $A$ 矩阵 -> 检查 Frobenius 范数是否收敛 。这里要注意的是，加入当前模型是 $M_t$, 此时belief还没有收敛，因此要通过 BED 构造处方来获取更多信息，被选中的处方被拿来finetune $M_t$，获取真实的finetune结果用来更新belief，接下来还是基于 $M_t$（而不是刚才finetune之后的新model，这里要注意）探索belief，也就是说 model 和 belief 是一一对应的，在belief收敛之前，model都不会真的finetune，只是拿到药方finetune后的效果。直到belief收敛，我们利用一个二次规划/线性规划算法，基于belief构造一个让overall 性能提升最大化的药方给 $M_t$，然后model更新为 $M_(t+1)$,然后再进入下一轮。


4. 关键公式参考
- 效用函数 (Belief-reduction)：
$$\mathcal{T}(U,u)=\sum_{i,j\in\mathcal{M}}(\sigma_{i,j,t}^{2}-\sigma_{i,j,t+1}^{2}(U,u))$$
- 信念矩阵更新更新公式：
A_new = A_old + 0.01 * (U.T @ (actual_u - predicted_u))

5. 运行说明
- 安装依赖（建议在虚拟环境中）
  - numpy, requests, tslearn
- 设置 LLM 访问凭据：
  - Windows PowerShell:
    - $env:OPENAI_API_KEY="你的key"
    - $env:OPENAI_BASE_URL="https://api.openai.com/v1"
    - $env:OPENAI_MODEL="gpt-4o-mini"
- 配置文件：
  - 默认配置在 config/default.json，可通过环境变量 ENERMED_CONFIG 指定
- 运行主流程：
  - python main.py

6. 代码入口与模块
- main.py: 主流程（AmRmT）
- src/knowledge/base.py: 信念矩阵与更新
- src/bed/generator.py: 处方候选生成
- src/bed/optimizer.py: 处方优化（采样搜索）
- src/agents/enermed_agent.py: LLM 评估
- src/models/trainer.py: 微调执行器（当前为可替换的轻量模拟）
