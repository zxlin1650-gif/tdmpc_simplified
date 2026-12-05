# 简化 TD-MPC 风格世界模型控制系统：实现与实验报告

日期：2026-12-04  
项目：[zxlin1650-gif/tdmpc_simplified](https://github.com/zxlin1650-gif/tdmpc_simplified)  
任务：Gymnasium Pendulum-v1；低维状态输入；连续动作控制。

## 摘要

本项目从基础模块实现一个学习导向的 TD-MPC 风格系统，包括状态编码、latent 动力学、即时奖励预测、动作价值估计、连续片段回放与随机采样 MPC。每次控制先在模型内模拟候选动作序列，用折扣预测奖励和末端 Q 评分，只执行第一步动作，然后读取真实反馈重新规划。训练结合 latent 一致性、奖励预测和 TD 价值损失，目标网络通过 EMA 更新。

固定学习率1e-4，三个训练种子各交互20,000步；按训练内评估选择checkpoint，再在CPU上对每个模型使用30个此前未用于调参的环境初始种子评估。三个训练种子均值的平均值为 **-268.59 ± 90.39**，其中误差为训练种子均值之间的样本标准差；随机基线为 **-1208.56 ± 259.98**，其中误差为回合标准差。结果支持本系统在这一简单任务上学习到了有效控制，但不能推断复杂任务能力或训练稳定性。诊断实验显示末端Q在当前5步规划中有益；降低学习率改善了seed=0的末期表现，但缺少原学习率多种子对照，不能作普遍因果结论。

本项目是简化实现，不是TD-MPC2复现，也没有与论文结果作同等设置的比较。

## 1. 研究目标与问题

目标是建立一个可以解释、运行、分析的latent模型控制闭环，而不是只执行官方仓库。具体问题是：

1. 只用真实交互数据学习的latent模型和Q，能否支持优于随机动作的控制？
2. 短期预测奖励之外，末端Q是否提供有用的长期信息？
3. 训练过程中损失与真实控制表现是否一致？
4. 不同训练随机种子得到的性能有多大差异？

项目不包含图像编码、观测重建解码器、actor、Q ensemble、CEM、分布式训练或完整TD-MPC2专有设计。“世界模型”在此特指用于控制的latent转移与奖励模型。

## 2. 环境与系统结构

Pendulum-v1要求控制摆杆靠近直立。观测为[cos(theta), sin(theta), angular_velocity]，动作是[-2,2]范围内的单维力矩。奖励是负代价，回报越接近0通常越好。每回合最多200步，通常由时间限制truncated结束。

| 模块 | 输入 | MLP维度 | 输出 |
| --- | --- | --- | --- |
| Encoder h | 3维观测 | 3→64→64→16 | latent z |
| Dynamics d | 拼接z与动作，共17维 | 17→64→64→16 | 下一latent |
| Reward R | 拼接z与动作 | 17→64→64→1 | 一步奖励 |
| Value Q | 拼接z与动作 | 17→64→64→1 | 折扣长期动作价值 |

隐藏层使用ELU，最后为线性输出。latent维度16不是物理量的手工分解，也不要求比输入维度更小。Dynamics直接输出下一latent，不采用额外的残差相加。动作使用环境原始单位，奖励未作缩放。

控制路径：真实观测→encoder→候选动作的latent rollout→预测奖励与末端Q评分→执行最优序列的第一个动作→真实环境→重新规划。

## 3. 回放与训练流程

### 3.1 连续片段

回放在CPU使用NumPy环形数组保存真实(o,a,r,next_o,terminated,truncated)，容量100,000。episode id随回合结束递增；采样按时间顺序构造合法起点，并排除跨reset片段。batch采样后再转为目标设备上的tensor。采样有放回，batch中允许重复片段。

默认训练片段H=3，batch B=64：

| 张量 | 形状 |
| --- | --- |
| 真实观测 | [64,4,3] |
| 真实动作 | [64,3,1] |
| 奖励及结束标记 | [64,3,1] |
| 预测latent序列（包含起点） | [64,4,16] |

回放保存观测而非旧latent，允许使用最新encoder重新编码。当前采样每次扫描合法起点，适合小规模实验，但不是面向大规模吞吐的优化实现。

### 3.2 训练流程图

![训练流程](figures/training_flow.png)

可编辑图和逐项说明见[training_flow.md](training_flow.md)，矢量图见[training_flow.svg](figures/training_flow.svg)。

在线分支只编码片段起点，然后递推预测；目标分支编码每个真实下一观测。目标分支全部在torch.no_grad下计算。不能把两条路径混为“每一步都编码真实观测”的单步训练。

### 3.3 在线预测与三个损失

对于片段内t=0,1,2：

$$
\hat z_0=h_\theta(o_0),\quad
\hat z_{t+1}=d_\theta(\hat z_t,a_t),\quad
\hat r_t=R_\theta(\hat z_t,a_t).
$$

目标latent为真实观测经过目标编码器：

$$
\bar z_{t+1}=h_{\bar\theta}(o_{t+1}).
$$

在每个真实下一latent上均匀采32个候选动作，用目标Q近似最大化：

$$
y_t=r_t+\gamma(1-\mathrm{terminated}_t)
\max_{k=1,...,32}Q_{\bar\theta}(\bar z_{t+1},a'_k).
$$

在线Q预测是Q_theta(predicted_z_t,a_t)，而不是target编码的真实当前latent；这是当前源码的具体设计。

$$
L_z=\mathrm{MSE}(\hat z_{1:H},\bar z_{1:H}),\quad
L_r=\mathrm{MSE}(\hat r_{0:H-1},r_{0:H-1}),
$$

$$
L_Q=\mathrm{MSE}(Q_\theta(\hat z_{0:H-1},a_{0:H-1}),y_{0:H-1}),
\quad L=2L_z+L_r+0.1L_Q.
$$

MSE使用PyTorch默认mean reduction，不额外对预测步加权。三个损失共同更新在线模块；奖励与Q梯度也可经过预测latent返回dynamics和起点encoder。target参数不参与梯度更新。

每次Adam更新前裁剪全体在线参数梯度范数到10；之后EMA：target←0.99×target+0.01×online。源码复制并更新整组target模块，但目标计算仅使用target encoder与target Q；target dynamics和target reward目前没有被使用。

terminated停止bootstrap。truncated要求reset但不停止bootstrap，这是持续任务解释，不是在学习严格“200步有限时域剩余回报”。评估仍报告200步内的实际奖励和，两者应区分。

### 3.4 单次更新伪代码

```text
batch <- replay.sample(B=64, H=3)
no_grad:
    target_latents <- target_encoder(real observations)
    next_q <- max over 32 sampled actions of target_Q(real next latents, action)
    td_targets <- real rewards + gamma * (1-terminated) * next_q
initial_latent <- online_encoder(first real observation)
predicted_latents, rewards <- recursive online rollout(initial_latent, real actions)
q_predictions <- online_Q(predicted action-before latents, real actions)
loss <- 2*latent_MSE + reward_MSE + 0.1*Q_MSE
backward; clip_grad_norm(10); Adam.step
EMA update targets
```

### 3.5 交互、更新与保存

前1000个环境步使用均匀随机动作。第1000步采集后开始第一次更新，第1001步开始用planner选动作。到20,000步共19,001次更新。每200步记录一次当前minibatch损失；不是区间平均值，也没有独立验证损失集。

每2000步用独立环境评估3个回合，评估数据不进入buffer。best.pt按训练内评估均值选取；last.pt为最后评估时保存。checkpoint含模型、配置、step及选择回报，不含optimizer、replay和完整随机状态，不能精确恢复训练。

## 4. 规划算法

每次真实环境动作前采256条均匀随机动作序列。规划H=5；每条序列实际包含6个动作：前5个用于转移和奖励，最后一个只供末端Q评分。

$$
S=\sum_{t=0}^{H-1}\gamma^tR_\theta(\hat z_t,a_t)
+\gamma^H Q_\theta(\hat z_H,a_H).
$$

末端Q已包含a_H的一步奖励，不能再重复加R(z_H,a_H)。选择最高分序列，只执行a_0。规划在no_grad下运行，没有基于动作梯度的优化，也不是CEM。Htrain=3与Hplan=5不同；较长预测存在误差累积风险，当前没有单独测量其大小。

## 5. 实验配置与数据划分

| 配置 | 数值 |
| --- | --- |
| 交互步数 / 每训练种子 | 20,000 |
| 初始随机步数 | 1,000 |
| replay容量 / batch | 100,000 / 64 |
| 训练H / 规划H | 3 / 5 |
| 规划候选 / TD候选 | 256 / 32 |
| gamma / EMA tau | 0.99 / 0.01 |
| 优化器 / 梯度范数上限 | Adam / 10 |
| 最终配置学习率 | 1e-4 |
| 原始对照学习率 | 3e-4（只有seed=0） |
| 最终配置训练seed | 0、1、2 |

### 5.1 三种用途不同的数据

| 用途 | 环境种子 | 回合数 | 设备 | 是否参与开发选择 |
| --- | --- | --- | --- | --- |
| 训练内选择 | 10000+训练seed 起连续3个 | 每checkpoint 3 | GPU | 选择best |
| 诊断 / 消融 | 20000–20009 | 每模型10 | GPU | 已反复查看并指导调参 |
| 最终测试 | 30000–30029 | 每模型30 | CPU | 配置和best规则冻结后测试 |

不同训练seed的选择种子集合不同且存在重叠，不是三个独立抽取的不重叠选择集。独立评估脚本逐回合设置环境seed、action_space seed和torch seed；训练内evaluate只固定环境和action_space，不逐回合重置torch RNG，规划抽样会随当前全局随机状态变化。

训练内评估与训练共享PyTorch全局随机流，因此评估本身消耗随机数，评估频率是复现实验协议的一部分。改变评估频率可能改变后续训练轨迹。当前没有修正或重训此行为，报告按实际源码记录。

随机基线与planner使用相同初始环境种子，但不是相同动作轨迹；每个环境种子只测试一次规划随机种子。三个模型的随机基线相同，应视为同一组30回合基线，不能算成90次独立基线。

### 5.2 硬件与软件

训练使用Ubuntu24.04云容器、RTX4090 24GB、10vCPU、60GB内存，Python3.12.3、NVIDIA容器PyTorch2.7.0a0+7c8ec84dab.nv25.03、NumPy1.26.4、Gymnasium1.0.0。硬件信息来自前期记录。

最终测试在Windows本地CPU运行，当前解释器的准确环境已保存到[evaluation_environment.json](evaluation_environment.json)。此快照是撰写报告时读取，不是原测试自动保存的快照。CPU具体商品型号未从platform.processor确认；该字段通常仅提供架构或family信息。未测全训练耗时、峰值内存、规划吞吐，不报告这些指标。

CPU/GPU数值与随机抽样可以不同；诊断GPU与最终CPU又使用不同种子，不能据两组回报差异归因于硬件或模型变化。

## 6. 最终测试结果

指标为200步内未折扣奖励总和，越高越好；不是训练中使用的折扣Q值。以下数字从原始CSV重算。

| 训练seed | best步数 | 回报均值 | 回合标准差 | 相对随机均值提升 | 配对胜出回合 |
| --- | --- | --- | --- | --- | --- |
| 0 | 14,000 | -219.78 | 151.27 | +988.78 | 30/30 |
| 1 | 12,000 | -372.89 | 281.04 | +835.67 | 30/30 |
| 2 | 20,000 | -213.10 | 185.72 | +995.46 | 30/30 |

共同随机基线为 **-1208.56 ± 259.98**。三个模型均值的等权平均 **-268.59**，它们之间的样本标准差 **90.39**。标准差不是标准误或置信区间，未作显著性检验。

![最终测试与配对差值](figures/final_evaluation.png)

每个模型内部回合标准差用ddof=0，与评估脚本一致；跨训练种子标准差用ddof=1。三个训练种子共90个模型测试回合，但只有3次训练，且共享30个环境初始条件。不能把90个回合作为90次独立训练，也不能将跨seed误差棒解释为广泛稳健性的保证。

结果支持在当前任务、预算和评估条件下优于随机策略。seed=1表现较弱，说明仅报告最好的seed会夸大代表性。没有SAC、TD3、解析控制器或官方TD-MPC2在同设置下的基线，不能宣称领先其他算法。

## 7. 诊断实验与训练稳定性

### 7.1 训练过程

![三种子训练曲线](figures/training_curves.png)

曲线是每个训练种子的实际日志，不额外平滑。选择回报只用3回合，存在较大不确定性；损失是日志时刻单批样本，波动不等于代码错误。reward曲线采用symlog坐标，避免初始大误差掩盖后期变化。

原始lr=3e-4、seed=0在约4k–16k步有较好选择回报，18k附近恶化；最终Q损失下降而控制仍较差。低学习率seed=1也出现best到last退化，不能宣称训练稳定。

### 7.2 best与last及学习率对照

以下都在诊断集20000–20009、GPU上评估；±为回合标准差。

| 学习率 | 训练seed | best步数 | best回报 | last回报 | best均值减last均值 |
| --- | --- | --- | --- | --- | --- |
| 3e-4 | 0 | 6,000 | -248.55 ± 199.26 | -921.62 ± 78.29 | 673.07 |
| 1e-4 | 0 | 14,000 | -209.80 ± 122.45 | -243.17 ± 156.86 | 33.36 |
| 1e-4 | 1 | 12,000 | -450.64 ± 279.31 | -745.38 ± 169.82 | 294.74 |
| 1e-4 | 2 | 20,000 | -229.45 ± 130.76 | -229.45 ± 130.76 | 0.00 |

seed=0降低学习率后，末期表现明显改善；这是一个种子下的对照。原学习率没有seed=1、2，因此尚无跨seed的学习率优越性结论。相同seed下不同参数更新会改变策略和后续数据，在线RL的数据轨迹并不相同。

训练损失不能作策略排行榜：原始seed=0在20k时Q loss约30.07，而低学习率seed=0约338.47，后者控制却更好。TD目标会随网络变化，latent尺度和数据分布也在变化；不能直接比较这些误差并推出真实价值准确性。

### 7.3 末端Q消融

只在原始lr=3e-4、seed=0的两个冻结checkpoint上，将规划评分末端Q替换为0；不改变训练。规划H=5、候选256、环境与规划种子维持一致，仍采H+1个动作以保持相同采样形状。

| checkpoint | Q开启 | Q关闭 | 开启Q的均值收益 |
| --- | --- | --- | --- |
| best | -248.55 ± 199.26 | -1461.42 ± 124.40 | +1212.87 |
| last | -921.62 ± 78.29 | -1320.31 ± 440.32 | +398.70 |

![诊断对照](figures/diagnostic_experiments.png)

短期5步奖励无法充分表示长期起摆收益，是一种与结果一致的解释，但未通过轨迹细节或长度扫描独立验证。明确结论仅是：当前测试条件下末端Q对平均表现有帮助；移除Q没有修复后期退化。该实验不是重新训练“无Q系统”，也没有证明Q估计本身准确。

Q关闭的last有一次回报接近0，但其余回合较差。不能用单次漂亮行为替代总体分布；演示视频也应说明固定种子与选择方式。

## 8. 局限与尚未确定的原因

1. 只有低维Pendulum；没有图像任务、迁移或复杂机器人实验，不能泛化到通用世界模型能力。
2. 只有3个训练seed；训练后期退化和seed差异仍存在，且选择集仅3回合。
3. 候选采样最大化和单Q可能产生估计偏差，但本实验没有直接量化偏差。
4. 一致性目标位于学习中的latent空间，低loss不能证明物理状态预测准确，也没有单独排除表示退化。
5. reward与Q在预测latent上训练，但bootstrap在真实下一观测编码上构造；模型误差与表示漂移可能影响配合，尚未作因果定位。
6. 训练损失不是固定验证集误差，没有独立多步预测误差、latent尺度、Q校准或规划误差测量。
7. 没有分别扫描规划长度与采样数，没有确认复杂planner是否必要。
8. checkpoint不支持精确续训；依赖存在未固定次版本，且没有完整的原测试机器快照。

后续若继续研究，应先预注册对照配置，再选择增加训练种子、真实片段上的多步误差评估、latent统计、Q校准等针对性诊断。CEM、双Q或更复杂环境属于可选后续工作，不是当前结果的必需补丁。若利用最终测试反馈调参，应更换最终测试条件。

## 9. 复现步骤

Windows PowerShell，在项目根目录执行；已有venv可跳过创建与安装。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy==1.26.4 "gymnasium[classic-control]==1.0.0" matplotlib imageio imageio-ffmpeg
```

训练示例（原实验在GPU训练，本地重训速度和结果可能不同）：

```powershell
.\.venv\Scripts\python.exe -u train_tdmpc_simplified.py --steps 20000 --seed 0 --lr 1e-4 --out runs/new_lr1e-4_seed0
```

现有模型评估，不覆盖已保存最终CSV：

```powershell
.\.venv\Scripts\python.exe evaluate_tdmpc_simplified.py --checkpoint runs/lr1e-4_seed0/best.pt --episodes 30 --seed 30000 --device cpu --out results/recheck_seed0.csv
```

seed1和seed2用各自best。重新计算原始汇总：

```powershell
.\.venv\Scripts\python.exe summarize_results.py
```

报告图表可从现有CSV重新生成，不执行任何环境交互：

```powershell
.\.venv\Scripts\python.exe docs/generate_report_figures.py
```

## 10. 数据来源与审计说明

| 来源 | 作用 |
| --- | --- |
| runs/lr1e-4_seed{0,1,2}/final_cpu_seed30000_n30.csv | 最终逐回合结果 |
| runs/lr1e-4_seed{0,1,2}/best.pt | 实际模型配置及选中step |
| runs/*/train.csv、eval.csv | 训练损失与选择过程 |
| runs/*/best_test_seed20000_n10.csv、last_test_seed20000_n10.csv | 诊断best/last比较 |
| runs/seed0/*_no_terminal_seed20000_n10.csv | 末端Q消融 |
| train_tdmpc_simplified.py、rollout.py、planner.py等 | 方法和图中数据流 |

本报告重新读取CSV、checkpoint和源码，不重新训练或评估。已检查最终三个文件各30行、seed连续且相同、回合长度均200、数值有限、difference字段等于planner-random、随机基线完全一致、重新汇总与既有结果一致。数值保留两位小数，其余完整精度在原始CSV。输入文件SHA-256见[report_provenance.json](report_provenance.json)。

## 11. 总结与可用于项目介绍的表述

实现了从真实数据收集到latent模型学习、采样规划、真实反馈再规划的完整闭环。三个训练种子在新初始条件下均优于随机策略，末端Q消融支持长期价值项在当前短规划中的作用，同时观察到后期退化和训练差异。学习成果应表述为简化TD-MPC风格实现及实验分析，不是TD-MPC2复现或稳定性问题已解决。

English summary:

> Implemented a simplified TD-MPC-style latent model-based RL system with replay-based multi-step learning and random-shooting MPC. Across three training seeds, selected checkpoints achieved -268.59 ± 90.39 return on Pendulum-v1 (sample SD across seed means; 30 test episodes per model), versus a shared random baseline of -1208.56. Conducted terminal-Q ablation and a single-seed learning-rate comparison, and documented remaining training instability.

## 参考资料

- [TD-MPC paper](https://arxiv.org/abs/2203.04955)
- [TD-MPC2 paper](https://arxiv.org/abs/2310.16828)
- [Official TD-MPC2 code](https://github.com/nicklashansen/tdmpc2)
- [Gymnasium Pendulum documentation](https://gymnasium.farama.org/environments/classic_control/pendulum/)
