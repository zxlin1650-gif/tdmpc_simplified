# 训练流程图与阅读说明

![Training flow](figures/training_flow.png)

## 可编辑 Mermaid 源图

```mermaid
flowchart TB
    ENV["真实环境交互：前1000步随机，之后MPC"] --> BUF["CPU replay：obs / action / reward / next_obs / terminated / truncated"]
    BUF --> BATCH["采样连续片段：B=64，Htrain=3，不跨reset"]
    subgraph ONLINE["在线分支：保留梯度"]
        E["encoder(o0) 得到 z0"] --> D["递推 dynamics：预测 z1...z3"]
        D --> R["reward：用动作前预测 latent 预测 r0...r2"]
        D --> Q["Q：用动作前预测 latent 与真实动作"]
    end
    subgraph TARGET["目标分支：torch.no_grad"]
        TE["target encoder 编码真实 o1...o3"] --> TQ["每个下一状态采32个动作，取最大 target Q"]
        TQ --> Y["TD目标：真实r + gamma * (1-terminated) * maxQ"]
    end
    BATCH --> E
    BATCH -->|"动作序列"| D
    BATCH --> TE
    BATCH -->|"真实奖励与terminated"| Y
    D --> LC["latent一致性MSE"]
    TE -.->|"停止梯度目标"| LC
    R --> LR["奖励MSE：对齐真实奖励"]
    BATCH --> LR
    Q --> LQ["Q MSE"]
    Y -.->|"停止梯度目标"| LQ
    LC --> L["L = 2*latent + reward + 0.1*Q"]
    LR --> L
    LQ --> L
    L --> OPT["反向传播，梯度裁剪10，Adam更新在线网络"]
    OPT -.-> EMA["EMA：target = 0.99*target + 0.01*online"]
    EMA -.-> TE
    EMA -.-> TQ
```

## 怎么读这张图

1. 收集的是真实 observation，不是提前固定的 latent；encoder 更新后可以重新编码历史数据。
2. 在线 encoder 只编码片段起点，后面的 latent 都是 dynamics 递推预测，训练梯度可以经过全部递推步。
3. 奖励与 Q 使用动作执行前的预测 latent；一致性监督使用动作执行后的真实观测编码。
4. 目标分支只使用 target encoder 和 target Q；target dynamics/reward 虽被复制并 EMA 更新，但没有参与当前目标计算。
5. TD 的 bootstrap 来自真实下一观测；不能把它误画成来自在线预测下一 latent。
6. 三个损失共同更新在线网络；target 参数只通过 EMA 更新，没有反向传播。
7. terminated 屏蔽 bootstrap，truncated 不屏蔽；两者都要求环境 reset，片段不能跨 reset。
8. 图表示训练路径；MPC 控制路径没有损失和梯度，使用在线模型在 no_grad 下评分。

训练默认 Htrain=3，所以每条片段有4个观测和3个动作。规划 Hplan=5，两个长度不能混淆。

PNG 可直接预览，SVG 适合放大，training_flow.mmd 可继续编辑。图与当前 train_tdmpc_simplified.py 的 update_models 对齐。
