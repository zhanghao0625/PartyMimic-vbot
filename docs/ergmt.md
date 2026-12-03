# Extreme-RGMT 第二阶段

基于 PartyMimic 的仿真、世界模型、SHAC 策略梯度和 Critic 实现
[Extreme-RGMT](https://arxiv.org/abs/2607.20110v1) 的动作分层、PACE 和 STAR。
[RGMT](https://arxiv.org/abs/2601.23080v1) 的策略架构及 Extreme-RGMT 第一阶段的 FSQ
由现有 PartyMimic 策略替代。这里评估的是三项机制迁移到世界模型训练后的效果。

## 复用第一阶段模型

在仓库根目录使用已有的 PartyMimic 环境。示例采用默认 G1 配方。
`BASE` 应指向包含世界模型和 Critic 的完整 `last.pt`。

```bash
export PYTHON=python
BASE=logs/g1_p0/last.pt
MOTIONS=data/motions/g1_mix
SPLIT=logs/g1_split.json

PYTHONPATH=src "$PYTHON" -m ergmt.stratify \
  --ckpt "$BASE" --motion_dir "$MOTIONS" --out "$SPLIT" --batch_size 2048 --seed 0

bash scripts/train.sh logs/ergmt_111 --robot g1mj --motion_dir "$MOTIONS" \
  --init "$BASE" --pipeline --stratify --split "$SPLIT" --pace --star
```

`--pipeline` 使用双卡，单卡时省略。测评使用一张卡。所有消融组使用同一个第一阶段模型、训练动作库、
分层清单和训练预算，每组指定独立日志目录。清单只对启用分层的组传入。独立测评集留给最终验证。

| 分层 / PACE / STAR | 追加到训练入口的参数 | 采集与更新 |
|---|---|---|
| 000 | `--ergmt` | 全库自适应采样，第二阶段对照组 |
| 001 | `--star` | 全库 STAR |
| 010 | `--pace` | 全库学习，全库巩固 |
| 011 | `--pace --star` | 全库 STAR，全库巩固 |
| 100 | `--stratify --split "$SPLIT"` | 只学困难动作 |
| 101 | `--stratify --split "$SPLIT" --star` | 困难动作 STAR |
| 110 | `--stratify --split "$SPLIT" --pace` | 学习困难动作，巩固已掌握动作 |
| 111 | `--stratify --split "$SPLIT" --pace --star` | 困难动作 STAR，巩固已掌握动作 |

任一组件开关都会启用 `--ergmt` 的共同设置，使用第一阶段的测评策略 `pi` 和论文式困难度采样。
省略所有开关即为原版 PartyMimic，其 `--init` 默认优先加载 `pi_live`。
第二阶段替代原有的 `--fail_reset` 和 `--div_k` 分布，与 LP 分配互斥。分层适用于平地动作库。

## 论文核对与实现选择

- **分层，§IV-C、§VI-A.1**。按 50 Hz 的重采样结果建立 10 秒虚拟片段，保留短尾，单独剩下的一帧并入前段。
  每片从首帧开始随机测评 5 次，根部高度误差超过 0.2 m 或数值异常判失败。至少 4 次成功归入已掌握集。
  使用机器人自身的仿真随机化与观测噪声。清单保存源名称、相对起始帧、长度和成功次数。
  分层训练需存在足够长的困难片段，启用 PACE 还需存在已掌握片段。
- **重置，式 12–13**。沿用 1 秒 bin，学习组在离开时间段或回合结束时统计失败率。
  该论文未给出的参数取 EMA 新样本系数 0.1、上限 1、均匀基线 0.1。无失败记录时均匀采样。
- **PACE，算法 1、式 14–19**。固定约 80% 环境学习，20% 均匀抽取巩固片段。两组都由当前策略控制，
  都用于世界模型拟合。学习组负责原有想象回报、SIL 和 Critic，巩固组单独抽取真实历史与指令，
  计算相同输入下当前策略与冻结参考策略之间的动作平方距离，按关节求和再按样本平均。
  论文未定义有效样本的精确过滤方式。这里统计本轮新增、已连续运行至少一个想象时域且当前未结束的真实转移。
  有效数为零时保留 EMA。记录 `pace_rho`（平滑比例）、`pace_weight` 和 `pace_mse`。
- **STAR，式 20–30**。取最近 24 步学习组真实轨迹，累计到下一窗口时更新，遇到环形缓冲覆盖提前更新。
  以训练奖励及 Critic 估值计算 GAE，按环境和回合切段。每个高难度 bin 独立保留平均原始优势前 5% 的片段，
  合并后按片段平均难度抽取 25% 想象起点，余下从本窗口均匀抽取，均有放回。
  仅使用参考动作剩余长度足以推演的起点。优先池为空时全用普通采样，窗口整体不可用时回退到更长的回放历史。
  `star_starts` 记录当前批次的优先起点数。
- **优化目标的适配**。论文用 PPO。这里保留 PartyMimic 的可微分想象回报和价值梯度一致性。
  分组归一化优势用于 SIL 正优势动作模仿，负原始优势的动作权重为零。关闭 SIL 后 STAR 仍改变起点分布。
  论文的巩固权重直接用于原始动作尺度，实际效果需要通过消融测量。

## 恢复与测试

同一组续训时把 `--init "$BASE"` 换成 `--resume logs/ergmt_111/last.pt`，并将 `--iterations`
设为更大的累计目标。保持开关、清单内容、环境数和动作库一致。完整断点保存冻结策略、比例 EMA、
优化器和 bin 统计。回放及优先池由新采集数据重建。中间的策略快照用于测评。

```bash
PYTHONPATH=src "$PYTHON" -m unittest discover -s test -v

# 在同时包含已掌握、困难片段的小型训练子集上验证全部组合
"$PYTHON" test/gpu_smoke.py --ckpt "$BASE" --motion_dir "$MOTIONS" --split "$SPLIT" \
  --pipeline --modes 000 001 010 011 100 101 110 111
```

GPU 测试调用训练入口，每组运行 8 次更新，全开组再从断点继续 8 次，输出存放于临时目录。
分层成功率和训练日志中的终止比例口径不同。比较策略时应固定清单，分别复测已掌握集、困难集及独立测评集。
