# AlphaZero from Scratch · 从零手搓 AlphaZero

**[中文](#中文) | [English](#english)**

> 🎬 **视频课 / Video course:** _即将上线 / Coming soon_ — `[链接待补充 / link to be added]`

---

<a id="中文"></a>
# 🇨🇳 中文

## 这是什么？

这是配套视频课《从零手搓 AlphaZero》的示范代码。整个项目**不依赖任何现成的强化学习框架**，只用 `numpy` 和 `PyTorch`，从围棋规则开始，一步步实现：

1. 围棋规则引擎（提子、禁入点、打劫、真眼、数子判胜负）
2. 蒙特卡洛树搜索（MCTS + PUCT）
3. 策略-价值双头残差神经网络
4. 自对弈 → 生成训练数据 → 训练网络 的闭环
5. 一个可选的 pygame 图形界面

为了让大家能在普通笔记本上跑起来、看得见效果，默认使用 **5×5 小棋盘**。规则和算法与大棋盘完全一致，只需修改一个常量即可放大。

## 你会学到什么

| 主题 | 对应位置 |
|---|---|
| 围棋规则如何用代码精确表达（气、群、提子、劫、自杀禁手、真眼） | `goGame.py` → `GoGame` |
| 为什么把棋盘编码成 3 个平面，而不是直接输入 +1/-1/0 | `Alphazero.py` → `encode_state`（含脚注①） |
| 残差网络、策略头、价值头的结构与作用 | `Alphazero.py` → `ResidualBlock`, `PolicyValueNet` |
| MCTS 的四个步骤：选择、扩展、评估、反向传播 | `Alphazero.py` → `MCTSearch.search`, `Node` |
| PUCT 公式：探索与利用如何平衡 | `Node.puct_score` |
| Dirichlet 噪声为什么只在自对弈时加入 | `Node.puct_score` |
| 访问次数 → 策略训练目标；对局胜负 → 价值训练目标 | `Training_data_container`, `self_play` |
| 经验回放队列与训练循环 | `PolicyValueNet.train_epoch` |
| 搜索树复用（走一步之后不丢掉已经算过的子树） | `MCTSearch.advance_root` |

## 项目结构

```
.
├── Alphazero.py          # 核心：神经网络、MCTS、自对弈、训练、人机对弈
├── goGame.py             # 围棋规则引擎 + 文字界面（可独立运行，对手是随机走子）
└── pyGame_interface.py   # 可选：pygame 棋盘显示与鼠标点击输入
```

## 快速开始

**环境要求**：Python 3.9+

```bash
pip install numpy torch pygame
```

**1. 先熟悉规则引擎**（人 vs 随机走子的 AI，文字界面）

```bash
python goGame.py
```

输入坐标如 `A1`、`3B`；输入 `Q` 弃权，输入 `E` 结束棋局。

**2. 运行 AlphaZero**

```bash
python Alphazero.py
```

文件末尾的入口默认调用 `test()`，即用**未训练**的网络直接对弈，方便你观察 MCTS 本身的效果。
想体验完整的"自对弈 → 训练 → 对弈"流程，把最后一行的 `test()` 改成 `main()` 即可。

## 关键参数（`Alphazero.py` 开头）

| 参数 | 默认值 | 含义 |
|---|---|---|
| `BOARD_SIZE` | 5 | 棋盘大小，网络规模和批大小会自动随之调整 |
| `NUM_SEARCHES_TRAIN` | 4·N² | 自对弈时每步搜索次数 |
| `NUM_SEARCHES_PLAY` | 10 × 训练搜索次数 | 对弈时每步搜索次数（越多越强、越慢） |
| `CPUCT` | 1.4 | 探索强度 |
| `LEARNING_RATE` / `WEIGHT_DECAY` | 1e-3 / 1e-4 | Adam 优化器参数 |
| `SELF_PLAY_TIMES` | 2 | 自对弈局数（教学演示用，正式训练请调大） |
| `AI_PLAYS` | 1 | AI 执黑（1）或执白（-1） |
| `WANT_TO_WIN` | 1 | 设为 -1 则让 AI 以"输棋"为目标训练——这是一个检验训练管线是否真正起作用的小技巧 |

## 设计说明（讲课时会展开）

- **统一视角编码**：输入始终站在"当前走子方"的角度（我的子 / 对手的子 / 轮到谁），黑白共用同一套网络权重。
- **网络规模随棋盘自适应**：棋盘 ≤ 13 路用 128 通道 × 10 个残差块，更大则用 256 × 20。
- **损失函数**：价值头用 MSE，策略头用 KL 散度，两者相加。
- **只有无子可下时才弃权**：简化搜索空间，避免无意义的弃权分支。
- **向量化 PUCT**：`puct_score` 是 `old_puct_score`（for 循环版）的张量化改写，两个版本同时保留，方便对照学习。
- **防止死循环**：自对弈单局超过 500 手会被强制终止并重开，避免打劫循环拖垮训练。
- **数据量控制**：经验回放队列长度限制为 `N²×100`，每条数据平均复用约 1.5 次。

## 已知限制 & 课后练习

这是教学用的最小实现，有意保留了一些可以改进的地方，欢迎当作练习：

1. **保存 / 加载模型权重**（`torch.save` / `load_state_dict`），让训练可以断点续训
2. **把 `pyGame_interface.py` 接入 `Alphazero.py`**，用鼠标和 AI 对弈
3. **批量神经网络推理**：目前每个叶节点单独推理一次，可以改成批处理或并行自对弈
4. **用向量化掩码替换 `expand` 中的 for 循环**（代码里已用 ××× 标注）
5. **增加更多历史局面平面**，让网络"看到"打劫的上下文
6. **评估模块**：让新旧网络互相对弈，只保留胜率更高的版本
7. **数据增强**：利用棋盘的 8 种旋转 / 翻转对称性，把每条数据扩充 8 倍

## 常见问题

**Q：训练多久能看到效果？**
5×5 棋盘上，增加 `SELF_PLAY_TIMES` 并配合 GPU，几百局自对弈后就能明显感觉到差别。默认值只是为了让演示能快速跑完。

**Q：没有 GPU 能跑吗？**
可以。代码会自动检测并回退到 CPU，5×5 棋盘完全可行。

**Q：这和 DeepMind 的原版有什么区别？**
算法骨架一致（MCTS + 策略价值网络 + 自对弈），但规模小得多，规则也做了简化（如数子规则、简单劫判定）。目的是"看懂每一行"，而不是复现其算力。

## 关于作者 & 交流

课程内容和代码由我独立设计与实现，从规则引擎到训练闭环都是手写。如果你在学习过程中有问题、发现了 bug，或者想聊聊 AI 工程相关的话题，欢迎联系：

- 📧 Email：`[你的邮箱]`
- 💼 LinkedIn：`[你的 LinkedIn]`
- 🐙 GitHub：`[你的 GitHub 主页]`

---

<a id="english"></a>
# 🇬🇧 English

## What is this?

This repository is the companion code for the video course **"Building AlphaZero from Scratch."** It uses **no off-the-shelf reinforcement-learning framework**. Just `numpy` and `PyTorch`, starting from the rules of Go and building up:

1. A Go rules engine (captures, illegal moves, ko, true eyes, scoring)
2. Monte Carlo Tree Search (MCTS with PUCT)
3. A residual network with separate policy and value heads
4. The full loop: self-play → training data → network training
5. An optional pygame GUI

So that everything runs on an ordinary laptop and you can actually see it learn, the default board is a **5×5**. The rules and algorithms are identical for larger boards. Change one constant to scale up.

## What you will learn

| Topic | Where to look |
|---|---|
| Expressing Go rules precisely in code (liberties, groups, captures, ko, suicide, true eyes) | `goGame.py` → `GoGame` |
| Why the board is encoded as 3 feature planes instead of raw +1/-1/0 | `Alphazero.py` → `encode_state` (see footnote ①) |
| Residual blocks, policy head, value head | `Alphazero.py` → `ResidualBlock`, `PolicyValueNet` |
| The four MCTS phases: select, expand, evaluate, backpropagate | `Alphazero.py` → `MCTSearch.search`, `Node` |
| The PUCT formula and the exploration/exploitation trade-off | `Node.puct_score` |
| Why Dirichlet noise is only added during self-play | `Node.puct_score` |
| Visit counts → policy target; game result → value target | `Training_data_container`, `self_play` |
| Replay buffer and the training loop | `PolicyValueNet.train_epoch` |
| Search-tree reuse between moves | `MCTSearch.advance_root` |

## Project structure

```
.
├── Alphazero.py          # Core: network, MCTS, self-play, training, human-vs-AI play
├── goGame.py             # Go rules engine + text UI (runs standalone vs. a random player)
└── pyGame_interface.py   # Optional: pygame board rendering and mouse input
```

## Quick start

**Requirements:** Python 3.9+

```bash
pip install numpy torch pygame
```

**1. Get familiar with the rules engine** (you vs. a random-move bot, text UI)

```bash
python goGame.py
```

Enter coordinates like `A1` or `3B`; `Q` passes, `E` ends the game.

**2. Run AlphaZero**

```bash
python Alphazero.py
```

By default the entry point calls `test()`, which plays against an **untrained** network so you can observe what MCTS alone contributes.
To run the full "self-play → train → play" pipeline, change `test()` to `main()` on the last line.

## Key parameters (top of `Alphazero.py`)

| Parameter | Default | Meaning |
|---|---|---|
| `BOARD_SIZE` | 5 | Board size; network size and batch size adapt automatically |
| `NUM_SEARCHES_TRAIN` | 4·N² | MCTS simulations per move during self-play |
| `NUM_SEARCHES_PLAY` | 10 × training searches | Simulations per move when playing (stronger but slower) |
| `CPUCT` | 1.4 | Exploration strength |
| `LEARNING_RATE` / `WEIGHT_DECAY` | 1e-3 / 1e-4 | Adam optimiser settings |
| `SELF_PLAY_TIMES` | 2 | Number of self-play games (a demo value; increase for real training) |
| `AI_PLAYS` | 1 | AI plays black (1) or white (-1) |
| `WANT_TO_WIN` | 1 | Set to -1 to train the AI to *lose*, a quick sanity check that the training pipeline really changes behaviour |

## Design notes (expanded in the videos)

- **Perspective-normalised input:** the network always sees the board from the side-to-move's point of view (my stones / opponent's stones / who moves), so black and white share the same weights.
- **Network scales with board size:** 128 channels × 10 residual blocks for boards up to 13×13; 256 × 20 beyond that.
- **Loss:** MSE for the value head plus KL divergence for the policy head.
- **Pass only when there is no legal move:** keeps the search space compact and avoids pointless pass branches.
- **Vectorised PUCT:** `puct_score` is a tensorised rewrite of the loop-based `old_puct_score`. Both are kept side by side for comparison.
- **Runaway-game guard:** a self-play game exceeding 500 moves is discarded and restarted, so ko cycles cannot stall training.
- **Bounded data:** the replay buffer is capped at `N²×100` entries, with each sample reused about 1.5 times on average.

## Known limitations & exercises

This is a deliberately minimal teaching implementation. The gaps below are good practice problems:

1. **Save / load model weights** (`torch.save` / `load_state_dict`) so training can resume
2. **Wire `pyGame_interface.py` into `Alphazero.py`** to play against the AI with a mouse
3. **Batch the neural-network inference**: currently one forward pass per leaf; try batching or parallel self-play
4. **Replace the loop in `expand` with a vectorised legal-move mask** (marked with ××× in the code)
5. **Add history planes** so the network can see ko context
6. **Add an evaluation step**: pit the new network against the previous one and keep the winner
7. **Data augmentation**: use the 8 rotations/reflections of the board to multiply each sample by 8

## FAQ

**How long until I see it improve?**
On 5×5, raising `SELF_PLAY_TIMES` and using a GPU, the difference is noticeable after a few hundred self-play games. The defaults are only meant to let the demo finish quickly.

**Can I run it without a GPU?**
Yes. The code detects CUDA and falls back to CPU; 5×5 is perfectly feasible.

**How does this differ from DeepMind's original?**
Same skeleton (MCTS + policy/value network + self-play) at a much smaller scale, with simplified rules (area-style scoring, simple ko detection). The goal is to understand every line, not to match their compute budget.

## About the author & getting in touch

The course material and all of the code were designed and implemented by me, from the rules engine through to the training loop. If you have questions, spot a bug, or just want to talk AI engineering, feel free to reach out:

- 📧 Email: `[your email]`
- 💼 LinkedIn: `[your LinkedIn]`
- 🐙 GitHub: `[your GitHub profile]`

---

<sub>Educational project. Built with Python, NumPy, PyTorch and pygame. · 教学项目，使用 Python、NumPy、PyTorch 和 pygame 构建。</sub>
