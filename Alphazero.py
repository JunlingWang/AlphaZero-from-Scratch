#mctsModule
# MCTS 模块：AlphaZero 的神经网络、蒙特卡洛树搜索、自对弈与训练
# MCTS module: AlphaZero's neural network, Monte Carlo Tree Search, self-play and training

import math
import copy
import numpy as np
import random
import goGame as gg
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque

BOARD_SIZE = 5
AI_PLAYS = 1 # -1，AI执白；1，AI执黑 / -1: AI plays white; 1: AI plays black
NUM_SEARCHES_TRAIN = 4*BOARD_SIZE*BOARD_SIZE # 训练时每步棋搜索的次数 / Number of MCTS searches per move during training
NUM_SEARCHES_PLAY = 10*NUM_SEARCHES_TRAIN # 对弈时每步棋搜索的次数 / Number of MCTS searches per move during play
DISPLAY_INTERVAL = 20 # 每搜索多少次打印一次状态 / Print progress every this many searches
CPUCT = 1.4 # 控制探索强度的常数 / Constant controlling the strength of exploration
LEARNING_RATE = 0.001 # 学习率 / Learning rate
WEIGHT_DECAY = 0.0001 # 权重衰减（L2正则化）/ Weight decay (L2 regularisation)
SELF_PLAY_TIMES = 2 # 自对弈次数（用来生成训练数据）/ Number of self-play games (used to generate training data)
WANT_TO_WIN = 1 # 1 为想赢， -1 为想输，用于观察训练效果 / 1: train to win, -1: train to lose, to checking if training works
PASS_CODE = np.array([-1, -1], dtype=int) # 用(-1,-1)坐标表示弃权，数据类型np.array / Pass is encoded as coordinate (-1,-1), stored as an np.array
END_CODE = np.array([88, 88], dtype=int) # 结束码 / End-of-game code

# 动态调整BATCH_SIZE
# Adjust BATCH_SIZE dynamically according to board size
if BOARD_SIZE < 6:
    BATCH_SIZE = 4
elif BOARD_SIZE < 10:
    BATCH_SIZE = 16
elif BOARD_SIZE < 14:
    BATCH_SIZE = 32
else:
    BATCH_SIZE = 64
    
self_play_on = False # 是否自对弈（程序会有不同处理）/ Whether self-play is active (the program behaves differently)
# ------------- device ----------------
# 有GPU用GPU，否则用CPU / Use the GPU if available, otherwise the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------- state encoder ----------
# ------------- 状态编码器 -------------

# 为什么分成三个平面，脚注① 
# Why three planes? See footnote ① at the end of this file
def encode_state(game):
    # 将围棋盘面编码成神经网络需要的3个平面
    # 形状：[C, H, W]，其中：
    #   P0：当前玩家的棋子（等于 current_player 的位置为 1，否则为 0）
    #   P1：对手的棋子（等于 -current_player 的位置为 1）
    #   P2：当前玩家指示器（若当前玩家是黑棋 +1，则全 1；若是白棋 -1，则全 0）
    # 注意：棋盘索引方式为 board[y][x]，因此保持 H=W=board_size
    # Encode the Go position into the 3 planes the neural network needs
    # Shape: [C, H, W], where:
    #   P0: the current player's stones (1 where the point equals current_player, else 0)
    #   P1: the opponent's stones (1 where the point equals -current_player)
    #   P2: current-player indicator (all 1s if the current player is black (+1); all 0s if white (-1))
    # Note: the board is indexed as board[y][x], so H = W = board_size
    b = game.board
    cur = game.current_player
    cur_stones = (b == cur).astype(np.float32)
    opp_stones = (b == -cur).astype(np.float32)
    cur_plane = np.ones_like(b, dtype=np.float32) if cur == 1 else np.zeros_like(b, dtype=np.float32)
    planes = np.stack([cur_stones, opp_stones, cur_plane], axis=0)  # [3, BOARD_SIZE, BOARD_SIZE]
    return torch.from_numpy(planes)  # 输出为tensor,[3, BOARD_SIZE, BOARD_SIZE] / Output is a tensor, [3, BOARD_SIZE, BOARD_SIZE]
    
#---------神经网络-------------------------
#---------Neural network-------------------
# 残差块
# Residual block
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual  # 残差连接 / Residual (skip) connection
        return F.relu(out)

# 动态残差网络
# Dynamic residual network (its size adapts to the board size)
class PolicyValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.board_size = BOARD_SIZE

        # 动态调整通道数和残差块数量
        # Adjust the number of channels and residual blocks dynamically
        if BOARD_SIZE <= 13:
            num_channels = 128
            num_blocks = 10
        else:  # 比13x13更大 / Larger than 13x13
            num_channels = 256
            num_blocks = 20

        self.num_channels = num_channels
        self.num_blocks = num_blocks

        self.data_queue = deque(maxlen=BOARD_SIZE * BOARD_SIZE * 100) # 最长数据长度不超过maxlen，超过最大长度会从左侧自动删除 / Length never exceeds maxlen; once full, the oldest items are dropped from the left

        # 输入层
        # Input layer
        self.conv = nn.Conv2d(3, num_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(num_channels)

        # 残差块堆叠
        # Stack of residual blocks
        self.res_blocks = nn.Sequential(*[ResidualBlock(num_channels) for _ in range(num_blocks)])

        # 策略头
        # Policy head
        self.p_conv = nn.Conv2d(num_channels, 2, kernel_size=1)
        self.p_bn = nn.BatchNorm2d(2)
        self.p_fc = nn.Linear(2 * BOARD_SIZE * BOARD_SIZE, BOARD_SIZE * BOARD_SIZE + 1)  # +1 for pass

        # 价值头
        # Value head
        self.v_conv = nn.Conv2d(num_channels, 1, kernel_size=1)
        self.v_bn = nn.BatchNorm2d(1)
        self.v_fc1 = nn.Linear(BOARD_SIZE * BOARD_SIZE, 64)
        self.v_fc2 = nn.Linear(64, 1)

        self.optimiser = torch.optim.Adam(self.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        # 网络结构：
        # 1. 输入层 → 初始卷积层（Conv + BN + ReLU）
        # 2. 残差块堆叠（Residual Blocks）
        # 3. 分头：策略头 + 价值头
        # Network structure:
        # 1. Input layer → initial convolution (Conv + BN + ReLU)
        # 2. Stack of residual blocks
        # 3. Two heads: policy head + value head

    # 前向传播：输入局面，输出（走法logits，局面价值）
    # Forward pass: takes a position, returns (move logits, position value)
    def forward(self, x):
        # 主干
        # Backbone
        x = F.relu(self.bn(self.conv(x)))
        x = self.res_blocks(x)

        # 策略头
        # Policy head
        p = F.relu(self.p_bn(self.p_conv(x)))
        p = p.view(p.size(0), -1)
        p = self.p_fc(p)

        # 价值头
        # Value head
        v = F.relu(self.v_bn(self.v_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.v_fc1(v))
        v = torch.tanh(self.v_fc2(v))  # [-1, 1]

        return p, v.squeeze(-1)

    # 一步训练
    # One round of training
    def train_epoch(self, data_list):
        self.data_queue.extend(data_list)    # 从右侧延长data_queue，超过最大长度会从左侧自动删除 / Extend data_queue on the right; once over the max length, the oldest items drop off the left
        if len(self.data_queue) < BATCH_SIZE:
            return None
        
        num_steps = int((1.5*BOARD_SIZE*BOARD_SIZE)/BATCH_SIZE) # 训练的次数，让每条数据平均使用1.5次 / Number of training steps, so each sample is used about 1.5 times on average
        for i in range(num_steps):
            batch = random.sample(self.data_queue, BATCH_SIZE) # 随机抽取，可跨步骤重复，历史数据有利于模型稳定性 / Random sampling; samples may repeat across steps, and older data helps keep the model stable
            # stack, 由tensor组成更高阶的tensor
            # stack: combines tensors into a higher-order tensor
            states = torch.stack([container.game_tensor for container in batch], dim=0).to(device)   # [BATCH_SIZE,3,BOARD_SIZE,BOARD_SIZE]
            target_policy = torch.stack([container.target_policy_tensor for container in batch], dim=0).to(device)  # [BATCH_SIZE, BOARD_SIZE * BOARD_SIZE + 1]
            target_v = torch.tensor([container.target_value for container in batch], dtype=torch.float32, device=device)  # [BATCH_SIZE]

            self.train() # 设定为训练模式 / Switch to training mode
            logits, v = self(states)
            value_loss = F.mse_loss(v, target_v) # 价值损失：均方误差 / Value loss: mean squared error
            policy_loss = F.kl_div(F.log_softmax(logits, dim=-1), target_policy, reduction="batchmean") # 策略损失：KL散度 / Policy loss: KL divergence
            loss = value_loss + policy_loss

            self.optimiser.zero_grad()
            loss.backward()
            self.optimiser.step()
            print(f"训练{i}次")
            
        return 
#---------神经网络结束-------------------------
#---------End of neural network----------------

# 搜索树节点类-------------------------------------------
# Search-tree node class---------------------------------
class Node:
    def __init__(self, game, prior=0.0, parent=None, move=PASS_CODE):
        self.game_state = copy.deepcopy(game) # 这是本节点所代表的游戏状态，deep copy可以让模拟不会影响主游戏状态 / The game state this node represents; the deep copy keeps simulations from affecting the main game state
        self.board = self.game_state.board # game是GoGame类的一个对象，board是这个类的一个attribute / game is a GoGame object, and board is an attribute of that class
        self.parent = parent # 父节点 / Parent node
        self.move = move  # np.array([row, col])， move=move， 形成本盘面的最后一步棋的位置 / np.array([row, col]); the position of the last move that produced this board
        self.children = []    # list，元素为Node对象，称作child / A list of Node objects, called children
        self.prior = prior # 本Node的prior值（先验），是一个小于1的实数 / This node's prior probability, a real number less than 1
        self.visit_count = 0 # 累积的访问次数 / Accumulated visit count
        self.value_sum = 0.0 # 累积的奖励值 / Accumulated reward value
        self.is_expanded = False # 是否已展开子节点 / Whether the children have been expanded
    
    # 是否是终局节点
    # Whether this is a terminal node
    def is_terminal(self):
        if self.game_state.num_no_move >= 2: # 如果连续两个玩家都弃权，棋局结束，本节点是终局点 / If both players pass consecutively, the game is over and this node is terminal
            return True
        else:
            return False
        
    # （赢的-输的）/总共玩了几盘， 返回值可正可负   
    # (wins - losses) / total games played; the return value can be positive or negative
    def q_value(self):
        if self.visit_count == 0: # 防止0做分母 / Avoid division by zero
            return 0.0 
        else:
            return self.value_sum / self.visit_count
        
    # 计算价值（v）与策略（p）
    # Compute the value (v) and the policy (p)
    @torch.no_grad() # 只做推理，自对弈是生成数据的过程，不需要保存梯度 / Inference only; self-play just generates data, so gradients need not be stored
    def calc_p_v(self, p_v_net):
        game = self.game_state
        x = encode_state(game).unsqueeze(0).to(device)  # [1,3,H,W]
        logits, v = p_v_net(x)
        p = F.softmax(logits, dim=-1).squeeze(0)             # [N*N+1]
        return p.detach().cpu().numpy(), float(v.item())
    
    # 旧版PUCT评分（for循环实现），保留以便与向量化版本对照
    # Old PUCT score (loop-based), kept for comparison with the vectorised version
    def old_puct_score(self, cpuct=CPUCT):
        # 计算当前节点下每个子节点的PUCT评分，用于MCTS选择
        # cpuct (float): 控制探索强度的常数
        # 输出: out (list of tuples): [(child_node, score), ...]
        #       每个元组包含子节点对象和对应的PUCT评分
        # Compute the PUCT score of every child of this node, used for MCTS selection
        # cpuct (float): constant controlling the strength of exploration
        # Output: out (list of tuples): [(child_node, score), ...]
        #         each tuple holds a child node object and its PUCT score
        sqrt_Np = math.sqrt(max(1, self.visit_count))
        out = []
        
        # 生成噪声
        # Generate noise
        if self_play_on:
            alpha = 0.03   # Dirichlet 分布参数，棋盘越大可以设得更小 / Dirichlet distribution parameter; can be set smaller for larger boards
            epsilon = 0.25 # 噪声占比 / Fraction of noise mixed in
            # 生成 Dirichlet 噪声
            # Generate Dirichlet noise
            noise = np.random.dirichlet([alpha] * len(self.children))

        else:
            epsilon = 0.0 # 噪声占比 / Fraction of noise mixed in
            noise = np.zeros(len(self.children))
#         
#         for i in range(len(self.children)):
#             new_prob = (1 - epsilon) * self.children[i].prior + epsilon * noise[i]
        
        # 把 noise 混入 priors
        # Mix the noise into the priors
        for child, n in zip(self.children, noise):
            new_prob = (1 - epsilon) * child.prior + epsilon * n
            
            U = cpuct * new_prob * (sqrt_Np / (1 + child.visit_count)) # 探索 (Exploration)
            Q = child.q_value() # 利用 (Exploitation),本节点的value价值分是用来评价上一步走得好不好的 / Exploitation: this node's value score evaluates how good the previous move was
            out.append((child, Q + U)) 
        return out # 返回一个列表，其元素为tuple，tuple的元素为child node对象和putc分数 / Returns a list of tuples; each tuple holds a child node object and its PUCT score

    # 张量化计算puct分数，避免使用for循环
    # Compute PUCT scores with tensors, avoiding a for loop
    def puct_score(self, cpuct=CPUCT):
        # 收集子节点属性到 tensor
        # Gather the children's attributes into tensors
        priors = torch.tensor([c.prior for c in self.children], device=device)
        visits = torch.tensor([c.visit_count for c in self.children], dtype=torch.float32, device=device)
        values = torch.tensor(
            [0.0 if c.visit_count == 0 else c.value_sum / c.visit_count for c in self.children],
            dtype=torch.float32, device=device
        )
        
        # 生成噪声
        # Generate noise
        if self_play_on:
            alpha = 0.03   # Dirichlet 分布参数，棋盘越大可以设得更小 / Dirichlet distribution parameter; can be set smaller for larger boards
            epsilon = 0.25 # 噪声占比 / Fraction of noise mixed in
            # 生成 Dirichlet 噪声
            # Generate Dirichlet noise
            noise = np.random.dirichlet([alpha] * len(self.children))

        else:
            epsilon = 0.0 # 噪声占比 / Fraction of noise mixed in
            noise = np.zeros(len(self.children))
            
        # 向量化计算
        # Vectorised computation
        sqrt_Np = math.sqrt(self.visit_count + 1e-8)
        new_probs = (1 - epsilon) * priors + epsilon * noise
        U = cpuct * new_probs * (sqrt_Np / (1.0 + visits))
        scores = values + U  # Q + U

        # 返回 (child, 分数) 对
        # Return (child, score) pairs
        return list(zip(self.children, scores.tolist()))


    # 本函数的作用：
    # 1. 把当前节点标记为已展开。
    # 2. 为所有合法落子（如需要还包括“弃手”）创建子节点。
    # 3. 每个子节点都保存该落子后的新棋局状态和一个归一化的先验概率。
    # 4. 这些子节点随后被连接到搜索树中的当前节点上。
    # What this function does:
    # 1. Marks the current node as expanded.
    # 2. Creates a child node for every legal move (including a pass if needed).
    # 3. Each child stores the new game state after that move and a normalised prior probability.
    # 4. These children are then attached to the current node in the search tree.
    def expand(self, policy_probs, legal_moves):
        # policy_probs 是一个一维 numpy 数组，长度为 N*N + 1（最后一个位置表示弃权）
        # legal_moves 是 np array 落子点的列表，可以为空。如果为空则添加“弃权”
        # policy_probs is a 1-D numpy array of length N*N + 1 (the last slot means pass)
        # legal_moves is a list of np-array move points and may be empty. If empty, a "pass" is added
        self.is_expanded = True
        # 只对合法动作（包括弃权）进行先验概率的归一化
        # Normalise the priors over legal actions only (including pass)
        prior_dict = {} # 字典，dictionary / A dictionary
        denominator = 1e-8 # 很小的正数， denominator = 分母 / A tiny positive number; denominator = the normalising divisor
        
        # 用for循环实现的合法掩码，以后可以用向量化运算提高速度×××××××××××××××××××××××
        # Legal-move mask implemented with a for loop; it could later be vectorised for speed ×××××××××××××××××××××××
        for x, y in legal_moves: # 如果legal_moves是空list也没关系，啥也不做 / An empty legal_moves list is fine: nothing happens
            idx = y * BOARD_SIZE + x
            prior = float(policy_probs[idx])
            prior_dict[(x, y)] = prior # 字典（dictionary）的一项，key是落子点，value是prior值 （np.array不能做dict的key）/ One dictionary entry: the key is the move point, the value is the prior (np.array cannot be a dict key)
            denominator += prior

        # 弃权（停步），只在没有合法落子点的时候才弃权
        # Pass: only allowed when there is no legal move
        allow_pass = (len(legal_moves) == 0)
        if allow_pass:
            prior = float(policy_probs[BOARD_SIZE * BOARD_SIZE])  # 最后一个位置作为弃权 / The last slot represents pass
            prior_dict[(-1, -1)] = prior  # (-1, -1) 的意思是弃权 / (-1, -1) means pass
            denominator += prior

        # 建立子节点列表
        # Build the list of child nodes
        for move, prior in prior_dict.items():
            # 执行动作以建立子节点的棋局状态            
            # Play the action to build the child's game state
            child_state = copy.deepcopy(self.game_state)
            if move != (-1, -1):
                move = np.array(move, dtype=int)
                child_state.play_move(move) # 保存落子后的新棋局状态 / Store the new game state after the move
                child_state.num_no_move = 0 # 弃权数归零（因为要求连续弃权两次才终局）/ Reset the pass count (the game ends only after two consecutive passes)
            else:
                # 弃权：增加弃权计数，并切换玩家                
                # Pass: increase the pass count and switch players
                child_state.num_no_move += 1
                
            # 切换当前玩家
            # Switch the current player
            child_state.current_player *= -1
            child_state.step += 1
            prior=prior / denominator # 归一化，分母是所有prior之和，归一化之后所有prior之和为1 / Normalise: the divisor is the sum of all priors, so afterwards they sum to 1
            
            child = Node(child_state, prior, parent=self, move=move) # 建立新的子节点 / Create a new child node
            self.children.append(child) # 把child加到children / Add the child to children
    
    # 反向传播：把模拟结果沿路径传回根节点
    # Backpropagation: send the simulation result back up the path to the root
    def backpropagate(self, root_node, who_wins): # value 就是谁赢了的意思，玩家1赢了value就是1，-1赢了就是-1 / "value" here means who wins: 1 if player 1 wins, -1 if player -1 wins
        node = self # 不是copy / Not a copy
        stop = False
        while (node is not None) and (not stop): # 一直上溯到根节点循环终止 / Loop up the tree until the root, then terminate
            node.visit_count += 1 # 对node的赋值会传给self / Updating node also updates self
            new_value = -node.game_state.current_player*who_wins
            node.value_sum += new_value
            # 如果当前玩家赢了，右侧为正，要给上一步扣分
            # 如果当前玩家输了，右侧为负，要给上一步加分
            # 所以有一个负号
            # If the current player wins, the right-hand side is positive, and the previous move should be penalised
            # If the current player loses, the right-hand side is negative, and the previous move should be rewarded
            # That is why there is a minus sign
            if node.game_state.step == root_node.game_state.step:
#                 print(f"回传到底，node的父母节点为{node.parent}")
                stop = True
            node = node.parent # 上溯父母节点 / Move up to the parent node
#---Node类结束--------------------------------------------------------------------
#---End of Node class-------------------------------------------------------------

#--蒙特卡洛树搜索-----------
#--Monte Carlo Tree Search--
class MCTSearch:
    def __init__(self, p_v_net):
        self.p_v_net = p_v_net # 策略-价值网络 / The policy-value network

                
    # 从起始节点出发做MCTS搜索，返回最佳落子
    # Run MCTS from the start node and return the best move
    def search(self, start_node, num_searches=NUM_SEARCHES_TRAIN):
        if self_play_on:
            num_searches = NUM_SEARCHES_TRAIN # 训练的推理步数较少 / Training uses fewer search steps
        else:
            num_searches = NUM_SEARCHES_PLAY # 推理和对弈中搜索步数更多 / Inference and play use more search steps

        for i in range(num_searches):
            if i % DISPLAY_INTERVAL == 0 and self_play_on == False:      # 能被DISPLAY_INTERVAL整除 / Divisible by DISPLAY_INTERVAL
                print(f"搜索 {i}/{num_searches}")
                
            node = start_node
            # 选择
            # Selection
            while node.is_expanded:
                scored = node.puct_score() # 返回一个列表，其元素为tuple，tuple的元素为child node对象和putc分数 / Returns a list of tuples; each tuple holds a child node object and its PUCT score
                node = max(scored, key=lambda element_tuple: element_tuple[1])[0] # 选择PUBC分数最高的作为新的node，继续往下找 / Pick the child with the highest PUCT score as the new node and keep descending

            # 计算v p，拓展
            # Compute v and p, then expand
            if not node.is_terminal():
                p_leaf, v_leaf = node.calc_p_v(self.p_v_net)
                legal_list = node.game_state.get_candidates() # np array list
                node.expand(p_leaf, legal_list)
                who_likely_wins = -node.game_state.current_player*v_leaf # 当前该白棋走（-1），v_leaf为负，则白棋可能赢（-1）/ If it is white's turn (-1) and v_leaf is negative, white (-1) is likely to win
            else:
                who_likely_wins = node.game_state.who_wins() # 黑棋（1）赢，value为正，白（-1）赢，value为负 / If black (1) wins, the value is positive; if white (-1) wins, it is negative
                           
            #反向传播
            # Backpropagation
            node.backpropagate(start_node, who_likely_wins)
            
        if self_play_on:
            # 按访问次数大小分布随机抽取最优解
            # Sample the move at random, weighted by visit counts
            visit_counts = np.array([child.visit_count for child in start_node.children], dtype=np.float32)
            visit_probs = visit_counts / np.sum(visit_counts)
            best_node = np.random.choice(start_node.children, p=visit_probs)
            best_move = best_node.move 
        else:
            # 把访问次数最多的子节点作为最优解
            # Take the most-visited child as the best move
            best_node = max(start_node.children, key=lambda child: child.visit_count)
            best_move = best_node.move

            # 自对弈时不打印，以免影响运行速度
            # Don't print during self-play, so as not to slow it down
            print("MCTS完成")
            print(best_move)
            print(best_node.prior)
            print(gg.get_point_str(best_move))
            
        return best_move # 返回棋步 / Return the move


    # 复用搜索树：走棋后，把新盘面对应的子树作为新的根节点
    # Reuse the search tree: after a move, make the matching subtree the new root
    def advance_root(self, root_node, move):
        # 复用，把走棋后的盘面作为新的根节点
        # 1) 检查有没有和这步棋一样的子节点
        # Reuse: take the position after the move as the new root node
        # 1) Check whether a child matching this move already exists
        for child in root_node.children:
            if np.array_equal(move, child.move):
                child.parent = None # 反向传播到此为止 / Backpropagation stops here
                new_root = child
                return new_root

        # 2) 如果没有找到匹配的子节点 (例如，人类走了一步没被模拟过的棋)
        #    建立一个新节点并以此作为新的起始节点（root node）
        # 2) If no matching child is found (e.g. the human played a move that was never simulated),
        #    create a new node and use it as the new starting node (root node)
        new_state = copy.deepcopy(root_node.game_state)
        if np.array_equal(move, PASS_CODE):
            new_state.num_no_move += 1
        else:
            new_state.num_no_move = 0
            new_state.play_move(move)
            
        new_state.current_player *= -1
        new_root = Node(new_state, parent=None, move=move)
        return new_root
    
#----训练数据容器类--------------------------------------------------------    
#----Training-data container class-----------------------------------------
class Training_data_container:
    # 构造策略训练目标
    # Build the policy training target
    def get_policy_target(self, node):
        # 根据节点的访问次数构建一个策略（policy）的目标，数据结构为 tensor ，长度为 BOARD_SIZE*BOARD_SIZE+1
        # 适用于 node.children 是子节点对象列表的情况
        # Build a policy target from the node's visit counts, as a tensor of length BOARD_SIZE*BOARD_SIZE+1
        # Applies when node.children is a list of child node objects
        
        policy_target_tensor = torch.zeros(BOARD_SIZE * BOARD_SIZE + 1, dtype=torch.float32)

        if not node.children: # 如果children列表为空 / If the children list is empty
            # only pass is possible
            # 只能弃权
            policy_target_tensor[-1] = 1.0
            return policy_target_tensor

        child_visit_counts = torch.tensor([child.visit_count for child in node.children], dtype=torch.float32)
        child_visit_probs = child_visit_counts / (node.visit_count + 1e-8) # 归一化 / Normalise
        probs_sum = child_visit_probs.sum().item()   # .item() 转成 Python float,然后求和 / .item() converts to a Python float, then sum
#         if abs(probs_sum - 1.0) > 0.01:   # 大于容差就算不相等
#             print(f"归一化失败: {probs_sum}")
#         else:
#             print(f"归一化成功: {probs_sum}")
#             
        for child_prob, child in zip(child_visit_probs, node.children):
            move = child.move  # child.move = (x, y)
            if move is PASS_CODE:
                policy_target_tensor[-1] = child_prob
            else:
                x, y = move
                policy_target_tensor[y * BOARD_SIZE + x] = child_prob

        return policy_target_tensor # 1 阶张量 / A rank-1 tensor

    def __init__(self, node, target_value=0):
        self.game_tensor = encode_state(node.game_state) #tensor,[3, BOARD_SIZE, BOARD_SIZE]
        self.target_policy_tensor = self.get_policy_target(node) # 策略目标 / Policy target
        self.target_value = target_value # 1或-1 / 1 or -1
        self.player = node.game_state.current_player # 这一步的走子方 / The player to move at this position
    
#------------------------------------------------------------
# 获取下一步棋：AI搜索或键盘输入
# Get the next move: AI search or keyboard input
def get_input(node, mcts):
    if node.game_state.current_player == AI_PLAYS or self_play_on: # 模型输入 / Model (AI) input
        new_point = mcts.search(node)
    else: # 键盘输入 / Keyboard input
        print("请输入一个坐标 (例如 A0, 12B, c10)，输入Q弃权，输入E结束棋局: ")
        illegal_move = True
        while illegal_move:
            move_str = input()
            new_point = gg.get_point(move_str)
            if new_point is None: # 无效输入字符 / Invalid input string
                print("无效字符，请再次输入：")
            elif np.array_equal(new_point, PASS_CODE) or np.array_equal(new_point, END_CODE):
                return new_point
            else:
                x, y = new_point
                if node.game_state.is_valid_move(x, y):
                    illegal_move = False
                else:
                    print("禁着点，请再次输入：")

    return new_point

#----self_play自对弈-----------------------------------------
#----self_play-----------------------------------------------
# 自对弈的目的是为了生成训练数据
# The purpose of self-play is to generate training data
def self_play(network):
    global self_play_on
    self_play_on = True # 切换到自对弈模式 / Switch to self-play mode
    
    play_once_more = True
    while play_once_more == True:
        play_once_more = False    
        game = gg.GoGame(BOARD_SIZE)
        root_node = Node(game, parent=None, move=PASS_CODE)
        mcts = MCTSearch(network)
        training_data_list = [] # 训练数据列表 / List of training data
    #     stop_hand_number = BOARD_SIZE*BOARD_SIZE
        
        # 一盘对局
        # One game
        hand = 0
        while True: # 避免形成循环无结束对局 / Guard against endless looping games
            if hand >= 500:
                print("Self play 强行终止死循环")
                play_once_more = True # 对局无效重新开启新棋局 / The game is invalid; start a new one
                break
            
            new_point = get_input(root_node, mcts) #
            if np.array_equal(new_point, PASS_CODE):
                game.num_no_move += 1
                if game.num_no_move >= 2: 
                    print("Self play GAME OVER")
                    break 
            else:
                game.num_no_move = 0
                game.play_move(new_point)
                
            game.step += 1
            game.current_player *= -1
            
            training_data_entry = Training_data_container(root_node)
            training_data_list.append(training_data_entry)
            
            root_node = mcts.advance_root(root_node, new_point)
            
            hand += 1
    
    # 获得有效对局，给训练数据赋值
    # We now have a valid game; assign the value targets to the training data
    who_wins = game.who_wins() # 谁嬴了，1或-1 / Who won: 1 or -1
    
    for data_entry in training_data_list:
        data_entry.target_value = -int(data_entry.player*who_wins)*WANT_TO_WIN 
    # 黑棋赢，价值为1；白棋赢，价值为-1
    # 当前玩家赢，应该给上一步parent node扣分
    # 如果WANT_TO_WIN 为-1,则是以输棋为目标进行训练
    # Black wins: value 1; white wins: value -1
    # If the current player wins, the previous (parent) node should be penalised
    # If WANT_TO_WIN is -1, training aims at losing the game

    
    self_play_on = False # 关闭自对弈模式 / Switch self-play mode off
    return training_data_list
#--------------------------------------

#--------------------------------------
# 人机对弈（或观看AI对弈）
# Play a game (human vs AI)
def play(network):
    game = gg.GoGame(BOARD_SIZE)
    root_node = Node(game, parent=None, move=PASS_CODE)
    mcts = MCTSearch(network)
    while True:
        gg.print_board(root_node.game_state)
        new_point = get_input(root_node, mcts) #
        if np.array_equal(new_point, PASS_CODE):
            game.num_no_move += 1
            print(f"{game.current_player} 弃权一步")
            if game.num_no_move >= 2: 
                print("GAME OVER")
                break
        elif np.array_equal(new_point, END_CODE):
            print ("GAME OVER")
            break
            
        else:
            game.num_no_move = 0
            game.play_move(new_point)
            
        game.step += 1
        game.current_player *= -1
        root_node = mcts.advance_root(root_node, new_point)
            
    if game.who_wins() == 1:
        print("黑方赢了")
    else:
        print("白方赢了")
#--------------------------------------
# 完整流程：自对弈 → 训练 → 对弈
# Full pipeline: self-play → training → play
def main():
    network = PolicyValueNet().to(device)
    # 自对弈与训练-------------------------------
    # Self-play and training---------------------
    print("开始训练")
    for i in range(SELF_PLAY_TIMES):
        training_data_list = self_play(network) # 自对弈，返回一个list / Self-play; returns a list
        print(f"自对弈{i}/{SELF_PLAY_TIMES}")
        network.train_epoch(training_data_list) # 进行一次训练 / Run one round of training
    print("训练完成，开始对弈")
    # 对弈-----------------------------------
    # Play-----------------------------------
    while True:
        play(network)
        want_play = input("输入y继续下棋，任意其它键退出")
        if want_play == "Y" or want_play == "y":
            pass
        else:
            break

# 测试：不训练，直接用（未训练的）网络对弈
# Test: skip training and play directly with the (untrained) network
def test():
    network = PolicyValueNet().to(device)
    # 对弈-----------------------------------
    # Play-----------------------------------
    while True:
        play(network)
        want_play = input("输入y继续下棋，任意其它键退出")
        if want_play == "Y" or want_play == "y":
            pass
        else:
            break
        
#----------------------------------------
if __name__ == "__main__":
    test()
    
#--------脚注-----------------------
#--------Footnotes------------------

#  ① 
# 为什么要把棋盘编码成三个平面，而不是直接输入原始棋盘：
# - 避免信息混淆：
#   - 原始棋盘一般用 +1 表示黑子，-1 表示白子，0 表示空位。
#   - 如果直接输入，网络要自己去区分三种状态，容易混淆。
#   - 拆成平面后，每个平面都是 0/1 特征，更容易学习。
#
# - 统一视角（始终站在当前玩家角度）：
#   - P0 表示“我”的棋子，P1 表示“对手”的棋子。
#   - 不管是黑方还是白方，输入形式都相同。
#   - 这样学到的策略能通用，不用额外区分颜色。
#
# - 保留当前执子信息：
#   - P2 平面明确表示当前轮到谁下。
#   - 否则棋盘状态可能对称，网络很难知道轮到谁走。
#
# - 有利于卷积网络处理：
#   - CNN 最擅长处理多通道输入（类似 RGB 图片）。
#   - 棋盘分成多个平面，相当于“多通道图像”，方便 CNN 学习空间结构。
#
#  ① (English)
# Why encode the board as three planes instead of feeding in the raw board:
# - Avoids confusing the information:
#   - A raw board usually uses +1 for black, -1 for white and 0 for empty.
#   - Feeding that in directly forces the network to tell three states apart by itself, which is easy to confuse.
#   - Split into planes, every plane is a 0/1 feature, which is easier to learn.
#
# - A unified point of view (always from the current player's side):
#   - P0 holds "my" stones and P1 holds the "opponent's" stones.
#   - The input looks the same whether the player is black or white.
#   - The learned policy therefore generalises, with no need to treat colors separately.
#
# - Keeps the side-to-move information:
#   - The P2 plane states explicitly whose turn it is.
#   - Otherwise board positions can be symmetric, and the network could hardly know who moves next.
#
# - Suits convolutional networks:
#   - CNNs work best with multi-channel input (like RGB images).
#   - Splitting the board into planes makes it a "multi-channel image", helping the CNN learn spatial structure.

# ⓪ ① ② ③ ④ ⑤ ⑥ ⑦ ⑧ ⑨ ⑩ ⑪ ⑫ ⑬ ⑭ ⑮ ⑯ ⑰ ⑱ ⑲ ⑳ ㉑ ㉒ ㉓ ㉔ ㉕ ㉖ ㉗ ㉘ ㉙ ㉚ ㉛ ㉜ ㉝ ㉞ ㉟ ㊱ ㊲ ㊳ ㊴ ㊵ ㊶ ㊷ ㊸ ㊹ ㊺ ㊻ ㊼ ㊽ ㊾ ㊿
