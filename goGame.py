# goGame module
# 围棋游戏模块：规则引擎 + 文字界面 / Go game module: rules engine + text interface

import numpy as np
import copy
import random
import re # 字符串处理 / String processing (regular expressions)

BOARD_SIZE = 4
AI_PLAYS = -1 # 1 = black, -1 = white / 1 = 黑棋，-1 = 白棋
BIAS = 0 # 贴目，一般为3.75 / Komi (compensation points for white), usually 3.75
PASS_CODE = np.array([-1, -1], dtype=int) # 用(-1,-1)坐标表示弃权，数据类型np.array / Pass is encoded as coordinate (-1,-1), stored as an np.array
END_CODE = np.array([88, 88], dtype=int) # 结束码 / End-of-game code


#----围棋类-------------------------------------------------------
#----Go game class / 围棋类-----------------------------------------
class GoGame:
    def __init__(self, board_size=BOARD_SIZE):
        self.board_size = board_size
        self.board = np.zeros((board_size, board_size), dtype=int)
        self.previous_board = None # 上一手之前的盘面，用于打劫判断 / Board before the last move, used for ko detection
        self.current_player = 1 # 1 = black, -1 = white / 1 = 黑棋，-1 = 白棋
        self.candidates = [] # 可下的位置列表 / List of legal positions to play
        self.step = 0 #下到第几步棋了， / Number of moves played so far
        self.num_no_move = 0 # 几个人弃权，等于2棋局结束 / Consecutive passes; the game ends when it reaches 2
        self.black_captures = 0 # 黑棋吃白棋几个子 / Number of white stones captured by black
        self.white_captures = 0 # 白棋吃黑棋几个子 / Number of black stones captured by white
        
    # 找到相邻点
    # Find the orthogonally adjacent points
    def get_neighbors(self, x, y):
        neighbors = []
        for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.board_size and 0 <= ny < self.board_size:
                neighbors.append((nx, ny))
        return neighbors
    
    # 找到斜向相邻点
    # Find the diagonally adjacent points
    def get_half_neighbors(self, x, y):
        half_neighbors = []
        for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.board_size and 0 <= ny < self.board_size:
                half_neighbors.append((nx, ny))
        return half_neighbors

    # 确定一组相邻的棋子
    # Find a connected group of same-colored stones (flood fill with a stack)
    def get_group(self, x, y, color, board_to_check=None):
        if board_to_check is None:
            board_to_check = self.board
        visited = set()
        group = []
        stack = [(x, y)]

        while stack:
            cx, cy = stack.pop()
            if (cx, cy) in visited:
                continue
            visited.add((cx, cy))
            group.append((cx, cy))

            for nx, ny in self.get_neighbors(cx, cy):
                if (nx, ny) not in visited and board_to_check[ny][nx] == color:
                    stack.append((nx, ny))
        return group

    # 确定一组棋子是否有气
    # Check whether a group has at least one liberty (an adjacent empty point)
    def has_liberty(self, group, board_to_check=None):
        if board_to_check is None:
            board_to_check = self.board
        for x, y in group:
            for nx, ny in self.get_neighbors(x, y):
                if board_to_check[ny][nx] == 0:
                    return True
        return False

    # 判断这个点是不是真眼
    # Determine whether this point is a true eye
    def is_true_eye(self, x, y):
        color = self.current_player
        # Step 1: check if it's an eye (all neighbors must be same color)
        # 第一步：判断是否是眼（所有相邻点必须同色）
        neighbors = self.get_neighbors(x, y)
        for nx, ny in neighbors:
            if self.board[ny][nx] != color:
                return False  # not an eye / 不是眼

        # Step 2: check if it's a true eye
        # 第二步：判断是否是真眼
        half_neighbors = self.get_half_neighbors(x, y)
        same_color_half_neighbors = 0
        for nx, ny in half_neighbors:
            if self.board[ny][nx] == color:
                same_color_half_neighbors += 1

        # condition: same_color_half_neighbors >= len(neighbors) - 1
        # 条件：同色斜向相邻点的数量 >= 相邻点数量 - 1
        if same_color_half_neighbors >= len(neighbors) - 1:
            return True
        return False
    
    # 提子（把被吃掉的棋子拿走）
    # Remove captured stones from the board
    def remove_group(self, group, board_to_check=None):
        if board_to_check is None:
            board_to_check = self.board
        for x, y in group:
            board_to_check[y][x] = 0

    # 判断是否是合法的一步棋
    # Check whether a move is legal
    def is_valid_move(self, x, y):
        if not (0 <= x < self.board_size and 0 <= y < self.board_size):
            return False
        
        color = self.current_player
        if self.board[y][x] != 0: # 如果这个位置已经有棋子，不可用 / The point is already occupied, so it is not playable
            return False
        
        if self.has_liberty([(x, y)]): # 只要四个“邻居”有一个空位，就是合法位置 / If any of the (up to) four neighbors is empty, the move is legal
            return True
        
        # deep copy，不影响原棋盘
        # Work on a copy so the real board is not affected
        temp_board = self.board.copy()
        temp_board[y][x] = color

        # 判断能否吃掉对方的子
        # Check whether the move captures any opponent stones
        captured = False
        for nx, ny in self.get_neighbors(x, y):
            if self.board[ny][nx] == -color:
                opp_group = self.get_group(nx, ny, -color, temp_board)
                if not self.has_liberty(opp_group, temp_board):
                    captured = True
                    for ox, oy in opp_group:
                        temp_board[oy][ox] = 0

        # 判断是否自杀(自己没气且没有吃掉对方)
        # Check for suicide (the stone has no liberties and captures nothing)
        temp_group = self.get_group(x, y, color, temp_board)
        has_self_liberty = any(
            temp_board[ny][nx] == 0
            for x1, y1 in temp_group
            for nx, ny in self.get_neighbors(x1, y1)
        )

        if not has_self_liberty and not captured:
            return False
        
        # 判断是否堵真眼
        # Check whether the move fills one of the player's own true eyes
        if self.is_true_eye(x, y):
            return False

        # 判断是否打劫: 不能重复2手之前的盘面
        # Ko check: the move may not recreate the board from two plies ago
        if self.previous_board is not None and np.array_equal(temp_board, self.previous_board):
#             print("Ko")
            return False

        return True
    
    # 获取所有合法落子点
    # Collect all legal moves for the current player
    def get_candidates(self):
        candidates = []
        for y in range(self.board_size):
            for x in range(self.board_size):
                if self.is_valid_move(x, y):
                    candidates.append(np.array([x, y], dtype=int)) # candidates是一个以np array为元素的列表 / candidates is a list whose elements are np arrays
        self.candidates = candidates
        return candidates
    
    
    # 落子：放置棋子并提掉无气的对方棋子
    # Play a move: place the stone and remove opponent groups left without liberties
    def play_move(self, point):
        color = self.current_player
        self.previous_board = self.board.copy()
        x = int(point[0]) 
        y = int(point[1]) 
        self.board[y][x] = color

        for nx, ny in self.get_neighbors(x, y):
            if self.board[ny][nx] == -color:
                opp_group = self.get_group(nx, ny, -color)
                if not self.has_liberty(opp_group):
                    self.remove_group(opp_group)
                    if color == 1:
                        self.black_captures += len(opp_group)
                    else:
                        self.white_captures += len(opp_group)

#         play_point_str = get_point_str(point)
    
    #判断谁赢了
    # Determine who wins (territory + captures, with komi)
    def who_wins(self, board_to_check=None):
        if board_to_check is None:
            board_to_check = self.board

        black_holes = 0
        white_holes = 0
        neutral_holes = 0

        for y in range(self.board_size):
            for x in range(self.board_size):
                if board_to_check[y][x] == 0:  # empty point / 空点
                    neighbors = self.get_neighbors(x, y)
                    neighbor_values = [board_to_check[ny][nx] for nx, ny in neighbors]

                    # Only check if all neighbors exist (edge & corner handled automatically)
                    # 只检查实际存在的相邻点（边和角会被自动处理）
                    if all(v == 1 for v in neighbor_values):
                        black_holes += 1
                    elif all(v == -1 for v in neighbor_values):
                        white_holes += 1
                    else:
                        neutral_holes += 1
                        
        black_score = black_holes + self.black_captures - BIAS
        white_score = white_holes + self.white_captures + BIAS
        if black_score > white_score:
            return 1
        else:
            return -1
        
#----围棋类结束---------------------------------------------------
#----End of Go game class / 围棋类结束-------------------------------

      
#----------模型---------------------------------------------------
#----------Model / 模型-------------------------------------------
# 随机走子的“假模型”，用于测试规则引擎
# A dummy model that plays random legal moves, used to test the rules engine
def dummy_model(game):
    candidates_list = game.get_candidates()
    if candidates_list:
        move = random.choice(candidates_list)
        return move # np array
    else:
        return PASS_CODE # 返回(-1, -1)，表示弃权 / Returns (-1, -1), meaning pass

#----------显示与交互-----------------------------------------------
#----------Display and interaction / 显示与交互----------------------
# 打印text棋盘
# x 是横轴，表示第几列，用字母表示
# y 是纵轴，表示第几行，用数字表示
# numpy的坐标用[y][x]表示，因为第一层表示第几行，所以是y，第二层表示第几列，所以是x
# Print the board as text
# x is the horizontal axis (column), shown as letters
# y is the vertical axis (row), shown as numbers
# numpy indexes as [y][x]: the first level is the row (y), the second level is the column (x)
def print_board(game):
    board = game.board
    size = len(board)
    col_labels = "ABCDEFGHIJKLMNOPQRST"[:size]  # Go column labels (skip I)，col_labels是字母，横轴，对应x / col_labels are letters for the horizontal axis, matching x

    # Top column labels
    # 顶部的列标签
    print("   " + " ".join(col_labels)) # " ".join(col_labels)，把空格塞到这些字母中间 / " ".join(col_labels) puts a space between the letters

    for y in range(size):
        row_label = f"{y + 1:02}" # 02,两位数，不足者前边补0,为了对齐。row_label是数字，纵轴，对应y / :02 means two digits, zero-padded for alignment. row_label is a number for the vertical axis, matching y
        row = []
        for x in range(size):
            val = board[y][x]
            if val == 1:
                row.append("⬤")  # Black stone ⬤ / 黑子
            elif val == -1:
                row.append("◯")  # White stone ◯ / 白子
            else:
                row.append("+")  # Empty intersection replaced with ⵜ / 空交叉点（用 + 表示）
        print(f"{row_label} " + " ".join(row) + f" {row_label}")

    # Bottom column labels
    # 底部的列标签
    print("   " + " ".join(col_labels))
  
# 获取下一步棋：AI 走子或键盘输入
# Get the next move: from the AI or from keyboard input
def get_input(game):
    if game.current_player == AI_PLAYS: # 模型输入 / Model (AI) input
        new_point = dummy_model(game)
    else: # 键盘输入 / Keyboard input
        print("请输入一个坐标 (例如 A0, 12B, c10)，输入Q弃权，输入E结束棋局: ")
        illegal_move = True
        while illegal_move:
            move_str = input()
            new_point = get_point(move_str, game.board_size)
            if new_point is None: # 无效输入字符 / Invalid input string
                print("无效字符，请再次输入：")  
            elif np.array_equal(new_point, PASS_CODE) or np.array_equal(new_point, END_CODE):
                return new_point                
            else:
                x, y = new_point
                if game.is_valid_move(x, y):
                    illegal_move = False
                else:
                    print("禁着点，请再次输入：")

    return new_point
#------------------------------------------------------------------
# 把输入的字符串转化成点位坐标 
# Convert the input string into board coordinates
def get_point(piont_str, board_size):    
    # Normalize input to uppercase and strip spaces
    # 统一转成大写并去掉首尾空格
    piont_str = piont_str.strip().upper()
    if piont_str == 'e' or piont_str == 'E': # 结束棋局 / End the game
        return END_CODE # 结束码(88,88) / End code (88,88)
    
    if piont_str == 'q' or piont_str == 'Q': # 弃权 / Pass
        return PASS_CODE # 弃权码 / Pass code

    # Use regex to extract a single letter and a number
    # 用正则表达式提取一个字母和一个数字
    match = re.fullmatch(r'([A-Z])(\d+)|(\d+)([A-Z])', piont_str)
    if not match:
        print("无效输入字符串.")
        return None

    # Extract letter and number depending on match groups
    # 根据匹配到的分组提取字母和数字
    if match.group(1):  # format: Letter + Number / 格式：字母 + 数字
        letter = match.group(1)
        number = match.group(2)
    else:  # format: Number + Letter / 格式：数字 + 字母
        letter = match.group(4)
        number = match.group(3)

    # Convert letter to row index (0-based)
    # 把字母转换成索引（从0开始；实际对应列号）
    col = ord(letter) - ord('A')
    row = int(number)

    # Check bounds
    # 检查是否越界
    if 0 <= row < board_size and 0 <= col < board_size:
        return np.array([col, row - 1]) # 输出的是以0开始的坐标 / The output coordinates are 0-based
    else:
        print("无效输入字符串.")
        return None


# 把点位坐标转换成字符
# Convert board coordinates into a string
def get_point_str(point):

#     Convert a point (row, col) into Go board notation like 'A1', 'B2', etc.
#     Input: point - a NumPy array or tuple (row, col)
#     Output: str - board coordinate in letter+number format
#     把点位坐标 (row, col) 转换成围棋记谱，如 'A1'、'B2' 等
#     输入：point - NumPy 数组或元组 (row, col)
#     输出：str - 字母+数字格式的棋盘坐标

    if point is None:
        return "**"
    
    if np.array_equal(point, PASS_CODE):
        return "弃权"
    
    if np.array_equal(point, END_CODE):
        return "结束棋局"
    
    col, row = point
    col_letter = chr(ord('A') + col)
    row_number = row + 1
    return f"{col_letter}{row_number}"

# 运行游戏--------------------------------------------------------------
# Run the game / 运行游戏
def main():
    game = GoGame()

    while True:
        print_board(game)
        new_point = get_input(game)
        
        if np.array_equal(new_point, END_CODE):
            print("GAME OVER")
            break
        elif np.array_equal(new_point, PASS_CODE):
            game.num_no_move += 1
            if game.num_no_move >= 2: 
                print("GAME OVER")
                break
            print(f"{game.current_player} 弃权一步")
        else:
            game.num_no_move = 0
            game.play_move(new_point)
            
        game.step += 1
        game.current_player *= -1
        
    if game.who_wins() == 1:
        print("黑方赢了")
    else:
        print("白方赢了")
#--------------------------------------------------
if __name__ == "__main__":
    main()        
