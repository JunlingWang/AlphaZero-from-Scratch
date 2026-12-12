# pygame 图形界面模块：棋盘显示与鼠标点击输入
# pygame display module: board rendering and mouse-click input
import pygame
import numpy as np
import sys

# 围棋棋盘显示类
# Go board display class
class GoDisplay:
    def __init__(self, board_size=5, window_size=500):
        pygame.init()
        self.board_size = board_size
        self.window_size = window_size
        self.cell_size = window_size // (board_size + 1) # 每格的像素大小（四周留出一格边距）/ Pixel size of one cell (one cell of margin on every side)
        self.screen = pygame.display.set_mode((window_size, window_size))
        pygame.display.set_caption("Go Game")
        self.font = pygame.font.SysFont(None, 24)
        # 颜色表（RGB）/ Color table (RGB)
        self.colors = {
            "background": (240, 217, 181),
            "line": (0, 0, 0),
            "black": (0, 0, 0),
            "white": (255, 255, 255)
        }

    # 绘制整个棋盘：背景、网格线和棋子
    # Draw the whole board: background, grid lines and stones
    def draw_board(self, board):
        self.screen.fill(self.colors["background"])

        # Draw grid
        # 画网格线（横线和竖线）
        for i in range(self.board_size):
            start_pos = (self.cell_size, self.cell_size * (i + 1))
            end_pos = (self.cell_size * self.board_size, self.cell_size * (i + 1))
            pygame.draw.line(self.screen, self.colors["line"], start_pos, end_pos, 2)

            start_pos = (self.cell_size * (i + 1), self.cell_size)
            end_pos = (self.cell_size * (i + 1), self.cell_size * self.board_size)
            pygame.draw.line(self.screen, self.colors["line"], start_pos, end_pos, 2)

        # Draw stones
        # 画棋子（1 = 黑，其他非零值 = 白）/ (1 = black, any other non-zero value = white)
        for y in range(self.board_size):
            for x in range(self.board_size):
                if board[y][x] != 0:
                    color = self.colors["black"] if board[y][x] == 1 else self.colors["white"]
                    center = ((x + 1) * self.cell_size, (y + 1) * self.cell_size)
                    pygame.draw.circle(self.screen, color, center, self.cell_size // 2 - 2)

        pygame.display.flip() # 刷新屏幕，显示刚画好的内容 / Refresh the screen to show what was just drawn

    # 等待玩家点击：点击棋盘返回坐标，超时返回 None
    # Wait for a click: returns board coordinates on click, or None on timeout
    def wait_for_click(self):
        """Mini-loop: blocks until the player clicks a board position or closes the window."""
        # 上面docstring的中文说明：小循环，阻塞等待，直到玩家点击棋盘上的某个位置，或关闭窗口
        safe_count = 0 # 安全计数器，防止无限等待（最多约 10 秒）/ Safety counter to avoid waiting forever (about 10 seconds at most)
        while True and safe_count < 100:
            for event in pygame.event.get():
                if event.type == pygame.QUIT: # 关闭窗口 / Window closed
                    pygame.quit()
                    sys.exit()

                if event.type == pygame.MOUSEBUTTONDOWN: # 鼠标点击 / Mouse click
                    mouse_x, mouse_y = event.pos
                    # 把像素坐标换算成棋盘格坐标（四舍五入到最近的交叉点）
                    # Convert pixel coordinates into board coordinates (rounded to the nearest intersection)
                    board_x = round(mouse_x / self.cell_size) - 1
                    board_y = round(mouse_y / self.cell_size) - 1
                    if 0 <= board_x < self.board_size and 0 <= board_y < self.board_size:
                        return board_x, board_y
                    
            pygame.time.delay(100) # 每次循环暂停100毫秒 / Pause 100 ms per loop iteration
            safe_count += 1
            
        return None
