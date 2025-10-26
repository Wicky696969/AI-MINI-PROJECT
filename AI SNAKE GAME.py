"""
AI Snake Game using heuristic look-ahead and flood-fill safe-area estimation.

Controls:
- There are no player controls by default. The AI controls the snake.
- Press ESC or close window to quit.
"""

import pygame
import random
import sys
from collections import deque

# ------------ Configuration ------------
CELL_SIZE = 20            # each grid cell size in pixels
GRID_W = 30               # number of columns
GRID_H = 20               # number of rows
WIDTH = CELL_SIZE * GRID_W
HEIGHT = CELL_SIZE * GRID_H
FPS = 12                  # game speed (frames per second)

# Colors
BG = (10, 10, 10)
SNAKE_COL = (0, 200, 0)
FOOD_COL = (200, 0, 0)
GRID_COL = (30, 30, 30)
TEXT_COL = (240, 240, 240)

# Directions: (dx, dy)
DIRS = {
    'UP': (0, -1),
    'DOWN': (0, 1),
    'LEFT': (-1, 0),
    'RIGHT': (1, 0)
}

# ------------ Utility functions ------------
def add_pos(a, b):
    return (a[0] + b[0], a[1] + b[1])

def inside_grid(pos):
    x, y = pos
    return 0 <= x < GRID_W and 0 <= y < GRID_H

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# ------------ Flood-fill / reachable-area estimator ------------
def reachable_area_count(start, occupied):
    """
    BFS flood-fill that counts accessible empty cells from `start`,
    avoiding positions in `occupied` set.
    """
    if start in occupied:
        return 0
    q = deque([start])
    seen = {start}
    count = 0
    while q:
        cur = q.popleft()
        count += 1
        for dx, dy in DIRS.values():
            nxt = (cur[0] + dx, cur[1] + dy)
            if inside_grid(nxt) and nxt not in occupied and nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return count

# ------------ Game and AI ------------
class SnakeGame:
    def __init__(self):
        self.reset()

    def reset(self):
        # initialize snake in center
        mid = (GRID_W // 2, GRID_H // 2)
        self.snake = [mid, (mid[0]-1, mid[1]), (mid[0]-2, mid[1])]  # head at index 0
        self.direction = DIRS['RIGHT']
        self.place_food()
        self.score = 0
        self.game_over = False

    def place_food(self):
        free = {(x, y) for x in range(GRID_W) for y in range(GRID_H)} - set(self.snake)
        self.food = random.choice(list(free))

    def step(self, action_dir):
        """
        action_dir: one of DIRS values (dx,dy)
        returns: (reward, done)
        """
        if self.game_over:
            return 0, True

        new_head = add_pos(self.snake[0], action_dir)

        # check collisions
        if not inside_grid(new_head) or (new_head in self.snake):
            self.game_over = True
            return -10, True

        ate = (new_head == self.food)
        if ate:
            self.snake = [new_head] + self.snake  # grow
            self.score += 1
            self.place_food()
            return 1, False
        else:
            # move forward: new head + body without last
            self.snake = [new_head] + self.snake[:-1]
            return 0, False

    def get_state(self):
        return {
            'snake': list(self.snake),
            'food': self.food,
            'direction': self.direction,
            'score': self.score
        }

# ------------ AI decision function ------------
def ai_choose_move(game: SnakeGame):
    """
    For each possible move (up,right,down,left), simulate the immediate next state.
    If move causes instant collision -> very low score.
    Otherwise compute heuristic:
        score = (reachable_area_count * w1) + (distance_bonus)
    distance_bonus = (max_dist - manhattan(new_head, food)) * w2
    We use a tie-breaker preferring moves that bring snake closer to food and large safe area.
    """

    head = game.snake[0]
    food = game.food
    body = list(game.snake)

    best_move = None
    best_score = -10**9

    # weights (tweakable)
    W_AREA = 2.0
    W_DIST = 1.0

    for name, (dx, dy) in DIRS.items():
        new_head = (head[0] + dx, head[1] + dy)

        # Check immediate collision with wall or body
        if not inside_grid(new_head):
            continue
        if new_head in body:
            # But note tail moves unless eating; we'll simulate properly below.
            # For immediate pruning, skip. We'll simulate cautious version.
            pass

        # Simulate next body after move
        if new_head == food:
            # eats: new body grows (tail stays)
            sim_body = [new_head] + body
        else:
            # doesn't eat: tail moves forward
            sim_body = [new_head] + body[:-1]

        # If head collides with body in simulated state -> invalid
        if sim_body[0] in set(sim_body[1:]):
            # collision
            continue

        occupied = set(sim_body)  # positions treated as blocked
        # estimate reachable cells from new head
        area = reachable_area_count(new_head, occupied)

        # distance to food (smaller is better)
        dist = manhattan(new_head, food)
        max_dist = GRID_W + GRID_H
        dist_score = (max_dist - dist) / max_dist  # in [0,1]

        # combine scores
        score = W_AREA * area + W_DIST * dist_score * 20  # scale dist_score

        # small bias to prefer forward move (optional)
        forward = (dx, dy) == game.direction
        if forward:
            score += 0.5

        # choose best
        if score > best_score:
            best_score = score
            best_move = (dx, dy)

    # If no safe move found, return current direction (will likely collide)
    if best_move is None:
        return game.direction
    return best_move

# ------------ Rendering helpers ------------
def draw_grid(surface):
    for x in range(0, WIDTH, CELL_SIZE):
        pygame.draw.line(surface, GRID_COL, (x, 0), (x, HEIGHT))
    for y in range(0, HEIGHT, CELL_SIZE):
        pygame.draw.line(surface, GRID_COL, (0, y), (WIDTH, y))

def draw_cell(surface, pos, color):
    r = pygame.Rect(pos[0]*CELL_SIZE, pos[1]*CELL_SIZE, CELL_SIZE, CELL_SIZE)
    pygame.draw.rect(surface, color, r)

# ------------ Main loop ------------
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("AI Snake Game (Heuristic AI)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)

    game = SnakeGame()

    running = True
    while running:
        clock.tick(FPS)

        # events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                # Optional: let user take over temporarily (comment out if you don't want)
                # elif event.key == pygame.K_UP:
                #     game.direction = DIRS['UP']
                # elif event.key == pygame.K_DOWN:
                #     game.direction = DIRS['DOWN']
                # elif event.key == pygame.K_LEFT:
                #     game.direction = DIRS['LEFT']
                # elif event.key == pygame.K_RIGHT:
                #     game.direction = DIRS['RIGHT']

        if not game.game_over:
            # AI chooses move
            move = ai_choose_move(game)
            game.direction = move
            _, done = game.step(move)
            if done:
                # restart after short pause
                pygame.time.delay(400)
                game.reset()

        # draw
        screen.fill(BG)
        draw_grid(screen)

        # draw food
        draw_cell(screen, game.food, FOOD_COL)

        # draw snake
        for i, s in enumerate(game.snake):
            color = SNAKE_COL if i == 0 else (0, 160, 0)
            draw_cell(screen, s, color)

        # HUD
        score_surf = font.render(f"Score: {game.score}", True, TEXT_COL)
        screen.blit(score_surf, (10, 10))

        # Update display
        pygame.display.flip()

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
