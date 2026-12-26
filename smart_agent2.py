from collections import deque
import numpy as np

from src.agent import SnakeAgent

UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3

OPPOSITES = {
    UP: DOWN,
    DOWN: UP,
    LEFT: RIGHT,
    RIGHT: LEFT,
}

GRID_SIZE = 50


class MLAgent1(SnakeAgent):
    def __init__(self, player_id: int) -> None:
        super().__init__(player_id)

        self.last_direction = RIGHT if player_id == 1 else LEFT

        # Toroidal neighbors
        self.neighbors = {}
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                self.neighbors[(x, y)] = {
                    UP: (x, (y - 1) % GRID_SIZE),
                    RIGHT: ((x + 1) % GRID_SIZE, y),
                    DOWN: (x, (y + 1) % GRID_SIZE),
                    LEFT: ((x - 1) % GRID_SIZE, y),
                }

    # =========================================================
    # Distance maps
    # =========================================================

    def _compute_dist_map(
        self,
        start_positions: list[tuple[int, int]],
        grid: np.ndarray,
        blocked_values: set[int],
    ) -> np.ndarray:
        dist = np.full((GRID_SIZE, GRID_SIZE), np.inf, dtype=np.float32)
        queue = deque()

        for x, y in start_positions:
            dist[y, x] = 0
            queue.append((x, y))

        while queue:
            cx, cy = queue.popleft()
            base = dist[cy, cx]

            for _, (nx, ny) in self.neighbors[(cx, cy)].items():
                if grid[ny, nx] in blocked_values:
                    continue
                if dist[ny, nx] != np.inf:
                    continue
                dist[ny, nx] = base + 1
                queue.append((nx, ny))

        return dist

    # =========================================================
    # Flood fill / mobility
    # =========================================================

    def _flood_fill(
        self,
        start_pos: tuple[int, int],
        grid: np.ndarray,
        limit: int = 180,
    ) -> int:
        sx, sy = start_pos
        if grid[sy, sx] in (2, 3, 4):
            return 0

        visited = {start_pos}
        queue = deque([start_pos])
        count = 0

        while queue and count < limit:
            curr = queue.popleft()
            count += 1

            for _, nxt in self.neighbors[curr].items():
                nx, ny = nxt
                if nxt in visited:
                    continue
                if grid[ny, nx] in (2, 4):
                    continue
                visited.add(nxt)
                queue.append(nxt)

        return count

    def _local_freedom(self, pos: tuple[int, int], grid: np.ndarray) -> int:
        cnt = 0
        for _, (nx, ny) in self.neighbors[pos].items():
            if grid[ny, nx] not in (2, 3, 4):
                cnt += 1
        return cnt

    # =========================================================
    # Threat model
    # =========================================================

    def _enemy_valid_moves(
        self,
        enemy_head: tuple[int, int],
        enemy_direction: int,
        grid: np.ndarray,
    ) -> list[int]:
        moves = []

        for action in (UP, RIGHT, DOWN, LEFT):
            if action == OPPOSITES[enemy_direction]:
                continue

            nx, ny = self.neighbors[enemy_head][action]
            cell = int(grid[ny, nx])

            # For enemy:
            # 1=my head, 2=my body, 4=enemy body are bad
            if cell in (1, 2, 4):
                continue

            moves.append(action)

        return moves if moves else [enemy_direction]

    def _enemy_threat_cells(
        self,
        enemy_head: tuple[int, int],
        enemy_direction: int,
        grid: np.ndarray,
    ) -> set[tuple[int, int]]:
        threat = set()
        for action in self._enemy_valid_moves(enemy_head, enemy_direction, grid):
            threat.add(self.neighbors[enemy_head][action])
        return threat

    # =========================================================
    # Direction inference
    # =========================================================

    def _infer_direction(
        self,
        prev_head: tuple[int, int] | None,
        cur_head: tuple[int, int],
        fallback: int,
    ) -> int:
        if prev_head is None:
            return fallback

        px, py = prev_head
        x, y = cur_head

        if (px + 1) % GRID_SIZE == x and py == y:
            return RIGHT
        if (px - 1) % GRID_SIZE == x and py == y:
            return LEFT
        if px == x and (py + 1) % GRID_SIZE == y:
            return DOWN
        if px == x and (py - 1) % GRID_SIZE == y:
            return UP

        return fallback

    # =========================================================
    # Apple policy
    # =========================================================

    def _apple_sets(
        self,
        apples: list[tuple[int, int]],
        my_dist: np.ndarray,
        enemy_dist: np.ndarray,
    ):
        claimable = []
        contested = []
        lost = []

        for ax, ay in apples:
            md = my_dist[ay, ax]
            ed = enemy_dist[ay, ax]

            if np.isinf(md):
                continue

            if np.isinf(ed) or md < ed:
                claimable.append((ax, ay))
            elif md == ed:
                contested.append((ax, ay))
            else:
                lost.append((ax, ay))

        return claimable, contested, lost

    def _best_target_distance_map(
        self,
        grid: np.ndarray,
        apples: list[tuple[int, int]],
        my_dist: np.ndarray,
        enemy_dist: np.ndarray,
        my_length: int,
        enemy_length: int,
        step: int,
    ) -> np.ndarray:
        claimable, contested, lost = self._apple_sets(apples, my_dist, enemy_dist)

        # Mode switch
        ahead = my_length > enemy_length
        behind = my_length < enemy_length
        late = step >= 700

        targets = []

        if claimable:
            targets.extend(claimable)

        # If behind, or late and not ahead, allow contested apples too
        if contested and (behind or not claimable or late):
            targets.extend(contested)

        # If still nothing, fall back to all apples
        if not targets:
            targets = apples

        return self._compute_dist_map(
            start_positions=targets,
            grid=grid,
            blocked_values={2, 3, 4},
        )

    # =========================================================
    # Main decision
    # =========================================================

    def get_action(self, observation: dict) -> int:
        head = tuple(observation["my_head"])
        enemy_head = tuple(observation["enemy_head"])
        grid = observation["grid"]
        apples = [tuple(a) for a in observation["apples"]]
        my_length = int(observation["my_length"])
        enemy_length = int(observation["enemy_length"])
        step = int(observation["step"])

        # Update enemy direction estimate
        prev_enemy_head = getattr(self, "prev_enemy_head", None)
        enemy_direction = self._infer_direction(prev_enemy_head, enemy_head, LEFT if self.player_id == 1 else RIGHT)

        # ====================== 1. DISTANCE MAPS ======================
        my_dist = self._compute_dist_map(
            start_positions=[head],
            grid=grid,
            blocked_values={2, 3, 4},
        )
        enemy_dist = self._compute_dist_map(
            start_positions=[enemy_head],
            grid=grid,
            blocked_values={1, 2, 4},
        )

        target_dist = self._best_target_distance_map(
            grid=grid,
            apples=apples,
            my_dist=my_dist,
            enemy_dist=enemy_dist,
            my_length=my_length,
            enemy_length=enemy_length,
            step=step,
        )

        enemy_threat = self._enemy_threat_cells(enemy_head, enemy_direction, grid)

        # ====================== 2. EVALUATE MOVES ======================
        best_action = self.last_direction
        best_score = -float("inf")

        for action in (UP, RIGHT, DOWN, LEFT):
            if action == OPPOSITES.get(self.last_direction):
                continue

            nx, ny = self.neighbors[head][action]
            cell = int(grid[ny, nx])

            # Immediate death
            if cell in (2, 3, 4):
                continue

            score = 0.0

            # A. Immediate apple is huge
            if cell == 5:
                score += 400.0

            # B. Reachable target apples
            d_target = target_dist[ny, nx]
            if np.isinf(d_target):
                score -= 150000.0
            else:
                score -= 1400.0 * d_target

            # C. Flood fill / survival
            space = self._flood_fill((nx, ny), grid, limit=180)
            free_deg = self._local_freedom((nx, ny), grid)

            if space < my_length + 2:
                score -= 1_000_000.0
            else:
                score += 11.0 * space

            if free_deg <= 1:
                score -= 300000.0
            elif free_deg == 2:
                score -= 4000.0
            else:
                score += 120.0 * free_deg

            # D. Enemy threat cells
            if (nx, ny) in enemy_threat:
                if my_length > enemy_length:
                    score -= 2000.0
                else:
                    score -= 12000.0

            # E. Smart aggression / draw logic
            d_enemy = enemy_dist[ny, nx]
            if np.isinf(d_enemy):
                d_enemy = 9999

            if d_enemy <= 1:
                if my_length > enemy_length and step >= 500:
                    # avoid dumb draw if we're probably winning on length
                    score -= 100000.0
                elif my_length < enemy_length or step >= 700:
                    # if behind, contact is more acceptable
                    score += 25000.0

            # F. Mild inertia
            if action == self.last_direction:
                score += 60.0

            # G. Late-game mode
            if step >= 700:
                if my_length > enemy_length:
                    # preserve lead
                    score += 800.0
                    score += 4.0 * space
                elif my_length < enemy_length:
                    # apples matter even more
                    if not np.isinf(d_target):
                        score -= 300.0 * d_target

            if score > best_score:
                best_score = score
                best_action = action

        # ====================== 3. FALLBACK ======================
        if best_score == -float("inf"):
            for action in (UP, RIGHT, DOWN, LEFT):
                if action == OPPOSITES.get(self.last_direction):
                    continue
                nx, ny = self.neighbors[head][action]
                if int(grid[ny, nx]) not in (2, 3, 4):
                    best_action = action
                    break

        self.prev_enemy_head = enemy_head
        self.last_direction = best_action
        return best_action