# IntelligentAgent.py
# Name: Anisha Apte, UNI: aa5737

import time
import math
from BaseAI import BaseAI

#global vars for 2 and 4 statistics given in coding3 pdf
PROB_2 = 0.9
PROB_4 = 0.1
TILE_2 = 2
TILE_4 = 4

## used stackoverflow article given as insight into optimal heuristics/algo

class IntelligentAgent(BaseAI):
    def __init__(self):
        # Setting heuristic weights
        self.W_EMPTY       = 300.0     # open squares
        self.W_MERGE       = 160.0     # potential merging of tiles
        self.W_SMOOTHNESS  = 4.0       # penalty scale; subtracted
        self.W_ORDERING = 90.0      # rank-weighted based on rdering of tiles across rows, columns, and diagonals
        self.W_CORNER      = 320.0     # keep max in a corner
        self.W_EDGE        = 2.0       # tiny edge pressure (sum of edge tiles in log2)
        self.W_SUM         = 0.4
        self.BEAM_CELLS   = 4      # adversarial placements checked per node
        
        #Timing
        self.time_limit   = 0.195  # stay within 0.2s
        self.start_time   = 0.0

    # Implement getMove() method that GameManager will call every play
    def getMove(self, grid):
        self.start_time = time.perf_counter()
        best = None
        depth = 1 # initial depth

        # Iterative deepening to use full time limit I have set of 0.195 seconds
        while True:
            try:
                move = self.getBestMove(grid, depth)
                if move is not None:
                    best = move
                depth += 1
            except TimeoutError: #best move done in the time limit
                break
        return best

    # Look at all moves of the player and choose the best one
    def getBestMove(self, grid, depth):
        moves = grid.getAvailableMoves()
        if not moves:
            return None

        ordered = moves

        alpha = -math.inf
        beta  =  math.inf
        best_move, best_val = None, -math.inf

        for move, child in ordered:
            self._check_time()
            val = self.expect_min(child, depth - 1, alpha, beta)
            if val > best_val:
                best_val, best_move = val, move
            alpha = max(alpha, best_val)
        return best_move

    # Expectiminimax Algo Start
    
    # MAX node playing, is our turn, return best expected score from moves available
    def max_val(self, grid, depth, alpha, beta):
        self._check_time() ## start time
        if depth == 0:
            return self.heuristic(grid)

        moves = grid.getAvailableMoves()
        # terminal state
        if not moves:
            return self.heuristic(grid)

#        moves.sort(key=lambda m: self._heuristic(m[1]), reverse=True)

        # for each possible move, compute expected score after computer player and keep max score. Use a-b pruning to cut branches where result is not going to improve
        v = -math.inf
        for _, child in moves:
            v = max(v, self.expect_min(child, depth - 1, alpha, beta))
            if v >= beta:
                return v
            alpha = max(alpha, v)
        return v

    
    def min_val(self, grid, depth, alpha, beta):
        self._check_time()
        cells = grid.getAvailableCells()
        if depth == 0 or not cells:
            return self.heuristic(grid)

        # Cells next to large tiles considered worse because they block merges.
        # Sort, and keep worst few(done together with beam search defined above)
        def worse_cell(cell):
            x, y = cell
            score = 0
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < 4 and 0 <= ny < 4:
                    score += grid.map[nx][ny]
            return -score

        cells.sort(key=worse_cell)
        cells = cells[:self.BEAM_CELLS]

        # call chance_val to compare expected outcome of 2 and 4 tiles
        # keep min val and use a-b pruning
        v = math.inf
        for (x, y) in cells:
            val = self.chance_val(grid, x, y, depth, alpha, beta)
            v = min(v, val)
            if v <= alpha:
                return v
            beta = min(beta, v)
        return v

    # compute expected val of tile in one specific location
    # simulate placing 2 and 4 and compute how good each result is calling max_val
    # returns expected average by probabilities
    def chance_val(self, grid, x, y, depth, alpha, beta):
        # 90% chance of 2, 10% of 4 given in coding pdf
        g2 = grid.clone()
        g2.insertTile((x, y), TILE_2)
        v2 = self.max_val(g2, depth - 1, alpha, beta)

        g4 = grid.clone()
        g4.insertTile((x, y), TILE_4)
        v4 = self.max_val(g4, depth - 1, alpha, beta)

        return PROB_2 * v2 + PROB_4 * v4

    def expect_min(self, grid, depth, alpha, beta):
        # After player's move, computer acts
        return self.min_val(grid, depth, alpha, beta)

    # Define the heuristics
    def heuristic(self, grid):
        
        ## helper function used to convert tiles actual value to log base-2 because game grows exponentially(merge doubles the value)
        ## turns values into how many doublings it represents, so instead of using large value, we use "ranks"
        def log_2(val):
            if val > 0:
                return math.log(val, 2)
            else:
                return 0.0

        # How many empty cells are there
        # more empty cells -> less chance of losing
        empties = len(grid.getAvailableCells())

        # For smoothness - compute sum of abs log difference between neighboring tiles
        # big difference have a large penalty, small differences have small penalty
        penalty = 0.0
        for row_index in range(4):
            for col_index in range(4):
                tile_val = grid.map[row_index][col_index]
                if not tile_val:
                    continue
                log_val = log_2(tile_val)
                if row_index < 3 and grid.map[row_index+1][col_index]:
                    penalty += abs(log_val - log_2(grid.map[row_index+1][col_index]))
                if col_index < 3 and grid.map[row_index][col_index+1]:
                    penalty += abs(log_val - log_2(grid.map[row_index][col_index+1]))

        # Count number of adjacent equal tiles
        # Wants aligning equal tiles to make merges easy on following turn
        merge = 0
        for row_index in range(4):
            for col_index in range(4):
                tile_val = grid.map[row_index][col_index]
                if not tile_val:
                    continue
                if row_index < 3 and grid.map[row_index+1][col_index] == tile_val:
                    merge += 1
                if col_index < 3 and grid.map[row_index][col_index+1] == tile_val:
                    merge += 1

        # Checking if tiles increase/decrease consistently along rows or cols
        # compute log difference between neighboring tiles
        # when direction changes, goes from 128 -> 64 -> 128, more penalty especially near big tiles
        # wants long smooth for example 1024, 512, 256, 128
        def consistency(vals):
            ##convert tile into log base 2 value
            logs = [log_2(val) for val in vals]
            # compute difference between consecutive tiles
            diffs = [logs[index+1] - logs[index] for index in range(3)]
            
            ## detects sign flips
            sign_flips = 0.0
            for index in range(2):
                if diffs[index] == 0 or diffs[index+1] == 0:
                    continue
                if (diffs[index] > 0) != (diffs[index+1] > 0):
                    weight_flip = max(abs(logs[index]), abs(logs[index+1]), abs(logs[index+2]))
                    sign_flips += weight_flip
            trend = sum(abs(dif) for dif in diffs)
            return trend - 2.0 * sign_flips  # 2x penalty on sign flips near big tiles
            
        ## is detecting monotonicity or if board is increasing/decreasing smoothly
        ## is summing the scores of this together
        order_ranked = 0.0
        # checking col order
        for col_index in range(4):
            ## rewarding smoothness
            column_vals = [grid.map[row][col_index] for row in range(4)]
            order_ranked += consistency(column_vals)
        # checking row order
        for row_index in range(4):
            ## rewarding smoothness
           row_vals = [grid.map[row_index][col_index] for col_index in range(4)]
           order_ranked += consistency(row_vals)

        # Bonus if max tile sits in corner, is position reward
        # finds largest tile and see if sits in corner
        max_tile = 0
        max_pos = (0, 0)
        for i in range(4):
            for j in range(4):
                val = grid.map[i][j]
                if val > max_tile:
                    max_tile, max_pos = val, (i, j)
        if max_pos in ((0, 0), (0, 3), (3, 0), (3, 3)):
            corner_bonus = 1
        else:
            corner_bonus = 0


        # small reward for large val on edge
        edge_sum = 0.0
        for row_index in range(4):
            edge_sum += log_2(grid.map[row_index][0]) + log_2(grid.map[row_index][3])
        for col_index in range(4):
            edge_sum += log_2(grid.map[0][col_index]) + log_2(grid.map[3][col_index])

        # small bias for boards that have made more merges
        total_value = sum(sum(row) for row in grid.map)

        # Put it all together
        score = (
            self.W_EMPTY       * empties
            + self.W_MERGE     * merge
            - self.W_SMOOTHNESS * penalty
            + self.W_ORDERING * order_ranked
            + self.W_CORNER    * corner_bonus
            + self.W_EDGE      * edge_sum
            + self.W_SUM       * total_value
        )
        return score

    # Check if within time limit
    def _check_time(self):
        if time.perf_counter() - self.start_time > self.time_limit:
            raise TimeoutError
