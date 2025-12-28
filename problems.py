import numpy as np

class Problem:
    def __init__(self, size):
        self.size = size
        self.eval_count = 0

    def evaluate(self, individual):
        """Calculates fitness and increments the evaluation counter."""
        self.eval_count += 1
        return self._calc_fitness(individual)

    def _calc_fitness(self, individual):
        raise NotImplementedError

    def reset_counter(self):
        self.eval_count = 0

class LABS(Problem):
    """
    F18: Low Autocorrelation Binary Sequences.
    Goal: Maximize Merit Factor F(x) = N^2 / (2 * E(x))
    """
    def __init__(self, size):
        super().__init__(size)
    
    def _calc_fitness(self, individual):
        # 1. Transform {0,1} to {-1, 1}
        # s_i = 2*x_i - 1
        s = np.array([2 * x - 1 for x in individual])
        n = len(s)
        
        # 2. Calculate Energy E(x)
        # E(x) = sum_{k=1}^{n-1} (sum_{i=1}^{n-k} s_i * s_{i+k})^2
        E_x = 0
        for k in range(1, n):
            # Correlation at lag k
            # Using array slicing for speed: s[0:n-k] * s[k:n]
            cor = np.sum(s[:n-k] * s[k:]) 
            E_x += cor**2
            
        # 3. Calculate Merit Factor F(x)
        if E_x == 0:
            return float('inf') # Perfect sequence (rare)
        
        F_x = (n**2) / (2 * E_x)
        return F_x

class NQueens(Problem):
    """
    F23: N-Queens Problem.
    Goal: Maximize non-attacking pairs (or minimize conflicts).
    This implementation uses Permutation Encoding.
    """
    def __init__(self, size):
        super().__init__(size)

    def _calc_fitness(self, individual):
        # Individual is a permutation list, e.g., [0, 2, 1, 3]
        # index = row, value = column.
        n = len(individual)
        conflicts = 0
        
        # Check for diagonal conflicts
        # Two queens at (i, c_i) and (j, c_j) conflict if |i - j| == |c_i - c_j|
        for i in range(n):
            for j in range(i + 1, n):
                if abs(i - j) == abs(individual[i] - individual[j]):
                    conflicts += 1
        
        # We want to MAXIMIZE fitness, so we return negative conflicts
        # Or you can invert it: Max_conflicts - current_conflicts
        return -conflicts