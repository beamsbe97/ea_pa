import numpy as np
from ioh import get_problem, logger, ProblemClass

# [cite_start]Guidelines state the goal is good performance upon 5,000 evaluations[cite: 160].
# However, the template provided budget=50000. 
budget = 50000
dimension = 10

# [cite_start]Set a fixed random seed for reproducibility [cite: 159]
np.random.seed(42)

def studentnumber1_studentnumber2_ES(problem):
    """
    Implementation of (mu/mu_w, lambda)-CMA-ES from scratch.
    This replaces the simple ES with a Covariance Matrix Adaptation strategy.
    """
    
    # ---------------- PARAMETERS ----------------
    # 1. Selection Parameters
    # Standard population size for CMA-ES is 4 + 3*log(N) (~11 for D=10).
    # However, F23 is multimodal, so we use a larger population to prevent premature convergence.
    lam = 100               # Lambda (Offspring)
    mu = lam // 2           # Mu (Parents)
    
    # Weights for weighted recombination (logarithmic weights)
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights = weights / np.sum(weights)     # Normalize to sum to 1
    mueff = 1 / np.sum(weights**2)          # Variance-effectiveness of sum w_i x_i

    # 2. Adaptation Parameters (Standard CMA-ES defaults)
    N = dimension
    
    # Step-size control (cs) and cumulation parameter (ds)
    cs = (mueff + 2) / (N + mueff + 5)
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (N + 1)) - 1) + cs
    
    # Covariance update parameters
    cc = (4 + mueff/N) / (N + 4 + 2 * mueff/N)
    c1 = 2 / ((N + 1.3)**2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1/mueff) / ((N + 2)**2 + mueff))
    
    # 3. Initialization
    # Initial step size (sigma)
    sigma = 2.0  
    
    # Initial centroid (xmean)
    LB, UB = -5.0, 5.0
    xmean = np.random.uniform(LB, UB, N)
    
    # Initialize dynamic state variables
    pc = np.zeros(N)    # Evolution path for C
    ps = np.zeros(N)    # Evolution path for sigma
    B = np.eye(N)       # Coordinate system (eigenvectors)
    D = np.ones(N)      # Scaling (eigenvalues)
    C = np.eye(N)       # Covariance matrix C = B * D^2 * B.T
    invsqrtC = np.eye(N) # C^-1/2 
    
    chiN = np.sqrt(N) * (1 - 1/(4*N) + 1/(21*N**2)) # Expectation of ||N(0,I)||

    # ---------------- MAIN LOOP ----------------
    while problem.state.evaluations < budget:
        
        # 1. SAMPLING
        # Generate lambda offspring
        arx = []      # Candidate solutions (phenotypes)
        arz = []      # Step vectors (genotypes)
        fitnesses = []
        
        for k in range(lam):
            # Check budget
            if problem.state.evaluations >= budget:
                break
                
            # Sample z ~ N(0, I)
            z = np.random.randn(N)
            arz.append(z)
            
            # x = m + sigma * B * D * z
            # This stretches the mutation circle into an ellipse defined by C
            mutation_vector = np.dot(B, D * z) 
            x = xmean + sigma * mutation_vector
            
            # Boundary handling (Repair)
            x_repaired = np.clip(x, LB, UB)
            
            # Evaluate
            f = problem(x_repaired)
            
            # Store (we store x_repaired effectively, but CMA-ES logic uses the mathematical 'x')
            # For exact CMA logic, we should ideally use penalties, but clipping is standard for PA.
            arx.append(x) 
            fitnesses.append(f)

        if problem.state.evaluations >= budget:
            break

        # 2. SELECTION
        # Sort by fitness and compute weighted mean of top mu
        arx = np.array(arx)
        arz = np.array(arz)
        fitnesses = np.array(fitnesses)
        
        # Get indices of best mu offspring
        sort_indices = np.argsort(fitnesses)
        best_indices = sort_indices[:mu]
        
        xold = xmean.copy()
        
        # Recombination: xmean = sum(w_i * x_i)
        # We actually compute the update step directly from z to be numerically stable
        zmean = np.dot(weights, arz[best_indices])
        xmean = xold + sigma * np.dot(B, D * zmean)
        
        # 3. ADAPTATION
        
        # A. Update Evolution Path for Sigma (ps)
        # Cumulative path length control - aggregates steps over time
        # If steps are in same direction, ps grows -> increase sigma
        invsqrtC = np.dot(B, (1/D) * B.T) # Calculate C^-1/2
        # Transform zmean back to isotropic space? zmean is already isotropic.
        # Logic: ps = (1-cs)*ps + sqrt(cs*(2-cs)*mueff) * invsqrtC * (xmean - xold)/sigma
        # Using zmean simplifies this: invsqrtC * B * D * zmean = zmean
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * np.dot(B, zmean)
        
        # B. Update Step Size (Sigma)
        # Compare length of ps to expected length of random path (chiN)
        ps_norm = np.linalg.norm(ps)
        sigma = sigma * np.exp((cs / damps) * (ps_norm / chiN - 1))
        
        # C. Update Evolution Path for Covariance (pc)
        # Rank-1 update path
        hsig = 1.0 if (ps_norm / np.sqrt(1 - (1 - cs)**(2 * (problem.state.evaluations/lam + 1))) / chiN < 1.4 + 2/(N+1)) else 0.0
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * np.dot(B, D * zmean)
        
        # D. Update Covariance Matrix (C)
        # Adapt C using Rank-1 (pc) and Rank-mu (arz) information
        
        # Rank-1 update
        rank1 = np.outer(pc, pc)
        
        # Rank-mu update
        # Calculate weighted covariance of the selected steps
        # Z_mu = arz[best_indices]
        # rank_mu = sum(w_i * z_i * z_i.T) ... but we need B*D*z space
        # Actually easier: artmp = (1/sigma) * (arx[best_indices] - xold)
        artmp = (arx[best_indices] - xold) / sigma
        rank_mu = np.zeros((N, N))
        for i in range(mu):
            rank_mu += weights[i] * np.outer(artmp[i], artmp[i])
            
        delta_hsig = (1 - hsig) * cc * (2 - cc) # Correction for hsig cutoff
        
        C = (1 - c1 - cmu) * C \
            + c1 * (rank1 + delta_hsig * C) \
            + cmu * rank_mu
            
        # E. Decomposition of C
        # We need T and D for the next generation (C = B * D^2 * B')
        # To save time, we don't do this every single generation, but standard simple CMA does.
        # Enforce symmetry
        C = np.triu(C) + np.triu(C, 1).T
        
        try:
            # Eigen decomposition
            D_squared, B = np.linalg.eigh(C)
            
            # Numerical stability: Ensure D is positive
            D = np.sqrt(np.maximum(D_squared, 1e-14))
            
        except np.linalg.LinAlgError:
            # Fallback if matrix is not positive definite (rare in this setup)
            break

def create_problem(fid: int):
    problem = get_problem(fid, dimension=dimension, instance=1, problem_class=ProblemClass.BBOB)
    l = logger.Analyzer(
        root="data", 
        folder_name="run", 
        algorithm_name="CMA_ES", 
        algorithm_info="PA2: CMA-ES Implementation",
    )
    problem.attach_logger(l)
    return problem, l

if __name__ == "__main__":
    F23, _logger = create_problem(23)
    # 20 Independent runs
    for run in range(20): 
        print(f"Starting run {run + 1}...")
        studentnumber1_studentnumber2_ES(F23)
        F23.reset() 
    _logger.close() 
    print("Computation finished.")