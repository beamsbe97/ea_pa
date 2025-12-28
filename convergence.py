import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ioh import get_problem, ProblemClass
import GA  # Import your updated GA.py

# --- Settings ---
# Use the best parameters found from tuning.py
BEST_PARAMS = {
    "population_size": 50,
    "mutation_rate": 0.02,
    "crossover_rate": 0.7
}
REPETITIONS = 20
BUDGET = 5000

def get_convergence_data(fid, dim, reps):
    """
    Runs the GA multiple times and returns a matrix of shape (reps, budget).
    Each row represents the 'best-so-far' fitness at every evaluation.
    """
    print(f"Collecting data for Problem F{fid}...")
    problem = get_problem(fid, dimension=dim, instance=1, problem_class=ProblemClass.PBO)
    
    all_runs_interp = []

    for r in range(reps):
        problem.reset()
        trace = [] # This will hold [(evals, best_fit), ...]
        
        # Run GA with trace enabled
        GA.studentnumber1_studentnumber2_GA(
            problem, 
            BEST_PARAMS["population_size"], 
            BEST_PARAMS["mutation_rate"], 
            BEST_PARAMS["crossover_rate"],
            trace=trace
        )
        
        # Interpolate the trace to a common X-axis (0 to BUDGET)
        # Because the GA updates at irregular intervals, we forward-fill the best fitness.
        evals_axis = np.arange(BUDGET + 1)
        best_fitness_axis = np.zeros(BUDGET + 1)
        
        current_best = -np.inf
        trace_idx = 0
        
        for e in range(BUDGET + 1):
            # If the trace has a new record at this evaluation count, update current_best
            while trace_idx < len(trace) and trace[trace_idx][0] <= e:
                current_best = max(current_best, trace[trace_idx][1])
                trace_idx += 1
            best_fitness_axis[e] = current_best
            
        all_runs_interp.append(best_fitness_axis)

    return np.array(all_runs_interp)

def plot_convergence(data_f18, data_f23):
    """
    Plots the Mean Best-So-Far fitness with standard deviation shading.
    """
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    x_axis = np.arange(BUDGET + 1)

    # --- Plot F18 (LABS) ---
    mean_f18 = np.mean(data_f18, axis=0)
    std_f18 = np.std(data_f18, axis=0)
    
    axes[0].plot(x_axis, mean_f18, label="Mean Best Fitness", color="blue")
    axes[0].fill_between(x_axis, mean_f18 - std_f18, mean_f18 + std_f18, color="blue", alpha=0.2, label="Std Dev")
    axes[0].set_title("Convergence: F18 (LABS)")
    axes[0].set_xlabel("Function Evaluations")
    axes[0].set_ylabel("Best Fitness Found")
    axes[0].legend()

    # --- Plot F23 (N-Queens) ---
    mean_f23 = np.mean(data_f23, axis=0)
    std_f23 = np.std(data_f23, axis=0)
    
    axes[1].plot(x_axis, mean_f23, label="Mean Best Fitness", color="green")
    axes[1].fill_between(x_axis, mean_f23 - std_f23, mean_f23 + std_f23, color="green", alpha=0.2, label="Std Dev")
    axes[1].set_title("Convergence: F23 (N-Queens)")
    axes[1].set_xlabel("Function Evaluations")
    axes[1].set_ylabel("Best Fitness Found")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("best-so-far.png")
    print("Plot saved as 'best-so-far.png'")
    plt.show()

if __name__ == "__main__":
    # 1. Collect Data
    data_f18 = get_convergence_data(fid=18, dim=50, reps=REPETITIONS)
    data_f23 = get_convergence_data(fid=23, dim=49, reps=REPETITIONS)
    
    # 2. Plot
    plot_convergence(data_f18, data_f23)