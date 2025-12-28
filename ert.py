import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ioh import get_problem, ProblemClass
import GA  # Imports your GA.py

# --- Configuration ---
# Update these with your tuned parameters
BEST_PARAMS = {
    "population_size": 50,
    "mutation_rate": 0.02,
    "crossover_rate": 0.7
}
BUDGET = 5000
REPETITIONS = 20

def run_experiment_and_collect_data(fid, dim):
    """
    Runs the GA multiple times and collects full run traces.
    Returns: A list of runs, where each run is a list of (evals, current_best_fitness).
    """
    print(f"--- Collecting Data for F{fid} (Dim {dim}) ---")
    problem = get_problem(fid, dimension=dim, instance=1, problem_class=ProblemClass.PBO)
    
    all_traces = []

    for r in range(REPETITIONS):
        problem.reset()
        trace = [] 
        
        # We assume GA.py has the `trace` argument from the previous step.
        # If not, we just record the final state, but ERT requires history.
        # We wrap the GA call to ensure we capture history even if GA.py is simple.
        
        # Initialize GA
        try:
            # Try calling with trace if you updated GA.py
            GA.studentnumber1_studentnumber2_GA(
                problem, 
                BEST_PARAMS["population_size"], 
                BEST_PARAMS["mutation_rate"], 
                BEST_PARAMS["crossover_rate"],
                trace=trace
            )
        except TypeError:
            # Fallback if GA.py wasn't updated to accept 'trace'
            # We cannot easily plot ERT/ECDF without internal logging modification.
            print("ERROR: Your GA.py does not accept the 'trace' argument.")
            print("Please update GA.py with the 'trace' logic provided in the previous response.")
            return []

        # Ensure the trace is clean (evals, fitness)
        # If trace is empty (algorithm finished instantly?), add start/end
        if not trace:
            trace.append((0, problem.state.current_best.y))
        
        trace.append((problem.state.evaluations, problem.state.current_best.y))
        all_traces.append(trace)
        
    return all_traces

def calculate_ert(all_traces, targets):
    """
    Calculates Expected Running Time (ERT) for a list of fitness targets.
    ERT = (Sum of evals of successful runs + Sum of evals of failed runs) / # Success
    """
    erts = []
    success_rates = []

    for target in targets:
        evals_sum = 0
        success_count = 0
        
        for run_trace in all_traces:
            # Find if and when this run hit the target
            hit_time = float('inf')
            run_end_time = run_trace[-1][0]
            
            # Scan trace
            found = False
            for (e, fit) in run_trace:
                if fit >= target:
                    hit_time = e
                    found = True
                    break
            
            if found:
                evals_sum += hit_time
                success_count += 1
            else:
                evals_sum += BUDGET # Penalty: max budget spent
        
        if success_count > 0:
            ert = evals_sum / success_count
            erts.append(ert)
            success_rates.append(success_count / len(all_traces))
        else:
            erts.append(np.nan) # Impossible to reach
            success_rates.append(0.0)
            
    return np.array(erts), np.array(success_rates)

def plot_ert(targets, erts, success_rates, title, filename):
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Plot ERT
    color = 'tab:blue'
    ax1.set_xlabel('Target Fitness Value')
    ax1.set_ylabel('ERT (Expected Evaluations)', color=color)
    # Filter NaNs for plotting
    mask = ~np.isnan(erts)
    ax1.plot(targets[mask], erts[mask], 'o-', color=color, label="ERT")
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_yscale('log') # ERT often spans orders of magnitude

    # Plot Success Rate on secondary axis
    ax2 = ax1.twinx()
    color = 'tab:gray'
    ax2.set_ylabel('Success Rate', color=color)
    ax2.plot(targets[mask], success_rates[mask], '--', color=color, alpha=0.5, label="Success Rate")
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.set_ylim(0, 1.1)

    plt.title(f"ERT Curve: {title}")
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Saved {filename}")
    plt.close()

def plot_ecdf(all_traces, target_fitness, title, filename):
    """
    Plots ECDF of runtime to reach ONE specific hard target.
    """
    # Extract time to reach target for each run
    times_to_reach = []
    
    for run_trace in all_traces:
        hit_time = np.inf
        for (e, fit) in run_trace:
            if fit >= target_fitness:
                hit_time = e
                break
        
        # If not reached, it effectively takes infinite time (or > budget)
        if hit_time <= BUDGET:
            times_to_reach.append(hit_time)
        else:
            times_to_reach.append(np.inf) # Did not finish

    # Sort times
    times_to_reach.sort()
    
    # Create ECDF y-values
    y_vals = np.arange(1, len(times_to_reach) + 1) / len(times_to_reach)
    
    # Handle the "infinity" values (runs that failed)
    # We plot up to the budget
    clean_times = [t for t in times_to_reach if t != np.inf]
    clean_y = y_vals[:len(clean_times)]
    
    plt.figure(figsize=(10, 6))
    plt.step(clean_times, clean_y, where='post', lw=2)
    plt.plot([0, BUDGET], [0, 0], 'k-', alpha=0.1) # Baseline
    plt.plot([0, BUDGET], [1, 1], 'k--', alpha=0.3) # Max probability
    
    plt.xlabel("Evaluations")
    plt.ylabel(f"Proportion of Runs Reaching Fitness {target_fitness:.2f}")
    plt.title(f"ECDF Curve: {title} (Target: {target_fitness:.2f})")
    plt.xlim(0, BUDGET)
    plt.ylim(0, 1.05)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    
    plt.savefig(filename)
    print(f"Saved {filename}")
    plt.close()

def analyze_problem(fid, dim, name):
    traces = run_experiment_and_collect_data(fid, dim)
    
    if not traces: return

    # 1. Determine Fitness Range for ERT
    # We look at all fitnesses visited to define interesting targets
    all_fitnesses = [t[-1][1] for t in traces]
    min_fit = min(all_fitnesses)
    max_fit = max(all_fitnesses)
    
    # Create ~20 targets from min to max
    if min_fit == max_fit:
        targets = np.array([max_fit])
    else:
        # We focus on the upper end where it gets hard
        targets = np.linspace(min_fit, max_fit, 20)
        
    # Generate ERT Plot
    erts, success_rates = calculate_ert(traces, targets)
    plot_ert(targets, erts, success_rates, name, f"ERT_F{fid}.png")
    
    # Generate ECDF Plot
    # We pick a "hard" target: e.g., the median of the final results
    # This ensures about 50% of runs reach it, making for a nice curve.
    hard_target = np.percentile(all_fitnesses, 50) 
    plot_ecdf(traces, hard_target, name, f"ECDF_F{fid}.png")

if __name__ == "__main__":
    sns.set_theme(style="whitegrid")
    
    # Analyze F18 (LABS)
    analyze_problem(18, 50, "F18 (LABS)")
    
    # Analyze F23 (N-Queens)
    analyze_problem(23, 49, "F23 (N-Queens)")