import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import GA  # Imports your GA.py
from ioh import get_problem, ProblemClass

# --- Configuration ---
TUNING_TOTAL_BUDGET = 100_000
RUN_BUDGET = 1500  # Budget per GA run during tuning
REPETITIONS = 3    # How many times to run each setting to get an average

# Define your search space
hyperparameter_space = {
    "population_size": [20, 50, 100],
    "mutation_rate": [0.01, 0.05, 0.1],
    "crossover_rate": [0.6, 0.8],
}

def run_tuning_experiment():
    results = []
    
    # Initialize problems once
    f18 = get_problem(18, dimension=50, instance=1, problem_class=ProblemClass.PBO)
    f23 = get_problem(23, dimension=49, instance=1, problem_class=ProblemClass.PBO)
    
    total_evals = 0
    total_runs = len(hyperparameter_space["population_size"]) * \
                 len(hyperparameter_space["mutation_rate"]) * \
                 len(hyperparameter_space["crossover_rate"])
    
    print(f"Starting Tuning Experiment: {total_runs} combinations...")

    # Iterate through all combinations
    count = 0
    for pop_size in hyperparameter_space["population_size"]:
        for mut_rate in hyperparameter_space["mutation_rate"]:
            for cross_rate in hyperparameter_space["crossover_rate"]:
                count += 1
                print(f"Running Config {count}/{total_runs}: Pop={pop_size}, Mut={mut_rate}, Cross={cross_rate}")
                
                f18_scores = []
                f23_scores = []

                # --- Test on F18 (LABS) ---
                for _ in range(REPETITIONS):
                    f18.reset()
                    GA.BUDGET = RUN_BUDGET # Patch the global budget variable
                    GA.s4561341_studentnumber2_GA(f18, pop_size, mut_rate, cross_rate)
                    f18_scores.append(f18.state.current_best.y)
                    total_evals += f18.state.evaluations

                # --- Test on F23 (N-Queens) ---
                for _ in range(REPETITIONS):
                    f23.reset()
                    GA.BUDGET = RUN_BUDGET
                    GA.s4561341_studentnumber2_GA(f23, pop_size, mut_rate, cross_rate)
                    f23_scores.append(f23.state.current_best.y)
                    total_evals += f23.state.evaluations

                # Store averages
                avg_f18 = np.mean(f18_scores)
                avg_f23 = np.mean(f23_scores)
                total_score = avg_f18 + avg_f23

                results.append({
                    "Population Size": pop_size,
                    "Mutation Rate": mut_rate,
                    "Crossover Rate": cross_rate,
                    "F18 Score": avg_f18,
                    "F23 Score": avg_f23,
                    "Total Score": total_score
                })

                if total_evals >= TUNING_TOTAL_BUDGET:
                    print("Warning: Tuning budget exhausted early.")
                    return pd.DataFrame(results)

    return pd.DataFrame(results)

def plot_results(df):
    sns.set_theme(style="whitegrid")
    
    # 1. Bar Chart of Top 10 Configurations
    plt.figure(figsize=(12, 6))
    top_10 = df.sort_values(by="Total Score", ascending=False).head(10)
    
    # Create a string label for the settings
    top_10["Settings"] = top_10.apply(lambda x: f"P:{int(x['Population Size'])} M:{x['Mutation Rate']} C:{x['Crossover Rate']}", axis=1)
    
    sns.barplot(x="Total Score", y="Settings", data=top_10, palette="viridis")
    plt.title("Top 10 Hyperparameter Configurations (Total Score)")
    plt.xlabel("Combined Fitness Score (F18 + F23)")
    plt.tight_layout()
    plt.savefig("tuning_top_10.png")
    print("Graph saved: tuning_top_10.png")
    plt.show()

    # 2. Impact of Mutation Rate (Boxplot)
    plt.figure(figsize=(8, 6))
    sns.boxplot(x="Mutation Rate", y="Total Score", data=df, palette="Blues")
    plt.title("Impact of Mutation Rate on Performance")
    plt.tight_layout()
    plt.savefig("tuning_mutation_impact.png")
    print("Graph saved: tuning_mutation_impact.png")
    plt.show()

    # 3. Parallel Coordinates (Overview of interaction)
    # Allows you to see the path of the best parameters
    plt.figure(figsize=(10, 6))
    pd.plotting.parallel_coordinates(
        top_10[['Population Size', 'Mutation Rate', 'Crossover Rate', 'Total Score']], 
        'Total Score', 
        colormap='viridis'
    )
    plt.title("Parallel Coordinates of Top 10 Setups")
    plt.ylabel("Parameter Value")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("tuning_parallel_coords.png")
    print("Graph saved: tuning_parallel_coords.png")
    plt.show()

if __name__ == "__main__":
    # 1. Run Experiments
    df_results = run_tuning_experiment()
    
    # 2. Save Raw Data
    df_results.to_csv("tuning_results.csv", index=False)
    print("Results saved to tuning_results.csv")
    
    # 3. Print Best Result
    best_row = df_results.loc[df_results["Total Score"].idxmax()]
    print("\n" + "="*40)
    print(f"BEST CONFIGURATION FOUND:")
    print(f"Population: {int(best_row['Population Size'])}")
    print(f"Mutation:   {best_row['Mutation Rate']}")
    print(f"Crossover:  {best_row['Crossover Rate']}")
    print(f"Score:      {best_row['Total Score']:.4f}")
    print("="*40 + "\n")

    # 4. Generate Graphs
    plot_results(df_results)