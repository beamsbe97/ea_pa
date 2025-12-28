import numpy as np
import shutil
import os
from ioh import get_problem, logger, ProblemClass
import GA  # Imports your GA.py logic

# --- TUNING SETTINGS ---
TOTAL_TUNING_BUDGET = 100_000
RUN_BUDGET = 2000   
REPETITIONS = 2     

# --- ES SETTINGS ---
INITIAL_SIGMA = 1.0  
SIGMA_DECAY = 0.85   
SIGMA_GROWTH = 1.5   
TARGET_SUCCESS = 0.2 

# Search Space Bounds [Min, Max]
BOUNDS = {
    "population_size": [10, 200],
    "mutation_rate":   [0.001, 0.2],
    "crossover_rate":  [0.0, 1.0]
}

def get_initial_config():
    """Start with a reasonable guess."""
    return {
        "population_size": 50,
        "mutation_rate": 0.02,
        "crossover_rate": 0.7
    }

def clip_params(config):
    """Ensures parameters stay within logical bounds."""
    # Clip Population (Int)
    p = int(np.round(config["population_size"]))
    p = max(BOUNDS["population_size"][0], min(BOUNDS["population_size"][1], p))
    
    # Clip Mutation (Float)
    m = max(BOUNDS["mutation_rate"][0], min(BOUNDS["mutation_rate"][1], config["mutation_rate"]))
    
    # Clip Crossover (Float)
    c = max(BOUNDS["crossover_rate"][0], min(BOUNDS["crossover_rate"][1], config["crossover_rate"]))
    
    return {"population_size": p, "mutation_rate": m, "crossover_rate": c}

def mutate_config(parent_config, sigma):
    """
    Mutates the configuration using Gaussian perturbation.
    """
    new_config = {}
    
    steps = {
        "population_size": 10.0,
        "mutation_rate": 0.01,
        "crossover_rate": 0.1
    }
    
    for key, val in parent_config.items():
        perturbation = np.random.normal(0, 1) * steps[key] * sigma
        new_config[key] = val + perturbation
        
    return clip_params(new_config)

def evaluate_config(config, generation_id):
    """Runs the GA with the given config and returns the score."""
    
    # Unique Name for IOHanalyzer
    config_name = f"Gen{generation_id}_P{config['population_size']}_M{config['mutation_rate']:.3f}_C{config['crossover_rate']:.2f}"
    
    # Setup Logger (FIXED: removed duplicate algorithm_name)
    log_analyzer = logger.Analyzer(
        root="tuning_results",
        folder_name=config_name,
        algorithm_name=config_name, 
        algorithm_info=f"ES Generation {generation_id}"
    )

    f18 = get_problem(18, dimension=50, instance=1, problem_class=ProblemClass.PBO)
    f23 = get_problem(23, dimension=49, instance=1, problem_class=ProblemClass.PBO)
    f18.attach_logger(log_analyzer)
    f23.attach_logger(log_analyzer)

    total_fitness = 0
    used_evals = 0

    # Run F18
    for _ in range(REPETITIONS):
        f18.reset()
        GA.BUDGET = RUN_BUDGET
        GA.studentnumber1_studentnumber2_GA(f18, **config) # Unpack dict
        total_fitness += f18.state.current_best.y
        used_evals += f18.state.evaluations

    # Run F23
    for _ in range(REPETITIONS):
        f23.reset()
        GA.BUDGET = RUN_BUDGET
        GA.studentnumber1_studentnumber2_GA(f23, **config)
        total_fitness += f23.state.current_best.y
        used_evals += f23.state.evaluations

    log_analyzer.close()
    
    # Combine scores
    score = total_fitness / REPETITIONS
    return score, used_evals

def run_es_tuning():
    if os.path.exists("tuning_results"):
        shutil.rmtree("tuning_results")
    os.makedirs("tuning_results")
    
    print(f"--- STARTING (1+1)-ES TUNING ---")
    print(f"Total Budget: {TOTAL_TUNING_BUDGET}")
    
    # Initialization
    parent = get_initial_config()
    sigma = INITIAL_SIGMA
    total_evals = 0
    generation = 0
    
    # Evaluate Initial Parent
    print(f"Gen 0 (Initial): Evaluating parent...")
    parent_score, cost = evaluate_config(parent, 0)
    total_evals += cost
    
    best_overall_config = parent
    best_overall_score = parent_score
    
    print(f"   Parent Score: {parent_score:.4f} | Params: {parent}")

    # Main ES Loop
    while total_evals < TOTAL_TUNING_BUDGET:
        generation += 1
        
        # Check budget
        if total_evals + (RUN_BUDGET * 2 * REPETITIONS) > TOTAL_TUNING_BUDGET:
            print("Budget nearly exhausted. Stopping.")
            break
            
        # 1. Mutation
        offspring = mutate_config(parent, sigma)
        
        # 2. Evaluation
        offspring_score, cost = evaluate_config(offspring, generation)
        total_evals += cost
        
        # 3. Selection & Adaptation (1/5th Rule)
        if offspring_score > parent_score:
            print(f"Gen {generation}: [SUCCESS] Offspring ({offspring_score:.4f}) > Parent ({parent_score:.4f})")
            print(f"   -> Accepting new params: {offspring}")
            
            parent = offspring
            parent_score = offspring_score
            sigma *= SIGMA_GROWTH
            
            if parent_score > best_overall_score:
                best_overall_score = parent_score
                best_overall_config = parent
                
        else:
            print(f"Gen {generation}: [FAIL] Offspring ({offspring_score:.4f}) <= Parent ({parent_score:.4f})")
            sigma *= SIGMA_DECAY
            
        print(f"   sigma: {sigma:.4f} | Evals: {total_evals}/{TOTAL_TUNING_BUDGET}")

    return best_overall_config, best_overall_score

if __name__ == "__main__":
    np.random.seed(42)
    
    best_config, score = run_es_tuning()
    
    print("\n" + "="*40)
    print("(1+1)-ES TUNING COMPLETE")
    print("="*40)
    print(f"Best Configuration:")
    print(f"  Population: {best_config['population_size']}")
    print(f"  Mutation:   {best_config['mutation_rate']:.4f}")
    print(f"  Crossover:  {best_config['crossover_rate']:.4f}")
    print(f"  Final Score:{score:.4f}")
    print("="*40)