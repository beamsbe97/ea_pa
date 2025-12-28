from typing import Tuple, List, Optional
import numpy as np
import ioh
from ioh import get_problem, logger, ProblemClass

# Fixed budget for the final evaluation runs
BUDGET = 5000

# Set fixed seed for reproducibility
np.random.seed(42)

def local_search(individual, problem, max_tries=4):
    """
    Greedy 1-bit local search.
    Tries a few single-bit flips and keeps improvements only.
    """
    best = individual.copy()
    best_fit = problem(best)

    n = len(best)
    for _ in range(max_tries):
        i = np.random.randint(n)
        candidate = best.copy()
        candidate[i] ^= 1  # flip bit

        if problem.state.evaluations >= BUDGET:
            break

        f = problem(candidate)
        if f > best_fit:
            best = candidate
            best_fit = f

    return best


def studentnumber1_studentnumber2_GA(problem: ioh.problem.PBO, 
                                     population_size: int = 50, 
                                     mutation_rate: float = 0.02, 
                                     crossover_rate: float = 0.7,
                                     trace: Optional[List] = None) -> None:
    """
    Genetic Algorithm implementation for PBO problems.
    
    Parameters:
        problem: The IOH problem instance.
        population_size: Number of individuals.
        mutation_rate: Bit-flip probability.
        crossover_rate: Crossover probability.
        trace: Optional list to record (evaluations, best_fitness) pairs for plotting.
    """
    
    # 1. Initialization
    n_dim = problem.meta_data.n_variables
    population = np.random.randint(0, 2, size=(population_size, n_dim))
    
    # Evaluate initial population
    fitness = np.array([problem(ind) for ind in population])
    
    # 2. Main Loop
    while problem.state.evaluations < BUDGET:
        # --- Recording for Plotting ---
        if trace is not None:
            # Record current evaluation count and current best found so far
            trace.append((problem.state.evaluations, problem.state.current_best.y))

        new_population = []
        
        # Elitism: Keep the best
        best_idx = np.argmax(fitness)
        new_population.append(population[best_idx].copy())
        
        # Generate offspring
        while len(new_population) < population_size:
            if problem.state.evaluations >= BUDGET:
                break

            # Selection (Tournament k=2)
            # Selection (Tournament k=3)
            # Selection (Tournament k=3)
            # Selection (Adaptive Tournament)
            progress = problem.state.evaluations / BUDGET
            k = 4 if progress < 0.5 else 5

            candidates = np.random.choice(population_size, k, replace=False)
            best_idx = candidates[np.argmax(fitness[candidates])]
            parent1 = population[best_idx]

            candidates = np.random.choice(population_size, k, replace=False)
            best_idx = candidates[np.argmax(fitness[candidates])]
            parent2 = population[best_idx]

        
            # Crossover (Uniform)
            offspring = parent1.copy()
            if np.random.random() < crossover_rate:
                mask = np.random.random(n_dim) < 0.5
                offspring[mask] = parent2[mask]


            adaptive_mut = mutation_rate * (1 - 0.8 * progress)

            # Mutation (Bit-flip)
            # Mutation (Bit-flip)
            mutation_mask = np.random.random(n_dim) < mutation_rate
            if np.any(mutation_mask):
                offspring[mutation_mask] = 1 - offspring[mutation_mask]

            # Local search (only sometimes, to save budget)
            if np.random.random() < 0.3:
                offspring = local_search(offspring, problem, max_tries=2)

            new_population.append(offspring)

        
        # Update population
        population = np.array(new_population)
        
        # Evaluate New Population
        current_gen_fitness = []
        for i in range(len(population)):
            if problem.state.evaluations < BUDGET:
                f = problem(population[i])
                current_gen_fitness.append(f)
            else:
                break
        
        fitness = np.array(current_gen_fitness)

    # Final record
    if trace is not None:
        trace.append((problem.state.evaluations, problem.state.current_best.y))

def create_problem(dimension: int, fid: int) -> Tuple[ioh.problem.PBO, ioh.logger.Analyzer]:
    problem = get_problem(fid, dimension=dimension, instance=1, problem_class=ProblemClass.PBO)
    l = logger.Analyzer(
        root="data", 
        folder_name="run", 
        algorithm_name="genetic_algorithm", 
        algorithm_info="Practical assignment of the EA course",
    )
    problem.attach_logger(l)
    return problem, l


if __name__ == "__main__":
    # Example hyperparameters (replace with your tuning results)
    best_pop_size = 20
    best_mut_rate = 0.02
    best_cx_rate = 0.6

    # Run LABS (F18)
    F18, _logger = create_problem(dimension=50, fid=18)
    for run in range(20): 
        studentnumber1_studentnumber2_GA(F18, best_pop_size, best_mut_rate, best_cx_rate)
        F18.reset() 
    _logger.close() 

    # Run N-Queens (F23)
    F23, _logger = create_problem(dimension=49, fid=23)
    for run in range(20): 
        studentnumber1_studentnumber2_GA(F23, best_pop_size, best_mut_rate, best_cx_rate)
        F23.reset()
    _logger.close()