import numpy as np
# you need to install this package `ioh`. Please see documentations here: 
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
from ioh import get_problem, logger, ProblemClass

budget = 5000
dimension = 10

# To make your results reproducible (not required by the assignment), you could set the random seed by
# `np.random.seed(some integer, e.g., 42)`

def s4556534_studentnumber2_ES(problem):

    dim = problem.meta_data.n_variables
    
    parent_x = np.random.uniform(-5, 5, dim)
    parent_f = problem(parent_x)

    #ES parameters
    sigma = 0.6       
    c = 0.82          
    k = 10           
    success_count = 0 
    generation = 0    

   
  
    while problem.state.evaluations < budget:
        

        # Mutation 
        mutation = np.random.normal(0, 1, dim)
        child_x = parent_x + sigma * mutation
        
        # Clamping/Clipping
        child_x = np.clip(child_x, -5, 5)

        # Evaluation
        child_f = problem(child_x)

        # Selection - (1+1) Strategy
        if child_f < parent_f:
            parent_x = child_x
            parent_f = child_f
            success_count += 1
            
        # (Step-size Adaptation - 1/5th Rule)
        generation += 1
        if generation % k == 0:
            success_rate = success_count / k
            if success_rate > 0.2: 
                sigma = sigma / c
            elif success_rate < 0.2: 
                sigma = sigma * c
            
            success_count = 0
            
def create_problem(fid: int):
    # Declaration of problems to be tested.
    problem = get_problem(fid, dimension=dimension, instance=1, problem_class=ProblemClass.BBOB)

    # Create default logger compatible with IOHanalyzer
    # `root` indicates where the output files are stored.
    # `folder_name` is the name of the folder containing all output. You should compress the folder 'run' and upload it to IOHanalyzer.
    l = logger.Analyzer(
        root="data",  # the working directory in which a folder named `folder_name` (the next argument) will be created to store data
        folder_name="run",  # the folder name to which the raw performance data will be stored
        algorithm_name="evolution strategy",  # name of your algorithm
        algorithm_info="Practical assignment part2 of the EA course",
    )
    # attach the logger to the problem
    problem.attach_logger(l)
    return problem, l


if __name__ == "__main__":
    # this how you run your algorithm with 20 repetitions/independent run
    np.random.seed(42)
    F23, _logger = create_problem(23)
    for run in range(20): 
        s4556534_studentnumber2_ES(F23)
        F23.reset() # it is necessary to reset the problem after each independent run
    _logger.close() # after all runs, it is necessary to close the logger to make sure all data are written to the folder


