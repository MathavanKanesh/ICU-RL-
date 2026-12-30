# AUTORESEARCH — ICU-RL

## OBJECTIVE

Optimize the hyperparameters of the tabular Q learning agent in "train-evaluate.py" to maximize evaluation average reward in the "Sepsis/ICU-Sepsis-v2" environment.

The goal: Identify hyperparameter configuration that gives strongest and most consistent evaluation performance.

## HYPERPARAMETERS TO OPTIMIZE

The agent may modify only the following five hyperparameters:

1. `learning_rate`
2. `discount_factor`
3. `epsilon` (initial exploration probability)
4. `epsilon_decay`
5. `min_epsilon`

### Search Ranges

 0.001< Learning rate <   0.1 
 0.90 < Discount factor <1.0 
 0.5 < Initial epsilon <1.0
 0.9< Epsilon decay < 0.9999 
 0.01 < Minimum epsilon < 0.1 

Constraints:
- Initial epsilon must be greater than or equal to minimum epsilon.
- Epsilon decay must be greater than 0 and less than or equal to 1.
- All hyperparameters must remain within their specified ranges.

## FIXED EXPERIMENT CONFIGURATION

The following must remain unchanged:

- Environment: `Sepsis/ICU-Sepsis-v2`
- Training episodes: 10,000 per experiment
- Evaluation episodes: 10,000 per experiment
- Q-table dimensions: 716 × 25
- Q-table initialization: zeros
- Action selection: epsilon-greedy
- Available actions: `admissible_actions`
- Learning algorithm: standard tabular Q-learning
- Reward structure
- State and action representations

Every experiment must start with a fresh Q-table and the configured initial epsilon. Never load a Q-table from a previous experiment.

## EVALUATION

After training, evaluate the learned policy using a greedy strategy.

- Select the highest-valued admissible action.
- Do not update the Q-table during evaluation.
- Use evaluation average reward as the primary optimization metric.
- Use the same evaluation methodology for every experiment.

The environment provides a terminal reward of +1 for survival and 0 for death. Therefore, average reward corresponds to the simulated survival proportion.

## EXPERIMENT RULES

1. Modify only the five permitted hyperparameters.
2. Do not modify the Q-learning update equation.
3. Do not modify the epsilon-greedy action-selection function.
4. Do not modify the environment or reward structure.
5. Do not change training or evaluation episode budgets.
6. Do not change the evaluation methodology.
7. Start every experiment with a fresh Q-table.
8. Save each experiment's Q-table separately.
9. Preserve the best-performing Q-table.
10. Record every experiment, including unsuccessful experiments.
11. Do not select configurations based on training reward alone.
12. Do not modify code simply to produce a higher evaluation score.

## RESULTS TRACKING

Maintain a `results.csv` file containing:

- Experiment number
- Learning rate
- Discount factor
- Initial epsilon
- Epsilon decay
- Minimum epsilon
- Training average reward
- Evaluation average reward
- Evaluation survival rate

Preserve the hyperparameter configuration and Q-table associated with the best experiment.

## OPTIMIZATION STRATEGY

1. Run the current hyperparameter configuration as the reference experiment.
2. Explore different combinations of the five permitted hyperparameters.
3. Compare evaluation average rewards across experiments.
4. Use previous experiment results to guide subsequent configurations.
5. Retain promising configurations for further testing.
6. Evaluate promising configurations using multiple independent training runs.
7. Prefer configurations with consistently strong performance rather than relying on a single high-scoring experiment.

## FINAL OBJECTIVE

Identify a well-performing and reproducible tabular Q-learning configuration for the ICU-Sepsis-v2 simulation.

Compare the final configuration against the random admissible-action baseline.

Results from this simulator must not be interpreted as evidence of improved outcomes for real ICU patients.


## REPRODUCIBILITY

- Use the same fixed evaluation seeds for every experiment.
- Do not change evaluation seeds during hyperparameter optimization.
- Training and evaluation must use separate random seeds.
- Use multiple independent training seeds when validating promising configurations.
- Record the random seeds used for each experiment.

## EXPERIMENT ID AND FILE MANAGEMENT

- Every experiment must have a unique experiment ID.
- Experiment IDs must be assigned automatically or incremented for every run.
- Never overwrite a previous experiment's Q-table.
- Save the best-performing Q-table and its corresponding hyperparameters.
- Preserve all previous experiment results.

## STATISTICAL VALIDATION

- A single high evaluation score does not establish that a configuration is better.
- Re-run promising configurations using multiple independent training seeds.

## EXPERIMENT EXECUTION

For every experiment:

1. Modify the permitted hyperparameters in train-evaluate.py.
2. Set `training = True`.
3. Execute train-evaluate.py to train a fresh Q-table.
4. Save the resulting Q-table.
5. Set `training = False`.
6. Execute train-evaluate.py again to evaluate the newly trained Q-table.
7. Record the evaluation results in results.csv.
8. Preserve the Q-table and hyperparameters for the experiment.

Do not evaluate a Q-table from a previous experiment.
Do not skip either the training or evaluation stage.