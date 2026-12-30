
import gymnasium as gym
import icu_sepsis
import numpy as np
import csv
import os


# Hyperparameters (autoresearch can modify these)
learning_rate = 0.01
discount_factor = 1.0

initial_epsilon = 1.0
epsilon = initial_epsilon
epsilon_decay = 0.995
min_epsilon = 0.05


# Experiment settings
episodes = 10000
evaluating_episodes = 10000

training_seed = 42
evaluation_seed = 10000


# Create environment
env = gym.make('Sepsis/ICU-Sepsis-v2')


# Method to choose action according to epsilon greedy
def epsilon_greedy(state, info, q_table, epsilon):
    random_number = np.random.random()

    if random_number < epsilon:
        action = np.random.choice(info["admissible_actions"])

    else:
        actions = info["admissible_actions"]
        q_values = q_table[state, actions]
        greediest_action = np.argmax(q_values)
        action = actions[greediest_action]

    return action


training = True


# Experiment ID
if training:
    if os.path.exists("experiment_id.npy"):
        experiment_id = int(np.load("experiment_id.npy")) + 1
    else:
        experiment_id = 1

    np.save("experiment_id.npy", experiment_id)

else:
    experiment_id = int(np.load("experiment_id.npy"))


if training:

    # Initialize fresh Q-table
    q_table = np.zeros((716, 25))

    # Reset epsilon
    epsilon = initial_epsilon

    # Set training random seed
    np.random.seed(training_seed)

    # Training loop
    episode_rewards = []

    for episode in range(episodes):

        if episode == 0:
            state, info = env.reset(seed=training_seed)
        else:
            state, info = env.reset()

        total_reward = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):

            # Select action via epsilon-greedy method
            action = epsilon_greedy(state, info, q_table, epsilon)

            # Take a step
            next_state, reward, terminated, truncated, next_info = env.step(action)

            # Q-learning update
            current_q_value = q_table[state, action]

            if terminated:
                max_q_value = 0
            else:
                max_q_value = np.max(
                    q_table[next_state, next_info["admissible_actions"]]
                )

            new_q_value = current_q_value + learning_rate * (
                reward + discount_factor * max_q_value - current_q_value
            )

            q_table[state, action] = new_q_value

            state = next_state
            info = next_info
            total_reward += reward

        # Decay epsilon
        epsilon = max(min_epsilon, epsilon * epsilon_decay)

        episode_rewards.append(total_reward)


    # Calculate training results
    training_average_reward = np.mean(episode_rewards)

    print("Training average reward:", training_average_reward)
    print("Training survival rate:", training_average_reward * 100, "%")
    print("Final epsilon:", epsilon)


    # Save Q-table separately for this experiment
    np.save(f"q_table_experiment_{experiment_id}.npy", q_table)

    # Save training average reward
    np.save(
        f"training_reward_experiment_{experiment_id}.npy",
        training_average_reward
    )


    env.close()


else:

    # Evaluation

    # Load Q-table from the corresponding experiment
    trained_q_table = np.load(
        f"q_table_experiment_{experiment_id}.npy"
    )

    # Evaluation random seed
    evaluating_episode_rewards = []

    for i in range(evaluating_episodes):

        state, info = env.reset(seed=evaluation_seed + i)

        total_reward = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):

            # Choose the highest valued admissible action
            actions = info["admissible_actions"]
            q_values = trained_q_table[state, actions]

            greediest_action = np.argmax(q_values)
            action = actions[greediest_action]

            # Take action
            next_state, reward, terminated, truncated, next_info = env.step(action)

            # Update state information
            state = next_state
            info = next_info

            total_reward += reward

        evaluating_episode_rewards.append(total_reward)


    # Calculate evaluation results
    evaluation_average_reward = np.mean(evaluating_episode_rewards)
    survival_rate = evaluation_average_reward * 100

    print("Evaluation episodes:", evaluating_episodes)
    print("Evaluation average reward:", evaluation_average_reward)
    print("Evaluation survival rate:", survival_rate, "%")


    # Load training result
    training_average_reward = np.load(
        f"training_reward_experiment_{experiment_id}.npy"
    )


    # Save experiment results to CSV
    results_file = "results.csv"

    file_exists = os.path.isfile(results_file)

    with open(results_file, "a", newline="") as file:

        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "experiment_id",
                "learning_rate",
                "discount_factor",
                "initial_epsilon",
                "epsilon_decay",
                "min_epsilon",
                "training_average_reward",
                "evaluation_average_reward",
                "evaluation_survival_rate",
                "training_seed",
                "evaluation_seed"
            ])

        writer.writerow([
            experiment_id,
            learning_rate,
            discount_factor,
            initial_epsilon,
            epsilon_decay,
            min_epsilon,
            training_average_reward,
            evaluation_average_reward,
            survival_rate,
            training_seed,
            evaluation_seed
        ])


    env.close()
