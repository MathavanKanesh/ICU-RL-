
import gymnasium as gym
import icu_sepsis
import numpy as np


# Create environment
env = gym.make('Sepsis/ICU-Sepsis-v2')

# Load trained Q table
trained_q_table = np.load("q_table.npy")

# Evaluation parameters
evaluating_episodes = 10000
evaluating_episode_rewards = []

# Evaluation loop
for i in range(evaluating_episodes):

    state, info = env.reset()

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
survival_rate = np.mean(evaluating_episode_rewards) * 100

print("Evaluation episodes:", evaluating_episodes)
print("Evaluation average reward:", np.mean(evaluating_episode_rewards))
print("Evaluation survival rate:", survival_rate, "%")

env.close()
