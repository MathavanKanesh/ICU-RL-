import gymnasium as gym
import icu_sepsis
import numpy as np


# Create environment
env = gym.make('Sepsis/ICU-Sepsis-v2')

# Method to choose action according to epsilon greedy 
def epsilon_greedy(state, info, q_table, epsilon):
    random_number = np.random.random() # Compare this number with epsilon 
    if random_number < epsilon:
        action = np.random.choice(info["admissible_actions"])

    else:
        actions = info["admissible_actions"]
        q_values = q_table[state, actions]
        greediest_action = np.argmax(q_values)  # For random baseline delete these 2 lines so that it always randomly chooses an asmissible action 
        action = actions[greediest_action] #



    return action 


training = False

if training: 
    # Load Q table 
    q_table = np.load("q_table.npy") # np.load("q_table.npy") after first iteration 

    # Q learning parameters
    learning_rate = 0.01
    discount_factor = 1.0

    # Epsilon-Greedy parameters
    epsilon = float(np.load("epsilon.npy")) # Load float(np.load("epsilon.npy")) after first iteration 
    epsilon_decay = 0.995
    min_epsilon = 0.05

    #Training loop 
    episodecount = np.load("episodecount.npy") # after first iteration load episodecount = np.load("episodecount.npy")
    episode_rewards = []
    episodes = 10000
    count = 0

    for episode in range(episodes):

        state, info = env.reset()
        total_reward = 0 
        terminated = False
        truncated = False

        while not (terminated or truncated):

            # Select action via epsilon-greedy method 
            action = epsilon_greedy(state, info, q_table, epsilon)

            #Take a step 
            next_state, reward, terminated, truncated, next_info = env.step(action)

            #Q learning update 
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
        count += 1
        episode_rewards.append(total_reward)

    env.close()
    np.save("q_table.npy", q_table)
    episodecount = np.append(episodecount, episodes)
    print(episodecount)
    np.save("episodecount.npy", episodecount)

    print("Average reward:", np.mean(episode_rewards))
    print("Survival rate:", np.mean(episode_rewards) * 100, "%")
    print("Epsilon:", epsilon)
    np.save("epsilon.npy", epsilon)


else: 
    # Evaluation

    #Load trained q table 
    trained_q_table = np.load("q_table.npy")

    evaluating_episodes = 10000
    evaluating_episode_rewards = []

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