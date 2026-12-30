# Save current state and continue experiments 

import gymnasium as gym
import icu_sepsis

env = gym.make('Sepsis/ICU-Sepsis-v2')

state, info = env.reset(seed=42)

for i in range (10): 
    print('Initial state:', state)
    print('Extra info:', info)
    # Select an admissible action
    action = info['admissible_actions'][0]
    next_state, reward, terminated, truncated, info = env.step(action)
    
    print(f'\nTaking action {action}:')
    print('Next state:', next_state)
    print('Reward:', reward)
    print('Terminated:', terminated)
    print('Truncated:', truncated)
    
    state = next_state 
    if terminated or truncated: 
        print("Episode ended")
        break 

env.close()
