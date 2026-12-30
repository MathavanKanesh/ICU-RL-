
import gymnasium as gym
import icu_sepsis

env = gym.make('Sepsis/ICU-Sepsis-v2')

state, info = env.reset(seed=42)
print('Initial state:', state)
print('Extra info:', info)

# Select an action
print("Possible actions:", info['admissible_actions'])
action = info['admissible_actions'][0]

next_state, reward, terminated, truncated, info = env.step(action)

print(f'\nTaking action {action}:')
print('Next state:', next_state)
print('Reward:', reward)
print('Terminated:', terminated)
print('Truncated:', truncated)

env.close()