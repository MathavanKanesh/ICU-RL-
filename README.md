# ICU-RL-
Reinforcement learning for Personalized ICU treatment strategies 

An agent makes a choice and based on impact on patient it gets a reward 

Q-learning: Update an esimate using : ![alt text](image.png)
- Q-value: Q(s,a) --> Expected future reqard from taking action "a" in state "s" 

Basic learning cycle: 
1) Observe current state 
2) Choose an action 
3) Receive an award and next state 
4) Update the Q-table 
--> Repeat over many episodes 

Q-table: 
A table with 716 rows (one for each state), 25 columns (one for each action )
Each cell: The agent's estimated value of taking that action in that state 


Epsilon-greedy action selection: 
Exploitation --> Maxvalue (Greedy)
Exploration --> Random action selection 
Epsilon --> Probability that determines how often the agent explores 
--> Gradually decrease epsilon 



Results: 
Hyperparameters: Learning rate 0.01, Discount factor 1.0, initial epsilon 1.0, epsilon decay 0.995, Minimum epsilon 0.05
For 5 trials of 10000 episodes

Random Baseline --> Mean Average Reward: 0.78306
Q-Learning --> Mean Average Reward: 0.79620

Hyperparameter tuning via AI agent: 
Results based on guidelines provided in program.md: 
