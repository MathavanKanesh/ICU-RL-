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
Exploitation --> Maxvalue(Greedy)
Exploration --> Random action selection 
Epsilon --> Probability that determines how often the agent explores 
--> Gradually decrease epsilon 



Results: 
Initial experiment: 1000 episodes
Random Baseline: 