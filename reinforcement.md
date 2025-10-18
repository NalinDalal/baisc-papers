# Reinforcement Learning

Now we’re in a world where the model learns by **doing**. No labeled data, just an agent interacting with an environment, trying to maximize a reward.

## The Core Idea

An **agent** takes **actions** in an **environment**, observes **states** and **rewards**, and learns a **policy** to maximize cumulative reward over time.

**Key Components**:

- **State ($s$)**: Description of the environment (e.g., position in a game).
- **Action ($a$)**: What the agent does (e.g., move left).
- **Reward ($r$)**: Feedback signal (e.g., +1 for scoring, -1 for crashing).
- **Policy ($\pi$)**: Strategy mapping states to actions, $\pi(s) \to a$ or $\pi(a|s)$ for probabilistic policies.
- **Value Function**: Expected cumulative reward starting from state $s$ (or state-action pair).

**Goal**: Find optimal policy $\pi^*$ that maximizes expected cumulative reward:

$$
J(\pi) = E\left[ \sum_{t=0}^\infty \gamma^t r_t \right]
$$

where $\gamma \in [0,1)$ is the discount factor (future rewards matter less).

## The Setup

**Markov Decision Process (MDP)**:

- States $S$, actions $A$, transition probabilities $p(s_{t+1} | s_t, a_t)$, reward function $r(s_t, a_t)$.
- Agent’s job: Learn $\pi^*$ given interactions with the MDP.

**Types of RL**:

- **Model-based**: Learn the transition model $p(s_{t+1} | s_t, a_t)$ and plan.
- **Model-free**: Learn directly from experience without modeling the environment.

## Key Algorithms

### 1. Value-Based Methods (e.g., Q-Learning)

**Idea**: Learn the value of actions in states, then pick the best action.

**Q-Function**: Expected cumulative reward for taking action $a$ in state $s$ and following policy $\pi$:

$$
Q^\pi(s, a) = E\left[ r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots | s_t = s, a_t = a \right]
$$

**Q-Learning (off-policy)**:

- Update rule:
  $$
  Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]
  $$
  where $\alpha$ is the learning rate, $s'$ is the next state.
- Policy: $\pi(s) = \arg\max_a Q(s, a)$ (greedy).

**Pros**:

- Simple, works well for small, discrete state-action spaces.
- Off-policy: Learns even if exploring randomly.

**Cons**:

- Struggles with large/continuous spaces.
- Requires exploration (e.g., $\epsilon$-greedy).

**Deep Q-Learning (DQN)**:

- Use a neural net to approximate $Q(s, a)$.
- Stabilize with experience replay and target networks.

### 2. Policy-Based Methods (e.g., REINFORCE)

**Idea**: Directly learn the policy $\pi(a|s; \theta)$ (e.g., a neural net with parameters $\theta$).

**Objective**: Maximize expected reward:

$$
J(\theta) = E\left[ \sum_{t=0}^\infty \gamma^t r_t \right]
$$

**REINFORCE**:

- Update $\theta$ using gradient ascent:
  $$
  \nabla J(\theta) \approx \sum_t \nabla_\theta \log \pi(a_t | s_t; \theta) \cdot G_t
  $$
  where $G_t = \sum_{k=t}^\infty \gamma^{k-t} r_k$ is the cumulative reward from time $t$.

**Pros**:

- Works for continuous actions.
- Naturally handles stochastic policies.

**Cons**:

- High variance in updates (slow learning).
- Needs good exploration.

**Improvement**: Add a baseline (e.g., value function) to reduce variance (e.g., Actor-Critic methods).

### 3. Actor-Critic Methods

**Idea**: Combine value-based (critic) and policy-based (actor) approaches.

- **Actor**: Learns policy $\pi(a|s; \theta)$.
- **Critic**: Learns value function $V(s)$ or $Q(s, a)$ to guide the actor.

**Advantage Actor-Critic (A2C)**:

- Use advantage function: $A(s, a) = Q(s, a) - V(s)$.
- Update actor: $\nabla_\theta \log \pi(a|s; \theta) \cdot A(s, a)$.
- Update critic: Minimize TD error.

**Pros**:

- Lower variance than REINFORCE.
- Scales to complex tasks.

**Cons**:

- More complex to implement.
- Sensitive to hyperparameters.

### Exploration vs. Exploitation

**Problem**: Agent must balance trying new actions (exploration) vs. using known good actions (exploitation).

**Solutions**:

- **$\epsilon$-greedy**: Pick random action with probability $\epsilon$, else best action.
- **Softmax**: Sample actions based on $Q$-values or policy probabilities.
- **Upper Confidence Bound (UCB)**: Prioritize actions with high uncertainty.
- **Thompson Sampling**: Sample from a posterior over policies.

## Challenges in RL

- **Sparse Rewards**: Hard to learn when rewards are rare (e.g., winning a long game).
  - **Fix**: Reward shaping, curiosity-driven exploration.
- **Sample Efficiency**: RL needs tons of interactions.
  - **Fix**: Replay buffers, off-policy learning, model-based RL.
- **Non-Stationarity**: Environment or policy changes during learning.
  - **Fix**: Target networks, gradual policy updates.
- **Credit Assignment**: Which actions caused the reward?
  - **Fix**: Discounting, eligibility traces.

## Practical Tips

- **Start Simple**: Test on small environments (e.g., GridWorld, CartPole).
- **Normalize Inputs**: Standardize states/rewards for stability.
- **Tune Hyperparameters**: Learning rate, discount factor $\gamma$, exploration rate $\epsilon$.
- **Use Frameworks**: Try Stable-Baselines3, Ray/RLlib, or OpenAI Gym.
- **Monitor Metrics**: Track cumulative reward, policy entropy, value estimates.

## Why It Matters

- **Real-World Applications**: Robotics, game AI, autonomous driving, resource management.
- **Flexibility**: Handles sequential decision-making where supervised learning fails.
- **Foundation for AGI**: Learning from interaction is closer to how humans learn.
