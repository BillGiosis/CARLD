"""
RL Agent for continual learning adaptation.

Supports dynamic task counts and model-based parameter limits.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.logger import configure as configure_sb3_logger
from typing import Dict, Tuple


class ContinualLearningEnv(gym.Env):
    """
    Custom Gym environment for continual learning.

    State Space:
        - Current accuracy (0-1)
        - Forgetting rate (0-1)
        - Memory usage (normalized 0-1)
        - Compute cost (normalized 0-1)
        - Current task ID (normalized)
        - Number of parameters (normalized)

    Action Space (Discrete):
        0: Do nothing
        1: Expand replay buffer
        2: Distill replay buffer
        3-6: Freeze layer 1-4
        7-10: Expand network layer 1-4
    """

    def __init__(
        self,
        reward_params: Dict = None,
        max_memory_mb: float = 1000.0,
        max_params: int = 27_000_000, # 105% of ResNet50 as default
        total_tasks: int = 6 # Added dynamic total_tasks
    ):
        super().__init__()

        # Action Space
        self.action_space = spaces.Discrete(11)

        # Observation Space (Normalized 0-1)
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(6,), dtype=np.float32
        )

        # Reward parameters
        if reward_params is None:
            reward_params = {
                'rho': 10.0,
                'lambda_memory': 0.5,
                'lambda_compute': 0.01,
                'forgetting_penalty': 5.0
            }
        self.reward_params = reward_params

        # Normalization factors
        self.max_memory_mb = max_memory_mb
        self.max_params = max_params
        self.total_tasks = float(total_tasks) # Use the dynamic value

        # State tracking
        self.current_state = None

    def reset(self, seed=None, _options=None):
        """Reset environment."""
        super().reset(seed=seed)

        # Initial state
        self.current_state = np.array([
            0.0,  # accuracy
            0.0,  # forgetting
            0.2,  # memory usage
            0.0,  # compute cost
            0.0,  # task id
            0.2   # parameters
        ], dtype=np.float32)

        return self.current_state, {}

    def update_state(
        self,
        accuracy: float,
        forgetting: float,
        memory_mb: float,
        compute_cost: float,
        task_id: int,
        num_params: int
    ):
        """Update the environment state based on current metrics."""
        self.current_state = np.array([
            accuracy,
            forgetting,
            min(memory_mb / self.max_memory_mb, 1.0),
            min(compute_cost / 5000.0, 1.0),  # Normalize to max seconds
            min(task_id / self.total_tasks, 1.0), # Normalized by actual total tasks
            min(num_params / self.max_params, 1.0)
        ], dtype=np.float32)

    def step(self, _action: int):
        """
        Take an action and return next state, reward, done, info.
        Note: The actual state update is done externally via update_state()
        """
        # Compute reward based on current state
        accuracy = self.current_state[0]
        forgetting = self.current_state[1]
        memory_usage = self.current_state[2]
        compute_cost = self.current_state[3]
        param_usage = self.current_state[5]

        # Base Reward
        reward = (
            self.reward_params['rho'] * accuracy
            - self.reward_params['forgetting_penalty'] * forgetting
            - self.reward_params['lambda_memory'] * memory_usage
            - self.reward_params['lambda_compute'] * compute_cost
        )

        # Strict Constraint Penalties
        if param_usage > 0.99:
             reward -= 50.0 #  penalty to prevent network expansion beyond upper bound

        # Episode continues (never ends in continual learning context)
        terminated = False
        truncated = False

        info = {
            'accuracy': accuracy,
            'forgetting': forgetting,
            'memory_usage': memory_usage,
            'param_usage': param_usage
        }

        return self.current_state, reward, terminated, truncated, info

    def render(self):
        """Render current state."""
        if self.current_state is not None:
            print(f"State: Acc={self.current_state[0]:.3f}, "
                  f"Forget={self.current_state[1]:.3f}, "
                  f"Mem={self.current_state[2]:.3f}, "
                  f"Params={self.current_state[5]:.3f}")


class ContinualLearningAgent:
    """
    RL Agent that decides actions for continual learning.
    Supports DQN and PPO algorithms.
    """

    def __init__(
        self,
        algorithm: str = 'dqn',
        learning_rate: float = 0.0003,
        gamma: float = 0.99,
        reward_params: Dict = None,
        max_params: int = 27_000_000,
        total_tasks: int = 6, # Added dynamic task count
        device: str = 'cuda',
        # Epsilon params passed from config
        exploration_fraction: float = 0.5,
        exploration_initial_eps: float = 1.0,
        exploration_final_eps: float = 0.05
    ):
        self.algorithm = algorithm.lower()
        self.device = device

        # Create environment with constraints
        self.env = ContinualLearningEnv(
            reward_params=reward_params,
            max_params=max_params,
            total_tasks=total_tasks
        )

        policy_kwargs = {}
        if self.device == 'cuda':
            policy_kwargs["optimizer_class"] = torch.optim.Adam
            policy_kwargs["optimizer_kwargs"] = {"fused": True}
        # -----------------------------------------------------------------

        # Create RL agent
        if self.algorithm == 'dqn':
            self.agent = DQN(
                'MlpPolicy',
                self.env,
                learning_rate=learning_rate,
                gamma=gamma,
                buffer_size=10000,
                learning_starts=10,
                batch_size=32,
                tau=0.005,
                exploration_fraction=exploration_fraction,
                exploration_initial_eps=exploration_initial_eps,
                exploration_final_eps=exploration_final_eps,
                device=device,
                verbose=0,
                policy_kwargs=policy_kwargs # Pass config
            )
        elif self.algorithm == 'ppo':
            self.agent = PPO(
                'MlpPolicy',
                self.env,
                learning_rate=learning_rate,
                gamma=gamma,
                n_steps=128,
                batch_size=32,
                n_epochs=5,
                device=device,
                verbose=0,
                policy_kwargs=policy_kwargs # Pass config
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        self.agent.set_logger(configure_sb3_logger(folder=None, format_strings=[]))
        self.action_history = []

        # Store replay buffer enabled status
        self.replay_buffer_enabled = True

    def _metrics_to_state(
        self,
        accuracy: float,
        forgetting: float,
        memory_mb: float,
        compute_cost: float,
        task_id: int,
        num_params: int
    ) -> np.ndarray:
        """Convert metrics to a normalized RL state vector."""
        self.env.update_state(
            accuracy=accuracy,
            forgetting=forgetting,
            memory_mb=memory_mb,
            compute_cost=compute_cost,
            task_id=task_id,
            num_params=num_params
        )
        return self.env.current_state.copy()

    def _compute_reward(self, state: np.ndarray, action_id: int) -> float:
        """Compute reward for a given post-action state."""
        self.env.current_state = state.copy()
        _, reward, _, _, _ = self.env.step(action_id)
        return float(reward)

    def set_replay_buffer_enabled(self, enabled: bool):
        """Set whether replay buffer is enabled"""
        self.replay_buffer_enabled = enabled

    def select_action(
        self,
        accuracy: float,
        forgetting: float,
        memory_mb: float,
        compute_cost: float,
        task_id: int,
        num_params: int,
        can_expand_buffer: bool = True,
        deterministic: bool = False
    ) -> Tuple[int, str]:
        """
        Select an action based on current state.

        Returns:
            action_id: Integer action
            action_name: Action name
        """
        # Update environment state
        self.env.update_state(
            accuracy, forgetting, memory_mb,
            compute_cost, task_id, num_params
        )

        # Get action from agent
        action, _ = self.agent.predict(
            self.env.current_state,
            deterministic=deterministic
        )

        action_id = int(action)

        # Replay Buffer Check
        if not self.replay_buffer_enabled and action_id in [1, 2]:
            print(f"RL selected action {action_id} (buffer-related) but replay buffer is disabled - overriding to do_nothing")
            action_id = 0
        elif action_id == 1 and not can_expand_buffer:
            print("RL selected expand_buffer but it is currently full - overriding to do_nothing")
            action_id = 0

        param_usage = num_params / self.env.max_params
        if param_usage > 0.99 and action_id in [7, 8, 9, 10]:
            print(
                f"Expansion Limit: Attempted expansion (Action {action_id}) "
                f"at full capacity - Overriding to do_nothing"
            )
            action_id = 0

        # Map action to name
        action_names = {
            0: "do_nothing",
            1: "expand_buffer",
            2: "distill_buffer",
            3: "freeze_layer1",
            4: "freeze_layer2",
            5: "freeze_layer3",
            6: "freeze_layer4",
            7: "expand_layer1",
            8: "expand_layer2",
            9: "expand_layer3",
            10: "expand_layer4"
        }

        action_name = action_names.get(action_id, "unknown")
        self.action_history.append((task_id, action_name))

        return action_id, action_name

    def update(
        self,
        accuracy: float,
        forgetting: float,
        memory_mb: float,
        compute_cost: float,
        task_id: int,
        num_params: int
    ):
        """
        Update using current state only. Used as a backup function
        Prefer update_from_transition().
        """
        state = self._metrics_to_state(
            accuracy=accuracy,
            forgetting=forgetting,
            memory_mb=memory_mb,
            compute_cost=compute_cost,
            task_id=task_id,
            num_params=num_params
        )
        self.update_from_transition(
            prev_metrics={
                'accuracy': accuracy,
                'forgetting': forgetting,
                'memory_mb': memory_mb,
                'compute_cost': compute_cost,
                'task_id': task_id,
                'num_params': num_params
            },
            action_id=0,
            next_metrics={
                'accuracy': float(state[0]),
                'forgetting': float(state[1]),
                'memory_mb': memory_mb,
                'compute_cost': compute_cost,
                'task_id': task_id,
                'num_params': num_params
            }
        )

    def update_from_transition(
        self,
        prev_metrics: Dict[str, float],
        action_id: int,
        next_metrics: Dict[str, float],
        extra_reward_penalty: float = 0.0
    ):
        """
        Update the RL agent using an explicit (state, action, reward, next_state) transition.
        """
        prev_state = self._metrics_to_state(
            accuracy=prev_metrics['accuracy'],
            forgetting=prev_metrics['forgetting'],
            memory_mb=prev_metrics['memory_mb'],
            compute_cost=prev_metrics['compute_cost'],
            task_id=int(prev_metrics['task_id']),
            num_params=int(prev_metrics['num_params'])
        )
        next_state = self._metrics_to_state(
            accuracy=next_metrics['accuracy'],
            forgetting=next_metrics['forgetting'],
            memory_mb=next_metrics['memory_mb'],
            compute_cost=next_metrics['compute_cost'],
            task_id=int(next_metrics['task_id']),
            num_params=int(next_metrics['num_params'])
        )
        reward = self._compute_reward(next_state, action_id) + float(extra_reward_penalty)

        if self.algorithm == 'dqn':
            try:
                if not hasattr(self.agent, "_logger"):
                    self.agent.set_logger(configure_sb3_logger(folder=None, format_strings=[]))

                obs = np.asarray(prev_state, dtype=np.float32).reshape(1, -1)
                next_obs = np.asarray(next_state, dtype=np.float32).reshape(1, -1)
                actions = np.array([[int(action_id)]], dtype=np.int64)
                rewards = np.array([reward], dtype=np.float32)
                dones = np.array([0.0], dtype=np.float32)

                self.agent.replay_buffer.add(
                    obs=obs,
                    next_obs=next_obs,
                    action=actions,
                    reward=rewards,
                    done=dones,
                    infos=[{}]
                )

                self.agent.num_timesteps += 1
                self.agent._on_step()

                if self.agent.num_timesteps > self.agent.learning_starts:
                    self.agent.train(
                        gradient_steps=1,
                        batch_size=self.agent.batch_size
                    )
            except Exception as e:
                print(f"[WARNING] Transition-based DQN update failed ({e}), falling back to learn(total_timesteps=1).")
                self.agent.learn(total_timesteps=1, reset_num_timesteps=False)
        else:
            # PPO fallback: keep existing behavior if not using DQN.
            self.env.current_state = next_state.copy()
            self.agent.learn(total_timesteps=1, reset_num_timesteps=False)

    def train(self, total_timesteps: int = 10000):
        """Train the agent."""
        self.agent.learn(total_timesteps=total_timesteps)

    def save(self, path: str):
        """Save the agent."""
        self.agent.save(path)

    def load(self, path: str):
        """Load the agent."""
        if self.algorithm == 'dqn':
            self.agent = DQN.load(path, env=self.env, device=self.device)
        elif self.algorithm == 'ppo':
            self.agent = PPO.load(path, env=self.env, device=self.device)

    def get_action_distribution(self) -> Dict[str, int]:
        """Get distribution of actions taken."""
        from collections import Counter
        action_counts = Counter([action for _, action in self.action_history])
        return dict(action_counts)


def create_rl_agent(
    algorithm: str = 'dqn',
    config: Dict = None,
    device: str = 'cuda',
    model: nn.Module = None
) -> ContinualLearningAgent:
    """
    Factory function to create an RL agent with dynamic parameter limits.
    """
    if config is None:
        config = {}

    reward_params = config.get('reward', {
        'rho': 10.0,
        'lambda_memory': 0.5,
        'lambda_compute': 0.05,
        'forgetting_penalty': 5.0
    })

    # Parameter limit calculation based on provided model or config
    if model is not None:
        base_params = sum(p.numel() for p in model.parameters())
        max_ratio = config.get('benchmark', {}).get('max_params_ratio', 1.05)
        strict_max_params = int(base_params * max_ratio)
    else:
        # Fallback if model not provided
        print("[WARNING] No model provided to calculate max parameter count. Using ResNet-50 Limit.")
        strict_max_params = int(25_600_000 * 1.05)

    # Extract Total Tasks (Defaults to 6 for CLAD-C if not specified)
    total_tasks = config.get('benchmark', {}).get('num_tasks', 6)

    # Extract Exploration Params
    rl_config = config.get('rl_agent', {})

    agent = ContinualLearningAgent(
        algorithm=algorithm,
        learning_rate=rl_config.get('learning_rate', 0.0003),
        gamma=rl_config.get('gamma', 0.99),
        reward_params=reward_params,
        max_params=strict_max_params,
        total_tasks=total_tasks, # Pass the task count
        device=device,
        # Exploration params
        exploration_initial_eps=rl_config.get('epsilon_start', 1.0),
        exploration_final_eps=rl_config.get('epsilon_end', 0.05),
        exploration_fraction=0.5
    )

    return agent
