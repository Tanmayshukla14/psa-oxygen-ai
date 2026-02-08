"""
PSA Cycle Gymnasium Environment

This module implements an OpenAI Gymnasium environment for training
a reinforcement learning agent to optimize PSA cycle timing.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Any, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.psa_model import PSAPhysicsModel, PSAParameters


class PSACycleEnv(gym.Env):
    """
    Gymnasium environment for PSA (Pressure Swing Adsorption) cycle optimization.
    
    The agent learns to optimize:
    - Adsorption time (T_ads): How long each bed adsorbs before switching
    - Equalization time (T_eq): How long pressure equalization occurs
    
    Goal: Maximize oxygen purity and flow while minimizing energy consumption.
    
    State Space (6 continuous values):
        [P1, P2, O2%, Humidity, dP1/dt, dP2/dt]
        
    Action Space (2 continuous values):
        [T_ads_adjustment, T_eq_adjustment] in range [-1, 1]
        Mapped to actual time adjustments of +/- 3 seconds
    
    Reward Function:
        R = α(Purity) + β(Flow) - γ(Energy)
        where α=1.0, β=0.5, γ=0.1
    """
    
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 10}
    
    def __init__(
        self,
        render_mode: Optional[str] = None,
        alpha: float = 3.0,      # Increased purity weight
        beta: float = 0.3,       # Decreased flow weight
        gamma: float = 0.05,     # Decreased energy penalty
        base_t_ads: float = 7.0,
        base_t_eq: float = 1.0,
        max_episode_cycles: int = 50,
        dt: float = 0.1
    ):
        """
        Initialize the PSA environment.
        
        Args:
            render_mode: Rendering mode ('human' or 'rgb_array')
            alpha: Weight for purity in reward function
            beta: Weight for flow in reward function
            gamma: Weight for energy penalty in reward function
            base_t_ads: Base adsorption time in seconds
            base_t_eq: Base equalization time in seconds
            max_episode_cycles: Maximum PSA cycles per episode
            dt: Simulation timestep
        """
        super().__init__()
        
        self.render_mode = render_mode
        
        # Reward weights
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        # Timing parameters
        self.base_t_ads = base_t_ads
        self.base_t_eq = base_t_eq
        self.current_t_ads = base_t_ads
        self.current_t_eq = base_t_eq
        
        # Episode limits
        self.max_episode_cycles = max_episode_cycles
        self.dt = dt
        
        # Physics model
        self.physics = PSAPhysicsModel(dt=dt)
        
        # State bounds for normalization
        self.state_low = np.array([
            50.0,    # P1 min (kPa)
            50.0,    # P2 min (kPa)
            0.21,    # O2% min
            0.0,     # Humidity min
            -50.0,   # dP1/dt min
            -50.0    # dP2/dt min
        ], dtype=np.float32)
        
        self.state_high = np.array([
            300.0,   # P1 max (kPa)
            300.0,   # P2 max (kPa)
            0.95,    # O2% max
            1.0,     # Humidity max
            50.0,    # dP1/dt max
            50.0     # dP2/dt max
        ], dtype=np.float32)
        
        # Observation space: normalized to [0, 1]
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32
        )
        
        # Action space: continuous adjustments in [-1, 1]
        # Maps to [-3, +3] seconds adjustment
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32
        )
        
        # Episode state
        self.current_cycle = 0
        self.current_phase = 'adsorption_a'  # Current PSA phase
        self.phase_step = 0
        self.humidity = 0.5  # Simulated ambient humidity
        
        # Metrics tracking
        self.episode_purity_sum = 0.0
        self.episode_flow_sum = 0.0
        self.episode_energy = 0.0
        self.episode_steps = 0
        
        # History for rendering
        self.history = {
            'p1': [],
            'p2': [],
            'o2': [],
            'flow': [],
            'reward': []
        }
    
    def _normalize_state(self, state_dict: Dict[str, float]) -> np.ndarray:
        """Normalize state values to [0, 1] range."""
        raw_state = np.array([
            state_dict['p1'],
            state_dict['p2'],
            state_dict['o2_purity'],
            self.humidity,
            state_dict['dp1_dt'],
            state_dict['dp2_dt']
        ], dtype=np.float32)
        
        # Clip and normalize with epsilon to prevent division by zero
        clipped = np.clip(raw_state, self.state_low, self.state_high)
        denominator = self.state_high - self.state_low
        denominator = np.where(denominator == 0, 1e-8, denominator)
        normalized = (clipped - self.state_low) / denominator
        
        return normalized
    
    def _calculate_reward(self, state_dict: Dict[str, float]) -> float:
        """
        Calculate reward based on purity, flow, and energy.
        
        R = α(Purity) + β(Flow) - γ(Energy) + bonuses - penalties
        
        Purity is weighted heavily with exponential bonus for high values.
        """
        o2_purity = state_dict['o2_purity']
        
        # Purity term: exponential scaling to reward high purity
        purity_normalized = (o2_purity - 0.21) / (0.95 - 0.21)
        # Exponential bonus for purity > 85%
        if o2_purity >= 0.85:
            purity_reward = purity_normalized + 2.0 * (o2_purity - 0.85) ** 0.5
        else:
            purity_reward = purity_normalized * 0.5  # Lower reward for low purity
        
        # Flow term: higher is better (0 to 5 LPM range)
        flow_normalized = state_dict['flow_rate'] / 5.0
        flow_reward = flow_normalized
        
        # Energy term: lower is better
        energy_penalty = state_dict['energy'] / max(self.episode_steps, 1) / 0.01
        
        # Breakthrough penalty - severe!
        breakthrough_penalty = 0.0
        if self.physics.detect_breakthrough('a') or self.physics.detect_breakthrough('b'):
            breakthrough_penalty = 2.0
        
        # Low purity penalty (progressive)
        low_purity_penalty = 0.0
        if o2_purity < 0.85:
            low_purity_penalty = 3.0 * (0.85 - o2_purity) ** 2
        if o2_purity < 0.70:
            low_purity_penalty += 5.0  # Severe penalty below 70%
        
        # High purity bonus
        high_purity_bonus = 0.0
        if o2_purity >= 0.90:
            high_purity_bonus = 2.0 * (o2_purity - 0.90) / 0.05  # Up to +2 at 95%
        
        reward = (
            self.alpha * purity_reward +
            self.beta * flow_reward -
            self.gamma * energy_penalty -
            breakthrough_penalty -
            low_purity_penalty +
            high_purity_bonus
        )
        
        return reward
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment for a new episode."""
        super().reset(seed=seed)
        
        # Reset physics model
        self.physics.reset()
        
        # Reset timing to base values
        self.current_t_ads = self.base_t_ads
        self.current_t_eq = self.base_t_eq
        
        # Reset episode state
        self.current_cycle = 0
        self.current_phase = 'adsorption_a'
        self.phase_step = 0
        
        # Randomize initial humidity
        if self.np_random is not None:
            self.humidity = self.np_random.uniform(0.3, 0.7)
        else:
            self.humidity = 0.5
        
        # Reset metrics
        self.episode_purity_sum = 0.0
        self.episode_flow_sum = 0.0
        self.episode_energy = 0.0
        self.episode_steps = 0
        
        # Reset history
        self.history = {
            'p1': [],
            'p2': [],
            'o2': [],
            'flow': [],
            'reward': []
        }
        
        # Get initial observation
        state_dict = self.physics.get_state()
        observation = self._normalize_state(state_dict)
        
        info = {
            't_ads': self.current_t_ads,
            't_eq': self.current_t_eq,
            'cycle': self.current_cycle,
            'phase': self.current_phase
        }
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step of the environment.
        
        The action adjusts T_ads and T_eq which affects the PSA cycle timing.
        The environment simulates an entire PSA phase (adsorption or equalization).
        
        Args:
            action: [T_ads_adjustment, T_eq_adjustment] in [-1, 1]
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Apply action to adjust timing
        t_ads_delta = action[0] * 3.0  # Map [-1, 1] to [-3, +3] seconds
        t_eq_delta = action[1] * 1.0   # Map [-1, 1] to [-1, +1] seconds
        
        self.current_t_ads = np.clip(self.current_t_ads + t_ads_delta, 3.0, 15.0)
        self.current_t_eq = np.clip(self.current_t_eq + t_eq_delta, 0.5, 3.0)
        
        # Simulate the current phase
        if self.current_phase == 'adsorption_a':
            steps = int(self.current_t_ads / self.dt)
            for _ in range(steps):
                self.physics.step_adsorption_bed_a(self.humidity)
                self.episode_steps += 1
            self.current_phase = 'equalization_a_to_b'
            
        elif self.current_phase == 'equalization_a_to_b':
            steps = int(self.current_t_eq / self.dt)
            for _ in range(steps):
                self.physics.step_equalization('a_to_b')
                self.episode_steps += 1
            self.current_phase = 'adsorption_b'
            
        elif self.current_phase == 'adsorption_b':
            steps = int(self.current_t_ads / self.dt)
            for _ in range(steps):
                self.physics.step_adsorption_bed_b(self.humidity)
                self.episode_steps += 1
            self.current_phase = 'equalization_b_to_a'
            
        elif self.current_phase == 'equalization_b_to_a':
            steps = int(self.current_t_eq / self.dt)
            for _ in range(steps):
                self.physics.step_equalization('b_to_a')
                self.episode_steps += 1
            self.current_phase = 'adsorption_a'
            self.current_cycle += 1
        
        # Get new state
        state_dict = self.physics.get_state()
        observation = self._normalize_state(state_dict)
        
        # Calculate reward
        reward = self._calculate_reward(state_dict)
        
        # Update metrics
        self.episode_purity_sum += state_dict['o2_purity']
        self.episode_flow_sum += state_dict['flow_rate']
        self.episode_energy = state_dict['energy']
        
        # Update history
        self.history['p1'].append(state_dict['p1'])
        self.history['p2'].append(state_dict['p2'])
        self.history['o2'].append(state_dict['o2_purity'])
        self.history['flow'].append(state_dict['flow_rate'])
        self.history['reward'].append(reward)
        
        # Check termination conditions
        terminated = False
        truncated = False
        
        # Episode ends after max cycles
        if self.current_cycle >= self.max_episode_cycles:
            truncated = True
        
        # Terminate if O2 drops critically low
        if state_dict['o2_purity'] < 0.5:
            terminated = True
            reward -= 10.0  # Large penalty for critical failure
        
        info = {
            't_ads': self.current_t_ads,
            't_eq': self.current_t_eq,
            'cycle': self.current_cycle,
            'phase': self.current_phase,
            'o2_purity': state_dict['o2_purity'],
            'flow_rate': state_dict['flow_rate'],
            'energy': state_dict['energy'],
            'breakthrough_a': self.physics.detect_breakthrough('a'),
            'breakthrough_b': self.physics.detect_breakthrough('b')
        }
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
        """Render the environment."""
        if self.render_mode == 'human':
            state = self.physics.get_state()
            print(f"Cycle {self.current_cycle} | Phase: {self.current_phase}")
            print(f"  P1: {state['p1']:.1f} kPa | P2: {state['p2']:.1f} kPa")
            print(f"  O2: {state['o2_purity']*100:.1f}% | Flow: {state['flow_rate']:.2f} LPM")
            print(f"  T_ads: {self.current_t_ads:.1f}s | T_eq: {self.current_t_eq:.1f}s")
            print(f"  Energy: {state['energy']:.3f} Wh")
            print()
        
        elif self.render_mode == 'rgb_array':
            # Could implement matplotlib rendering here
            pass
        
        return None
    
    def close(self):
        """Clean up resources."""
        pass
    
    def get_episode_stats(self) -> Dict[str, float]:
        """Get statistics for the current episode."""
        n_phases = len(self.history['o2'])
        if n_phases == 0:
            return {}
        
        return {
            'avg_purity': self.episode_purity_sum / n_phases,
            'avg_flow': self.episode_flow_sum / n_phases,
            'total_energy': self.episode_energy,
            'final_t_ads': self.current_t_ads,
            'final_t_eq': self.current_t_eq,
            'total_cycles': self.current_cycle
        }


# Register environment with Gymnasium
def register_env():
    """Register the PSA environment with Gymnasium."""
    gym.register(
        id='PSACycle-v0',
        entry_point='environments.psa_env:PSACycleEnv',
        max_episode_steps=200,
    )


if __name__ == '__main__':
    # Quick test of the environment
    print("=== PSA Environment Test ===\n")
    
    env = PSACycleEnv(render_mode='human')
    obs, info = env.reset(seed=42)
    
    print(f"Initial observation shape: {obs.shape}")
    print(f"Initial info: {info}\n")
    
    # Run a few steps with random actions
    total_reward = 0
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        env.render()
        
        if terminated or truncated:
            break
    
    print(f"\nTotal reward: {total_reward:.3f}")
    print(f"Episode stats: {env.get_episode_stats()}")
    
    env.close()
