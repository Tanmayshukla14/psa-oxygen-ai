"""
Tests for PSA Environment

Unit tests for the Gymnasium PSA environment.
"""

import pytest
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environments.psa_env import PSACycleEnv
from models.psa_model import PSAPhysicsModel, PSAParameters


class TestPSAPhysicsModel:
    """Tests for the PSA physics model."""
    
    def test_initialization(self):
        """Test model initializes correctly."""
        model = PSAPhysicsModel()
        state = model.get_state()
        
        assert state['p1'] == pytest.approx(101.325, rel=0.01)
        assert state['p2'] == pytest.approx(101.325, rel=0.01)
        assert state['o2_purity'] == pytest.approx(0.21, rel=0.01)
    
    def test_reset(self):
        """Test model resets to initial state."""
        model = PSAPhysicsModel()
        
        # Run a few steps
        for _ in range(10):
            model.step_adsorption_bed_a()
        
        # Reset
        state = model.reset()
        
        assert state['p1'] == pytest.approx(101.325, rel=0.01)
        assert state['energy'] == 0.0
    
    def test_adsorption_increases_pressure(self):
        """Test that adsorption phase increases pressure."""
        model = PSAPhysicsModel()
        initial_p1 = model.p1
        
        for _ in range(50):
            model.step_adsorption_bed_a()
        
        assert model.p1 > initial_p1
    
    def test_equalization_converges_pressure(self):
        """Test that equalization converges pressures."""
        model = PSAPhysicsModel()
        
        # Create pressure differential
        model.p1 = 200.0
        model.p2 = 100.0
        
        for _ in range(20):
            model.step_equalization()
        
        # Pressures should be closer
        assert abs(model.p1 - model.p2) < 50
    
    def test_purity_increases_with_pressure(self):
        """Test that O2 purity increases during adsorption."""
        model = PSAPhysicsModel()
        initial_purity = model.o2_purity
        
        for _ in range(100):
            model.step_adsorption_bed_a()
        
        assert model.o2_purity > initial_purity
    
    def test_breakthrough_detection(self):
        """Test breakthrough detection mechanism."""
        model = PSAPhysicsModel()
        
        # Fresh bed should not show breakthrough
        assert not model.detect_breakthrough('a')
        
        # Manually set high loading to trigger breakthrough
        model.q_n2_bed_a = model.params.q_max_n2 * model.params.zeolite_mass * 0.9
        
        assert model.detect_breakthrough('a')


class TestPSACycleEnv:
    """Tests for the Gymnasium PSA environment."""
    
    def test_env_creation(self):
        """Test environment creates successfully."""
        env = PSACycleEnv()
        assert env is not None
        assert env.observation_space.shape == (6,)
        assert env.action_space.shape == (2,)
    
    def test_reset(self):
        """Test environment reset returns valid observation."""
        env = PSACycleEnv()
        obs, info = env.reset(seed=42)
        
        assert obs.shape == (6,)
        assert np.all(obs >= 0) and np.all(obs <= 1)
        assert 't_ads' in info
        assert 't_eq' in info
    
    def test_step(self):
        """Test environment step executes correctly."""
        env = PSACycleEnv()
        obs, _ = env.reset(seed=42)
        
        action = np.array([0.0, 0.0])  # No change
        obs, reward, terminated, truncated, info = env.step(action)
        
        assert obs.shape == (6,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert 'o2_purity' in info
    
    def test_action_affects_timing(self):
        """Test that actions change timing parameters."""
        env = PSACycleEnv()
        obs, _ = env.reset(seed=42)
        
        initial_t_ads = env.current_t_ads
        
        # Increase T_ads
        action = np.array([0.5, 0.0])
        obs, _, _, _, info = env.step(action)
        
        assert env.current_t_ads > initial_t_ads
    
    def test_timing_limits(self):
        """Test that timing is bounded."""
        env = PSACycleEnv()
        obs, _ = env.reset(seed=42)
        
        # Try to maximize timing
        for _ in range(10):
            action = np.array([1.0, 1.0])
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        
        assert env.current_t_ads <= 15.0
        assert env.current_t_eq <= 3.0
    
    def test_episode_terminates(self):
        """Test that episode eventually terminates."""
        env = PSACycleEnv(max_episode_cycles=5)
        obs, _ = env.reset(seed=42)
        
        done = False
        steps = 0
        while not done and steps < 100:
            action = env.action_space.sample()
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        
        assert done
    
    def test_reward_structure(self):
        """Test reward function produces valid rewards."""
        env = PSACycleEnv()
        obs, _ = env.reset(seed=42)
        
        rewards = []
        for _ in range(10):
            action = np.array([0.0, 0.0])
            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            if terminated or truncated:
                break
        
        # Rewards should be finite
        assert all(np.isfinite(r) for r in rewards)
    
    def test_info_contains_metrics(self):
        """Test that info dict contains required metrics."""
        env = PSACycleEnv()
        obs, _ = env.reset(seed=42)
        
        action = np.array([0.0, 0.0])
        obs, _, _, _, info = env.step(action)
        
        required_keys = ['t_ads', 't_eq', 'cycle', 'phase', 'o2_purity', 'flow_rate', 'energy']
        for key in required_keys:
            assert key in info
    
    def test_reproducibility(self):
        """Test that same seed produces same trajectory."""
        env = PSACycleEnv()
        
        # First run
        obs1, _ = env.reset(seed=42)
        action = np.array([0.1, 0.1])
        obs1_next, reward1, _, _, _ = env.step(action)
        
        # Second run with same seed
        obs2, _ = env.reset(seed=42)
        obs2_next, reward2, _, _, _ = env.step(action)
        
        np.testing.assert_array_almost_equal(obs1, obs2)
        np.testing.assert_array_almost_equal(obs1_next, obs2_next)
        assert reward1 == pytest.approx(reward2)


class TestIntegration:
    """Integration tests for the complete training pipeline."""
    
    def test_env_compatible_with_sb3(self):
        """Test environment is compatible with Stable-Baselines3."""
        from stable_baselines3.common.env_checker import check_env
        
        env = PSACycleEnv()
        
        # This will raise an exception if env is not compatible
        check_env(env, warn=True)
    
    def test_env_with_ppo(self):
        """Test environment works with PPO for a few steps."""
        from stable_baselines3 import PPO
        
        env = PSACycleEnv(max_episode_cycles=5)
        
        model = PPO("MlpPolicy", env, verbose=0, n_steps=64)
        model.learn(total_timesteps=128)
        
        # Should complete without error
        assert True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
