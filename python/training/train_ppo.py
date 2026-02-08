"""
PPO Training Script for PSA Cycle Optimization

This script trains a PPO agent using Stable-Baselines3 to optimize
the timing parameters of a dual-bed oxygen concentrator.
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environments.psa_env import PSACycleEnv


def create_env(seed: int = 0) -> PSACycleEnv:
    """Create a PSA environment instance."""
    env = PSACycleEnv(
        alpha=1.0,      # Purity weight
        beta=0.5,       # Flow weight
        gamma=0.1,      # Energy penalty
        base_t_ads=7.0,
        base_t_eq=1.0,
        max_episode_cycles=50,
        dt=0.1
    )
    env.reset(seed=seed)
    return env


def train_ppo(
    total_timesteps: int = 500000,
    n_envs: int = 4,
    learning_rate: float = 3e-4,
    batch_size: int = 64,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    ent_coef: float = 0.01,
    save_dir: str = "models",
    log_dir: str = "logs",
    seed: int = 42,
    verbose: int = 1
) -> PPO:
    """
    Train a PPO agent on the PSA environment.
    
    Args:
        total_timesteps: Total training timesteps
        n_envs: Number of parallel environments
        learning_rate: Learning rate for optimizer
        batch_size: Minibatch size for updates
        n_epochs: Number of epochs per update
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
        clip_range: PPO clipping parameter
        ent_coef: Entropy coefficient for exploration
        save_dir: Directory to save models
        log_dir: Directory for tensorboard logs
        seed: Random seed
        verbose: Verbosity level
        
    Returns:
        Trained PPO model
    """
    # Create directories
    save_path = Path(save_dir)
    log_path = Path(log_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # Create timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"ppo_psa_{timestamp}"
    
    print(f"Starting training run: {run_name}")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Number of environments: {n_envs}")
    
    # Create vectorized environment
    def make_env(rank):
        def _init():
            env = create_env(seed=seed + rank)
            env = Monitor(env, str(log_path / f"env_{rank}"))
            return env
        return _init
    
    if n_envs > 1:
        env = DummyVecEnv([make_env(i) for i in range(n_envs)])
    else:
        env = DummyVecEnv([make_env(0)])
    
    # Create evaluation environment
    eval_env = DummyVecEnv([make_env(100)])  # Different seed for eval
    
    # Define policy architecture
    policy_kwargs = dict(
        net_arch=dict(
            pi=[128, 128],  # Policy network
            vf=[128, 128]   # Value network
        )
    )
    
    # Create PPO model
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        n_steps=2048,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        policy_kwargs=policy_kwargs,
        verbose=verbose,
        seed=seed,
        tensorboard_log=str(log_path)
    )
    
    print(f"\nModel architecture:")
    print(f"  Policy network: {policy_kwargs['net_arch']['pi']}")
    print(f"  Value network: {policy_kwargs['net_arch']['vf']}")
    print(f"  Total parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
    
    # Setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=max(total_timesteps // 10, 10000),
        save_path=str(save_path / run_name),
        name_prefix="ppo_psa"
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(save_path / run_name / "best"),
        log_path=str(log_path / run_name),
        eval_freq=max(total_timesteps // 20, 5000),
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )
    
    callbacks = CallbackList([checkpoint_callback, eval_callback])
    
    # Train the model
    print("\nStarting training...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True,
        tb_log_name=run_name
    )
    
    # Save final model
    final_model_path = save_path / run_name / "final_model"
    model.save(str(final_model_path))
    print(f"\nFinal model saved to: {final_model_path}")
    
    # Close environments
    env.close()
    eval_env.close()
    
    return model


def evaluate_model(model_path: str, n_episodes: int = 10, render: bool = True):
    """
    Evaluate a trained model.
    
    Args:
        model_path: Path to saved model
        n_episodes: Number of evaluation episodes
        render: Whether to render environment
    """
    print(f"\nEvaluating model: {model_path}")
    
    # Load model
    model = PPO.load(model_path)
    
    # Create environment
    env = create_env(seed=999)
    
    # Evaluation metrics
    episode_rewards = []
    episode_purities = []
    episode_flows = []
    final_t_ads = []
    final_t_eq = []
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            
            if render:
                env.render()
        
        # Get episode stats
        stats = env.get_episode_stats()
        episode_rewards.append(episode_reward)
        episode_purities.append(stats.get('avg_purity', 0) * 100)
        episode_flows.append(stats.get('avg_flow', 0))
        final_t_ads.append(stats.get('final_t_ads', 7))
        final_t_eq.append(stats.get('final_t_eq', 1))
        
        print(f"\nEpisode {ep + 1}/{n_episodes}")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Avg Purity: {stats.get('avg_purity', 0)*100:.1f}%")
        print(f"  Avg Flow: {stats.get('avg_flow', 0):.2f} LPM")
        print(f"  Final T_ads: {stats.get('final_t_ads', 7):.1f}s")
        print(f"  Final T_eq: {stats.get('final_t_eq', 1):.1f}s")
    
    env.close()
    
    # Print summary
    print("\n=== Evaluation Summary ===")
    print(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Mean Purity: {np.mean(episode_purities):.1f}% ± {np.std(episode_purities):.1f}%")
    print(f"Mean Flow: {np.mean(episode_flows):.2f} ± {np.std(episode_flows):.2f} LPM")
    print(f"Mean T_ads: {np.mean(final_t_ads):.1f}s ± {np.std(final_t_ads):.1f}s")
    print(f"Mean T_eq: {np.mean(final_t_eq):.2f}s ± {np.std(final_t_eq):.2f}s")
    
    return {
        'rewards': episode_rewards,
        'purities': episode_purities,
        'flows': episode_flows,
        't_ads': final_t_ads,
        't_eq': final_t_eq
    }


def plot_training_results(log_dir: str, run_name: str):
    """Plot training curves from evaluation logs."""
    import pandas as pd
    
    eval_log_path = Path(log_dir) / run_name / "evaluations.npz"
    if not eval_log_path.exists():
        print(f"Evaluation log not found: {eval_log_path}")
        return
    
    data = np.load(str(eval_log_path))
    timesteps = data['timesteps']
    results = data['results']
    
    # Calculate mean and std
    mean_rewards = np.mean(results, axis=1)
    std_rewards = np.std(results, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(timesteps, mean_rewards, 'b-', label='Mean Reward')
    plt.fill_between(
        timesteps,
        mean_rewards - std_rewards,
        mean_rewards + std_rewards,
        alpha=0.2,
        color='b'
    )
    plt.xlabel('Timesteps')
    plt.ylabel('Episode Reward')
    plt.title('PPO Training Progress - PSA Cycle Optimization')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_path = Path(log_dir) / run_name / "training_curve.png"
    plt.savefig(str(plot_path), dpi=150)
    print(f"Training curve saved to: {plot_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Train PPO agent for PSA cycle optimization"
    )
    parser.add_argument(
        '--timesteps', type=int, default=500000,
        help='Total training timesteps (default: 500000)'
    )
    parser.add_argument(
        '--n-envs', type=int, default=4,
        help='Number of parallel environments (default: 4)'
    )
    parser.add_argument(
        '--lr', type=float, default=3e-4,
        help='Learning rate (default: 3e-4)'
    )
    parser.add_argument(
        '--batch-size', type=int, default=64,
        help='Batch size (default: 64)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--save-dir', type=str, default='models',
        help='Model save directory (default: models)'
    )
    parser.add_argument(
        '--log-dir', type=str, default='logs',
        help='Log directory (default: logs)'
    )
    parser.add_argument(
        '--eval', type=str, default=None,
        help='Path to model for evaluation (skip training)'
    )
    parser.add_argument(
        '--test-mode', action='store_true',
        help='Quick test with minimal timesteps'
    )
    
    args = parser.parse_args()
    
    if args.eval:
        # Evaluation mode
        evaluate_model(args.eval, n_episodes=10, render=True)
    else:
        # Training mode
        timesteps = 1000 if args.test_mode else args.timesteps
        
        model = train_ppo(
            total_timesteps=timesteps,
            n_envs=args.n_envs,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            save_dir=args.save_dir,
            log_dir=args.log_dir,
            seed=args.seed,
            verbose=1
        )
        
        # Quick evaluation after training
        print("\n" + "="*50)
        print("Post-training evaluation:")
        print("="*50)
        
        env = create_env(seed=999)
        obs, info = env.reset()
        total_reward = 0
        
        for _ in range(50):  # Run ~50 cycles
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        stats = env.get_episode_stats()
        print(f"Final evaluation reward: {total_reward:.2f}")
        print(f"Average O2 purity: {stats.get('avg_purity', 0)*100:.1f}%")
        print(f"Average flow rate: {stats.get('avg_flow', 0):.2f} LPM")
        print(f"Optimized T_ads: {stats.get('final_t_ads', 7):.1f}s")
        print(f"Optimized T_eq: {stats.get('final_t_eq', 1):.1f}s")
        
        env.close()


if __name__ == '__main__':
    main()
