"""
Log Analysis Utilities

This module provides tools for analyzing CSV logs from the oxygen concentrator
firmware to identify optimal operating points and generate fine-tuning datasets.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class LogAnalyzer:
    """Analyzer for PSA cycle log data."""
    
    # Expected CSV columns
    COLUMNS = [
        'timestamp',    # Unix timestamp (ms)
        'p1',           # Bed A pressure (kPa)
        'p2',           # Bed B pressure (kPa)
        'o2_purity',    # O2 percentage (0-100)
        'humidity',     # Relative humidity (0-100)
        't_ads',        # Adsorption time (s)
        't_eq',         # Equalization time (s)
        'state',        # PSA state (0-3)
        'mode'          # Operating mode (0=Standard, 1=AI)
    ]
    
    STATE_NAMES = {
        0: 'Adsorption A',
        1: 'Equalization A→B',
        2: 'Adsorption B',
        3: 'Equalization B→A'
    }
    
    MODE_NAMES = {
        0: 'Standard',
        1: 'AI'
    }
    
    def __init__(self, log_path: str):
        """
        Initialize the log analyzer.
        
        Args:
            log_path: Path to CSV log file or directory containing logs
        """
        self.log_path = Path(log_path)
        self.data: Optional[pd.DataFrame] = None
        
    def load_logs(self, combine: bool = True) -> pd.DataFrame:
        """
        Load log data from file(s).
        
        Args:
            combine: If log_path is directory, combine all CSVs
            
        Returns:
            DataFrame with log data
            
        Raises:
            FileNotFoundError: If log path doesn't exist
            ValueError: If CSV data is malformed or empty
        """
        try:
            if self.log_path.is_file():
                self.data = pd.read_csv(self.log_path, names=self.COLUMNS)
            elif self.log_path.is_dir():
                csv_files = list(self.log_path.glob('*.csv'))
                if not csv_files:
                    raise FileNotFoundError(f"No CSV files found in {self.log_path}")
                
                dfs = []
                for f in sorted(csv_files):
                    df = pd.read_csv(f, names=self.COLUMNS)
                    df['source_file'] = f.name
                    dfs.append(df)
                
                if combine:
                    self.data = pd.concat(dfs, ignore_index=True)
                else:
                    self.data = dfs[0]  # Just use first file
            else:
                raise FileNotFoundError(f"Log path not found: {self.log_path}")
            
            # Validate data is not empty
            if self.data.empty:
                raise ValueError(f"CSV file is empty: {self.log_path}")
            
            # Process timestamps
            self.data['datetime'] = pd.to_datetime(self.data['timestamp'], unit='ms')
            self.data['elapsed_s'] = (self.data['timestamp'] - self.data['timestamp'].iloc[0]) / 1000
            
            # Add state and mode names
            self.data['state_name'] = self.data['state'].map(self.STATE_NAMES)
            self.data['mode_name'] = self.data['mode'].map(self.MODE_NAMES)
            
            print(f"Loaded {len(self.data)} records from {self.log_path}")
            return self.data
            
        except pd.errors.EmptyDataError:
            raise ValueError(f"CSV file is empty: {self.log_path}")
        except pd.errors.ParserError as e:
            raise ValueError(f"CSV parsing error in {self.log_path}: {e}")
    
    def get_summary_stats(self) -> Dict:
        """Get summary statistics for the log data."""
        if self.data is None:
            raise ValueError("No data loaded. Call load_logs() first.")
        
        stats = {
            'total_records': len(self.data),
            'duration_minutes': self.data['elapsed_s'].max() / 60,
            'avg_o2_purity': self.data['o2_purity'].mean(),
            'min_o2_purity': self.data['o2_purity'].min(),
            'max_o2_purity': self.data['o2_purity'].max(),
            'std_o2_purity': self.data['o2_purity'].std(),
            'avg_p1': self.data['p1'].mean(),
            'avg_p2': self.data['p2'].mean(),
            'avg_humidity': self.data['humidity'].mean(),
            'avg_t_ads': self.data['t_ads'].mean(),
            'avg_t_eq': self.data['t_eq'].mean(),
            'ai_mode_percentage': (self.data['mode'] == 1).mean() * 100,
        }
        
        return stats
    
    def find_optimal_cycles(self, min_purity: float = 90.0, top_n: int = 10) -> pd.DataFrame:
        """
        Find cycles with highest O2 purity.
        
        Args:
            min_purity: Minimum purity threshold
            top_n: Number of top cycles to return
            
        Returns:
            DataFrame with top performing cycles
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_logs() first.")
        
        # Group by cycle (state transitions)
        self.data['cycle_id'] = (self.data['state'].diff() != 0).cumsum()
        
        # Aggregate by cycle
        cycle_stats = self.data.groupby('cycle_id').agg({
            'o2_purity': ['mean', 'min', 'max'],
            'p1': 'mean',
            'p2': 'mean',
            't_ads': 'first',
            't_eq': 'first',
            'mode': 'first',
            'elapsed_s': 'first'
        }).reset_index()
        
        cycle_stats.columns = [
            'cycle_id', 'avg_purity', 'min_purity', 'max_purity',
            'avg_p1', 'avg_p2', 't_ads', 't_eq', 'mode', 'start_time'
        ]
        
        # Filter and sort
        optimal = cycle_stats[cycle_stats['avg_purity'] >= min_purity]
        optimal = optimal.nlargest(top_n, 'avg_purity')
        
        return optimal
    
    def detect_breakthrough_events(self, purity_drop_threshold: float = 5.0) -> List[Dict]:
        """
        Detect breakthrough events (sudden purity drops).
        
        Args:
            purity_drop_threshold: Minimum drop to consider as breakthrough
            
        Returns:
            List of breakthrough event details
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_logs() first.")
        
        # Calculate rolling mean and detect drops
        window = 10
        self.data['purity_rolling'] = self.data['o2_purity'].rolling(window).mean()
        self.data['purity_diff'] = self.data['purity_rolling'].diff()
        
        # Find significant drops
        breakthroughs = []
        in_breakthrough = False
        start_idx = 0
        
        for idx, row in self.data.iterrows():
            if row['purity_diff'] < -purity_drop_threshold and not in_breakthrough:
                in_breakthrough = True
                start_idx = idx
            elif row['purity_diff'] > 0 and in_breakthrough:
                in_breakthrough = False
                breakthroughs.append({
                    'start_time': self.data.loc[start_idx, 'elapsed_s'],
                    'end_time': row['elapsed_s'],
                    'start_purity': self.data.loc[start_idx, 'o2_purity'],
                    'min_purity': self.data.loc[start_idx:idx, 'o2_purity'].min(),
                    't_ads': self.data.loc[start_idx, 't_ads'],
                    't_eq': self.data.loc[start_idx, 't_eq'],
                    'mode': 'AI' if self.data.loc[start_idx, 'mode'] == 1 else 'Standard'
                })
        
        return breakthroughs
    
    def generate_training_dataset(self, output_path: str) -> pd.DataFrame:
        """
        Generate a dataset for fine-tuning the RL agent.
        
        Creates state-action pairs with rewards based on actual performance.
        
        Args:
            output_path: Path to save training dataset
            
        Returns:
            DataFrame with training data
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_logs() first.")
        
        # Calculate pressure derivatives
        self.data['dp1_dt'] = self.data['p1'].diff() / self.data['elapsed_s'].diff()
        self.data['dp2_dt'] = self.data['p2'].diff() / self.data['elapsed_s'].diff()
        
        # Fill NaN values
        self.data['dp1_dt'] = self.data['dp1_dt'].fillna(0)
        self.data['dp2_dt'] = self.data['dp2_dt'].fillna(0)
        
        # Create state vectors (normalized)
        training_data = pd.DataFrame({
            # Normalized state
            'p1_norm': (self.data['p1'] - 50) / 250,
            'p2_norm': (self.data['p2'] - 50) / 250,
            'o2_norm': (self.data['o2_purity'] / 100 - 0.21) / 0.74,
            'humidity_norm': self.data['humidity'] / 100,
            'dp1_norm': np.clip(self.data['dp1_dt'] / 50, -1, 1),
            'dp2_norm': np.clip(self.data['dp2_dt'] / 50, -1, 1),
            
            # Actions
            't_ads': self.data['t_ads'],
            't_eq': self.data['t_eq'],
            
            # Reward signal (based on actual performance)
            'purity': self.data['o2_purity'],
            'state': self.data['state'],
            'mode': self.data['mode']
        })
        
        # Calculate reward
        alpha, beta, gamma = 1.0, 0.5, 0.1
        training_data['reward'] = (
            alpha * training_data['o2_norm'] +
            beta * 0.5 -  # Assume moderate flow
            gamma * 0.05  # Assume moderate energy
        )
        
        # Save dataset
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        training_data.to_csv(output_path, index=False)
        
        print(f"Training dataset saved to: {output_path}")
        print(f"Total samples: {len(training_data)}")
        
        return training_data
    
    def plot_performance(self, output_dir: str = "plots"):
        """
        Generate performance visualization plots.
        
        Args:
            output_dir: Directory to save plots
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_logs() first.")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
        
        # 1. Pressure vs Purity over time
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        
        # Pressure
        axes[0].plot(self.data['elapsed_s'] / 60, self.data['p1'], 'b-', label='P1 (Bed A)', alpha=0.7)
        axes[0].plot(self.data['elapsed_s'] / 60, self.data['p2'], 'r-', label='P2 (Bed B)', alpha=0.7)
        axes[0].set_ylabel('Pressure (kPa)')
        axes[0].legend(loc='upper right')
        axes[0].set_title('PSA Cycle Performance')
        
        # Purity
        axes[1].plot(self.data['elapsed_s'] / 60, self.data['o2_purity'], 'g-', linewidth=1.5)
        axes[1].axhline(y=85, color='r', linestyle='--', label='85% threshold')
        axes[1].axhline(y=90, color='orange', linestyle='--', label='90% target')
        axes[1].set_ylabel('O2 Purity (%)')
        axes[1].legend(loc='lower right')
        
        # Timing parameters
        axes[2].plot(self.data['elapsed_s'] / 60, self.data['t_ads'], 'b-', label='T_ads', alpha=0.7)
        axes[2].plot(self.data['elapsed_s'] / 60, self.data['t_eq'], 'r-', label='T_eq', alpha=0.7)
        axes[2].set_ylabel('Time (s)')
        axes[2].set_xlabel('Elapsed Time (minutes)')
        axes[2].legend(loc='upper right')
        
        plt.tight_layout()
        plt.savefig(output_path / 'pressure_purity_timeline.png', dpi=150)
        plt.close()
        
        # 2. Purity distribution
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        sns.histplot(self.data['o2_purity'], bins=50, ax=axes[0], kde=True)
        axes[0].axvline(x=85, color='r', linestyle='--', label='85% threshold')
        axes[0].set_xlabel('O2 Purity (%)')
        axes[0].set_title('Purity Distribution')
        axes[0].legend()
        
        # Compare AI vs Standard mode
        if self.data['mode'].nunique() > 1:
            sns.boxplot(x='mode_name', y='o2_purity', data=self.data, ax=axes[1])
            axes[1].set_xlabel('Operating Mode')
            axes[1].set_ylabel('O2 Purity (%)')
            axes[1].set_title('Purity by Mode')
        else:
            sns.boxplot(x='state_name', y='o2_purity', data=self.data, ax=axes[1])
            axes[1].set_xlabel('PSA State')
            axes[1].set_ylabel('O2 Purity (%)')
            axes[1].set_title('Purity by State')
            axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(output_path / 'purity_distribution.png', dpi=150)
        plt.close()
        
        # 3. Pressure-Purity correlation
        fig, ax = plt.subplots(figsize=(10, 8))
        
        scatter = ax.scatter(
            self.data['p1'], 
            self.data['o2_purity'],
            c=self.data['t_ads'],
            cmap='viridis',
            alpha=0.5,
            s=10
        )
        ax.set_xlabel('Bed A Pressure (kPa)')
        ax.set_ylabel('O2 Purity (%)')
        ax.set_title('Pressure vs Purity (colored by T_ads)')
        plt.colorbar(scatter, label='T_ads (s)')
        
        plt.tight_layout()
        plt.savefig(output_path / 'pressure_purity_correlation.png', dpi=150)
        plt.close()
        
        # 4. Timing parameter evolution
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.scatter(self.data['t_ads'], self.data['t_eq'], 
                   c=self.data['o2_purity'], cmap='RdYlGn', alpha=0.5, s=20)
        ax.set_xlabel('Adsorption Time (s)')
        ax.set_ylabel('Equalization Time (s)')
        ax.set_title('Timing Parameter Space (colored by purity)')
        plt.colorbar(ax.collections[0], label='O2 Purity (%)')
        
        plt.tight_layout()
        plt.savefig(output_path / 'timing_parameter_space.png', dpi=150)
        plt.close()
        
        print(f"Plots saved to: {output_path}")


def main():
    """Command line interface for log analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Analyze PSA cycle logs from oxygen concentrator"
    )
    parser.add_argument(
        'log_path', type=str,
        help='Path to CSV log file or directory'
    )
    parser.add_argument(
        '--output', type=str, default='analysis',
        help='Output directory for results (default: analysis)'
    )
    parser.add_argument(
        '--generate-training', action='store_true',
        help='Generate training dataset for fine-tuning'
    )
    parser.add_argument(
        '--plot', action='store_true',
        help='Generate visualization plots'
    )
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = LogAnalyzer(args.log_path)
    
    # Load data
    analyzer.load_logs()
    
    # Print summary
    print("\n=== Log Summary ===")
    stats = analyzer.get_summary_stats()
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    
    # Find optimal cycles
    print("\n=== Top 10 Optimal Cycles ===")
    optimal = analyzer.find_optimal_cycles()
    print(optimal.to_string())
    
    # Detect breakthroughs
    print("\n=== Breakthrough Events ===")
    breakthroughs = analyzer.detect_breakthrough_events()
    if breakthroughs:
        for i, bt in enumerate(breakthroughs):
            print(f"  Event {i+1}: {bt}")
    else:
        print("  No breakthrough events detected")
    
    # Generate training dataset
    if args.generate_training:
        output_path = Path(args.output) / 'training_data.csv'
        analyzer.generate_training_dataset(str(output_path))
    
    # Generate plots
    if args.plot:
        plot_dir = Path(args.output) / 'plots'
        analyzer.plot_performance(str(plot_dir))


if __name__ == '__main__':
    main()
