"""
Utility functions for Pokemon RL system

This module provides various utility functions for data processing,
model evaluation, battle analysis, and system management.
"""

import os
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


def setup_directories(base_path: str = ".") -> Dict[str, str]:
    """
    Set up project directory structure.
    
    Args:
        base_path: Base project path
        
    Returns:
        Dictionary of created directory paths
    """
    directories = {
        'models': 'models',
        'logs': 'logs',
        'configs': 'configs',
        'data': 'data',
        'replays': 'logs/replays',
        'checkpoints': 'models/checkpoints',
        'evaluations': 'logs/evaluations'
    }
    
    created_dirs = {}
    for name, rel_path in directories.items():
        full_path = Path(base_path) / rel_path
        full_path.mkdir(parents=True, exist_ok=True)
        created_dirs[name] = str(full_path)
    
    return created_dirs


def load_battle_data(log_dir: str, format_type: str = "json") -> pd.DataFrame:
    """
    Load battle data from log files.
    
    Args:
        log_dir: Directory containing log files
        format_type: Format of log files ("json", "csv")
        
    Returns:
        DataFrame with battle data
    """
    log_path = Path(log_dir)
    battle_data = []
    
    if format_type == "json":
        for json_file in log_path.glob("battles_*.json"):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        battle_data.extend(data)
                    elif isinstance(data, dict) and 'battle_history' in data:
                        battle_data.extend(data['battle_history'])
            except Exception as e:
                print(f"Error loading {json_file}: {e}")
    
    elif format_type == "csv":
        for csv_file in log_path.glob("battles_*.csv"):
            try:
                df = pd.read_csv(csv_file)
                battle_data.extend(df.to_dict('records'))
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")
    
    return pd.DataFrame(battle_data)


def analyze_battle_performance(battle_data: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze battle performance from data.
    
    Args:
        battle_data: DataFrame with battle data
        
    Returns:
        Dictionary with performance metrics
    """
    if battle_data.empty:
        return {"error": "No battle data available"}
    
    # Basic statistics
    total_battles = len(battle_data)
    wins = battle_data['result'].value_counts().get('win', 0)
    losses = battle_data['result'].value_counts().get('loss', 0)
    win_rate = wins / total_battles if total_battles > 0 else 0
    
    # Turn statistics
    avg_turns = battle_data['turns'].mean() if 'turns' in battle_data.columns else 0
    
    # Performance over time
    battle_data['timestamp'] = pd.to_datetime(battle_data['timestamp'])
    battle_data = battle_data.sort_values('timestamp')
    battle_data['win_numeric'] = (battle_data['result'] == 'win').astype(int)
    
    # Rolling win rate
    window_size = min(50, len(battle_data))
    battle_data['rolling_win_rate'] = battle_data['win_numeric'].rolling(
        window=window_size, min_periods=1
    ).mean()
    
    # Performance by opponent type
    opponent_performance = {}
    if 'opponent' in battle_data.columns:
        for opponent in battle_data['opponent'].unique():
            opp_data = battle_data[battle_data['opponent'] == opponent]
            opp_wins = (opp_data['result'] == 'win').sum()
            opponent_performance[opponent] = {
                'battles': len(opp_data),
                'wins': opp_wins,
                'win_rate': opp_wins / len(opp_data) if len(opp_data) > 0 else 0
            }
    
    return {
        'total_battles': total_battles,
        'wins': wins,
        'losses': losses,
        'win_rate': win_rate,
        'avg_turns': avg_turns,
        'latest_win_rate': battle_data['rolling_win_rate'].iloc[-1] if not battle_data.empty else 0,
        'opponent_performance': opponent_performance,
        'battle_data': battle_data
    }


def plot_training_metrics(
    metrics_file: str,
    output_dir: str = "logs/plots",
    show_plots: bool = False
) -> List[str]:
    """
    Create plots for training metrics.
    
    Args:
        metrics_file: Path to metrics JSON file
        output_dir: Directory to save plots
        show_plots: Whether to display plots
        
    Returns:
        List of created plot file paths
    """
    try:
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
    except Exception as e:
        print(f"Error loading metrics file: {e}")
        return []
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plot_files = []
    
    # Set style
    plt.style.use('seaborn-v0_8')
    
    # 1. Episode rewards plot
    if metrics.get('training', {}).get('episode_rewards'):
        fig, ax = plt.subplots(figsize=(12, 6))
        rewards = metrics['training']['episode_rewards']
        episodes = range(len(rewards))
        
        ax.plot(episodes, rewards, alpha=0.6, label='Episode Reward')
        
        # Rolling average
        window = min(100, len(rewards) // 10)
        if window > 1:
            rolling_mean = pd.Series(rewards).rolling(window=window).mean()
            ax.plot(episodes, rolling_mean, 'r-', linewidth=2, label=f'Rolling Mean ({window})')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title('Training Episode Rewards')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plot_file = Path(output_dir) / 'episode_rewards.png'
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plot_files.append(str(plot_file))
        
        if show_plots:
            plt.show()
        plt.close()
    
    # 2. Win rate plot
    if metrics.get('training', {}).get('win_rates'):
        fig, ax = plt.subplots(figsize=(12, 6))
        win_rates = metrics['training']['win_rates']
        
        ax.plot(win_rates, 'g-', linewidth=2, marker='o', markersize=3)
        ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, label='50% Win Rate')
        
        ax.set_xlabel('Evaluation Period')
        ax.set_ylabel('Win Rate')
        ax.set_title('Win Rate Over Training')
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plot_file = Path(output_dir) / 'win_rates.png'
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plot_files.append(str(plot_file))
        
        if show_plots:
            plt.show()
        plt.close()
    
    # 3. Training loss plot
    if metrics.get('training', {}).get('losses'):
        fig, ax = plt.subplots(figsize=(12, 6))
        losses = metrics['training']['losses']
        
        # Plot raw losses with transparency
        ax.plot(losses, alpha=0.3, color='blue', label='Training Loss')
        
        # Rolling average
        window = min(100, len(losses) // 10)
        if window > 1:
            rolling_loss = pd.Series(losses).rolling(window=window).mean()
            ax.plot(rolling_loss, 'b-', linewidth=2, label=f'Rolling Mean ({window})')
        
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plot_file = Path(output_dir) / 'training_loss.png'
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plot_files.append(str(plot_file))
        
        if show_plots:
            plt.show()
        plt.close()
    
    # 4. Epsilon decay plot
    if metrics.get('training', {}).get('epsilon_values'):
        fig, ax = plt.subplots(figsize=(12, 6))
        epsilon_values = metrics['training']['epsilon_values']
        
        ax.plot(epsilon_values, 'purple', linewidth=2)
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Epsilon')
        ax.set_title('Exploration Rate (Epsilon) Decay')
        ax.grid(True, alpha=0.3)
        
        plot_file = Path(output_dir) / 'epsilon_decay.png'
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plot_files.append(str(plot_file))
        
        if show_plots:
            plt.show()
        plt.close()
    
    print(f"Created {len(plot_files)} training plots in {output_dir}")
    return plot_files


def plot_battle_analysis(
    battle_data: pd.DataFrame,
    output_dir: str = "logs/plots",
    show_plots: bool = False
) -> List[str]:
    """
    Create plots for battle analysis.
    
    Args:
        battle_data: DataFrame with battle data
        output_dir: Directory to save plots
        show_plots: Whether to display plots
        
    Returns:
        List of created plot file paths
    """
    if battle_data.empty:
        print("No battle data available for plotting")
        return []
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plot_files = []
    
    # Set style
    plt.style.use('seaborn-v0_8')
    
    # 1. Win rate over time
    if 'timestamp' in battle_data.columns:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        battle_data['timestamp'] = pd.to_datetime(battle_data['timestamp'])
        battle_data = battle_data.sort_values('timestamp')
        battle_data['win_numeric'] = (battle_data['result'] == 'win').astype(int)
        battle_data['rolling_win_rate'] = battle_data['win_numeric'].rolling(
            window=20, min_periods=1
        ).mean()
        
        ax.plot(battle_data['timestamp'], battle_data['rolling_win_rate'], 
                'b-', linewidth=2, label='Rolling Win Rate (20 battles)')
        ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, label='50% Win Rate')
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Win Rate')
        ax.set_title('Win Rate Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        plot_file = Path(output_dir) / 'win_rate_timeline.png'
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plot_files.append(str(plot_file))
        
        if show_plots:
            plt.show()
        plt.close()
    
    # 2. Battle length distribution
    if 'turns' in battle_data.columns:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Histogram
        ax1.hist(battle_data['turns'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_xlabel('Battle Length (Turns)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Battle Length Distribution')
        ax1.grid(True, alpha=0.3)
        
        # Box plot by result
        if 'result' in battle_data.columns:
            sns.boxplot(data=battle_data, x='result', y='turns', ax=ax2)
            ax2.set_title('Battle Length by Result')
        
        plot_file = Path(output_dir) / 'battle_length_analysis.png'
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plot_files.append(str(plot_file))
        
        if show_plots:
            plt.show()
        plt.close()
    
    # 3. Performance by opponent type
    if 'opponent' in battle_data.columns:
        opponent_stats = battle_data.groupby('opponent').agg({
            'result': lambda x: (x == 'win').mean(),
            'turns': 'mean'
        }).round(3)
        
        if len(opponent_stats) > 1:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Win rate by opponent
            opponent_stats['result'].plot(kind='bar', ax=ax1, color='lightgreen')
            ax1.set_title('Win Rate by Opponent Type')
            ax1.set_ylabel('Win Rate')
            ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.7)
            ax1.tick_params(axis='x', rotation=45)
            
            # Average turns by opponent
            opponent_stats['turns'].plot(kind='bar', ax=ax2, color='lightcoral')
            ax2.set_title('Average Battle Length by Opponent')
            ax2.set_ylabel('Average Turns')
            ax2.tick_params(axis='x', rotation=45)
            
            plot_file = Path(output_dir) / 'opponent_analysis.png'
            plt.savefig(plot_file, dpi=150, bbox_inches='tight')
            plot_files.append(str(plot_file))
            
            if show_plots:
                plt.show()
            plt.close()
    
    print(f"Created {len(plot_files)} battle analysis plots in {output_dir}")
    return plot_files


def evaluate_model_performance(
    model_results: List[Dict[str, Any]],
    baseline_win_rate: float = 0.5
) -> Dict[str, Any]:
    """
    Evaluate model performance against baseline.
    
    Args:
        model_results: List of evaluation results
        baseline_win_rate: Baseline win rate to compare against
        
    Returns:
        Performance evaluation metrics
    """
    if not model_results:
        return {"error": "No evaluation results provided"}
    
    # Calculate average performance
    avg_win_rate = np.mean([result.get('win_rate', 0) for result in model_results])
    total_battles = sum([result.get('battles_completed', 0) for result in model_results])
    total_wins = sum([result.get('wins', 0) for result in model_results])
    
    # Performance metrics
    improvement_over_baseline = avg_win_rate - baseline_win_rate
    relative_improvement = (improvement_over_baseline / baseline_win_rate) * 100 if baseline_win_rate > 0 else 0
    
    # Confidence interval (approximate)
    std_error = np.sqrt(avg_win_rate * (1 - avg_win_rate) / total_battles) if total_battles > 0 else 0
    confidence_interval = (
        max(0, avg_win_rate - 1.96 * std_error),
        min(1, avg_win_rate + 1.96 * std_error)
    )
    
    # Performance by opponent type
    opponent_performance = {}
    for result in model_results:
        opponent_type = result.get('opponent_type', 'unknown')
        if opponent_type not in opponent_performance:
            opponent_performance[opponent_type] = []
        opponent_performance[opponent_type].append(result.get('win_rate', 0))
    
    # Average by opponent type
    opponent_averages = {
        opponent: np.mean(rates) 
        for opponent, rates in opponent_performance.items()
    }
    
    return {
        'avg_win_rate': avg_win_rate,
        'total_battles': total_battles,
        'total_wins': total_wins,
        'baseline_win_rate': baseline_win_rate,
        'improvement_over_baseline': improvement_over_baseline,
        'relative_improvement_percent': relative_improvement,
        'confidence_interval': confidence_interval,
        'opponent_performance': opponent_averages,
        'performance_grade': _grade_performance(avg_win_rate, baseline_win_rate)
    }


def _grade_performance(win_rate: float, baseline: float = 0.5) -> str:
    """Grade model performance based on win rate."""
    improvement = win_rate - baseline
    
    if improvement >= 0.3:
        return "Excellent"
    elif improvement >= 0.2:
        return "Very Good"
    elif improvement >= 0.1:
        return "Good"
    elif improvement >= 0.0:
        return "Fair"
    else:
        return "Poor"


def cleanup_old_files(
    directory: str,
    pattern: str = "*",
    max_age_days: int = 30,
    max_files: Optional[int] = None,
    dry_run: bool = True
) -> List[str]:
    """
    Clean up old files in directory.
    
    Args:
        directory: Directory to clean
        pattern: File pattern to match
        max_age_days: Maximum age in days
        max_files: Maximum number of files to keep
        dry_run: If True, only show what would be deleted
        
    Returns:
        List of files that were (or would be) deleted
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        return []
    
    # Find matching files
    files = list(dir_path.glob(pattern))
    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    
    # Files to delete
    to_delete = []
    
    # Delete by age
    cutoff_time = time.time() - (max_age_days * 24 * 3600)
    for file_path in files:
        if file_path.stat().st_mtime < cutoff_time:
            to_delete.append(file_path)
    
    # Delete by count (keep newest)
    if max_files and len(files) > max_files:
        to_delete.extend(files[max_files:])
    
    # Remove duplicates
    to_delete = list(set(to_delete))
    
    if dry_run:
        print(f"Would delete {len(to_delete)} files from {directory}")
        for file_path in to_delete:
            print(f"  - {file_path.name}")
    else:
        for file_path in to_delete:
            try:
                file_path.unlink()
                print(f"Deleted {file_path}")
            except Exception as e:
                print(f"Error deleting {file_path}: {e}")
    
    return [str(f) for f in to_delete]


def export_training_report(
    metrics_file: str,
    battle_data: Optional[pd.DataFrame] = None,
    output_file: str = "training_report.html"
) -> str:
    """
    Export comprehensive training report as HTML.
    
    Args:
        metrics_file: Path to metrics JSON file
        battle_data: Optional battle data DataFrame
        output_file: Output HTML file path
        
    Returns:
        Path to created report file
    """
    try:
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
    except Exception as e:
        print(f"Error loading metrics: {e}")
        return ""
    
    # Generate HTML report
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Pokemon AI Training Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .section {{ margin: 20px 0; }}
            .metric {{ background: #f5f5f5; padding: 10px; margin: 5px 0; border-radius: 5px; }}
            .good {{ color: green; }}
            .warning {{ color: orange; }}
            .error {{ color: red; }}
            table {{ border-collapse: collapse; width: 100%; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #f2f2f2; }}
        </style>
    </head>
    <body>
        <h1>Pokemon AI Training Report</h1>
        <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <div class="section">
            <h2>Training Summary</h2>
            <div class="metric">Total Battles: {metrics.get('system', {}).get('total_battles', 'N/A')}</div>
            <div class="metric">Training Time: {metrics.get('system', {}).get('training_time', 0) / 3600:.1f} hours</div>
        </div>
        
        <div class="section">
            <h2>Performance Metrics</h2>
            <div class="metric">Final Episode Reward: {metrics.get('training', {}).get('episode_rewards', [0])[-1] if metrics.get('training', {}).get('episode_rewards') else 'N/A'}</div>
            <div class="metric">Final Win Rate: {metrics.get('training', {}).get('win_rates', [0])[-1] if metrics.get('training', {}).get('win_rates') else 'N/A'}</div>
        </div>
        
        <div class="section">
            <h2>Model Configuration</h2>
            <div class="metric">Agent Type: {metrics.get('agent_config', {}).get('type', 'N/A')}</div>
            <div class="metric">Learning Rate: {metrics.get('agent_config', {}).get('learning_rate', 'N/A')}</div>
            <div class="metric">Gamma: {metrics.get('agent_config', {}).get('gamma', 'N/A')}</div>
        </div>
    </body>
    </html>
    """
    
    try:
        with open(output_file, 'w') as f:
            f.write(html_content)
        print(f"Training report exported to {output_file}")
        return output_file
    except Exception as e:
        print(f"Error creating report: {e}")
        return ""