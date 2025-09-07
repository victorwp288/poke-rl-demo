"""
Logging and Metrics Tracking for Pokemon RL System

This module provides comprehensive logging, metrics tracking, and
integration with monitoring services like Weights & Biases.
"""

import os
import json
import time
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path
import numpy as np

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

from .config import Config


class MetricsTracker:
    """
    Tracks and stores training and battle metrics.
    """
    
    def __init__(self, log_dir: str = "logs"):
        """
        Initialize metrics tracker.
        
        Args:
            log_dir: Directory for storing logs
        """
        self.log_dir = log_dir
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        
        # Metrics storage
        self.metrics = {
            'training': {
                'episode_rewards': [],
                'losses': [],
                'win_rates': [],
                'epsilon_values': [],
                'q_values': [],
                'episodes': []
            },
            'battles': {
                'battle_results': [],
                'battle_lengths': [],
                'opponent_types': [],
                'timestamps': []
            },
            'evaluation': {
                'eval_win_rates': [],
                'eval_episodes': [],
                'eval_timestamps': [],
                'opponent_performances': {}
            },
            'system': {
                'training_time': 0.0,
                'total_battles': 0,
                'session_start': datetime.now().isoformat()
            }
        }
        
        # Session tracking
        self.session_start_time = time.time()
        self.last_save_time = time.time()
        
    def log_training_step(
        self,
        episode: int,
        reward: float,
        loss: Optional[float] = None,
        epsilon: Optional[float] = None,
        q_value: Optional[float] = None
    ):
        """
        Log a training step.
        
        Args:
            episode: Episode number
            reward: Episode reward
            loss: Training loss
            epsilon: Current epsilon value
            q_value: Average Q-value
        """
        self.metrics['training']['episodes'].append(episode)
        self.metrics['training']['episode_rewards'].append(reward)
        
        if loss is not None:
            self.metrics['training']['losses'].append(loss)
        
        if epsilon is not None:
            self.metrics['training']['epsilon_values'].append(epsilon)
            
        if q_value is not None:
            self.metrics['training']['q_values'].append(q_value)
    
    def log_battle_result(
        self,
        won: bool,
        battle_length: int,
        opponent_type: str = "unknown",
        additional_data: Optional[Dict] = None
    ):
        """
        Log a battle result.
        
        Args:
            won: Whether the battle was won
            battle_length: Number of turns in battle
            opponent_type: Type of opponent
            additional_data: Additional battle data
        """
        self.metrics['battles']['battle_results'].append(1 if won else 0)
        self.metrics['battles']['battle_lengths'].append(battle_length)
        self.metrics['battles']['opponent_types'].append(opponent_type)
        self.metrics['battles']['timestamps'].append(datetime.now().isoformat())
        self.metrics['system']['total_battles'] += 1
        
        # Calculate recent win rate
        recent_results = self.metrics['battles']['battle_results'][-100:]
        if recent_results:
            win_rate = sum(recent_results) / len(recent_results)
            self.metrics['training']['win_rates'].append(win_rate)
    
    def log_evaluation(
        self,
        win_rate: float,
        episodes: int,
        opponent_type: str = "random"
    ):
        """
        Log evaluation results.
        
        Args:
            win_rate: Win rate in evaluation
            episodes: Number of evaluation episodes
            opponent_type: Type of opponent evaluated against
        """
        self.metrics['evaluation']['eval_win_rates'].append(win_rate)
        self.metrics['evaluation']['eval_episodes'].append(episodes)
        self.metrics['evaluation']['eval_timestamps'].append(datetime.now().isoformat())
        
        if opponent_type not in self.metrics['evaluation']['opponent_performances']:
            self.metrics['evaluation']['opponent_performances'][opponent_type] = []
        
        self.metrics['evaluation']['opponent_performances'][opponent_type].append({
            'win_rate': win_rate,
            'episodes': episodes,
            'timestamp': datetime.now().isoformat()
        })
    
    def get_recent_metrics(self, n: int = 100) -> Dict[str, Any]:
        """
        Get recent metrics summary.
        
        Args:
            n: Number of recent entries to consider
            
        Returns:
            Dictionary of recent metrics
        """
        recent_rewards = self.metrics['training']['episode_rewards'][-n:]
        recent_losses = self.metrics['training']['losses'][-n:]
        recent_results = self.metrics['battles']['battle_results'][-n:]
        
        return {
            'avg_reward': np.mean(recent_rewards) if recent_rewards else 0,
            'avg_loss': np.mean(recent_losses) if recent_losses else 0,
            'win_rate': np.mean(recent_results) if recent_results else 0,
            'total_battles': self.metrics['system']['total_battles'],
            'session_duration': time.time() - self.session_start_time,
            'recent_episodes': len(recent_rewards)
        }
    
    def save_metrics(self, filename: Optional[str] = None):
        """
        Save metrics to JSON file.
        
        Args:
            filename: Optional filename (auto-generated if None)
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"metrics_{timestamp}.json"
        
        filepath = Path(self.log_dir) / filename
        
        # Update system metrics
        self.metrics['system']['training_time'] = time.time() - self.session_start_time
        
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        
        self.last_save_time = time.time()
        print(f"Metrics saved to {filepath}")
    
    def load_metrics(self, filepath: str):
        """
        Load metrics from JSON file.
        
        Args:
            filepath: Path to metrics file
        """
        with open(filepath, 'r') as f:
            loaded_metrics = json.load(f)
        
        # Merge with current metrics
        for category, data in loaded_metrics.items():
            if category in self.metrics:
                if isinstance(data, dict):
                    self.metrics[category].update(data)
                elif isinstance(data, list):
                    self.metrics[category].extend(data)
        
        print(f"Metrics loaded from {filepath}")


class PokemonLogger:
    """
    Comprehensive logger for Pokemon RL system.
    
    Integrates Python logging, metrics tracking, and optional Wandb.
    """
    
    def __init__(self, config: Config):
        """
        Initialize logger with configuration.
        
        Args:
            config: System configuration
        """
        self.config = config
        self.log_dir = config.paths.logs_dir
        
        # Create log directory
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        
        # Initialize Python logger
        self.logger = self._setup_python_logger()
        
        # Initialize metrics tracker
        self.metrics_tracker = MetricsTracker(self.log_dir)
        
        # Initialize Wandb if enabled
        self.wandb_run = None
        if config.logging.use_wandb and WANDB_AVAILABLE:
            self._setup_wandb()
        elif config.logging.use_wandb and not WANDB_AVAILABLE:
            self.logger.warning("Wandb requested but not installed. Install with: pip install wandb")
        
        # Battle logging
        self.battle_logs = []
        
        self.logger.info("Pokemon RL Logger initialized")
    
    def _setup_python_logger(self) -> logging.Logger:
        """Setup Python logging."""
        logger = logging.getLogger('pokemon_rl')
        logger.setLevel(getattr(logging, self.config.logging.level))
        
        # Clear existing handlers
        logger.handlers.clear()
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(console_format)
        logger.addHandler(console_handler)
        
        # File handler if enabled
        if self.config.logging.log_to_file:
            log_file = Path(self.log_dir) / f"pokemon_rl_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(console_format)
            logger.addHandler(file_handler)
        
        return logger
    
    def _setup_wandb(self):
        """Setup Weights & Biases logging."""
        try:
            self.wandb_run = wandb.init(
                project=self.config.logging.wandb_project,
                entity=self.config.logging.wandb_entity,
                config={
                    'agent_config': self.config.agent.__dict__,
                    'training_config': self.config.training.__dict__,
                    'model_config': self.config.model.__dict__,
                },
                reinit=True
            )
            self.logger.info("Wandb logging initialized")
        except Exception as e:
            self.logger.error(f"Failed to initialize Wandb: {e}")
            self.wandb_run = None
    
    def log_training_step(self, **kwargs):
        """Log training step to all systems."""
        # Log to metrics tracker
        self.metrics_tracker.log_training_step(**kwargs)
        
        # Log to Wandb if available
        if self.wandb_run:
            wandb_data = {f"train/{k}": v for k, v in kwargs.items() if v is not None}
            self.wandb_run.log(wandb_data)
        
        # Log to Python logger periodically
        if kwargs.get('episode', 0) % self.config.logging.metrics_frequency == 0:
            recent_metrics = self.metrics_tracker.get_recent_metrics()
            self.logger.info(
                f"Episode {kwargs.get('episode', 0)}: "
                f"Reward={kwargs.get('reward', 0):.1f}, "
                f"Win Rate={recent_metrics['win_rate']:.3f}, "
                f"Epsilon={kwargs.get('epsilon', 0):.3f}"
            )
    
    def log_battle_result(self, **kwargs):
        """Log battle result to all systems."""
        # Log to metrics tracker
        self.metrics_tracker.log_battle_result(**kwargs)
        
        # Log to battle history if enabled
        if self.config.logging.log_battles:
            battle_log = {
                'timestamp': datetime.now().isoformat(),
                **kwargs
            }
            self.battle_logs.append(battle_log)
        
        # Log to Wandb if available
        if self.wandb_run:
            wandb_data = {
                'battle/result': 1 if kwargs.get('won') else 0,
                'battle/length': kwargs.get('battle_length', 0),
                'battle/opponent_type': kwargs.get('opponent_type', 'unknown')
            }
            self.wandb_run.log(wandb_data)
    
    def log_evaluation(self, **kwargs):
        """Log evaluation results to all systems."""
        # Normalize expected keys
        win_rate = kwargs.get('win_rate', 0)
        episodes = kwargs.get('episodes', kwargs.get('battles_completed', 0))
        opponent_type = kwargs.get('opponent_type', 'random')

        # Log to metrics tracker
        try:
            self.metrics_tracker.log_evaluation(win_rate=win_rate, episodes=episodes, opponent_type=opponent_type)
        except Exception:
            # Be resilient if tracker signature changes
            pass
        
        # Log to Python logger
        self.logger.info(
            f"Evaluation vs {opponent_type}: Win Rate={win_rate:.3f} ({episodes} episodes)"
        )
        
        # Log to Wandb if available
        if self.wandb_run:
            wandb_data = {
                f'eval/{opponent_type}/win_rate': win_rate,
                f'eval/{opponent_type}/episodes': episodes
            }
            self.wandb_run.log(wandb_data)
    
    def log_model_checkpoint(self, checkpoint_path: str, metrics: Dict[str, Any]):
        """
        Log model checkpoint.
        
        Args:
            checkpoint_path: Path to saved model
            metrics: Current metrics
        """
        self.logger.info(f"Model checkpoint saved: {checkpoint_path}")
        
        if self.wandb_run:
            # Save model as artifact
            artifact = wandb.Artifact('model_checkpoint', type='model')
            artifact.add_file(checkpoint_path)
            self.wandb_run.log_artifact(artifact)
            
            # Log metrics
            self.wandb_run.log({'checkpoint/save_time': time.time()})
    
    def log_system_info(self, info: Dict[str, Any]):
        """Log system information."""
        self.logger.info(f"System info: {info}")
        
        if self.wandb_run:
            for key, value in info.items():
                self.wandb_run.config[f"system/{key}"] = value
    
    def save_logs(self):
        """Save all logs to disk."""
        # Save metrics
        self.metrics_tracker.save_metrics()
        
        # Save battle logs if enabled
        if self.config.logging.log_battles and self.battle_logs:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            battle_log_file = Path(self.log_dir) / f"battles_{timestamp}.json"
            
            with open(battle_log_file, 'w') as f:
                json.dump(self.battle_logs, f, indent=2)
            
            self.logger.info(f"Battle logs saved: {battle_log_file}")
    
    def get_summary(self) -> str:
        """Get formatted summary of current session."""
        recent_metrics = self.metrics_tracker.get_recent_metrics()
        
        summary = f"""
Pokemon RL Training Summary:
============================
Total Battles: {recent_metrics['total_battles']}
Recent Win Rate: {recent_metrics['win_rate']:.3f}
Average Reward: {recent_metrics['avg_reward']:.1f}
Average Loss: {recent_metrics['avg_loss']:.4f}
Session Duration: {recent_metrics['session_duration']/3600:.1f} hours
"""
        return summary
    
    def close(self):
        """Clean up logger resources."""
        # Save final logs
        self.save_logs()
        
        # Close Wandb run
        if self.wandb_run:
            self.wandb_run.finish()
        
        self.logger.info("Pokemon RL Logger closed")


class BattleReplayLogger:
    """
    Specialized logger for saving detailed battle replays.
    """
    
    def __init__(self, log_dir: str = "logs/replays"):
        """
        Initialize replay logger.
        
        Args:
            log_dir: Directory for replay logs
        """
        self.log_dir = log_dir
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        
        self.current_replay = None
    
    def start_battle_replay(self, battle_id: str, metadata: Dict[str, Any]):
        """Start logging a new battle replay."""
        self.current_replay = {
            'battle_id': battle_id,
            'metadata': metadata,
            'turns': [],
            'start_time': datetime.now().isoformat()
        }
    
    def log_turn(
        self,
        turn_number: int,
        state: Any,
        action: int,
        reward: float,
        additional_data: Optional[Dict] = None
    ):
        """Log a single turn."""
        if self.current_replay:
            turn_data = {
                'turn': turn_number,
                'action': action,
                'reward': reward,
                'timestamp': datetime.now().isoformat()
            }
            
            if additional_data:
                turn_data.update(additional_data)
            
            self.current_replay['turns'].append(turn_data)
    
    def finish_battle_replay(self, result: bool):
        """Finish and save the current battle replay."""
        if self.current_replay:
            self.current_replay['result'] = result
            self.current_replay['end_time'] = datetime.now().isoformat()
            
            # Save to file
            filename = f"replay_{self.current_replay['battle_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            filepath = Path(self.log_dir) / filename
            
            with open(filepath, 'w') as f:
                json.dump(self.current_replay, f, indent=2)
            
            self.current_replay = None
            return str(filepath)
        
        return None
