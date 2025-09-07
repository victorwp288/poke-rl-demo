"""
Configuration Management for Pokemon RL System

This module handles loading and managing configuration files,
environment variables, and runtime settings.
"""

import os
import yaml
import json
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class PokemonShowdownConfig:
    """Pokemon Showdown connection configuration."""
    username: str
    password: str
    team: Optional[str] = None
    battle_format: str = "gen8randombattle"
    server_url: str = "sim.smogon.com:8000"


@dataclass
class AgentConfig:
    """DQN Agent configuration."""
    type: str = "DQN"
    state_size: int = 150
    action_size: int = 9
    learning_rate: float = 0.001
    gamma: float = 0.95
    epsilon: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.995
    memory_size: int = 10000
    batch_size: int = 32
    target_update_freq: int = 1000


@dataclass
class TrainingConfig:
    """Training configuration."""
    random_battles: int = 2000
    ladder_battles: int = 1000
    eval_frequency: int = 500
    eval_battles: int = 100
    checkpoint_frequency: int = 1000
    auto_save: bool = True
    early_stopping: bool = True
    patience: int = 1000
    min_win_rate_improvement: float = 0.01
    # Offline simulated training tuning
    gradient_steps: int = 1
    warmup_battles: int = 5
    max_steps_per_battle: int = 100
    eval_sweep_every: int = 20
    eval_sweep_episodes: int = 10
    eval_divergence_threshold: float = 0.10


@dataclass
class ModelConfig:
    """Neural network model configuration."""
    hidden_layers: list = None
    dropout_rates: list = None
    activation: str = "relu"
    output_activation: str = "linear"
    loss_function: str = "huber"
    optimizer: str = "adam"
    
    def __post_init__(self):
        if self.hidden_layers is None:
            self.hidden_layers = [256, 256, 128, 64]
        if self.dropout_rates is None:
            self.dropout_rates = [0.3, 0.3, 0.2, 0.0]


@dataclass
class BattleInterfaceConfig:
    """Battle interface configuration."""
    enable_learning: bool = True
    log_battles: bool = True
    auto_accept_challenges: bool = False
    challenge_timeout: int = 600
    adaptive_learning: bool = True
    performance_window: int = 50
    learning_threshold: float = 0.1


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    log_to_file: bool = True
    log_battles: bool = True
    save_replay_buffer: bool = False
    track_metrics: bool = True
    metrics_frequency: int = 100
    use_wandb: bool = False
    wandb_project: str = "pokemon-rl"
    wandb_entity: Optional[str] = None


@dataclass
class PathsConfig:
    """File paths configuration."""
    models_dir: str = "models"
    logs_dir: str = "logs"
    configs_dir: str = "configs"
    data_dir: str = "data"
    model_file: str = "dqn_pokemon.h5"
    checkpoint_prefix: str = "checkpoint"
    final_model: str = "final_model.h5"


@dataclass
class EnvironmentConfig:
    """Environment configuration."""
    normalize_stats: bool = True
    include_team_preview: bool = False
    include_weather: bool = True
    include_terrain: bool = True
    reward_win: float = 100.0
    reward_loss: float = -100.0
    reward_faint: float = -25.0
    reward_ko_opponent: float = 15.0
    reward_hp_change: float = 10.0
    reward_turn_penalty: float = -0.1


@dataclass
class PerformanceConfig:
    """Performance configuration."""
    use_multiprocessing: bool = False
    num_workers: int = 1
    use_gpu: bool = True
    gpu_memory_growth: bool = True
    mixed_precision: bool = False
    parallel_environments: int = 1
    async_training: bool = False
    # Parallel inference batch size for simulated training
    parallel_infer_batch_size: int = 32


@dataclass
class TuningConfig:
    """Hyperparameter tuning configuration."""
    method: str = "random"  # "grid" or "random"
    max_trials: int = 20
    k_folds: int = 3
    train_battles: int = 200
    eval_episodes: int = 30
    num_workers: int = 1
    seed: int = 42
    score_metric: str = "win_rate"  # which metric to optimize
    minimize: bool = False
    early_stop_no_improve_trials: int = 0
    time_budget_minutes: Optional[int] = None
    results_dir: str = "logs"
    use_tui: bool = False
    # Nested parameter space; dict of sections (e.g., 'agent', 'training') -> param -> list | range-spec
    parameter_space: Optional[dict] = None
    # Fixed params to enforce during tuning (override base config before applying trial params)
    fixed_params: Optional[dict] = None


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    opponents: list = None
    eval_episodes: int = 100
    eval_deterministic: bool = True
    tournament_players: list = None
    tournament_battles_per_player: int = 10
    
    def __post_init__(self):
        if self.opponents is None:
            self.opponents = ["random", "max_power"]
        if self.tournament_players is None:
            self.tournament_players = []


@dataclass
class DevelopmentConfig:
    """Development configuration."""
    debug_mode: bool = False
    verbose_logging: bool = False
    save_battle_replays: bool = False
    test_mode: bool = False
    quick_training: bool = False
    mock_battles: bool = False
    enable_tui: bool = False
    tui_refresh_hz: float = 4.0
    tui_show_workers: bool = True
    tui_max_workers: int = 8
    enable_tui: bool = False


@dataclass
class Config:
    """Main configuration class."""
    pokemon_showdown: PokemonShowdownConfig
    agent: AgentConfig
    training: TrainingConfig
    model: ModelConfig
    battle_interface: BattleInterfaceConfig
    logging: LoggingConfig
    paths: PathsConfig
    environment: EnvironmentConfig
    performance: PerformanceConfig
    tuning: TuningConfig
    evaluation: EvaluationConfig
    development: DevelopmentConfig


class ConfigManager:
    """
    Configuration manager for Pokemon RL system.
    
    Handles loading, validation, and management of configuration files.
    """
    
    def __init__(self, config_path: Optional[str] = None, allow_missing_credentials: bool = False):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path or "configs/default_config.yaml"
        self.config: Optional[Config] = None
        # When True, skip strict credential checks (useful for offline/sim runs)
        self.allow_missing_credentials = allow_missing_credentials
        
    def load_config(self, config_path: Optional[str] = None) -> Config:
        """
        Load configuration from file.
        
        Args:
            config_path: Path to configuration file (overrides default)
            
        Returns:
            Loaded configuration
        """
        if config_path:
            self.config_path = config_path
            
        # Try to load from file
        if os.path.exists(self.config_path):
            print(f"Loading configuration from {self.config_path}")
            config_data = self._load_file(self.config_path)
        else:
            print(f"Config file {self.config_path} not found, using defaults")
            config_data = {}
        
        # Override with environment variables
        config_data = self._apply_env_overrides(config_data)
        
        # Create configuration objects
        self.config = self._create_config_objects(config_data)
        
        # Validate configuration
        self._validate_config(self.config)
        
        return self.config
    
    def _load_file(self, filepath: str) -> Dict[str, Any]:
        """Load configuration from YAML or JSON file."""
        with open(filepath, 'r') as f:
            if filepath.endswith('.yaml') or filepath.endswith('.yml'):
                return yaml.safe_load(f) or {}
            elif filepath.endswith('.json'):
                return json.load(f) or {}
            else:
                raise ValueError(f"Unsupported config file format: {filepath}")
    
    def _apply_env_overrides(self, config_data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply environment variable overrides."""
        # Common environment variable mappings
        env_mappings = {
            'POKEMON_USERNAME': ['pokemon_showdown', 'username'],
            'POKEMON_PASSWORD': ['pokemon_showdown', 'password'],
            'POKEMON_TEAM': ['pokemon_showdown', 'team'],
            'POKEMON_FORMAT': ['pokemon_showdown', 'battle_format'],
            'LEARNING_RATE': ['agent', 'learning_rate'],
            'EPSILON_DECAY': ['agent', 'epsilon_decay'],
            'BATCH_SIZE': ['agent', 'batch_size'],
            'USE_GPU': ['performance', 'use_gpu'],
            'DEBUG_MODE': ['development', 'debug_mode'],
            'WANDB_PROJECT': ['logging', 'wandb_project'],
            'WANDB_ENTITY': ['logging', 'wandb_entity'],
        }
        
        for env_var, config_path in env_mappings.items():
            env_value = os.getenv(env_var)
            if env_value is not None:
                # Convert string values to appropriate types
                if env_value.lower() in ('true', 'false'):
                    env_value = env_value.lower() == 'true'
                elif env_value.isdigit():
                    env_value = int(env_value)
                elif env_value.replace('.', '', 1).isdigit():
                    env_value = float(env_value)
                
                # Set the value in config_data
                current = config_data
                for key in config_path[:-1]:
                    current = current.setdefault(key, {})
                current[config_path[-1]] = env_value
        
        return config_data
    
    def _create_config_objects(self, config_data: Dict[str, Any]) -> Config:
        """Create configuration objects from data."""
        return Config(
            pokemon_showdown=PokemonShowdownConfig(**config_data.get('pokemon_showdown', {})),
            agent=AgentConfig(**config_data.get('agent', {})),
            training=TrainingConfig(**config_data.get('training', {})),
            model=ModelConfig(**config_data.get('model', {})),
            battle_interface=BattleInterfaceConfig(**config_data.get('battle_interface', {})),
            logging=LoggingConfig(**config_data.get('logging', {})),
            paths=PathsConfig(**config_data.get('paths', {})),
            environment=EnvironmentConfig(**config_data.get('environment', {})),
            performance=PerformanceConfig(**config_data.get('performance', {})),
            tuning=TuningConfig(**config_data.get('tuning', {})),
            evaluation=EvaluationConfig(**config_data.get('evaluation', {})),
            development=DevelopmentConfig(**config_data.get('development', {}))
        )
    
    def _validate_config(self, config: Config):
        """Validate configuration values."""
        # Validate required fields (unless offline/allow-missing is enabled)
        if not self.allow_missing_credentials:
            if not config.pokemon_showdown.username:
                raise ValueError("Pokemon Showdown username is required")
            if not config.pokemon_showdown.password:
                raise ValueError("Pokemon Showdown password is required")
        
        # Validate numeric ranges
        if not 0 <= config.agent.epsilon <= 1:
            raise ValueError("Agent epsilon must be between 0 and 1")
        if not 0 <= config.agent.epsilon_min <= 1:
            raise ValueError("Agent epsilon_min must be between 0 and 1")
        if not 0 < config.agent.gamma <= 1:
            raise ValueError("Agent gamma must be between 0 and 1")
        if config.agent.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")
        
        # Validate paths
        for path_attr in ['models_dir', 'logs_dir', 'configs_dir', 'data_dir']:
            path = getattr(config.paths, path_attr)
            Path(path).mkdir(parents=True, exist_ok=True)
    
    def save_config(self, filepath: str):
        """Save current configuration to file."""
        if not self.config:
            raise RuntimeError("No configuration loaded")
        
        config_dict = asdict(self.config)
        
        with open(filepath, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        
        print(f"Configuration saved to {filepath}")
    
    def get_config(self) -> Config:
        """Get current configuration."""
        if not self.config:
            self.load_config()
        return self.config
    
    def update_config(self, updates: Dict[str, Any]):
        """Update configuration with new values."""
        if not self.config:
            self.load_config()
        
        # Apply updates recursively
        def update_nested(obj, updates_dict):
            for key, value in updates_dict.items():
                if hasattr(obj, key):
                    if isinstance(value, dict) and hasattr(getattr(obj, key), '__dict__'):
                        update_nested(getattr(obj, key), value)
                    else:
                        setattr(obj, key, value)
        
        update_nested(self.config, updates)
        
        # Re-validate
        self._validate_config(self.config)
    
    def create_training_config(self, **overrides) -> Config:
        """Create a configuration optimized for training."""
        config = self.get_config()
        
        # Training optimizations
        training_overrides = {
            'performance': {
                'use_gpu': True,
                'gpu_memory_growth': True
            },
            'logging': {
                'track_metrics': True,
                'log_battles': True
            },
            'battle_interface': {
                'enable_learning': True,
                'adaptive_learning': True
            }
        }
        
        # Apply overrides
        training_overrides.update(overrides)
        self.update_config(training_overrides)
        
        return self.config
    
    def create_evaluation_config(self, **overrides) -> Config:
        """Create a configuration optimized for evaluation."""
        config = self.get_config()
        
        # Evaluation optimizations
        eval_overrides = {
            'agent': {
                'epsilon': 0.0  # No exploration during evaluation
            },
            'battle_interface': {
                'enable_learning': False,
                'adaptive_learning': False
            },
            'development': {
                'verbose_logging': True
            }
        }
        
        # Apply overrides
        eval_overrides.update(overrides)
        self.update_config(eval_overrides)
        
        return self.config


# Global configuration instance
_config_manager = ConfigManager()

def get_config() -> Config:
    """Get global configuration instance."""
    return _config_manager.get_config()

def load_config(config_path: str) -> Config:
    """Load configuration from specific path."""
    return _config_manager.load_config(config_path)

def update_config(updates: Dict[str, Any]):
    """Update global configuration."""
    _config_manager.update_config(updates)
