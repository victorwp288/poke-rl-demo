"""
Pokemon AI - Reinforcement Learning Training Script

Main script for training a Pokemon battle AI using reinforcement learning
with poke-env and Pokemon Showdown.
"""

import asyncio
import argparse
import sys
import os
import random
from pathlib import Path

import numpy as np

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.config import ConfigManager, get_config
from src.dqn_agent import DQNAgent, DoubleDQNAgent
from src.trainer import TrainingManager
from src.simulated_trainer import SimulatedTrainer
from src.battle_interface import BattleInterface, ContinuousLearningInterface
from src.logger import PokemonLogger
from src.tuner import HyperparameterTuner
from src.pokemon_env import RLPlayer


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Pokemon AI Reinforcement Learning")
    
    # Mode selection
    parser.add_argument(
        "--mode",
        choices=["train", "battle", "evaluate", "continue", "tune"],
        default="train",
        help="Operating mode"
    )
    
    # Configuration
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Configuration file path"
    )
    
    # Training options
    parser.add_argument(
        "--random-battles",
        type=int,
        help="Number of battles against random opponents"
    )
    
    parser.add_argument(
        "--ladder-battles",
        type=int,
        help="Number of battles against ladder opponents"
    )
    
    parser.add_argument(
        "--load-model",
        type=str,
        help="Path to pre-trained model to load"
    )
    
    parser.add_argument(
        "--save-model",
        type=str,
        help="Path to save trained model"
    )
    
    # Battle mode options
    parser.add_argument(
        "--opponent",
        type=str,
        help="Opponent username for battle mode"
    )
    
    parser.add_argument(
        "--ladder-time",
        type=int,
        default=60,
        help="Minutes to play on ladder"
    )
    
    # Evaluation options
    parser.add_argument(
        "--eval-battles",
        type=int,
        default=100,
        help="Number of evaluation battles"
    )
    
    parser.add_argument(
        "--eval-opponent",
        choices=["random", "max_power"],
        default="random",
        help="Opponent type for evaluation"
    )
    
    # System options
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Force GPU usage"
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode"
    )
    
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging"
    )
    
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Use only simulated training (no internet connection required)"
    )

    # Tuning options (optional overrides)
    parser.add_argument(
        "--tune-method",
        choices=["grid", "random"],
        help="Tuning search method to override config"
    )
    parser.add_argument(
        "--tune-trials",
        type=int,
        help="Max number of trials for random search"
    )
    parser.add_argument(
        "--tune-kfolds",
        type=int,
        help="Number of folds (different seeds)"
    )
    parser.add_argument(
        "--tune-time-min",
        type=int,
        help="Time budget in minutes"
    )
    parser.add_argument(
        "--tune-metric",
        type=str,
        help="Score metric (win_rate|reward|time)"
    )
    parser.add_argument(
        "--tune-results-dir",
        type=str,
        help="Directory to store tuning results"
    )
    parser.add_argument(
        "--tune-tui",
        action="store_true",
        help="Enable live TUI during tuning"
    )
    
    return parser.parse_args()


async def train_mode(config, logger, args):
    """Run training mode."""
    print("=== POKEMON AI TRAINING MODE ===")
    
    # Create agent
    agent_class = DoubleDQNAgent if config.agent.type == "DoubleDQN" else DQNAgent
    agent = agent_class(
        state_size=config.agent.state_size,
        action_size=config.agent.action_size,
        learning_rate=config.agent.learning_rate,
        gamma=config.agent.gamma,
        epsilon=config.agent.epsilon,
        epsilon_min=config.agent.epsilon_min,
        epsilon_decay=config.agent.epsilon_decay,
        memory_size=config.agent.memory_size,
        batch_size=config.agent.batch_size,
        target_update_freq=config.agent.target_update_freq,
        model_path=os.path.join(config.paths.models_dir, config.paths.model_file),
        hidden_layers=list(getattr(config.model, 'hidden_layers', []) or []),
        dropout_rates=list(getattr(config.model, 'dropout_rates', []) or []),
        activation=str(getattr(config.model, 'activation', 'relu')),
        output_activation=str(getattr(config.model, 'output_activation', 'linear')),
    )
    
    # Load pre-trained model if specified
    if args.load_model:
        agent.load_model(args.load_model)
        logger.logger.info(f"Loaded model from {args.load_model}")
    
    # Create trainer
    trainer = TrainingManager(
        agent=agent,
        username=config.pokemon_showdown.username,
        password=config.pokemon_showdown.password,
        team=config.pokemon_showdown.team,
        battle_format=config.pokemon_showdown.battle_format,
        log_dir=config.paths.logs_dir,
        checkpoint_dir=config.paths.models_dir,
        checkpoint_frequency=config.training.checkpoint_frequency
    )
    
    # Set up training parameters
    random_battles = args.random_battles or config.training.random_battles
    ladder_battles = args.ladder_battles or config.training.ladder_battles
    
    try:
        # Start with simulated training (offline)
        print("=== PHASE 1: Simulated Battle Training (Offline) ===")
        simulated_trainer = SimulatedTrainer(agent)
        parallel_envs = max(1, int(config.performance.parallel_environments))
        simulated_results = await simulated_trainer.train_simulated_battles(
            num_battles=random_battles,
            num_workers=parallel_envs,
            gradient_steps=int(config.training.gradient_steps),
            max_steps_per_battle=int(config.training.max_steps_per_battle),
            infer_batch_size=int(config.performance.parallel_infer_batch_size),
            warmup_battles=int(config.training.warmup_battles),
            debug=bool(config.development.verbose_logging),
            enable_tui=bool(config.development.enable_tui),
            tui_refresh_hz=float(getattr(config.development, 'tui_refresh_hz', 4.0)),
            tui_max_workers=int(getattr(config.development, 'tui_max_workers', 8)),
            eval_sweep_every=int(getattr(config.training, 'eval_sweep_every', 20)),
            eval_sweep_episodes=int(getattr(config.training, 'eval_sweep_episodes', 10)),
        )
        logger.log_system_info({"simulated_training": simulated_results})
        # Feed simulated stats into logger metrics so the end-of-run summary reflects offline runs
        try:
            ts = simulated_trainer.training_stats
            mt = logger.metrics_tracker.metrics
            # Training metrics
            mt['training']['episode_rewards'].extend(ts.get('episode_rewards', []))
            mt['training']['losses'].extend(ts.get('training_losses', []))
            mt['training']['win_rates'].extend(ts.get('win_rates', []))
            # System totals
            mt['system']['total_battles'] += int(simulated_results.get('battles_completed', 0))
            # Battle outcomes for win rate calc in summary
            wins = int(simulated_results.get('total_wins', 0))
            losses = int(simulated_results.get('total_losses', 0))
            mt['battles']['battle_results'].extend([1] * wins + [0] * losses)
        except Exception:
            pass
        # Reflect simulated results in summary metrics so end-of-run summary is meaningful
        try:
            logger.metrics_tracker.metrics['system']['total_battles'] += int(simulated_results.get('battles_completed', 0))
        except Exception:
            pass
        
        # Then proceed with online training if not offline-only and network is available
        if not args.offline_only:
            print("\n=== PHASE 2: Online Training ===")
            try:
                online_results = await trainer.run_full_training_pipeline(
                    random_battles=0,  # Skip random since we did simulated
                    ladder_battles=ladder_battles,
                    eval_frequency=config.training.eval_frequency
                )
                results = {
                    "simulated_training": simulated_results,
                    "online_training": online_results
                }
            except Exception as e:
                print(f"Online training failed (this is OK with poor connectivity): {e}")
                print("Continuing with simulated training results only.")
                results = {"simulated_training": simulated_results}
        else:
            print("=== Offline-only mode: Skipping online training ===")
            results = {"simulated_training": simulated_results}
        
        # Log results
        logger.logger.info("Training completed successfully!")
        logger.log_system_info(results)
        
        # Save final model
        save_path = args.save_model or os.path.join(config.paths.models_dir, "final_trained_model.h5")
        agent.save_model(save_path)
        logger.logger.info(f"Final model saved to {save_path}")
        
        return results
        
    except Exception as e:
        logger.logger.error(f"Training failed: {e}")
        raise


async def battle_mode(config, logger, args):
    """Run battle mode against real players."""
    print("=== POKEMON AI BATTLE MODE ===")
    
    # Create agent
    agent_class = DoubleDQNAgent if config.agent.type == "DoubleDQN" else DQNAgent
    agent = agent_class(
        state_size=config.agent.state_size,
        action_size=config.agent.action_size,
        model_path=os.path.join(config.paths.models_dir, config.paths.model_file),
        hidden_layers=list(getattr(config.model, 'hidden_layers', []) or []),
        dropout_rates=list(getattr(config.model, 'dropout_rates', []) or []),
        activation=str(getattr(config.model, 'activation', 'relu')),
        output_activation=str(getattr(config.model, 'output_activation', 'linear')),
    )
    
    # Load model
    model_path = args.load_model or os.path.join(config.paths.models_dir, config.paths.final_model)
    agent.load_model(model_path)
    logger.logger.info(f"Loaded model from {model_path}")
    
    # Create battle interface
    interface_class = ContinuousLearningInterface if config.battle_interface.adaptive_learning else BattleInterface
    interface = interface_class(
        agent=agent,
        username=config.pokemon_showdown.username,
        password=config.pokemon_showdown.password,
        team=config.pokemon_showdown.team,
        battle_format=config.pokemon_showdown.battle_format,
        enable_learning=config.battle_interface.enable_learning,
        log_battles=config.battle_interface.log_battles
    )
    
    # Connect to Pokemon Showdown
    if not await interface.connect():
        logger.logger.error("Failed to connect to Pokemon Showdown")
        return None
    
    try:
        if args.opponent:
            # Challenge specific opponent
            print(f"Challenging {args.opponent}...")
            results = await interface.challenge_user(args.opponent, num_battles=5)
            
        else:
            # Play on ladder
            print(f"Playing on ladder for {args.ladder_time} minutes...")
            results = await interface.ladder_session(duration_minutes=args.ladder_time)
        
        # Log results
        logger.log_system_info(results)
        print(f"Battle session completed: {results}")
        
        return results
        
    except Exception as e:
        logger.logger.error(f"Battle session failed: {e}")
        raise
    finally:
        await interface.disconnect()


async def evaluate_mode(config, logger, args):
    """Run evaluation mode."""
    print("=== POKEMON AI EVALUATION MODE ===")
    
    # Create agent in evaluation mode
    agent_class = DoubleDQNAgent if config.agent.type == "DoubleDQN" else DQNAgent
    agent = agent_class(
        state_size=config.agent.state_size,
        action_size=config.agent.action_size,
        model_path=os.path.join(config.paths.models_dir, config.paths.model_file),
        hidden_layers=list(getattr(config.model, 'hidden_layers', []) or []),
        dropout_rates=list(getattr(config.model, 'dropout_rates', []) or []),
        activation=str(getattr(config.model, 'activation', 'relu')),
        output_activation=str(getattr(config.model, 'output_activation', 'linear')),
    )
    
    # Load model
    model_path = args.load_model or os.path.join(config.paths.models_dir, config.paths.final_model)
    agent.load_model(model_path)
    agent.set_evaluation_mode(True)  # Disable exploration
    logger.logger.info(f"Loaded model from {model_path} for evaluation")
    
    # Offline evaluation path if requested
    if getattr(args, 'offline_only', False):
        try:
            from src.simulated_trainer import SimulatedTrainer
            sim = SimulatedTrainer(agent)
            episodes = int(args.eval_battles)
            win_rate = sim._run_simulated_evaluation(episodes=episodes, max_steps=int(config.training.max_steps_per_battle))
            results = {
                'opponent_type': 'simulated',
                'battles_completed': episodes,
                'wins': int(round(win_rate * episodes)),
                'win_rate': float(win_rate),
                'avg_turns_per_battle': 0,
                'evaluation_time': 0.0,
            }
            logger.log_evaluation(**results)
            print(f"Offline simulated evaluation completed: win rate {win_rate:.3f}")
            return results
        except Exception as e:
            logger.logger.error(f"Offline evaluation failed: {e}")
            # Continue to online path as a fallback

    # Create trainer for evaluation
    trainer = TrainingManager(
        agent=agent,
        username=config.pokemon_showdown.username,
        password=config.pokemon_showdown.password,
        team=config.pokemon_showdown.team,
        battle_format=config.pokemon_showdown.battle_format,
        log_dir=config.paths.logs_dir,
        checkpoint_dir=config.paths.models_dir
    )
    
    try:
        # Run evaluation
        results = await trainer.evaluate_agent(
            num_battles=args.eval_battles,
            opponent_type=args.eval_opponent
        )
        
        # Log results
        logger.log_evaluation(**results)
        print(f"Evaluation completed: {results}")
        
        return results
        
    except Exception as e:
        logger.logger.error(f"Evaluation failed: {e}")
        raise


async def tune_mode(config, logger, args):
    """Run hyperparameter tuning mode."""
    print("=== POKEMON AI TUNING MODE ===")
    # Apply CLI overrides into config.tuning
    try:
        def _apply(obj, updates):
            for k, v in updates.items():
                if hasattr(obj, k) and isinstance(v, dict) and hasattr(getattr(obj, k), '__dict__'):
                    _apply(getattr(obj, k), v)
                elif hasattr(obj, k):
                    setattr(obj, k, v)
        tuning_updates = {}
        if args.tune_method:
            tuning_updates['method'] = args.tune_method
        if args.tune_trials is not None:
            tuning_updates['max_trials'] = int(args.tune_trials)
        if args.tune_kfolds is not None:
            tuning_updates['k_folds'] = int(args.tune_kfolds)
        if args.tune_time_min is not None:
            tuning_updates['time_budget_minutes'] = int(args.tune_time_min)
        if args.tune_metric:
            tuning_updates['score_metric'] = args.tune_metric
        if args.tune_results_dir:
            tuning_updates['results_dir'] = args.tune_results_dir
        if args.tune_tui:
            tuning_updates['use_tui'] = True
        if tuning_updates:
            _apply(config, { 'tuning': tuning_updates })
    except Exception as e:
        logger.logger.warning(f"Failed to apply tuning CLI overrides: {e}")

    tuner = HyperparameterTuner(config, logger)
    results = await tuner.run()
    logger.log_system_info({ 'tuning_results': {
        'total_trials': results.get('total_trials'),
        'elapsed_sec': results.get('elapsed_sec')
    }})
    try:
        best = results.get('best') or {}
        best_score = best.get('score')
        best_assignment = (best.get('result') or {}).get('assignment') or {}
        results_dir = getattr(config.tuning, 'results_dir', config.paths.logs_dir)
        best_cfg_path = os.path.join(results_dir, 'best_config.yaml')
        print("\n=== TUNING COMPLETE ===")
        print(f"Best score: {best_score}")
        print("Best params assignment:")
        import json as _json
        print(_json.dumps(best_assignment, indent=2))
        print(f"Saved best config: {best_cfg_path}")
        print("Train using best config:")
        print(f"  python main.py --mode train --offline-only --config {best_cfg_path}")
    except Exception:
        print("Tuning complete. (Failed to render best assignment summary)")
    return results

def setup_system(config):
    """Setup system configuration based on arguments."""
    # Deterministic seeds
    try:
        seed = int(getattr(getattr(config, 'tuning', object()), 'seed', 42))
    except Exception:
        seed = 42
    try:
        os.environ["PYTHONHASHSEED"] = str(seed)
        random.seed(seed)
        np.random.seed(seed)
    except Exception:
        pass

    # GPU and mixed precision setup
    try:
        import tensorflow as tf
        # GPU configuration
        if getattr(config.performance, 'use_gpu', False):
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                if getattr(config.performance, 'gpu_memory_growth', False):
                    for gpu in gpus:
                        try:
                            tf.config.experimental.set_memory_growth(gpu, True)
                        except Exception:
                            pass
                print(f"GPU setup complete: {len(gpus)} GPU(s) available")
            else:
                print("No GPUs found, using CPU")
        # Mixed precision policy
        if getattr(config.performance, 'mixed_precision', False):
            try:
                from tensorflow.keras import mixed_precision as _mp
                _mp.set_global_policy('mixed_float16')
                pol = _mp.global_policy()
                print(f"Mixed precision enabled: compute={getattr(pol, 'compute_dtype', '?')}, variable={getattr(pol, 'variable_dtype', '?')}")
            except Exception as e:
                print(f"Failed to enable mixed precision: {e}")
        # TF seed (after policy)
        try:
            tf.random.set_seed(seed)
        except Exception:
            pass
    except ImportError:
        print("TensorFlow not available for system setup")


async def main():
    """Main entry point."""
    args = parse_arguments()
    
    # Load configuration
    # Allow missing credentials for offline-only runs
    config_manager = ConfigManager(allow_missing_credentials=args.offline_only)
    config = config_manager.load_config(args.config)
    
    # Apply command line overrides
    if args.gpu:
        config.performance.use_gpu = True
    if args.debug:
        config.development.debug_mode = True
        config.logging.level = "DEBUG"
    if args.wandb:
        config.logging.use_wandb = True
    
    # Setup system
    setup_system(config)
    
    # Initialize logger
    logger = PokemonLogger(config)
    logger.logger.info(f"Starting Pokemon AI in {args.mode} mode")
    logger.log_system_info({
        'mode': args.mode,
        'config_file': args.config,
        'gpu_enabled': config.performance.use_gpu,
        'debug_mode': config.development.debug_mode
    })
    
    try:
        # Run appropriate mode
        if args.mode == "train":
            results = await train_mode(config, logger, args)
        elif args.mode == "battle":
            results = await battle_mode(config, logger, args)
        elif args.mode == "evaluate":
            results = await evaluate_mode(config, logger, args)
        elif args.mode == "continue":
            # Continue training from checkpoint
            args.load_model = args.load_model or os.path.join(config.paths.models_dir, "checkpoint_latest.h5")
            results = await train_mode(config, logger, args)
        elif args.mode == "tune":
            results = await tune_mode(config, logger, args)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
        
        logger.logger.info("Pokemon AI session completed successfully")
        print("\n" + logger.get_summary())
        
    except KeyboardInterrupt:
        logger.logger.info("Session interrupted by user")
        print("\nSession interrupted by user")
    except Exception as e:
        logger.logger.error(f"Session failed: {e}")
        print(f"\nSession failed: {e}")
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    # Check Python version
    if sys.version_info < (3, 8):
        print("Python 3.8 or higher is required")
        sys.exit(1)
    
    # Run main function
    asyncio.run(main())
