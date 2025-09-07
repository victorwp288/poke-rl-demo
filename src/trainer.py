"""
Training Manager for Pokemon RL Agent

This module handles the training loop, self-play, evaluation, and model management
for the Pokemon reinforcement learning system.
"""

import asyncio
import time
import numpy as np
from typing import Dict, List, Optional, Tuple
import json
import os
from datetime import datetime

from poke_env.player import RandomPlayer, SimpleHeuristicsPlayer, MaxBasePowerPlayer
from poke_env import AccountConfiguration, ServerConfiguration

from .pokemon_env import RLPlayer
from .dqn_agent import DQNAgent, DoubleDQNAgent


class TrainingManager:
    """
    Manages the training process for Pokemon RL agents.
    
    Handles:
    - Training loops with different opponents
    - Model checkpointing and evaluation
    - Performance metrics tracking
    - Self-play training
    """
    
    def __init__(
        self,
        agent: DQNAgent,
        username: str,
        password: str,
        team: Optional[str] = None,
        battle_format: str = "gen8randombattle",
        log_dir: str = "logs",
        checkpoint_dir: str = "models",
        checkpoint_frequency: int = 1000
    ):
        """
        Initialize training manager.
        
        Args:
            agent: RL agent to train
            username: Pokemon Showdown username
            password: Pokemon Showdown password
            team: Team string (None for random battles)
            battle_format: Battle format
            log_dir: Directory for training logs
            checkpoint_dir: Directory for model checkpoints
            checkpoint_frequency: Battles between checkpoints
        """
        self.agent = agent
        self.username = username
        self.password = password
        self.team = team
        self.battle_format = battle_format
        self.log_dir = log_dir
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_frequency = checkpoint_frequency
        
        # Create directories
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Training metrics
        self.training_stats = {
            'battles_played': 0,
            'wins': 0,
            'losses': 0,
            'win_rates': [],
            'episode_rewards': [],
            'training_losses': [],
            'evaluation_scores': [],
            'start_time': None,
            'training_phases': []
        }
        
        # Current training phase
        self.current_phase = "initialization"
        
    def create_player(self, suffix: str = "") -> RLPlayer:
        """
        Create an RL player instance.
        
        Args:
            suffix: Suffix for username to avoid conflicts
            
        Returns:
            RLPlayer instance
        """
        username = f"{self.username}{suffix}"
        return RLPlayer(
            username=username,
            password=self.password,
            team=self.team,
            rl_agent=self.agent,
            battle_format=self.battle_format
        )
    
    async def train_against_random(self, num_battles: int = 1000) -> Dict:
        """
        Train agent against random opponents.
        
        Args:
            num_battles: Number of battles to play
            
        Returns:
            Training statistics
        """
        print(f"Starting training against random opponents for {num_battles} battles...")
        self.current_phase = "random_training"
        
        # Create players
        rl_player = self.create_player("_training")
        server_config = ServerConfiguration(
            websocket_url="ws://sim.smogon.com:8000/showdown/websocket",
            authentication_url="https://play.pokemonshowdown.com/action.php"
        )
        random_opponent = RandomPlayer(
            account_configuration=AccountConfiguration(f"{self.username}_random_opp", self.password),
            team=self.team,
            battle_format=self.battle_format,
            server_configuration=server_config,
            open_timeout=30.0,
            ping_timeout=30.0
        )
        
        # Training loop
        start_time = time.time()
        battles_completed = 0
        episode_rewards = []
        recent_wins = []
        
        # Early stopping parameters from config
        try:
            from .config import ConfigManager
            _cfg = ConfigManager(allow_missing_credentials=True).get_config()
            _early = bool(getattr(_cfg.training, 'early_stopping', False))
            _pat = int(getattr(_cfg.training, 'patience', 0) or 0)
            _min_impr = float(getattr(_cfg.training, 'min_win_rate_improvement', 0.0) or 0.0)
        except Exception:
            _early, _pat, _min_impr = False, 0, 0.0
        best_wr = -1.0
        last_improve_at = 0

        try:
            while battles_completed < num_battles:
                # Play a battle
                await rl_player.battle_against(random_opponent, n_battles=1)
                
                # Extract battle results
                if rl_player.battles:
                    latest_battle = list(rl_player.battles.values())[-1]
                    
                    # Record results
                    battles_completed += 1
                    self.training_stats['battles_played'] += 1
                    
                    if latest_battle.won:
                        self.training_stats['wins'] += 1
                        recent_wins.append(1)
                    else:
                        self.training_stats['losses'] += 1
                        recent_wins.append(0)
                    
                    # Calculate episode reward (simplified)
                    episode_reward = 100 if latest_battle.won else -100
                    episode_rewards.append(episode_reward)
                    self.training_stats['episode_rewards'].append(episode_reward)
                    
                    # Train agent on experience
                    if hasattr(self.agent, 'replay'):
                        loss = self.agent.replay()
                        if loss is not None:
                            self.training_stats['training_losses'].append(loss)
                    
                    # Log progress
                    if battles_completed % 100 == 0:
                        recent_win_rate = np.mean(recent_wins[-100:]) if recent_wins else 0
                        self.training_stats['win_rates'].append(recent_win_rate)
                        
                        print(f"Battles: {battles_completed}/{num_battles}, "
                              f"Win rate (last 100): {recent_win_rate:.3f}, "
                              f"Epsilon: {self.agent.epsilon:.3f}")
                        # Early stopping check
                        if _early and _pat > 0:
                            if recent_win_rate >= best_wr + _min_impr:
                                best_wr = recent_win_rate
                                last_improve_at = battles_completed
                            elif (battles_completed - last_improve_at) >= _pat:
                                print(f"🛑 Early stopping (random): no improvement ≥ {_min_impr:.3f} for {_pat} battles (best={best_wr:.3f})")
                                break
                    
                    # Checkpoint model
                    if battles_completed % self.checkpoint_frequency == 0:
                        checkpoint_path = os.path.join(
                            self.checkpoint_dir,
                            f"checkpoint_{battles_completed}_{self.current_phase}.h5"
                        )
                        self.agent.save_model(checkpoint_path)
                        # Update resume pointer
                        try:
                            latest = os.path.join(self.checkpoint_dir, "checkpoint_latest.h5")
                            self.agent.save_model(latest)
                        except Exception:
                            pass
                        print(f"Model checkpointed at battle {battles_completed}")
                
                # Small delay to prevent overwhelming the server
                await asyncio.sleep(0.1)
                
        except KeyboardInterrupt:
            print(f"\nTraining interrupted after {battles_completed} battles")
        except Exception as e:
            print(f"Training error: {e}")
        finally:
            # Clean up
            await rl_player.close()
            await random_opponent.close()
        
        training_time = time.time() - start_time
        final_win_rate = np.mean(recent_wins[-100:]) if recent_wins else 0
        
        print(f"Training completed: {battles_completed} battles in {training_time:.1f}s")
        print(f"Final win rate: {final_win_rate:.3f}")
        print(f"Total wins: {self.training_stats['wins']}, Total losses: {self.training_stats['losses']}")
        
        return {
            'battles_completed': battles_completed,
            'training_time': training_time,
            'final_win_rate': final_win_rate,
            'avg_episode_reward': np.mean(episode_rewards) if episode_rewards else 0
        }
    
    async def train_against_ladder(self, num_battles: int = 500) -> Dict:
        """
        Train agent against ladder players (stronger opponents).
        
        Args:
            num_battles: Number of battles to play
            
        Returns:
            Training statistics
        """
        print(f"Starting training against ladder opponents for {num_battles} battles...")
        self.current_phase = "ladder_training"
        
        # Create player
        rl_player = self.create_player("_ladder")
        
        # Training loop against ladder
        start_time = time.time()
        battles_completed = 0
        episode_rewards = []
        recent_wins = []
        
        try:
            while battles_completed < num_battles:
                # Challenge ladder (this will find random opponents)
                await rl_player.ladder(n_battles=1)
                
                # Process results similar to random training
                if len(rl_player.battles) > battles_completed:
                    latest_battle = list(rl_player.battles.values())[-1]
                    
                    battles_completed += 1
                    self.training_stats['battles_played'] += 1
                    
                    if latest_battle.won:
                        self.training_stats['wins'] += 1
                        recent_wins.append(1)
                    else:
                        self.training_stats['losses'] += 1
                        recent_wins.append(0)
                    
                    episode_reward = 100 if latest_battle.won else -100
                    episode_rewards.append(episode_reward)
                    self.training_stats['episode_rewards'].append(episode_reward)
                    
                    # Train agent
                    if hasattr(self.agent, 'replay'):
                        loss = self.agent.replay()
                        if loss is not None:
                            self.training_stats['training_losses'].append(loss)
                    
                    # Log progress
                    if battles_completed % 50 == 0:
                        recent_win_rate = np.mean(recent_wins[-50:]) if recent_wins else 0
                        self.training_stats['win_rates'].append(recent_win_rate)
                        
                        print(f"Ladder battles: {battles_completed}/{num_battles}, "
                              f"Win rate (last 50): {recent_win_rate:.3f}, "
                              f"Epsilon: {self.agent.epsilon:.3f}")
                        # Early stopping check
                        if _early and _pat > 0:
                            if recent_win_rate >= best_wr + _min_impr:
                                best_wr = recent_win_rate
                                last_improve_at = battles_completed
                            elif (battles_completed - last_improve_at) >= _pat:
                                print(f"🛑 Early stopping (ladder): no improvement ≥ {_min_impr:.3f} for {_pat} battles (best={best_wr:.3f})")
                                break
                    
                    # Checkpoint model
                    if battles_completed % self.checkpoint_frequency == 0:
                        checkpoint_path = os.path.join(
                            self.checkpoint_dir,
                            f"checkpoint_{battles_completed}_{self.current_phase}.h5"
                        )
                        self.agent.save_model(checkpoint_path)
                        # Update resume pointer
                        try:
                            latest = os.path.join(self.checkpoint_dir, "checkpoint_latest.h5")
                            self.agent.save_model(latest)
                        except Exception:
                            pass
                
                await asyncio.sleep(0.5)  # Longer delay for ladder battles
                
        except KeyboardInterrupt:
            print(f"\nLadder training interrupted after {battles_completed} battles")
        except Exception as e:
            print(f"Ladder training error: {e}")
        finally:
            await rl_player.close()
        
        training_time = time.time() - start_time
        final_win_rate = np.mean(recent_wins[-50:]) if recent_wins else 0
        
        print(f"Ladder training completed: {battles_completed} battles in {training_time:.1f}s")
        print(f"Final win rate: {final_win_rate:.3f}")
        
        return {
            'battles_completed': battles_completed,
            'training_time': training_time,
            'final_win_rate': final_win_rate,
            'avg_episode_reward': np.mean(episode_rewards) if episode_rewards else 0
        }
    
    async def evaluate_agent(self, num_battles: int = 100, opponent_type: str = "random") -> Dict:
        """
        Evaluate agent performance without training.
        
        Args:
            num_battles: Number of evaluation battles
            opponent_type: Type of opponent ("random", "max_power")
            
        Returns:
            Evaluation results
        """
        print(f"Evaluating agent against {opponent_type} for {num_battles} battles...")
        
        # Set agent to evaluation mode (no exploration)
        original_epsilon = self.agent.epsilon
        self.agent.set_evaluation_mode(True)
        
        # Create players
        rl_player = self.create_player("_eval")
        server_config = ServerConfiguration(
            websocket_url="ws://sim.smogon.com:8000/showdown/websocket",
            authentication_url="https://play.pokemonshowdown.com/action.php"
        )
        
        if opponent_type == "random":
            opponent = RandomPlayer(
                account_configuration=AccountConfiguration(f"{self.username}_eval_random", self.password),
                team=self.team,
                battle_format=self.battle_format,
                server_configuration=server_config,
                open_timeout=30.0,
                ping_timeout=30.0
            )
        elif opponent_type == "max_power":
            opponent = MaxBasePowerPlayer(
                account_configuration=AccountConfiguration(f"{self.username}_eval_maxpower", self.password),
                team=self.team,
                battle_format=self.battle_format,
                server_configuration=server_config,
                open_timeout=30.0,
                ping_timeout=30.0
            )
        else:
            raise ValueError(f"Unknown opponent type: {opponent_type}")
        
        # Evaluation loop
        start_time = time.time()
        battles_completed = 0
        wins = 0
        total_turns = 0
        
        try:
            while battles_completed < num_battles:
                # Online battle with an overall timeout to avoid hangs
                try:
                    await asyncio.wait_for(rl_player.battle_against(opponent, n_battles=1), timeout=40.0)
                except asyncio.TimeoutError:
                    raise RuntimeError("Online evaluation battle timed out; falling back to offline mode")
                
                if len(rl_player.battles) > battles_completed:
                    latest_battle = list(rl_player.battles.values())[-1]
                    battles_completed += 1
                    
                    if latest_battle.won:
                        wins += 1
                    
                    total_turns += latest_battle.turn
                    
                    if battles_completed % 25 == 0:
                        current_win_rate = wins / battles_completed
                        print(f"Evaluation progress: {battles_completed}/{num_battles}, "
                              f"Win rate: {current_win_rate:.3f}")
                
                await asyncio.sleep(0.1)
                
        except Exception as e:
            print(f"Evaluation error: {e}")
            # Fallback to offline simulated evaluation if network fails
            try:
                from .simulated_trainer import SimulatedTrainer
                print("Falling back to offline simulated evaluation…")
                sim = SimulatedTrainer(self.agent)
                # Use same num_battles as episodes
                win_rate = sim._run_simulated_evaluation(episodes=num_battles, max_steps=100)
                evaluation_time = time.time() - start_time
                evaluation_results = {
                    'opponent_type': 'simulated',
                    'battles_completed': num_battles,
                    'wins': int(round(win_rate * num_battles)),
                    'win_rate': float(win_rate),
                    'avg_turns_per_battle': 0,
                    'evaluation_time': evaluation_time,
                    'timestamp': datetime.now().isoformat()
                }
                self.training_stats['evaluation_scores'].append(evaluation_results)
                return evaluation_results
            except Exception as e2:
                print(f"Offline evaluation fallback failed: {e2}")
                raise
        finally:
            # Attempt to close players if they support it
            try:
                close_fn = getattr(rl_player, 'close', None)
                if callable(close_fn):
                    maybe = close_fn()
                    if asyncio.iscoroutine(maybe):
                        await maybe
            except Exception:
                pass
            try:
                close_fn2 = getattr(opponent, 'close', None)
                if callable(close_fn2):
                    maybe2 = close_fn2()
                    if asyncio.iscoroutine(maybe2):
                        await maybe2
            except Exception:
                pass
            # Restore original epsilon
            self.agent.epsilon = original_epsilon
        
        evaluation_time = time.time() - start_time
        win_rate = wins / battles_completed if battles_completed > 0 else 0
        avg_turns = total_turns / battles_completed if battles_completed > 0 else 0
        
        evaluation_results = {
            'opponent_type': opponent_type,
            'battles_completed': battles_completed,
            'wins': wins,
            'win_rate': win_rate,
            'avg_turns_per_battle': avg_turns,
            'evaluation_time': evaluation_time,
            'timestamp': datetime.now().isoformat()
        }
        
        self.training_stats['evaluation_scores'].append(evaluation_results)
        
        print(f"Evaluation completed: Win rate {win_rate:.3f} ({wins}/{battles_completed})")
        print(f"Average turns per battle: {avg_turns:.1f}")
        
        return evaluation_results
    
    async def run_full_training_pipeline(
        self,
        random_battles: int = 2000,
        ladder_battles: int = 1000,
        eval_frequency: int = 500
    ) -> Dict:
        """
        Run complete training pipeline with evaluation checkpoints.
        
        Args:
            random_battles: Number of battles against random opponents
            ladder_battles: Number of battles against ladder
            eval_frequency: Frequency of evaluation runs
            
        Returns:
            Complete training statistics
        """
        print("Starting full training pipeline...")
        self.training_stats['start_time'] = datetime.now().isoformat()
        
        try:
            # Phase 1: Train against random opponents
            print("\n=== PHASE 1: Random Opponent Training ===")
            self.training_stats['training_phases'].append({
                'phase': 'random_training',
                'start_time': datetime.now().isoformat()
            })
            
            random_results = await self.train_against_random(random_battles)
            
            # Evaluate after random training
            print("\n=== EVALUATION AFTER RANDOM TRAINING ===")
            eval_results = await self.evaluate_agent(100, "random")
            
            # Phase 2: Train against ladder
            print("\n=== PHASE 2: Ladder Training ===")
            self.training_stats['training_phases'].append({
                'phase': 'ladder_training',
                'start_time': datetime.now().isoformat()
            })
            
            ladder_results = await self.train_against_ladder(ladder_battles)
            
            # Final evaluation
            print("\n=== FINAL EVALUATION ===")
            final_eval_random = await self.evaluate_agent(100, "random")
            final_eval_maxpower = await self.evaluate_agent(100, "max_power")
            
            # Save final model
            final_model_path = os.path.join(self.checkpoint_dir, "final_model.h5")
            self.agent.save_model(final_model_path)
            
            # Save training statistics
            self.save_training_logs()
            
            print("\n=== TRAINING COMPLETE ===")
            print(f"Total battles: {self.training_stats['battles_played']}")
            print(f"Overall win rate: {self.training_stats['wins'] / self.training_stats['battles_played']:.3f}")
            print(f"Final evaluation vs random: {final_eval_random['win_rate']:.3f}")
            print(f"Final evaluation vs max power: {final_eval_maxpower['win_rate']:.3f}")
            
            return {
                'random_training': random_results,
                'ladder_training': ladder_results,
                'evaluations': {
                    'post_random': eval_results,
                    'final_random': final_eval_random,
                    'final_maxpower': final_eval_maxpower
                },
                'overall_stats': self.training_stats
            }
            
        except Exception as e:
            print(f"Training pipeline error: {e}")
            self.save_training_logs()  # Save what we have
            raise
    
    def save_training_logs(self):
        """Save training statistics to JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(self.log_dir, f"training_log_{timestamp}.json")
        
        with open(log_path, 'w') as f:
            json.dump(self.training_stats, f, indent=2)
            
        print(f"Training logs saved to {log_path}")
    
    def load_training_logs(self, log_path: str):
        """Load training statistics from JSON file."""
        with open(log_path, 'r') as f:
            self.training_stats = json.load(f)
            
        print(f"Training logs loaded from {log_path}")
    
    def get_training_summary(self) -> str:
        """Get a formatted summary of training progress."""
        if self.training_stats['battles_played'] == 0:
            return "No training data available."
        
        win_rate = self.training_stats['wins'] / self.training_stats['battles_played']
        avg_reward = np.mean(self.training_stats['episode_rewards'][-100:]) if self.training_stats['episode_rewards'] else 0
        avg_loss = np.mean(self.training_stats['training_losses'][-100:]) if self.training_stats['training_losses'] else 0
        
        summary = f"""
Training Summary:
- Total battles played: {self.training_stats['battles_played']}
- Wins: {self.training_stats['wins']}, Losses: {self.training_stats['losses']}
- Overall win rate: {win_rate:.3f}
- Recent average reward: {avg_reward:.1f}
- Recent average loss: {avg_loss:.4f}
- Current epsilon: {self.agent.epsilon:.4f}
- Training phase: {self.current_phase}
"""
        return summary