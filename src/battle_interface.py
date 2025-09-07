"""
Battle Interface for Pokemon Showdown

This module provides utilities for connecting to Pokemon Showdown,
managing battle sessions, and handling real-time battles with continuous learning.
"""

import asyncio
import json
import time
from typing import Dict, Optional, List, Callable
from datetime import datetime
from collections import deque

from poke_env.player import Player
from poke_env.battle import AbstractBattle
from poke_env import AccountConfiguration

from .pokemon_env import RLPlayer
from .dqn_agent import DQNAgent


class BattleInterface:
    """
    Interface for managing Pokemon Showdown battles with RL agents.
    
    Handles:
    - Real-time battle management
    - Continuous learning from battles
    - Battle statistics and logging
    - Connection management
    """
    
    def __init__(
        self,
        agent: DQNAgent,
        username: str,
        password: str,
        team: Optional[str] = None,
        battle_format: str = "gen8randombattle",
        enable_learning: bool = True,
        log_battles: bool = True
    ):
        """
        Initialize battle interface.
        
        Args:
            agent: RL agent for decision making
            username: Pokemon Showdown username
            password: Pokemon Showdown password
            team: Team string (None for random battles)
            battle_format: Battle format
            enable_learning: Whether to continue learning during battles
            log_battles: Whether to log battle details
        """
        self.agent = agent
        self.username = username
        self.password = password
        self.team = team
        self.battle_format = battle_format
        self.enable_learning = enable_learning
        self.log_battles = log_battles
        
        # Battle tracking
        self.battle_history: List[Dict] = []
        self.current_session_stats = {
            'battles_played': 0,
            'wins': 0,
            'losses': 0,
            'total_turns': 0,
            'session_start': datetime.now(),
            'learning_updates': 0
        }
        
        # Player instance
        self.player: Optional[RLPlayer] = None
        
        # Battle callbacks
        self.pre_battle_callbacks: List[Callable] = []
        self.post_battle_callbacks: List[Callable] = []
        
    def add_pre_battle_callback(self, callback: Callable):
        """Add callback to run before each battle."""
        self.pre_battle_callbacks.append(callback)
        
    def add_post_battle_callback(self, callback: Callable):
        """Add callback to run after each battle."""
        self.post_battle_callbacks.append(callback)
        
    async def connect(self) -> bool:
        """
        Connect to Pokemon Showdown.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            self.player = RLPlayer(
                username=self.username,
                password=self.password,
                team=self.team,
                rl_agent=self.agent,
                battle_format=self.battle_format
            )
            
            # Override battle finished callback for learning
            original_callback = self.player.battle_finished_callback
            
            def enhanced_battle_callback(battle: AbstractBattle):
                # Call original callback for experience storage
                original_callback(battle)
                
                # Update session stats
                self.current_session_stats['battles_played'] += 1
                self.current_session_stats['total_turns'] += battle.turn
                
                if battle.won:
                    self.current_session_stats['wins'] += 1
                else:
                    self.current_session_stats['losses'] += 1
                
                # Log battle if enabled
                if self.log_battles:
                    self._log_battle(battle)
                
                # Run post-battle callbacks
                for callback in self.post_battle_callbacks:
                    try:
                        callback(battle)
                    except Exception as e:
                        print(f"Post-battle callback error: {e}")
                
                # Continue learning if enabled
                if self.enable_learning and hasattr(self.agent, 'replay'):
                    loss = self.agent.replay()
                    if loss is not None:
                        self.current_session_stats['learning_updates'] += 1
            
            self.player.battle_finished_callback = enhanced_battle_callback
            
            print(f"Connected to Pokemon Showdown as {self.username}")
            return True
            
        except Exception as e:
            print(f"Connection failed: {e}")
            return False
    
    async def disconnect(self):
        """Disconnect from Pokemon Showdown."""
        if self.player:
            try:
                await self.player.close()
                print("Disconnected from Pokemon Showdown")
            except Exception as e:
                print(f"Disconnect error: {e}")
    
    async def challenge_user(self, opponent_username: str, num_battles: int = 1) -> Dict:
        """
        Challenge a specific user to battles.
        
        Args:
            opponent_username: Username to challenge
            num_battles: Number of battles to play
            
        Returns:
            Battle results
        """
        if not self.player:
            raise RuntimeError("Not connected to Pokemon Showdown")
        
        print(f"Challenging {opponent_username} to {num_battles} battle(s)...")
        
        battles_before = len(self.player.battles)
        start_time = time.time()
        
        # Run pre-battle callbacks
        for callback in self.pre_battle_callbacks:
            try:
                callback(opponent_username, num_battles)
            except Exception as e:
                print(f"Pre-battle callback error: {e}")
        
        try:
            # Send challenge
            await self.player.send_challenges(opponent_username, n_battles=num_battles)
            
            # Wait for battles to complete
            timeout = 600 * num_battles  # 10 minutes per battle
            start_wait = time.time()
            
            while len(self.player.battles) < battles_before + num_battles:
                if time.time() - start_wait > timeout:
                    print(f"Timeout waiting for battles with {opponent_username}")
                    break
                await asyncio.sleep(1)
            
            battle_time = time.time() - start_time
            battles_completed = len(self.player.battles) - battles_before
            
            # Calculate results
            recent_battles = list(self.player.battles.values())[-battles_completed:]
            wins = sum(1 for battle in recent_battles if battle.won)
            
            results = {
                'opponent': opponent_username,
                'battles_requested': num_battles,
                'battles_completed': battles_completed,
                'wins': wins,
                'losses': battles_completed - wins,
                'win_rate': wins / battles_completed if battles_completed > 0 else 0,
                'total_time': battle_time,
                'avg_time_per_battle': battle_time / battles_completed if battles_completed > 0 else 0
            }
            
            print(f"Challenge results: {wins}/{battles_completed} wins against {opponent_username}")
            return results
            
        except Exception as e:
            print(f"Challenge error: {e}")
            return {
                'opponent': opponent_username,
                'error': str(e),
                'battles_completed': 0
            }
    
    async def ladder_session(
        self,
        duration_minutes: int = 60,
        max_battles: Optional[int] = None
    ) -> Dict:
        """
        Run a ladder session for specified duration or number of battles.
        
        Args:
            duration_minutes: Maximum duration in minutes
            max_battles: Maximum number of battles (None for unlimited)
            
        Returns:
            Session statistics
        """
        if not self.player:
            raise RuntimeError("Not connected to Pokemon Showdown")
        
        print(f"Starting ladder session for {duration_minutes} minutes...")
        
        session_start = time.time()
        battles_at_start = len(self.player.battles)
        
        try:
            while True:
                # Check time limit
                elapsed_minutes = (time.time() - session_start) / 60
                if elapsed_minutes >= duration_minutes:
                    print(f"Time limit reached ({duration_minutes} minutes)")
                    break
                
                # Check battle limit
                current_battles = len(self.player.battles) - battles_at_start
                if max_battles and current_battles >= max_battles:
                    print(f"Battle limit reached ({max_battles} battles)")
                    break
                
                # Play ladder battle
                await self.player.ladder(n_battles=1)
                
                # Wait for battle to complete
                await asyncio.sleep(5)
                
                # Print progress
                if current_battles > 0 and current_battles % 10 == 0:
                    win_rate = self.current_session_stats['wins'] / self.current_session_stats['battles_played']
                    print(f"Ladder progress: {current_battles} battles, {win_rate:.3f} win rate")
        
        except KeyboardInterrupt:
            print("Ladder session interrupted by user")
        except Exception as e:
            print(f"Ladder session error: {e}")
        
        session_duration = time.time() - session_start
        battles_played = len(self.player.battles) - battles_at_start
        
        session_results = {
            'session_type': 'ladder',
            'duration_minutes': session_duration / 60,
            'battles_played': battles_played,
            'session_stats': self.current_session_stats.copy(),
            'timestamp': datetime.now().isoformat()
        }
        
        print(f"Ladder session completed: {battles_played} battles in {session_duration/60:.1f} minutes")
        return session_results
    
    async def accept_challenges_session(self, duration_minutes: int = 30) -> Dict:
        """
        Accept incoming challenges for specified duration.
        
        Args:
            duration_minutes: Duration to accept challenges
            
        Returns:
            Session statistics
        """
        if not self.player:
            raise RuntimeError("Not connected to Pokemon Showdown")
        
        print(f"Accepting challenges for {duration_minutes} minutes...")
        print("Send challenges to this bot and they will be auto-accepted!")
        
        session_start = time.time()
        battles_at_start = len(self.player.battles)
        
        # Enable auto-accept challenges
        original_accept = getattr(self.player, 'auto_accept_challenges', True)
        self.player.auto_accept_challenges = True
        
        try:
            while (time.time() - session_start) / 60 < duration_minutes:
                # Just wait and let the player auto-accept challenges
                await asyncio.sleep(10)
                
                # Print occasional status
                current_battles = len(self.player.battles) - battles_at_start
                if current_battles > 0 and current_battles % 5 == 0:
                    elapsed_minutes = (time.time() - session_start) / 60
                    print(f"Challenge session: {current_battles} battles in {elapsed_minutes:.1f} minutes")
        
        except KeyboardInterrupt:
            print("Challenge session interrupted by user")
        finally:
            # Restore original setting
            self.player.auto_accept_challenges = original_accept
        
        session_duration = time.time() - session_start
        battles_played = len(self.player.battles) - battles_at_start
        
        session_results = {
            'session_type': 'challenges',
            'duration_minutes': session_duration / 60,
            'battles_played': battles_played,
            'session_stats': self.current_session_stats.copy(),
            'timestamp': datetime.now().isoformat()
        }
        
        print(f"Challenge session completed: {battles_played} battles accepted")
        return session_results
    
    def _log_battle(self, battle: AbstractBattle):
        """Log battle details for analysis."""
        battle_log = {
            'battle_id': battle.battle_tag,
            'opponent': getattr(battle, 'opponent_username', 'Unknown'),
            'result': 'win' if battle.won else 'loss',
            'turns': battle.turn,
            'format': self.battle_format,
            'timestamp': datetime.now().isoformat(),
            'agent_epsilon': self.agent.epsilon,
            'team_used': bool(self.team)
        }
        
        # Add team summary if available
        if hasattr(battle, 'team') and battle.team:
            battle_log['team_pokemon'] = [
                {
                    'species': pokemon.species,
                    'final_hp': pokemon.current_hp_fraction,
                    'fainted': pokemon.fainted
                }
                for pokemon in battle.team.values()
            ]
        
        self.battle_history.append(battle_log)
        
        # Keep only recent battles to prevent memory issues
        if len(self.battle_history) > 1000:
            self.battle_history = self.battle_history[-1000:]
    
    def get_session_stats(self) -> Dict:
        """Get current session statistics."""
        stats = self.current_session_stats.copy()
        
        if stats['battles_played'] > 0:
            stats['win_rate'] = stats['wins'] / stats['battles_played']
            stats['avg_turns'] = stats['total_turns'] / stats['battles_played']
        else:
            stats['win_rate'] = 0
            stats['avg_turns'] = 0
            
        stats['session_duration_minutes'] = (datetime.now() - stats['session_start']).total_seconds() / 60
        
        return stats
    
    def reset_session_stats(self):
        """Reset session statistics."""
        self.current_session_stats = {
            'battles_played': 0,
            'wins': 0,
            'losses': 0,
            'total_turns': 0,
            'session_start': datetime.now(),
            'learning_updates': 0
        }
    
    def save_battle_logs(self, filepath: str):
        """Save battle history to JSON file."""
        with open(filepath, 'w') as f:
            json.dump({
                'battle_history': self.battle_history,
                'session_stats': self.get_session_stats(),
                'export_timestamp': datetime.now().isoformat()
            }, f, indent=2)
        
        print(f"Battle logs saved to {filepath}")
    
    def load_battle_logs(self, filepath: str):
        """Load battle history from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        self.battle_history = data.get('battle_history', [])
        print(f"Loaded {len(self.battle_history)} battle logs from {filepath}")
    
    def get_battle_stats_summary(self) -> str:
        """Get formatted battle statistics summary."""
        stats = self.get_session_stats()
        
        summary = f"""
Battle Interface Statistics:
- Battles played this session: {stats['battles_played']}
- Wins: {stats['wins']}, Losses: {stats['losses']}
- Session win rate: {stats['win_rate']:.3f}
- Average turns per battle: {stats['avg_turns']:.1f}
- Session duration: {stats['session_duration_minutes']:.1f} minutes
- Learning updates performed: {stats['learning_updates']}
- Current agent epsilon: {self.agent.epsilon:.4f}
- Total battle logs stored: {len(self.battle_history)}
"""
        return summary


class ContinuousLearningInterface(BattleInterface):
    """
    Enhanced battle interface with advanced continuous learning features.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Advanced learning parameters
        self.learning_threshold = 0.1  # Minimum loss to trigger additional learning
        self.adaptive_learning = True  # Adjust learning rate based on performance
        self.performance_window = 50  # Window for performance evaluation
        
        # Performance tracking
        self.recent_performance = deque(maxlen=self.performance_window)
        
    def _adaptive_learning_update(self, battle_result: bool):
        """Adjust learning parameters based on recent performance."""
        if not self.adaptive_learning:
            return
            
        self.recent_performance.append(1 if battle_result else 0)
        
        if len(self.recent_performance) >= self.performance_window:
            recent_win_rate = sum(self.recent_performance) / len(self.recent_performance)
            
            # Adjust epsilon based on performance
            if recent_win_rate > 0.7:  # Performing well, reduce exploration
                self.agent.epsilon = max(self.agent.epsilon * 0.99, self.agent.epsilon_min)
            elif recent_win_rate < 0.3:  # Performing poorly, increase exploration
                self.agent.epsilon = min(self.agent.epsilon * 1.01, 0.5)
    
    def _enhanced_battle_callback(self, battle: AbstractBattle):
        """Enhanced battle callback with adaptive learning."""
        # Call parent callback
        super()._log_battle(battle)
        
        # Adaptive learning adjustments
        self._adaptive_learning_update(battle.won)
        
        # Additional learning if performance is poor
        if hasattr(self.agent, 'replay') and len(self.recent_performance) >= 10:
            recent_win_rate = sum(list(self.recent_performance)[-10:]) / 10
            
            if recent_win_rate < 0.4:  # Poor recent performance
                # Extra learning iterations
                for _ in range(3):
                    loss = self.agent.replay()
                    if loss and loss > self.learning_threshold:
                        self.current_session_stats['learning_updates'] += 1