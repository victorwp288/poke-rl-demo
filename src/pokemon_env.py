"""
Pokemon Environment Wrapper for Reinforcement Learning

This module provides a custom environment wrapper around poke-env
that formats battle states and actions for RL training.
"""

import asyncio
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from poke_env.battle import AbstractBattle
from poke_env.player import Player
from poke_env import AccountConfiguration, ServerConfiguration


class PokemonRLEnvironment:
    """
    Custom Pokemon environment for reinforcement learning.
    
    Converts poke-env battles into a format suitable for RL algorithms,
    handling state representation, action encoding, and reward calculation.
    """
    
    def __init__(self, team: Optional[str] = None, battle_format: str = "gen8randombattle"):
        self.team = team
        self.battle_format = battle_format
        self.current_battle: Optional[AbstractBattle] = None
        
        # State space dimensions
        self.STATE_SIZE = 150  # Will be adjusted based on actual state representation
        
        # Action space: 4 moves + 5 switches (max team size is 6)
        self.ACTION_SIZE = 9
        
        # Battle history for experience replay
        self.battle_history: List[Dict] = []
        
    def embed_battle(self, battle: AbstractBattle) -> np.ndarray:
        """
        Convert battle state to numerical representation for neural network input.
        
        Args:
            battle: Current battle state
            
        Returns:
            numpy array representing the battle state
        """
        state_vector = []
        
        # Active Pokemon stats (normalized)
        if battle.active_pokemon:
            active = battle.active_pokemon
            state_vector.extend([
                active.current_hp_fraction,
                active.stats["atk"] / 300.0,  # Normalize stats
                active.stats["def"] / 300.0,
                active.stats["spa"] / 300.0,
                active.stats["spd"] / 300.0,
                active.stats["spe"] / 300.0,
            ])
            
            # Status conditions (one-hot encoded)
            status_conditions = [0.0] * 7  # None, PAR, SLP, FRZ, BRN, PSN, TOX
            if active.status:
                status_idx = {"par": 1, "slp": 2, "frz": 3, "brn": 4, "psn": 5, "tox": 6}.get(
                    active.status.name.lower(), 0
                )
                status_conditions[status_idx] = 1.0
            state_vector.extend(status_conditions)
            
            # Type effectiveness against opponent (if known)
            if battle.opponent_active_pokemon:
                opp_types = battle.opponent_active_pokemon.types
                type_effectiveness = self._calculate_type_effectiveness(active.types, opp_types)
                state_vector.append(type_effectiveness)
            else:
                state_vector.append(1.0)  # Neutral if unknown
                
        else:
            state_vector.extend([0.0] * 14)  # Fill with zeros if no active Pokemon
            
        # Team information (simplified)
        team_info = []
        for pokemon in battle.team.values():
            if pokemon != battle.active_pokemon:
                team_info.extend([
                    pokemon.current_hp_fraction if pokemon else 0.0,
                    1.0 if pokemon and not pokemon.fainted else 0.0,
                ])
        
        # Pad or truncate to ensure consistent length
        while len(team_info) < 10:  # Max 5 non-active Pokemon * 2 features
            team_info.append(0.0)
        state_vector.extend(team_info[:10])
        
        # Opponent Pokemon information (limited)
        if battle.opponent_active_pokemon:
            opp_active = battle.opponent_active_pokemon
            state_vector.extend([
                opp_active.current_hp_fraction,
                1.0,  # Assume not fainted since it's active
            ])
        else:
            state_vector.extend([0.0, 0.0])
            
        # Battle conditions and weather
        weather_conditions = [0.0] * 8  # Various weather types
        if battle.weather:
            weather_idx = {
                "raindance": 0, "sunnyday": 1, "sandstorm": 2, "hail": 3,
                "primordialsea": 4, "desolateland": 5, "deltastream": 6
            }.get(battle.weather, 7)
            weather_conditions[weather_idx] = 1.0
        state_vector.extend(weather_conditions)
        
        # Turn count (normalized)
        state_vector.append(min(battle.turn / 100.0, 1.0))
        
        # Pad or truncate to ensure consistent state size
        while len(state_vector) < self.STATE_SIZE:
            state_vector.append(0.0)
            
        return np.array(state_vector[:self.STATE_SIZE], dtype=np.float32)
    
    def _calculate_type_effectiveness(self, attacker_types: List, defender_types: List) -> float:
        """Calculate average type effectiveness multiplier."""
        if not attacker_types or not defender_types:
            return 1.0
            
        # Simplified type effectiveness calculation
        # In a full implementation, you'd use the complete type chart
        effectiveness_chart = {
            ("fire", "grass"): 2.0, ("fire", "water"): 0.5, ("fire", "fire"): 0.5,
            ("water", "fire"): 2.0, ("water", "grass"): 0.5, ("water", "water"): 0.5,
            ("grass", "water"): 2.0, ("grass", "fire"): 0.5, ("grass", "grass"): 0.5,
            # Add more type matchups as needed...
        }
        
        total_effectiveness = 0.0
        combinations = 0
        
        for att_type in attacker_types:
            for def_type in defender_types:
                eff = effectiveness_chart.get((att_type.name.lower(), def_type.name.lower()), 1.0)
                total_effectiveness += eff
                combinations += 1
                
        return total_effectiveness / combinations if combinations > 0 else 1.0
    
    def action_to_move(self, action: int, battle: AbstractBattle) -> str:
        """
        Convert action index to actual move command.
        
        Args:
            action: Integer action index (0-8)
            battle: Current battle state
            
        Returns:
            Move command string for poke-env
        """
        available_orders = []
        
        # Add available moves (up to 4)
        for move in battle.available_moves:
            available_orders.append(move)
            
        # Add available switches (up to 5)
        for pokemon in battle.available_switches:
            available_orders.append(pokemon)
            
        # If action is valid, return the corresponding order
        if 0 <= action < len(available_orders):
            return available_orders[action]
        else:
            # Default to first available action if invalid
            return available_orders[0] if available_orders else battle.available_moves[0]
    
    def calculate_reward(self, battle: AbstractBattle, previous_battle_state: Dict) -> float:
        """
        Calculate reward based on battle state changes.
        
        Args:
            battle: Current battle state
            previous_battle_state: Previous battle state for comparison
            
        Returns:
            Reward value
        """
        reward = 0.0
        
        # Win/Loss rewards
        if battle.finished:
            if battle.won:
                reward += 100.0  # Large positive reward for winning
            else:
                reward -= 100.0  # Large negative reward for losing
                
        # HP-based rewards
        current_hp_fraction = battle.active_pokemon.current_hp_fraction if battle.active_pokemon else 0.0
        previous_hp_fraction = previous_battle_state.get("active_hp_fraction", current_hp_fraction)
        hp_change = current_hp_fraction - previous_hp_fraction
        reward += hp_change * 10.0  # Reward for maintaining HP
        
        # Opponent HP change (if observable)
        if battle.opponent_active_pokemon:
            opp_current_hp = battle.opponent_active_pokemon.current_hp_fraction
            opp_previous_hp = previous_battle_state.get("opponent_hp_fraction", opp_current_hp)
            opp_hp_change = opp_previous_hp - opp_current_hp  # Positive when opponent loses HP
            reward += opp_hp_change * 15.0  # Higher reward for damaging opponent
            
        # Faint penalties/rewards
        if battle.active_pokemon and battle.active_pokemon.fainted:
            reward -= 25.0  # Penalty for Pokemon fainting
            
        # Small negative reward for each turn to encourage faster battles
        reward -= 0.1
        
        return reward
    
    def get_battle_state_dict(self, battle: AbstractBattle) -> Dict:
        """Extract key battle information for reward calculation."""
        return {
            "active_hp_fraction": battle.active_pokemon.current_hp_fraction if battle.active_pokemon else 0.0,
            "opponent_hp_fraction": battle.opponent_active_pokemon.current_hp_fraction if battle.opponent_active_pokemon else 0.0,
            "turn": battle.turn,
            "finished": battle.finished,
            "won": battle.won if battle.finished else None,
        }
    
    def reset(self):
        """Reset environment for new episode."""
        self.current_battle = None
        self.battle_history.clear()
        
    def get_valid_actions(self, battle: AbstractBattle) -> List[int]:
        """Get list of valid action indices for current battle state."""
        valid_actions = []
        action_idx = 0
        
        # Add moves
        for _ in battle.available_moves:
            valid_actions.append(action_idx)
            action_idx += 1
            
        # Add switches
        for _ in battle.available_switches:
            valid_actions.append(action_idx)
            action_idx += 1
            
        return valid_actions


class RLPlayer(Player):
    """
    RL-enabled player that uses the environment wrapper and neural network.
    """
    
    def __init__(self, username: str, password: str, team: str, rl_agent=None, battle_format: str = "gen8randombattle"):
        account_config = AccountConfiguration(username, password)
        server_config = ServerConfiguration(
            websocket_url="ws://sim.smogon.com:8000/showdown/websocket",
            authentication_url="https://play.pokemonshowdown.com/action.php"
        )
        super().__init__(
            account_configuration=account_config, 
            team=team, 
            battle_format=battle_format,
            server_configuration=server_config,
            open_timeout=30.0,
            ping_timeout=30.0
        )
        self.rl_agent = rl_agent
        self.env = PokemonRLEnvironment(team=team, battle_format=battle_format)
        # Per-battle caches for step-wise experience
        self.previous_states: Dict[str, Dict] = {}
        self.last_state_embed: Dict[str, np.ndarray] = {}
        self.last_actions: Dict[str, int] = {}
        
    async def choose_move(self, battle: AbstractBattle) -> str:
        """
        Choose move using the RL agent or random selection during training.
        """
        # Get current state
        state = self.env.embed_battle(battle)

        # If we have a pending previous transition, finalize it now using the
        # current battle state to compute reward and next_state
        if self.rl_agent and battle.battle_tag in self.last_state_embed and battle.battle_tag in self.last_actions:
            try:
                prev_state = self.last_state_embed[battle.battle_tag]
                prev_action = self.last_actions[battle.battle_tag]
                prev_battle_info = self.previous_states.get(battle.battle_tag, {})
                reward = self.env.calculate_reward(battle, prev_battle_info)
                # Store experience for previous step
                if hasattr(self.rl_agent, 'store_experience'):
                    self.rl_agent.store_experience(prev_state, prev_action, reward, state, battle.finished)
                else:
                    self.rl_agent.remember(prev_state, prev_action, reward, state, battle.finished)
            except Exception as e:
                print(f"Experience storage error: {e}")
        
        # Get valid actions
        valid_actions = self.env.get_valid_actions(battle)
        
        if self.rl_agent and hasattr(self.rl_agent, 'act'):
            # Use RL agent to select action
            action = self.rl_agent.act(state, valid_actions)
        else:
            # Random action for initial training or fallback
            action = np.random.choice(valid_actions) if valid_actions else 0
            
        # Convert action to move
        try:
            move = self.env.action_to_move(action, battle)
            
            # Store current state/action for next transition reward calc
            self.previous_states[battle.battle_tag] = self.env.get_battle_state_dict(battle)
            self.last_state_embed[battle.battle_tag] = state
            self.last_actions[battle.battle_tag] = action
            
            return move
        except Exception as e:
            print(f"Error choosing move: {e}")
            # Fallback to random valid move
            if battle.available_moves:
                return self.choose_random_move(battle)
            elif battle.available_switches:
                return f"/switch {battle.available_switches[0].species}"
            else:
                return "/forfeit"
                
    def battle_finished_callback(self, battle: AbstractBattle):
        """Called when a battle finishes - useful for experience storage."""
        # Finalize last transition if pending
        if battle.battle_tag in self.previous_states:
            try:
                final_state = self.env.embed_battle(battle)
                previous_state_dict = self.previous_states[battle.battle_tag]
                reward = self.env.calculate_reward(battle, previous_state_dict)

                # Use last stored state/action if available; otherwise store terminal self-transition
                if battle.battle_tag in self.last_state_embed and battle.battle_tag in self.last_actions:
                    prev_state = self.last_state_embed[battle.battle_tag]
                    prev_action = self.last_actions[battle.battle_tag]
                    if hasattr(self.rl_agent, 'store_experience'):
                        self.rl_agent.store_experience(prev_state, prev_action, reward, final_state, True)
                    else:
                        self.rl_agent.remember(prev_state, prev_action, reward, final_state, True)
                else:
                    if hasattr(self.rl_agent, 'store_experience'):
                        self.rl_agent.store_experience(final_state, 0, reward, final_state, True)
                    else:
                        self.rl_agent.remember(final_state, 0, reward, final_state, True)
            except Exception as e:
                print(f"Final experience storage error: {e}")
            finally:
                # Clean up caches
                self.previous_states.pop(battle.battle_tag, None)
                self.last_state_embed.pop(battle.battle_tag, None)
                self.last_actions.pop(battle.battle_tag, None)
