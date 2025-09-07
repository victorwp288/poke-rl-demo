"""
Simulated Pokemon Battle Environment

This module provides an offline simulated Pokemon battle environment
for training without requiring internet connectivity.
"""

import numpy as np
import random
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SimulatedPokemon:
    """Represents a Pokemon in the simulated environment."""
    species: str
    level: int
    hp: int
    max_hp: int
    attack: int
    defense: int
    sp_attack: int
    sp_defense: int
    speed: int
    types: List[str]
    moves: List[str]
    status: Optional[str] = None
    fainted: bool = False
    
    @property
    def current_hp_fraction(self) -> float:
        return self.hp / self.max_hp if self.max_hp > 0 else 0.0


@dataclass
class SimulatedMove:
    """Represents a Pokemon move in the simulated environment."""
    name: str
    type: str
    power: int
    accuracy: float
    pp: int
    max_pp: int
    category: str  # "physical", "special", "status"


class SimulatedBattle:
    """Simulates a Pokemon battle environment for training."""
    
    def __init__(self):
        self.turn = 0
        self.finished = False
        self.won = None
        self.player_active = 0
        self.opponent_active = 0
        self.weather = None
        self.terrain = None
        
        # Type effectiveness chart (simplified)
        self.type_chart = {
            ("fire", "grass"): 2.0, ("fire", "water"): 0.5, ("fire", "fire"): 0.5,
            ("water", "fire"): 2.0, ("water", "grass"): 0.5, ("water", "water"): 0.5,
            ("grass", "water"): 2.0, ("grass", "fire"): 0.5, ("grass", "grass"): 0.5,
            ("electric", "water"): 2.0, ("electric", "flying"): 2.0, ("electric", "ground"): 0.0,
            ("ground", "electric"): 2.0, ("ground", "flying"): 0.0, ("ground", "grass"): 0.5,
            ("flying", "electric"): 0.5, ("flying", "grass"): 2.0, ("flying", "ground"): 2.0,
            ("psychic", "fighting"): 2.0, ("fighting", "psychic"): 0.5,
            ("normal", "ghost"): 0.0, ("ghost", "normal"): 0.0,
        }
        
        # Available moves - initialize before generating teams!
        self.moves_database = {
            "tackle": SimulatedMove("tackle", "normal", 40, 1.0, 35, 35, "physical"),
            "water_gun": SimulatedMove("water_gun", "water", 40, 1.0, 25, 25, "special"),
            "ember": SimulatedMove("ember", "fire", 40, 1.0, 25, 25, "special"),
            "vine_whip": SimulatedMove("vine_whip", "grass", 45, 1.0, 25, 25, "physical"),
            "thunderbolt": SimulatedMove("thunderbolt", "electric", 90, 1.0, 15, 15, "special"),
            "earthquake": SimulatedMove("earthquake", "ground", 100, 1.0, 10, 10, "physical"),
            "air_slash": SimulatedMove("air_slash", "flying", 75, 0.95, 15, 15, "special"),
            "psychic": SimulatedMove("psychic", "psychic", 90, 1.0, 10, 10, "special"),
        }
        
        # Generate teams after initializing moves database
        self.player_team = self._generate_random_team()
        self.opponent_team = self._generate_random_team()
    
    def _generate_random_team(self) -> List[SimulatedPokemon]:
        """Generate a random team of 6 Pokemon."""
        species_pool = ["Charizard", "Blastoise", "Venusaur", "Pikachu", "Gengar", "Machamp"]
        type_pool = [
            ["fire", "flying"], ["water"], ["grass", "poison"], 
            ["electric"], ["ghost", "poison"], ["fighting"]
        ]
        
        team = []
        for i in range(6):
            species = species_pool[i]
            types = type_pool[i]
            
            # Random stats (level 50)
            hp = random.randint(120, 180)
            attack = random.randint(80, 150)
            defense = random.randint(70, 130)
            sp_attack = random.randint(80, 150)
            sp_defense = random.randint(70, 130)
            speed = random.randint(60, 120)
            
            # Random moves
            available_moves = list(self.moves_database.keys())
            moves = random.sample(available_moves, min(4, len(available_moves)))
            
            pokemon = SimulatedPokemon(
                species=species,
                level=50,
                hp=hp,
                max_hp=hp,
                attack=attack,
                defense=defense,
                sp_attack=sp_attack,
                sp_defense=sp_defense,
                speed=speed,
                types=types,
                moves=moves
            )
            team.append(pokemon)
        
        return team
    
    @property
    def active_pokemon(self) -> Optional[SimulatedPokemon]:
        """Get the player's active Pokemon."""
        if 0 <= self.player_active < len(self.player_team):
            return self.player_team[self.player_active]
        return None
    
    @property
    def opponent_active_pokemon(self) -> Optional[SimulatedPokemon]:
        """Get the opponent's active Pokemon."""
        if 0 <= self.opponent_active < len(self.opponent_team):
            return self.opponent_team[self.opponent_active]
        return None
    
    @property
    def team(self) -> Dict[str, SimulatedPokemon]:
        """Get player team as dictionary for compatibility."""
        return {f"p1: {i}": pokemon for i, pokemon in enumerate(self.player_team)}
    
    @property
    def available_moves(self) -> List[str]:
        """Get available moves for the active Pokemon."""
        if self.active_pokemon:
            return self.active_pokemon.moves
        return []
    
    @property
    def available_switches(self) -> List[SimulatedPokemon]:
        """Get available Pokemon to switch to."""
        return [p for i, p in enumerate(self.player_team) 
                if i != self.player_active and not p.fainted]
    
    def get_type_effectiveness(self, move_type: str, target_types: List[str]) -> float:
        """Calculate type effectiveness multiplier."""
        effectiveness = 1.0
        for target_type in target_types:
            modifier = self.type_chart.get((move_type.lower(), target_type.lower()), 1.0)
            effectiveness *= modifier
        return effectiveness
    
    def calculate_damage(self, attacker: SimulatedPokemon, defender: SimulatedPokemon, 
                        move: SimulatedMove) -> int:
        """Calculate damage from a move."""
        if move.power == 0:
            return 0
        
        # Basic damage formula (simplified)
        if move.category == "physical":
            attack_stat = attacker.attack
            defense_stat = defender.defense
        elif move.category == "special":
            attack_stat = attacker.sp_attack
            defense_stat = defender.sp_defense
        else:
            return 0  # Status moves
        
        # Type effectiveness
        effectiveness = self.get_type_effectiveness(move.type, defender.types)
        
        # STAB (Same Type Attack Bonus)
        stab = 1.5 if move.type in attacker.types else 1.0
        
        # Random factor
        random_factor = random.uniform(0.85, 1.0)
        
        # Damage calculation
        level = attacker.level
        damage = ((2 * level / 5 + 2) * move.power * attack_stat / defense_stat / 50 + 2) * stab * effectiveness * random_factor
        
        return max(1, int(damage))
    
    def execute_move(self, move_name: str, is_player: bool = True) -> Dict:
        """Execute a move and return the result."""
        if move_name not in self.moves_database:
            return {"success": False, "message": "Invalid move"}
        
        move = self.moves_database[move_name]
        
        if is_player:
            attacker = self.active_pokemon
            defender = self.opponent_active_pokemon
        else:
            attacker = self.opponent_active_pokemon
            defender = self.active_pokemon
        
        if not attacker or not defender:
            return {"success": False, "message": "No active Pokemon"}
        
        # Check accuracy
        if random.random() > move.accuracy:
            return {
                "success": True,
                "message": f"{attacker.species} used {move.name} but it missed!",
                "damage": 0
            }
        
        damage = self.calculate_damage(attacker, defender, move)
        defender.hp = max(0, defender.hp - damage)
        
        if defender.hp == 0:
            defender.fainted = True
        
        return {
            "success": True,
            "message": f"{attacker.species} used {move.name}!",
            "damage": damage,
            "defender_hp": defender.hp,
            "defender_fainted": defender.fainted
        }
    
    def execute_switch(self, target_index: int, is_player: bool = True) -> Dict:
        """Execute a Pokemon switch."""
        if is_player:
            team = self.player_team
            if 0 <= target_index < len(team) and not team[target_index].fainted:
                self.player_active = target_index
                return {
                    "success": True,
                    "message": f"Go, {team[target_index].species}!"
                }
        else:
            team = self.opponent_team
            if 0 <= target_index < len(team) and not team[target_index].fainted:
                self.opponent_active = target_index
                return {
                    "success": True,
                    "message": f"Opponent sent out {team[target_index].species}!"
                }
        
        return {"success": False, "message": "Invalid switch"}
    
    def get_opponent_action(self) -> Tuple[str, str]:
        """Get a random action for the opponent."""
        # Simple AI: 80% chance to attack, 20% chance to switch if available
        if random.random() < 0.8 or not self.opponent_active_pokemon:
            # Attack with a random move
            if self.opponent_active_pokemon and self.opponent_active_pokemon.moves:
                move = random.choice(self.opponent_active_pokemon.moves)
                return ("move", move)
        
        # Try to switch
        available_switches = [i for i, p in enumerate(self.opponent_team) 
                            if i != self.opponent_active and not p.fainted]
        if available_switches:
            switch_target = random.choice(available_switches)
            return ("switch", str(switch_target))
        
        # Fallback to attack
        if self.opponent_active_pokemon and self.opponent_active_pokemon.moves:
            move = random.choice(self.opponent_active_pokemon.moves)
            return ("move", move)
        
        return ("move", "tackle")  # Ultimate fallback
    
    def check_battle_end(self):
        """Check if the battle has ended."""
        player_alive = any(not p.fainted for p in self.player_team)
        opponent_alive = any(not p.fainted for p in self.opponent_team)
        
        if not player_alive:
            self.finished = True
            self.won = False
        elif not opponent_alive:
            self.finished = True
            self.won = True
    
    def step(self, action: str, action_param: str = None) -> Dict:
        """Execute one turn of the battle."""
        if self.finished:
            return {"message": "Battle already finished"}
        
        self.turn += 1
        
        # Handle forced switches if active Pokemon fainted
        if self.active_pokemon and self.active_pokemon.fainted:
            available_switches = [i for i, p in enumerate(self.player_team) if not p.fainted]
            if available_switches:
                self.player_active = available_switches[0]  # Auto-switch to first available
            else:
                self.check_battle_end()
                return {"message": "All player Pokemon fainted!"}
        
        if self.opponent_active_pokemon and self.opponent_active_pokemon.fainted:
            available_switches = [i for i, p in enumerate(self.opponent_team) if not p.fainted]
            if available_switches:
                self.opponent_active = available_switches[0]
            else:
                self.check_battle_end()
                return {"message": "All opponent Pokemon fainted!"}
        
        result = {"turn": self.turn, "messages": []}
        
        # Player action
        if action == "move":
            move_result = self.execute_move(action_param, is_player=True)
            result["messages"].append(move_result["message"])
        elif action == "switch":
            switch_result = self.execute_switch(int(action_param), is_player=True)
            result["messages"].append(switch_result["message"])
        
        # Check if opponent fainted
        if self.opponent_active_pokemon and self.opponent_active_pokemon.fainted:
            available_switches = [i for i, p in enumerate(self.opponent_team) if not p.fainted]
            if available_switches:
                self.opponent_active = available_switches[0]
                result["messages"].append(f"Opponent sent out {self.opponent_team[self.opponent_active].species}!")
        
        # Opponent action (if not fainted)
        if not self.finished:
            opp_action, opp_param = self.get_opponent_action()
            if opp_action == "move":
                opp_result = self.execute_move(opp_param, is_player=False)
                result["messages"].append(opp_result["message"])
            elif opp_action == "switch":
                opp_result = self.execute_switch(int(opp_param), is_player=False)
                result["messages"].append(opp_result["message"])
        
        # Check if player Pokemon fainted
        if self.active_pokemon and self.active_pokemon.fainted:
            result["messages"].append(f"{self.active_pokemon.species} fainted!")
        
        self.check_battle_end()
        
        result["finished"] = self.finished
        result["won"] = self.won
        
        return result


class SimulatedBattleInterface:
    """Interface for running simulated battles for training."""
    
    def __init__(self):
        self.current_battle = None
        self.battles_played = 0
        self.wins = 0
    
    def start_battle(self) -> SimulatedBattle:
        """Start a new simulated battle."""
        self.current_battle = SimulatedBattle()
        return self.current_battle
    
    def end_battle(self):
        """End the current battle and update stats."""
        if self.current_battle:
            self.battles_played += 1
            if self.current_battle.won:
                self.wins += 1
            self.current_battle = None
    
    def get_stats(self) -> Dict:
        """Get battle statistics."""
        win_rate = self.wins / self.battles_played if self.battles_played > 0 else 0
        return {
            "battles_played": self.battles_played,
            "wins": self.wins,
            "losses": self.battles_played - self.wins,
            "win_rate": win_rate
        }