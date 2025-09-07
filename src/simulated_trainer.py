"""
Simulated Battle Trainer

This module provides training using simulated battles that work offline,
perfect for initial training phases without internet connectivity.

Includes an optional parallelized rollout mode that runs multiple simulated
battles concurrently and centralizes learning on the main thread for safety.
"""

import time
import os
import threading
from queue import Queue
from .tui import SimpleTUI
import numpy as np
from typing import Dict, List, Optional
from .simulated_env import SimulatedBattleInterface, SimulatedBattle
from .dqn_agent import DQNAgent
from .pokemon_env import PokemonRLEnvironment


class SimulatedTrainer:
    """Trainer for simulated Pokemon battles."""
    
    def __init__(self, agent: DQNAgent):
        self.agent = agent
        self.battle_interface = SimulatedBattleInterface()
        self.env = PokemonRLEnvironment()
        
        # Training statistics
        self.training_stats = {
            'battles_played': 0,
            'wins': 0,
            'losses': 0,
            'episode_rewards': [],
            'training_losses': [],
            'win_rates': []
        }
    
    def battle_to_state(self, battle: SimulatedBattle) -> np.ndarray:
        """Convert simulated battle to state vector."""
        state = np.zeros(150, dtype=np.float32)
        
        idx = 0
        
        # Active Pokemon stats
        if battle.active_pokemon:
            active = battle.active_pokemon
            state[idx:idx+6] = [
                active.current_hp_fraction,
                active.attack / 200.0,  # Normalize
                active.defense / 200.0,
                active.sp_attack / 200.0,
                active.sp_defense / 200.0,
                active.speed / 200.0,
            ]
        idx += 6
        
        # Status (simplified - just fainted status for now)
        if battle.active_pokemon:
            state[idx] = 1.0 if not battle.active_pokemon.fainted else 0.0
        idx += 1
        
        # Team HP fractions
        for pokemon in battle.player_team[:5]:  # First 5 non-active
            if pokemon != battle.active_pokemon:
                state[idx] = pokemon.current_hp_fraction
                idx += 1
        while idx < 13:  # Pad to ensure consistent indexing
            idx += 1
        
        # Opponent active Pokemon
        if battle.opponent_active_pokemon:
            opp = battle.opponent_active_pokemon
            state[idx:idx+2] = [
                opp.current_hp_fraction,
                1.0 if not opp.fainted else 0.0
            ]
        idx += 2
        
        # Turn count (normalized)
        state[idx] = min(battle.turn / 100.0, 1.0)
        idx += 1
        
        # Type effectiveness (simplified)
        if battle.active_pokemon and battle.opponent_active_pokemon:
            # Just use a simple heuristic based on types
            effectiveness = 1.0
            if battle.active_pokemon.types and battle.opponent_active_pokemon.types:
                # Fire vs Grass = good, Water vs Fire = good, etc.
                player_types = battle.active_pokemon.types
                opp_types = battle.opponent_active_pokemon.types
                
                if "fire" in player_types and "grass" in opp_types:
                    effectiveness = 2.0
                elif "water" in player_types and "fire" in opp_types:
                    effectiveness = 2.0
                elif "grass" in player_types and "water" in opp_types:
                    effectiveness = 2.0
                elif "fire" in player_types and "water" in opp_types:
                    effectiveness = 0.5
                elif "water" in player_types and "grass" in opp_types:
                    effectiveness = 0.5
                elif "grass" in player_types and "fire" in opp_types:
                    effectiveness = 0.5
            
            state[idx] = effectiveness / 2.0  # Normalize to 0-1 range
        idx += 1
        
        return state
    
    def action_to_battle_command(self, action: int, battle: SimulatedBattle) -> tuple:
        """Convert action index to battle command."""
        # Actions 0-3: moves, Actions 4-8: switches
        if action < 4 and battle.available_moves:
            move_idx = action % len(battle.available_moves)
            return ("move", battle.available_moves[move_idx])
        elif action >= 4 and battle.available_switches:
            switch_idx = (action - 4) % len(battle.available_switches)
            target_pokemon = battle.available_switches[switch_idx]
            # Find the index of this pokemon in the team
            for i, pokemon in enumerate(battle.player_team):
                if pokemon == target_pokemon:
                    return ("switch", str(i))
        
        # Fallback to first available move
        if battle.available_moves:
            return ("move", battle.available_moves[0])
        
        return ("move", "tackle")
    
    def calculate_reward(self, battle: SimulatedBattle, previous_hp: float, 
                        previous_opp_hp: float, action_result: Dict) -> float:
        """Calculate reward for the current state."""
        reward = 0.0
        
        # Win/Loss rewards
        if battle.finished:
            if battle.won:
                reward += 100.0
            else:
                reward -= 100.0
        
        # HP-based rewards
        if battle.active_pokemon:
            current_hp = battle.active_pokemon.current_hp_fraction
            hp_change = current_hp - previous_hp
            reward += hp_change * 10.0
        
        # Opponent HP-based rewards
        if battle.opponent_active_pokemon:
            current_opp_hp = battle.opponent_active_pokemon.current_hp_fraction
            opp_hp_change = previous_opp_hp - current_opp_hp
            reward += opp_hp_change * 15.0
        
        # Penalty for long battles
        reward -= 0.1
        
        # Bonus for effective moves (if damage was dealt)
        if "damage" in action_result:
            damage = action_result.get("damage", 0)
            reward += damage / 50.0  # Small bonus for damage
        
        return reward
    
    async def train_simulated_battles(
        self,
        num_battles: int = 1000,
        num_workers: int = 1,
        gradient_steps: int = 1,
        max_steps_per_battle: int = 100,
        infer_batch_size: int = 32,
        warmup_battles: int = 5,
        debug: bool = False,
        enable_tui: bool = False,
        tui_refresh_hz: float = 4.0,
        tui_max_workers: int = 8,
        eval_sweep_every: int = 20,
        eval_sweep_episodes: int = 10,
        tui_title: str | None = None,
    ) -> Dict:
        """Train the agent using simulated battles.

        Args:
            num_battles: Total number of simulated battles to run
            num_workers: Parallel simulated environments (>=2 enables parallel mode)
            gradient_steps: Gradient updates to run after each episode
            max_steps_per_battle: Safety cap per episode
        """
        print(f"Starting simulated battle training for {num_battles} battles...")

        # Load config for checkpoints and early stopping
        try:
            from .config import ConfigManager  # local to avoid hard dep at import
            _cfg = ConfigManager(allow_missing_credentials=True).get_config()
            _ckpt_freq = int(getattr(_cfg.training, 'checkpoint_frequency', 0) or 0)
            _early_stop = bool(getattr(_cfg.training, 'early_stopping', False))
            _patience = int(getattr(_cfg.training, 'patience', 0) or 0)
            _min_impr = float(getattr(_cfg.training, 'min_win_rate_improvement', 0.0) or 0.0)
            _models_dir = str(getattr(_cfg.paths, 'models_dir', 'models') or 'models')
        except Exception:
            _ckpt_freq = 0
            _early_stop = False
            _patience = 0
            _min_impr = 0.0
            _models_dir = 'models'

        if num_workers and num_workers > 1:
            return await self._train_simulated_battles_parallel(
                num_battles=num_battles,
                num_workers=num_workers,
                gradient_steps=gradient_steps,
                max_steps_per_battle=max_steps_per_battle,
                infer_batch_size=infer_batch_size,
                warmup_battles=warmup_battles,
                debug=debug,
                enable_tui=enable_tui,
                tui_refresh_hz=tui_refresh_hz,
                tui_max_workers=tui_max_workers,
                eval_sweep_every=eval_sweep_every,
                eval_sweep_episodes=eval_sweep_episodes,
                title_override=tui_title,
            )
        
        start_time = time.time()
        battles_completed = 0
        episode_rewards = []
        recent_wins = []
        best_win_rate = -1.0
        last_improve_at = 0
        
        try:
            for battle_num in range(num_battles):
                # Start new battle
                battle = self.battle_interface.start_battle()
                episode_reward = 0.0
                
                # Store initial state
                state = self.battle_to_state(battle)
                
                turn_count = 0
                
                while not battle.finished and turn_count < max_steps_per_battle:
                    # Get valid actions (simplified)
                    valid_actions = list(range(9))  # All actions potentially valid
                    
                    # Agent chooses action
                    action = self.agent.act(state, valid_actions)
                    
                    # Store previous HP values for reward calculation
                    prev_hp = battle.active_pokemon.current_hp_fraction if battle.active_pokemon else 0
                    prev_opp_hp = battle.opponent_active_pokemon.current_hp_fraction if battle.opponent_active_pokemon else 0
                    
                    # Execute action
                    battle_command = self.action_to_battle_command(action, battle)
                    action_result = battle.step(battle_command[0], battle_command[1])
                    
                    # Get next state
                    next_state = self.battle_to_state(battle)
                    
                    # Calculate reward
                    reward = self.calculate_reward(battle, prev_hp, prev_opp_hp, action_result)
                    episode_reward += reward
                    
                    # Store experience
                    self.agent.remember(
                        state=state,
                        action=action,
                        reward=reward,
                        next_state=next_state,
                        done=battle.finished
                    )
                    
                    # Train agent
                    if len(self.agent.memory) > self.agent.batch_size:
                        loss = self.agent.replay()
                        if loss is not None:
                            self.training_stats['training_losses'].append(loss)
                    
                    # Update state
                    state = next_state
                    turn_count += 1
                    
                    # Safety check - prevent infinite battles
                    if turn_count >= 99:
                        battle.finished = True
                        battle.won = False
                        reward -= 50.0  # Penalty for too long battle
                
                # Battle finished
                battles_completed += 1
                self.training_stats['battles_played'] += 1
                episode_rewards.append(episode_reward)
                self.training_stats['episode_rewards'].append(episode_reward)
                
                if battle.won:
                    self.training_stats['wins'] += 1
                    recent_wins.append(1)
                else:
                    self.training_stats['losses'] += 1
                    recent_wins.append(0)
                
                # End battle
                self.battle_interface.end_battle()

                # Periodic checkpointing
                if _ckpt_freq and battles_completed % _ckpt_freq == 0:
                    try:
                        ckpt_name = f"checkpoint_{battles_completed}_simulated.h5"
                        ckpt_path = os.path.join(_models_dir, ckpt_name)
                        self.agent.save_model(ckpt_path)
                        latest_path = os.path.join(_models_dir, "checkpoint_latest.h5")
                        self.agent.save_model(latest_path)
                    except Exception:
                        pass
                
                # Log progress - more frequent updates
                if battles_completed % 10 == 0 or battles_completed <= 5:
                    recent_win_rate = np.mean(recent_wins[-50:]) if len(recent_wins) >= 10 else np.mean(recent_wins) if recent_wins else 0
                    self.training_stats['win_rates'].append(recent_win_rate)
                    avg_reward = np.mean(episode_rewards[-50:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards) if episode_rewards else 0
                    avg_loss = np.mean(self.training_stats['training_losses'][-100:]) if self.training_stats['training_losses'] else 0
                    
                    # Progress bar
                    progress = battles_completed / num_battles
                    bar_length = 30
                    filled_length = int(bar_length * progress)
                    bar = '█' * filled_length + '-' * (bar_length - filled_length)
                    
                    print(f"\n📊 Battle {battles_completed:4d}/{num_battles} [{bar}] {progress:.1%}")
                    print(f"   🏆 Win Rate: {recent_win_rate:.3f} ({self.training_stats['wins']}/{battles_completed} total)")
                    print(f"   🎯 Avg Reward: {avg_reward:+7.1f}  🧠 Epsilon: {self.agent.epsilon:.4f}")
                    print(f"   📈 Avg Loss: {avg_loss:.6f}   🔥 Memory: {len(self.agent.memory)}")
                    
                    # Time estimation
                    if battles_completed > 0:
                        elapsed_time = time.time() - start_time
                        time_per_battle = elapsed_time / battles_completed
                        remaining_battles = num_battles - battles_completed
                        eta = remaining_battles * time_per_battle
                        print(f"   ⏱️  Speed: {time_per_battle:.2f}s/battle   ETA: {eta/60:.1f} min")

                    # Early stopping check
                    if _early_stop and _patience > 0:
                        if recent_win_rate >= best_win_rate + _min_impr:
                            best_win_rate = recent_win_rate
                            last_improve_at = battles_completed
                        elif (battles_completed - last_improve_at) >= _patience:
                            print(f"   🛑 Early stopping: no win-rate improvement ≥ {_min_impr:.3f} for {_patience} battles (best={best_win_rate:.3f})")
                            break
                
                # Quick progress dots for every battle
                elif battles_completed % 1 == 0:
                    win_char = '🟢' if battle.won else '🔴'
                    print(win_char, end='', flush=True)
                    if battles_completed % 50 == 0:
                        print()  # New line every 50 battles
        
        except KeyboardInterrupt:
            print(f"\nSimulated training interrupted after {battles_completed} battles")
        
        training_time = time.time() - start_time
        final_win_rate = np.mean(recent_wins[-100:]) if recent_wins else 0
        
        print("\n" + "="*60)
        print("🎉 SIMULATED TRAINING COMPLETE!")
        print("="*60)
        print(f"⚔️  Battles Fought:     {battles_completed:,}")
        print(f"🏆 Total Wins:         {self.training_stats['wins']:,}")
        print(f"💔 Total Losses:       {self.training_stats['losses']:,}")
        print(f"📊 Final Win Rate:     {final_win_rate:.1%}")
        print(f"🎯 Final Avg Reward:   {np.mean(episode_rewards[-100:]) if episode_rewards else 0:+.1f}")
        print(f"🧠 Final Epsilon:      {self.agent.epsilon:.4f}")
        print(f"🔥 Experience Memory:  {len(self.agent.memory):,} samples")
        print(f"⏱️  Total Time:         {training_time:.1f}s ({training_time/60:.1f} min)")
        print(f"⚡ Speed:              {training_time/battles_completed if battles_completed > 0 else 0:.2f}s per battle")
        
        # Performance improvement
        if len(recent_wins) >= 20:
            early_win_rate = np.mean(recent_wins[:10])
            late_win_rate = np.mean(recent_wins[-10:])
            improvement = late_win_rate - early_win_rate
            print(f"📈 Improvement:        {improvement:+.1%} (from {early_win_rate:.1%} to {late_win_rate:.1%})")
        
        print("="*60)
        
        return {
            'battles_completed': battles_completed,
            'training_time': training_time,
            'final_win_rate': final_win_rate,
            'avg_episode_reward': np.mean(episode_rewards) if episode_rewards else 0,
            'total_wins': self.training_stats['wins'],
            'total_losses': self.training_stats['losses']
        }

    async def _train_simulated_battles_parallel(
        self,
        num_battles: int,
        num_workers: int,
        gradient_steps: int,
        max_steps_per_battle: int,
        infer_batch_size: int,
        warmup_battles: int,
        debug: bool,
        enable_tui: bool,
        tui_refresh_hz: float,
        tui_max_workers: int,
        eval_sweep_every: int,
        eval_sweep_episodes: int,
        title_override: str | None = None,
    ) -> Dict:
        """Parallel simulated battle training with centralized learning.

        Workers generate experience; the main thread stores experiences and updates the model.
        """
        print(f"Parallel simulated training: {num_battles} battles on {num_workers} workers")
        if debug:
            print("Bootstrapping workers and experience collection… (first results may take a few seconds)")
        # Warm up model to trigger any initial TF/Metal compilation up-front
        try:
            import numpy as _np
            warm_state = _np.zeros(150, dtype=_np.float32)
            _ = self.agent.act(warm_state, list(range(9)))
            _ = self.agent.act(warm_state, list(range(9)))
            if debug:
                print("Model warmup complete.")
        except Exception as e:
            if debug:
                print(f"Warmup skipped: {e}")

        start_time = time.time()
        battles_completed = 0
        episode_rewards: list = []
        recent_wins: list = []
        eval_win_rates: list = []
        # Early-stopping tracking (parallel)
        best_win_rate = -1.0
        last_improve_at = 0
        # set eval divergence threshold from config if available
        try:
            from .config import ConfigManager
            cfg = ConfigManager().get_config()
            self._eval_div_threshold = float(getattr(cfg.training, 'eval_divergence_threshold', 0.10))
        except Exception:
            self._eval_div_threshold = 0.10

        # Early-stopping configuration (read locally for parallel path)
        try:
            from .config import ConfigManager as _CM2
            _cfg = _CM2(allow_missing_credentials=True).get_config()
            _early_stop = bool(getattr(_cfg.training, 'early_stopping', False))
            _patience = int(getattr(_cfg.training, 'patience', 0) or 0)
            _min_impr = float(getattr(_cfg.training, 'min_win_rate_improvement', 0.0) or 0.0)
        except Exception:
            _early_stop = False
            _patience = 0
            _min_impr = 0.0

        # Use unbounded queues to avoid any chance of producer blocking early
        task_q: Queue = Queue()
        result_q: Queue = Queue()
        infer_q: Queue = Queue()

        # Shared worker stats for TUI
        worker_stats = [
            {
                'id': i,
                'episode': 0,
                'turn': 0,
                'last_action': '',
                'player_alive': 6,
                'opp_alive': 6,
                'status': 'idle',
                'result': ''
            } for i in range(num_workers)
        ]
        stats_lock = threading.Lock()

        def worker_loop(worker_id: int):
            local_debug = 0
            while True:
                job = task_q.get()
                if job is None:
                    break
                # Run a single episode
                battle = SimulatedBattle()
                state = self.battle_to_state(battle)
                experiences = []
                turns = 0
                episode_reward = 0.0
                with stats_lock:
                    ws = worker_stats[worker_id]
                    ws['episode'] += 1
                    ws['turn'] = 0
                    ws['status'] = 'run'
                    ws['result'] = ''
                while not battle.finished and turns < max_steps_per_battle:
                    valid_actions = list(range(9))
                    # Request action from main thread to avoid TF-in-GPU from worker threads
                    reply_q: Queue = Queue(maxsize=1)
                    infer_q.put({'state': state, 'valid_actions': valid_actions, 'reply_q': reply_q})
                    if debug and local_debug < 3:
                        print(f"[worker {worker_id}] enqueued inference (turn {turns})")
                    action = reply_q.get()
                    if debug and local_debug < 3:
                        print(f"[worker {worker_id}] received action {action}")
                        local_debug += 1
                    prev_hp = battle.active_pokemon.current_hp_fraction if battle.active_pokemon else 0
                    prev_opp_hp = battle.opponent_active_pokemon.current_hp_fraction if battle.opponent_active_pokemon else 0
                    cmd = self.action_to_battle_command(action, battle)
                    step_result = battle.step(cmd[0], cmd[1])
                    next_state = self.battle_to_state(battle)
                    reward = self.calculate_reward(battle, prev_hp, prev_opp_hp, step_result)
                    episode_reward += reward
                    experiences.append((state, action, reward, next_state, battle.finished))
                    state = next_state
                    turns += 1
                    # Update worker stats snapshot
                    try:
                        with stats_lock:
                            ws = worker_stats[worker_id]
                            ws['turn'] = turns
                            ws['last_action'] = f"{cmd[0]}:{cmd[1]}"
                            ws['player_alive'] = sum(1 for p in battle.player_team if not p.fainted)
                            ws['opp_alive'] = sum(1 for p in battle.opponent_team if not p.fainted)
                    except Exception:
                        pass
                    if turns >= (max_steps_per_battle - 1):
                        # End episode due to step limit but don't force a loss
                        battle.finished = True
                with stats_lock:
                    worker_stats[worker_id]['status'] = 'done'
                    worker_stats[worker_id]['result'] = 'W' if battle.won else 'L'
                result_q.put({
                    'experiences': experiences,
                    'won': bool(battle.won),
                    'episode_reward': episode_reward,
                    'turns': turns,
                })

        # Start workers
        threads = [threading.Thread(target=worker_loop, args=(i,), daemon=True) for i in range(num_workers)]
        for t in threads:
            t.start()

        # Enqueue all jobs
        for _ in range(num_battles):
            task_q.put(1)

        # Consume inference requests and results; learn on main thread
        try:
            if debug:
                print("[main] entering service loop…")
            last_progress_print = time.time()
            total_serviced = 0
            next_milestone = 10
            BATCH = max(1, int(infer_batch_size))
            first_seen = False
            warm_infer_remaining = max(0, int(infer_batch_size))
            WARMUP_BATTLES = int(warmup_battles)
            tui = SimpleTUI(refresh_sec=(1.0 / tui_refresh_hz) if tui_refresh_hz else 0.25) if enable_tui else None
            next_eval_mark = eval_sweep_every if eval_sweep_every and eval_sweep_every > 0 else None
            break_requested = False
            # Best-of-run checkpointing
            best_eval_wr = -1.0
            best_ckpt_path = None
            while battles_completed < num_battles and not break_requested:
                # Batch and service inference requests from workers
                batch = []
                valid_batch = []
                reply_list = []
                # Ensure we wait a tiny bit to collect at least 1
                try:
                    first_req = infer_q.get(timeout=0.05)
                    batch.append(first_req['state'])
                    valid_batch.append(first_req['valid_actions'])
                    reply_list.append(first_req['reply_q'])
                except Exception:
                    pass
                while len(batch) < BATCH:
                    try:
                        req = infer_q.get_nowait()
                    except Exception:
                        break
                    batch.append(req['state'])
                    valid_batch.append(req['valid_actions'])
                    reply_list.append(req['reply_q'])
                if batch:
                    if warm_infer_remaining > 0:
                        # Serve requests one-by-one during warmup to avoid batch-shape retracing stalls
                        for s, v, rq in zip(batch, valid_batch, reply_list):
                            act = self.agent.act(np.array(s), v)
                            rq.put(act)
                            total_serviced += 1
                            warm_infer_remaining -= 1
                    else:
                        actions = self.agent.act_batch(np.array(batch), valid_batch)
                        for rq, act in zip(reply_list, actions):
                            rq.put(act)
                        total_serviced += len(batch)
                    if not first_seen and debug:
                        print(f"[main] serviced first batch of {len(batch)} inferences")
                        first_seen = True
                    if total_serviced >= next_milestone and debug:
                        print(f"Serviced {total_serviced} inferences…")
                        next_milestone += 25

                # Then process any available episode results
                processed_results = 0
                while processed_results < 16:
                    try:
                        res = result_q.get_nowait()
                    except Exception:
                        break
                    processed_results += 1
                    # Store experiences from this episode
                    for (s, a, r, ns, done) in res['experiences']:
                        self.agent.remember(s, a, r, ns, done)
                    # Train (after warmup)
                    effective_grad_steps = gradient_steps if battles_completed >= WARMUP_BATTLES else 0
                    if len(self.agent.memory) > self.agent.batch_size and effective_grad_steps > 0:
                        for _ in range(effective_grad_steps):
                            loss = self.agent.replay()
                            if loss is not None:
                                self.training_stats['training_losses'].append(loss)
                    # Update stats for this completed episode
                    battles_completed += 1
                    self.training_stats['battles_played'] += 1
                    episode_rewards.append(res['episode_reward'])
                    self.training_stats['episode_rewards'].append(res['episode_reward'])
                    if res['won']:
                        self.training_stats['wins'] += 1
                        recent_wins.append(1)
                    else:
                        self.training_stats['losses'] += 1
                        recent_wins.append(0)

                    # Optional evaluation sweeps (offline, simulated, epsilon=0)
                    if next_eval_mark and battles_completed >= next_eval_mark:
                        ew = self._run_simulated_evaluation(
                            episodes=eval_sweep_episodes,
                            max_steps=max_steps_per_battle
                        )
                        eval_win_rates.append(ew)
                        # push into training stats so TUI can plot
                        # reuse 'win_rates' for eval marker? keep separate list
                        # We'll store in training_stats under 'eval_win_rates'
                        if 'eval_win_rates' not in self.training_stats:
                            self.training_stats['eval_win_rates'] = []
                        self.training_stats['eval_win_rates'].append(ew)
                        # schedule next
                        next_eval_mark += eval_sweep_every
                        # Best-of-run checkpoint on improved eval
                        if ew > best_eval_wr:
                            best_eval_wr = ew
                            try:
                                import os as _os
                                ckpt_dir = self.checkpoint_dir if hasattr(self, 'checkpoint_dir') else 'models'
                                _os.makedirs(ckpt_dir, exist_ok=True)
                                best_ckpt_path = _os.path.join(ckpt_dir, 'best_of_run.weights.h5')
                                self.agent.save_model(best_ckpt_path)
                                print(f"💾 Saved best-of-run checkpoint: eval_win_rate={ew:.3f} -> {best_ckpt_path}")
                            except Exception as _e:
                                print(f"Best-of-run checkpoint failed: {_e}")

                # Progress output throttled
                now = time.time()
                if (battles_completed > 0 and ((battles_completed % 10 == 0) or (now - last_progress_print > 3) or battles_completed in (1, 2, 5, 10))):
                    last_progress_print = now
                    recent_win_rate = np.mean(recent_wins[-100:]) if recent_wins else 0
                    self.training_stats['win_rates'].append(recent_win_rate)
                    elapsed = now - start_time
                    spb = (elapsed / battles_completed) if battles_completed > 0 else 0.0
                    eta = (num_battles - battles_completed) * spb if battles_completed > 0 else 0.0
                    if debug:
                        print(f"Parallel ▶ {battles_completed:4d}/{num_battles} | Win {recent_win_rate:.3f} | "
                              f"ε {self.agent.epsilon:.4f} | {spb:.2f}s/b | ETA {eta/60:.1f}m")
                    # Always emit a minimal progress line if TUI is off and not in debug,
                    # so the terminal shows liveness feedback during tuning.
                    if not debug and not tui:
                        print(f"Progress {battles_completed}/{num_battles} | Win {recent_win_rate:.3f} | "
                              f"ε {self.agent.epsilon:.3f} | {spb:.2f}s/b | ETA {eta/60:.1f}m", flush=True)
                    if tui:
                        # Snapshot worker stats
                        with stats_lock:
                            wsnap = [dict(w) for w in worker_stats]
                        # Prepare series (last 60)
                        last_n = 60
                        rewards_series = self.training_stats['episode_rewards'][-last_n:]
                        losses_series = self.training_stats['training_losses'][-last_n:]
                        win_series = self.training_stats['win_rates'][-last_n:]
                        eval_series_full = (self.training_stats.get('eval_win_rates', []) or [])
                        eval_series = eval_series_full[-last_n:]
                        # Overfit heuristic
                        risk = self._compute_overfit_risk(win_series, losses_series)
                        # Quantiles (last 100)
                        q_rewards, q_losses = self._compute_quantiles()
                        # Divergence alert (train vs eval)
                        div = None
                        try:
                            import numpy as _np
                            if eval_series_full:
                                # use last 20 samples when possible
                                w = min(20, len(win_series))
                                e = min(20, len(eval_series_full))
                                train_avg = float(_np.mean(win_series[-w:])) if w else 0.0
                                eval_avg = float(_np.mean(eval_series_full[-e:])) if e else 0.0
                                diff = max(0.0, train_avg - eval_avg)
                                threshold = float(getattr(self, '_eval_div_threshold', 0.10)) if hasattr(self, '_eval_div_threshold') else 0.10
                                alert = diff > threshold
                                div = {
                                    'train_avg': train_avg,
                                    'eval_avg': eval_avg,
                                    'diff': diff,
                                    'threshold': threshold,
                                    'alert': alert,
                                }
                        except Exception:
                            pass
                        tui.update(
                            title=title_override or "Simulated Battles (Parallel)",
                            battles_done=battles_completed,
                            battles_total=num_battles,
                            win_rate=recent_win_rate,
                            epsilon=self.agent.epsilon,
                            spb=spb,
                            eta_sec=eta,
                            params={
                                'Workers': num_workers,
                                'Infer batch': BATCH,
                                'Grad steps': gradient_steps,
                                'Warmup eps': WARMUP_BATTLES,
                                'Max steps/ep': max_steps_per_battle,
                            },
                            workers=wsnap,
                            max_workers_display=tui_max_workers,
                            series={
                                'rewards': rewards_series,
                                'losses': losses_series,
                                'win_rates': win_series,
                                'eval_win_rates': eval_series,
                            },
                            stats={
                                'memory': len(self.agent.memory),
                                'steps': self.agent.training_step,
                                'risk': risk,
                                'quantiles': {
                                    'reward': q_rewards,
                                    'loss': q_losses,
                                },
                                'divergence': div,
                            }
                        )

                    # Early stopping (parallel loop)
                    if _early_stop and _patience > 0:
                        if recent_win_rate >= best_win_rate + _min_impr:
                            best_win_rate = recent_win_rate
                            last_improve_at = battles_completed
                        elif (battles_completed - last_improve_at) >= _patience:
                            print(f"🛑 Early stopping: no win-rate improvement ≥ {_min_impr:.3f} for {_patience} battles (best={best_win_rate:.3f})")
                            break_requested = True
                            continue
                elif debug and (now - last_progress_print > 3):
                    # Warmup progress before first completed episode
                    last_progress_print = now
                    print(f"Parallel (warmup) ▶ {battles_completed:4d}/{num_battles} | serviced {total_serviced} inferences…")

        finally:
            # Stop workers
            for _ in threads:
                task_q.put(None)
            for t in threads:
                t.join(timeout=2)

        training_time = time.time() - start_time
        final_win_rate = np.mean(recent_wins[-100:]) if recent_wins else 0
        print("\n== Parallel Simulated Training Complete ==")
        print(f"Battles: {battles_completed}, Time: {training_time:.1f}s, WinRate: {final_win_rate:.3f}")

        return {
            'battles_completed': battles_completed,
            'training_time': training_time,
            'final_win_rate': final_win_rate,
            'avg_episode_reward': np.mean(episode_rewards) if episode_rewards else 0,
            'total_wins': self.training_stats['wins'],
            'total_losses': self.training_stats['losses']
        }

    def _run_simulated_evaluation(self, episodes: int, max_steps: int) -> float:
        """Run offline evaluation in the simulated environment (epsilon=0). Returns win rate.

        Prints periodic progress updates so long runs provide liveness feedback.
        """
        original_eps = getattr(self.agent, 'epsilon', 0.0)
        if hasattr(self.agent, 'set_evaluation_mode'):
            self.agent.set_evaluation_mode(True)
        else:
            self.agent.epsilon = 0.0
        wins = 0
        total = max(1, episodes)
        every = max(1, total // 10)
        for i in range(total):
            battle = SimulatedBattle()
            state = self.battle_to_state(battle)
            steps = 0
            while not battle.finished and steps < max_steps:
                action = self.agent.act(state, list(range(9)))
                cmd = self.action_to_battle_command(action, battle)
                battle.step(cmd[0], cmd[1])
                state = self.battle_to_state(battle)
                steps += 1
            wins += 1 if battle.won else 0
            # Periodic progress output
            if ((i + 1) % every == 0) or (i + 1 in (1, 2, 5, 10)):
                wr = wins / float(i + 1)
                print(f"Offline eval progress: {i + 1}/{total}  win_rate={wr:.3f}", flush=True)
        # Restore
        if hasattr(self.agent, 'set_evaluation_mode'):
            self.agent.set_evaluation_mode(False)
            self.agent.epsilon = max(self.agent.epsilon, self.agent.epsilon_min)
        else:
            self.agent.epsilon = original_eps
        final_wr = wins / float(total)
        print(f"Offline eval complete: win_rate={final_wr:.3f} ({wins}/{total})")
        return final_wr

    def _compute_overfit_risk(self, win_series: list, loss_series: list) -> str:
        """Heuristic overfit indicator based on recent vs previous windows."""
        import numpy as _np
        if len(win_series) < 10 or len(loss_series) < 10:
            return 'N/A'
        w = 10
        w2 = min(2*w, len(win_series))
        recent_wins = _np.mean(win_series[-w:])
        prev_wins = _np.mean(win_series[-w2:-w]) if len(win_series) >= w2 else recent_wins
        recent_loss = _np.mean(loss_series[-w:])
        prev_loss = _np.mean(loss_series[-w2:-w]) if len(loss_series) >= w2 else recent_loss
        loss_improved = (prev_loss - recent_loss) / max(1e-9, abs(prev_loss)) > 0.05
        win_dropped = (recent_wins - prev_wins) < -0.01
        if loss_improved and win_dropped:
            return 'HIGH'
        if loss_improved and (recent_wins - prev_wins) < 0.005:
            return 'MEDIUM'
        return 'LOW'

    def _compute_quantiles(self):
        import numpy as _np
        rewards = self.training_stats.get('episode_rewards', [])
        losses = self.training_stats.get('training_losses', [])
        rq = {'p25': None, 'p50': None, 'p75': None}
        lq = {'p25': None, 'p50': None, 'p75': None}
        if rewards:
            arr = _np.array(rewards[-100:])
            rq = {'p25': float(_np.percentile(arr, 25)), 'p50': float(_np.percentile(arr, 50)), 'p75': float(_np.percentile(arr, 75))}
        if losses:
            arr = _np.array(losses[-100:])
            lq = {'p25': float(_np.percentile(arr, 25)), 'p50': float(_np.percentile(arr, 50)), 'p75': float(_np.percentile(arr, 75))}
        return rq, lq
