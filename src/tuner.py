"""
Hyperparameter Tuner for Pokemon RL

Provides grid and random search over configuration space with k-fold style
repeats via seeds. Uses the simulated training loop for fast inner-loop
evaluation and reports the best configuration by chosen metric.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict
from typing import Dict, Any, List, Optional, Iterable, Tuple

import numpy as np

from .config import Config, ConfigManager
from .dqn_agent import DQNAgent, DoubleDQNAgent
from .simulated_trainer import SimulatedTrainer
from .logger import PokemonLogger


def _set_global_seed(seed: int):
    try:
        import tensorflow as tf  # type: ignore
        tf.random.set_seed(seed)
    except Exception:
        pass
    np.random.seed(seed)
    random.seed(seed)


def _deep_update(obj: Any, updates: Dict[str, Any]):
    for k, v in updates.items():
        if hasattr(obj, k) and isinstance(v, dict) and hasattr(getattr(obj, k), "__dict__"):
            _deep_update(getattr(obj, k), v)
        elif hasattr(obj, k):
            setattr(obj, k, v)


def _iter_grid(space: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    """Cartesian product over nested dict space where leaves are lists.

    Returns dicts of the same nested shape but with single chosen values.
    """
    # Flatten to paths
    paths: List[Tuple[Tuple[str, ...], List[Any]]] = []
    def walk(prefix: Tuple[str, ...], node: Any):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(prefix + (k,), v)
        else:
            # leaf expected to be list-like of options
            vals = list(node) if isinstance(node, (list, tuple)) else [node]
            paths.append((prefix, vals))
    walk((), space)

    # Build product
    from itertools import product
    keys = [p for (p, _) in paths]
    vals = [v for (_, v) in paths]
    for combo in product(*vals):
        trial: Dict[str, Any] = {}
        for path, value in zip(keys, combo):
            cur = trial
            for seg in path[:-1]:
                cur = cur.setdefault(seg, {})
            cur[path[-1]] = value
        yield trial


def _sample_random(space: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """Sample one assignment from nested parameter space.
    Leaf values may be lists; ranges can be specified as dicts: {min, max, step?, type?}.
    """
    def sample(node: Any) -> Any:
        if isinstance(node, dict):
            # Could be a subspace or a range-spec
            if any(k in node for k in ("min", "max")):
                vmin = node.get("min")
                vmax = node.get("max")
                vtype = node.get("type", "float")
                step = node.get("step")
                if vtype == "int":
                    if step:
                        count = int((vmax - vmin) / step) + 1
                        idx = rng.randrange(max(1, count))
                        return int(vmin + idx * step)
                    return rng.randint(int(vmin), int(vmax))
                # float
                if step:
                    count = int((vmax - vmin) / step) + 1
                    idx = rng.randrange(max(1, count))
                    return float(vmin + idx * step)
                return rng.uniform(float(vmin), float(vmax))
            # Otherwise nested dict
            return {k: sample(v) for k, v in node.items()}
        if isinstance(node, (list, tuple)):
            return rng.choice(list(node))
        return node

    return sample(space)


class HyperparameterTuner:
    def __init__(self, base_config: Config, logger: Optional[PokemonLogger] = None):
        self.base_config = base_config
        # Dedicated logger for tuning session; will save to separate files
        self.logger = logger or PokemonLogger(base_config)

    def _build_agent(self, config: Config) -> DQNAgent:
        agent_cls = DoubleDQNAgent if config.agent.type == "DoubleDQN" else DQNAgent
        return agent_cls(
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

    async def _run_fold(self, cfg: Config, seed: int, train_battles: int, eval_episodes: int, *, trial_idx: int, fold_idx: int) -> Dict[str, Any]:
        _set_global_seed(seed)
        agent = self._build_agent(cfg)
        trainer = SimulatedTrainer(agent)
        # Train offline simulated
        results = await trainer.train_simulated_battles(
            num_battles=int(train_battles),
            num_workers=max(1, int(cfg.performance.parallel_environments)),
            gradient_steps=int(cfg.training.gradient_steps),
            max_steps_per_battle=int(cfg.training.max_steps_per_battle),
            infer_batch_size=int(cfg.performance.parallel_infer_batch_size),
            warmup_battles=int(cfg.training.warmup_battles),
            debug=bool(cfg.development.verbose_logging),
            enable_tui=bool(getattr(cfg.tuning, 'use_tui', False)),
            tui_refresh_hz=float(getattr(cfg.development, 'tui_refresh_hz', 4.0)),
            tui_max_workers=int(getattr(cfg.development, 'tui_max_workers', 8)),
            eval_sweep_every=0,
            eval_sweep_episodes=0,
            tui_title=f"Tuning Trial {trial_idx} • Fold {fold_idx}",
        )
        # Evaluate offline (epsilon=0) using the SimulatedTrainer's evaluation helper
        eval_win = trainer._run_simulated_evaluation(episodes=int(eval_episodes), max_steps=int(cfg.training.max_steps_per_battle))
        return {
            "final_win_rate": float(results.get("final_win_rate", 0.0)),
            "avg_episode_reward": float(results.get("avg_episode_reward", 0.0)),
            "eval_win_rate": float(eval_win),
            "battles_completed": int(results.get("battles_completed", 0)),
            "training_time": float(results.get("training_time", 0.0)),
        }

    async def evaluate_assignment(self, assignment: Dict[str, Any]) -> Dict[str, Any]:
        # Prepare config clone from base
        config_manager = ConfigManager()
        config_manager.config = self._clone_config(self.base_config)
        cfg = config_manager.get_config()

        # Apply fixed params first
        fixed = getattr(cfg, 'tuning', None)
        fixed_params = None
        if fixed and hasattr(fixed, 'fixed_params'):
            fixed_params = fixed.fixed_params
        if fixed_params:
            _deep_update(cfg, fixed_params)

        # Apply assignment to cfg
        _deep_update(cfg, assignment)

        # Unpack tuning runtime settings
        tcfg = cfg.tuning
        k = max(1, int(getattr(tcfg, 'k_folds', 3)))
        train_battles = int(getattr(tcfg, 'train_battles', 200))
        eval_episodes = int(getattr(tcfg, 'eval_episodes', 30))
        seed = int(getattr(tcfg, 'seed', 42))
        # Propagate workers if provided
        try:
            num_workers = int(getattr(tcfg, 'num_workers', 0) or 0)
            if num_workers > 0:
                _deep_update(cfg, {'performance': {'parallel_environments': num_workers}})
        except Exception:
            pass

        fold_scores: List[Dict[str, Any]] = []
        for fold in range(k):
            fold_seed = seed + fold
            res = await self._run_fold(cfg, fold_seed, train_battles, eval_episodes, trial_idx=0, fold_idx=fold+1)
            fold_scores.append(res)

        # Aggregate
        agg = {
            "assignment": assignment,
            "folds": fold_scores,
            "mean_eval_win_rate": float(np.mean([f["eval_win_rate"] for f in fold_scores])),
            "mean_train_win_rate": float(np.mean([f["final_win_rate"] for f in fold_scores])),
            "mean_reward": float(np.mean([f["avg_episode_reward"] for f in fold_scores])),
            "mean_time": float(np.mean([f["training_time"] for f in fold_scores])),
        }
        return agg

    async def run(self) -> Dict[str, Any]:
        tcfg = self.base_config.tuning
        method = getattr(tcfg, 'method', 'random')
        max_trials = int(getattr(tcfg, 'max_trials', 20))
        space = tcfg.parameter_space or {}
        results_dir = getattr(tcfg, 'results_dir', self.base_config.paths.logs_dir)
        os.makedirs(results_dir, exist_ok=True)

        rng = random.Random(int(getattr(tcfg, 'seed', 42)))
        start_time = time.time()
        best: Optional[Dict[str, Any]] = None
        history: List[Dict[str, Any]] = []
        no_improve = 0

        # Decide iterator
        if method == 'grid':
            candidates = list(_iter_grid(space))
            if max_trials:
                candidates = candidates[:max_trials]
        else:
            # random
            def gen_random():
                i = 0
                while max_trials == 0 or i < max_trials:
                    yield _sample_random(space, rng)
                    i += 1
            candidates = gen_random()

        for i, assignment in enumerate(candidates, start=1):
            # Time budget check
            tb = getattr(tcfg, 'time_budget_minutes', None)
            if tb and (time.time() - start_time) > tb * 60:
                break

            trial_res = await self._evaluate_assignment_with_index(assignment, trial_idx=i)
            history.append(trial_res)

            # Log trial
            try:
                self.logger.logger.info(f"Trial {i}: eval_win={trial_res['mean_eval_win_rate']:.3f}, reward={trial_res['mean_reward']:.1f}")
                if getattr(self.logger, 'wandb_run', None):
                    self.logger.wandb_run.log({
                        'tuning/trial': i,
                        'tuning/mean_eval_win_rate': trial_res['mean_eval_win_rate'],
                        'tuning/mean_train_win_rate': trial_res['mean_train_win_rate'],
                        'tuning/mean_reward': trial_res['mean_reward'],
                        'tuning/mean_time': trial_res['mean_time'],
                    })
            except Exception:
                pass

            # Determine score
            metric = getattr(tcfg, 'score_metric', 'win_rate')
            minimize = bool(getattr(tcfg, 'minimize', False))
            if metric == 'win_rate' or metric == 'eval_win_rate':
                score = trial_res['mean_eval_win_rate']
                higher_is_better = True
            elif metric == 'reward':
                score = trial_res['mean_reward']
                higher_is_better = True
            elif metric == 'time':
                score = trial_res['mean_time']
                higher_is_better = False
            else:
                score = trial_res['mean_eval_win_rate']
                higher_is_better = True

            if minimize:
                higher_is_better = False

            improved = False
            if best is None:
                improved = True
            else:
                if higher_is_better:
                    improved = score > best['score']
                else:
                    improved = score < best['score']

            if improved:
                best = {"score": score, "result": trial_res}
                no_improve = 0
            else:
                no_improve += 1

            # Persist incremental results
            self._save_results(results_dir, history, best)

            # Early stop on stagnation
            patience = int(getattr(tcfg, 'early_stop_no_improve_trials', 0) or 0)
            if patience and no_improve >= patience:
                break

            # Stop after fixed trials for random search
            if method != 'grid' and max_trials and i >= max_trials:
                break

        final = {
            "best": best,
            "history": history,
            "total_trials": len(history),
            "elapsed_sec": time.time() - start_time,
        }
        # Save final snapshot
        self._save_results(results_dir, history, best, final=True)
        # Save best-config YAML if available
        try:
            if best and 'result' in best:
                self._save_best_config(results_dir, best['result'].get('assignment') or {})
        except Exception:
            pass
        return final

    async def _evaluate_assignment_with_index(self, assignment: Dict[str, Any], trial_idx: int) -> Dict[str, Any]:
        # Same as evaluate_assignment but passes trial index for TUI titles
        config_manager = ConfigManager()
        config_manager.config = self._clone_config(self.base_config)
        cfg = config_manager.get_config()
        fixed = getattr(cfg, 'tuning', None)
        fixed_params = None
        if fixed and hasattr(fixed, 'fixed_params'):
            fixed_params = fixed.fixed_params
        if fixed_params:
            _deep_update(cfg, fixed_params)
        _deep_update(cfg, assignment)
        tcfg = cfg.tuning
        k = max(1, int(getattr(tcfg, 'k_folds', 3)))
        train_battles = int(getattr(tcfg, 'train_battles', 200))
        eval_episodes = int(getattr(tcfg, 'eval_episodes', 30))
        seed = int(getattr(tcfg, 'seed', 42))
        try:
            num_workers = int(getattr(tcfg, 'num_workers', 0) or 0)
            if num_workers > 0:
                _deep_update(cfg, {'performance': {'parallel_environments': num_workers}})
        except Exception:
            pass
        fold_scores: List[Dict[str, Any]] = []
        for fold in range(k):
            fold_seed = seed + fold
            res = await self._run_fold(cfg, fold_seed, train_battles, eval_episodes, trial_idx=trial_idx, fold_idx=fold+1)
            fold_scores.append(res)
        agg = {
            "assignment": assignment,
            "folds": fold_scores,
            "mean_eval_win_rate": float(np.mean([f["eval_win_rate"] for f in fold_scores])),
            "mean_train_win_rate": float(np.mean([f["final_win_rate"] for f in fold_scores])),
            "mean_reward": float(np.mean([f["avg_episode_reward"] for f in fold_scores])),
            "mean_time": float(np.mean([f["training_time"] for f in fold_scores])),
        }
        return agg

    def _save_results(self, results_dir: str, history: List[Dict[str, Any]], best: Optional[Dict[str, Any]], final: bool = False):
        ts = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(results_dir, f"tuning_{'final_'+ts if final else 'progress'}")
        try:
            with open(base + "_history.json", "w") as f:
                json.dump(history, f, indent=2)
        except Exception:
            pass
        if best is not None:
            try:
                with open(base + "_best.json", "w") as f:
                    json.dump(best, f, indent=2)
            except Exception:
                pass

    def _clone_config(self, cfg: Config) -> Config:
        # Use ConfigManager + dataclass to construct a deep copy via dict
        # Convert to dicts and back through constructors for safety
        cfg_dict: Dict[str, Any] = {
            'pokemon_showdown': cfg.pokemon_showdown.__dict__,
            'agent': cfg.agent.__dict__,
            'training': cfg.training.__dict__,
            'model': cfg.model.__dict__,
            'battle_interface': cfg.battle_interface.__dict__,
            'logging': cfg.logging.__dict__,
            'paths': cfg.paths.__dict__,
            'environment': cfg.environment.__dict__,
            'performance': cfg.performance.__dict__,
            'tuning': cfg.tuning.__dict__ if hasattr(cfg, 'tuning') else {},
            'evaluation': cfg.evaluation.__dict__,
            'development': cfg.development.__dict__,
        }
        cm = ConfigManager(allow_missing_credentials=True)
        return cm._create_config_objects(cfg_dict)

    def _save_best_config(self, results_dir: str, assignment: Dict[str, Any]):
        """Save a YAML file with base config + best assignment applied."""
        import yaml  # local import to avoid hard dependency elsewhere
        cfg = self._clone_config(self.base_config)
        # apply fixed and assignment like evaluation
        fixed_params = getattr(cfg.tuning, 'fixed_params', None)
        if fixed_params:
            _deep_update(cfg, fixed_params)
        _deep_update(cfg, assignment)
        # dump
        cfg_dict = {
            'pokemon_showdown': cfg.pokemon_showdown.__dict__,
            'agent': cfg.agent.__dict__,
            'training': cfg.training.__dict__,
            'model': cfg.model.__dict__,
            'battle_interface': cfg.battle_interface.__dict__,
            'logging': cfg.logging.__dict__,
            'paths': cfg.paths.__dict__,
            'environment': cfg.environment.__dict__,
            'performance': cfg.performance.__dict__,
            'tuning': cfg.tuning.__dict__ if hasattr(cfg, 'tuning') else {},
            'evaluation': cfg.evaluation.__dict__,
            'development': cfg.development.__dict__,
        }
        out_path = os.path.join(results_dir, 'best_config.yaml')
        with open(out_path, 'w') as f:
            yaml.dump(cfg_dict, f, default_flow_style=False, indent=2)


