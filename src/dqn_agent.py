"""
Deep Q-Network Agent for Pokemon Battles

This module implements a DQN agent using TensorFlow/Keras for Pokemon battle
reinforcement learning with experience replay and target networks.
"""

import numpy as np
import random
from collections import deque
from typing import List, Tuple, Optional
import tensorflow as tf
import threading
from tensorflow import keras
from tensorflow.keras import layers, optimizers, losses
import json
import os


class DQNAgent:
    """
    Deep Q-Network agent with experience replay and target network.
    
    Implements DQN algorithm for Pokemon battle decision making with:
    - Experience replay buffer
    - Target network for stability
    - Epsilon-greedy exploration
    - Huber loss for training
    """
    
    def __init__(
        self,
        state_size: int = 150,
        action_size: int = 9,
        learning_rate: float = 0.001,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        memory_size: int = 10000,
        batch_size: int = 32,
        target_update_freq: int = 1000,
        model_path: str = "models/dqn_pokemon.h5",
        hidden_layers: Optional[List[int]] = None,
        dropout_rates: Optional[List[float]] = None,
        activation: str = 'relu',
        output_activation: str = 'linear',
        optimizer_clipnorm: float = 1.0
    ):
        """
        Initialize DQN agent with hyperparameters.
        
        Args:
            state_size: Dimension of state space
            action_size: Number of possible actions
            learning_rate: Learning rate for neural network
            gamma: Discount factor for future rewards
            epsilon: Initial exploration rate
            epsilon_min: Minimum exploration rate
            epsilon_decay: Rate of exploration decay
            memory_size: Size of experience replay buffer
            batch_size: Batch size for training
            target_update_freq: Frequency of target network updates
            model_path: Path to save/load model
        """
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.memory_size = memory_size
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.model_path = model_path
        # Model architecture config (optional)
        self.hidden_layers = hidden_layers
        self.dropout_rates = dropout_rates
        self.activation = activation
        self.output_activation = output_activation
        self.clipnorm = optimizer_clipnorm
        
        # Experience replay buffer
        self.memory = deque(maxlen=memory_size)
        
        # Training step counter for target network updates
        self.training_step = 0
        
        # Build neural networks
        self.q_network = self._build_model()
        self.target_network = self._build_model()
        
        # Initialize target network with same weights
        self.update_target_network()
        
        # Training metrics
        self.losses = []
        self.rewards_per_episode = []
        
        # Thread-safety for concurrent inference
        self._predict_lock = threading.Lock()
        
    def store_experience(self, state, action, reward, next_state, done):
        """Alias for remember() to support callers expecting this API."""
        self.remember(state, action, reward, next_state, done)

    def _build_model(self) -> keras.Model:
        """
        Build deep neural network for Q-value estimation.
        
        Returns:
            Compiled Keras model
        """
        # Determine architecture
        layer_sizes = self.hidden_layers if self.hidden_layers else [256, 256, 128, 64]
        dropouts = self.dropout_rates if self.dropout_rates else [0.3, 0.3, 0.2, 0.0]
        # Normalize lengths
        if len(dropouts) < len(layer_sizes):
            dropouts = list(dropouts) + [0.0] * (len(layer_sizes) - len(dropouts))
        elif len(dropouts) > len(layer_sizes):
            dropouts = dropouts[:len(layer_sizes)]

        model_layers: List[layers.Layer] = []
        # First layer with input shape
        if layer_sizes:
            model_layers.append(layers.Dense(layer_sizes[0], activation=self.activation, input_shape=(self.state_size,)))
            if dropouts[0] and dropouts[0] > 0:
                model_layers.append(layers.Dropout(dropouts[0]))
            # Subsequent hidden layers
            for units, dr in zip(layer_sizes[1:], dropouts[1:]):
                model_layers.append(layers.Dense(units, activation=self.activation))
                if dr and dr > 0:
                    model_layers.append(layers.Dropout(dr))
        # Output layer (ensure float32 dtype when mixed precision is enabled)
        out_kwargs = {}
        try:
            from tensorflow.keras import mixed_precision as _mp  # type: ignore
            pol = _mp.global_policy()
            compute_dtype = getattr(pol, 'compute_dtype', None)
            if compute_dtype and str(compute_dtype) in ("float16", "mixed_float16"):
                out_kwargs["dtype"] = "float32"
        except Exception:
            pass
        model_layers.append(layers.Dense(self.action_size, activation=self.output_activation, **out_kwargs))

        model = keras.Sequential(model_layers)
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate, clipnorm=self.clipnorm),
            loss=losses.Huber(),
            metrics=['mae']
        )
        
        return model
    
    def remember(self, state: np.ndarray, action: int, reward: float, 
                 next_state: np.ndarray, done: bool):
        """
        Store experience in replay buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is finished
        """
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state: np.ndarray, valid_actions: Optional[List[int]] = None) -> int:
        """
        Choose action using epsilon-greedy policy.
        
        Args:
            state: Current state representation
            valid_actions: List of valid action indices
            
        Returns:
            Selected action index
        """
        # Ensure state is properly shaped
        if len(state.shape) == 1:
            state = np.expand_dims(state, axis=0)
            
        # Epsilon-greedy exploration
        if np.random.random() <= self.epsilon:
            # Random exploration
            if valid_actions:
                return random.choice(valid_actions)
            else:
                return random.randint(0, self.action_size - 1)
        
        # Exploitation: use neural network to predict Q-values
        with self._predict_lock:
            q_values = self.q_network.predict(state, verbose=0)[0]
        
        # Mask invalid actions if valid_actions is provided
        if valid_actions:
            # Set invalid actions to very low values
            masked_q_values = np.full(self.action_size, -np.inf)
            for valid_action in valid_actions:
                if valid_action < self.action_size:
                    masked_q_values[valid_action] = q_values[valid_action]
            return np.argmax(masked_q_values)
        else:
            return np.argmax(q_values)

    def act_batch(self, states: np.ndarray, valid_actions_batch: Optional[List[Optional[List[int]]]] = None) -> List[int]:
        """
        Batched action selection with epsilon-greedy and optional valid action masks.
        
        Args:
            states: Array of shape (N, state_size)
            valid_actions_batch: List of valid action lists per sample (or None)
        Returns:
            List of selected action indices (length N)
        """
        if states.ndim == 1:
            states = np.expand_dims(states, axis=0)
        with self._predict_lock:
            q_values_batch = self.q_network.predict(states, verbose=0)
        actions: List[int] = []
        N = q_values_batch.shape[0]
        for i in range(N):
            # Epsilon-greedy per sample
            if np.random.random() <= self.epsilon:
                if valid_actions_batch and valid_actions_batch[i]:
                    actions.append(random.choice(valid_actions_batch[i]))
                else:
                    actions.append(random.randint(0, self.action_size - 1))
                continue
            q_values = q_values_batch[i]
            if valid_actions_batch and valid_actions_batch[i]:
                mask = np.full(self.action_size, -np.inf)
                for a in valid_actions_batch[i]:
                    if a < self.action_size:
                        mask[a] = q_values[a]
                actions.append(int(np.argmax(mask)))
            else:
                actions.append(int(np.argmax(q_values)))
        return actions
    
    def replay(self) -> Optional[float]:
        """
        Train the agent on a batch of experiences from memory.
        
        Returns:
            Training loss if training occurred, None otherwise
        """
        if len(self.memory) < self.batch_size:
            return None
            
        # Sample random batch from memory
        batch = random.sample(self.memory, self.batch_size)
        
        # Prepare training data
        states = np.array([experience[0] for experience in batch])
        actions = np.array([experience[1] for experience in batch])
        rewards = np.array([experience[2] for experience in batch])
        next_states = np.array([experience[3] for experience in batch])
        dones = np.array([experience[4] for experience in batch])
        
        # Current Q-values
        current_q_values = self.q_network.predict(states, verbose=0)
        
        # Next Q-values from target network
        next_q_values = self.target_network.predict(next_states, verbose=0)
        
        # Calculate target Q-values
        target_q_values = current_q_values.copy()
        
        for i in range(self.batch_size):
            if dones[i]:
                target_q_values[i][actions[i]] = rewards[i]
            else:
                target_q_values[i][actions[i]] = rewards[i] + self.gamma * np.max(next_q_values[i])
        
        # Train the network
        history = self.q_network.fit(
            states, target_q_values,
            batch_size=self.batch_size,
            epochs=1,
            verbose=0
        )
        
        loss = history.history['loss'][0]
        self.losses.append(loss)
        
        # Decay exploration rate
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            
        # Update target network periodically
        self.training_step += 1
        if self.training_step % self.target_update_freq == 0:
            self.update_target_network()
            
        return loss
    
    def update_target_network(self):
        """Copy weights from main network to target network."""
        self.target_network.set_weights(self.q_network.get_weights())
    
    def save_model(self, filepath: Optional[str] = None):
        """
        Save the trained model and agent parameters.
        
        Args:
            filepath: Path to save model (uses default if None)
        """
        if filepath is None:
            filepath = self.model_path
            
        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model weights - ensure proper extension
        if not filepath.endswith('.weights.h5'):
            if filepath.endswith('.h5'):
                filepath = filepath.replace('.h5', '.weights.h5')
            else:
                filepath = filepath + '.weights.h5'
        
        self.q_network.save_weights(filepath)
        
        # Save agent parameters
        params = {
            'state_size': self.state_size,
            'action_size': self.action_size,
            'learning_rate': self.learning_rate,
            'gamma': self.gamma,
            'epsilon': self.epsilon,
            'epsilon_min': self.epsilon_min,
            'epsilon_decay': self.epsilon_decay,
            'training_step': self.training_step,
            'losses': self.losses[-1000:],  # Keep last 1000 losses
        }
        
        params_path = filepath.replace('.h5', '_params.json')
        with open(params_path, 'w') as f:
            json.dump(params, f, indent=2)
            
        print(f"Model saved to {filepath}")
        print(f"Parameters saved to {params_path}")
    
    def load_model(self, filepath: Optional[str] = None):
        """
        Load a trained model and agent parameters.
        
        Args:
            filepath: Path to load model from (uses default if None)
        """
        if filepath is None:
            filepath = self.model_path
            
        # Handle both .h5 and .weights.h5 extensions for loading
        if filepath.endswith('.h5') and not filepath.endswith('.weights.h5'):
            weights_filepath = filepath.replace('.h5', '.weights.h5')
            if os.path.exists(weights_filepath):
                filepath = weights_filepath
        
        if not os.path.exists(filepath):
            print(f"Model file {filepath} not found. Using randomly initialized model.")
            return
            
        try:
            # Load model weights
            self.q_network.load_weights(filepath)
            self.update_target_network()
            
            # Load agent parameters
            params_path = filepath.replace('.h5', '_params.json')
            if os.path.exists(params_path):
                with open(params_path, 'r') as f:
                    params = json.load(f)
                    
                self.epsilon = params.get('epsilon', self.epsilon)
                self.training_step = params.get('training_step', 0)
                self.losses = params.get('losses', [])
                
            print(f"Model loaded from {filepath}")
            print(f"Current epsilon: {self.epsilon:.4f}")
            print(f"Training steps: {self.training_step}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Using randomly initialized model instead.")
    
    def get_stats(self) -> dict:
        """
        Get current agent statistics.
        
        Returns:
            Dictionary containing agent stats
        """
        return {
            'epsilon': self.epsilon,
            'memory_size': len(self.memory),
            'training_step': self.training_step,
            'avg_loss': np.mean(self.losses[-100:]) if self.losses else 0,
            'total_experiences': len(self.memory),
        }
    
    def set_evaluation_mode(self, eval_mode: bool = True):
        """
        Set agent to evaluation mode (no exploration).
        
        Args:
            eval_mode: If True, disables exploration
        """
        if eval_mode:
            self.epsilon = 0.0
        else:
            # Reset to minimum exploration for continued training
            self.epsilon = max(self.epsilon, self.epsilon_min)


class DoubleDQNAgent(DQNAgent):
    """
    Double DQN variant that reduces overestimation bias.
    
    Uses main network for action selection and target network for Q-value estimation.
    """
    
    def replay(self) -> Optional[float]:
        """
        Train using Double DQN algorithm.
        
        Returns:
            Training loss if training occurred, None otherwise
        """
        if len(self.memory) < self.batch_size:
            return None
            
        # Sample random batch from memory
        batch = random.sample(self.memory, self.batch_size)
        
        # Prepare training data
        states = np.array([experience[0] for experience in batch])
        actions = np.array([experience[1] for experience in batch])
        rewards = np.array([experience[2] for experience in batch])
        next_states = np.array([experience[3] for experience in batch])
        dones = np.array([experience[4] for experience in batch])
        
        # Current Q-values
        current_q_values = self.q_network.predict(states, verbose=0)
        
        # Double DQN: use main network to select actions
        next_q_values_main = self.q_network.predict(next_states, verbose=0)
        next_actions = np.argmax(next_q_values_main, axis=1)
        
        # Use target network to evaluate the selected actions
        next_q_values_target = self.target_network.predict(next_states, verbose=0)
        
        # Calculate target Q-values
        target_q_values = current_q_values.copy()
        
        for i in range(self.batch_size):
            if dones[i]:
                target_q_values[i][actions[i]] = rewards[i]
            else:
                # Double DQN target calculation
                target_q_values[i][actions[i]] = rewards[i] + self.gamma * next_q_values_target[i][next_actions[i]]
        
        # Train the network
        history = self.q_network.fit(
            states, target_q_values,
            batch_size=self.batch_size,
            epochs=1,
            verbose=0
        )
        
        loss = history.history['loss'][0]
        self.losses.append(loss)
        
        # Decay exploration rate
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            
        # Update target network periodically
        self.training_step += 1
        if self.training_step % self.target_update_freq == 0:
            self.update_target_network()
            
        return loss
