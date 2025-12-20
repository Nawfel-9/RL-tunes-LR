"""
Quick validation script to test basic functionality of RL-tunes-LR v2.0
Run this before starting full experiments to ensure everything works.
"""

import torch
import sys


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    try:
        from utils import (
            get_cifar_loaders,
            ActionHistory,
            RunningNormalizer,
            calculate_reward_v2,
            build_state_vector
        )
        from agents import RLAgent, PPOAgent
        from models import SimpleCNN, build_model
        from training_loops import run_rl_experiment, run_baseline_experiment
        print("  ✓ All imports successful")
        return True
    except Exception as e:
        print(f"  ✗ Import failed: {e}")
        return False


def test_action_history():
    """Test ActionHistory class."""
    print("\nTesting ActionHistory...")
    try:
        from utils import ActionHistory
        
        hist = ActionHistory(max_len=10)
        hist.push(1.0)
        hist.push(1.2)
        hist.push(0.8)
        
        features_5 = hist.get_features(5)
        features_10 = hist.get_features(10)
        
        assert len(features_5) == 5, f"Expected 5 features, got {len(features_5)}"
        assert len(features_10) == 10, f"Expected 10 features, got {len(features_10)}"
        assert features_5[-1] == 0.8, f"Last action should be 0.8, got {features_5[-1]}"
        
        print(f"  ✓ ActionHistory works (features: {features_5})")
        return True
    except Exception as e:
        print(f"  ✗ ActionHistory failed: {e}")
        return False


def test_normalizer():
    """Test RunningNormalizer class."""
    print("\nTesting RunningNormalizer...")
    try:
        from utils import RunningNormalizer
        import numpy as np
        
        normalizer = RunningNormalizer(feature_dim=3)
        
        # Add some data
        normalizer.update([1.0, 2.0, 3.0])
        normalizer.update([2.0, 3.0, 4.0])
        normalizer.update([3.0, 4.0, 5.0])
        
        # Normalize
        normalized = normalizer.normalize([2.0, 3.0, 4.0])
        
        assert len(normalized) == 3, f"Expected 3 features, got {len(normalized)}"
        assert normalizer.count == 3, f"Expected count=3, got {normalizer.count}"
        
        print(f"  ✓ RunningNormalizer works (mean: {normalizer.mean}, normalized: {normalized})")
        return True
    except Exception as e:
        print(f"  ✗ RunningNormalizer failed: {e}")
        return False


def test_reward_v2():
    """Test new reward function."""
    print("\nTesting calculate_reward_v2...")
    try:
        from utils import calculate_reward_v2
        
        val_losses = [2.0, 1.8, 1.6, 1.5, 1.4, 1.3]
        train_losses = [1.5, 1.3, 1.2, 1.1, 1.0, 0.95]
        
        reward = calculate_reward_v2(
            val_loss_history=val_losses,
            train_loss_history=train_losses,
            lookback=5
        )
        
        assert isinstance(reward, float), f"Reward should be float, got {type(reward)}"
        assert -5.0 < reward < 5.0, f"Reward {reward} outside expected range"
        
        print(f"  ✓ calculate_reward_v2 works (reward: {reward:.4f})")
        return True
    except Exception as e:
        print(f"  ✗ calculate_reward_v2 failed: {e}")
        return False


def test_state_building():
    """Test state vector construction."""
    print("\nTesting build_state_vector...")
    try:
        from utils import build_state_vector, ActionHistory
        
        hist_5 = ActionHistory(5)
        hist_10 = ActionHistory(10)
        for _ in range(5):
            hist_5.push(1.0)
            hist_10.push(1.0)
        
        state = build_state_vector(
            epoch=10,
            val_loss=1.5,
            val_acc=70.0,
            train_acc=75.0,
            current_lr=0.001,
            val_loss_delta=-0.1,
            train_val_gap=0.05,
            action_history_5=hist_5.get_features(5),
            action_history_10=hist_10.get_features(10),
            normalize=False
        )
        
        assert len(state) == 22, f"Expected 22D state, got {len(state)}D"
        
        print(f"  ✓ build_state_vector works (dim: {len(state)})")
        return True
    except Exception as e:
        print(f"  ✗ build_state_vector failed: {e}")
        return False


def test_ppo_agent():
    """Test PPO agent initialization and forward pass."""
    print("\nTesting PPOAgent...")
    try:
        from agents import PPOAgent
        
        agent = PPOAgent(
            state_dim=22,
            action_dim=1,
            device=torch.device('cpu')
        )
        
        # Test action selection
        state = torch.randn(1, 22)
        action, log_prob, value = agent.act(state)
        
        assert action.shape == (1, 1), f"Expected action shape (1, 1), got {action.shape}"
        assert 0.5 <= action.item() <= 1.5, f"Action {action.item()} outside range [0.5, 1.5]"
        
        print(f"  ✓ PPOAgent works (action: {action.item():.3f}, value: {value.item():.3f})")
        return True
    except Exception as e:
        print(f"  ✗ PPOAgent failed: {e}")
        return False


def test_dqn_agent():
    """Test DQN agent initialization and forward pass."""
    print("\nTesting RLAgent (DQN)...")
    try:
        from agents import RLAgent
        
        agent = RLAgent(
            state_dim=22,
            action_dim=1,
            device=torch.device('cpu'),
            continuous=True
        )
        
        # Test action selection
        state = torch.randn(1, 22)
        action = agent.act(state)
        
        assert action.shape == (1, 1), f"Expected action shape (1, 1), got {action.shape}"
        assert 0.5 <= action.item() <= 1.5, f"Action {action.item()} outside range [0.5, 1.5]"
        
        print(f"  ✓ RLAgent (DQN) works (action: {action.item():.3f})")
        return True
    except Exception as e:
        print(f"  ✗ RLAgent (DQN) failed: {e}")
        return False


def test_cnn_model():
    """Test CNN model forward pass."""
    print("\nTesting SimpleCNN...")
    try:
        from models import SimpleCNN
        
        model = SimpleCNN(num_classes=10)
        x = torch.randn(4, 3, 32, 32)
        y = model(x)
        
        assert y.shape == (4, 10), f"Expected output shape (4, 10), got {y.shape}"
        
        print(f"  ✓ SimpleCNN works (output shape: {y.shape})")
        return True
    except Exception as e:
        print(f"  ✗ SimpleCNN failed: {e}")
        return False


def main():
    """Run all tests."""
    print("="*80)
    print("RL-tunes-LR v2.0 - Validation Tests")
    print("="*80)
    
    tests = [
        test_imports,
        test_action_history,
        test_normalizer,
        test_reward_v2,
        test_state_building,
        test_ppo_agent,
        test_dqn_agent,
        test_cnn_model
    ]
    
    results = []
    for test in tests:
        results.append(test())
    
    print("\n" + "="*80)
    print(f"Results: {sum(results)}/{len(results)} tests passed")
    print("="*80)
    
    if all(results):
        print("\n✓ All tests passed! Ready to run experiments.")
        print("\nQuick start:")
        print("  python main.py --experiment rl --agent ppo --num_episodes 2 --num_epochs 5")
        return 0
    else:
        print("\n✗ Some tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
