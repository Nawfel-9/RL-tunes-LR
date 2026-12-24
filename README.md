# RL-tunes-LR

Can an agent learn to set the learning rate while a neural network trains? DQN and PPO against standard schedules, in PyTorch.

**[Read the project report](https://nawfel-9.github.io/RL-tunes-LR/)** · [Lire le rapport en français](https://nawfel-9.github.io/RL-tunes-LR/fr/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/preview-dark.png">
  <img src="docs/preview-light.png" alt="A loop: the network trains for one epoch, the agent reads its progress and picks a multiplier for the learning rate">
</picture>

After every epoch, the agent reads 22 numbers about the training and multiplies the learning rate by a value between 0.5 and 1.5.

## Results on CIFAR-10

Small CNN, 20 epochs, 8 new networks for each method, accuracy on the test images.

| Method | Test accuracy |
|---|---|
| **Cosine** | **76.3% ± 0.4** |
| StepLR | 75.1% ± 0.7 |
| Constant | 74.5% ± 0.8 |
| Random multipliers | 74.4% ± 2.9 |
| Plateau | 74.3% ± 1.2 |
| PPO agent | 74.3% ± 0.7 |
| DQN agent | 10.0% (training collapses) |

**The agents do not beat a cosine schedule.** The reward barely punishes failure: a ruined training still earns 81% of the reward of a good one. The [report](https://nawfel-9.github.io/RL-tunes-LR/report/training/) explains why and what to try next.

## Quick start

You need Python 3.10 or newer, and preferably an NVIDIA card.

```bash
git clone https://github.com/Nawfel-9/RL-tunes-LR
cd RL-tunes-LR
pip install torch torchvision numpy matplotlib tqdm pytest
python -m pytest tests
python main.py --experiment rl --agent ppo --model simple_cnn --num_episodes 20 --num_epochs 20
```

CIFAR-10 is downloaded on the first run of `main.py`. To repeat the table above, see [the comparison](https://nawfel-9.github.io/RL-tunes-LR/guide/install/#the-comparison-of-this-report).

## Structure

| Path | Content |
|---|---|
| `main.py` | command line |
| `training_loops.py` | one episode: train, observe, choose, reward |
| `agents/` | DQN and PPO |
| `models/` | small CNN, ResNet-18, ResNet-50 |
| `utils/` | data, state, reward, plots |
| `experiments/compare.py` | the comparison above |
| `docs/` | source of the report and developer notes |

## Documentation

- **[Project report](https://nawfel-9.github.io/RL-tunes-LR/)**, in English and [French](https://nawfel-9.github.io/RL-tunes-LR/fr/): method, figures, measured results and limits.
- Developer notes: [formal definition](docs/MDP.md), [architecture](docs/ARCHITECTURE.md), [implementation](docs/IMPLEMENTATION.md), [quick start](docs/QUICKSTART.md).

## Author

[Naoufal El Khamkhoumi](https://github.com/Nawfel-9) · [naoufal.elkhamkhoumi@gmail.com](mailto:naoufal.elkhamkhoumi@gmail.com)
