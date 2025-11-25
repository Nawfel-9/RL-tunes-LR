# RL-tunes-LR: An Adaptive Learning Rate Scheduler

This project uses a simple reinforcement learning agent to dynamically adjust the learning rate of a PyTorch CNN during training on the CIFAR-10 dataset. The goal is to explore whether an RL agent can discover a learning rate schedule that outperforms standard, predefined schedulers.

## File Structure

*   `main.py`: Main script to run experiments.
*   `cnn_model.py`: Defines the CNN architecture.
*   `rl_agent.py`: Defines the RL agent, Q-network, and replay buffer.
*   `training_loops.py`: Contains the training and evaluation loops.
*   `utils.py`: For data loading and other helpers.
*   `README.md`: Project documentation.

## How to Run

1.  **Install dependencies:**
    ```bash
    pip install torch torchvision numpy
    ```
2.  **Run an experiment:**
    ```bash
    python main.py --experiment rl
    ```
    *   Available experiments: `rl`, `steplr`, `cosine`, `plateau`.
