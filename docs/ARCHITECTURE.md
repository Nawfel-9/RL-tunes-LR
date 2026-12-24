# Architecture and formal definition

> [← README](../README.md)

Notes for someone who changes the code. The [report](https://nawfel-9.github.io/RL-tunes-LR/) explains the method and the results.

```mermaid
flowchart LR
    main["main.py<br/>compare.py"] --> episode["training.py<br/>run_episode"]
    episode <--> policy{"policy"}
    policy --- Schedule
    policy --- AgentPolicy
    AgentPolicy --> Observer["environment.py<br/>state and reward"]
    AgentPolicy --> agent["DQNAgent or PPOAgent"]
```

An **episode** is one complete training of a new network. A policy controls it with four methods:

| Method | When | What an agent does |
|---|---|---|
| `start` | before the first epoch | observes the first state |
| `before_epoch` | before each epoch | chooses a multiplier and applies it to the learning rate |
| `after_epoch` | after each epoch | computes the reward and the next state, and remembers the step |
| `end` | after the last epoch | learns (PPO), or updates its reference network (DQN) |

A new schedule goes in `SCHEDULES` in `policies.py`. A new agent goes in `AGENTS` in `agents/__init__.py`. It needs `act(state, explore)`, `observe(...)`, `end_episode()` and a `device`.

## State: 22 numbers

| Number | Value |
|---|---|
| 1 | epoch / maximum number of epochs |
| 2 | validation loss |
| 3, 4 | validation and training accuracy, from 0 to 1 |
| 5 | learning rate |
| 6 | decrease of the validation loss since the previous epoch |
| 7 | training loss − validation loss |
| 8 to 12 | last 5 multipliers |
| 13 to 22 | last 10 multipliers |

Each number is then brought to a mean of 0 and a spread of 1, with statistics that follow the training. They are saved with the agent, because it cannot be used without them. The last 5 multipliers are present twice. This is not useful, but the published agents were trained this way.

## Action

A multiplier `a` between 0.5 and 1.5:

```
learning rate(t+1) = max(a × learning rate(t), 1e-8)
```

There is no upper limit. Repeated high multipliers can therefore make a training fail, as the report shows.

## Reward

With `k` = 5 epochs, or fewer at the start:

```
progress(loss) = log(loss[t-k]) − log(loss[t])

reward =  0.8 × max(0, progress(validation) − 0.01)
        + 0.1 × progress(training)
        − 0.2 × max(0, |validation loss − training loss| − 0.05)
```

A validation loss that rises counts as 0, not as a loss of points. This is a weakness of the reward, see the [report](https://nawfel-9.github.io/RL-tunes-LR/report/training/). If `--accuracy-target` is given and reached, 1 is added.

## Agents

| | DQN | PPO |
|---|---|---|
| Learns | the value of a multiplier in a state | a distribution of multipliers |
| Chooses | the best of 21 multipliers | a random draw. The mean, once it is frozen |
| Explores | at random, 90% of the time at first, then down to 5% | through the width of the distribution |
| Updates | after each epoch, on 128 past steps | after every 4 episodes, 10 passes on their steps |
| Discount | 0.99 | 0.99, with advantage estimation (λ = 0.95) |

PPO draws a Gaussian number and squashes it between 0.5 and 1.5 with a sigmoid. `log_squash_slope` corrects its probability for this change.

## Data

The images stay in the memory of the graphics card (`cifar.py`): 40,000 for training, 10,000 for validation and the 10,000 official test images. The split is always the same. No agent or schedule sees the test images.
