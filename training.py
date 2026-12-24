"""One training run of an image classifier, under the control of a policy."""
import torch
from torch import nn, optim

from networks import NETWORKS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
START_RATE = 1e-3


def run_epoch(model, batches, criterion, optimizer=None):
    """Mean loss and accuracy (%). Trains the model if an optimizer is given."""
    model.train(optimizer is not None)
    # Added up on the card: reading them after every batch would slow it down.
    loss_sum = torch.zeros((), device=DEVICE)
    correct = torch.zeros((), dtype=torch.long, device=DEVICE)
    total = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in batches:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if optimizer:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach()
            correct += (outputs.argmax(1) == labels).sum()
            total += len(labels)
    return loss_sum.item() / len(batches), 100 * correct.item() / total


def run_episode(policy, loaders, num_epochs, network="simple_cnn", num_classes=10, patience=10, accuracy_target=None):
    """
    Trains a new network, and returns the history of the run and its accuracy on the test images.

    The run ends after `patience` epochs without progress, or when the validation accuracy
    reaches `accuracy_target`. Leave the target empty to compare final accuracies.
    """
    train_batches, val_batches, test_batches = loaders
    model = NETWORKS[network](num_classes).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=START_RATE, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_loss, val_acc = run_epoch(model, val_batches, criterion)
    policy.start(optimizer, num_epochs, best_loss, val_acc)
    history = {name: [] for name in ("train_loss", "val_loss", "train_acc", "val_acc", "reward", "learning_rate")}
    without_progress = 0
    for epoch in range(1, num_epochs + 1):
        policy.before_epoch()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(model, train_batches, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_batches, criterion)

        without_progress = 0 if val_loss < best_loss else without_progress + 1
        best_loss = min(best_loss, val_loss)
        reached = accuracy_target is not None and val_acc >= accuracy_target
        done = reached or without_progress >= patience or epoch == num_epochs
        reward = policy.after_epoch(train_loss, train_acc, val_loss, val_acc, done, bonus=float(reached))

        row = (train_loss, val_loss, train_acc, val_acc, reward, learning_rate)
        for values, value in zip(history.values(), row):
            values.append(value)
        if done:
            break
    policy.end()
    history["test_acc"] = run_epoch(model, test_batches, criterion)[1]
    return history
