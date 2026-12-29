import copy
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets

EPOCHS = 100
BATCH_SIZE = 32  # bigger batches than original work for faster convergence
SEED = 123
# Limit the number of compute threads. Copying the model in a background thread
# starts a second team of them. With the default of one per core, both teams
# together exceed the CPU, which slows down training for the rest of the run.
COMPUTE_THREADS = 4
CHECK_DIR = "./checkpoints"


# implementation for the output layer as euclidean RBF layer as mentioned in paper
class RBF(nn.Module):
    def __init__(self, input_feat=84, classes=10):  # last layer specification
        super().__init__()
        # Learnable RBF weights w_ij: [num_classes, in_features] = [10, 84]
        self.weights = nn.Parameter(torch.randn(classes, input_feat))

    def forward(self, x):
        # Expand input for broadcasting
        x_expand = x.unsqueeze(1)
        # Expand weights for broadcasting
        w_expand = self.weights.unsqueeze(0)
        # computing euclidean distance
        eu_dist = (x_expand - w_expand) ** 2
        # sum over feature dimensions
        y = eu_dist.sum(dim=2)
        return y


# defining LeNet architecture
class lenet5(nn.Module):
    def __init__(self):
        super().__init__()
        # 1st convolution layer
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1)
        # 1st pooling layer (replaced subsampling)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        # 2nd convolution layer
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1)
        # 2nd pooling layer (replaced subsampling)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        # 3rd convolution layer
        self.conv3 = nn.Conv2d(16, 120, kernel_size=5, stride=1)
        # 1st fully connected layer
        self.fc1 = nn.Linear(120, 84)
        # final RBF layer
        self.fc2_rbf = RBF(input_feat=84, classes=10)

    def forward(self, x):
        # custom tanh activation used as mentioned in paper
        x = 1.715 * torch.tanh((2 / 3) * self.conv1(x))
        x = self.pool1(x)
        x = 1.715 * torch.tanh((2 / 3) * self.conv2(x))
        x = self.pool2(x)
        x = 1.715 * torch.tanh((2 / 3) * self.conv3(x))

        x = x.view(x.size(0), -1)  # flatten for input to fully connected layer

        x = 1.715 * torch.tanh((2 / 3) * self.fc1(x))
        x = self.fc2_rbf(x)

        return x


# load the whole training set into memory once, so that epochs measure training
# and not image decoding
def load_train_data():
    transform = transforms.Compose(
        [
            # LeNet needs initial image size of 32*32
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            # adjust the image pixel values to -0.1 for white and 1.175 for black as mentioned in the paper
            transforms.Lambda(lambda x: x * 1.275 - 0.1),
        ]
    )
    train_data = datasets.MNIST(
        root="./mnist_data", train=True, download=True, transform=transform
    )
    images = torch.stack([image for image, _ in train_data])
    return images, train_data.targets


# things to do in one epoch
def run_epoch(model, optimizer, loss_fn, images, labels, before_first_update):
    model.train()
    for batch_no, batch in enumerate(torch.randperm(len(images)).split(BATCH_SIZE)):
        optimizer.zero_grad()
        loss = loss_fn(model(images[batch]), labels[batch])
        loss.backward()
        if batch_no == 0:
            before_first_update()
        optimizer.step()


# snapshot(): copy the training state, so that training can go on changing it
def snapshot(model, optimizer, epoch):
    return {
        "epoch": epoch,
        "model": copy.deepcopy(model.state_dict()),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
    }


# persist(): write a snapshot to disk
def persist(state, path):
    # Write to a temporary file and rename it at the end, so that a crash can
    # never leave a half-written checkpoint under the final name
    temporary_path = path + ".tmp"
    with open(temporary_path, "wb") as file:
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())  # wait until the data has really reached the disk
    os.replace(temporary_path, path)


# Each strategy has these three functions, all called by the training thread:
#   after_epoch         : start (or do) the checkpoint of the finished epoch
#   before_first_update : called just before the next epoch changes the weights
#   finish              : wait for the work that is still running


# a. Synchronous: training waits for both snapshot() and persist()
class Synchronous:
    name = "Synchronous"

    def after_epoch(self, model, optimizer, epoch, path):
        persist(snapshot(model, optimizer, epoch), path)

    def before_first_update(self):
        pass

    def finish(self):
        pass


# b. Only persist() pipelining: training waits for snapshot(), while persist()
# runs in a background thread
class PersistPipelined:
    name = "Only persist()"

    def __init__(self):
        self.background = ThreadPoolExecutor(max_workers=1)
        self.persisting = None

    def after_epoch(self, model, optimizer, epoch, path):
        # at most one checkpoint in flight. result() also reports any error
        # that happened in the background thread
        if self.persisting is not None:
            self.persisting.result()
        state = snapshot(model, optimizer, epoch)
        self.persisting = self.background.submit(persist, state, path)

    def before_first_update(self):
        pass

    def finish(self):
        self.persisting.result()
        self.background.shutdown()


# c. Snapshot() and persist() pipelining: both run in a background thread.
# The next epoch can already compute its first gradients during the snapshot, but
# it must not change the weights before the copy is complete.
class SnapshotAndPersistPipelined:
    name = "Snapshot() + persist()"

    def __init__(self):
        self.background = ThreadPoolExecutor(max_workers=1)
        self.snapshotting = None
        self.persisting = None

    def after_epoch(self, model, optimizer, epoch, path):
        if self.persisting is not None:
            self.persisting.result()
        self.snapshotting = self.background.submit(snapshot, model, optimizer, epoch)
        # the single background thread starts this after the snapshot is done
        snapshotting = self.snapshotting
        self.persisting = self.background.submit(
            lambda: persist(snapshotting.result(), path)
        )

    def before_first_update(self):
        if self.snapshotting is not None:
            self.snapshotting.result()

    def finish(self):
        self.persisting.result()
        self.background.shutdown()


# train a new model with the given strategy. Returns the total time and the part
# of it during which training stood still because of checkpointing
def train(strategy, prefix, images, labels):
    torch.manual_seed(SEED)  # same weights and batches for all strategies
    model = lenet5()
    optimizer = optim.Adam(model.parameters())
    loss_fn = nn.CrossEntropyLoss()
    stall = 0.0

    # call a function of the strategy and count its time as stall
    def stalled(function, *args):
        nonlocal stall
        start = time.perf_counter()
        function(*args)
        stall += time.perf_counter() - start

    print(strategy.name)
    time_start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()
        run_epoch(
            model,
            optimizer,
            loss_fn,
            images,
            labels,
            before_first_update=lambda: stalled(strategy.before_first_update),
        )
        path = os.path.join(CHECK_DIR, f"{prefix}_epoch{epoch}.pt")
        stalled(strategy.after_epoch, model, optimizer, epoch, path)
        print(
            f"  Epoch {epoch:3d} | time: {time.perf_counter() - epoch_start:.3f}s",
            flush=True,
        )
    stalled(strategy.finish)
    return time.perf_counter() - time_start, stall


def main():
    torch.set_num_threads(COMPUTE_THREADS)
    os.makedirs(CHECK_DIR, exist_ok=True)
    images, labels = load_train_data()

    results = []
    for prefix, strategy in [
        ("sync", Synchronous()),
        ("persist", PersistPipelined()),
        ("snap_persist", SnapshotAndPersistPipelined()),
    ]:
        total, stall = train(strategy, prefix, images, labels)
        results.append((strategy.name, total, stall))

    print(f"\nSUMMARY ({EPOCHS} epochs)")
    print(
        f"{'Strategy':<24} {'Total (s)':>10} {'Avg/epoch (s)':>14} {'Stall/epoch (ms)':>17}"
    )
    for name, total, stall in results:
        print(
            f"{name:<24} {total:>10.2f} {total / EPOCHS:>14.3f} {1000 * stall / EPOCHS:>17.3f}"
        )


if __name__ == "__main__":
    main()
