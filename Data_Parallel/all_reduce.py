import os
import time
import socket
import statistics
import torch
from torchvision import transforms, datasets
import torch.nn as nn
import torch.optim as opt
import torch.distributed as dist
import torch.multiprocessing as mp


# implementation for the output layer as euclidean RBF layer
# as mentioned in paper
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


# choose any free port
def pick_free_port():
    soc = socket.socket()
    soc.bind(("", 0))
    port = soc.getsockname()[1]
    soc.close()
    return port


NO_OF_CORES = 4  # one worker process per core
EPOCHS = 100
NO_OF_EXAMPLES = 100  # training examples, split equally between the workers
REPEATS = 5  # each method is trained this many times, to get a stable time
SEED = 123


@torch.no_grad()  # disabling gradient computation for inference
def get_accuracy(model, images, labels):
    predicted = model(images).argmax(dim=1)  # get predicted result
    return (predicted == labels).float().mean().item()


# Problem 1(a): all reduce
def all_reduce(tensor, rank, no_of_cores, tag):
    """Average `tensor` over all workers. Every worker sends its whole tensor
    to every other worker, using non-blocking isend/irecv."""
    received = []
    requests = []

    for core in range(no_of_cores):
        if core == rank:
            received.append(tensor.clone())
            continue
        # allocate a separate receive buffer per peer
        buffer = torch.empty_like(tensor)
        received.append(buffer)
        requests.append(dist.irecv(buffer, src=core, tag=tag))
        requests.append(dist.isend(tensor, dst=core, tag=tag))
    for request in requests:
        request.wait()  # wait for completion of async ops

    # Every worker adds in the same order (worker 0, 1, 2, ...). Floating point
    # addition depends on the order, so otherwise the copies of the model would
    # slowly drift apart.
    tensor.zero_()
    for part in received:
        tensor.add_(part)
    tensor.div_(no_of_cores)  # get average of gradients


# Problem 1(b): ring all reduce
def ring_all_reduce(tensor, rank, no_of_cores, tag):
    """Average `tensor` over all workers. The workers form a ring, and each one
    only sends to the next worker and only receives from the previous one."""
    next_core = (rank + 1) % no_of_cores
    previous_core = (rank - 1) % no_of_cores
    # one chunk per worker. These are views, so writing to a chunk updates tensor
    chunks = list(torch.tensor_split(tensor, no_of_cores))

    def exchange(send_index, receive_index):
        buffer = torch.empty_like(chunks[receive_index])
        receive = dist.irecv(buffer, src=previous_core, tag=tag)
        send = dist.isend(chunks[send_index], dst=next_core, tag=tag)
        receive.wait()
        send.wait()
        return buffer

    # Phase 1, reduce-scatter: pass chunks around the ring and add them up.
    # Afterwards each worker holds the complete sum of one chunk.
    for step in range(no_of_cores - 1):
        send_index = (rank - step) % no_of_cores
        receive_index = (rank - step - 1) % no_of_cores
        chunks[receive_index].add_(exchange(send_index, receive_index))

    # Phase 2, all-gather: pass the complete chunks around the ring, so that
    # every worker ends up with all of them.
    for step in range(no_of_cores - 1):
        send_index = (rank - step + 1) % no_of_cores
        receive_index = (rank - step) % no_of_cores
        chunks[receive_index].copy_(exchange(send_index, receive_index))

    tensor.div_(no_of_cores)  # get average of gradients


METHODS = {"All reduce": all_reduce, "Ring all reduce": ring_all_reduce}


# function to average the gradients of all workers with the given method
def sync_gradients(model, reduce_method, rank, no_of_cores, epoch):
    gradients = [param.grad for param in model.parameters()]
    # join all gradients into one vector, so there is one exchange per epoch
    flat = torch.cat([gradient.flatten() for gradient in gradients])
    reduce_method(flat, rank, no_of_cores, tag=epoch)
    # copy the averages back into the gradients
    position = 0
    for gradient in gradients:
        size = gradient.numel()
        gradient.copy_(flat[position : position + size].view_as(gradient))
        position += size


# train a new model, returns it with the total time and the time spent in sync
def train(reduce_method, rank, no_of_cores, images, labels):
    # same seed everywhere: all workers and both methods start from equal weights
    torch.manual_seed(SEED)
    model = lenet5()
    optimizer = opt.Adam(model.parameters())
    loss_fun = nn.CrossEntropyLoss()

    sync_time = 0.0
    dist.barrier()  # start the clock together
    start = time.perf_counter()
    for epoch in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fun(model(images), labels)
        loss.backward()
        sync_start = time.perf_counter()
        sync_gradients(model, reduce_method, rank, no_of_cores, epoch)
        sync_time += time.perf_counter() - sync_start
        optimizer.step()
    dist.barrier()
    return model, time.perf_counter() - start, sync_time


# stop with an error if the workers do not hold exactly the same weights
def check_same_weights(model, no_of_cores):
    weights = torch.cat([param.detach().flatten() for param in model.parameters()])
    copies = [torch.empty_like(weights) for _ in range(no_of_cores)]
    dist.all_gather(copies, weights)
    if not all(torch.equal(weights, copy) for copy in copies):
        raise RuntimeError("the workers ended up with different weights")


def load_examples(dataset, indices):
    images = torch.stack([dataset[i][0] for i in indices])
    labels = torch.tensor([dataset[i][1] for i in indices], dtype=torch.long)
    return images, labels


def worker(rank, no_of_cores, master_addr, master_port):
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    # One thread per worker, i.e. one core each. By default every worker starts
    # many threads, which then compete with the other workers for the same cores.
    torch.set_num_threads(1)

    # CPU backend gloo
    dist.init_process_group(backend="gloo", rank=rank, world_size=no_of_cores)

    # standard MNIST data transformation
    transform = transforms.Compose(
        [
            # LeNet needs initial image size of 32*32
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            # adjust the image pixel values to -0.1 for white and 1.175 for black as mentioned in the paper
            transforms.Lambda(lambda x: x * 1.275 - 0.1),
        ]
    )
    # only worker 0 downloads the data, the others wait for it
    if rank != 0:
        dist.barrier()
    train_ds = datasets.MNIST(
        root="./mnist_data", train=True, download=(rank == 0), transform=transform
    )
    if rank == 0:
        dist.barrier()

    # Pick the same random examples on all workers (seeded), then give each
    # worker its own equal part (25 of the 100)
    g = torch.Generator().manual_seed(SEED)
    all_idx = torch.randperm(len(train_ds), generator=g)[:NO_OF_EXAMPLES].tolist()
    per_core = NO_OF_EXAMPLES // no_of_cores
    shard = all_idx[rank * per_core : (rank + 1) * per_core]
    shard_images, shard_labels = load_examples(train_ds, shard)

    # Alternate between the methods, so that both see the same conditions
    times = {name: [] for name in METHODS}
    sync_times = {name: [] for name in METHODS}
    models = {}
    for _ in range(REPEATS):
        for name, reduce_method in METHODS.items():
            model, total, sync = train(
                reduce_method, rank, no_of_cores, shard_images, shard_labels
            )
            check_same_weights(model, no_of_cores)
            times[name].append(total)
            sync_times[name].append(sync)
            models[name] = model

    # All workers hold the same model, so worker 0 evaluates it for everyone:
    # on all 100 training examples and on the full test set
    if rank == 0:
        test_ds = datasets.MNIST(
            root="./mnist_data", train=False, download=True, transform=transform
        )
        train_images, train_labels = load_examples(train_ds, all_idx)
        test_images, test_labels = load_examples(test_ds, range(len(test_ds)))
        print(f"\n{no_of_cores} workers, {EPOCHS} epochs, median of {REPEATS} runs")
        print(
            f"{'Method':<17} {'Time (s)':>9} {'Sync (s)':>9} {'Train acc':>10} {'Test acc':>9}"
        )
        for name, model in models.items():
            print(
                f"{name:<17} {statistics.median(times[name]):>9.3f}"
                f" {statistics.median(sync_times[name]):>9.3f}"
                f" {get_accuracy(model, train_images, train_labels):>10.2%}"
                f" {get_accuracy(model, test_images, test_labels):>9.2%}"
            )

    dist.destroy_process_group()


# Main
if __name__ == "__main__":
    mp.spawn(
        worker,
        args=(NO_OF_CORES, "127.0.0.1", pick_free_port()),
        nprocs=NO_OF_CORES,
        join=True,
    )
