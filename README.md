# LeNet-5: Data Parallel Training and Checkpointing

Two small PyTorch projects about training neural networks, both using **LeNet-5** on the **MNIST** handwritten digits and running on the CPU.

| Project | Question | Code |
|---|---|---|
| [Data parallelism](#1-data-parallel-training) | How can several workers train one model together? | [`Data_Parallel/all_reduce.py`](Data_Parallel/all_reduce.py) |
| [Checkpointing](#2-checkpointing) | How can training be saved regularly without slowing it down? | [`DNN_Checkpointing/lenet_checkpoint.py`](DNN_Checkpointing/lenet_checkpoint.py) |

## The model

LeNet-5 is the convolutional network from LeCun et al. (1998). It has about 61,700 weights. The activation is the scaled tanh from the paper, and the last layer measures the squared distance between its input and one learned vector per digit (an RBF layer).

```mermaid
flowchart LR
    I["Image<br/>32×32"] --> C1["Conv<br/>6 maps"] --> P1["Pool"] --> C2["Conv<br/>16 maps"] --> P2["Pool"] --> C3["Conv<br/>120 maps"] --> F["Linear<br/>84"] --> R["RBF<br/>10 digits"]

    classDef blue fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    classDef grey fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    class C1,C2,C3,F,R blue
    class I,P1,P2 grey
```

---

## 1. Data parallel training

In data parallel training, every worker has a full copy of the model but only a part of the data. Here, 100 random MNIST images are split between **4 workers**, 25 each, and trained for 100 epochs.

After every epoch, the workers **average their gradients** and all apply the same update. The copies start equal, so they stay equal, as if one worker had trained on all 100 images.

```mermaid
flowchart LR
    D["100 images"] --> W0["Worker 0<br/>25 images"] & W1["Worker 1<br/>25 images"] & W2["Worker 2<br/>25 images"] & W3["Worker 3<br/>25 images"]
    W0 & W1 & W2 & W3 --> A["<b>Average the gradients</b><br/>all reduce or ring all reduce"]
    A --> U["Every worker makes<br/>the same update"]
    U -.->|next epoch| D

    classDef blue fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    classDef green fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    classDef grey fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    class W0,W1,W2,W3 blue
    class A green
    class D,U grey
```

The two methods below give the same average. They differ in who talks to whom.

### All reduce

Every worker sends its whole gradient to every other worker, and then adds up everything it received.

```mermaid
flowchart LR
    W0["Worker 0"] <--> W1["Worker 1"]
    W0 <--> W2["Worker 2"]
    W0 <--> W3["Worker 3"]
    W1 <--> W2
    W1 <--> W3
    W2 <--> W3

    classDef blue fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    class W0,W1,W2,W3 blue
```

It is simple and takes a single round, but each worker sends **3 full gradients**. With *N* workers it sends *N* − 1, so the traffic per worker grows with every worker added.

### Ring all reduce

The workers form a ring. Each one only sends to the next and only receives from the previous. The gradient is cut into 4 chunks, one per worker.

```mermaid
flowchart LR
    W0["Worker 0"] --> W1["Worker 1"] --> W2["Worker 2"] --> W3["Worker 3"] --> W0

    classDef blue fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    class W0,W1,W2,W3 blue
```

**Phase 1: reduce-scatter.** In each of 3 steps, every worker passes one chunk to the next worker, which adds it to its own. The diagram shows how many workers' gradients each chunk contains after these steps. Every worker now has one complete chunk, shown in green.

```mermaid
block-beta
    columns 5
    h0[" "] h1["Chunk 0"] h2["Chunk 1"] h3["Chunk 2"] h4["Chunk 3"]
    w0["Worker 0"] a0["1 of 4"] a1["4 of 4"] a2["3 of 4"] a3["2 of 4"]
    w1["Worker 1"] b0["2 of 4"] b1["1 of 4"] b2["4 of 4"] b3["3 of 4"]
    w2["Worker 2"] c0["3 of 4"] c1["2 of 4"] c2["1 of 4"] c3["4 of 4"]
    w3["Worker 3"] d0["4 of 4"] d1["3 of 4"] d2["2 of 4"] d3["1 of 4"]

    classDef head fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    classDef part fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    classDef full fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    class h0,h1,h2,h3,h4,w0,w1,w2,w3 head
    class a0,a2,a3,b0,b1,b3,c0,c1,c2,d1,d2,d3 part
    class a1,b2,c3,d0 full
```

**Phase 2: all-gather.** In 3 more steps, the complete chunks travel around the ring and replace the incomplete ones, until every worker has all four.

Each worker sends 6 chunks of a quarter gradient, **1.5 gradients** in total. With *N* workers it sends 2(*N* − 1)/*N*, which stays below 2 however many workers there are.

### Comparison

Median of 5 runs for each method, from the same starting weights and with the same images:

| Method | Training time | Of which averaging | Training accuracy | Test accuracy |
|---|---|---|---|---|
| All reduce | 0.61 s | 0.14 s | 100% | 67.9% |
| Ring all reduce | 0.77 s | 0.27 s | 100% | 67.9% |

Training accuracy is measured on all 100 training images, and test accuracy on the full test set of 10,000 images.

- **Accuracy is the same**, because both methods compute the same average. The model learns its 100 images perfectly, but 100 images are too few to do well on new digits.
- **The ring is slower here**, although it sends half as much. All workers are on one machine and the gradient is only about 250 KB, so sending data is cheap. What costs time is each round of messages, and the ring needs 6 rounds, one after another, where all reduce needs 1.
- **The ring is designed for the opposite case**: large models, many workers and a network between them, where the amount of data sent is what takes the time.

Two details matter for a fair and correct result:

- **One thread per worker.** By default, each PyTorch process starts many threads. Four such workers compete for the same cores, and training becomes many times slower.
- **A fixed order of addition.** Floating point sums depend on the order. In all reduce, every worker therefore adds the gradients in the same order. The script checks after every run that all workers hold exactly the same weights.

---

## 2. Checkpointing

A checkpoint is a saved copy of the training state: the weights and the optimizer's state. If training crashes, it can continue from the last checkpoint. Here one is saved after each of the 100 epochs, training on all 60,000 images.

Saving has two steps:

- **`snapshot()`** copies the state in memory. The weights must not change during the copy.
- **`persist()`** writes the copy to disk. Training can continue meanwhile, because it no longer needs the copy.

The three strategies differ in which of these steps training has to wait for.

### a. Synchronous

Training waits for both steps.

```mermaid
block-beta
    columns 9
    t["Training"] a["Epoch 1"]:2 s["snapshot"] p["persist"] b["Epoch 2"]:2 s2["snapshot"] p2["persist"]

    classDef head fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    classDef train fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    classDef wait fill:#F9D0C4,stroke:#B5543A,color:#1F1F1F
    class t head
    class a,b train
    class s,p,s2,p2 wait
```

### b. Only persist() pipelining

Training waits for the copy. A background thread writes it to disk during the next epoch.

```mermaid
block-beta
    columns 9
    t["Training"] a["Epoch 1"]:2 s["snapshot"] b["Epoch 2"]:2 s2["snapshot"] c["Epoch 3"]:2
    g["Background"] x[" "]:3 p["persist"] y[" "]:2 p2["persist"] z[" "]

    classDef head fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    classDef train fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    classDef wait fill:#F9D0C4,stroke:#B5543A,color:#1F1F1F
    classDef back fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    class t,g,x,y,z head
    class a,b,c train
    class s,s2 wait
    class p,p2 back
```

### c. Snapshot() and persist() pipelining

Both steps run in the background thread, so the next epoch can start at once.

```mermaid
block-beta
    columns 9
    t["Training"] a["Epoch 1"]:2 b["Epoch 2"]:3 c["Epoch 3"]:3
    g["Background"] x[" "]:2 s["snapshot"] p["persist"] y[" "] s2["snapshot"] p2["persist"] z[" "]

    classDef head fill:#F2F2F0,stroke:#A3A39E,color:#1F1F1F
    classDef train fill:#DCE9F9,stroke:#2A78D6,color:#1F1F1F
    classDef back fill:#C9EBD0,stroke:#2E7D43,color:#1F1F1F
    class t,g,x,y,z head
    class a,b,c train
    class s,p,s2,p2 back
```

There is one danger. If training changed the weights while they were being copied, the checkpoint would mix old and new values. So the next epoch may compute its first gradients during the copy, but it **waits for the copy to finish before its first weight update**.

```mermaid
sequenceDiagram
    participant T as Training
    participant B as Background thread
    participant D as Disk
    Note over T: epoch 1 ends
    T->>B: start the checkpoint
    par
        Note over B: snapshot()
    and
        Note over T: epoch 2: first forward<br/>and backward pass
    end
    B->>T: the copy is complete
    Note over T: first weight update
    B->>D: persist()
    Note over T: rest of epoch 2
```

### What makes a checkpoint safe

- **It is really on the disk.** `persist()` waits until the operating system has written the data out, instead of leaving it in memory.
- **It is never half-written.** The data goes to a temporary file, which is renamed once it is complete.
- **At most one is in flight.** A new checkpoint waits for the previous one, so copies cannot pile up in memory.
- **Errors are reported.** A failure in the background thread stops training instead of going unnoticed.

### Comparison

All strategies start from the same weights and see the images in the same order. *Stall* is the time per epoch that training stood still because of checkpointing.

| Strategy | Stall per epoch | Average epoch | Total for 100 epochs |
|---|---|---|---|
| Synchronous | 5.40 ms | 4.67 s | 467 s |
| Only persist() | 0.80 ms | 4.74 s | 474 s |
| Snapshot() and persist() | 0.25 ms | 4.75 s | 475 s |

- **Pipelining removes most of the stall.** Moving `persist()` to the background makes it about 7 times shorter. Moving `snapshot()` as well makes it about 20 times shorter than the synchronous version.
- **The total time does not improve here.** A LeNet-5 checkpoint is only about 0.75 MB, so even the synchronous stall is about 0.1% of an epoch. The totals differ by less than 2%, which is more than checkpointing could explain in either direction, so this is ordinary variation between runs.
- **It matters for large models.** When a checkpoint is gigabytes in size and has to be copied from a GPU, both steps take seconds, and pipelining them saves real training time. It also makes it affordable to save more often.
- **The number of threads matters too.** Copying the model in a background thread starts a second team of compute threads. With PyTorch's default of one thread per core, the two teams together exceeded the CPU and slowed down training far more than checkpointing itself. The script therefore uses 4 threads.

Both comparisons were measured on an Intel Core i7-13650HX laptop CPU.

---

## References

- Y. LeCun, L. Bottou, Y. Bengio and P. Haffner. *Gradient-Based Learning Applied to Document Recognition.* Proceedings of the IEEE, 1998. [doi:10.1109/5.726791](https://doi.org/10.1109/5.726791)
- J. Mohan, A. Phanishayee and V. Chidambaram. *CheckFreq: Frequent, Fine-Grained DNN Checkpointing.* USENIX FAST, 2021. This is where splitting a checkpoint into `snapshot()` and `persist()` comes from.
