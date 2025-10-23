"""
Speedup Tests for MPS devices in PyTorch

Based on the video: https://www.youtube.com/watch?v=IAEysH-6VvM
Wanted to see speedup on MPS in the current state.
"""

import torch
import torch.nn as nn
import numpy as np
import time
from torch.utils.data import DataLoader, Dataset

print(torch.__version__)
print(torch.backends.mps.is_available())


def benchmark_mps(func, size: int, device: torch.device, warmup=10, iterations=100):
    """
    Basic Benchmark function for MPS device in PyTorch
    """
    for _ in range(warmup):
        func(size, device)

    torch.mps.synchronize()
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        func(size, device)
        torch.mps.synchronize()
        end = time.perf_counter()
        times.append(end - start)

    # delete to free up memory
    if torch.mps.is_available():
        torch.mps.empty_cache()


    return sum(times) / len(times) * 1000


# ============================================================================
# Create tensor on Device or on CPU
# ============================================================================

def create_and_move(size: int, device: torch.device):
    tensor = torch.randn(size, size).to(device)
    return tensor


def create_on_device(size: int, device: torch.device):
    tensor = torch.randn(size, size, device=device)
    return tensor


def create_and_multiply(size: int, device: torch.device):
    tensor1 = create_and_move(size, device)
    tensor2 = create_and_move(size, device)
    return tensor1 @ tensor2


def create_on_device_and_multiply(size: int, device: torch.device):
    tensor1 = create_on_device(size, device)
    tensor2 = create_on_device(size, device)
    return tensor1 @ tensor2


def test_create_tensor():
    device = torch.device("mps")
    sizes = [100, 500, 1000, 2000]

    for size in sizes:
        print(f"Testing create tensor and multiplying of size {size}x{size} on MPS device:")
        time1 = benchmark_mps(create_and_move, size, device)
        time2 = benchmark_mps(create_on_device, size, device)
        print(f"create_and_move approach: {time1:.4f} ms")
        print(f"create_on_device approach: {time2:.4f} ms")
        print(f"Speedup: {time1/time2:.2f}x\n")


def test_create_and_multiply():
    device = torch.device("mps")
    sizes = [100, 500, 1000, 2000]

    for size in sizes:
        print(f"Creating and multiplying tensors of size {size}x{size} on MPS device:")
        time1 = benchmark_mps(create_and_multiply, size, device)
        time2 = benchmark_mps(create_on_device_and_multiply, size, device)

        print(f"create_and_move approach: {time1:.4f} ms")
        print(f"create_on_device approach: {time2:.4f} ms")
        print(f"Speedup: {time1/time2:.2f}x")


# Conclusion: Create matrix directly on the MPS device if possible.
# It is significantly faster. It is larger when the matrix size is larger.


# ============================================================================
# Don't make constant on runtime
# ============================================================================
# The OP states that when creating tensor like `torch.tensor([1,0,0,1], device=device)`,
# it still makes it on CPU first and then move to MPS device. Thus GPU have to wait for
# CPU to finish creating the tensor first before moving it to GPU.
#
# An alternative would be to use `register_buffer` in nn.Module. Then the tensor will
# be created directly on the target device.

class badModel(nn.Module):
    def __init__(self, size=1000, type="numpy"):
        super().__init__()
        self.type = type
        self.size = size
        self.random_tensor = torch.rand(size, size, device=torch.device("mps"))

    def forward(self, x):
        if self.type == "numpy":
            bad_constant = torch.tensor(np.random.rand(self.size, self.size).astype(np.float32), device=torch.device("mps"))
        else:
            bad_constant = torch.rand(self.size, self.size, device=torch.device("mps"))
        return x @ bad_constant + self.random_tensor


class goodModel(nn.Module):
    def __init__(self, size=1000):
        super().__init__()
        self.random_tensor = torch.rand(size, size, device=torch.device("mps"))
        self.register_buffer('good_constant', torch.tensor(np.random.rand(size, size).astype(np.float32), device=torch.device("mps")))

    def forward(self, x):
        return x @ self.good_constant + self.random_tensor


def test_runtime_constant():
    sizes = [100, 500, 1000, 2000]
    for size in sizes:

        bad_times = []
        bad_times_2 = []
        good_times = []

        bad_model = badModel(size=size).to(torch.device("mps"))
        bad_model_2 = badModel(size=size, type="torch").to(torch.device("mps"))
        good_model = goodModel(size=size).to(torch.device("mps"))
        print(f"Benchmarking models with input size {size}x{size}")
        input_tensor = torch.rand(size, size, device=torch.device("mps"))

        for _ in range(100):
            start = time.perf_counter()
            bad_model(input_tensor)
            torch.mps.synchronize()
            end = time.perf_counter()
            bad_times.append(end - start)

        for _ in range(100):
            start = time.perf_counter()
            bad_model_2(input_tensor)
            torch.mps.synchronize()
            end = time.perf_counter()
            bad_times_2.append(end - start)

        for _ in range(100):
            start = time.perf_counter()
            good_model(input_tensor)
            torch.mps.synchronize()
            end = time.perf_counter()
            good_times.append(end - start)

        print(f"Bad Model average time: {sum(bad_times)/len(bad_times)*1000:.4f} ms")
        print(f"Bad Model (torch.rand) average time: {sum(bad_times_2)/len(bad_times_2)*1000:.4f} ms")
        print(f"Good Model average time: {sum(good_times)/len(good_times)*1000:.4f} ms")
        print(f"Speedup: { (sum(bad_times)/len(bad_times)) / (sum(good_times)/len(good_times)) :.2f}x")

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# Conclusion: Yes. setting it as buffer does speed up but the speedup is less than 2.


# ============================================================================
# Masking Problem
# ============================================================================

def ng_masking(size=1000):
    attention_map = torch.rand(size, size, device=torch.device("mps"))
    strong_attention = attention_map[attention_map > .5]
    avg_attention = strong_attention.mean()
    return avg_attention


def vec_masking(size=1000):
    attention_map = torch.rand(size, size, device=torch.device("mps"))
    mask = (attention_map > .5).float()
    masked_attention = attention_map * mask
    avg_attention = masked_attention.sum() / mask.sum().clamp(min=1e-9)
    return avg_attention


def gt_masking(size=1000):
    attention_map = torch.rand(size, size, device=torch.device("mps"))
    mask = attention_map.gt(.5)
    avg_attention = attention_map[mask].mean()
    return avg_attention


def test_masking():
    sizes = [100, 500, 1000, 2000]

    for size in sizes:
        print(f"Benchmarking masking with size {size}x{size}")
        time1s = []
        time2s = []
        time3s = []

        for _ in range(100):
            start = time.perf_counter()
            ng_masking(size)
            torch.mps.synchronize()
            end = time.perf_counter()
            time1s.append(end - start)

        for _ in range(100):
            start = time.perf_counter()
            vec_masking(size)
            torch.mps.synchronize()
            end = time.perf_counter()
            time2s.append(end - start)

        for _ in range(100):
            start = time.perf_counter()
            gt_masking(size)
            torch.mps.synchronize()
            end = time.perf_counter()
            time3s.append(end - start)

        print(f"Size {size}x{size}:")
        print(f"Non-vectorized masking average time: {sum(time1s)/len(time1s)*1000:.4f} ms")
        print(f"Vectorized masking average time: {sum(time2s)/len(time2s)*1000:.4f} ms")
        print(f"Greater than masking average time: {sum(time3s)/len(time3s)*1000:.4f} ms")

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# Conclusion: vectorize for masks when possible


# ============================================================================
# Pin Memory and Non Blocking in DataLoader
# ============================================================================
# In DataLoader, we can use pin_memory=True to pin the memory of the dataset.
# This should be faster.
# pin_memory is not supported in MPS device :( We shouldn't see any speedup here.
# But let's see if there is any difference.)
#
# Also, non_blocking allows torch to proceed asynchronously.
# This should help with speedup as well.

class SimpleModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1000, 1000)

    def forward(self, x):
        return self.linear(x)


def test_dataloader():
    data = [torch.rand(1000, 1000) for _ in range(3000)]
    dataloader_non_pinned = DataLoader(data, batch_size=32, pin_memory=False)
    dataloader_pinned = DataLoader(data, batch_size=32, pin_memory=True)

    model = SimpleModule().to(torch.device("mps"))

    non_pinned_non_blocking_times = []
    non_pinned_blocking_times = []
    pinned_non_blocking_times = []
    pinned_blocking_times = []

    for i, dta in enumerate(dataloader_pinned):
        curtime = time.perf_counter()
        dta = dta.to(torch.device("mps"), non_blocking=True)
        model(dta)
        torch.mps.synchronize()
        end = time.perf_counter()
        if i >= 10:
            pinned_non_blocking_times.append(end - curtime)

    for i, dta in enumerate(dataloader_pinned):
        curtime = time.perf_counter()
        dta = dta.to(torch.device("mps"), non_blocking=False)
        model(dta)
        torch.mps.synchronize()
        end = time.perf_counter()
        if i >= 10:
            pinned_blocking_times.append(end - curtime)

    for i, dta in enumerate(dataloader_non_pinned):
        curtime = time.perf_counter()
        dta = dta.to(torch.device("mps"), non_blocking=True)
        model(dta)
        torch.mps.synchronize()
        end = time.perf_counter()
        if i >= 10:
            non_pinned_non_blocking_times.append(end - curtime)

    for i, dta in enumerate(dataloader_non_pinned):
        curtime = time.perf_counter()
        dta = dta.to(torch.device("mps"), non_blocking=False)
        model(dta)
        torch.mps.synchronize()
        end = time.perf_counter()
        if i >= 10:
            non_pinned_blocking_times.append(end - curtime)

    print(f"DataLoader without pin_memory and non_blocking=False average time: {sum(non_pinned_blocking_times)/len(non_pinned_blocking_times)*1000:.4f} ms")
    print(f"DataLoader without pin_memory and non_blocking=True average time: {sum(non_pinned_non_blocking_times)/len(non_pinned_non_blocking_times)*1000:.4f} ms")
    print(f"DataLoader with pin_memory and non_blocking=False average time: {sum(pinned_blocking_times)/len(pinned_blocking_times)*1000:.4f} ms")
    print(f"DataLoader with pin_memory and non_blocking=True average time: {sum(pinned_non_blocking_times)/len(pinned_non_blocking_times)*1000:.4f} ms")

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# Conclusion: Activating non_blocking reduces time by a bit.


if __name__ == "__main__":
    print("\n=== Testing Create Tensor ===")
    test_create_tensor()

    print("\n=== Testing Create and Multiply ===")
    test_create_and_multiply()

    print("\n=== Testing Runtime Constant ===")
    test_runtime_constant()

    print("\n=== Testing Masking ===")
    test_masking()

    print("\n=== Testing DataLoader ===")
    test_dataloader()
