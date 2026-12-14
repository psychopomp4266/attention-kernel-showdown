# Attention Kernel Showdown: Compiler-Level Optimization and Kernel Generation

**ECE 226 Final Project, Group 15, UC San Diego (Fall 2026)**
Team: Anirudha Shrinivas, Amit Sanjay Kshirsagar, Kshitij Kanade

## Overview

Frameworks like PyTorch run models eagerly. Every tensor operation launches its own GPU kernel and sends intermediate results through high-bandwidth memory, so plain PyTorch code often runs far below what the hardware can do. This project surveys the tools that close that gap (deep learning compilers, kernel languages and auto-tuners). It then runs a "kernel showdown" on the most expensive operator in a transformer: scaled dot-product attention.

The question it answers: **is it worth hand-writing a kernel, or can a modern compiler generate equivalent code automatically?**

## What was done

1. **Literature review and taxonomy.** We grouped kernel-generation tools by abstraction level, target user and portability:
   - graph compilers: `torch.compile`/Inductor, XLA
   - tile-level kernel languages: Triton
   - thread-level kernel languages: CUDA C++, CUTLASS
   - auto-tuners: TVM, AutoTVM, Ansor
   - vendor libraries: cuBLAS, cuDNN
2. **Attention implemented three ways.** Each version computes the forward pass of `O = softmax(QKᵀ/√d)·V` without a mask:
   - **Naive PyTorch:** the textbook formula in eager mode. Each op is a separate kernel, and the N×N score matrix makes a round trip through GPU memory.
   - **`torch.compile`:** the same function wrapped with the default Inductor backend, which adds one line of code.
   - **Custom FlashAttention-style Triton kernel:** tiled attention with an online softmax (running max, running sum and accumulator), so the N×N matrix never exists in memory. It is 38 lines, with autotuned block sizes and warp counts.
   - PyTorch's built-in `F.scaled_dot_product_attention` (SDPA) is timed as a reference.
3. **Correctness check.** Every implementation was compared with an fp32 reference using `torch.testing.assert_close` (tolerance 1e-2) on three shapes. The maximum absolute error was 4.9e-4.
4. **Benchmarking** on an NVIDIA A100-SXM4-80GB:
   - setup: fp16, B=4, H=16, d=64, N ∈ {512, 1024, 2048, 4096}
   - 5 warm-up calls, then the median of 20 calls timed with CUDA events
   - the L2 cache was flushed before every timed call
   - metrics: speed, throughput, peak extra memory, roofline position, lines of code and first-call compile overhead
5. **Analysis:**
   - a roofline analysis
   - an inspection of the code Inductor generated, to see what `torch.compile` actually did

## Key results (A100, N = 4096)

| Implementation | Time (ms) | Speedup vs. naive | Peak extra memory | Lines of code |
|---|---|---|---|---|
| Naive PyTorch | 11.613 | 1.00× | 4,128 MiB | 5 |
| `torch.compile` | 1.481 | 7.84× | 33 MiB | 6 |
| Our Triton kernel | 1.526 | 7.61× | 32 MiB | 38 |
| PyTorch SDPA (reference) | 1.495 | 7.77× | n/a | n/a |

- **Speed:** our Triton kernel is **1.71× faster than `torch.compile` at N=512**, and 3–18% slower for N ≥ 1024. Its geometric-mean speedup over naive (5.17×) is higher than `torch.compile`'s (4.90×).
- **Memory:** fusion uses about **129× less extra GPU memory**. The naive version grows as O(N²), the fused versions as O(N).
- **Roofline:**
  - Naive attention is memory-bound. Its arithmetic intensity is about 21 FLOP/byte, and its throughput stays flat at roughly 24–28 TFLOP/s.
  - Fused attention is compute-bound, with an arithmetic intensity of N/2 FLOP/byte.
  - At N=4096, our kernel reaches 180 TFLOP/s, about 58% of the A100's fp16 peak.
- **What the compiler did:** Inductor generated *no* Triton code. It recognized the attention pattern and swapped in PyTorch's own fused attention kernel.

**Conclusion:** for standard attention, a modern compiler captures almost all of the available speedup with one line of code. It does this by reusing a kernel that experts wrote, not by deriving the tiled online-softmax algorithm itself. Custom kernels still pay off for attention variants and operators that compilers and libraries don't cover.

## My contribution (Kshitij Kanade)

All authors contributed equally. My parts were:

- **Literature review:** surveyed deep learning compilers, kernel languages and auto-tuners for the background section and the taxonomy.
- **Naive PyTorch baseline:** implemented the eager-mode attention that every speedup and memory saving is measured against.
- **Results analysis:**
  - interpreted the timing, throughput and memory data
  - did the **roofline analysis**: arithmetic-intensity derivation for fused (N/2) and naive (≈d/3) attention, placement against the A100 ridge point (~153 FLOP/byte), and the explanation of why fusion moves attention from memory-bound to compute-bound
- **Tables:** prepared the paper's result tables (timing, throughput and development cost).
- **Writing:** co-wrote the paper.

## Repository contents

| File | Description |
|---|---|
| [`ECE226_Paper.pdf`](ECE226_Paper.pdf) | Final paper: *Compiler-Level Optimization and Kernel Generation: Attention Implemented Three Ways* |
| [`ECE226_Slides.pdf`](ECE226_Slides.pdf) | Final presentation slides |
| [`Final_Project_Description.pdf`](Final_Project_Description.pdf) | Course project description |
| [`A100_Benchmark_Run.pdf`](A100_Benchmark_Run.pdf) | The benchmark notebook as run on the A100: implementations, correctness checks, timings and plots |

## Tools

PyTorch 2.14.1 (CUDA 13.0), Triton 3.8.0, run on Google Colab with an NVIDIA A100-SXM4-80GB.
