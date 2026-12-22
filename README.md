# Parallel & GPU Computing Lab

## Experiment 7: Profiling and GPU Utilization

This experiment profiles a batch-based CUDA workload on an NVIDIA GeForce RTX 5060 Ti using **PyTorch Profiler, Perfetto and nvidia-smi**.

The primary objective is to identify host-to-device memory transfer bottlenecks, GPU idle gaps and kernel execution behaviour, and evaluate an optimized asynchronous pipeline that overlaps data transfers with GPU computation.

Two execution modes are compared:

1. **Baseline Mode:** Uses pageable host memory, a single default CUDA stream and blocking memory transfers.
2. **Optimized Mode:** Uses pinned host memory, separate CUDA copy and compute streams, double buffering, asynchronous transfers and CUDA event synchronization.

The experiment evaluates performance across 200 timed batches and uses profiler traces from 10 batches for detailed GPU activity analysis.

---

## Table of Contents

1. Executive Summary
2. Aim and Experiment Objectives
3. Hardware and Software Configuration
4. Baseline and Optimized Architecture
5. Implementation Details
6. Repository Structure
7. Execution Procedure
8. Execution Evidence and Perfetto Timelines
9. Experimental Results
10. GPU Utilization Analysis
11. Performance Visualizations
12. Kernel Behaviour and Bottleneck Analysis
13. Conclusion
14. Technologies Used

---

## 1. Executive Summary

This experiment investigates GPU utilization and performance optimization using asynchronous CUDA execution.

The workload processes batches of Float32 data with matrix multiplication, ReLU activation, scaling, bias addition and row-wise summation.

Each batch has dimensions of 16,384 × 1,024 and occupies approximately 67 MB.

### Workload Configuration

| Parameter | Value |
|---|---|
| Batch Dimensions | 16,384 × 1,024 |
| Data Type | Float32 |
| Data Size per Batch | 67 MB |
| Total Timed Batches | 200 |
| Repetitions | 3 |
| Profiled Batches | 10 |
| GPU | NVIDIA GeForce RTX 5060 Ti |

### Key Results

| Metric | Baseline | Optimized |
|---|---:|---:|
| Total Execution Time | 3.890 s | 1.947 s |
| Latency per Batch | 19.45 ms | 9.73 ms |
| Throughput | 51.4 batches/s | 102.7 batches/s |
| GPU Busy/Span Utilization | 43.1% | 86.3% |
| Peak GPU Utilization | 82% | 99% |
| Copy/Kernel Overlap | 0.00 ms | 38.38 ms |
| Output Checksum | 4.198830e+09 | 4.198830e+09 |

### Key Findings

- The optimized implementation achieved **2.00× end-to-end speedup**.
- Throughput increased from 51.4 to 102.7 batches per second.
- GPU busy/span utilization increased from 43.1% to 86.3%.
- Asynchronous copy and compute streams achieved 38.38 ms of concurrent execution.
- Host-to-device transfer time reduced from 115.92 ms to 49.77 ms.
- Both execution modes produced identical output checksums.

---

## 2. Aim and Experiment Objectives

### Aim

To profile a batch-based GPU workload, quantify time spent in host/device memory transfers and idle GPU gaps, and evaluate an optimized implementation that overlaps data transfers with GPU computation.

### Objectives

1. Understand GPU profiling using PyTorch Profiler.
2. Analyse CUDA kernel execution using Perfetto.
3. Monitor GPU utilization using nvidia-smi.
4. Understand pageable and pinned host memory.
5. Implement asynchronous host-to-device transfers.
6. Understand CUDA streams and event synchronization.
7. Implement double buffering for batch processing.
8. Measure GPU idle gaps and kernel execution time.
9. Compare baseline and optimized execution modes.
10. Analyse GPU utilization and throughput improvements.

---

## 3. Hardware and Software Configuration

### Hardware Configuration

| Parameter | Details |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| VRAM | Approximately 16 GB |
| GPU Architecture | NVIDIA Blackwell |
| CUDA Architecture Target | sm_120 |
| GPU Monitoring | nvidia-smi |

### Software Configuration

| Software | Purpose |
|---|---|
| Python 3.9+ | Workload implementation |
| PyTorch | GPU tensor operations |
| CUDA Runtime | GPU execution |
| PyTorch Profiler | Performance profiling |
| Perfetto UI | GPU timeline visualization |
| nvidia-smi | GPU utilization monitoring |
| Matplotlib | Performance charts |

---

## 4. Baseline and Optimized Architecture

The experiment compares two approaches to GPU batch processing.

### 4.1 Baseline Architecture

The baseline implementation uses:

- Pageable host memory.
- Single default CUDA stream.
- Blocking host-to-device transfers.
- Blocking device-to-host transfers.
- Sequential batch processing.

The operations execute sequentially, resulting in transfer-induced GPU idle gaps.

**Baseline Execution Flow**

```text
Host Batch
    |
    v
Pageable Host Memory
    |
    v
Blocking HtoD Transfer
    |
    v
GPU Computation
    |
    v
Blocking DtoH Transfer
    |
    v
Next Batch
```

### 4.2 Optimized Architecture

The optimized implementation uses:

- Pinned host memory using `pin_memory()`.
- Dedicated copy CUDA stream.
- Dedicated compute CUDA stream.
- Two device buffers for double buffering.
- Non-blocking memory transfers.
- CUDA events for synchronization.

**Optimized Execution Flow**

```text
              COPY STREAM
                  |
          Transfer Batch i+1
                  |
                  v
             Device Buffer
                  |
                  |
          COMPUTE STREAM
                  |
          Process Batch i
                  |
                  v
             GPU Kernels
                  |
                  v
              Output
```

The copy stream transfers the next batch while the compute stream processes the current batch.

CUDA events ensure that buffers are not overwritten before previous computations finish.

### 4.3 Baseline vs Optimized Comparison

| Feature | Baseline | Optimized |
|---|---|---|
| Host Memory | Pageable | Pinned |
| CUDA Streams | Single stream | Two streams |
| Buffering | Single buffer | Double buffering |
| Transfers | Blocking | Asynchronous |
| Synchronization | Implicit | CUDA Events |
| Copy/Compute Overlap | No | Yes |
| GPU Idle Gaps | Higher | Lower |

---

## 5. Implementation Details

### 5.1 GPU Workload – gpu_workload.py

The main workload is implemented in:

`src/gpu_workload.py`

The program defines the following functions:

- `make_host_batches()`
- `make_weights()`
- `compute()`
- `run_baseline()`
- `run_optimized()`

Each batch executes three repetitions of the following operations:

**Step 1: Matrix Multiplication**

\[
Y=Y\times W
\]

**Step 2: ReLU Activation**

\[
Y=\max(0,Y)
\]

**Step 3: In-place Scaling and Bias**

\[
Y=0.5Y+1.0
\]

**Step 4: Row-wise Sum Reduction**

\[
Output_i=\sum_j Y_{ij}
\]

### 5.2 Baseline Implementation

The baseline implementation performs blocking memory transfers and executes operations on the default CUDA stream.

The sequential execution introduces idle periods between data transfers and GPU computation.

### 5.3 Optimized Implementation

The optimized implementation uses pinned host memory and asynchronous CUDA streams.

The two device buffers alternate between data transfer and computation.

CUDA events are used to coordinate buffer availability.

The synchronization mechanism includes:

```python
copy_s.wait_event(freed[k])
comp_s.wait_event(copied[k])
```

These operations ensure:

- A device buffer is not overwritten while still being used.
- Computation waits until the required batch transfer completes.
- Data transfers and GPU computation can overlap.

### 5.4 Trace Analysis – analyze_trace.py

The trace analyzer is implemented in:

`src/analyze_trace.py`

It reads Chrome trace JSON events and calculates:

- GPU kernel busy time.
- Profiled execution window.
- Busy/span utilization.
- Copy/kernel overlap.
- Kernel-to-kernel idle gaps.
- Total idle gap duration.

Kernel names are also classified using name-based heuristics into compute-bound and memory-bound categories.

---

## 6. Repository Structure

```text
Experiment_7/
│
├── README.md
│
├── data/
│   ├── smi_baseline.csv
│   ├── smi_optimized.csv
│   ├── trace_baseline.json
│   └── trace_optimized.json
│
├── images/
│   ├── 01_baseline_execution.png
│   ├── 02_optimized_execution.png
│   ├── 03_trace_comparison.png
│   ├── 04_perfetto_baseline_timeline.png
│   ├── 05_perfetto_optimized_timeline.png
│   ├── performance_comparison_dashboard.png
│   ├── profiler_timeline_breakdown.png
│   ├── kernel_and_transfer_analysis.png
│   └── smi_utilization_profile.png
│
├── scripts/
│   └── generate_charts.py
│
├── src/
│   ├── analyze_trace.py
│   └── gpu_workload.py
│
└── .gitignore
```

### Source File Description

| File | Description |
|---|---|
| `src/gpu_workload.py` | Implements baseline and optimized GPU workloads. |
| `src/analyze_trace.py` | Analyses Chrome trace profiler events. |
| `scripts/generate_charts.py` | Generates GPU performance and utilization charts. |
| `data/trace_baseline.json` | Baseline profiler trace. |
| `data/trace_optimized.json` | Optimized profiler trace. |
| `data/smi_baseline.csv` | Baseline GPU telemetry data. |
| `data/smi_optimized.csv` | Optimized GPU telemetry data. |
| `images/` | Contains execution screenshots, Perfetto timelines and performance graphs. |

---

## 7. Execution Procedure

### Step 1: Verify Python Installation

```powershell
python --version
```

### Step 2: Verify NVIDIA GPU

```powershell
nvidia-smi
```

### Step 3: Verify CUDA-enabled PyTorch

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

### Step 4: Run Baseline Mode

Start GPU telemetry collection in Terminal 1:

```powershell
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv
```

Run the baseline workload in Terminal 2:

```powershell
python gpu_workload.py --mode baseline --profile
```

### Step 5: Run Optimized Mode

Start GPU telemetry collection:

```powershell
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv
```

Run the optimized workload:

```powershell
python gpu_workload.py --mode optimized --profile
```

### Step 6: Analyse Profiler Traces

```powershell
python analyze_trace.py trace_baseline.json trace_optimized.json
```

### Step 7: Generate Performance Charts

```powershell
python scripts/generate_charts.py
```

### Step 8: Visualize Using Perfetto

Open:

https://ui.perfetto.dev/

Import the following trace files:

- `trace_baseline.json`
- `trace_optimized.json`

Compare the CUDA streams, memory transfers, kernel execution and idle gaps.

---

## 8. Execution Evidence and Perfetto Timelines

### 8.1 Baseline Execution

The baseline workload processes 200 batches in 3.890 seconds.

Average latency is 19.45 ms per batch, with a throughput of 51.4 batches per second.

Pageable host-to-device transfers introduce significant execution overhead.

![Baseline Execution Output](images/01_baseline_execution.png)

### 8.2 Optimized Execution

The optimized workload processes 200 batches in 1.947 seconds.

Average latency decreases to 9.73 ms per batch, and throughput increases to 102.7 batches per second.

Pinned memory and asynchronous CUDA streams reduce transfer-induced idle time.

![Optimized Execution Output](images/02_optimized_execution.png)

### 8.3 Trace Analyzer Comparison

The trace analyzer compares the baseline and optimized profiler traces.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Profiled Window | 219.46 ms | 109.26 ms |
| GPU Busy/Span | 43.1% | 86.3% |
| Copy/Kernel Overlap | 0.00 ms | 38.38 ms |
| Idle Gap Duration | 109.13 ms | 1.67 ms |

![Trace Comparison Output](images/03_trace_comparison.png)

### 8.4 Baseline Perfetto Timeline

In baseline mode, all transfers and kernels execute sequentially on a single CUDA stream.

Blocking pageable memory transfers create large idle gaps between compute operations.

![Baseline Perfetto Timeline](images/04_perfetto_baseline_timeline.png)

### 8.5 Optimized Perfetto Timeline

The optimized implementation uses:

- Copy Stream: Stream 29.
- Compute Stream: Stream 33.

Pinned memory copies execute asynchronously while GPU kernels process previously transferred batches.

![Optimized Perfetto Timeline](images/05_perfetto_optimized_timeline.png)

---

## 9. Experimental Results

### 9.1 200-Batch Timed Workload Summary

| Metric | Baseline | Optimized | Improvement |
|---|---:|---:|---:|
| Total Time | 3.890 s | 1.947 s | 2.00× faster |
| Latency per Batch | 19.45 ms | 9.73 ms | 50% reduction |
| Throughput | 51.4 batches/s | 102.7 batches/s | 99.8% increase |
| Output Checksum | 4.198830e+09 | 4.198830e+09 | Exact match |

### 9.2 Profiler Trace Metrics

The following measurements are obtained from 10 profiled batches.

| Profiler Metric | Baseline | Optimized |
|---|---:|---:|
| Profiled Window | 219.46 ms | 109.26 ms |
| Kernel Busy Time | 94.48 ms | 94.33 ms |
| Kernel Busy/Window | 43.1% | 86.3% |
| Copy Busy Time | 115.98 ms | 49.92 ms |
| Copy/Kernel Overlap | 0.00 ms | 38.38 ms |
| Idle Gaps > 50 µs | 9 | 9 |
| Total Idle Gap Duration | 109.13 ms | 1.67 ms |
| GPU Kernel Events | 130 | 130 |
| GPU Memory-Copy Events | 20 | 20 |

### 9.3 Host-to-Device Transfer Comparison

| Metric | Baseline | Optimized |
|---|---:|---:|
| Memory Type | Pageable | Pinned |
| HtoD Transfer Time | 115.92 ms | 49.77 ms |
| Transfer Improvement | — | 2.33× faster |

Pinned host memory reduces transfer overhead by allowing more efficient direct DMA transfers.

### 9.4 nvidia-smi Telemetry Results

GPU telemetry was sampled at 100 ms intervals.

| Telemetry Metric | Baseline | Optimized |
|---|---:|---:|
| Total Samples | 413 | 183 |
| Full-Capture Mean Utilization | 7.44% | 10.41% |
| Peak GPU Utilization | 82% | 99% |
| Peak VRAM Used | 1827 MiB | 2087 MiB |

The optimized implementation reaches higher peak GPU utilization while using additional VRAM for double buffering.

---

## 10. GPU Utilization and Performance Visualizations

### 10.1 Performance Comparison Dashboard

The dashboard compares baseline and optimized execution, throughput, latency and GPU utilization.

![Performance Comparison Dashboard](images/performance_comparison_dashboard.png)

### 10.2 Profiler Timeline Breakdown

This visualization illustrates kernel execution, memory transfers and the reduction in GPU idle gaps.

![Profiler Timeline Breakdown](images/profiler_timeline_breakdown.png)

### 10.3 Kernel and Transfer Analysis

This chart compares compute operations and memory transfer durations between the two execution modes.

![Kernel and Transfer Analysis](images/kernel_and_transfer_analysis.png)

### 10.4 GPU Utilization Profile

The utilization profile presents GPU activity captured through nvidia-smi during baseline and optimized execution.

![nvidia-smi Utilization Profile](images/smi_utilization_profile.png)

---

## 11. Kernel Behaviour and Bottleneck Analysis

### 11.1 Transfer-Induced GPU Idle Gaps

In baseline mode, the GPU kernel busy time is 94.48 ms, while the total profiled window is 219.46 ms.

Blocking memory transfers create 109.13 ms of idle gaps exceeding 50 microseconds.

The optimized implementation reduces the total idle gap duration to 1.67 ms.

This represents a 98.5% reduction in idle gap time.

### 11.2 Pageable vs Pinned Host Memory

Pageable host memory requires additional staging by the CUDA driver before data can be transferred to the GPU.

Pinned memory allows more efficient direct DMA transfers.

The experiment records:

- Pageable HtoD transfer: 115.92 ms.
- Pinned HtoD transfer: 49.77 ms.

Pinned memory provides approximately 2.33× faster host-to-device transfers in the measured profiler window.

### 11.3 Compute-Bound and Memory-Bound Kernels

Across 10 profiled batches, the experiment records 130 GPU kernel launches.

The matrix multiplication kernel:

`cutlass_80_simt_sgemm_128x128_8x4_nn`

accounts for approximately 62.59 ms in baseline and 61.86 ms in optimized execution.

It represents the compute-intensive portion of the workload.

The remaining element-wise operations and row-wise reductions have lower arithmetic intensity and are more memory-bandwidth-sensitive.

Kernel classification in the trace analyzer uses kernel-name heuristics rather than a full hardware roofline analysis.

### 11.4 Profiler Utilization vs nvidia-smi Utilization

PyTorch Profiler and Perfetto measure GPU activity within the captured execution window.

The reported busy/span utilization is:

- Baseline: 43.1%.
- Optimized: 86.3%.

In contrast, nvidia-smi samples overall board utilization at 100 ms intervals, including Python startup and idle periods.

Therefore, full-capture average utilization and active profiler-window utilization measure different things.

### 11.5 Double Buffering

Double buffering allows one buffer to be used for GPU computation while the next batch is transferred into another buffer.

This reduces unnecessary waiting between consecutive batches.

The optimized implementation uses CUDA events to ensure correct synchronization and prevent premature buffer reuse.

---

## 12. Conclusion

This experiment demonstrates how GPU profiling and asynchronous execution techniques can improve GPU utilization and workload throughput.

The major conclusions are:

1. Baseline execution completed 200 batches in 3.890 seconds.
2. Optimized execution reduced total time to 1.947 seconds.
3. End-to-end workload speedup reached 2.00×.
4. Throughput increased from 51.4 to 102.7 batches per second.
5. GPU busy/span utilization increased from 43.1% to 86.3%.
6. Asynchronous copy and compute streams achieved 38.38 ms of overlapping execution.
7. Idle gap duration reduced by 98.5%.
8. Pinned memory improved host-to-device transfer performance by approximately 2.33×.
9. Output checksums matched between baseline and optimized executions.
10. GPU peak utilization increased from 82% to 99%.

The experiment highlights the importance of memory optimization, CUDA streams, asynchronous transfers and double buffering in achieving efficient GPU execution.

---

## 13. Technologies Used

- Python
- PyTorch
- CUDA
- CUDA Streams
- CUDA Events
- Pinned Host Memory
- Double Buffering
- PyTorch Profiler
- Perfetto
- nvidia-smi
- Matplotlib
- NVIDIA GeForce RTX 5060 Ti
- Git
- GitHub

---

**Course:** Parallel and GPU Computing Lab

**Experiment Number:** 7

**Experiment Title:** Profiling and GPU Utilization

**GPU:** NVIDIA GeForce RTX 5060 Ti

**Total Timed Batches:** 200

**Profiled Batches:** 10

**End-to-End Speedup:** 2.00×

**Optimized GPU Busy/Span:** 86.3%

**Copy/Kernel Overlap:** 38.38 ms

**Output Verification:** Exact Checksum Match
