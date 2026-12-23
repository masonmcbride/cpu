# Memory Atlas · M4 Pro

[Open the UInt32 cache diagram](web/index.html#sum) · [Open the transformer replay](web/index.html) · [Watch the CPU recording](qkv-replay.mp4) · [Read the transformer kernel](transformer.c)

[![Memory-controller, fabric and L1 data measurements during attention](web/preview.png)](qkv-replay.mp4)

## Watch the M4 Pro capture

Open `web/index.html` locally in a recent browser. Keep the files in `web/` together. The offline replay has no network dependencies. It replaces virtual addresses with offsets from each allocation and omits process IDs.

1. **Prefill** follows 4,096 input tokens through a blocked causal self-attention layer. **Decode** follows one more token. Its query reads the cached keys and values for all 4,097 positions. Use **Scores**, then step right twice to see the scores become exponential weights and mix the values.
2. **Inspect score** pauses on a decode score. Choose a head, key block and one of 128 components. Each pair of bit rows shows two captured FP32 values. The inspector calculates a reference dot product and compares it to the score sampled in the kernel. **Show this tile** returns to the same operation.
3. In **Pages**, select a grid cell to see its matrix coordinates, byte range and last residency sample. Page numbers start at zero within each mapping. Square brackets in the right panel show the first row and column of the current tile. **Model** opens the optional illustration with an 8 × 32 element lens.
4. Space toggles playback. Left and right step by event. **F** expands the diagram. **Guided** stretches short stages, holds the first score, weight and mix, then samples the fast sweep eight times per second. Numeric playback speeds follow producer timestamps. The scrubber and clock always use recorded events and time. Playback holds the final residual so you can step through verification and releases.

## Capture a fresh run

On the 12-core M4 Pro with Python 3.9+ and Xcode 16.4, double-click `Launch.command` or run from the repository root

```sh
python3 -B M4-Memory-HUD/hud.py
```

The browser opens a local tab and starts QKV using the CPU and Accelerate. Keep the terminal open. Ctrl+C stops the collector. Use `--no-open` to start idle and print a local URL. Select a prompt size, model width and tile size to rerun. **Paced** inserts deliberate delays into the kernel. Pausing the browser leaves the kernel running. **Live** returns to the latest event. **Clear** discards the trace.

### Hardware view

**Hardware** is the default for QKV. The top rectangle compares the matrix payload with installed RAM by area. Each division is 1 GiB on this 24 GiB Mac. The second strip expands the matrix share to full width. Both pack matrices in allocation order for size comparison. Select a segment or a buffer in the sidebar to see the virtual base or recorded offset. A selected matrix can be smaller than a pixel, as happens with the 64 KiB S buffer.

| Display | Measurement | Scope |
| --- | --- | --- |
| Controller and fabric | [traffic.h](traffic.h) reads the IOReport PMP channels DCS BW and AF BW for EACC0, PACC0 and PACC1 | All processes on each cluster |
| CPU percentages | Changes in Mach processor busy ticks over the same window | System-wide, per logical core |
| Caller outline | The calling thread’s CPU immediately after each compute tile | One instant, excluding other library threads |
| L1D events | [counters.py](counters.py) uses [Apple Instruments CPU Counters](https://developer.apple.com/videos/play/wwdc2025/308/) to sample retired load misses, retired store misses and dirty writebacks | Only the launched process, including its tracing and library work |
| L1D and L2 bars | Cache capacities reported by macOS. Each level uses a separate scale | Per core for L1D, per cluster for L2 |

The controller and fabric both report bandwidth histograms. Each bar shows the fraction of observations in a band labeled 1 through 32 GB/s. P90 is the label of the first band reaching 90% of the observations. The highest band may saturate. These values cannot be converted to exact byte counts. Arrows indicate direction only. Do not sum DCS and AF. Traffic from a single request can appear at both points. [IOReport channel layouts](https://github.com/kennss/SiliconScope/blob/main/docs/ioreport-channels.md) vary by Mac and OS. The app checks the expected labels on this M4 Pro. Missing readings appear as dashes.

The collector makes a temporary copy of Xcode’s CPU Counters template. It requests `L1D_CACHE_MISS_LD_NONSPEC`, `L1D_CACHE_MISS_ST_NONSPEC` and `L1D_CACHE_WRITEBACK` at 1 ms sampling intervals. The profiled child waits until Instruments is ready or times out. Instruments exports the counters after computation, even when **Keep live** leaves the process mapped. The HUD checks the target PID and event names. It aligns samples to the hardware intervals using the recording start time to millisecond precision. A sample can include adjacent operations. No individual event is attributed to a matrix. The counts are sums of exported samples, with no extrapolation to unobserved intervals. During the hold, L1D shows totals over the measured process interval while the system histograms keep updating. During replay it shows the latest completed interval. Hover a core to inspect its counts.

The template format and IOReport interfaces are OS-specific. If Instruments cannot start, the run continues with the other measurements. An unprofiled run can still emit controller and fabric data. The app retains only aggregate L1 counts in the portable trace. The temporary Instruments recording is removed when the live run ends. Neither SLC traffic, L2 transactions, physical package selection nor cache-line contents are measured.

### Inspect live memory

**Pages** shows the virtual mappings. [pages.h](pages.h) reserves independent private anonymous mappings for the eight matrices. It queries the Mac’s installed memory and page size. It uses [macOS mincore](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/mincore.2.html) to sample the resident bit of each page without reading the data. The kernel checks between tiles, normally at intervals of about 25 ms with additional scans at stage boundaries. One pass through the mappings takes time. The latest scan can lag the displayed operation, and brief changes between scans are invisible.

**Paced** is on initially to make the live writes easier to follow. Deselect it to remove the deliberate sleeps. Both modes include measurement overhead. **Keep live** leaves the mappings allocated after computation, checks them every half second and automatically unmaps them after five minutes. **Release** ends the hold immediately. The main bar drops to zero after release. **Live** returns from a historical selection to the current process. The recorded file and video always show historical data.

- The top bar compares resident bytes for these eight mappings to the machine’s installed RAM. The space outside that fraction includes other uses of memory. It does not indicate free RAM.
- Each cell corresponds to one virtual page within a matrix. Color identifies a resident page and dark gray denotes a nonresident one. White marks pages touched by the declared tile region. Gold marks the selected page. A missing or failed query appears as unknown. Live rows sort by virtual base address with gaps omitted. The offline version uses registration order and offsets for privacy.
- On the recorded 24 GiB Mac, the 256.109375 MiB payload uses 16,394 pages of 16 KiB each. Six mappings each end with 8 KiB of unused space in the last page. The initial scan found zero resident pages. All were resident at the final scan, representing 256.15625 MiB or 1.042% of installed memory.
- [macOS controls page placement](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/ManagingMemory/Articles/AboutMemory.html). The kernel controls virtual layout, alignment and access order. These APIs expose neither a physical DRAM package selector nor a way to observe the controller routing a particular access. A resident page can have data in CPU caches. The software KV cache is also distinct from hardware caches.

## Where the memory goes

[transformer.c](transformer.c) runs one attention sublayer with deterministic synthetic inputs and weights. It accepts the final input embedding as data. It has no vocabulary sampler, feed-forward network or language model checkpoint.

| Allocation | Default shape in FP32 | Purpose |
| --- | --- | --- |
| X | 4,097 × 2,048 | Input including the supplied decode row |
| W | 8,192 × 2,048 | Four stacked square projections for Q, K, V and output |
| Q | 4,097 × 2,048 | Queries for 16 heads, 128 columns each |
| K, V | Each 4,097 × 2,048 | Persistent keys and values, with one extra row each for decode |
| S | 128 × 128 | Reused scores and exponential weights for one head |
| A, Y | Each 4,097 × 2,048 | Attention accumulators and projected residual output |

The eight registered buffers total **256.11 MiB**. The prompt occupies 64 MiB of K and V together. The small score tile uses 64 KiB. The model width can be increased to 4,096, bringing the default prompt and block configuration to about 640 MiB. Library packing, stack variables, page tables and tracing overhead sit outside these numbers.

- **Project.** A block of X multiplies 512 columns of a weight matrix at a time. The layer writes Q, K and V into separate row-major arrays. The last row of Q, K and V stays reserved until decode.
- **Attend.** Each head takes 128 columns of Q and computes `S = Q × Kᵀ / √128`. Future positions are masked. The online softmax keeps a per-row maximum and denominator, rescales past contributions to A and overwrites S with exponentials. The layer accumulates `S × V` into A and divides by the denominator after the last block.
- **Finish.** The output projection mixes the heads and adds the input, `Y = A × Wo + X`. Decode repeats the projections for only the new row. The earlier K and V arrays stay allocated and each head scans them again. The software KV cache has no guaranteed residence in a particular hardware cache.

For each compute tile the code records a start time, declared rectangles and the first output float with an end time. The checks and vector readback run after both passes. Q and K stay unchanged after projection. The inspector uses their original 32-bit encodings for the first score of every decode tile. The recorded run has 28,017 tile samples and 528 inspectable scores. Validation checks 480 sampled projection, attention and residual values against double-precision calculations.

**Rates** count each declared read and write once per tile, counting RW both ways, divided by the traced pass duration. Hover a pass button for bytes per second. Rates include tracing overhead and omit initialization, verification and vector export. The clock cannot resolve sub-microsecond operations. Neither the animation nor the logical byte counts establish cache hit rates or DRAM bandwidth.

## Other CPU kernels

- **UInt32 sum** opens the [cache-line replay](web/index.html#sum). For a fresh trace from the repository root, run `python3 -B M4-Memory-HUD/hud.py --sum`.
- **GEMM** and **Attention** retain the archive’s matrix multiply and single-head attention examples. Run them from the local launcher.


## Follow one integer through the M4 Pro

Choose **UInt32 sum → Cache lines**. Each row represents one worker’s 8 KiB slice of a 96 KiB allocation. The 64 cells group consecutive addresses into 128-byte lines. The colors identify the last completed job on each worker at the cursor. White marks the line containing four captured words. A worker may already be overwriting an earlier job’s bytes. The map shows the footprint at job completion and makes no claim about cache residency.

| Path | Store and check | Load to sum | Active scratch |
| --- | --- | --- | --- |
| NEON | 32 words in groups of eight | Same batch, a separate read | 64 lines |
| Packed + NEON | 64 words | Previous batch from the opposite slot | 4 lines |
| SME2 | 256 words | Four batches behind the write pointer | 64 lines |

Select **Replay batches** to step through the final tile. Gold marks store and verification addresses. Teal marks the sum reads. Select a cell to inspect the calculated word range in it. The display reconstructs the fill, wrap and drain from the loop bounds. It groups operations by batch and uses illustrative timing. **Last store** and **Last load** reveal how long each path keeps working after it finishes generating values.

In **Follow word**, pick one of the four highlighted words. The arrows connect the generator to an aligned address and then to two independent loads. Bits run from most to least significant. **Sum** reconstructs the contribution from the captured operands. **Publish** writes the subtotal to a separate 32 KiB array. **Merge** shows a prefix computed exactly from recorded job totals in the order the main thread reads them after all workers join.

The [99-line benchmark](../bench/sum_u32_m4.c) runs unchanged for one warm-up and seven fresh uninstrumented timings. Useful throughput counts 2³⁴ bytes once per run. The [diagnostic build](sum_trace.py) records four adjacent operands at the store, verification load, sum load and final readback for each job. It checks every active word before the worker reuses the slice. Instruction widths and register labels follow the audited Apple Clang 17 `-O3` executable. Diagnostic taps can change register allocation and split load pairs. Their extra traffic is excluded from the buffer diagram.

**L1 data events** sums Instruments samples for this diagnostic process across its measured interval, including tracing. Select the entry CPU to filter all those samples to one core. A worker can migrate after entry. Missing samples display a dash. L1D and L2 numbers are capacities from macOS. A pending store can supply a load. Neither the counters nor the readback identify where a particular word was served, which lines were resident, or which DRAM chips were involved. **Chip model** retains the original illustrative routes.

## Bring your own C or C++ kernel

Keep the viewer open. In a second Terminal in the same extracted folder run

```sh
cc -O2 custom.c -o custom
./custom
```

Here `-O2` enables compiler optimizations and `-o custom` names the output executable. The example adds scaled features to a residual buffer with padded rows. It intentionally waits 20 ms per tile. It demonstrates how a program launched outside the viewer appears on the same board.

Include `hud.h` in the C or C++ source file that owns the loop. Start one trace from one thread, register each flat typed pointer after allocation, and mark the region immediately before the corresponding computation. For contiguous row-major arrays the leading dimension is the number of columns. For padded arrays pass the actual row stride in **elements**. A typical square GEMM looks like this, assuming A, B and C have already been allocated, C is zeroed and n is divisible by b.

```c
hud_begin("my_gemm");
HUD_MATRIX(A, n, n, n);
HUD_MATRIX(B, n, n, n);
HUD_MATRIX(C, n, n, n);
for (int i = 0; i < n; i += b)
  for (int j = 0; j < n; j += b)
    for (int k = 0; k < n; k += b) {
      HUD_STEP("multiply", HUD_TILE(A, R,  i, k, b, b),
                           HUD_TILE(B, R,  k, j, b, b),
                           HUD_TILE(C, RW, i, j, b, b));
      multiply_block(A, B, C, n, i, j, k, b);  // Your implementation
    }
HUD_RELEASE(A);
HUD_RELEASE(B);
HUD_RELEASE(C);
hud_end();
```

The macros stringify the pointer identifier, so renaming it changes its label. Each HUD_TILE argument after the name and operation is a starting row, starting column, row count and column count. Operations are R, W and RW. The release marker ends tracking. Your code remains responsible for freeing the storage. Use hud_matrix and hud_rect for explicit names as shown in kernels.c. hud_begin returns zero if the viewer is unavailable. The tracing functions then become no-ops.

## Python arrays

The optional adapter uses the Python standard library. The following example additionally assumes NumPy is installed. Run this from the extracted folder with the viewer open.

```python
import numpy as np
from hud_trace import Trace

features = np.ones((1024, 768), dtype=np.float32)
residual = np.zeros_like(features)
with Trace("add") as tr:
    tr.matrix("features", features)
    tr.matrix("residual", residual)
    for i in range(0, 1024, 64):
        tr.step("add", ("features","R",i,0,64,768),
                       ("residual","RW",i,0,64,768))
        residual[i:i+64] += features[i:i+64]
    tr.release("features")
    tr.release("residual")
```

Use CPU arrays with contiguous columns, positive row strides and stable addresses. Python names are explicit. The adapter sends metadata only. A single call into a library such as BLAS only reveals the regions you instrument around it. For its internal tiles you need instrumentation inside that implementation.

## What the lights mean

- **Producer data.** Names, PID, monotonic timestamps in microseconds, virtual base pointers, shape, stride and item size come from the instrumented program. Row and column ranges are half-open. A cell's first byte is `base + (row * ld + column) * item_size`. The viewer trusts your regions. Each tile describes the intended region at a call boundary. Individual loads inside a library are hidden. Demo checksums and numerical probes run outside the main multiply or attention loop. Some setup and verification operations are grouped or omitted.
- **Model · Fit buffers.** Each matrix receives a band sized approximately by its payload. The 64 × 96 cells per package aggregate element ranges. Dark gaps within a band indicate ranges assigned to other packages in the model. A bright tile can span several packages. The lens provides element-level detail.
- **Model · 24 GiB.** Each of the four modeled packages contains 6,144 squares of 1 MiB each. Payload bytes are counted by lane, skipping row padding, and compacted in registration order for display. Multiple small allocations can share a square. Hover to see the breakdown. The packages are a visualization of registered data only. Dark space says nothing about available system memory.
- **Assumptions.** The original diagram, four packages, cache positions and wires are illustrative. The model assigns a byte at virtual address v to lane `floor(v / 128) % 4`. It highlights a representative path into one example core cluster. Its L1D tags identify the operands of the current operation. Pulse direction represents logical reads and writes. DRAM banks, physical addresses, store forwarding, cache hits and evictions, physical registers and transistor switching remain unobserved. Timing includes instrumentation and any optional waits. Do not use it as a throughput benchmark.
- **Scope.** One producer and one emitting thread at a time, up to eight named buffers, one rectangle per buffer per event. Use short ASCII identifiers without commas or spaces. Keep event records under 2,048 bytes. Traces are limited to 64 MiB on the server and 350,000 events in the viewer. Large or very frequent traces can slow a kernel. The display follows the newest event per refresh. Replay can recover intermediate recorded events. Starting another producer replaces the previous capture.

## Local operation and tests

The web interface and producer stream bind to loopback on temporary ports. The launcher writes a private endpoint file under ~/.m4-hud and removes it on normal exit. Keep the local URL private because traces include virtual addresses. Close the browser tab when finished. The launcher builds the kernels in a temporary directory. It does not install packages or inspect uninstrumented processes.

From this folder, run the following checks. They use temporary home directories.

- `PYTHONDONTWRITEBYTECODE=1 python3 tests/smoke.py` exercises both original demos, a padded C producer and the Python adapter.
- `python3 -B tests/trace.py` runs two transformer sizes, validates the mappings, page samples, live hold, release, declared regions and K/V scans, recomputes the decode scores from the captured bits and checks the benchmark samples. It requires the M4 Pro setup. Adding `--record` profiles the full paced transformer and diagnostic sum, checks L1 samples and replaces the address-scrubbed captures. Recording requires the Xcode 16 CPU Counters template.
