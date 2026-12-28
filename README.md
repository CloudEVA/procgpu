# procgpu

Per-process GPU usage on Windows: each process's share of every GPU's engines and its GPU memory, with CPU time, memory and I/O.

64-bit Windows only.

```sh
cargo add procgpu
```

```rust
use std::{thread, time::Duration};

let mut sampler = procgpu::Sampler::new();
sampler.sample(); // first call: nothing to compare with yet
thread::sleep(Duration::from_secs(1));
let sample = sampler.sample();

let mut users: Vec<_> = sample
    .processes
    .iter()
    .filter_map(|process| {
        // engines are sorted busiest first
        let busiest = process.engines.as_ref()?.first()?;
        Some((busiest, process))
    })
    .collect();
users.sort_by(|a, b| b.0.busiest_pct.total_cmp(&a.0.busiest_pct));
for (engine, process) in users {
    println!("{:5.1} % {} {} (pid {})", engine.busiest_pct, engine.kind, process.name, process.pid);
}
for (source, why) in sample.sources.failed() {
    eprintln!("{source}: {why}");
}
```

Example output, with invented process names:

```text
 64.2 % 3D game.exe (pid 4312)
 12.5 % Video Decode player.exe (pid 9120)
  2.3 % 3D dwm.exe (pid 1480)
```

Engine usage, CPU time and I/O are measured between two calls. Memory is read at the time of the call. Processes are sorted by pid. Engines of the same kind on one GPU are reported together: `busy` is their combined running time, and `busiest_pct` is the share of the interval the busiest one was running. Two engines that each run for 0.5 s of a 1 s interval give a `busy` of 1 s and a `busiest_pct` of 50%.

## Limits

### Requirements

- **Elevation** is not needed for normal sampling, and no other process is opened. A source that could not be read is in `sources` with its error.
- **GPU counters** need Windows 10 version 1709 or later and a WDDM 2.0 or later driver. Without them there is no engine or GPU memory usage.
- **NVIDIA** temperature, fan speed and power need the `nvidia` feature and the driver's `nvml.dll` in `System32`. The DLL is not loaded from anywhere else.

### GPUs

- **Skipped counters**: a new engine counter is not used if its value is negative or larger than the interval, because Windows does not always start it at zero. A known counter that was missing from the previous call is not used either, because its difference spans more than the interval. Both are counted in `left_out` and used from the next call on.
- **GPU memory** that processes share is counted in each of them, so the per-process values can add up to more than the GPU's own.
- **Software and display-only adapters** are skipped, because there is no GPU behind them. Until the adapter list and the adapter's own query have succeeded, one can still be listed, without a name, because its type is not known. Compute-only devices such as NPUs are listed as GPUs.
- **A removed GPU** stays listed for up to ten minutes, without usage, if another GPU remains, because the GPU list is only read again after that time.

### Processes and CPU time

- **Short-lived processes**: a process that starts and exits between two calls never appears. What a process used between the last call that saw it and its exit is not known.
- **`unlisted`**: GPU usage can belong to a pid that is not in the process list. Either the process started after the list was read, or the list failed.
- **Undocumented fields**: Windows only partly documents the process list. Creation time, CPU time, cycles, private working set and I/O come from fields marked as reserved. If a Windows release moves them, these values will be wrong, because the offsets are not checked at run time.
- **I/O** covers files, pipes and devices together, because Windows keeps one count for all of them.
- **Machine CPU time** is `None` on a PC with more than one processor group, such as one with more than 64 logical processors, because Windows only reports it for the calling thread's group.

## License

Licensed under either of MIT or Apache-2.0.
