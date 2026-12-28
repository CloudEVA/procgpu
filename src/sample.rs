use std::time::{Duration, SystemTime};

use crate::error::Error;
#[cfg(feature = "nvidia")]
use crate::gpu::NvidiaGpu;
use crate::gpu::{EngineUse, Gpu, GpuMemory};

/// The result of one [`Sampler::sample`](crate::Sampler::sample) call.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Sample {
    /// Time from the previous successful process list to this one. `None` if either is missing.
    pub interval: Option<Duration>,
    /// Same as `interval`, for the engine counters.
    pub gpu_interval: Option<Duration>,
    /// Sorted by pid, without the idle process.
    pub processes: Vec<Process>,
    /// Processes in the previous list that are gone from this one. Each is reported once.
    pub ended: Vec<Ended>,
    pub unlisted: Vec<Unlisted>,
    pub machine: Option<Machine>,
    pub gpus: Vec<Gpu>,
    #[cfg(feature = "nvidia")]
    pub nvidia: Vec<NvidiaGpu>,
    /// GPU counters that could not be used: the name was not recognized, the value was invalid, or it may
    /// include use from before this interval. Always 0 on the first call. Counters of skipped adapters
    /// (software or display-only) are not included.
    pub left_out: u32,
    pub sources: Sources,
}

/// Identified by `pid` and `created` together, because Windows reuses pids.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Process {
    pub pid: u32,
    pub created: SystemTime,
    /// Image file name.
    pub name: String,
    /// 0 for the System process. The parent may have exited and its pid been reused by a process `created`
    /// later than this one.
    pub parent_pid: u32,
    pub session: u32,
    /// Since the previous list, or since the process started if that was later. `None` when there is no
    /// previous list, or when a counter went backwards.
    pub used: Option<Usage>,
    /// Since the process started.
    pub total: Usage,
    pub memory: Memory,
    /// Busiest first. Empty when no use was counted. Counters that could not be used appear only in
    /// [`Sample::left_out`]. `None` when not measured, as on the first call or when [`Sources::engines`]
    /// failed.
    pub engines: Option<Vec<EngineUse>>,
    /// One entry per GPU for which Windows reports this process's memory, even if it is 0. Empty when there
    /// is none, `None` when [`Sources::gpu_memory`] failed.
    pub gpu_memory: Option<Vec<GpuMemory>>,
}

/// CPU time is summed over all threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Usage {
    pub kernel: Duration,
    pub user: Duration,
    /// Exact, unlike `kernel` and `user`, which advance in clock ticks.
    pub cycles: u64,
    /// Files, pipes and devices combined.
    pub read_bytes: u64,
    pub written_bytes: u64,
}

/// In bytes, at the time of the call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Memory {
    pub working_set: u64,
    /// The part not shared with other processes, shown as "Memory" in Task Manager.
    pub private_working_set: u64,
    /// Shown as "Commit size" in Task Manager.
    pub commit: u64,
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Ended {
    pub pid: u32,
    pub created: SystemTime,
    pub name: String,
    /// As of the last list that had the process. Usage after that is not known.
    pub total: Usage,
}

/// GPU usage of a pid that is not in [`Sample::processes`]: the process started after the list was read, or
/// the list failed. While the list fails, a reused pid cannot be told apart from its previous process.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Unlisted {
    pub pid: u32,
    pub engines: Option<Vec<EngineUse>>,
    pub gpu_memory: Option<Vec<GpuMemory>>,
}

/// Memory values are in bytes, at the time of the call.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Machine {
    /// Logical processors.
    pub processors: u32,
    /// `None` when there is no earlier reading to compare with, when a time went backwards, or with more than
    /// one processor group.
    pub time: Option<ProcessorTime>,
    pub memory_total: u64,
    pub memory_available: u64,
    pub commit: u64,
    pub commit_limit: u64,
}

/// Since the previous reading, summed over all logical processors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProcessorTime {
    pub idle: Duration,
    /// Excludes `idle`. Includes interrupt time, which is not part of any process.
    pub kernel: Duration,
    pub user: Duration,
}

/// Whether each source could be read. A failed source is retried after 5 s, then after twice the previous
/// wait, up to 5 min, and keeps its last error until then. Counters without data are read again at the next
/// call, and a missing GPU is looked for again after a minute. If one of several GPUs fails, its error is in
/// `gpus` or `nvidia` and the others are still in the sample. An NVIDIA GPU that fails while others answer
/// is retried at every call.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Sources {
    pub processes: Result<(), Error>,
    pub machine: Result<(), Error>,
    pub engines: Result<(), Error>,
    pub gpu_memory: Result<(), Error>,
    pub gpus: Result<(), Error>,
    #[cfg(feature = "nvidia")]
    pub nvidia: Result<(), Error>,
}

impl Sources {
    /// The name and error of each source that failed.
    pub fn failed(&self) -> impl Iterator<Item = (&'static str, &Error)> {
        [
            ("processes", &self.processes),
            ("machine", &self.machine),
            ("GPU engines", &self.engines),
            ("GPU memory", &self.gpu_memory),
            ("GPUs", &self.gpus),
            #[cfg(feature = "nvidia")]
            ("NVIDIA sensors", &self.nvidia),
        ]
        .into_iter()
        .filter_map(|(source, answer)| Some((source, answer.as_ref().err()?)))
    }
}
