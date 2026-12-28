use std::time::Instant;

use windows_sys::core::PCWSTR;

use crate::engines::EngineReading;
use crate::error::{Error, Result};
use crate::history::{History, Readings};
use crate::read::counters::{self, Query};
use crate::read::gpus::GpuList;
use crate::read::machine;
#[cfg(feature = "nvidia")]
use crate::read::nvidia::Nvidia;
use crate::read::process_list::ProcessList;
use crate::retry::Retry;
use crate::sample::Sample;

/// Keeps the previous readings to compare with. Starts no threads: the caller decides when to sample.
#[derive(Default)]
pub struct Sampler {
    history: History,
    gpus: GpuList,
    processes: ProcessList,
    process_retry: Retry,
    machine_retry: Retry,
    engines: Option<Query>,
    engine_retry: Retry,
    memory: Option<Query>,
    memory_retry: Retry,
    #[cfg(feature = "nvidia")]
    nvidia: Nvidia,
    #[cfg(feature = "nvidia")]
    nvidia_retry: Retry,
}

impl Sampler {
    /// Opens nothing until the first call to [`sample`](Self::sample).
    pub fn new() -> Self {
        Self::default()
    }

    /// Measures usage since the previous call. The first call opens the sources and has nothing to compare
    /// with. A source that fails is reported in [`Sample::sources`], and the others are still read.
    pub fn sample(&mut self) -> Sample {
        let now = Instant::now();
        let listed = self.gpus.refresh(now);
        let gpu = needs_gpu(&listed, self.gpus.has_gpu());
        // processes first: the counters only give a pid, and the list says which process has it
        let sample = self.history.sample(Readings {
            adapters: &self.gpus.adapters,
            gpus: listed,
            processes: self.process_retry.attempt(now, || self.processes.read()),
            machine: self.machine_retry.attempt(now, machine::read),
            engines: gpu.clone().and_then(|()| {
                self.engine_retry.attempt(now, || {
                    ask(&mut self.engines, &counters::ENGINES, |query, at| {
                        Ok(EngineReading { at, counted: query.counted(0)? })
                    })
                })
            }),
            memory: gpu.and_then(|()| {
                self.memory_retry.attempt(now, || {
                    ask(&mut self.memory, &counters::MEMORY, |query, _| {
                        Ok([query.counted(0)?, query.counted(1)?, query.counted(2)?, query.counted(3)?])
                    })
                })
            }),
            #[cfg(feature = "nvidia")]
            nvidia: self.nvidia_retry.attempt(now, || self.nvidia.read(&self.gpus.adapters)),
        });
        self.gpus.lacks_one =
            sample.gpus.iter().any(|gpu| self.gpus.adapters.iter().all(|adapter| adapter.luid != gpu.luid));
        sample
    }
}

// a PC without a GPU can still have the counters, but they are empty
fn needs_gpu(listed: &Result<()>, has_gpu: bool) -> Result<()> {
    if listed.is_ok() && !has_gpu { Err(Error::Absent("GPU")) } else { Ok(()) }
}

// a failed query is closed, and the next attempt reopens it
fn ask<T>(
    open: &mut Option<Query>,
    paths: &[PCWSTR],
    read: impl FnOnce(&mut Query, Instant) -> Result<T>,
) -> Result<T> {
    let mut query = match open.take() {
        Some(query) => query,
        None => Query::open(paths)?,
    };
    let at = query.collect()?;
    let answer = read(&mut query, at)?;
    *open = Some(query);
    Ok(answer)
}

#[cfg(test)]
mod tests {
    use super::*;

    // only a GPU list that was read can show that there is no GPU
    #[test]
    fn failed_list_is_not_absence() {
        let failed = Err(Error::Nt { call: "Ask", status: -9 });
        assert_eq!(needs_gpu(&Ok(()), false), Err(Error::Absent("GPU")));
        assert_eq!(needs_gpu(&Ok(()), true), Ok(()));
        assert_eq!(needs_gpu(&failed, false), Ok(()));
    }
}
