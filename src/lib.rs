#![doc = include_str!("../README.md")]

#[cfg(not(all(windows, target_pointer_width = "64")))]
compile_error!("procgpu: 64-bit Windows only");

mod engines;
mod error;
mod gpu;
mod history;
mod instance;
mod memory;
mod processes;
mod read;
mod retry;
mod sample;
mod sampler;
mod ticks;

pub use error::Error;
#[cfg(feature = "nvidia")]
pub use gpu::NvidiaGpu;
pub use gpu::{EngineKind, EngineUse, Gpu, GpuMemory, Luid};
pub use sample::{Ended, Machine, Memory, Process, ProcessorTime, Sample, Sources, Unlisted, Usage};
pub use sampler::Sampler;
