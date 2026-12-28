use std::fmt;
use std::time::Duration;

/// Identifies a GPU until Windows or the GPU's driver restarts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Luid {
    pub high: i32,
    pub low: u32,
}

impl fmt::Display for Luid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:08X}_0x{:08X}", self.high, self.low)
    }
}

/// Taken from the driver's name for the engine. A trailing number is ignored.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum EngineKind {
    ThreeD,
    Compute,
    Copy,
    VideoDecode,
    VideoEncode,
    /// Any other kind, with the driver's name unchanged. A later release may add a variant for it.
    Other(String),
}

impl EngineKind {
    pub(crate) fn from_driver(name: &str) -> Self {
        let plain: String =
            name.chars().filter(|c| !matches!(c, ' ' | '_')).map(|c| c.to_ascii_lowercase()).collect();
        match plain.trim_end_matches(|c: char| c.is_ascii_digit()) {
            "3d" => Self::ThreeD,
            "compute" | "cuda" => Self::Compute,
            "copy" => Self::Copy,
            "videodecode" => Self::VideoDecode,
            "videoencode" => Self::VideoEncode,
            _ => Self::Other(name.to_owned()),
        }
    }
}

impl fmt::Display for EngineKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::ThreeD => "3D",
            Self::Compute => "Compute",
            Self::Copy => "Copy",
            Self::VideoDecode => "Video Decode",
            Self::VideoEncode => "Video Encode",
            Self::Other(name) => name,
        })
    }
}

/// Usage of all engines of one kind on one GPU, over [`Sample::gpu_interval`](crate::Sample::gpu_interval).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EngineUse {
    pub gpu: Luid,
    pub kind: EngineKind,
    /// Number of engines of this kind that were counted.
    pub engines: usize,
    /// Summed over these engines, so it can exceed the interval when several ran at once.
    pub busy: Duration,
    /// Share of the interval the busiest engine was running, 0 to 100, as in Task Manager.
    pub busiest_pct: f32,
}

/// In bytes, at the time of the call. Memory that processes share is counted in each of them. `dedicated` or
/// `shared` is `None` when Windows did not report it, or reported it for only some GPUs of a linked group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuMemory {
    pub gpu: Luid,
    pub dedicated: Option<u64>,
    pub shared: Option<u64>,
}

/// A GPU and its usage by all processes. Software and display-only adapters are skipped. One can still be
/// listed, without a name, until the adapter list and its own query have succeeded.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Gpu {
    pub luid: Luid,
    /// `None` when Windows reports no name.
    pub name: Option<String>,
    /// In bytes. `None` when Windows does not report it.
    pub dedicated_total: Option<u64>,
    /// `None` when not measured.
    pub memory: Option<GpuMemory>,
    /// Busiest first. Counters that could not be used appear only in
    /// [`Sample::left_out`](crate::Sample::left_out), and make a share too low. `None` when no engine was
    /// measured.
    pub engines: Option<Vec<EngineUse>>,
}

/// Sensor readings of an NVIDIA GPU, with the `nvidia` feature. A reading is `None` when the GPU does not
/// support it. A failed call is reported in [`Sources::nvidia`](crate::Sources::nvidia).
#[cfg(feature = "nvidia")]
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct NvidiaGpu {
    /// LUID of the same GPU in [`Sample::gpus`](crate::Sample::gpus), matched by PCI address. `None` unless
    /// exactly one matches.
    pub luid: Option<Luid>,
    pub name: String,
    pub temperature_c: Option<u32>,
    /// Average of all fans, in percent of full speed.
    pub fan_pct: Option<u32>,
    pub power_w: Option<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    // a LUID is formatted as in the counter names
    #[test]
    fn luid_format_matches_counters() {
        assert_eq!(Luid { high: 0, low: 0xBEAD }.to_string(), "0x00000000_0x0000BEAD");
        assert_eq!(Luid { high: -2, low: 3 }.to_string(), "0xFFFFFFFE_0x00000003");
    }

    // an engine's kind comes from the driver's name for it, and an unknown name is kept unchanged
    #[test]
    fn kind_from_driver_name() {
        let other = |name: &str| EngineKind::Other(name.into());
        let table = [
            ("3D", EngineKind::ThreeD, "3D"),
            ("3d_2", EngineKind::ThreeD, "3D"),
            ("Compute_14", EngineKind::Compute, "Compute"),
            ("Cuda", EngineKind::Compute, "Compute"),
            ("copy 3", EngineKind::Copy, "Copy"),
            ("VideoDecode", EngineKind::VideoDecode, "Video Decode"),
            ("Video Encode 9", EngineKind::VideoEncode, "Video Encode"),
            ("Slow Compute", other("Slow Compute"), "Slow Compute"),
            ("Weave_5", other("Weave_5"), "Weave_5"),
            ("3", other("3"), "3"),
        ];
        for (name, kind, text) in table {
            assert_eq!(EngineKind::from_driver(name), kind, "{name}");
            assert_eq!(kind.to_string(), text);
        }
    }
}
