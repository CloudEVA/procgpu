use std::time::Duration;

const PER_SECOND: u64 = 10_000_000;

// Windows counts time in units of 100 ns
pub(crate) fn ticks(count: u64) -> Duration {
    Duration::new(count / PER_SECOND, (count % PER_SECOND) as u32 * 100)
}
