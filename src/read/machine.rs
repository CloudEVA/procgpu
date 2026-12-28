use std::time::Duration;

use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::ProcessStatus::{K32GetPerformanceInfo, PERFORMANCE_INFORMATION};
use windows_sys::Win32::System::Threading::{
    ALL_PROCESSOR_GROUPS, GetActiveProcessorCount, GetActiveProcessorGroupCount, GetSystemTimes,
};

use crate::error::{Error, Result};
use crate::sample::{Machine, ProcessorTime};
use crate::ticks::ticks;

// since Windows started; `kernel` includes idle time
#[derive(Debug, Clone, Copy)]
pub(crate) struct ProcessorCounts {
    pub idle: Duration,
    pub kernel: Duration,
    pub user: Duration,
}

impl ProcessorCounts {
    // Windows only counts the calling thread's group
    fn of_all(self, groups: u16) -> Option<Self> {
        (groups == 1).then_some(self)
    }

    pub fn since(self, last: Self) -> Option<ProcessorTime> {
        let idle = self.idle.checked_sub(last.idle)?;
        Some(ProcessorTime {
            idle,
            // the two are not updated at the same moment, so idle can be one step ahead
            kernel: self.kernel.checked_sub(last.kernel)?.saturating_sub(idle),
            user: self.user.checked_sub(last.user)?,
        })
    }
}

// without the CPU time, which takes two readings
pub(crate) fn read() -> Result<(Machine, Option<ProcessorCounts>)> {
    let [mut idle, mut kernel, mut user] = [FILETIME::default(); 3];
    // SAFETY: three valid out pointers.
    if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
        return Err(Error::last_win32("GetSystemTimes"));
    }
    let counts = ProcessorCounts { idle: time(idle), kernel: time(kernel), user: time(user) };

    // SAFETY: the call takes no arguments.
    let groups = unsafe { GetActiveProcessorGroupCount() };
    if groups == 0 {
        return Err(Error::last_win32("GetActiveProcessorGroupCount"));
    }
    // SAFETY: the call takes no pointer.
    let processors = unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) };
    if processors == 0 {
        return Err(Error::last_win32("GetActiveProcessorCount"));
    }

    // GlobalMemoryStatusEx is documented to return this process's own commit limit if that is smaller
    let mut memory = PERFORMANCE_INFORMATION::default();
    // SAFETY: the struct is writable for the size given.
    if unsafe { K32GetPerformanceInfo(&mut memory, size_of::<PERFORMANCE_INFORMATION>() as u32) } == 0 {
        return Err(Error::last_win32("K32GetPerformanceInfo"));
    }
    Ok((machine(processors, &memory), counts.of_all(groups)))
}

fn machine(processors: u32, memory: &PERFORMANCE_INFORMATION) -> Machine {
    let bytes = |pages: usize| (pages * memory.PageSize) as u64;
    Machine {
        processors,
        time: None,
        memory_total: bytes(memory.PhysicalTotal),
        memory_available: bytes(memory.PhysicalAvailable),
        commit: bytes(memory.CommitTotal),
        commit_limit: bytes(memory.CommitLimit),
    }
}

fn time(counted: FILETIME) -> Duration {
    ticks((u64::from(counted.dwHighDateTime) << 32) | u64::from(counted.dwLowDateTime))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(idle: u64, kernel: u64, user: u64) -> ProcessorCounts {
        let [idle, kernel, user] = [idle, kernel, user].map(Duration::from_millis);
        ProcessorCounts { idle, kernel, user }
    }

    // idle time is subtracted from kernel time, which never drops below zero
    #[test]
    fn kernel_time_excludes_idle() {
        let time = counts(1_900, 2_600, 530).since(counts(1_000, 1_500, 500)).unwrap();
        assert_eq!(
            time,
            ProcessorTime {
                idle: Duration::from_millis(900),
                kernel: Duration::from_millis(200),
                user: Duration::from_millis(30),
            }
        );
        let idle_ahead = counts(1_016, 1_515, 500).since(counts(1_000, 1_500, 500)).unwrap();
        assert_eq!(idle_ahead.kernel, Duration::ZERO);
    }

    // a time that went backwards gives no value
    #[test]
    fn backwards_time_is_none() {
        for now in [counts(9, 20, 30), counts(10, 19, 30), counts(10, 20, 29)] {
            assert_eq!(now.since(counts(10, 20, 30)), None);
        }
    }

    // the counts of one processor group are not used if the PC has several
    #[test]
    fn needs_single_processor_group() {
        assert!(counts(10, 20, 30).of_all(1).is_some());
        assert!(counts(10, 20, 30).of_all(2).is_none());
    }

    // memory that Windows counts in pages is reported in bytes
    #[test]
    fn converts_pages_to_bytes() {
        let memory = PERFORMANCE_INFORMATION {
            CommitTotal: 30,
            CommitLimit: 90,
            PhysicalTotal: 70,
            PhysicalAvailable: 20,
            PageSize: 1_000,
            ..Default::default()
        };
        let expected = Machine {
            processors: 5,
            time: None,
            memory_total: 70_000,
            memory_available: 20_000,
            commit: 30_000,
            commit_limit: 90_000,
        };
        assert_eq!(machine(5, &memory), expected);
    }
}
