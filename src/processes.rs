use std::collections::HashMap;
use std::time::{Duration, Instant, SystemTime};

use crate::sample::{Ended, Memory, Process, Usage};

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Listed {
    pub pid: u32,
    pub created: SystemTime,
    pub name: String,
    pub parent_pid: u32,
    pub session: u32,
    pub total: Usage,
    pub memory: Memory,
}

#[derive(Default)]
pub(crate) struct ProcessTracker {
    last: Option<LastList>,
}

struct LastList {
    at: Instant,
    known: HashMap<(u32, SystemTime), Ended>,
}

pub(crate) struct ProcessFigures {
    pub interval: Option<Duration>,
    pub processes: Vec<Process>,
    pub ended: Vec<Ended>,
}

impl ProcessTracker {
    pub fn apply(&mut self, at: Instant, list: Vec<Listed>) -> ProcessFigures {
        let last = self.last.take();
        let interval = last.as_ref().map(|last| at.duration_since(last.at));
        let mut before = last.map(|last| last.known);
        let mut known = HashMap::with_capacity(list.len());
        let mut processes = Vec::with_capacity(list.len());
        for Listed { pid, created, name, parent_pid, session, total, memory } in list {
            let used = before.as_mut().and_then(|before| match before.remove(&(pid, created)) {
                Some(last) => since(total, last.total),
                // the list is complete, so a process missing from the last one started after it
                None => Some(total),
            });
            known.insert((pid, created), Ended { pid, created, name: name.clone(), total });
            processes.push(Process {
                pid,
                created,
                name,
                parent_pid,
                session,
                used,
                total,
                memory,
                engines: None,
                gpu_memory: None,
            });
        }
        processes.sort_by_key(|process| process.pid);
        let mut ended: Vec<Ended> = before.into_iter().flatten().map(|(_, ended)| ended).collect();
        ended.sort_by_key(|process| process.pid);
        self.last = Some(LastList { at, known });
        ProcessFigures { interval, processes, ended }
    }
}

fn since(now: Usage, last: Usage) -> Option<Usage> {
    Some(Usage {
        kernel: now.kernel.checked_sub(last.kernel)?,
        user: now.user.checked_sub(last.user)?,
        cycles: now.cycles.checked_sub(last.cycles)?,
        read_bytes: now.read_bytes.checked_sub(last.read_bytes)?,
        written_bytes: now.written_bytes.checked_sub(last.written_bytes)?,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use std::time::UNIX_EPOCH;

    use super::*;

    const SECOND: Duration = Duration::from_secs(1);

    pub(crate) fn listed(pid: u32, created: u64, name: &str, work: u64) -> Listed {
        Listed {
            pid,
            created: UNIX_EPOCH + Duration::from_secs(created),
            name: name.into(),
            parent_pid: 4,
            session: 1,
            total: usage(work),
            memory: Memory { working_set: 900, private_working_set: 500, commit: 700 },
        }
    }

    fn usage(work: u64) -> Usage {
        Usage {
            kernel: Duration::from_millis(work),
            user: Duration::from_millis(3 * work),
            cycles: 1_000 * work,
            read_bytes: 7 * work,
            written_bytes: 2 * work,
        }
    }

    // the first list has nothing to compare with, so it gives totals but no usage
    #[test]
    fn first_list_gives_totals_only() {
        let list = vec![listed(90, 5, "weaver.exe", 40), listed(12, 3, "potter.exe", 8)];
        let first = ProcessTracker::default().apply(Instant::now(), list);
        assert_eq!(first.interval, None);
        assert_eq!(first.ended, []);
        assert_eq!(first.processes.iter().map(|p| p.pid).collect::<Vec<_>>(), [12, 90]);
        assert!(first.processes.iter().all(|p| p.used.is_none()));
        assert_eq!(first.processes[1].total, usage(40));
    }

    // a process's usage is the difference between two lists
    #[test]
    fn use_between_two_lists() {
        let mut tracker = ProcessTracker::default();
        let start = Instant::now();
        tracker.apply(start, vec![listed(12, 3, "potter.exe", 8)]);
        let second = tracker.apply(start + 4 * SECOND, vec![listed(12, 3, "potter.exe", 19)]);
        assert_eq!(second.interval, Some(4 * SECOND));
        assert_eq!(second.processes[0].used, Some(usage(11)));
        assert_eq!(second.processes[0].total, usage(19));
        let third = tracker.apply(start + 5 * SECOND, vec![listed(12, 3, "potter.exe", 19)]);
        assert_eq!(third.interval, Some(SECOND));
        assert_eq!(third.processes[0].used, Some(usage(0)));
    }

    // a process that started after the last list has its total as usage
    #[test]
    fn new_process_used_its_total() {
        let mut tracker = ProcessTracker::default();
        let start = Instant::now();
        tracker.apply(start, vec![listed(12, 3, "potter.exe", 8)]);
        let list = vec![listed(12, 3, "potter.exe", 8), listed(44, 60, "glazier.exe", 5)];
        let second = tracker.apply(start + SECOND, list);
        assert_eq!(second.processes[1].used, Some(usage(5)));
        assert_eq!(second.ended, []);
    }

    // a process that exited is reported once, with its last known values
    #[test]
    fn ended_process_reported_once() {
        let mut tracker = ProcessTracker::default();
        let start = Instant::now();
        let potter = || listed(12, 3, "potter.exe", 8);
        tracker.apply(start, vec![potter(), listed(90, 5, "weaver.exe", 40)]);
        let second = tracker.apply(start + SECOND, vec![potter()]);
        let [weaver] = second.ended.as_slice() else { panic!("{:?}", second.ended) };
        assert_eq!((weaver.pid, weaver.name.as_str(), weaver.total), (90, "weaver.exe", usage(40)));
        assert_eq!(tracker.apply(start + 2 * SECOND, vec![potter()]).ended, []);
    }

    // a reused pid is a new process, and the previous one is reported as ended
    #[test]
    fn reused_pid_is_new_process() {
        let mut tracker = ProcessTracker::default();
        let start = Instant::now();
        tracker.apply(start, vec![listed(12, 3, "potter.exe", 8)]);
        let second = tracker.apply(start + SECOND, vec![listed(12, 61, "glazier.exe", 30)]);
        assert_eq!(second.processes[0].used, Some(usage(30)));
        assert_eq!(second.ended.len(), 1);
        assert_eq!((second.ended[0].name.as_str(), second.ended[0].total), ("potter.exe", usage(8)));
    }

    // a wrapped counter gives no usage for one interval, and the process is not reported as ended
    #[test]
    fn wrapped_counter_gives_no_use() {
        let mut tracker = ProcessTracker::default();
        let start = Instant::now();
        let mut full = listed(12, 3, "potter.exe", 8);
        full.total.read_bytes = u64::MAX - 1;
        tracker.apply(start, vec![full]);
        let second = tracker.apply(start + SECOND, vec![listed(12, 3, "potter.exe", 9)]);
        assert_eq!(second.processes[0].used, None);
        assert_eq!(second.ended, []);
        let third = tracker.apply(start + 2 * SECOND, vec![listed(12, 3, "potter.exe", 10)]);
        assert_eq!(third.processes[0].used, Some(usage(1)));
    }
}
