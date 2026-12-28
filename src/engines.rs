use std::collections::{BTreeMap, HashMap, HashSet};
use std::mem;
use std::time::{Duration, Instant, SystemTime};

use crate::gpu::{EngineKind, EngineUse, Luid};
use crate::instance;
use crate::read::counters::{Counted, Item, Value};
use crate::ticks::ticks;

const CLOCKS_APART: Duration = Duration::from_millis(200);
// in readings: without a limit, counts of exited processes would pile up while the list fails
const LONGEST_WITHOUT_LIST: u32 = 60;

pub(crate) struct EngineReading {
    pub at: Instant,
    pub counted: Counted,
}

#[derive(Default)]
pub(crate) struct EngineTracker {
    last: Option<Clocks>,
    known: HashMap<String, Known>,
    // consecutive readings
    without_list: u32,
}

#[derive(Clone, Copy)]
struct Clocks {
    monotonic: Instant,
    counters: Option<i64>,
}

struct Known {
    busy: i64,
    pid: u32,
    // when the pid's process was created
    owner: Option<SystemTime>,
    // missing from the last reading, so the next difference spans more than one interval
    missed: bool,
}

pub(crate) struct EngineFigures {
    pub interval: Duration,
    pub by_process: HashMap<u32, Vec<EngineUse>>,
    pub by_gpu: HashMap<Luid, Vec<EngineUse>>,
}

// busy time of each engine, by its position on the GPU
type Busy = BTreeMap<EngineKind, HashMap<(u32, u32), Duration>>;

impl EngineTracker {
    // no usage without an earlier reading; the number is how many counters were left out
    pub fn apply(
        &mut self,
        reading: EngineReading,
        owners: &HashMap<u32, SystemTime>,
        ignored: &HashSet<Luid>,
    ) -> (Option<EngineFigures>, u32) {
        let Counted { items, unread } = reading.counted;
        let counters = items.iter().filter_map(|item| Some(item.value?.second)).max();
        let clocks = Clocks { monotonic: reading.at, counters };
        let interval = self.last.replace(clocks).and_then(|last| clocks.since(last));
        let mut before = mem::take(&mut self.known);
        // past the limit, an unknown count may be one that was dropped
        let forgot = self.without_list >= LONGEST_WITHOUT_LIST;
        self.without_list = if owners.is_empty() { self.without_list.saturating_add(1) } else { 0 };
        let mut left_out = unread;
        let mut processes: BTreeMap<(u32, Luid), Busy> = BTreeMap::new();
        let mut gpus: BTreeMap<Luid, Busy> = BTreeMap::new();

        for Item { instance, value } in items {
            let Some(engine) = instance::engine(&instance) else {
                left_out += 1;
                continue;
            };
            let instance::Engine { pid, gpu, place, name } = engine;
            if ignored.contains(&gpu) {
                continue;
            }
            let Some(Value { first: count, .. }) = value else {
                left_out += 1;
                continue;
            };
            let kind = EngineKind::from_driver(name);
            let owner = owners.get(&pid).copied();
            // an unknown owner is assumed to be the previous one
            let last = before
                .remove(&instance)
                .filter(|last| last.owner.is_none() || owner.is_none() || last.owner == owner);
            let last_owner = last.as_ref().and_then(|last| last.owner);
            let owner = owner.or(last_owner);
            self.known.insert(instance, Known { busy: count, pid, owner, missed: false });

            let Some(interval) = interval else { continue };
            let missed = last.as_ref().map_or(forgot, |last| last.missed);
            let busy = busy_since(count, last.map(|last| last.busy), interval).filter(|_| !missed);
            let Some(busy) = busy else {
                left_out += 1;
                continue;
            };
            let of_process = processes.entry((pid, gpu)).or_default().entry(kind.clone()).or_default();
            *of_process.entry(place).or_default() += busy;
            *gpus.entry(gpu).or_default().entry(kind).or_default().entry(place).or_default() += busy;
        }
        // an instance can be missing from one reading, and must not count as new when it returns
        let lives = |last: &Known| match owners.get(&last.pid) {
            Some(owner) => last.owner.is_none_or(|last| last == *owner),
            // without a list, no process is known to have exited
            None => owners.is_empty() && self.without_list < LONGEST_WITHOUT_LIST,
        };
        self.known.extend(
            before
                .into_iter()
                .filter(|(_, last)| lives(last))
                .map(|(instance, last)| (instance, Known { missed: true, ..last })),
        );

        let figures = interval.map(|interval| {
            let mut by_process: HashMap<u32, Vec<EngineUse>> = HashMap::new();
            for ((pid, gpu), busy) in processes {
                let used = uses(gpu, busy, interval).filter(|engine| !engine.busy.is_zero());
                by_process.entry(pid).or_default().extend(used);
            }
            by_process.retain(|_, used| !used.is_empty());
            by_process.values_mut().for_each(|used| busiest_first(used));
            let by_gpu = gpus
                .into_iter()
                .map(|(gpu, busy)| {
                    let mut used: Vec<_> = uses(gpu, busy, interval).collect();
                    busiest_first(&mut used);
                    (gpu, used)
                })
                .collect();
            EngineFigures { interval, by_process, by_gpu }
        });
        (figures, left_out)
    }
}

impl Clocks {
    // the counters use the system clock, which is exact but can be changed: the monotonic clock shows that
    fn since(self, last: Self) -> Option<Duration> {
        let elapsed = self.monotonic.duration_since(last.monotonic);
        let counted = self
            .counters
            .zip(last.counters)
            .and_then(|(now, last)| u64::try_from(now.checked_sub(last)?).ok())
            .map(ticks)
            .filter(|counted| counted.abs_diff(elapsed) <= CLOCKS_APART);
        Some(counted.unwrap_or(elapsed)).filter(|interval| !interval.is_zero())
    }
}

// a new count is assumed to start at zero in this interval; if that is impossible, it is not used
fn busy_since(count: i64, last: Option<i64>, interval: Duration) -> Option<Duration> {
    let difference = last.and_then(|last| u64::try_from(count.checked_sub(last)?).ok());
    difference.map(ticks).or_else(|| u64::try_from(count).ok().map(ticks).filter(|busy| *busy <= interval))
}

fn uses(gpu: Luid, busy: Busy, interval: Duration) -> impl Iterator<Item = EngineUse> {
    busy.into_iter().map(move |(kind, engines)| {
        let busiest = engines.values().max().copied().unwrap_or_default();
        EngineUse {
            gpu,
            kind,
            engines: engines.len(),
            busy: engines.values().sum(),
            busiest_pct: (100.0 * busiest.div_duration_f64(interval)).min(100.0) as f32,
        }
    })
}

fn busiest_first(used: &mut [EngineUse]) {
    used.sort_by(|a, b| b.busiest_pct.total_cmp(&a.busiest_pct));
}

#[cfg(test)]
mod tests {
    use std::time::UNIX_EPOCH;

    use super::*;

    const GPU: Luid = Luid { high: 0, low: 0xBEAD };
    const OTHER_GPU: Luid = Luid { high: 0, low: 0xFADE };
    const SECOND: i64 = 10_000_000;

    fn instance(pid: u32, gpu: Luid, engine: u32, name: &str) -> String {
        format!("pid_{pid}_luid_{gpu}_phys_0_eng_{engine}_engtype_{name}")
    }

    // both clocks agree here
    struct Bench {
        tracker: EngineTracker,
        start: Instant,
        owners: HashMap<u32, SystemTime>,
        ignored: HashSet<Luid>,
    }

    impl Bench {
        fn new() -> Self {
            Self {
                tracker: EngineTracker::default(),
                start: Instant::now(),
                owners: HashMap::new(),
                ignored: HashSet::new(),
            }
        }

        fn owned(mut self, pid: u32, created: u64) -> Self {
            self.owners.insert(pid, UNIX_EPOCH + Duration::from_secs(created));
            self
        }

        fn read(&mut self, second: u64, counts: &[(String, i64)]) -> (Option<EngineFigures>, u32) {
            self.read_by(second, second as i64 * SECOND, counts)
        }

        fn read_by(
            &mut self,
            second: u64,
            clock: i64,
            counts: &[(String, i64)],
        ) -> (Option<EngineFigures>, u32) {
            let items = counts
                .iter()
                .map(|(instance, count)| Item {
                    instance: instance.clone(),
                    value: Some(Value { first: *count, second: clock }),
                })
                .collect();
            let at = self.start + Duration::from_secs(second);
            let reading = EngineReading { at, counted: Counted { items, unread: 0 } };
            self.tracker.apply(reading, &self.owners, &self.ignored)
        }
    }

    fn only(used: &[EngineUse]) -> &EngineUse {
        let [one] = used else { panic!("{used:?}") };
        one
    }

    // the first reading gives no usage and leaves nothing out
    #[test]
    fn first_reading_has_no_figures() {
        let mut bench = Bench::new();
        let (figures, left_out) = bench.read(1, &[(instance(12, GPU, 0, "3D"), 900 * SECOND)]);
        assert!(figures.is_none());
        assert_eq!(left_out, 0);
    }

    // an engine's share is the difference between two counts over the interval, whatever the first count is
    #[test]
    fn share_from_count_difference() {
        for origin in [0, 777, -44 * SECOND] {
            let mut bench = Bench::new();
            let painter = instance(12, GPU, 0, "3D");
            bench.read(1, &[(painter.clone(), origin)]);
            let (figures, left_out) = bench.read(3, &[(painter, origin + SECOND / 2)]);
            let figures = figures.unwrap();
            assert_eq!((figures.interval, left_out), (Duration::from_secs(2), 0));
            let used = only(&figures.by_process[&12]);
            assert_eq!((used.gpu, &used.kind, used.engines), (GPU, &EngineKind::ThreeD, 1));
            assert_eq!(used.busy, Duration::from_millis(500));
            assert_eq!(used.busiest_pct, 25.0);
        }
    }

    // a process's engines of one kind on one GPU are summed, other kinds and GPUs stay separate
    #[test]
    fn groups_engines_by_kind() {
        let mut bench = Bench::new();
        let names = [
            instance(12, GPU, 4, "Compute_0"),
            instance(12, GPU, 9, "Compute_1"),
            instance(12, GPU, 2, "Weave"),
            instance(12, GPU, 3, "Spin"),
            instance(12, OTHER_GPU, 4, "Compute"),
            instance(12, GPU, 1, "Copy"),
        ];
        let read = |busy: [i64; 6]| names.iter().cloned().zip(busy).collect::<Vec<_>>();
        bench.read(0, &read([0; 6]));
        let (figures, _) = bench.read(1, &read([SECOND, SECOND / 2, 30, 20, SECOND / 4, 0]));
        let used = &figures.unwrap().by_process[&12];
        let summary: Vec<_> =
            used.iter().map(|u| (u.gpu, u.kind.to_string(), u.engines, u.busy.as_nanos())).collect();
        assert_eq!(
            summary,
            [
                (GPU, "Compute".to_owned(), 2, 1_500_000_000),
                (OTHER_GPU, "Compute".to_owned(), 1, 250_000_000),
                (GPU, "Weave".to_owned(), 1, 3_000),
                (GPU, "Spin".to_owned(), 1, 2_000),
            ]
        );
        assert_eq!(used[0].busiest_pct, 100.0);
    }

    // a GPU's engine usage is the sum over all processes
    #[test]
    fn gpu_sums_its_processes() {
        let mut bench = Bench::new();
        let names = [instance(12, GPU, 0, "3D"), instance(90, GPU, 0, "3D"), instance(90, GPU, 1, "Copy")];
        let read = |busy: [i64; 3]| names.iter().cloned().zip(busy).collect::<Vec<_>>();
        bench.read(0, &read([5, 6, 7]));
        let (figures, _) = bench.read(1, &read([5 + SECOND / 4, 6 + SECOND / 2, 7]));
        let gpu = &figures.unwrap().by_gpu[&GPU];
        assert_eq!((gpu[0].kind.to_string(), gpu[0].engines, gpu[0].busiest_pct), ("3D".into(), 1, 75.0));
        // a GPU lists its idle engines too
        assert_eq!((gpu[1].kind.to_string(), gpu[1].busiest_pct), ("Copy".into(), 0.0));
    }

    // a new count is used only if all of it fits in this interval
    #[test]
    fn new_count_must_fit_interval() {
        let mut bench = Bench::new();
        let idle = (instance(90, GPU, 0, "3D"), 0);
        bench.read(0, std::slice::from_ref(&idle));
        let counts = [
            idle,
            (instance(12, GPU, 0, "3D"), SECOND / 4),
            (instance(13, GPU, 0, "3D"), 60 * SECOND),
            (instance(14, GPU, 0, "3D"), -9),
        ];
        let (figures, left_out) = bench.read(1, &counts);
        let figures = figures.unwrap();
        assert_eq!(figures.by_process.keys().collect::<Vec<_>>(), [&12]);
        assert_eq!(only(&figures.by_process[&12]).busiest_pct, 25.0);
        assert_eq!(left_out, 2);
        // from the next reading on there is something to compare with
        let counts = [(instance(13, GPU, 0, "3D"), 61 * SECOND), (instance(14, GPU, 0, "3D"), 91)];
        let (figures, left_out) = bench.read(2, &counts);
        let figures = figures.unwrap();
        assert_eq!(only(&figures.by_process[&13]).busiest_pct, 100.0);
        assert_eq!(only(&figures.by_process[&14]).busy, Duration::from_micros(10));
        assert_eq!(left_out, 0);
    }

    // a new process with a reused pid does not continue the count of the old one
    #[test]
    fn reused_pid_restarts_count() {
        let mut bench = Bench::new().owned(12, 100);
        let engine = instance(12, GPU, 0, "3D");
        bench.read(0, &[(engine.clone(), 100)]);
        let mut bench = bench.owned(12, 200);
        let (figures, left_out) = bench.read(1, &[(engine.clone(), 100 + SECOND / 10)]);
        // the whole count belongs to the new process, not only the difference
        assert_eq!(only(&figures.unwrap().by_process[&12]).busy, ticks(100 + SECOND as u64 / 10));
        assert_eq!(left_out, 0);
        let mut bench = bench.owned(12, 300);
        let (figures, left_out) = bench.read(2, &[(engine, 50 * SECOND)]);
        assert!(figures.unwrap().by_process.is_empty());
        assert_eq!(left_out, 1);
    }

    // one reading without the process list changes nothing, and a pid reused after it is still detected
    #[test]
    fn unknown_owner_keeps_baseline() {
        let mut bench = Bench::new().owned(12, 100);
        let engine = instance(12, GPU, 0, "3D");
        bench.read(0, &[(engine.clone(), 7 * SECOND)]);
        bench.owners.clear();
        let (figures, _) = bench.read(1, &[(engine.clone(), 7 * SECOND + 20)]);
        assert_eq!(only(&figures.unwrap().by_process[&12]).busy, ticks(20));
        let mut bench = bench.owned(12, 200);
        let (figures, left_out) = bench.read(2, &[(engine, 7 * SECOND + 40)]);
        assert!(figures.unwrap().by_process.is_empty(), "the pid has been given out again");
        assert_eq!(left_out, 1);
    }

    // a count that went backwards is treated as restarted from zero, a negative one is left out
    #[test]
    fn backwards_count_restarts() {
        let mut bench = Bench::new();
        let engine = instance(12, GPU, 0, "3D");
        bench.read(0, &[(engine.clone(), i64::MAX)]);
        let (figures, _) = bench.read(1, &[(engine.clone(), 300)]);
        assert_eq!(only(&figures.unwrap().by_process[&12]).busy, ticks(300));
        let (figures, left_out) = bench.read(2, &[(engine, i64::MIN)]);
        assert!(figures.unwrap().by_process.is_empty());
        assert_eq!(left_out, 1);
    }

    // a count that returns after a gap is a new baseline if its process still runs, a new count if it exited
    #[test]
    fn gap_resets_baseline() {
        let engine = instance(12, GPU, 0, "3D");
        let idle = (instance(90, GPU, 0, "3D"), 0);
        for lives in [true, false] {
            let mut bench = Bench::new().owned(12, 100).owned(90, 5);
            bench.read(0, &[(engine.clone(), 1_000), idle.clone()]);
            if !lives {
                bench.owners.remove(&12);
            }
            bench.read(1, std::slice::from_ref(&idle));
            let (figures, left_out) = bench.read(2, &[(engine.clone(), 1_500), idle.clone()]);
            let busy = figures.unwrap().by_process.get(&12).map(|used| only(used).busy);
            // another process with the same pid started in this interval
            let expected = if lives { (None, 1) } else { (Some(ticks(1_500)), 0) };
            assert_eq!((busy, left_out), expected);
            let (figures, left_out) = bench.read(3, &[(engine.clone(), 1_700), idle.clone()]);
            assert_eq!(only(&figures.unwrap().by_process[&12]).busy, ticks(200));
            assert_eq!(left_out, 0);
        }
    }

    // usage that spans a gap is not counted in the last interval, for the process or the GPU
    #[test]
    fn use_over_gap_left_out() {
        let engine = instance(12, GPU, 0, "3D");
        let idle = (instance(90, GPU, 0, "3D"), 0);
        // the process list can fail in the same reading
        for listed in [true, false] {
            let mut bench = Bench::new().owned(12, 100).owned(90, 5);
            bench.read(0, &[(engine.clone(), 0), idle.clone()]);
            if !listed {
                bench.owners.clear();
            }
            bench.read(1, std::slice::from_ref(&idle));
            let (figures, left_out) = bench.read(2, &[(engine.clone(), 3 * SECOND / 2), idle.clone()]);
            let figures = figures.unwrap();
            assert!(figures.by_process.is_empty());
            let gpu = only(&figures.by_gpu[&GPU]);
            assert_eq!((gpu.busiest_pct, gpu.busy, left_out), (0.0, Duration::ZERO, 1));

            let (figures, left_out) = bench.read(3, &[(engine.clone(), 7 * SECOND / 4), idle.clone()]);
            let figures = figures.unwrap();
            let used = only(&figures.by_process[&12]);
            assert_eq!((used.busiest_pct, used.busy, left_out), (25.0, Duration::from_millis(250), 0));
        }
    }

    // counts do not pile up while the process list fails, and a dropped one is not treated as new
    #[test]
    fn kept_counts_stay_bounded() {
        let mut bench = Bench::new();
        let engine = |pid: u32| instance(pid, GPU, 0, "3D");
        let idle = (engine(90), 0);
        let calls = 3 * LONGEST_WITHOUT_LIST;
        // each reading has a different process, gone in the next one
        for call in 0..calls {
            bench.read(call.into(), &[idle.clone(), (engine(1_000 + call), 5)]);
            assert!(bench.tracker.known.len() <= LONGEST_WITHOUT_LIST as usize);
        }
        assert_eq!(bench.tracker.known.len(), 2);

        // the first one has been dropped, and its count is not treated as new
        let second = u64::from(calls);
        let (figures, left_out) = bench.read(second, &[idle.clone(), (engine(1_000), 10)]);
        assert!(figures.unwrap().by_process.is_empty());
        assert_eq!(left_out, 1);
        let counts = [idle.clone(), (engine(1_000), 10 + SECOND / 4)];
        let (figures, left_out) = bench.read(second + 1, &counts);
        assert_eq!((only(&figures.unwrap().by_process[&1_000]).busiest_pct, left_out), (25.0, 0));

        // once the list is back, a new count is used as before
        let mut bench = bench.owned(90, 5).owned(12, 100);
        bench.read(second + 2, std::slice::from_ref(&idle));
        let (figures, left_out) = bench.read(second + 3, &[idle, (engine(12), SECOND / 2)]);
        assert_eq!((only(&figures.unwrap().by_process[&12]).busiest_pct, left_out), (50.0, 0));
    }

    // an invalid count is treated as missing, so the next one is only a new baseline
    #[test]
    fn invalid_count_is_missing() {
        let mut bench = Bench::new().owned(12, 100);
        let engine = instance(12, GPU, 0, "3D");
        bench.read(0, &[(engine.clone(), 0)]);
        let at = bench.start + Duration::from_secs(1);
        let items = vec![Item { instance: engine.clone(), value: None }];
        let reading = EngineReading { at, counted: Counted { items, unread: 0 } };
        let (figures, left_out) = bench.tracker.apply(reading, &bench.owners, &bench.ignored);
        assert!(figures.unwrap().by_process.is_empty());
        assert_eq!(left_out, 1);
        let (figures, left_out) = bench.read(2, &[(engine, SECOND / 2)]);
        assert!(figures.unwrap().by_process.is_empty());
        assert_eq!(left_out, 1);
    }

    // an unknown name is counted as left out, a counter of an ignored GPU is not
    #[test]
    fn unknown_names_and_ignored_gpus() {
        let mut bench = Bench::new();
        bench.ignored.insert(OTHER_GPU);
        let counts = [
            (instance(12, GPU, 0, "3D"), 0),
            (instance(12, OTHER_GPU, 0, "3D"), 60 * SECOND),
            ("_Total".to_owned(), 4),
        ];
        bench.read(0, &counts[..1]);
        let (figures, left_out) = bench.read(1, &counts);
        let figures = figures.unwrap();
        assert!(figures.by_process.is_empty());
        assert_eq!(figures.by_gpu.keys().collect::<Vec<_>>(), [&GPU]);
        assert_eq!(left_out, 1);
    }

    // changing the system clock between two readings does not change the interval
    #[test]
    fn clock_change_keeps_interval() {
        let engine = instance(12, GPU, 0, "3D");
        // the counters' clock two seconds later, and the expected interval
        for (clock, interval) in [
            (2 * SECOND + SECOND / 10, Duration::from_millis(2_100)),
            (3_602 * SECOND, Duration::from_secs(2)),
            (-600 * SECOND, Duration::from_secs(2)),
        ] {
            let mut bench = Bench::new();
            bench.read(0, &[(engine.clone(), 0)]);
            let (figures, _) = bench.read_by(2, clock, &[(engine.clone(), SECOND)]);
            assert_eq!(figures.unwrap().interval, interval);
        }
    }
}
