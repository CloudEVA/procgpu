use std::collections::{BTreeSet, HashMap, HashSet};
use std::mem;
use std::time::{Instant, SystemTime};

use windows_sys::Win32::System::Performance::PDH_NO_DATA;

use crate::engines::{EngineReading, EngineTracker};
use crate::error::{Error, Result};
#[cfg(feature = "nvidia")]
use crate::gpu::NvidiaGpu;
use crate::gpu::{Gpu, Luid};
use crate::memory::{self, MemoryReading};
use crate::processes::{Listed, ProcessTracker};
use crate::read::gpus::Adapter;
use crate::read::machine::ProcessorCounts;
use crate::sample::{Machine, Sample, Sources, Unlisted};

const NO_DATA: Error = Error::Pdh { call: "PdhCollectQueryData", status: PDH_NO_DATA };

pub(crate) struct Readings<'a> {
    pub adapters: &'a [Adapter],
    pub gpus: Result<()>,
    pub processes: Result<(Instant, Vec<Listed>)>,
    pub machine: Result<(Machine, Option<ProcessorCounts>)>,
    pub engines: Result<EngineReading>,
    pub memory: Result<MemoryReading>,
    #[cfg(feature = "nvidia")]
    pub nvidia: Result<(Vec<NvidiaGpu>, Result<()>)>,
}

#[derive(Default)]
pub(crate) struct History {
    called: bool,
    processes: ProcessTracker,
    processors: Option<ProcessorCounts>,
    engines: EngineTracker,
}

impl History {
    pub fn sample(&mut self, readings: Readings<'_>) -> Sample {
        let first = !mem::replace(&mut self.called, true);
        let ignored: HashSet<Luid> =
            readings.adapters.iter().filter(|adapter| !adapter.is_gpu).map(|adapter| adapter.luid).collect();

        let (listed, processes) = split(readings.processes.map(|(at, list)| self.processes.apply(at, list)));
        let (interval, mut rows, ended) =
            listed.map_or_else(Default::default, |list| (list.interval, list.processes, list.ended));
        let owners: HashMap<u32, SystemTime> =
            rows.iter().map(|process| (process.pid, process.created)).collect();

        let (machine, read_machine) = split(readings.machine.map(|(mut machine, counts)| {
            let last = mem::replace(&mut self.processors, counts);
            machine.time = counts.zip(last).and_then(|(now, last)| now.since(last));
            machine
        }));

        // on a PC with a GPU, no counters at all means that the source failed, not that the GPU is idle
        let engines = readings
            .engines
            .and_then(|reading| if reading.counted.is_empty() { Err(NO_DATA) } else { Ok(reading) });
        let memory = readings.memory.and_then(|reading| {
            if reading.iter().all(|counted| counted.is_empty()) { Err(NO_DATA) } else { Ok(reading) }
        });
        let (engines, read_engines) =
            split(engines.map(|reading| self.engines.apply(reading, &owners, &ignored)));
        let (memory, read_memory) = split(memory.map(|reading| memory::figures(reading, &ignored)));
        let (figures, engines_left_out) = engines.unwrap_or_default();
        let memory_left_out = memory.as_ref().map_or(0, |memory| memory.left_out);

        let gpu_interval = figures.as_ref().map(|figures| figures.interval);
        let (mut busy, mut gpu_busy) = figures.map(|figures| (figures.by_process, figures.by_gpu)).unzip();
        let (mut held, gpu_held) = memory.map(|memory| (memory.by_process, memory.by_gpu)).unzip();
        for process in &mut rows {
            process.engines = take(&mut busy, process.pid);
            process.gpu_memory = take(&mut held, process.pid);
        }
        let left: BTreeSet<u32> =
            busy.iter().flat_map(HashMap::keys).chain(held.iter().flat_map(HashMap::keys)).copied().collect();
        let unlisted = left
            .into_iter()
            .map(|pid| Unlisted { pid, engines: take(&mut busy, pid), gpu_memory: take(&mut held, pid) })
            .collect();

        // the counters can report a GPU before the list does, or while the list fails
        let gpus: BTreeSet<Luid> = readings
            .adapters
            .iter()
            .filter(|adapter| adapter.is_gpu)
            .map(|adapter| adapter.luid)
            .chain(gpu_busy.iter().flat_map(HashMap::keys).copied())
            .chain(gpu_held.iter().flat_map(HashMap::keys).copied())
            .collect();
        let gpus = gpus
            .into_iter()
            .map(|luid| {
                let adapter = readings.adapters.iter().find(|adapter| adapter.luid == luid);
                Gpu {
                    luid,
                    name: adapter.and_then(|adapter| adapter.name.clone()),
                    dedicated_total: adapter.and_then(|adapter| adapter.dedicated_total),
                    memory: gpu_held.as_ref().and_then(|held| held.get(&luid).copied()),
                    engines: gpu_busy.as_mut().and_then(|busy| busy.remove(&luid)),
                }
            })
            .collect();
        #[cfg(feature = "nvidia")]
        let (nvidia, read_nvidia) = readings.nvidia.unwrap_or_else(|error| (Vec::new(), Err(error)));

        Sample {
            interval,
            gpu_interval,
            processes: rows,
            ended,
            unlisted,
            machine,
            gpus,
            #[cfg(feature = "nvidia")]
            nvidia,
            left_out: if first { 0 } else { engines_left_out + memory_left_out },
            sources: Sources {
                processes,
                machine: read_machine,
                engines: read_engines,
                gpu_memory: read_memory,
                gpus: readings.gpus,
                #[cfg(feature = "nvidia")]
                nvidia: read_nvidia,
            },
        }
    }
}

fn split<T>(answer: Result<T>) -> (Option<T>, Result<()>) {
    match answer {
        Ok(value) => (Some(value), Ok(())),
        Err(error) => (None, Err(error)),
    }
}

// if the source was read, a pid without values used nothing
fn take<T>(figures: &mut Option<HashMap<u32, Vec<T>>>, pid: u32) -> Option<Vec<T>> {
    figures.as_mut().map(|figures| figures.remove(&pid).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::gpu::GpuMemory;
    use crate::processes::tests::listed;
    use crate::read::counters::{Counted, Item, Value};
    use crate::sample::ProcessorTime;

    const GPU: Luid = Luid { high: 0, low: 0xBEAD };
    const SOFTWARE: Luid = Luid { high: 0, low: 0xD0D0 };
    const SECOND: i64 = 10_000_000;
    const DENIED: Error = Error::Nt { call: "Ask", status: -9 };

    fn adapters() -> [Adapter; 2] {
        [(GPU, "Loom 9", true), (SOFTWARE, "Loom in software", false)].map(|(luid, name, is_gpu)| Adapter {
            luid,
            name: Some(name.into()),
            is_gpu,
            dedicated_total: Some(4_096),
            #[cfg(feature = "nvidia")]
            pci: None,
        })
    }

    fn counted(second: i64, counts: &[(String, i64)]) -> Counted {
        let item = |(instance, first): &(String, i64)| Item {
            instance: instance.clone(),
            value: Some(Value { first: *first, second: second * SECOND }),
        };
        Counted { items: counts.iter().map(item).collect(), unread: 0 }
    }

    // potter.exe is listed, pid 44 is not; each was busy for a tenth of the time since the start
    fn readings(adapters: &[Adapter], start: Instant, second: u64) -> Readings<'_> {
        let at = start + Duration::from_secs(second);
        let clock = second as i64;
        let engine = |pid: u32, gpu: Luid| {
            (format!("pid_{pid}_luid_{gpu}_phys_0_eng_0_engtype_3D"), clock * SECOND / 10)
        };
        let held = |pid: u32, bytes: i64| (format!("pid_{pid}_luid_{GPU}_phys_0"), bytes);
        let whole = |bytes: i64| (format!("luid_{GPU}_phys_0"), bytes);
        Readings {
            adapters,
            gpus: Ok(()),
            processes: Ok((at, vec![listed(12, 3, "potter.exe", second)])),
            machine: Err(DENIED),
            engines: Ok(EngineReading {
                at,
                counted: counted(clock, &[engine(12, GPU), engine(44, GPU), engine(12, SOFTWARE)]),
            }),
            memory: Ok([
                counted(clock, &[held(12, 100), held(44, 20)]),
                counted(clock, &[held(12, 5), held(44, 0)]),
                counted(clock, &[whole(120)]),
                counted(clock, &[whole(5)]),
            ]),
            #[cfg(feature = "nvidia")]
            nvidia: Err(Error::Absent("NVIDIA driver")),
        }
    }

    // a sample combines processes, engines, memory and GPUs, and names the source that failed
    #[test]
    fn sample_combines_sources() {
        let (mut history, adapters, start) = (History::default(), adapters(), Instant::now());
        let first = history.sample(readings(&adapters, start, 0));
        assert_eq!((first.interval, first.gpu_interval), (None, None));
        assert_eq!((first.processes[0].used, &first.processes[0].engines), (None, &None));
        assert_eq!(first.processes[0].gpu_memory.as_ref().unwrap().len(), 1);
        assert_eq!(first.gpus[0].engines, None);
        assert_eq!(first.sources.engines, Ok(()));

        let sample = history.sample(readings(&adapters, start, 2));
        let two = Some(Duration::from_secs(2));
        assert_eq!((sample.interval, sample.gpu_interval), (two, two));
        let [potter] = sample.processes.as_slice() else { panic!("{:?}", sample.processes) };
        let engines = potter.engines.as_ref().unwrap();
        assert_eq!((engines.len(), engines[0].gpu, engines[0].busiest_pct), (1, GPU, 10.0));
        let memory = GpuMemory { gpu: GPU, dedicated: Some(100), shared: Some(5) };
        assert_eq!(potter.gpu_memory.as_deref(), Some([memory].as_slice()));

        let [other] = sample.unlisted.as_slice() else { panic!("{:?}", sample.unlisted) };
        assert_eq!((other.pid, other.engines.as_ref().unwrap()[0].busiest_pct), (44, 10.0));
        assert_eq!(other.gpu_memory.as_ref().unwrap()[0].dedicated, Some(20));

        let [gpu] = sample.gpus.as_slice() else { panic!("{:?}", sample.gpus) };
        assert_eq!((gpu.luid, gpu.name.as_deref(), gpu.dedicated_total), (GPU, Some("Loom 9"), Some(4_096)));
        assert_eq!(gpu.engines.as_ref().unwrap()[0].busiest_pct, 20.0);
        assert_eq!(gpu.memory, Some(GpuMemory { gpu: GPU, dedicated: Some(120), shared: Some(5) }));
        assert_eq!(sample.left_out, 0);
        assert!(sample.sources.failed().any(|(source, why)| source == "machine" && *why == DENIED));
    }

    // a missing GPU is reported as the reason, and GPU usage is `None`, not zero
    #[test]
    fn missing_gpu_is_not_zero() {
        let (mut history, adapters, start) = (History::default(), adapters(), Instant::now());
        for second in 0..2 {
            let sample = history.sample(Readings {
                engines: Err(Error::Absent("GPU")),
                memory: Err(Error::Absent("GPU")),
                ..readings(&adapters[1..], start, second)
            });
            assert_eq!(sample.gpus, []);
            assert_eq!((&sample.processes[0].engines, &sample.processes[0].gpu_memory), (&None, &None));
            let failed: Vec<_> =
                sample.sources.failed().map(|(source, why)| format!("{source}: {why}")).collect();
            assert!(failed.contains(&"GPU engines: GPU: not on this PC".to_owned()), "{failed:?}");
            assert!(failed.contains(&"GPU memory: GPU: not on this PC".to_owned()), "{failed:?}");
        }
    }

    // counters without a valid value are a failed source, and the next interval spans the failure
    #[test]
    fn empty_counters_are_no_data() {
        let (mut history, adapters, start) = (History::default(), adapters(), Instant::now());
        history.sample(readings(&adapters, start, 0));
        let at = start + Duration::from_secs(1);
        let sample = history.sample(Readings {
            engines: Ok(EngineReading { at, counted: Counted::default() }),
            memory: Ok(Default::default()),
            ..readings(&adapters, start, 1)
        });
        assert_eq!((&sample.sources.engines, &sample.sources.gpu_memory), (&Err(NO_DATA), &Err(NO_DATA)));
        assert_eq!((&sample.processes[0].engines, &sample.processes[0].gpu_memory), (&None, &None));
        // the same goes for counters with only invalid values
        let mut invalid = readings(&adapters, start, 1);
        let counted = &mut invalid.engines.as_mut().unwrap().counted;
        counted.items.iter_mut().for_each(|item| item.value = None);
        let sample = history.sample(invalid);
        assert_eq!((&sample.sources.engines, &sample.processes[0].engines), (&Err(NO_DATA), &None));
        // the next interval starts at the last good reading
        let sample = history.sample(readings(&adapters, start, 2));
        assert_eq!(sample.gpu_interval, Some(Duration::from_secs(2)));
    }

    // after a failed process list, the interval starts at the last list that was read
    #[test]
    fn interval_spans_failed_list() {
        let (mut history, adapters, start) = (History::default(), adapters(), Instant::now());
        history.sample(readings(&adapters, start, 1));
        let failed = history.sample(Readings { processes: Err(DENIED), ..readings(&adapters, start, 2) });
        assert_eq!(failed.sources.processes, Err(DENIED));
        assert_eq!((failed.interval, failed.processes.len(), failed.ended.len()), (None, 0, 0));
        assert_eq!(failed.gpu_interval, Some(Duration::from_secs(1)));
        // GPU usage is still reported
        assert_eq!(failed.unlisted.iter().map(|other| other.pid).collect::<Vec<_>>(), [12, 44]);

        let sample = history.sample(readings(&adapters, start, 4));
        assert_eq!(sample.interval, Some(Duration::from_secs(3)));
        assert_eq!(sample.processes[0].used, Some(listed(12, 3, "potter.exe", 3).total));
    }

    // a failed GPU list loses no usage, only the GPU's name and total memory
    #[test]
    fn failed_gpu_list_keeps_figures() {
        let (mut history, start) = (History::default(), Instant::now());
        for second in 0..2 {
            history.sample(Readings { gpus: Err(DENIED), ..readings(&[], start, second) });
        }
        let sample = history.sample(Readings { gpus: Err(DENIED), ..readings(&[], start, 2) });
        assert_eq!(sample.sources.gpus, Err(DENIED));
        let gpu = sample.gpus.iter().find(|gpu| gpu.luid == GPU).unwrap();
        assert_eq!((&gpu.name, gpu.dedicated_total), (&None, None));
        assert_eq!(gpu.engines.as_ref().unwrap()[0].busiest_pct, 20.0);
        assert!(!sample.processes[0].engines.as_ref().unwrap().is_empty());
    }

    // CPU time needs the counts of all processors in two consecutive calls
    #[test]
    fn processor_time_needs_two_counts() {
        let (mut history, adapters, start) = (History::default(), adapters(), Instant::now());
        let seconds = Duration::from_secs;
        let table = [(Some(1), None), (Some(3), Some(2)), (None, None), (Some(9), None), (Some(10), Some(1))];
        for (second, (counted, expected)) in table.into_iter().enumerate() {
            let machine = Machine {
                processors: 2,
                time: None,
                memory_total: 70,
                memory_available: 20,
                commit: 30,
                commit_limit: 90,
            };
            let counts = counted.map(|count| ProcessorCounts {
                idle: seconds(count),
                kernel: seconds(3 * count),
                user: seconds(5 * count),
            });
            let machine = Ok((machine, counts));
            let sample = history.sample(Readings { machine, ..readings(&adapters, start, second as u64) });
            let expected = expected.map(|count| ProcessorTime {
                idle: seconds(count),
                kernel: seconds(2 * count),
                user: seconds(5 * count),
            });
            assert_eq!(sample.machine.unwrap().time, expected);
            assert_eq!(sample.sources.machine, Ok(()));
        }
    }

    // left-out engine and memory counters are summed, from the second call on
    #[test]
    fn first_call_leaves_nothing_out() {
        let (mut history, adapters, start) = (History::default(), adapters(), Instant::now());
        for (second, left_out) in [(0, 0), (1, 5)] {
            let mut readings = readings(&adapters, start, second);
            readings.engines.as_mut().unwrap().counted.unread = 3;
            readings.memory.as_mut().unwrap()[3].unread = 2;
            assert_eq!(history.sample(readings).left_out, left_out);
        }
    }
}
