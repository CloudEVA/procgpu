use std::collections::{BTreeMap, HashMap, HashSet};

use crate::gpu::{GpuMemory, Luid};
use crate::instance;
use crate::read::counters::{Counted, Item};

// dedicated and shared per process, then dedicated and shared per GPU
pub(crate) type MemoryReading = [Counted; 4];

pub(crate) struct MemoryFigures {
    pub by_process: HashMap<u32, Vec<GpuMemory>>,
    pub by_gpu: HashMap<Luid, GpuMemory>,
    pub left_out: u32,
}

pub(crate) fn figures(reading: MemoryReading, ignored: &HashSet<Luid>) -> MemoryFigures {
    let mut left_out = 0;
    let mut read: BTreeMap<(Option<u32>, Luid, u32), [Option<u64>; 2]> = BTreeMap::new();
    for (half, counted) in [0, 1, 0, 1].into_iter().zip(reading) {
        left_out += counted.unread;
        for Item { instance, value } in counted.items {
            let Some(place) = instance::memory(&instance) else {
                left_out += 1;
                continue;
            };
            if ignored.contains(&place.1) {
                continue;
            }
            let halves = read.entry(place).or_default();
            match value.and_then(|value| u64::try_from(value.first).ok()) {
                Some(bytes) => *halves[half].get_or_insert_default() += bytes,
                None => left_out += 1,
            }
        }
    }

    // linked GPUs share one LUID, and a value that one of them lacks is unknown for the group
    let mut sets: BTreeMap<(Option<u32>, Luid), [Option<u64>; 2]> = BTreeMap::new();
    for ((pid, gpu, _), halves) in read {
        let add = |sum: Option<u64>, half: Option<u64>| Some(sum? + half?);
        sets.entry((pid, gpu))
            .and_modify(|sums| *sums = [add(sums[0], halves[0]), add(sums[1], halves[1])])
            .or_insert(halves);
    }

    let mut figures = MemoryFigures { by_process: HashMap::new(), by_gpu: HashMap::new(), left_out };
    for ((pid, gpu), [dedicated, shared]) in sets {
        let memory = GpuMemory { gpu, dedicated, shared };
        match pid {
            Some(pid) => figures.by_process.entry(pid).or_default().push(memory),
            None => {
                figures.by_gpu.insert(gpu, memory);
            }
        }
    }
    figures
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::counters::Value;

    const GPU: Luid = Luid { high: 0, low: 0xBEAD };
    const OTHER_GPU: Luid = Luid { high: 0, low: 0xFADE };

    fn counted(counts: &[(&str, i64)]) -> Counted {
        let items = counts.iter().map(|(name, count)| Item {
            instance: (*name).into(),
            value: Some(Value { first: *count, second: 0 }),
        });
        Counted { items: items.collect(), unread: 0 }
    }

    fn held(gpu: Luid, dedicated: Option<u64>, shared: Option<u64>) -> GpuMemory {
        GpuMemory { gpu, dedicated, shared }
    }

    const POTTER: &str = "pid_12_luid_0x00000000_0x0000BEAD_phys_0";
    const POTTER_ELSEWHERE: &str = "pid_12_luid_0x00000000_0x0000FADE_phys_0";
    const WEAVER: &str = "pid_90_luid_0x00000000_0x0000BEAD_phys_0";
    const WHOLE: &str = "luid_0x00000000_0x0000BEAD_phys_0";
    const LINKED: &str = "luid_0x00000000_0x0000BEAD_phys_1";

    // dedicated and shared memory are combined per process and per GPU, and linked GPUs are summed
    #[test]
    fn combines_dedicated_and_shared() {
        let reading = [
            counted(&[(POTTER, 100), (POTTER_ELSEWHERE, 30), (WEAVER, 0)]),
            counted(&[(POTTER, 7), (POTTER_ELSEWHERE, 1), (WEAVER, 0)]),
            counted(&[(WHOLE, 400), (LINKED, 50)]),
            counted(&[(WHOLE, 60), (LINKED, 2)]),
        ];
        let figures = figures(reading, &HashSet::new());
        assert_eq!(
            figures.by_process[&12],
            [held(GPU, Some(100), Some(7)), held(OTHER_GPU, Some(30), Some(1))]
        );
        assert_eq!(figures.by_process[&90], [held(GPU, Some(0), Some(0))]);
        assert_eq!(figures.by_gpu[&GPU], held(GPU, Some(450), Some(62)));
        assert_eq!(figures.left_out, 0);
    }

    // if dedicated or shared memory is missing it is `None`, and the other is still reported
    #[test]
    fn missing_half_is_none() {
        let mut dedicated = counted(&[(POTTER, 100), (WEAVER, -5), ("_Total", 9)]);
        dedicated.unread = 3;
        let reading = [dedicated, counted(&[(WEAVER, 8)]), counted(&[]), counted(&[])];
        let figures = figures(reading, &HashSet::new());
        assert_eq!(figures.by_process[&12], [held(GPU, Some(100), None)]);
        assert_eq!(figures.by_process[&90], [held(GPU, None, Some(8))]);
        assert!(figures.by_gpu.is_empty());
        // three without a name, `_Total` and the negative value
        assert_eq!(figures.left_out, 3 + 2);
    }

    // a process without a valid value is reported as unknown, not as using nothing
    #[test]
    fn invalid_values_are_not_zero() {
        let mut none = counted(&[(POTTER, 0)]);
        none.items[0].value = None;
        let figures = figures([none.clone(), none, counted(&[]), counted(&[])], &HashSet::new());
        assert_eq!(figures.by_process[&12], [held(GPU, None, None)]);
        assert_eq!(figures.left_out, 2);
    }

    // dedicated or shared memory of linked GPUs is reported only if all of them have it
    #[test]
    fn linked_gpus_need_all_values() {
        let reading =
            [counted(&[]), counted(&[]), counted(&[(WHOLE, 400), (LINKED, 50)]), counted(&[(LINKED, 2)])];
        let one_half = figures(reading, &HashSet::new());
        assert_eq!(one_half.by_gpu[&GPU], held(GPU, Some(450), None));

        let reading = [counted(&[]), counted(&[]), counted(&[(WHOLE, 400)]), counted(&[(LINKED, 2)])];
        assert_eq!(figures(reading, &HashSet::new()).by_gpu[&GPU], held(GPU, None, None));
    }

    // an ignored GPU has no values and is not counted as left out
    #[test]
    fn skips_ignored_gpus() {
        let reading =
            [counted(&[(POTTER, -1), (WEAVER, 5)]), counted(&[(WEAVER, 5)]), counted(&[]), counted(&[])];
        let figures = figures(reading, &HashSet::from([GPU]));
        assert!(figures.by_process.is_empty());
        assert_eq!(figures.left_out, 0);
    }
}
