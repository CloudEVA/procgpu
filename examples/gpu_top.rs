//! Prints the processes that use a GPU, once a second for 10 s: `cargo run --example gpu_top -- 10`

use std::collections::HashMap;
use std::time::Duration;
use std::{env, thread};

use procgpu::{EngineUse, Luid, Sample, Sampler};

fn main() {
    let seconds = env::args().nth(1).and_then(|text| text.parse().ok()).unwrap_or(5);
    let mut sampler = Sampler::new();
    sampler.sample();
    for _ in 0..seconds {
        thread::sleep(Duration::from_secs(1));
        print(&sampler.sample());
    }
}

fn print(sample: &Sample) {
    println!();
    let names: HashMap<Luid, &str> =
        sample.gpus.iter().filter_map(|gpu| Some((gpu.luid, gpu.name.as_deref()?))).collect();
    let engine = |used: &EngineUse| {
        let gpu = names.get(&used.gpu).map_or_else(|| used.gpu.to_string(), |name| (*name).to_owned());
        println!("  {:5.1} %  {:<14} {gpu}", used.busiest_pct, used.kind);
    };

    let mut busy: Vec<_> = sample
        .processes
        .iter()
        .filter_map(|process| Some((process, process.engines.as_deref().filter(|used| !used.is_empty())?)))
        .collect();
    busy.sort_by(|(_, a), (_, b)| b[0].busiest_pct.total_cmp(&a[0].busiest_pct));
    for (process, engines) in busy {
        // if the value of one GPU is unknown, so is the sum
        let held: Option<u64> =
            process.gpu_memory.as_ref().and_then(|held| held.iter().map(|memory| memory.dedicated).sum());
        let held = held.map_or("unavailable".to_owned(), |bytes| format!("{} MiB", bytes >> 20));
        println!("{} (pid {}), dedicated memory: {held}", process.name, process.pid);
        engines.iter().for_each(engine);
    }
    for (source, why) in sample.sources.failed() {
        eprintln!("{source}: {why}");
    }
}
