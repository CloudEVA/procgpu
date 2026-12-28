use std::ffi::OsStr;
use std::io::Write;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use std::{env, fs, hint, process, thread};

use procgpu::{Error, Process, Sample, Sampler};
use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::RemoteDesktop::ProcessIdToSessionId;
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{
    CREATE_NO_WINDOW, GetActiveProcessorGroupCount, GetCurrentProcess, GetProcessIoCounters, GetProcessTimes,
    IO_COUNTERS,
};

fn this_process(sample: &Sample) -> &Process {
    sample.processes.iter().find(|row| row.pid == process::id()).expect("this process is listed")
}

// this process's values from the documented calls
struct Documented {
    created: SystemTime,
    kernel: Duration,
    user: Duration,
    read: u64,
    written: u64,
}

fn documented() -> Documented {
    let [mut created, mut ended, mut kernel, mut user] = [FILETIME::default(); 4];
    // SAFETY: the handle refers to this process, and the four out pointers are valid.
    let ok =
        unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut ended, &mut kernel, &mut user) };
    assert_ne!(ok, 0);
    let mut io = IO_COUNTERS::default();
    // SAFETY: the handle refers to this process, and the out pointer is valid.
    assert_ne!(unsafe { GetProcessIoCounters(GetCurrentProcess(), &mut io) }, 0);
    // in units of 100 ns, and `created` counts from 1601
    let [created, kernel, user] = [created, kernel, user].map(|time| {
        Duration::from_nanos(((u64::from(time.dwHighDateTime) << 32) | u64::from(time.dwLowDateTime)) * 100)
    });
    Documented {
        created: UNIX_EPOCH + (created - Duration::from_secs(11_644_473_600)),
        kernel,
        user,
        read: io.ReadTransferCount,
        written: io.WriteTransferCount,
    }
}

fn work() {
    let mut work = 1u64;
    for step in 0..20_000_000 {
        work = hint::black_box(work.wrapping_mul(31).wrapping_add(step));
    }
}

// this process is listed with its name, session and memory, and with its usage from the second sample on
#[test]
fn measures_this_process() {
    let mut sampler = Sampler::new();
    let first = sampler.sample();
    assert_eq!((first.interval, first.gpu_interval, first.left_out), (None, None, 0));
    assert_eq!(this_process(&first).used, None);
    assert_eq!(this_process(&first).engines, None);

    work();
    thread::sleep(Duration::from_millis(50));
    let sample = sampler.sample();
    assert!(sample.interval.unwrap() >= Duration::from_millis(50));

    let row = this_process(&sample);
    let mut session = 0;
    // SAFETY: the out pointer is valid.
    assert_ne!(unsafe { ProcessIdToSessionId(process::id(), &mut session) }, 0);
    assert_eq!((row.created, row.session), (documented().created, session));
    assert_eq!(Some(OsStr::new(&row.name)), env::current_exe().unwrap().file_name());
    let used = row.used.unwrap();
    assert!(used.cycles > 20_000_000 && used.cycles <= row.total.cycles);
    assert!(row.memory.private_working_set > 0 && row.memory.commit > 0);
    assert!(row.memory.private_working_set <= row.memory.working_set);
}

// a process's CPU times and I/O bytes match the documented Windows calls
#[test]
fn totals_match_documented_calls() {
    let scrap = Path::new(env!("CARGO_TARGET_TMPDIR")).join("written");
    fs::write(&scrap, vec![0u8; 4 << 20]).unwrap();
    fs::remove_file(&scrap).unwrap();
    let mut sampler = Sampler::new();
    sampler.sample();
    // far enough apart that the test fails if the two are swapped
    let before = loop {
        work();
        let now = documented();
        if now.user > 3 * now.kernel {
            break now;
        }
    };
    let total = this_process(&sampler.sample()).total;
    let after = documented();
    assert!(after.kernel < before.user && after.read < before.written);
    assert!((before.kernel..=after.kernel).contains(&total.kernel));
    assert!((before.user..=after.user).contains(&total.user));
    assert!((before.read..=after.read).contains(&total.read_bytes));
    assert!((before.written..=after.written).contains(&total.written_bytes));
}

// the machine's memory is reported, and its CPU time if the PC has one processor group
#[test]
fn measures_machine() {
    let mut sampler = Sampler::new();
    assert_eq!(sampler.sample().machine.unwrap().time, None);
    thread::sleep(Duration::from_millis(200));
    let sample = sampler.sample();
    assert_eq!(sample.sources.machine, Ok(()));
    let machine = sample.machine.unwrap();
    assert!(machine.processors > 0);
    // SAFETY: the call takes no arguments.
    assert_eq!(machine.time.is_some(), unsafe { GetActiveProcessorGroupCount() } == 1);
    assert!(machine.time.is_none_or(|time| time.idle + time.kernel + time.user > Duration::ZERO));
    let mut memory = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: the struct is writable and holds its own size, as the call requires.
    assert_ne!(unsafe { GlobalMemoryStatusEx(&mut memory) }, 0);
    assert_eq!(machine.memory_total, memory.ullTotalPhys);
    assert!(machine.memory_available <= machine.memory_total);
    assert!(machine.commit <= machine.commit_limit && machine.commit > 0);
}

// processes of other accounts are measured without administrator rights
// pid 4 is the System process, and dwm.exe draws the desktop: both run under another account
#[test]
fn measures_other_accounts() {
    let mut sampler = Sampler::new();
    sampler.sample();
    thread::sleep(Duration::from_millis(100));
    let sample = sampler.sample();
    let kernel = sample.processes.iter().find(|row| row.pid == 4).unwrap();
    assert!(kernel.total.cycles > 0 && kernel.memory.working_set > 0);
    assert!(kernel.used.is_some());

    let mut desktops = sample.processes.iter().filter(|row| row.name == "dwm.exe").peekable();
    if sample.sources.gpu_memory.is_ok() && desktops.peek().is_some() {
        assert!(desktops.any(|row| row.gpu_memory.as_ref().is_some_and(|held| !held.is_empty())));
    }
}

// GPUs are measured, or reported as absent on a PC without one
#[test]
fn gpus_measured_or_absent() {
    let mut sampler = Sampler::new();
    sampler.sample();
    thread::sleep(Duration::from_millis(200));
    let sample = sampler.sample();
    assert_eq!(sample.sources.gpus, Ok(()));
    if sample.gpus.is_empty() {
        for answer in [&sample.sources.engines, &sample.sources.gpu_memory] {
            assert_eq!(answer, &Err(Error::Absent("GPU")));
        }
        assert!(sample.processes.iter().all(|row| row.engines.is_none() && row.gpu_memory.is_none()));
        return;
    }
    assert_eq!((&sample.sources.engines, &sample.sources.gpu_memory), (&Ok(()), &Ok(())));
    assert!(sample.gpu_interval.unwrap() >= Duration::from_millis(100));
    assert!(sample.processes.iter().all(|row| row.engines.is_some() && row.gpu_memory.is_some()));
    let of_processes = sample.processes.iter().flat_map(|row| row.engines.iter().flatten());
    let of_gpus = sample.gpus.iter().flat_map(|gpu| gpu.engines.iter().flatten());
    for used in of_processes.chain(of_gpus) {
        assert!((0.0..=100.0).contains(&used.busiest_pct) && used.engines > 0, "{used:?}");
        assert!(sample.gpus.iter().any(|gpu| gpu.luid == used.gpu), "{used:?}");
    }
}

// a child process is listed with its usage since it started, and reported once after it exits
#[test]
fn tracks_child_process() {
    let mut sampler = Sampler::new();
    sampler.sample();
    let mut child = waiting_child();
    let began = sampler.sample();
    let row = began.processes.iter().find(|row| row.pid == child.id()).expect("the child is listed").clone();
    assert_eq!((row.name.as_str(), row.used), ("cmd.exe", Some(row.total)));
    assert_eq!(row.parent_pid, process::id());

    child.stdin.take().unwrap().write_all(b"exit\r\n").unwrap();
    child.wait().unwrap();
    let is_child = |pid, created| (pid, created) == (row.pid, row.created);
    let after = sampler.sample();
    assert!(!after.processes.iter().any(|other| is_child(other.pid, other.created)));
    let ended: Vec<_> = after.ended.iter().filter(|other| is_child(other.pid, other.created)).collect();
    assert_eq!(ended.len(), 1);
    assert_eq!((ended[0].name.as_str(), ended[0].total), ("cmd.exe", row.total));
    assert!(!sampler.sample().ended.iter().any(|other| is_child(other.pid, other.created)));
}

// waits for input, so it runs until it is told to exit
fn waiting_child() -> Child {
    let windows = PathBuf::from(env::var_os("SystemRoot").unwrap());
    Command::new(windows.join(r"System32\cmd.exe"))
        .args(["/d", "/q"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .unwrap()
}

// a sampler can move to another thread and continues from its last sample
#[test]
fn sampler_moves_between_threads() {
    let mut sampler = Sampler::new();
    sampler.sample();
    let sample = thread::spawn(move || sampler.sample()).join().unwrap();
    assert!(sample.interval.is_some());
}

// NVIDIA GPUs have plausible readings, or the source says why there are none
#[cfg(feature = "nvidia")]
#[test]
fn nvidia_readings_or_reason() {
    let sample = Sampler::new().sample();
    assert!(!sample.nvidia.is_empty() || sample.sources.nvidia.is_err());
    for gpu in &sample.nvidia {
        assert!(!gpu.name.is_empty());
        assert!(gpu.temperature_c.is_none_or(|celsius| celsius < 150), "{gpu:?}");
        assert!(gpu.power_w.is_none_or(|watts| watts >= 0.0), "{gpu:?}");
        assert!(gpu.luid.is_none_or(|luid| sample.gpus.iter().any(|other| other.luid == luid)));
    }
}
