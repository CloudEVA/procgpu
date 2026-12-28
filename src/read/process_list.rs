use std::mem::offset_of;
use std::slice;
use std::time::{Duration, Instant, UNIX_EPOCH};

use windows_sys::Wdk::System::SystemInformation::{NtQuerySystemInformation, SystemProcessInformation};
use windows_sys::Win32::Foundation::{STATUS_INFO_LENGTH_MISMATCH, UNICODE_STRING};
use windows_sys::Win32::System::WindowsProgramming::SYSTEM_PROCESS_INFORMATION as Entry;

use crate::error::{Error, Result};
use crate::processes::Listed;
use crate::sample::{Memory, Usage};
use crate::ticks::ticks;

const CALL: &str = "NtQuerySystemInformation";
const TRIES: usize = 8;
const FIRST_SIZE: usize = 512 * 1024;
const FROM_1601_TO_1970: Duration = Duration::from_secs(11_644_473_600);

// `Reserved1` and `Reserved7` are undocumented: each holds six 64-bit counters, in this order
const PRIVATE_WORKING_SET: usize = 0;
const CYCLES: usize = 2;
const CREATED: usize = 3;
const USER: usize = 4;
const KERNEL: usize = 5;
const READ_BYTES: usize = 3;
const WRITTEN_BYTES: usize = 4;

const _: () = {
    assert!(size_of::<Entry>() == 256);
    assert!(offset_of!(Entry, Reserved1) == 8);
    assert!(offset_of!(Entry, ImageName) == 56);
    assert!(offset_of!(Entry, UniqueProcessId) == 80);
    assert!(offset_of!(Entry, Reserved2) == 88);
    assert!(offset_of!(Entry, SessionId) == 100);
    assert!(offset_of!(Entry, WorkingSetSize) == 144);
    assert!(offset_of!(Entry, PagefileUsage) == 184);
    assert!(offset_of!(Entry, Reserved7) == 208);
};

pub(crate) struct ProcessList {
    // `u64` for the alignment of the entries
    buffer: Vec<u64>,
}

impl Default for ProcessList {
    fn default() -> Self {
        Self { buffer: vec![0; FIRST_SIZE / 8] }
    }
}

impl ProcessList {
    pub fn read(&mut self) -> Result<(Instant, Vec<Listed>)> {
        for _ in 0..TRIES {
            let size = u32::try_from(self.buffer.len() * 8).unwrap_or(u32::MAX);
            let mut needed = 0;
            let at = Instant::now();
            // SAFETY: the buffer is writable for `size` bytes, and `needed` is a valid out pointer.
            let status = unsafe {
                NtQuerySystemInformation(
                    SystemProcessInformation,
                    self.buffer.as_mut_ptr().cast(),
                    size,
                    &mut needed,
                )
            };
            if status == STATUS_INFO_LENGTH_MISMATCH {
                // room for processes that start before the next attempt
                self.buffer.resize(needed.max(size) as usize / 8 * 5 / 4, 0);
                continue;
            }
            if status < 0 {
                return Err(Error::Nt { call: CALL, status });
            }
            return Ok((at, entries(&bytes(&self.buffer)[..needed.min(size) as usize])?));
        }
        Err(malformed(format!("the list outgrew its buffer {TRIES} times")))
    }
}

fn bytes(buffer: &[u64]) -> &[u8] {
    // SAFETY: same memory, same lifetime, and every byte of a u64 is a valid u8.
    unsafe { slice::from_raw_parts(buffer.as_ptr().cast(), size_of_val(buffer)) }
}

fn entries(answer: &[u8]) -> Result<Vec<Listed>> {
    let mut list = Vec::new();
    let mut at = 0;
    loop {
        let Some(entry) = answer.get(at..).and_then(|rest| rest.get(..size_of::<Entry>())) else {
            return Err(malformed(format!("the entry at {at} runs past {} bytes", answer.len())));
        };
        // SAFETY: the slice is as long as an entry, and any bytes make a valid one.
        let entry = unsafe { entry.as_ptr().cast::<Entry>().read_unaligned() };
        // pid 0 is CPU idle time, not a process
        if !entry.UniqueProcessId.is_null() {
            list.push(listed(&entry, answer)?);
        }
        if entry.NextEntryOffset == 0 {
            return Ok(list);
        }
        at += entry.NextEntryOffset as usize;
    }
}

fn listed(entry: &Entry, answer: &[u8]) -> Result<Listed> {
    let (counters, _) = entry.Reserved1.as_chunks();
    let counter = |at: usize| u64::from_ne_bytes(counters[at]);
    let created = (UNIX_EPOCH - FROM_1601_TO_1970).checked_add(ticks(counter(CREATED)));
    Ok(Listed {
        pid: entry.UniqueProcessId as usize as u32,
        created: created.ok_or_else(|| malformed("process creation time is out of range".into()))?,
        name: name(&entry.ImageName, answer)?,
        // documented as InheritedFromUniqueProcessId, a name windows-sys does not have
        parent_pid: entry.Reserved2 as usize as u32,
        session: entry.SessionId,
        total: Usage {
            kernel: ticks(counter(KERNEL)),
            user: ticks(counter(USER)),
            cycles: counter(CYCLES),
            read_bytes: entry.Reserved7[READ_BYTES].cast_unsigned(),
            written_bytes: entry.Reserved7[WRITTEN_BYTES].cast_unsigned(),
        },
        memory: Memory {
            working_set: entry.WorkingSetSize as u64,
            private_working_set: counter(PRIVATE_WORKING_SET),
            commit: entry.PagefileUsage as u64,
        },
    })
}

// the name follows its entry in the same buffer
fn name(text: &UNICODE_STRING, answer: &[u8]) -> Result<String> {
    let len = usize::from(text.Length);
    if len == 0 {
        return Ok(String::new());
    }
    let start = (text.Buffer as usize).checked_sub(answer.as_ptr() as usize);
    let bytes = start.and_then(|start| answer.get(start..start.checked_add(len)?));
    let (units, half) =
        bytes.ok_or_else(|| malformed("a name lies outside the list".into()))?.as_chunks::<2>();
    if !half.is_empty() {
        return Err(malformed(format!("a name has an odd length, {len} bytes")));
    }
    let units: Vec<u16> = units.iter().map(|unit| u16::from_ne_bytes(*unit)).collect();
    Ok(String::from_utf16_lossy(&units))
}

fn malformed(why: String) -> Error {
    Error::Malformed { call: CALL, why }
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use super::*;

    const ENTRY: usize = size_of::<Entry>() / 8;
    const NAME: &str = "potter.exe";

    // the idle entry, then one process followed by its name
    fn list() -> Vec<u64> {
        let mut buffer = vec![0u64; 2 * ENTRY + 4];
        let name = buffer[2 * ENTRY..].as_mut_ptr().cast::<u16>();
        for (at, unit) in NAME.encode_utf16().enumerate() {
            // SAFETY: the name's ten units fit in the four u64 after the entries.
            unsafe { name.add(at).write(unit) };
        }
        let idle = Entry { NextEntryOffset: size_of::<Entry>() as u32, ..Default::default() };
        let mut potter = Entry {
            UniqueProcessId: ptr::without_provenance_mut(12),
            ImageName: UNICODE_STRING { Length: 20, MaximumLength: 20, Buffer: name },
            Reserved2: ptr::without_provenance_mut(8),
            SessionId: 3,
            WorkingSetSize: 900,
            PagefileUsage: 700,
            Reserved7: [1, 2, 3, 4_000, 5_000, 6_000],
            ..Default::default()
        };
        let created = 11_644_473_600 * 10_000_000 + 5;
        let counters: [u64; 6] = [500, 0, 77_000, created, 30_000_000, 10_000_000];
        for (bytes, counter) in potter.Reserved1.as_chunks_mut().0.iter_mut().zip(counters) {
            *bytes = counter.to_ne_bytes();
        }
        let start = buffer.as_mut_ptr().cast::<Entry>();
        // SAFETY: the buffer has room for both entries, and u64 is aligned enough for them.
        unsafe {
            start.write(idle);
            start.add(1).write(potter);
        }
        buffer
    }

    // every field of an entry is read from its offset, and the idle entry is not a process
    #[test]
    fn reads_entry_fields() {
        let expected = Listed {
            pid: 12,
            created: UNIX_EPOCH + Duration::from_nanos(500),
            name: NAME.into(),
            parent_pid: 8,
            session: 3,
            total: Usage {
                kernel: Duration::from_secs(1),
                user: Duration::from_secs(3),
                cycles: 77_000,
                read_bytes: 4_000,
                written_bytes: 5_000,
            },
            memory: Memory { working_set: 900, private_working_set: 500, commit: 700 },
        };
        assert_eq!(entries(bytes(&list())), Ok(vec![expected]));
    }

    // a truncated list, or one whose names lie outside it, is an error
    #[test]
    fn malformed_list_is_error() {
        let whole = list();
        let whole_bytes = bytes(&whole);
        for cut in [0, 8 * ENTRY - 1, 16 * ENTRY - 1] {
            assert!(matches!(entries(&whole_bytes[..cut]), Err(Error::Malformed { .. })), "{cut}");
        }
        // the last unit of the name is cut off
        let end_of_name = 16 * ENTRY + 2 * NAME.len();
        assert!(entries(&whole_bytes[..end_of_name]).is_ok());
        assert!(matches!(entries(&whole_bytes[..end_of_name - 1]), Err(Error::Malformed { .. })));
        // the list is complete, but the name is in another buffer
        assert!(matches!(entries(bytes(&whole.clone())), Err(Error::Malformed { .. })));
    }

    // a name of odd length or not fully inside the list is rejected, an empty one never is
    #[test]
    fn rejects_name_outside_list() {
        let buffer: Vec<u64> = vec![u64::from_ne_bytes(*b"p\0o\0t\0s\0"); 2];
        let answer = bytes(&buffer);
        let named = |offset: usize, length| {
            let start = answer.as_ptr().wrapping_add(offset).cast_mut().cast();
            name(&UNICODE_STRING { Length: length, MaximumLength: length, Buffer: start }, answer)
        };
        assert_eq!(named(2, 6).as_deref(), Ok("ots"));
        assert_eq!(named(8, 8).as_deref(), Ok("pots"));
        for empty in [0, 16, 9_000] {
            assert_eq!(named(empty, 0).as_deref(), Ok(""));
        }
        let before = 0usize.wrapping_sub(2);
        let far = (usize::MAX - 1).wrapping_sub(answer.as_ptr() as usize);
        for (offset, length) in [(0, 3), (0, 18), (14, 4), (16, 2), (before, 4), (far, 4)] {
            assert!(matches!(named(offset, length), Err(Error::Malformed { .. })), "{offset}, {length}");
        }
    }

    // a list that outgrows its buffer is read again into a larger one
    #[test]
    fn grows_small_buffer() {
        let mut small = ProcessList { buffer: vec![0; 8] };
        let (_, list) = small.read().unwrap();
        assert!(list.iter().any(|process| process.pid == std::process::id()));
    }
}
