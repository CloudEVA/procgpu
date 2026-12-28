use std::time::Instant;
use std::{ptr, slice};

use windows_sys::Win32::System::Performance::{
    PDH_CSTATUS_NEW_DATA, PDH_CSTATUS_NO_INSTANCE, PDH_CSTATUS_VALID_DATA, PDH_HCOUNTER, PDH_HQUERY,
    PDH_MORE_DATA, PDH_NO_DATA, PDH_RAW_COUNTER_ITEM_W, PdhAddEnglishCounterW, PdhCloseQuery,
    PdhCollectQueryData, PdhGetRawCounterArrayW, PdhOpenQueryW,
};
use windows_sys::core::{PCWSTR, w};

use crate::error::{Error, Result};

// the raw value is the engine's busy time, which misses nothing between two calls, unlike a percentage
pub(crate) const ENGINES: [PCWSTR; 1] = [w!(r"\GPU Engine(*)\Utilization Percentage")];
pub(crate) const MEMORY: [PCWSTR; 4] = [
    w!(r"\GPU Process Memory(*)\Dedicated Usage"),
    w!(r"\GPU Process Memory(*)\Shared Usage"),
    w!(r"\GPU Adapter Memory(*)\Dedicated Usage"),
    w!(r"\GPU Adapter Memory(*)\Shared Usage"),
];

const TRIES: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Item {
    pub instance: String,
    // `None` if Windows marks it as invalid
    pub value: Option<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Value {
    pub first: i64,
    // time counters use this timestamp to measure the sample interval
    pub second: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Counted {
    pub items: Vec<Item>,
    // items whose name lies outside the returned buffer
    pub unread: u32,
}

impl Counted {
    pub fn is_empty(&self) -> bool {
        self.items.iter().all(|item| item.value.is_none())
    }
}

pub(crate) struct Query {
    handle: PDH_HQUERY,
    counters: Vec<PDH_HCOUNTER>,
    // `u64` for the alignment of the items
    buffer: Vec<u64>,
}

// SAFETY: the handles are not bound to the thread that opened them, and every use takes `&mut self`.
unsafe impl Send for Query {}

impl Query {
    pub fn open(paths: &[PCWSTR]) -> Result<Self> {
        let mut handle = ptr::null_mut();
        // SAFETY: a null source means the counters of this PC, and `handle` is a valid out pointer.
        check("PdhOpenQueryW", unsafe { PdhOpenQueryW(ptr::null(), 0, &mut handle) })?;
        let mut query = Self { handle, counters: Vec::with_capacity(paths.len()), buffer: Vec::new() };
        for path in paths {
            let mut counter = ptr::null_mut();
            // SAFETY: the query is open, the path is null-terminated, and `counter` is a valid out pointer.
            let status = unsafe { PdhAddEnglishCounterW(query.handle, *path, 0, &mut counter) };
            check("PdhAddEnglishCounterW", status)?;
            query.counters.push(counter);
        }
        Ok(query)
    }

    pub fn collect(&mut self) -> Result<Instant> {
        // SAFETY: the query is open.
        let status = unsafe { PdhCollectQueryData(self.handle) };
        let at = Instant::now();
        // having no instances is not an error here
        if status != PDH_NO_DATA {
            check("PdhCollectQueryData", status)?;
        }
        Ok(at)
    }

    pub fn counted(&mut self, counter: usize) -> Result<Counted> {
        const CALL: &str = "PdhGetRawCounterArrayW";
        for _ in 0..TRIES {
            let mut size = u32::try_from(self.buffer.len() * 8).unwrap_or(u32::MAX);
            let mut count = 0;
            let items = if size == 0 { ptr::null_mut() } else { self.buffer.as_mut_ptr().cast() };
            // SAFETY: `items` is writable for `size` bytes, or null where that is 0.
            let status =
                unsafe { PdhGetRawCounterArrayW(self.counters[counter], &mut size, &mut count, items) };
            match status {
                PDH_MORE_DATA => self.buffer.resize((size as usize).div_ceil(8), 0),
                PDH_NO_DATA | PDH_CSTATUS_NO_INSTANCE => return Ok(Counted::default()),
                _ => {
                    check(CALL, status)?;
                    return self.items(count as usize);
                }
            }
        }
        Err(Error::Malformed { call: CALL, why: format!("the answer outgrew its buffer {TRIES} times") })
    }

    fn items(&self, count: usize) -> Result<Counted> {
        if count.saturating_mul(size_of::<PDH_RAW_COUNTER_ITEM_W>()) > size_of_val(self.buffer.as_slice()) {
            let why = format!("{count} items do not fit into the answer");
            return Err(Error::Malformed { call: "PdhGetRawCounterArrayW", why });
        }
        // SAFETY: `count` items fit in the buffer, as checked above, and the buffer is aligned for them.
        let items =
            unsafe { slice::from_raw_parts(self.buffer.as_ptr().cast::<PDH_RAW_COUNTER_ITEM_W>(), count) };
        let mut counted = Counted::default();
        for item in items {
            let Some(instance) = text(item.szName, &self.buffer) else {
                counted.unread += 1;
                continue;
            };
            let raw = &item.RawValue;
            let valid = matches!(raw.CStatus, PDH_CSTATUS_VALID_DATA | PDH_CSTATUS_NEW_DATA);
            let value = valid.then_some(Value { first: raw.FirstValue, second: raw.SecondValue });
            counted.items.push(Item { instance, value });
        }
        Ok(counted)
    }
}

impl Drop for Query {
    fn drop(&mut self) {
        // SAFETY: the query is open and closed only here, with its counters.
        unsafe { PdhCloseQuery(self.handle) };
    }
}

fn text(start: *const u16, buffer: &[u64]) -> Option<String> {
    let inside = buffer.as_ptr_range();
    let at = start as usize;
    if at < inside.start as usize || !at.is_multiple_of(2) {
        return None;
    }
    let units = (inside.end as usize).checked_sub(at)? / 2;
    // SAFETY: from `start` to the end of the buffer there are that many units, aligned as checked above.
    let units = unsafe { slice::from_raw_parts(start, units) };
    let end = units.iter().position(|unit| *unit == 0)?;
    Some(String::from_utf16_lossy(&units[..end]))
}

fn check(call: &'static str, status: u32) -> Result<()> {
    if status == 0 { Ok(()) } else { Err(Error::Pdh { call, status }) }
}

#[cfg(test)]
mod tests {
    use windows_sys::Win32::System::Performance::PDH_CSTATUS_NO_OBJECT;

    use super::*;
    use crate::instance;

    // a counter that Windows does not have is an error
    #[test]
    fn unknown_counter_is_error() {
        let query = Query::open(&[w!(r"\Looms of this PC(*)\Threads Broken")]);
        let expected = Error::Pdh { call: "PdhAddEnglishCounterW", status: PDH_CSTATUS_NO_OBJECT };
        assert_eq!(query.err(), Some(expected));
    }

    // a counter that every Windows has is read, each value with its instance name
    #[test]
    fn reads_standard_counter() {
        let mut query = Query::open(&[w!(r"\Processor Information(*)\% Processor Time")]).unwrap();
        query.collect().unwrap();
        let counted = query.counted(0).unwrap();
        assert!(!counted.is_empty());
        assert!(counted.items.iter().all(|item| !item.instance.is_empty()));
        assert!(counted.items.iter().filter_map(|item| item.value).all(|value| value.second > 0));
    }

    // every GPU counter name on this PC is parsed
    // a PC without a GPU has nothing to read, or not even the counter
    #[test]
    fn parses_real_counter_names() {
        if let Ok(mut query) = Query::open(&ENGINES) {
            query.collect().unwrap();
            for item in query.counted(0).unwrap().items {
                assert!(instance::engine(&item.instance).is_some(), "{}", item.instance);
            }
        }
        if let Ok(mut query) = Query::open(&MEMORY) {
            query.collect().unwrap();
            for counter in 0..MEMORY.len() {
                for item in query.counted(counter).unwrap().items {
                    let place = instance::memory(&item.instance);
                    assert_eq!(place.map(|(pid, ..)| pid.is_some()), Some(counter < 2), "{}", item.instance);
                }
            }
        }
    }
}
