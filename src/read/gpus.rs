use std::ptr;
use std::time::{Duration, Instant};

#[cfg(feature = "nvidia")]
use windows_sys::Wdk::Graphics::Direct3D::{D3DKMT_ADAPTERADDRESS, KMTQAITYPE_ADAPTERADDRESS};
use windows_sys::Wdk::Graphics::Direct3D::{
    D3DKMT_ADAPTERINFO, D3DKMT_ADAPTERREGISTRYINFO, D3DKMT_ADAPTERTYPE, D3DKMT_CLOSEADAPTER,
    D3DKMT_ENUMADAPTERS2, D3DKMT_QUERYADAPTERINFO, D3DKMT_SEGMENTSIZEINFO, D3DKMTCloseAdapter,
    D3DKMTEnumAdapters2, D3DKMTQueryAdapterInfo, KMTQAITYPE_ADAPTERREGISTRYINFO, KMTQAITYPE_ADAPTERTYPE,
    KMTQAITYPE_GETSEGMENTSIZE, KMTQUERYADAPTERINFOTYPE,
};

use crate::error::{Error, Result};
use crate::gpu::Luid;
use crate::retry::Retry;

// bits of D3DKMT_ADAPTERTYPE that windows-sys does not name
const RENDERS: u32 = 1;
const DISPLAYS: u32 = 1 << 1;
const SOFTWARE: u32 = 1 << 2;

const LISTED_AGAIN: Duration = Duration::from_secs(600);
const LISTED_AGAIN_IF_WANTED: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Adapter {
    pub luid: Luid,
    pub name: Option<String>,
    pub is_gpu: bool,
    pub dedicated_total: Option<u64>,
    #[cfg(feature = "nvidia")]
    pub pci: Option<PciAddress>,
}

#[cfg(feature = "nvidia")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PciAddress {
    pub bus: u32,
    pub device: u32,
}

#[derive(Default)]
pub(crate) struct GpuList {
    pub adapters: Vec<Adapter>,
    // the counters report a GPU that is not in the list
    pub lacks_one: bool,
    read_at: Option<Instant>,
    retry: Retry,
}

impl GpuList {
    pub fn refresh(&mut self, now: Instant) -> Result<()> {
        let age = self.read_at.map(|at| now.duration_since(at));
        if is_old(age, self.lacks_one || !self.has_gpu()) {
            let list = &mut self.adapters;
            self.retry.attempt(now, || {
                let (adapters, all) = answered(adapters()?, list);
                *list = adapters;
                all
            })?;
            self.read_at = Some(now);
        }
        Ok(())
    }

    pub fn has_gpu(&self) -> bool {
        self.adapters.iter().any(|adapter| adapter.is_gpu)
    }
}

fn is_old(age: Option<Duration>, wanted: bool) -> bool {
    age.is_none_or(|age| age >= if wanted { LISTED_AGAIN_IF_WANTED } else { LISTED_AGAIN })
}

// an adapter that fails keeps its last values and does not hide the others
fn answered(answers: Vec<(Luid, Result<Adapter>)>, last: &[Adapter]) -> (Vec<Adapter>, Result<()>) {
    let mut list = Vec::with_capacity(answers.len());
    let mut failed = None;
    for (luid, answer) in answers {
        match answer {
            Ok(adapter) => list.push(adapter),
            Err(error) => {
                failed = failed.or(Some(error));
                list.extend(last.iter().find(|adapter| adapter.luid == luid).cloned());
            }
        }
    }
    (list, failed.map_or(Ok(()), Err))
}

fn adapters() -> Result<Vec<(Luid, Result<Adapter>)>> {
    let mut list = D3DKMT_ENUMADAPTERS2 { NumAdapters: 0, pAdapters: ptr::null_mut() };
    // SAFETY: without an array, the call only writes the count.
    check("D3DKMTEnumAdapters2", unsafe { D3DKMTEnumAdapters2(&mut list) })?;
    // room for one adapter that appears between the two calls
    let mut found = vec![D3DKMT_ADAPTERINFO::default(); list.NumAdapters as usize + 1];
    list.NumAdapters = found.len() as u32;
    list.pAdapters = found.as_mut_ptr();
    // SAFETY: the array has room for `NumAdapters` entries.
    check("D3DKMTEnumAdapters2", unsafe { D3DKMTEnumAdapters2(&mut list) })?;
    found.truncate(list.NumAdapters as usize);

    Ok(found
        .iter()
        .map(|adapter| {
            let luid = Luid { high: adapter.AdapterLuid.HighPart, low: adapter.AdapterLuid.LowPart };
            (luid, Handle(adapter.hAdapter).adapter(luid))
        })
        .collect())
}

// display-only adapters, such as a virtual machine's screen, have no engines
fn is_gpu(kind: u32) -> bool {
    kind & SOFTWARE == 0 && kind & (RENDERS | DISPLAYS) != DISPLAYS
}

fn text(units: &[u16]) -> Option<String> {
    let end = units.iter().position(|unit| *unit == 0)?;
    (end > 0).then(|| String::from_utf16_lossy(&units[..end]))
}

fn check(call: &'static str, status: i32) -> Result<()> {
    if status < 0 { Err(Error::Nt { call, status }) } else { Ok(()) }
}

// each kind of query fills a different struct, and all of them are plain numbers
trait Answer: Copy + Default {
    const KIND: KMTQUERYADAPTERINFOTYPE;
}

impl Answer for D3DKMT_ADAPTERTYPE {
    const KIND: KMTQUERYADAPTERINFOTYPE = KMTQAITYPE_ADAPTERTYPE;
}

impl Answer for D3DKMT_ADAPTERREGISTRYINFO {
    const KIND: KMTQUERYADAPTERINFOTYPE = KMTQAITYPE_ADAPTERREGISTRYINFO;
}

impl Answer for D3DKMT_SEGMENTSIZEINFO {
    const KIND: KMTQUERYADAPTERINFOTYPE = KMTQAITYPE_GETSEGMENTSIZE;
}

#[cfg(feature = "nvidia")]
impl Answer for D3DKMT_ADAPTERADDRESS {
    const KIND: KMTQUERYADAPTERINFOTYPE = KMTQAITYPE_ADAPTERADDRESS;
}

struct Handle(u32);

impl Handle {
    fn adapter(&self, luid: Luid) -> Result<Adapter> {
        let kind = self.query::<D3DKMT_ADAPTERTYPE>()?;
        let info = self.query::<D3DKMT_ADAPTERREGISTRYINFO>().ok();
        let size = self.query::<D3DKMT_SEGMENTSIZEINFO>().ok();
        #[cfg(feature = "nvidia")]
        let at = self.query::<D3DKMT_ADAPTERADDRESS>().ok();
        Ok(Adapter {
            luid,
            name: info.and_then(|info| text(&info.AdapterString)),
            // SAFETY: both members of the union are the same 32 bits.
            is_gpu: is_gpu(unsafe { kind.Anonymous.Value }),
            dedicated_total: size.map(|size| size.DedicatedVideoMemorySize),
            #[cfg(feature = "nvidia")]
            pci: at.map(|at| PciAddress { bus: at.BusNumber, device: at.DeviceNumber }),
        })
    }

    fn query<T: Answer>(&self) -> Result<T> {
        let mut answer = T::default();
        let mut query = D3DKMT_QUERYADAPTERINFO {
            hAdapter: self.0,
            Type: T::KIND,
            pPrivateDriverData: (&raw mut answer).cast(),
            PrivateDriverDataSize: size_of::<T>() as u32,
        };
        // SAFETY: `answer` is writable for the size given, and is the struct Windows fills for this kind.
        check("D3DKMTQueryAdapterInfo", unsafe { D3DKMTQueryAdapterInfo(&mut query) })?;
        Ok(answer)
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        let handle = D3DKMT_CLOSEADAPTER { hAdapter: self.0 };
        // SAFETY: the handle came from D3DKMTEnumAdapters2 and is closed only here.
        unsafe { D3DKMTCloseAdapter(&handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // software and display-only adapters are not GPUs, a compute-only adapter is
    #[test]
    fn excludes_software_and_display_adapters() {
        assert!(is_gpu(RENDERS));
        assert!(is_gpu(RENDERS | DISPLAYS));
        assert!(is_gpu(0), "one that only computes");
        assert!(!is_gpu(DISPLAYS));
        assert!(!is_gpu(RENDERS | SOFTWARE));
    }

    // an adapter that fails keeps its last values and does not hide the others
    #[test]
    fn silent_adapter_keeps_last_answer() {
        let adapter = |low, name: &str| Adapter {
            luid: Luid { high: 0, low },
            name: Some(name.into()),
            is_gpu: true,
            dedicated_total: None,
            #[cfg(feature = "nvidia")]
            pci: None,
        };
        let failed = |low, status| (Luid { high: 0, low }, Err(Error::Nt { call: "Ask", status }));
        let answers = || {
            let healthy = adapter(3, "Loom 9");
            vec![failed(1, -1), failed(2, -2), (healthy.luid, Ok(healthy))]
        };
        let (list, all) = answered(answers(), &[]);
        assert_eq!(list, [adapter(3, "Loom 9")]);
        assert_eq!(all, Err(Error::Nt { call: "Ask", status: -1 }));

        // adapter 4 is no longer there
        let last = [adapter(2, "Loom 7"), adapter(3, "Loom 8"), adapter(4, "Loom 6")];
        let (list, all) = answered(answers(), &last);
        assert_eq!(list, [adapter(2, "Loom 7"), adapter(3, "Loom 9")]);
        assert!(all.is_err());

        let (list, all) = answered(answers().split_off(2), &last);
        assert_eq!((list.len(), all), (1, Ok(())));
    }

    // the list is read again after a minute if it lacks a GPU, otherwise after ten
    #[test]
    fn incomplete_list_expires_sooner() {
        let seconds = |age| Some(Duration::from_secs(age));
        assert!(is_old(None, false));
        assert!(!is_old(seconds(59), true));
        assert!(is_old(seconds(60), true));
        assert!(!is_old(seconds(599), false));
        assert!(is_old(seconds(600), false));
    }

    // a query with an invalid handle is an error
    #[test]
    fn invalid_handle_is_error() {
        let answer = Handle(0).query::<D3DKMT_SEGMENTSIZEINFO>();
        assert!(matches!(answer.err(), Some(Error::Nt { call: "D3DKMTQueryAdapterInfo", .. })));
    }

    // an adapter's name ends at the first zero, and an empty name is `None`
    #[test]
    fn name_ends_at_zero() {
        let units: Vec<u16> = "Loom 9\0\0x".encode_utf16().collect();
        assert_eq!(text(&units).as_deref(), Some("Loom 9"));
        assert_eq!(text(&[0; 4]), None);
    }
}
