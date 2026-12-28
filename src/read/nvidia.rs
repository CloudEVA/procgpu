use std::fs;
use std::path::{Path, PathBuf};

use nvml_wrapper::Nvml;
use nvml_wrapper::enum_wrappers::device::TemperatureSensor;
use nvml_wrapper::error::NvmlError;
use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;

use super::gpus::{Adapter, PciAddress};
use crate::error::{Error, Result};
use crate::gpu::{Luid, NvidiaGpu};

// kept open while it works, reopened after a failure
#[derive(Default)]
pub(crate) struct Nvidia {
    library: Option<Nvml>,
}

impl Nvidia {
    // the GPUs that answered, and the first error of those that did not
    pub fn read(&mut self, adapters: &[Adapter]) -> Result<(Vec<NvidiaGpu>, Result<()>)> {
        let library = match self.library.take() {
            Some(library) => library,
            None => open(&system_folder()?.join("nvml.dll"))?,
        };
        let gpus = gpus(&library, adapters)?;
        self.library = Some(library);
        Ok(gpus)
    }
}

// full path: a bare name is searched for in the program's folder first, which can hold another file
fn open(library: &Path) -> Result<Nvml> {
    match fs::exists(library) {
        Ok(true) => Nvml::builder().lib_path(library.as_os_str()).init().map_err(failed("nvmlInit")),
        Ok(false) => Err(Error::Absent("NVIDIA driver")),
        Err(error) => Err(Error::Nvml { call: "nvml.dll", why: error.to_string() }),
    }
}

fn system_folder() -> Result<PathBuf> {
    const CALL: &str = "GetSystemDirectoryW";
    let mut buffer = [0; 260];
    // SAFETY: the buffer is writable for the length given.
    let len = unsafe { GetSystemDirectoryW(buffer.as_mut_ptr(), buffer.len() as u32) } as usize;
    if len == 0 {
        return Err(Error::last_win32(CALL));
    }
    buffer
        .get(..len)
        .and_then(|units| String::from_utf16(units).ok())
        .map(PathBuf::from)
        .ok_or_else(|| Error::Malformed { call: CALL, why: format!("a path of {len} units") })
}

fn gpus(library: &Nvml, adapters: &[Adapter]) -> Result<(Vec<NvidiaGpu>, Result<()>)> {
    let count = library.device_count().map_err(failed("nvmlDeviceGetCount"))?;
    if count == 0 {
        return Err(Error::Absent("NVIDIA GPU"));
    }
    answered((0..count).map(|index| gpu(library, index, adapters)))
}

fn gpu(library: &Nvml, index: u32, adapters: &[Adapter]) -> Result<NvidiaGpu> {
    let device = library.device_by_index(index).map_err(failed("nvmlDeviceGetHandleByIndex"))?;
    let pci = device.pci_info().map_err(failed("nvmlDeviceGetPciInfo"))?;
    let fans = given("nvmlDeviceGetNumFans", device.num_fans())?.unwrap_or(0);
    let speeds = (0..fans)
        .filter_map(|fan| given("nvmlDeviceGetFanSpeed", device.fan_speed(fan)).transpose())
        .collect::<Result<Vec<_>>>()?;
    let power = given("nvmlDeviceGetPowerUsage", device.power_usage())?;
    Ok(NvidiaGpu {
        luid: at_address(PciAddress { bus: pci.bus, device: pci.device }, adapters),
        name: device.name().map_err(failed("nvmlDeviceGetName"))?,
        temperature_c: given("nvmlDeviceGetTemperature", device.temperature(TemperatureSensor::Gpu))?,
        fan_pct: average(&speeds),
        power_w: power.map(|milliwatts| milliwatts as f32 / 1000.0),
    })
}

// the library counts as failed, and is reopened, only when no GPU answers
fn answered(gpus: impl Iterator<Item = Result<NvidiaGpu>>) -> Result<(Vec<NvidiaGpu>, Result<()>)> {
    let mut answered = Vec::new();
    let mut failed = None;
    for gpu in gpus {
        match gpu {
            Ok(gpu) => answered.push(gpu),
            Err(error) => failed = failed.or(Some(error)),
        }
    }
    match failed {
        Some(error) if answered.is_empty() => Err(error),
        failed => Ok((answered, failed.map_or(Ok(()), Err))),
    }
}

// `None` only for what the GPU does not support
fn given<T>(call: &'static str, answer: std::result::Result<T, NvmlError>) -> Result<Option<T>> {
    match answer {
        Ok(value) => Ok(Some(value)),
        Err(NvmlError::NotSupported) => Ok(None),
        Err(error) => Err(failed(call)(error)),
    }
}

fn failed(call: &'static str) -> impl FnOnce(NvmlError) -> Error {
    move |error| Error::Nvml { call, why: error.to_string() }
}

fn average(speeds: &[u32]) -> Option<u32> {
    speeds.iter().sum::<u32>().checked_div(speeds.len() as u32)
}

fn at_address(pci: PciAddress, adapters: &[Adapter]) -> Option<Luid> {
    let mut found = adapters.iter().filter(|adapter| adapter.is_gpu && adapter.pci == Some(pci));
    match (found.next(), found.next()) {
        (Some(only), None) => Some(only.luid),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter(low: u32, bus: u32, is_gpu: bool) -> Adapter {
        let pci = Some(PciAddress { bus, device: 2 });
        Adapter { luid: Luid { high: 0, low }, name: None, is_gpu, dedicated_total: None, pci }
    }

    // a GPU is found by its PCI address if no other GPU has the same one
    #[test]
    fn finds_gpu_by_address() {
        let adapters = [
            adapter(0xBEAD, 40, true),
            adapter(0xFADE, 41, true),
            adapter(0xACE, 41, false),
            adapter(7, 42, true),
            adapter(8, 42, true),
        ];
        let find = |bus, device| at_address(PciAddress { bus, device }, &adapters);
        assert_eq!(find(40, 2), Some(Luid { high: 0, low: 0xBEAD }));
        assert_eq!(find(41, 2), Some(Luid { high: 0, low: 0xFADE }));
        assert_eq!(find(42, 2), None, "two have it");
        assert_eq!(find(40, 3), None);
    }

    // a GPU that fails does not hide the others, and the read fails only if all of them do
    #[test]
    fn failed_gpu_keeps_others() {
        let gpu = || NvidiaGpu {
            luid: None,
            name: "Loom 9".into(),
            temperature_c: Some(40),
            fan_pct: None,
            power_w: None,
        };
        let lost = |call| Error::Nvml { call, why: "lost".into() };
        let one_answers = answered([Err(lost("Ask")), Ok(gpu()), Err(lost("Look"))].into_iter());
        assert_eq!(one_answers, Ok((vec![gpu()], Err(lost("Ask")))));
        assert_eq!(answered([Err(lost("Ask")), Err(lost("Look"))].into_iter()), Err(lost("Ask")));
        assert_eq!(answered([Ok(gpu())].into_iter()), Ok((vec![gpu()], Ok(()))));
    }

    // a reading that the GPU does not support is `None`, any other failure is an error
    #[test]
    fn unsupported_reading_is_none() {
        assert_eq!(given("Ask", Ok(4)), Ok(Some(4)));
        assert_eq!(given::<u32>("Ask", Err(NvmlError::NotSupported)), Ok(None));
        let lost = given::<u32>("Ask", Err(NvmlError::GpuLost)).unwrap_err();
        assert!(matches!(&lost, Error::Nvml { call: "Ask", .. }));
        assert!(lost.to_string().starts_with("Ask: "));
    }

    // the fan speed is the average of all fans, and `None` on a GPU without fans
    #[test]
    fn averages_fan_speeds() {
        assert_eq!(average(&[30, 50]), Some(40));
        assert_eq!(average(&[]), None);
    }

    // if NVIDIA's library is missing, the driver is reported as absent
    #[test]
    fn missing_library_is_absent_driver() {
        let missing = system_folder().unwrap().join("no such folder").join("nvml.dll");
        assert_eq!(open(&missing).err(), Some(Error::Absent("NVIDIA driver")));
    }
}
