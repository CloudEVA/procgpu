use std::{fmt, io};

use windows_sys::Win32::Foundation::GetLastError;
use windows_sys::Win32::System::Performance::{PDH_CSTATUS_NO_COUNTER, PDH_CSTATUS_NO_OBJECT, PDH_NO_DATA};

/// Why a source in [`Sources`](crate::Sources) could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The GPU or driver that the source needs is not on this PC.
    Absent(&'static str),
    Win32 {
        call: &'static str,
        code: u32,
    },
    Nt {
        call: &'static str,
        status: i32,
    },
    Pdh {
        call: &'static str,
        status: u32,
    },
    /// The call returned no usable data.
    Malformed {
        call: &'static str,
        why: String,
    },
    #[cfg(feature = "nvidia")]
    Nvml {
        call: &'static str,
        why: String,
    },
}

pub(crate) type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn last_win32(call: &'static str) -> Self {
        // SAFETY: the call takes no arguments and reads a thread-local value.
        Self::Win32 { call, code: unsafe { GetLastError() } }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Absent(what) => write!(f, "{what}: not on this PC"),
            Self::Win32 { call, code } => {
                write!(f, "{call}: {}", io::Error::from_raw_os_error(code.cast_signed()))
            }
            Self::Nt { call, status } => write!(f, "{call}: status 0x{status:08X}"),
            Self::Pdh { call, status } => match *status {
                PDH_CSTATUS_NO_OBJECT | PDH_CSTATUS_NO_COUNTER => {
                    write!(f, "{call}: no such counter, status 0x{status:08X}")
                }
                PDH_NO_DATA => write!(f, "{call}: no data, status 0x{status:08X}"),
                _ => write!(f, "{call}: status 0x{status:08X}"),
            },
            Self::Malformed { call, why } => write!(f, "{call}: {why}"),
            #[cfg(feature = "nvidia")]
            Self::Nvml { call, why } => write!(f, "{call}: {why}"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    // every error message says what failed and why
    #[test]
    fn error_text_format() {
        let table = [
            (Error::Absent("GPU"), "GPU: not on this PC"),
            (Error::Nt { call: "Ask", status: -1 }, "Ask: status 0xFFFFFFFF"),
            (Error::Pdh { call: "Ask", status: 7 }, "Ask: status 0x00000007"),
            (Error::Pdh { call: "Ask", status: PDH_NO_DATA }, "Ask: no data, status 0x800007D5"),
            (
                Error::Pdh { call: "Ask", status: PDH_CSTATUS_NO_OBJECT },
                "Ask: no such counter, status 0xC0000BB8",
            ),
            (Error::Malformed { call: "Ask", why: "half an answer".into() }, "Ask: half an answer"),
        ];
        for (error, text) in table {
            assert_eq!(error.to_string(), text);
        }
        // the message comes from Windows, in the system language
        let denied = Error::Win32 { call: "Ask", code: 5 }.to_string();
        assert!(denied.starts_with("Ask: ") && denied.ends_with("(os error 5)"), "{denied}");
    }
}
