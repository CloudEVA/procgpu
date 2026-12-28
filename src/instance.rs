//! Instance names of the Windows GPU counters:
//! `pid_<pid>_luid_0x<high>_0x<low>_phys_<n>_eng_<n>_engtype_<name>` for an engine, the same up to `phys_<n>`
//! for a process's memory, and without the pid for a GPU's memory.

use crate::gpu::Luid;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Engine<'a> {
    pub pid: u32,
    pub gpu: Luid,
    // index of the GPU in a linked group, and of the engine on that GPU
    pub place: (u32, u32),
    pub name: &'a str,
}

pub(crate) fn engine(instance: &str) -> Option<Engine<'_>> {
    let (pid, rest) = number(unrepeated(instance).strip_prefix("pid_")?)?;
    let (gpu, rest) = luid(rest.strip_prefix("_luid_")?)?;
    let (linked, rest) = number(rest.strip_prefix("_phys_")?)?;
    let (engine, rest) = number(rest.strip_prefix("_eng_")?)?;
    let name = rest.strip_prefix("_engtype_")?;
    (!name.is_empty()).then_some(Engine { pid, gpu, place: (linked, engine), name })
}

// the pid (`None` for the GPU's own memory), the GPU, and its index in a linked group
pub(crate) fn memory(instance: &str) -> Option<(Option<u32>, Luid, u32)> {
    let instance = unrepeated(instance);
    let (pid, rest) = match instance.strip_prefix("pid_") {
        Some(rest) => {
            let (pid, rest) = number(rest)?;
            (Some(pid), rest.strip_prefix('_')?)
        }
        None => (None, instance),
    };
    let (gpu, rest) = luid(rest.strip_prefix("luid_")?)?;
    let (linked, rest) = number(rest.strip_prefix("_phys_")?)?;
    rest.is_empty().then_some((pid, gpu, linked))
}

// Windows appends `#1`, `#2` to repeated names
fn unrepeated(instance: &str) -> &str {
    match instance.rsplit_once('#') {
        Some((name, count)) if count.parse::<u32>().is_ok() => name,
        _ => instance,
    }
}

fn number(text: &str) -> Option<(u32, &str)> {
    let (digits, rest) = split(text, |c| c.is_ascii_digit());
    Some((digits.parse().ok()?, rest))
}

fn luid(text: &str) -> Option<(Luid, &str)> {
    let (high, rest) = hex(text)?;
    let (low, rest) = hex(rest.strip_prefix('_')?)?;
    Some((Luid { high: high.cast_signed(), low }, rest))
}

fn hex(text: &str) -> Option<(u32, &str)> {
    let (digits, rest) = split(text.strip_prefix("0x")?, |c| c.is_ascii_hexdigit());
    Some((u32::from_str_radix(digits, 16).ok()?, rest))
}

fn split(text: &str, part: impl Fn(char) -> bool) -> (&str, &str) {
    text.split_at(text.find(|c| !part(c)).unwrap_or(text.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GPU: Luid = Luid { high: 0, low: 0xBEAD };

    // an engine's instance name is split into pid, GPU, position and the driver's name
    #[test]
    fn parses_engine_names() {
        let table = [
            ("pid_812_luid_0x00000000_0x0000BEAD_phys_0_eng_2_engtype_3D", 812, GPU, (0, 2), "3D"),
            ("pid_7_luid_0x00000000_0x0000bead_phys_1_eng_40_engtype_Loom 6", 7, GPU, (1, 40), "Loom 6"),
            ("pid_7_luid_0x0_0xBEAD_phys_0_eng_3_engtype_Slow_Copy#2", 7, GPU, (0, 3), "Slow_Copy"),
            (
                "pid_7_luid_0xFFFFFFFE_0x00000003_phys_0_eng_3_engtype_Copy",
                7,
                Luid { high: -2, low: 3 },
                (0, 3),
                "Copy",
            ),
        ];
        for (instance, pid, gpu, place, name) in table {
            assert_eq!(engine(instance), Some(Engine { pid, gpu, place, name }), "{instance}");
        }
    }

    // an incomplete or malformed engine name is rejected
    #[test]
    fn rejects_malformed_engine_names() {
        for instance in [
            "",
            "_Total",
            "pid__luid_0x00000000_0x0000BEAD_phys_0_eng_2_engtype_3D",
            "pid_99999999999_luid_0x00000000_0x0000BEAD_phys_0_eng_2_engtype_3D",
            "pid_7_luid_0x_0x0000BEAD_phys_0_eng_2_engtype_3D",
            "pid_7_luid_0x+1_0x0000BEAD_phys_0_eng_2_engtype_3D",
            "pid_7_luid_0x000000001_0x100000000_phys_0_eng_2_engtype_3D",
            "pid_7_luid_0x00000000_0x0000BÉAD_phys_0_eng_2_engtype_3D",
            "pid_7_luid_0x00000000_0x0000BEAD_eng_2_engtype_3D",
            "pid_7_luid_0x00000000_0x0000BEAD_phys_0_eng_2",
            "pid_7_luid_0x00000000_0x0000BEAD_phys_0_eng_2_engtype_",
            "luid_0x00000000_0x0000BEAD_phys_0",
        ] {
            assert_eq!(engine(instance), None, "{instance}");
        }
    }

    // a memory counter's instance name is parsed with or without a pid, and anything else is rejected
    #[test]
    fn parses_memory_names() {
        assert_eq!(memory("pid_812_luid_0x00000000_0x0000BEAD_phys_0"), Some((Some(812), GPU, 0)));
        assert_eq!(memory("luid_0x00000000_0x0000BEAD_phys_1#1"), Some((None, GPU, 1)));
        for instance in [
            "_Total",
            "pid_luid_0x00000000_0x0000BEAD_phys_0",
            "pid_812_0x00000000_0x0000BEAD_phys_0",
            "luid_0x00000000_0x0000BEAD_phys_",
            "luid_0x00000000_0x0000BEAD_phys_0_eng_2_engtype_3D",
        ] {
            assert_eq!(memory(instance), None, "{instance}");
        }
    }
}
