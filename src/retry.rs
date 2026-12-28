use std::time::{Duration, Instant};

use crate::error::{Error, Result};

const FIRST_WAIT: Duration = Duration::from_secs(5);
const LONGEST_WAIT: Duration = Duration::from_secs(300);

// reopening a failed source is expensive, so retries back off
#[derive(Default)]
pub(crate) struct Retry {
    failed: Option<Failed>,
}

struct Failed {
    error: Error,
    wait: Duration,
    until: Instant,
}

impl Retry {
    pub fn attempt<T>(&mut self, now: Instant, read: impl FnOnce() -> Result<T>) -> Result<T> {
        if let Some(failed) = &self.failed
            && now < failed.until
        {
            return Err(failed.error.clone());
        }
        let answer = read();
        let last_wait = self.failed.take().map(|failed| failed.wait);
        if let Err(error) = &answer {
            let wait = last_wait.map_or(FIRST_WAIT, |wait| (wait * 2).min(LONGEST_WAIT));
            self.failed = Some(Failed { error: error.clone(), wait, until: now + wait });
        }
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GONE: Error = Error::Absent("lamp");

    // a failed source is retried after a longer wait each time, up to five minutes
    #[test]
    fn wait_grows_after_failures() {
        let mut retry = Retry::default();
        let mut now = Instant::now();
        for wait in [5, 10, 20, 40, 80, 160, 300, 300] {
            assert_eq!(retry.attempt(now, || Err::<(), _>(GONE)), Err(GONE));
            let early = now + Duration::from_secs(wait) - Duration::from_millis(1);
            assert_eq!(retry.attempt(early, || -> Result<()> { panic!("asked too early") }), Err(GONE));
            now += Duration::from_secs(wait);
        }
    }

    // a success resets the wait, so the next failure starts with the shortest one
    #[test]
    fn success_resets_wait() {
        let mut retry = Retry::default();
        let start = Instant::now();
        assert!(retry.attempt(start, || Err::<(), _>(GONE)).is_err());
        let later = start + FIRST_WAIT;
        assert_eq!(retry.attempt(later, || Ok(1)), Ok(1));
        assert_eq!(retry.attempt(later, || Ok(2)), Ok(2));
        assert!(retry.attempt(later, || Err::<(), _>(GONE)).is_err());
        assert_eq!(retry.attempt(later + FIRST_WAIT, || Ok(3)), Ok(3));
    }
}
