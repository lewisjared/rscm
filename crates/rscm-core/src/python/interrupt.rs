//! Keep Ctrl-C working while a run holds no GIL.
//!
//! Python runs signal handlers only on the main thread, and only when that thread asks.
//! These helpers ask every [`POLL`] while a run is in progress, stop the run between steps
//! once a handler raises, and raise its exception, usually `KeyboardInterrupt`.

use crate::errors::RSCMError;
use crate::model::{Cancel, Model};
use pyo3::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::Thread;
use std::time::{Duration, Instant};

/// How long a signal can wait before a run notices it.
const POLL: Duration = Duration::from_millis(50);

/// Steps between clock reads in `run_interruptible`, so the clock costs nothing next to a step.
const CLOCK_EVERY: u32 = 16;

/// Whether this is the thread Python runs signal handlers on.
fn on_main_thread(py: Python<'_>) -> PyResult<bool> {
    let threading = py.import("threading")?;
    let main = threading.call_method0("main_thread")?.getattr("ident")?;
    main.eq(threading.call_method0("get_ident")?)
}

/// A flag that stops a run between steps once set, from any thread.
///
/// Signals reach only the main thread, so a run on another thread needs one of these to be stopped.
#[pyclass(frozen, name = "Cancellation")]
#[derive(Default)]
pub struct PyCancellation(Cancel);

#[pymethods]
impl PyCancellation {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Stop every run given this flag at its next step.
    fn cancel(&self) {
        self.0.cancel();
    }

    #[getter]
    fn cancelled(&self) -> bool {
        self.0.is_cancelled()
    }
}

impl PyCancellation {
    pub(crate) fn flag(&self) -> &Cancel {
        &self.0
    }
}

/// Run `work` without the GIL, cancelling it once a signal handler raises and raising that error.
///
/// `work` runs on its own thread, so the calling thread can handle signals meanwhile.
/// `work` also stops once `cancel` is set.
pub(crate) fn detach_interruptible<R: Send>(
    py: Python<'_>,
    cancel: Option<&Cancel>,
    work: impl FnOnce(Option<&Cancel>) -> R + Send,
) -> PyResult<R> {
    if !on_main_thread(py)? {
        return Ok(py.detach(|| work(cancel)));
    }
    let own = Cancel::default();
    let cancel = cancel.unwrap_or(&own);
    let done = AtomicBool::new(false);
    let mut interrupt = None;
    let result = std::thread::scope(|scope| {
        let wake = Wake {
            caller: std::thread::current(),
            done: &done,
        };
        let worker = scope.spawn(|| {
            let _wake = wake;
            work(Some(cancel))
        });
        while !done.load(Ordering::Acquire) {
            py.detach(|| std::thread::park_timeout(POLL));
            if interrupt.is_none() {
                if let Err(err) = py.check_signals() {
                    cancel.cancel();
                    interrupt = Some(err);
                }
            }
        }
        worker.join()
    });
    let result = result.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
    interrupt.map_or(Ok(result), Err)
}

/// Wakes the calling thread when the worker finishes or panics.
struct Wake<'a> {
    caller: Thread,
    done: &'a AtomicBool,
}

impl Drop for Wake<'_> {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        self.caller.unpark();
    }
}

/// Run `model` to the end without the GIL, handling signals between its steps.
///
/// Unlike [`detach_interruptible`], the model runs on the calling thread,
/// which takes the GIL to handle signals once every [`POLL`].
pub(crate) fn run_interruptible(py: Python<'_>, model: &mut Model) -> PyResult<()> {
    if !on_main_thread(py)? {
        return py.detach(|| model.try_run()).map_err(PyErr::from);
    }
    let mut next = Instant::now() + POLL;
    let mut steps: u32 = 0;
    let mut interrupt = None;
    let result = py.detach(|| {
        model.try_run_or_stop(None, || {
            steps = steps.wrapping_add(1);
            if !steps.is_multiple_of(CLOCK_EVERY) {
                return false;
            }
            let now = Instant::now();
            if now < next {
                return false;
            }
            next = now + POLL;
            interrupt = Python::attach(|py| py.check_signals()).err();
            interrupt.is_some()
        })
    });
    match (result, interrupt) {
        (Err(RSCMError::Cancelled), Some(err)) => Err(err),
        (result, _) => result.map_err(PyErr::from),
    }
}
