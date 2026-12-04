//! Build and run many independent models at once on a rayon thread pool.
//!
//! Each model owns its state, so running models in parallel gives the same results as running
//! them one after another.
//! [`build_models`] and [`run_models`] work on the current rayon pool, so callers choose the thread
//! count with [`Pool::install`], `rayon::ThreadPool::install` or `RAYON_NUM_THREADS`.

use crate::errors::{RSCMError, RSCMResult};
use crate::model::{Model, ModelBuilder};
use rayon::prelude::*;
use std::borrow::{Borrow, BorrowMut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// A flag that stops runs between steps once set, such as when the user presses Ctrl-C.
#[derive(Debug, Default)]
pub struct Cancel(AtomicBool);

impl Cancel {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// A thread pool that runs models, built once and reused across calls.
///
/// The default is rayon's global pool, with one thread per core unless `RAYON_NUM_THREADS` says
/// otherwise.
/// Clones share the same threads.
#[derive(Clone, Debug, Default)]
pub struct Pool(Option<Arc<rayon::ThreadPool>>);

impl Pool {
    /// A pool of `n_threads` threads, or rayon's global pool for `None`.
    pub fn new(n_threads: Option<usize>) -> RSCMResult<Self> {
        match n_threads {
            None => Ok(Self(None)),
            n => Self::configured(n, |builder| builder),
        }
    }

    /// A new pool of `n_threads` threads, or one per core for `None`,
    /// with its rayon builder adjusted by `configure`, such as to add thread start handlers.
    pub fn configured(
        n_threads: Option<usize>,
        configure: impl FnOnce(rayon::ThreadPoolBuilder) -> rayon::ThreadPoolBuilder,
    ) -> RSCMResult<Self> {
        if n_threads == Some(0) {
            return Err(RSCMError::Error("n_threads must be at least 1".into()));
        }
        configure(rayon::ThreadPoolBuilder::new().num_threads(n_threads.unwrap_or(0)))
            .build()
            .map(|pool| Self(Some(Arc::new(pool))))
            .map_err(|e| RSCMError::Error(e.to_string()))
    }

    /// The number of threads the pool runs work on.
    pub fn n_threads(&self) -> usize {
        match &self.0 {
            None => rayon::current_num_threads(),
            Some(pool) => pool.current_num_threads(),
        }
    }

    /// Run `op` inside the pool, so rayon's parallel iterators in it use the pool's threads.
    pub fn install<R: Send>(&self, op: impl FnOnce() -> R + Send) -> R {
        match &self.0 {
            None => op(),
            Some(pool) => pool.install(op),
        }
    }
}

/// Build every builder, returning each model or its build error in input order.
pub fn build_models<B>(builders: &[B]) -> Vec<RSCMResult<Model>>
where
    B: Borrow<ModelBuilder> + Sync,
{
    builders.par_iter().map(|b| b.borrow().build()).collect()
}

/// Run every model to completion, returning each run's result in input order.
///
/// A failed model does not stop the others.
/// Once `cancel` is set, each model stops at its next step with [`RSCMError::Cancelled`].
/// As with `Model::try_run`, discard a model whose run failed.
pub fn run_models<M>(models: &mut [M], cancel: Option<&Cancel>) -> Vec<RSCMResult<()>>
where
    M: BorrowMut<Model> + Send,
{
    models
        .par_iter_mut()
        .map(|m| {
            m.borrow_mut()
                .try_run_or_stop(None, || cancel.is_some_and(Cancel::is_cancelled))
        })
        .collect()
}
