//! Members share their scenario's data, and a reset model reuses its storage.
//!
//! The counting allocator is global, so this file is its own test binary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use numpy::ndarray::Array;
use rscm_core::component::GridType;
use rscm_core::interpolate::strategies::{InterpolationStrategy, PreviousStrategy};
use rscm_core::model::{Model, ModelBuilder, Patch, Scenario, Template};
use rscm_core::schema::{AggregateComponent, AggregateOp};
use rscm_core::spatial::ScalarGrid;
use rscm_core::timeseries::{TimeAxis, Timeseries};
use rscm_core::timeseries_collection::TimeseriesCollection;

thread_local! {
    static COUNT: Cell<usize> = const { Cell::new(0) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

/// Counts allocations on each thread, so tests running in parallel do not see each other's.
struct Counting;

impl Counting {
    fn record(size: usize) {
        // Ignore a thread whose locals are already torn down.
        let _ = COUNT.try_with(|count| count.set(count.get() + 1));
        let _ = LARGEST.try_with(|largest| largest.set(largest.get().max(size)));
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::record(layout.size());
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::record(new_size);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The number of allocations `f` makes and the size of the largest, in bytes.
fn allocations<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    COUNT.with(|count| count.set(0));
    LARGEST.with(|largest| largest.set(0));
    let result = f();
    (result, COUNT.with(Cell::get), LARGEST.with(Cell::get))
}

const STEPS: usize = 1000;
/// The bytes of one scalar series, far larger than any allocation that is not storage.
const SERIES_BYTES: usize = STEPS * std::mem::size_of::<f64>();

/// A model summing `n` prescribed emissions into one modelled total.
fn compiled(n: usize) -> (Template, Scenario) {
    let time_axis = Arc::new(TimeAxis::from_values(Array::range(0.0, STEPS as f64, 1.0)));
    let names: Vec<String> = (0..n).map(|i| format!("Emissions|X{i:03}")).collect();
    let mut data = TimeseriesCollection::new();
    for (i, name) in names.iter().enumerate() {
        let series = Timeseries::new(
            Array::from_elem((STEPS, 1), i as f64),
            time_axis.clone(),
            ScalarGrid,
            "Mt X / yr".to_string(),
            InterpolationStrategy::from(PreviousStrategy::new(true)),
        );
        data.add_timeseries(name.clone(), series);
    }
    let mut builder = ModelBuilder::new();
    builder
        .with_time_axis(time_axis)
        .with_component(Arc::new(AggregateComponent {
            aggregate_name: "Emissions|Total".into(),
            unit: "Mt X / yr".into(),
            grid: GridType::Scalar,
            operation: AggregateOp::Sum,
            contributors: names,
        }))
        .with_prescribed_collection(data.clone());
    let template = builder.compile().unwrap();
    let scenario = template.prepare(data).unwrap();
    (template, scenario)
}

fn patch() -> Patch {
    let mut patch = Patch::new();
    patch.with_initial_value("Emissions|Total", 1.0);
    patch
}

fn instantiate(n: usize, patch: &Patch) -> (Model, usize, usize) {
    let (template, scenario) = compiled(n);
    allocations(|| template.instantiate(&scenario, patch).unwrap())
}

#[test]
fn instantiate_copies_no_prescribed_data() {
    for patch in [Patch::new(), patch()] {
        let (_, few, _) = instantiate(10, &patch);
        let (_, many, _) = instantiate(100, &patch);
        assert_eq!(few, many);
    }
    let (_, unpatched, largest) = instantiate(100, &Patch::new());
    assert!(largest < SERIES_BYTES, "{largest} bytes");
    let (_, patched, _) = instantiate(100, &patch());
    // Measured for this model, so a change that copies more per member fails here.
    assert!(unpatched <= 4, "{unpatched} allocations");
    assert!(patched <= 17, "{patched} allocations");
}

#[test]
fn reset_reuses_the_storage_of_modelled_variables() {
    let (template, scenario) = compiled(10);
    let patch = patch();
    let (mut model, instantiated, _) =
        allocations(|| template.instantiate(&scenario, &patch).unwrap());
    model.run();
    let ((), reset, largest) = allocations(|| model.reset(&scenario, &patch).unwrap());
    assert!(reset <= instantiated, "{reset} > {instantiated}");
    assert!(largest < SERIES_BYTES, "{largest} bytes");
    let ((), _, largest) = allocations(|| model.run());
    assert!(
        largest < SERIES_BYTES,
        "a run after a reset allocated {largest} bytes"
    );
}
