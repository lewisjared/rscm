//! Python bindings for typed state access
//!
//! This module provides Python wrappers for TimeseriesWindow, GridTimeseriesWindow,
//! and typed output slices (FourBoxSlice, HemisphericSlice).

use crate::component::TimeseriesType;
use crate::errors::RSCMResult;
use crate::python::resolve_index;
use crate::spatial::{FourBoxRegion, HemisphericRegion};
use crate::state::{
    DetachedInput, FourBoxSlice, HemisphericSlice, InputState, ReadIndex, StateValue,
    VariableSource,
};
use crate::timeseries::{FloatValue, Time};
use numpy::{PyArray1, ToPyArray};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::{pymodule, Bound, PyResult};
use std::sync::Arc;

// =============================================================================
// Python Typed Output Slices
// =============================================================================

/// Index of a region looked up by its number, from 0 to `n - 1`.
fn region_index(region: isize, n: usize) -> PyResult<usize> {
    usize::try_from(region)
        .ok()
        .filter(|&r| r < n)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "Invalid region index: {region}. Must be 0-{}.",
                n - 1
            ))
        })
}

/// Index into a slice of `n` regions, counting negative indices from the end.
fn sequence_index(index: isize, n: usize) -> PyResult<usize> {
    resolve_index(index, n).ok_or_else(|| {
        PyIndexError::new_err(format!(
            "region index {index} is out of range for {n} regions"
        ))
    })
}

/// Python wrapper for FourBoxSlice
///
/// Provides type-safe access to regional values with named keyword arguments.
///
/// Example:
///     slice = FourBoxSlice(
///         northern_ocean=15.0,
///         northern_land=14.0,
///         southern_ocean=10.0,
///         southern_land=9.0
///     )
#[pyclass]
#[pyo3(name = "FourBoxSlice")]
#[derive(Debug, Clone)]
pub struct PyFourBoxSlice(pub FourBoxSlice);

#[pymethods]
impl PyFourBoxSlice {
    #[new]
    #[pyo3(signature = (northern_ocean=f64::NAN, northern_land=f64::NAN, southern_ocean=f64::NAN, southern_land=f64::NAN))]
    fn new(
        northern_ocean: FloatValue,
        northern_land: FloatValue,
        southern_ocean: FloatValue,
        southern_land: FloatValue,
    ) -> Self {
        Self(FourBoxSlice::from_array([
            northern_ocean,
            northern_land,
            southern_ocean,
            southern_land,
        ]))
    }

    /// Create a slice with all regions set to the same value
    #[staticmethod]
    fn uniform(value: FloatValue) -> Self {
        Self(FourBoxSlice::uniform(value))
    }

    /// Create a slice from an array [northern_ocean, northern_land, southern_ocean, southern_land]
    #[staticmethod]
    fn from_array(values: [FloatValue; 4]) -> Self {
        Self(FourBoxSlice::from_array(values))
    }

    /// Get the northern ocean value
    #[getter]
    fn northern_ocean(&self) -> FloatValue {
        self.0.get(FourBoxRegion::NorthernOcean)
    }

    /// Set the northern ocean value
    #[setter]
    fn set_northern_ocean(&mut self, value: FloatValue) {
        self.0.set(FourBoxRegion::NorthernOcean, value);
    }

    /// Get the northern land value
    #[getter]
    fn northern_land(&self) -> FloatValue {
        self.0.get(FourBoxRegion::NorthernLand)
    }

    /// Set the northern land value
    #[setter]
    fn set_northern_land(&mut self, value: FloatValue) {
        self.0.set(FourBoxRegion::NorthernLand, value);
    }

    /// Get the southern ocean value
    #[getter]
    fn southern_ocean(&self) -> FloatValue {
        self.0.get(FourBoxRegion::SouthernOcean)
    }

    /// Set the southern ocean value
    #[setter]
    fn set_southern_ocean(&mut self, value: FloatValue) {
        self.0.set(FourBoxRegion::SouthernOcean, value);
    }

    /// Get the southern land value
    #[getter]
    fn southern_land(&self) -> FloatValue {
        self.0.get(FourBoxRegion::SouthernLand)
    }

    /// Set the southern land value
    #[setter]
    fn set_southern_land(&mut self, value: FloatValue) {
        self.0.set(FourBoxRegion::SouthernLand, value);
    }

    /// Get value by region index
    fn get(&self, region: isize) -> PyResult<FloatValue> {
        Ok(self.0 .0[region_index(region, 4)?])
    }

    /// Set value by region index
    fn set(&mut self, region: isize, value: FloatValue) -> PyResult<()> {
        self.0 .0[region_index(region, 4)?] = value;
        Ok(())
    }

    /// Convert to numpy array
    fn to_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<FloatValue>> {
        self.0.as_array().to_pyarray(py)
    }

    /// Convert to list
    fn to_list(&self) -> Vec<FloatValue> {
        self.0.to_vec()
    }

    /// Convert to dict with region names as keys
    fn to_dict(&self) -> std::collections::HashMap<String, FloatValue> {
        let mut map = std::collections::HashMap::new();
        map.insert(
            "northern_ocean".to_string(),
            self.0.get(FourBoxRegion::NorthernOcean),
        );
        map.insert(
            "northern_land".to_string(),
            self.0.get(FourBoxRegion::NorthernLand),
        );
        map.insert(
            "southern_ocean".to_string(),
            self.0.get(FourBoxRegion::SouthernOcean),
        );
        map.insert(
            "southern_land".to_string(),
            self.0.get(FourBoxRegion::SouthernLand),
        );
        map
    }

    fn __repr__(&self) -> String {
        format!(
            "FourBoxSlice(northern_ocean={}, northern_land={}, southern_ocean={}, southern_land={})",
            self.0.get(FourBoxRegion::NorthernOcean),
            self.0.get(FourBoxRegion::NorthernLand),
            self.0.get(FourBoxRegion::SouthernOcean),
            self.0.get(FourBoxRegion::SouthernLand)
        )
    }

    fn __getitem__(&self, index: isize) -> PyResult<FloatValue> {
        Ok(self.0 .0[sequence_index(index, 4)?])
    }

    fn __setitem__(&mut self, index: isize, value: FloatValue) -> PyResult<()> {
        self.0 .0[sequence_index(index, 4)?] = value;
        Ok(())
    }

    fn __eq__(&self, other: PyRef<Self>) -> bool {
        self.0 == other.0
    }

    fn __len__(&self) -> usize {
        4
    }
}

/// Python wrapper for HemisphericSlice
///
/// Provides type-safe access to hemispheric values with named keyword arguments.
///
/// Example:
///     slice = HemisphericSlice(northern=15.0, southern=10.0)
#[pyclass]
#[pyo3(name = "HemisphericSlice")]
#[derive(Debug, Clone)]
pub struct PyHemisphericSlice(pub HemisphericSlice);

#[pymethods]
impl PyHemisphericSlice {
    #[new]
    #[pyo3(signature = (northern=f64::NAN, southern=f64::NAN))]
    fn new(northern: FloatValue, southern: FloatValue) -> Self {
        Self(HemisphericSlice::from_array([northern, southern]))
    }

    /// Create a slice with both hemispheres set to the same value
    #[staticmethod]
    fn uniform(value: FloatValue) -> Self {
        Self(HemisphericSlice::uniform(value))
    }

    /// Create a slice from an array [northern, southern]
    #[staticmethod]
    fn from_array(values: [FloatValue; 2]) -> Self {
        Self(HemisphericSlice::from_array(values))
    }

    /// Get the northern hemisphere value
    #[getter]
    fn northern(&self) -> FloatValue {
        self.0.get(HemisphericRegion::Northern)
    }

    /// Set the northern hemisphere value
    #[setter]
    fn set_northern(&mut self, value: FloatValue) {
        self.0.set(HemisphericRegion::Northern, value);
    }

    /// Get the southern hemisphere value
    #[getter]
    fn southern(&self) -> FloatValue {
        self.0.get(HemisphericRegion::Southern)
    }

    /// Set the southern hemisphere value
    #[setter]
    fn set_southern(&mut self, value: FloatValue) {
        self.0.set(HemisphericRegion::Southern, value);
    }

    /// Get value by region index
    fn get(&self, region: isize) -> PyResult<FloatValue> {
        Ok(self.0 .0[region_index(region, 2)?])
    }

    /// Set value by region index
    fn set(&mut self, region: isize, value: FloatValue) -> PyResult<()> {
        self.0 .0[region_index(region, 2)?] = value;
        Ok(())
    }

    /// Convert to numpy array
    fn to_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<FloatValue>> {
        self.0.as_array().to_pyarray(py)
    }

    /// Convert to list
    fn to_list(&self) -> Vec<FloatValue> {
        self.0.to_vec()
    }

    /// Convert to dict with region names as keys
    fn to_dict(&self) -> std::collections::HashMap<String, FloatValue> {
        let mut map = std::collections::HashMap::new();
        map.insert(
            "northern".to_string(),
            self.0.get(HemisphericRegion::Northern),
        );
        map.insert(
            "southern".to_string(),
            self.0.get(HemisphericRegion::Southern),
        );
        map
    }

    fn __repr__(&self) -> String {
        format!(
            "HemisphericSlice(northern={}, southern={})",
            self.0.get(HemisphericRegion::Northern),
            self.0.get(HemisphericRegion::Southern)
        )
    }

    fn __getitem__(&self, index: isize) -> PyResult<FloatValue> {
        Ok(self.0 .0[sequence_index(index, 2)?])
    }

    fn __setitem__(&mut self, index: isize, value: FloatValue) -> PyResult<()> {
        self.0 .0[sequence_index(index, 2)?] = value;
        Ok(())
    }

    fn __eq__(&self, other: PyRef<Self>) -> bool {
        self.0 == other.0
    }

    fn __len__(&self) -> usize {
        2
    }
}

// =============================================================================
// Python StateValue
// =============================================================================

/// Python wrapper for StateValue enum
///
/// Represents a value that can be scalar or spatially-resolved (FourBox/Hemispheric).
///
/// Example:
///     scalar = StateValue.scalar(15.0)
///     four_box = StateValue.four_box(FourBoxSlice.uniform(10.0))
///     hemispheric = StateValue.hemispheric(HemisphericSlice(northern=15.0, southern=10.0))
#[pyclass]
#[pyo3(name = "StateValue")]
#[derive(Debug, Clone)]
pub struct PyStateValue(pub StateValue);

#[pymethods]
impl PyStateValue {
    /// Create a scalar StateValue
    #[staticmethod]
    fn scalar(value: FloatValue) -> Self {
        Self(StateValue::Scalar(value))
    }

    /// Create a four-box StateValue from a FourBoxSlice
    #[staticmethod]
    fn four_box(slice: PyFourBoxSlice) -> Self {
        Self(StateValue::FourBox(slice.0))
    }

    /// Create a Hemispheric StateValue from a HemisphericSlice
    #[staticmethod]
    fn hemispheric(slice: PyHemisphericSlice) -> Self {
        Self(StateValue::Hemispheric(slice.0))
    }

    /// Check if this is a scalar value
    fn is_scalar(&self) -> bool {
        self.0.is_scalar()
    }

    /// Check if this is a four-box grid value
    fn is_four_box(&self) -> bool {
        self.0.is_four_box()
    }

    /// Check if this is a Hemispheric grid value
    fn is_hemispheric(&self) -> bool {
        self.0.is_hemispheric()
    }

    /// Get the scalar value if this is a Scalar variant, otherwise None
    fn as_scalar(&self) -> Option<FloatValue> {
        self.0.as_scalar()
    }

    /// Get the FourBoxSlice if this is a FourBox variant, otherwise None
    fn as_four_box(&self) -> Option<PyFourBoxSlice> {
        self.0.as_four_box().map(|s| PyFourBoxSlice(*s))
    }

    /// Get the HemisphericSlice if this is a Hemispheric variant, otherwise None
    fn as_hemispheric(&self) -> Option<PyHemisphericSlice> {
        self.0.as_hemispheric().map(|s| PyHemisphericSlice(*s))
    }

    /// Convert to a scalar value, aggregating grid values if necessary
    ///
    /// For Scalar: returns the value directly
    /// For FourBox: returns the arithmetic mean of all 4 regional values
    ///              (sum of all regions divided by 4, giving equal weight to each region)
    /// For Hemispheric: returns the arithmetic mean of both hemispheres
    ///                  (sum of northern and southern divided by 2, giving equal weight to each)
    fn to_scalar(&self) -> FloatValue {
        self.0.to_scalar()
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            StateValue::Scalar(v) => format!("StateValue.scalar({})", v),
            StateValue::FourBox(slice) => {
                format!(
                    "StateValue.four_box(FourBoxSlice(northern_ocean={}, northern_land={}, southern_ocean={}, southern_land={}))",
                    slice.get(FourBoxRegion::NorthernOcean),
                    slice.get(FourBoxRegion::NorthernLand),
                    slice.get(FourBoxRegion::SouthernOcean),
                    slice.get(FourBoxRegion::SouthernLand)
                )
            }
            StateValue::Hemispheric(slice) => {
                format!(
                    "StateValue.hemispheric(HemisphericSlice(northern={}, southern={}))",
                    slice.get(HemisphericRegion::Northern),
                    slice.get(HemisphericRegion::Southern)
                )
            }
        }
    }
}

// =============================================================================
// Shared read logic of the Python windows
// =============================================================================

/// Reads an input's value at a time from a state holding only that input.
type Read<T> = Arc<dyn Fn(&InputState<'_>, &str, Time) -> RSCMResult<T> + Send + Sync>;

/// Values of a Python window and their times.
#[derive(Clone)]
enum Values<T> {
    /// Values given to the window's constructor.
    Owned {
        values: Vec<T>,
        times: Option<Vec<Time>>,
    },
    /// A model input, read on access at the first `len` times of its axis.
    Stored {
        input: Arc<DetachedInput>,
        len: usize,
        read: Read<T>,
    },
}

/// The values, position, source and point or average type a Python window reads.
#[derive(Clone)]
pub struct Window<T> {
    values: Values<T>,
    time_index: usize,
    source: VariableSource,
    timeseries_type: TimeseriesType,
}

impl<T> std::fmt::Debug for Window<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Window")
            .field("len", &self.len())
            .field("time_index", &self.time_index)
            .field("source", &self.source)
            .field("timeseries_type", &self.timeseries_type)
            .finish_non_exhaustive()
    }
}

impl<T> Window<T> {
    fn len(&self) -> usize {
        match &self.values {
            Values::Owned { values, .. } => values.len(),
            Values::Stored { len, .. } => *len,
        }
    }
}

impl<T: Copy + Send + Sync + 'static> Window<T> {
    fn owned(
        values: Vec<T>,
        time_index: usize,
        times: Option<Vec<Time>>,
        source: VariableSource,
        timeseries_type: TimeseriesType,
    ) -> PyResult<Self> {
        if time_index >= values.len() && !values.is_empty() {
            return Err(PyValueError::new_err(format!(
                "time_index {} out of bounds for values of length {}",
                time_index,
                values.len()
            )));
        }
        if let Some(times) = &times {
            if times.len() != values.len() {
                return Err(PyValueError::new_err(format!(
                    "times has length {} but values has length {}",
                    times.len(),
                    values.len()
                )));
            }
        }
        Ok(Self {
            values: Values::Owned { values, times },
            time_index,
            source,
            timeseries_type,
        })
    }

    /// Window over `input` from its first step through `time_index + 1`, read on access.
    pub(crate) fn stored(
        input: DetachedInput,
        time_index: usize,
        source: VariableSource,
        timeseries_type: TimeseriesType,
        read: fn(&InputState<'_>, &str, Time) -> RSCMResult<T>,
    ) -> Self {
        let len = (time_index + 2).min(input.time_axis().len());
        Self {
            values: Values::Stored {
                input: Arc::new(input),
                len,
                read: Arc::new(read),
            },
            time_index,
            source,
            timeseries_type,
        }
    }

    /// Value at `index`, or None past the end.
    fn value(&self, index: usize) -> PyResult<Option<T>> {
        match &self.values {
            Values::Owned { values, .. } => Ok(values.get(index).copied()),
            Values::Stored { input, len, read } => {
                if index >= *len {
                    return Ok(None);
                }
                let t = input.time_axis().values()[index];
                Ok(Some(read(&input.state(), input.name(), t)?))
            }
        }
    }

    fn value_at(&self, index: usize) -> PyResult<T> {
        self.value(index)?.ok_or_else(|| {
            PyIndexError::new_err(format!(
                "index {index} is out of range for {} values",
                self.len()
            ))
        })
    }

    fn to_vec(&self) -> PyResult<Vec<T>> {
        (0..self.len()).map(|i| self.value_at(i)).collect()
    }

    /// The same window with `f` applied to each value.
    fn map<U: Copy + Send + Sync + 'static>(
        &self,
        f: impl Fn(T) -> U + Send + Sync + 'static,
    ) -> Window<U> {
        let values = match &self.values {
            Values::Owned { values, times } => Values::Owned {
                values: values.iter().map(|&v| f(v)).collect(),
                times: times.clone(),
            },
            Values::Stored { input, len, read } => {
                let read = Arc::clone(read);
                Values::Stored {
                    input: Arc::clone(input),
                    len: *len,
                    read: Arc::new(move |state: &InputState<'_>, name: &str, t: Time| {
                        read(state, name, t).map(&f)
                    }),
                }
            }
        };
        Window {
            values,
            time_index: self.time_index,
            source: self.source,
            timeseries_type: self.timeseries_type,
        }
    }

    fn index(&self) -> ReadIndex {
        ReadIndex {
            current: self.time_index,
            len: self.len(),
            source: self.source,
            timeseries_type: self.timeseries_type,
        }
    }

    fn get(&self) -> PyResult<T> {
        self.history(0)?
            .ok_or_else(|| PyValueError::new_err("No value available at current index"))
    }

    fn history(&self, n: isize) -> PyResult<Option<T>> {
        match self.index().history(history_step(n)?) {
            Some(i) => self.value(i),
            None => Ok(None),
        }
    }

    fn interval(&self) -> PyResult<(T, T)> {
        let (start, end) = self
            .index()
            .interval()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((self.value_at(start)?, self.value_at(end)?))
    }

    fn times(&self) -> PyResult<&[Time]> {
        match &self.values {
            Values::Owned { times, .. } => times
                .as_deref()
                .ok_or_else(|| PyValueError::new_err("This window was built without times")),
            Values::Stored { input, len, .. } => Ok(&input
                .time_axis()
                .values()
                .to_slice()
                .expect("a time axis is contiguous")[..*len]),
        }
    }

    fn get_time(&self) -> PyResult<Time> {
        self.times()?
            .get(self.index().get())
            .copied()
            .ok_or_else(|| PyValueError::new_err("No value available at current index"))
    }

    /// Value at `t`, held beyond the ends.
    ///
    /// Between nodes, averages hold the earlier value and points interpolate linearly.
    fn interpolate(&self, t: Time, lerp: impl Fn(T, T, f64) -> T) -> PyResult<T> {
        if t.is_nan() {
            return Err(PyValueError::new_err("Cannot interpolate at a NaN time"));
        }
        let times = self.times()?;
        let last = times
            .len()
            .checked_sub(1)
            .ok_or_else(|| PyValueError::new_err("Window has no values"))?;
        let after = times.partition_point(|&node| node <= t);
        if after == 0 {
            return self.value_at(0);
        }
        let before = after - 1;
        if before == last || times[before] == t || self.timeseries_type == TimeseriesType::Average {
            return self.value_at(before);
        }
        let fraction = (t - times[before]) / (times[after] - times[before]);
        Ok(lerp(
            self.value_at(before)?,
            self.value_at(after)?,
            fraction,
        ))
    }
}

fn history_step(n: isize) -> PyResult<usize> {
    usize::try_from(n)
        .map_err(|_| PyIndexError::new_err(format!("history step must be non-negative, got {n}")))
}

fn lerp(start: FloatValue, end: FloatValue, fraction: f64) -> FloatValue {
    start + (end - start) * fraction
}

fn lerp_regions<const N: usize>(
    start: [FloatValue; N],
    end: [FloatValue; N],
    fraction: f64,
) -> [FloatValue; N] {
    std::array::from_fn(|i| lerp(start[i], end[i], fraction))
}

// =============================================================================
// Python TimeseriesWindow
// =============================================================================

/// Python wrapper for TimeseriesWindow
///
/// Provides view-like access to scalar timeseries data.
/// A window the model builds reads its values from the model's storage on access,
/// so building one does not copy its history.
///
/// Example:
///     window = TimeseriesWindow(values=[1.0, 2.0, 3.0], time_index=1)
///     print(window.get())  # 2.0
///     print(window.history(1))  # 1.0
#[pyclass]
#[pyo3(name = "TimeseriesWindow")]
#[derive(Debug, Clone)]
pub struct PyTimeseriesWindow(pub Window<FloatValue>);

#[pymethods]
impl PyTimeseriesWindow {
    #[new]
    #[pyo3(signature = (
        values,
        time_index,
        *,
        times=None,
        source=VariableSource::Prescribed,
        timeseries_type=TimeseriesType::Point,
    ))]
    pub fn new(
        values: Vec<FloatValue>,
        time_index: usize,
        times: Option<Vec<Time>>,
        source: VariableSource,
        timeseries_type: TimeseriesType,
    ) -> PyResult<Self> {
        Window::owned(values, time_index, times, source, timeseries_type).map(Self)
    }

    /// Value at the index the model reads for this input.
    ///
    /// A point reads index N+1, or N for own state and a lagged edge.
    /// An average reads index N, or N-1 for own state.
    fn get(&self) -> PyResult<FloatValue> {
        self.0.get()
    }

    /// Time of the value `get()` returns.
    fn get_time(&self) -> PyResult<Time> {
        self.0.get_time()
    }

    /// Value `n` steps before the one `get()` returns, or None before the first step.
    fn history(&self, n: isize) -> PyResult<Option<FloatValue>> {
        self.0.history(n)
    }

    /// Number of values `history` can read.
    fn history_len(&self) -> usize {
        self.0.index().history_len()
    }

    /// Values at the start and end of the step.
    ///
    /// Raises ValueError on an average and on a component's own state.
    fn interval(&self) -> PyResult<(FloatValue, FloatValue)> {
        self.0.interval()
    }

    /// Value at time `t`, held at the first or last value beyond the window.
    fn interpolate(&self, t: Time) -> PyResult<FloatValue> {
        self.0.interpolate(t, lerp)
    }

    /// Source of the variable, which decides the index `get()` reads.
    #[getter]
    fn source(&self) -> VariableSource {
        self.0.source
    }

    /// Whether the variable is a point or an average.
    #[getter]
    fn timeseries_type(&self) -> TimeseriesType {
        self.0.timeseries_type
    }

    /// Get all values as numpy array
    fn to_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<FloatValue>>> {
        Ok(self.0.to_vec()?.to_pyarray(py))
    }

    /// Get the number of values
    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "TimeseriesWindow(len={}, time_index={}, current={})",
            self.0.len(),
            self.0.time_index,
            match self.0.value(self.0.time_index) {
                Ok(Some(v)) => v.to_string(),
                _ => "N/A".to_string(),
            }
        )
    }
}

/// Python wrapper for GridTimeseriesWindow (FourBox)
///
/// Provides view-like access to grid timeseries data with regional access.
///
/// Example:
///     window = FourBoxTimeseriesWindow(values=\[\[1,2,3,4\], \[5,6,7,8\]\], time_index=1)
///     print(window.get())  # FourBoxSlice of [5, 6, 7, 8]
///     print(window.region(0))  # TimeseriesWindow for northern ocean
#[pyclass]
#[pyo3(name = "FourBoxTimeseriesWindow")]
#[derive(Debug, Clone)]
pub struct PyFourBoxTimeseriesWindow(pub Window<[FloatValue; 4]>);

fn four_box(values: [FloatValue; 4]) -> PyFourBoxSlice {
    PyFourBoxSlice(FourBoxSlice::from_array(values))
}

#[pymethods]
impl PyFourBoxTimeseriesWindow {
    #[new]
    #[pyo3(signature = (
        values,
        time_index,
        *,
        times=None,
        source=VariableSource::Prescribed,
        timeseries_type=TimeseriesType::Point,
    ))]
    pub fn new(
        values: Vec<[FloatValue; 4]>,
        time_index: usize,
        times: Option<Vec<Time>>,
        source: VariableSource,
        timeseries_type: TimeseriesType,
    ) -> PyResult<Self> {
        Window::owned(values, time_index, times, source, timeseries_type).map(Self)
    }

    /// All regional values at the index the model reads for this input.
    ///
    /// A point reads index N+1, or N for own state and a lagged edge.
    /// An average reads index N, or N-1 for own state.
    fn get(&self) -> PyResult<PyFourBoxSlice> {
        self.0.get().map(four_box)
    }

    /// Time of the values `get()` returns.
    fn get_time(&self) -> PyResult<Time> {
        self.0.get_time()
    }

    /// Regional values `n` steps before those `get()` returns, or None before the first step.
    fn history(&self, n: isize) -> PyResult<Option<PyFourBoxSlice>> {
        Ok(self.0.history(n)?.map(four_box))
    }

    /// Number of values `history` can read.
    fn history_len(&self) -> usize {
        self.0.index().history_len()
    }

    /// Regional values at the start and end of the step.
    ///
    /// Raises ValueError on an average and on a component's own state.
    fn interval(&self) -> PyResult<(PyFourBoxSlice, PyFourBoxSlice)> {
        let (start, end) = self.0.interval()?;
        Ok((four_box(start), four_box(end)))
    }

    /// Regional values at time `t`, held at the first or last values beyond the window.
    fn interpolate(&self, t: Time) -> PyResult<PyFourBoxSlice> {
        self.0.interpolate(t, lerp_regions).map(four_box)
    }

    /// Source of the variable, which decides the index `get()` reads.
    #[getter]
    fn source(&self) -> VariableSource {
        self.0.source
    }

    /// Whether the variable is a point or an average.
    #[getter]
    fn timeseries_type(&self) -> TimeseriesType {
        self.0.timeseries_type
    }

    /// Get a single region's timeseries as a TimeseriesWindow
    fn region(&self, region: isize) -> PyResult<PyTimeseriesWindow> {
        let region = region_index(region, 4)?;
        Ok(PyTimeseriesWindow(self.0.map(move |v| v[region])))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "FourBoxTimeseriesWindow(len={}, time_index={})",
            self.0.len(),
            self.0.time_index
        )
    }
}

/// Python wrapper for GridTimeseriesWindow (Hemispheric)
#[pyclass]
#[pyo3(name = "HemisphericTimeseriesWindow")]
#[derive(Debug, Clone)]
pub struct PyHemisphericTimeseriesWindow(pub Window<[FloatValue; 2]>);

fn hemispheric(values: [FloatValue; 2]) -> PyHemisphericSlice {
    PyHemisphericSlice(HemisphericSlice::from_array(values))
}

#[pymethods]
impl PyHemisphericTimeseriesWindow {
    #[new]
    #[pyo3(signature = (
        values,
        time_index,
        *,
        times=None,
        source=VariableSource::Prescribed,
        timeseries_type=TimeseriesType::Point,
    ))]
    pub fn new(
        values: Vec<[FloatValue; 2]>,
        time_index: usize,
        times: Option<Vec<Time>>,
        source: VariableSource,
        timeseries_type: TimeseriesType,
    ) -> PyResult<Self> {
        Window::owned(values, time_index, times, source, timeseries_type).map(Self)
    }

    /// All regional values at the index the model reads for this input.
    ///
    /// A point reads index N+1, or N for own state and a lagged edge.
    /// An average reads index N, or N-1 for own state.
    fn get(&self) -> PyResult<PyHemisphericSlice> {
        self.0.get().map(hemispheric)
    }

    /// Time of the values `get()` returns.
    fn get_time(&self) -> PyResult<Time> {
        self.0.get_time()
    }

    /// Regional values `n` steps before those `get()` returns, or None before the first step.
    fn history(&self, n: isize) -> PyResult<Option<PyHemisphericSlice>> {
        Ok(self.0.history(n)?.map(hemispheric))
    }

    /// Number of values `history` can read.
    fn history_len(&self) -> usize {
        self.0.index().history_len()
    }

    /// Regional values at the start and end of the step.
    ///
    /// Raises ValueError on an average and on a component's own state.
    fn interval(&self) -> PyResult<(PyHemisphericSlice, PyHemisphericSlice)> {
        let (start, end) = self.0.interval()?;
        Ok((hemispheric(start), hemispheric(end)))
    }

    /// Regional values at time `t`, held at the first or last values beyond the window.
    fn interpolate(&self, t: Time) -> PyResult<PyHemisphericSlice> {
        self.0.interpolate(t, lerp_regions).map(hemispheric)
    }

    /// Source of the variable, which decides the index `get()` reads.
    #[getter]
    fn source(&self) -> VariableSource {
        self.0.source
    }

    /// Whether the variable is a point or an average.
    #[getter]
    fn timeseries_type(&self) -> TimeseriesType {
        self.0.timeseries_type
    }

    /// Get a single region's timeseries as a TimeseriesWindow
    fn region(&self, region: isize) -> PyResult<PyTimeseriesWindow> {
        let region = region_index(region, 2)?;
        Ok(PyTimeseriesWindow(self.0.map(move |v| v[region])))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "HemisphericTimeseriesWindow(len={}, time_index={})",
            self.0.len(),
            self.0.time_index
        )
    }
}

// =============================================================================
// GridType Python Enum
// =============================================================================

/// Re-export GridType for Python
pub use crate::component::GridType;

#[pymodule]
pub fn state(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFourBoxSlice>()?;
    m.add_class::<PyHemisphericSlice>()?;
    m.add_class::<PyStateValue>()?;
    m.add_class::<PyTimeseriesWindow>()?;
    m.add_class::<PyFourBoxTimeseriesWindow>()?;
    m.add_class::<PyHemisphericTimeseriesWindow>()?;
    m.add_class::<VariableSource>()?;
    Ok(())
}
