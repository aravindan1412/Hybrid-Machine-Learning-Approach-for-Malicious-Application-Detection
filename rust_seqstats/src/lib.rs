use ndarray::{Array3, Axis};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex};

fn fft_energy_first3(x: &Array3<f32>) -> ndarray::Array2<f32> {
	let (n, t, f) = (x.shape()[0], x.shape()[1], x.shape()[2]);
	let mut out = ndarray::Array2::<f32>::zeros((n, f));
	let mut planner = FftPlanner::<f32>::new();
	let fft = planner.plan_fft_forward(t);
	let mut buf: Vec<Complex<f32>> = vec![Complex{re:0.0, im:0.0}; t];
	for i in 0..n {
		for j in 0..f {
			for tt in 0..t { buf[tt].re = x[(i, tt, j)]; buf[tt].im = 0.0; }
			fft.process(&mut buf);
			let mut energy = 0.0f32;
			for k in 1..4.min(t) { let c = buf[k]; energy += c.norm_sqr(); }
			out[(i, j)] = energy;
		}
	}
	out
}

#[pyfunction]
fn seq_stats(py: Python<'_>, x: PyReadonlyArray3<f32>) -> PyResult<(&PyArray2<f32>, &PyArray2<f32>, &PyArray2<f32>, &PyArray2<f32>, &PyArray2<f32>)> {
	let x = x.as_array();
	let mean = x.mean_axis(Axis(1)).unwrap();
	let std = x.std_axis(Axis(1), 0.0);
	let min = x.map_axis(Axis(1), |v| v.iter().cloned().fold(f32::INFINITY, f32::min));
	let max = x.map_axis(Axis(1), |v| v.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
	let energy = fft_energy_first3(&x.to_owned());
	Ok((
		mean.into_pyarray(py),
		std.into_pyarray(py),
		min.into_pyarray(py),
		max.into_pyarray(py),
		energy.into_pyarray(py),
	))
}

#[pymodule]
fn seqstats(_py: Python, m: &PyModule) -> PyResult<()> {
	m.add_function(wrap_pyfunction!(seq_stats, m)?)?;
	Ok(())
}



