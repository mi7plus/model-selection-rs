//! Benchmark: `cross_validate` on a non-trivial fold count / dataset size.
//!
//! Run with `cargo bench` (serial) and `cargo bench --features parallel` to get
//! the numbers backing any parallelism claim in the README. The fitted "model"
//! deliberately does a little real work per fold so the parallel path has
//! something to overlap.

use criterion::{criterion_group, criterion_main, Criterion};
use ndarray::{Array1, Array2};
use std::hint::black_box;

use model_selection_rs::evaluate::{cross_validate, BoxedScorer};
use model_selection_rs::scoring::MeanSquaredError;
use model_selection_rs::splitters::KFold;

/// Ordinary least squares on one feature, with a small artificial workload so
/// each fold's fit is not instantaneous (makes the parallel comparison fair).
fn heavy_ols(x: &Array2<f64>, y: &Array1<f64>) -> impl Fn(&Array2<f64>) -> Array1<f64> {
    let n = x.nrows() as f64;
    let xs: Vec<f64> = x.column(0).to_vec();
    let ys: Vec<f64> = y.to_vec();
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let cov: f64 = xs.iter().zip(&ys).map(|(a, b)| (a - mx) * (b - my)).sum();
    let var: f64 = xs.iter().map(|a| (a - mx).powi(2)).sum();

    // Busy-work to simulate a heavier fit.
    let mut acc = 0.0f64;
    for i in 0..200_000u64 {
        acc += ((i as f64).sqrt()).sin();
    }
    let slope = cov / var + acc * 0.0;
    let intercept = my - slope * mx;
    move |xq: &Array2<f64>| xq.column(0).mapv(|v| slope * v + intercept)
}

fn bench_cross_validate(c: &mut Criterion) {
    let n = 2_000;
    let x = Array2::from_shape_fn((n, 1), |(i, _)| i as f64);
    let y = x.column(0).mapv(|v| 2.0 * v + 1.0);
    let kf = KFold::new(10).unwrap();

    c.bench_function("cross_validate_10fold_2000", |b| {
        b.iter(|| {
            let scorers: Vec<BoxedScorer> = vec![Box::new(MeanSquaredError)];
            let res = cross_validate(
                black_box(&kf),
                black_box(&x),
                black_box(&y),
                heavy_ols,
                &scorers,
                false,
            )
            .unwrap();
            black_box(res.mean_test_score(0))
        });
    });
}

criterion_group!(benches, bench_cross_validate);
criterion_main!(benches);
