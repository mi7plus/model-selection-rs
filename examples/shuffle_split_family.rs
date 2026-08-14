//! Random-permutation splitters and the repeated K-fold variants.
//!
//! Run with: `cargo run --example shuffle_split_family`

use model_selection_rs::splitters::{
    CvSplitter, RepeatedKFold, RepeatedStratifiedKFold, ShuffleSplit, StratifiedShuffleSplit,
    SubsetSize,
};
use ndarray::Array1;

fn main() {
    let n = 40;
    let y = Array1::from((0..n).map(|i| (i % 2) as i32).collect::<Vec<_>>());

    println!("== ShuffleSplit (5 independent 75/25 draws) ==");
    let ss = ShuffleSplit::new(5)
        .with_test_size(SubsetSize::Fraction(0.25))
        .with_seed(0);
    for (i, (train, test)) in ss.split(n).unwrap().iter().enumerate() {
        println!("  split {i}: train {} / test {}", train.len(), test.len());
    }

    println!("\n== StratifiedShuffleSplit (class balance kept each draw) ==");
    let sss = StratifiedShuffleSplit::new(3, &y)
        .with_test_size(SubsetSize::Fraction(0.25))
        .with_seed(0);
    for (i, (_, test)) in sss.split(n).unwrap().iter().enumerate() {
        let ones = test.iter().filter(|&&j| y[j] == 1).count();
        println!("  split {i}: test size {}, class1 = {ones}", test.len());
    }

    println!(
        "\n== RepeatedKFold (5 folds x 3 repeats = {} splits) ==",
        5 * 3
    );
    let rkf = RepeatedKFold::new(5, 3, 42).unwrap();
    println!("  total splits produced: {}", rkf.split(n).unwrap().len());

    println!(
        "\n== RepeatedStratifiedKFold (2 folds x 4 repeats = {} splits) ==",
        2 * 4
    );
    let rskf = RepeatedStratifiedKFold::new(2, 4, 42, &y).unwrap();
    println!("  total splits produced: {}", rskf.split(n).unwrap().len());
}
