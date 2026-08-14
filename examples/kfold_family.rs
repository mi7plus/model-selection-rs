//! The K-fold splitter family: plain, stratified, group-aware, and both at once.
//!
//! Run with: `cargo run --example kfold_family`

use model_selection_rs::splitters::{
    CvSplitter, GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold,
};
use ndarray::Array1;

fn class_counts(labels: &[i32], idx: &[usize]) -> (usize, usize) {
    let ones = idx.iter().filter(|&&i| labels[i] == 1).count();
    (idx.len() - ones, ones)
}

fn main() {
    // Imbalanced two-class problem: 12 of class 0, 4 of class 1.
    let mut labels = vec![0i32; 12];
    labels.extend([1, 1, 1, 1]);
    let y = Array1::from(labels.clone());
    // Groups: 8 groups of 2 consecutive samples each.
    let groups: Array1<i32> = Array1::from((0..16).map(|i| i / 2).collect::<Vec<_>>());
    let n = 16;

    println!("== plain KFold (k=4) ==");
    for (f, (_, test)) in KFold::new(4).unwrap().split(n).unwrap().iter().enumerate() {
        let (c0, c1) = class_counts(&labels, test);
        println!(
            "  fold {f}: test size {} (class0={c0}, class1={c1})",
            test.len()
        );
    }

    println!("\n== StratifiedKFold (k=4) — class proportions preserved ==");
    for (f, (_, test)) in StratifiedKFold::new(4, &y)
        .unwrap()
        .split(n)
        .unwrap()
        .iter()
        .enumerate()
    {
        let (c0, c1) = class_counts(&labels, test);
        println!("  fold {f}: class0={c0}, class1={c1}");
    }

    println!("\n== GroupKFold (k=4) — no group split across train/test ==");
    for (f, (train, test)) in GroupKFold::new(4, &groups)
        .unwrap()
        .split(n)
        .unwrap()
        .iter()
        .enumerate()
    {
        let test_groups: Vec<i32> = test.iter().map(|&i| groups[i]).collect();
        let leak = train.iter().any(|&i| test_groups.contains(&groups[i]));
        println!("  fold {f}: test groups {test_groups:?} (leak into train? {leak})");
    }

    println!("\n== StratifiedGroupKFold (k=2) — balance AND no group leakage ==");
    for (f, (train, test)) in StratifiedGroupKFold::new(2, &y, &groups)
        .unwrap()
        .split(n)
        .unwrap()
        .iter()
        .enumerate()
    {
        let (c0, c1) = class_counts(&labels, test);
        let test_groups: Vec<i32> = test.iter().map(|&i| groups[i]).collect();
        let leak = train.iter().any(|&i| test_groups.contains(&groups[i]));
        println!("  fold {f}: class0={c0}, class1={c1}, leak? {leak}");
    }
}
