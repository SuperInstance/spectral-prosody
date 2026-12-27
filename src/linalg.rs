//! Linear algebra primitives: Gaussian elimination, Jacobi eigenvalue method.
//! Also the size limit used across the crate.
//! No external math dependencies — everything from scratch.

/// Largest number of nodes (lines, syllables, rhymes) that is analysed.
pub const MAX_NODES: usize = 1024;

/// Solve Ax = b via Gaussian elimination with partial pivoting.
pub fn gaussian_eliminate(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = a.len();
    if n == 0 || b.len() != n {
        return None;
    }
    if a.iter().any(|row| row.len() != n) || b.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if a.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let tol = a.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs())) * n as f64 * 1e-13;

    // Augmented matrix
    let mut aug: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = a[i].clone();
        row.push(b[i]);
        aug.push(row);
    }

    // Forward elimination with partial pivoting
    for col in 0..n {
        // Find pivot
        let mut max_row = col;
        let mut max_val = aug[col][col].abs();
        for r in (col + 1)..n {
            if aug[r][col].abs() > max_val {
                max_val = aug[r][col].abs();
                max_row = r;
            }
        }
        if max_val <= tol {
            return None; // Singular
        }
        aug.swap(col, max_row);

        let pivot = aug[col][col];
        for r in (col + 1)..n {
            let factor = aug[r][col] / pivot;
            for c in col..=n {
                aug[r][c] -= factor * aug[col][c];
            }
        }
    }

    // Back substitution
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = aug[i][n];
        for j in (i + 1)..n {
            sum -= aug[i][j] * x[j];
        }
        x[i] = sum / aug[i][i];
    }
    Some(x)
}

/// Eigenvalues (ascending) and unit eigenvectors (`vectors[k]` belongs to
/// `values[k]`) of a real symmetric matrix, by cyclic Jacobi sweeps.
/// `None` if the matrix is not square, finite and symmetric, has more than
/// [`MAX_NODES`] rows, or the sweeps do not converge.
pub fn symmetric_eigen(mat: &[Vec<f64>]) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = mat.len();
    if n > MAX_NODES || mat.iter().any(|r| r.len() != n) {
        return None;
    }
    if mat.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let largest = mat.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    if (0..n).any(|i| (0..i).any(|j| (mat[i][j] - mat[j][i]).abs() > 1e-9 * largest)) {
        return None;
    }
    let mut a = mat.to_vec();
    // v[k] is the k-th eigenvector being built.
    let mut v: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    let tol = largest * 1e-13;
    for _sweep in 0..100 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() <= tol {
                    continue;
                }
                rotated = true;
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for row in a.iter_mut() {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
                for m in [&mut a, &mut v] {
                    for k in 0..n {
                        let (x, y) = (m[p][k], m[q][k]);
                        m[p][k] = c * x - s * y;
                        m[q][k] = s * x + c * y;
                    }
                }
            }
        }
        if !rotated {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
            let values = order.iter().map(|&i| a[i][i]).collect();
            let vectors = order.iter().map(|&i| v[i].clone()).collect();
            return Some((values, vectors));
        }
    }
    None
}

/// Eigenvalues of a real symmetric matrix, ascending.
/// Empty when [`symmetric_eigen`] gives no answer.
pub fn jacobi_eigenvalues(mat: &[Vec<f64>]) -> Vec<f64> {
    symmetric_eigen(mat)
        .map(|(values, _)| values)
        .unwrap_or_default()
}

/// Matrix multiplication. `None` if the shapes do not fit.
pub fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let cols = b.first().map_or(0, Vec::len);
    if a.iter().any(|r| r.len() != b.len()) || b.iter().any(|r| r.len() != cols) {
        return None;
    }
    Some(
        a.iter()
            .map(|row| {
                (0..cols)
                    .map(|j| row.iter().zip(b).map(|(x, r)| x * r[j]).sum())
                    .collect()
            })
            .collect(),
    )
}

/// Transpose. `None` if the rows have different lengths.
pub fn transpose(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let cols = a.first().map_or(0, Vec::len);
    if a.iter().any(|r| r.len() != cols) {
        return None;
    }
    Some(
        (0..cols)
            .map(|j| a.iter().map(|r| r[j]).collect())
            .collect(),
    )
}

/// Sum of the diagonal. `None` if the matrix is not square.
pub fn trace(a: &[Vec<f64>]) -> Option<f64> {
    a.iter()
        .enumerate()
        .map(|(i, r)| (r.len() == a.len()).then(|| r[i]))
        .sum()
}

/// Compute the Frobenius norm of a matrix.
pub fn frobenius_norm(a: &[Vec<f64>]) -> f64 {
    a.iter()
        .flat_map(|row| row.iter())
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gaussian_identity() {
        let a = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let b = vec![3.0, 5.0];
        let x = gaussian_eliminate(&a, &b).unwrap();
        assert!((x[0] - 3.0).abs() < 1e-9);
        assert!((x[1] - 5.0).abs() < 1e-9);
    }

    #[test]
    fn test_gaussian_2x2() {
        let a = vec![vec![2.0, 1.0], vec![5.0, 3.0]];
        let b = vec![11.0, 27.0]; // x=6, y=-1 => 12-1=11, 30-3=27 ✓ (no: 2*6+(-1)=11, 5*6+3*(-1)=27) => no. x=6,y=-1 => 2*6+(-1)=11, 30-3=27 => y=-1, so b=27, 5*6+3*(-1)=27 ✓
                                  // Actually let me recheck: 2x+y=11, 5x+3y=27 => from first y=11-2x => 5x+33-6x=27 => -x=-6 => x=6, y=-1
        let x = gaussian_eliminate(&a, &b).unwrap();
        assert!((x[0] - 6.0).abs() < 1e-9);
        assert!((x[1] - (-1.0)).abs() < 1e-9);
    }

    #[test]
    fn test_gaussian_singular() {
        let a = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
        let b = vec![3.0, 6.0];
        assert!(gaussian_eliminate(&a, &b).is_none());
    }

    #[test]
    fn test_jacobi_identity() {
        let a = vec![vec![3.0, 0.0], vec![0.0, 7.0]];
        let eigs = jacobi_eigenvalues(&a);
        assert!((eigs[0] - 3.0).abs() < 1e-6);
        assert!((eigs[1] - 7.0).abs() < 1e-6);
    }

    #[test]
    fn test_jacobi_2x2() {
        let a = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
        let eigs = jacobi_eigenvalues(&a);
        // Eigenvalues: (7 ± sqrt(1+4))/2 = (7 ± sqrt(5))/2... no.
        // λ = (7 ± sqrt(7²-4*11))/2... no. det(A-λI) = (4-λ)(3-λ)-1 = λ²-7λ+11 = 0
        // λ = (7 ± sqrt(49-44))/2 = (7 ± sqrt(5))/2
        let l1 = (7.0 - 5.0_f64.sqrt()) / 2.0;
        let l2 = (7.0 + 5.0_f64.sqrt()) / 2.0;
        assert!((eigs[0] - l1).abs() < 1e-6);
        assert!((eigs[1] - l2).abs() < 1e-6);
    }

    #[test]
    fn test_jacobi_3x3() {
        let a = vec![
            vec![2.0, -1.0, 0.0],
            vec![-1.0, 2.0, -1.0],
            vec![0.0, -1.0, 2.0],
        ];
        let eigs = jacobi_eigenvalues(&a);
        // Path graph P3 eigenvalues: 2-√2, 2, 2+√2
        let sqrt2 = 2.0_f64.sqrt();
        assert!((eigs[0] - (2.0 - sqrt2)).abs() < 1e-4);
        assert!((eigs[1] - 2.0).abs() < 1e-4);
        assert!((eigs[2] - (2.0 + sqrt2)).abs() < 1e-4);
    }

    #[test]
    fn test_trace() {
        let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        assert!((trace(&a).unwrap() - 5.0).abs() < 1e-9);
    }
}
