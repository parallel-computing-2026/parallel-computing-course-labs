#![allow(dead_code)]

// TODO: Research this

use std::arch::x86_64::*;

const ROWS: usize = 4;
const COLS: usize = 16; // 2 YMM x 8 lanes
const K_DEPTH: usize = 256; // 256*16*4 B = 16 KB

/// 4x16 block of C in 8 YMM registers
///
/// one load and one store per block instead of one per FMA
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn kernel_4x16(a: *const f32, b_packed: *const f32, c: *mut f32, size: usize, k_depth: usize) {
    let (c0, c1, c2, c3) = (c, c.add(size), c.add(2 * size), c.add(3 * size));

    let mut acc00 = _mm256_loadu_ps(c0); let mut acc01 = _mm256_loadu_ps(c0.add(8));
    let mut acc10 = _mm256_loadu_ps(c1); let mut acc11 = _mm256_loadu_ps(c1.add(8));
    let mut acc20 = _mm256_loadu_ps(c2); let mut acc21 = _mm256_loadu_ps(c2.add(8));
    let mut acc30 = _mm256_loadu_ps(c3); let mut acc31 = _mm256_loadu_ps(c3.add(8));

    for k in 0..k_depth {
        let b0 = _mm256_loadu_ps(b_packed.add(k * COLS));
        let b1 = _mm256_loadu_ps(b_packed.add(k * COLS + 8));

        let a0 = _mm256_set1_ps(*a.add(k));
        acc00 = _mm256_fmadd_ps(a0, b0, acc00); acc01 = _mm256_fmadd_ps(a0, b1, acc01);

        let a1 = _mm256_set1_ps(*a.add(size + k));
        acc10 = _mm256_fmadd_ps(a1, b0, acc10); acc11 = _mm256_fmadd_ps(a1, b1, acc11);

        let a2 = _mm256_set1_ps(*a.add(2 * size + k));
        acc20 = _mm256_fmadd_ps(a2, b0, acc20); acc21 = _mm256_fmadd_ps(a2, b1, acc21);

        let a3 = _mm256_set1_ps(*a.add(3 * size + k));
        acc30 = _mm256_fmadd_ps(a3, b0, acc30); acc31 = _mm256_fmadd_ps(a3, b1, acc31);
    }

    _mm256_storeu_ps(c0 , acc00); _mm256_storeu_ps(c0.add(8), acc01);
    _mm256_storeu_ps(c1 , acc10); _mm256_storeu_ps(c1.add(8), acc11);
    _mm256_storeu_ps(c2 , acc20); _mm256_storeu_ps(c2.add(8), acc21);
    _mm256_storeu_ps(c3 , acc30); _mm256_storeu_ps(c3.add(8), acc31);
}

/// 6x16 block of C in 12 YMM registers
///
/// one load and one store per block instead of one per FMA
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn kernel_6x16(a: *const f32, b_packed: *const f32, c: *mut f32, size: usize, k_depth: usize) {
    let (c0, c1, c2, c3, c4, c5) = (
        c,
        c.add(size),
        c.add(2 * size),
        c.add(3 * size),
        c.add(4 * size),
        c.add(5 * size),
    );

    let mut acc00 = _mm256_loadu_ps(c0); let mut acc01 = _mm256_loadu_ps(c0.add(8));
    let mut acc10 = _mm256_loadu_ps(c1); let mut acc11 = _mm256_loadu_ps(c1.add(8));
    let mut acc20 = _mm256_loadu_ps(c2); let mut acc21 = _mm256_loadu_ps(c2.add(8));
    let mut acc30 = _mm256_loadu_ps(c3); let mut acc31 = _mm256_loadu_ps(c3.add(8));
    let mut acc40 = _mm256_loadu_ps(c4); let mut acc41 = _mm256_loadu_ps(c4.add(8));
    let mut acc50 = _mm256_loadu_ps(c5); let mut acc51 = _mm256_loadu_ps(c5.add(8));

    for k in 0..k_depth {
        let b0 = _mm256_loadu_ps(b_packed.add(k * COLS));
        let b1 = _mm256_loadu_ps(b_packed.add(k * COLS + 8));

        let a0 = _mm256_set1_ps(*a.add(k));
        acc00 = _mm256_fmadd_ps(a0, b0, acc00); acc01 = _mm256_fmadd_ps(a0, b1, acc01);

        let a1 = _mm256_set1_ps(*a.add(size + k));
        acc10 = _mm256_fmadd_ps(a1, b0, acc10); acc11 = _mm256_fmadd_ps(a1, b1, acc11);

        let a2 = _mm256_set1_ps(*a.add(2 * size + k));
        acc20 = _mm256_fmadd_ps(a2, b0, acc20); acc21 = _mm256_fmadd_ps(a2, b1, acc21);

        let a3 = _mm256_set1_ps(*a.add(3 * size + k));
        acc30 = _mm256_fmadd_ps(a3, b0, acc30); acc31 = _mm256_fmadd_ps(a3, b1, acc31);

        let a4 = _mm256_set1_ps(*a.add(4 * size + k));
        acc40 = _mm256_fmadd_ps(a4, b0, acc40); acc41 = _mm256_fmadd_ps(a4, b1, acc41);

        let a5 = _mm256_set1_ps(*a.add(5 * size + k));
        acc50 = _mm256_fmadd_ps(a5, b0, acc50); acc51 = _mm256_fmadd_ps(a5, b1, acc51);
    }

    _mm256_storeu_ps(c0, acc00); _mm256_storeu_ps(c0.add(8), acc01);
    _mm256_storeu_ps(c1, acc10); _mm256_storeu_ps(c1.add(8), acc11);
    _mm256_storeu_ps(c2, acc20); _mm256_storeu_ps(c2.add(8), acc21);
    _mm256_storeu_ps(c3, acc30); _mm256_storeu_ps(c3.add(8), acc31);
    _mm256_storeu_ps(c4, acc40); _mm256_storeu_ps(c4.add(8), acc41);
    _mm256_storeu_ps(c5, acc50); _mm256_storeu_ps(c5.add(8), acc51);
}

unsafe fn kernel_nx16<const ROWS: usize>() {
    todo!()
}


#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matmul_regblock_backend(matrix_a: &[f32], matrix_b: &[f32], matrix_c: &mut [f32], size: usize) {
    matrix_c.fill(0.0);

    let a_ptr = matrix_a.as_ptr();
    let b_ptr = matrix_b.as_ptr();
    let c_ptr = matrix_c.as_mut_ptr();

    // rows/cols covered by 4x16 kernel
    let full_rows = size / ROWS * ROWS;
    let full_cols = size / COLS * COLS;

    let mut b_packed = vec![0.0_f32; K_DEPTH * COLS];
    let b_packed_ptr = b_packed.as_mut_ptr();

    for k_start in (0..size).step_by(K_DEPTH) {
        let k_depth = K_DEPTH.min(size - k_start);

        for col_start in (0..full_cols).step_by(COLS) {

            for k in 0..k_depth {
                std::ptr::copy_nonoverlapping(b_ptr.add((k_start + k) * size + col_start), b_packed_ptr.add(k * COLS), COLS);
            }

            for row_start in (0..full_rows).step_by(ROWS) {
                kernel_4x16(a_ptr.add(row_start * size + k_start), b_packed_ptr, c_ptr.add(row_start * size + col_start), size, k_depth);
            }
        }
    }

    // edges when size is not a multiple of 4 / 16: plain scalar code
    let scalar_edge = |rows: std::ops::Range<usize>, cols: std::ops::Range<usize>| {
        for row in rows {
            for col in cols.clone() {
                let mut sum = 0.0;
                for inner in 0..size {
                    sum += *a_ptr.add(row * size + inner) * *b_ptr.add(inner * size + col);
                }
                *c_ptr.add(row * size + col) = sum;
            }
        }
    };
    scalar_edge(0..size, full_cols..size);      // right strip, all rows
    scalar_edge(full_rows..size, 0..full_cols); // bottom strip
}

pub fn matmul_regblock(matrix_a: &[f32], matrix_b: &[f32], matrix_c: &mut [f32], size: usize) {
    let total_elements = size * size;
    assert!(matrix_a.len() >= total_elements && matrix_b.len() >= total_elements && matrix_c.len() >= total_elements);

    // SAFETY: safe
    unsafe { matmul_regblock_backend(matrix_a, matrix_b, matrix_c, size) }
}
