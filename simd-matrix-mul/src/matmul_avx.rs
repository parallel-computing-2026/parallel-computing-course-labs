use std::arch::x86_64::*;

#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matmul_avx_backend(matrix_a: &[f32], matrix_b: &[f32], matrix_c: &mut [f32], size: usize) {
    matrix_c.fill(0.0);

    let a_ptr = matrix_a.as_ptr();
    let b_ptr = matrix_b.as_ptr();
    let c_ptr = matrix_c.as_mut_ptr();

    // f32 count per 256-bit AVX2 register
    const SIMD_LANES: usize = 8;

    for row in 0..size {
        for inner in 0..size {
            let a_scalar = *a_ptr.add(row * size + inner);
            let a_broadcast_vec = _mm256_set1_ps(a_scalar);

            let b_row_ptr = b_ptr.add(inner * size);
            let c_row_ptr = c_ptr.add(row * size);

            let mut col = 0;
            while col + SIMD_LANES <= size {
                let b_vec = _mm256_loadu_ps(b_row_ptr.add(col));
                let c_vec = _mm256_loadu_ps(c_row_ptr.add(col));

                // FMA: c_vec = a_broadcast_vec * b_vec + c_vec
                let updated_c_vec = _mm256_fmadd_ps(a_broadcast_vec, b_vec, c_vec);
                _mm256_storeu_ps(c_row_ptr.add(col), updated_c_vec);

                col += SIMD_LANES;
            }

            while col < size {
                *c_row_ptr.add(col) += a_scalar * *b_row_ptr.add(col);
                col += 1
            }
        }
    }
}

pub fn matmul_avx(matrix_a: &[f32], matrix_b: &[f32], matrix_c: &mut [f32], size: usize) {
    let total_elements = size * size;
    assert!(matrix_a.len() >= total_elements && matrix_b.len() >= total_elements && matrix_c.len() >= total_elements);

    // SAFETY: safe
    unsafe { matmul_avx_backend(matrix_a, matrix_b, matrix_c, size) }
}
