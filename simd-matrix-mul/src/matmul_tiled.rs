use std::arch::x86_64::*;

#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matmul_avx_tiled_backend(matrix_a: &[f32], matrix_b: &[f32], matrix_c: &mut [f32], size: usize) {
    matrix_c.fill(0.0);

    let a_ptr = matrix_a.as_ptr();
    let b_ptr = matrix_b.as_ptr();
    let c_ptr = matrix_c.as_mut_ptr();

    // hopefully should fit in L1/L2 cache
    const TILE_SIZE: usize = 64;
    const SIMD_LANES: usize = 8;

    for tile_row_start in (0..size).step_by(TILE_SIZE) {
        for tile_inner_start in (0..size).step_by(TILE_SIZE) {
            for tile_col_start in (0..size).step_by(TILE_SIZE) {
                let tile_row_end = (tile_row_start + TILE_SIZE).min(size);
                let tile_inner_end = (tile_inner_start + TILE_SIZE).min(size);
                let tile_col_end = (tile_col_start + TILE_SIZE).min(size);

                for row in tile_row_start..tile_row_end {
                    for inner in tile_inner_start..tile_inner_end {
                        let a_scalar = *a_ptr.add(row * size + inner);
                        let a_broadcast_vec = _mm256_set1_ps(a_scalar);

                        let b_row_ptr = b_ptr.add(inner * size);
                        let c_row_ptr = c_ptr.add(row * size);

                        let mut col = tile_col_start;

                        while col + SIMD_LANES <= tile_col_end {
                            let b_vec = _mm256_loadu_ps(b_row_ptr.add(col));
                            let c_vec = _mm256_loadu_ps(c_row_ptr.add(col));

                            let updated_c_vec = _mm256_fmadd_ps(a_broadcast_vec, b_vec, c_vec);
                            _mm256_storeu_ps(c_row_ptr.add(col), updated_c_vec);

                            col += SIMD_LANES;
                        }

                        while col < tile_col_end {
                            *c_row_ptr.add(col) += a_scalar * *b_row_ptr.add(col);
                            col += 1
                        }
                    }
                }
            }
        }
    }
}

pub fn matmul_avx_tiled(matrix_a: &[f32], matrix_b: &[f32], matrix_c: &mut [f32], size: usize) {
    let total_elements = size * size;
    assert!(matrix_a.len() >= total_elements && matrix_b.len() >= total_elements && matrix_c.len() >= total_elements);

    // SAFETY: safe
    unsafe { matmul_avx_tiled_backend(matrix_a, matrix_b, matrix_c, size) }
}
