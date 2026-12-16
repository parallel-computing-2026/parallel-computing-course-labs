pub fn matmul_basic(matrix_a: &[f32], matrix_b: &[f32], matrix_c: &mut [f32], size: usize) {
    for row in 0..size {
        for col in 0..size {
            let mut product = 0.0;
            for inner in 0..size {
                let a_value = matrix_a[row * size + inner];
                let b_value = matrix_b[inner * size + col];
                product += a_value * b_value;
            }
            matrix_c[row * size + col] = product;
        }
    }
}

// fn matmul_ikj(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
//     for i in 0..n {
//         for k in 0..n {
//             let a_ik = a[i * n + k];
//             let c_row = &mut c[i * n..(i + 1) * n];
//             let b_row = &b[k * n..(i + 1) * n];
//
//             for j in 0..n {
//                 c_row[j] += a_ik * b_row[j];
//             }
//         }
//     }
// }

// fn matmul_tiled(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
//     const TILE: usize = 64;
//
//     for ii in (0..n).step_by(TILE) {
//         for kk in (0..n).step_by(TILE) {
//             for jj in (0..n).step_by(TILE) {
//                 let i_max = (ii + TILE).min(n);
//                 let k_max = (kk + TILE).min(n);
//                 let j_max = (jj + TILE).min(n);
//
//                 for i in ii..i_max {
//                     for k in kk..k_max {
//                         let a_ik = a[i * n + k];
//                         let c_row = &mut c[i * n..i * n + j_max];
//                         let b_row = &b[k * n..k * n + j_max];
//
//                         for j in jj..j_max {
//                             c_row[j] += a_ik * b_row[j];
//                         }
//                     }
//                 }
//             }
//         }
//     }
// }
