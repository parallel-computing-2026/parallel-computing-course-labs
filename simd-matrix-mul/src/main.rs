#![allow(unsafe_op_in_unsafe_fn)]

mod matmul;
mod matmul_avx;
mod matmul_tiled;
// mod matmul_regblock;

use std::env;
use std::time::Instant;

use matmul::matmul_basic;
use matmul_avx::matmul_avx;
// use matmul_regblock::matmul_regblock;
use matmul_tiled::matmul_avx_tiled;

fn main() {
    let cli_args: Vec<String> = env::args().collect();
    if cli_args.len() < 3 {
        eprintln!("Usage: {} <mode: basic|avx|tiled> <N: 1024|2048|4096>", cli_args[0]);
        // eprintln!("Usage: {} <mode: basic|avx|tiled|regblock> <N: 1024|2048|4096>", cli_args[0]);
        std::process::exit(1);
    }

    let algorithm_mode = cli_args[1].as_str();
    let matrix_size: usize = cli_args[2].parse().expect("N must be an integer");
    let total_elements = matrix_size * matrix_size;

    let matrix_a = vec![1.0_f32; total_elements];
    let matrix_b = vec![2.0_f32; total_elements];
    let mut matrix_c = vec![0.0_f32; total_elements];

    let start_time = Instant::now();

    match algorithm_mode {
        "basic" => matmul_basic(&matrix_a, &matrix_b, &mut matrix_c, matrix_size),
        "avx" => matmul_avx(&matrix_a, &matrix_b, &mut matrix_c, matrix_size),
        "tiled" => matmul_avx_tiled(&matrix_a, &matrix_b, &mut matrix_c, matrix_size),
        // "regblock" => matmul_regblock(&matrix_a, &matrix_b, &mut matrix_c, matrix_size),
        _ => {
            eprintln!("Unknown mode");
            std::process::exit(1);
        }
    }

    let elapsed = start_time.elapsed();
    println!("Mode: {} | N: {} | Time: {:.6} s | C[0]: {}", algorithm_mode, matrix_size, elapsed.as_secs_f64(), matrix_c[0])
}
