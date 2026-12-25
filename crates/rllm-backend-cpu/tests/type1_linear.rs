//! `Q4_1` / `Q5_1` linear layers through the backend (including `pack_weight`, which on
//! x86_64 with AVX2 repacks them into 8-row tiles) against a dense reference.

use rllm_backend_cpu::{
    ops::quant::{dequantize_into, quantize_f32_to_q4_1, quantize_f32_to_q5_1},
    CpuBackend,
};
use rllm_core::{
    backend::Backend,
    device::Device,
    dtype::DType,
    shape::Shape,
    storage::{CpuStorage, Storage},
    tensor::Tensor,
};

fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 7919 + seed * 104729) % 2001) as f32 - 1000.0) / 400.0)
        .collect()
}

#[test]
fn type1_linear_matches_dense_reference() {
    let (n, k) = (24, 96);
    let wf = data(n * k, 1);
    for (dtype, bytes) in [
        (DType::Q4_1, quantize_f32_to_q4_1(&wf)),
        (DType::Q5_1, quantize_f32_to_q5_1(&wf)),
    ] {
        let mut dense = vec![0f32; n * k];
        dequantize_into(dtype, &bytes, &mut dense).unwrap();
        let w = Tensor::new(
            Shape::new(vec![n, k]),
            dtype,
            Device::Cpu,
            Storage::Cpu(CpuStorage::from_bytes(bytes)),
        );
        let w = CpuBackend.pack_weight(&w).unwrap().unwrap_or(w);
        // Kept at the source size, not converted to a larger format.
        assert_eq!(
            w.dtype().storage_bytes(n * k),
            dtype.storage_bytes(n * k),
            "{}",
            w.dtype()
        );
        for m in [1usize, 3, 40] {
            let xf = data(m * k, 2 + m);
            let x = Tensor::from_f32(&xf, Shape::new(vec![m, k]), Device::Cpu).unwrap();
            let y = CpuBackend.linear(&x, &w).unwrap().to_vec::<f32>().unwrap();
            for i in 0..m {
                for j in 0..n {
                    let want: f32 = (0..k).map(|t| xf[i * k + t] * dense[j * k + t]).sum();
                    let scale: f32 = (0..k).map(|t| (xf[i * k + t] * dense[j * k + t]).abs()).sum();
                    // Q8 activations: ~1% of the absolute sum.
                    assert!(
                        (y[i * n + j] - want).abs() <= 0.01 * scale,
                        "{dtype} m={m} [{i},{j}]: {} vs {want}",
                        y[i * n + j]
                    );
                }
            }
        }
    }
}
