// Narrow Inkling LoRA update. Called only for validated dense float32 buffers.
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

fn gemm(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: i32,
    k: i32,
    n: i32,
    ta: bool,
    tb: bool,
    beta: f32,
) {
    assert_eq!(a.len(), (m * k) as usize);
    assert_eq!(b.len(), (k * n) as usize);
    assert_eq!(c.len(), (m * n) as usize);
    unsafe {
        cblas_sgemm(
            101,
            111 + ta as i32,
            111 + tb as i32,
            m,
            n,
            k,
            1.,
            a.as_ptr(),
            if ta { m } else { k },
            b.as_ptr(),
            if tb { k } else { n },
            beta,
            c.as_mut_ptr(),
            n,
        );
    }
}

fn adam(p: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32], lr: f32, t: i32) {
    let a = lr / (1. - 0.9f32.powi(t));
    let b = 1. / (1. - 0.999f32.powi(t));
    for (((p, m), v), &g) in p.iter_mut().zip(m).zip(v).zip(g) {
        *m = 0.9 * *m + 0.1 * g;
        *v = 0.999 * *v + 0.001 * g * g;
        *p -= a * *m / ((*v * b).sqrt() + 1e-6);
    }
}

#[no_mangle]
pub unsafe extern "C" fn run_evaluated(
    n: i32,
    h: i32,
    r: i32,
    c: i32,
    mode: i32,
    cap: f32,
    lr: f32,
    offset: i32,
    count: i32,
    evaluate: i32,
    x: *const f32,
    base: *const f32,
    y: *const f32,
    params: *mut f32,
    out: *mut f32,
) -> i32 {
    let size = ((h + c) * r) as usize;
    let x = std::slice::from_raw_parts(x, (n * h) as usize);
    let base = std::slice::from_raw_parts(base, (n * c) as usize);
    let y = std::slice::from_raw_parts(y, base.len());
    let state = std::slice::from_raw_parts_mut(params, 3 * size);
    let (p, mv) = state.split_at_mut(size);
    let (m, v) = mv.split_at_mut(size);
    let mut hidden = vec![0.; (n * r) as usize];
    let mut dh = hidden.clone();
    let mut logits = base.to_vec();
    let mut g = vec![0.; size];
    let mut deriv = vec![0.; c as usize];
    for step in 0..count + evaluate {
        let (a, b) = p.split_at((h * r) as usize);
        gemm(x, a, &mut hidden, n, h, r, false, false, 0.);
        logits.copy_from_slice(base);
        gemm(&hidden, b, &mut logits, n, r, c, false, false, 1.);
        // Accumulate in f64 to avoid drift across up to 16,384 rows.
        let mut loss = 0.0_f64;
        for (row, target) in logits
            .chunks_exact_mut(c as usize)
            .zip(y.chunks_exact(c as usize))
        {
            let mut top = f32::NEG_INFINITY;
            for (z, d) in row.iter_mut().zip(&mut deriv) {
                let t = (*z / cap).tanh();
                *d = 1. - t * t;
                *z = t * cap;
                top = top.max(*z);
            }
            let mut sum = 0.;
            let mut val = 0.;
            for (z, t) in row.iter_mut().zip(target) {
                if mode == 0 {
                    val += (*z - top) * t;
                }
                *z = (*z - top).exp();
                sum += *z;
                if mode == 1 {
                    val += *z * t;
                }
            }
            if mode == 0 {
                loss += (sum.ln() - val) as f64;
            } else {
                val /= sum;
                loss -= val as f64;
            }
            for ((z, t), d) in row.iter_mut().zip(target).zip(&deriv) {
                let prob = *z / sum;
                *z = (if mode == 0 {
                    prob - t
                } else {
                    prob * (val - t)
                }) * d
                    / (n as f32);
            }
        }
        *out.add(step as usize) = (loss / n as f64) as f32;
        if !loss.is_finite() {
            return 1;
        }
        // Optional last forward pass reads the committed parameters without
        // advancing the optimizer. Its loss occupies out[count].
        if step == count {
            break;
        }
        let (da, db) = g.split_at_mut((h * r) as usize);
        gemm(&hidden, &logits, db, r, n, c, true, false, 0.);
        gemm(&logits, b, &mut dh, n, c, r, false, true, 0.);
        gemm(x, &dh, da, h, n, r, true, false, 0.);
        adam(p, m, v, &g, lr, offset + step + 1);
    }
    // Bitwise reduction allows SIMD while still rejecting NaNs and infinities.
    if state.iter().fold(true, |ok, x| ok & x.is_finite()) {
        0
    } else {
        1
    }
}
