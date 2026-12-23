// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::fine::{default_blend, fill_single};
use criterion::{Bencher, Criterion};
use std::sync::Arc;
use vello_common::encode::encode_custom_paint;
use vello_common::fearless_simd::Simd;
use vello_common::kurbo::Affine;
use vello_common::paint::{CustomPaint, PremulColor};
use vello_cpu::CustomShader;
use vello_cpu::fine::{Fine, FineKernel};
use vello_dev_macros::vello_bench;

pub fn shader(c: &mut Criterion) {
    checker_short(c);
    checker_long(c);
}

/// A simple checkerboard shader used to exercise the custom shader fine path.
struct CheckerShader {
    period: f32,
    even: PremulColor,
    odd: PremulColor,
}

impl CustomShader for CheckerShader {
    fn shade(&self, x: f32, y: f32) -> PremulColor {
        let cell = ((x / self.period).floor() + (y / self.period).floor()).rem_euclid(2.0);
        if cell == 0.0 { self.even } else { self.odd }
    }

    fn shade_span(&self, x: f32, y: f32, dx: f32, dy: f32, out: &mut [PremulColor]) {
        let mut px = x;
        let mut py = y;
        for slot in out {
            let cell = ((px / self.period).floor() + (py / self.period).floor()).rem_euclid(2.0);
            *slot = if cell == 0.0 { self.even } else { self.odd };
            px += dx;
            py += dy;
        }
    }
}

fn shader_fill<S: Simd, N: FineKernel<S>>(b: &mut Bencher<'_>, fine: &mut Fine<S, N>, width: u16) {
    let shader = Arc::new(CheckerShader {
        period: 8.0,
        even: PremulColor::from_premul_components([0.2, 0.4, 0.6, 1.0]),
        odd: PremulColor::from_premul_components([0.8, 0.3, 0.1, 0.5]),
    });
    let paint = CustomPaint::new(0).with_may_have_transparency(true);
    let mut encoded_paints = Vec::new();
    let paint = encode_custom_paint(paint, &mut encoded_paints, Affine::IDENTITY)
        .expect("identity transform is invertible");
    let custom_paints = [Some(shader as Arc<dyn CustomShader>)];

    fill_single(
        &paint,
        &encoded_paints,
        width,
        b,
        default_blend(),
        fine,
        &custom_paints,
    );
}

#[vello_bench]
pub fn checker_short<S: Simd, N: FineKernel<S>>(b: &mut Bencher<'_>, fine: &mut Fine<S, N>) {
    shader_fill(b, fine, 32);
}

#[vello_bench]
pub fn checker_long<S: Simd, N: FineKernel<S>>(b: &mut Bencher<'_>, fine: &mut Fine<S, N>) {
    shader_fill(b, fine, 256);
}
