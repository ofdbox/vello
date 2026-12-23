// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Fine rasterizer painter for custom user shader paints.

use crate::fine::Painter;
use crate::kurbo::{Affine, Point};
use crate::shader::CustomShader;
use vello_common::paint::PremulColor;
use vello_common::tile::Tile;

const TILE_HEIGHT: usize = Tile::HEIGHT as usize;

/// Evaluates a [`CustomShader`] for a span of pixels in the fine rasterizer's tile layout.
///
/// The fine buffer stores four vertically adjacent pixels per column, so each column is
/// evaluated through one [`CustomShader::shade_span`] call and then converted to the target
/// kernel's numeric format.
pub(crate) struct CustomShaderPainter<'a> {
    shader: &'a dyn CustomShader,
    /// Paint-space position of the first pixel.
    origin_x: f32,
    origin_y: f32,
    /// Paint-space step between adjacent columns.
    x_step_x: f32,
    x_step_y: f32,
    /// Paint-space step between adjacent rows.
    y_step_x: f32,
    y_step_y: f32,
}

impl<'a> CustomShaderPainter<'a> {
    pub(crate) fn new(
        shader: &'a dyn CustomShader,
        transform: Affine,
        start_x: f64,
        start_y: f64,
    ) -> Self {
        let origin = transform * Point::new(start_x, start_y);
        let next_x = transform * Point::new(start_x + 1.0, start_y);
        let next_y = transform * Point::new(start_x, start_y + 1.0);

        Self {
            shader,
            origin_x: origin.x as f32,
            origin_y: origin.y as f32,
            x_step_x: (next_x.x - origin.x) as f32,
            x_step_y: (next_x.y - origin.y) as f32,
            y_step_x: (next_y.x - origin.x) as f32,
            y_step_y: (next_y.y - origin.y) as f32,
        }
    }
}

#[inline(always)]
fn clamp_premul([r, g, b, a]: [f32; 4]) -> [f32; 4] {
    let a = if a.is_finite() {
        a.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let clamp_rgb = |v: f32| {
        if v.is_finite() { v.clamp(0.0, a) } else { 0.0 }
    };
    [clamp_rgb(r), clamp_rgb(g), clamp_rgb(b), a]
}

impl Painter for CustomShaderPainter<'_> {
    fn paint_u8(self, buf: &mut [u8]) {
        let mut colors = [PremulColor::from_premul_components([0.0; 4]); TILE_HEIGHT];
        let mut col_x = self.origin_x;
        let mut col_y = self.origin_y;

        for chunk in buf.as_chunks_mut::<{ TILE_HEIGHT * 4 }>().0 {
            self.shader
                .shade_span(col_x, col_y, self.y_step_x, self.y_step_y, &mut colors);

            for (pixel, color) in chunk.as_chunks_mut::<4>().0.iter_mut().zip(colors) {
                let [r, g, b, a] = clamp_premul(color.as_premul_f32().components);
                pixel[0] = (r * 255.0 + 0.5) as u8;
                pixel[1] = (g * 255.0 + 0.5) as u8;
                pixel[2] = (b * 255.0 + 0.5) as u8;
                pixel[3] = (a * 255.0 + 0.5) as u8;
            }

            col_x += self.x_step_x;
            col_y += self.x_step_y;
        }
    }

    fn paint_f32(self, buf: &mut [f32]) {
        let mut colors = [PremulColor::from_premul_components([0.0; 4]); TILE_HEIGHT];
        let mut col_x = self.origin_x;
        let mut col_y = self.origin_y;

        for chunk in buf.as_chunks_mut::<{ TILE_HEIGHT * 4 }>().0 {
            self.shader
                .shade_span(col_x, col_y, self.y_step_x, self.y_step_y, &mut colors);

            for (pixel, color) in chunk.as_chunks_mut::<4>().0.iter_mut().zip(colors) {
                pixel.copy_from_slice(&clamp_premul(color.as_premul_f32().components));
            }

            col_x += self.x_step_x;
            col_y += self.x_step_y;
        }
    }
}
