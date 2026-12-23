// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for custom per-pixel shader paints across fills, strokes, glyphs, transforms, clipping,
//! layers, masks, and region rendering.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use vello_cpu::color::PremulRgba8;
use vello_cpu::color::palette::css::{BLACK, BLUE, RED, WHITE};
use vello_cpu::kurbo::{Affine, Circle, Rect, Shape, Stroke};
use vello_cpu::peniko::{BlendMode, Compose, Mix};
use vello_cpu::{
    CustomShader, FillDraw, Layer, Mask, Paint, Pixmap, PremulColor, RasterizerSettings,
    RenderContext, RenderMode, Resources, StrokeDraw,
};

fn red() -> PremulColor {
    PremulColor::from_alpha_color(RED)
}

fn blue() -> PremulColor {
    PremulColor::from_alpha_color(BLUE)
}

fn white() -> PremulColor {
    PremulColor::from_alpha_color(WHITE)
}

fn transparent() -> PremulColor {
    PremulColor::from_alpha_color(BLACK.with_alpha(0.0))
}

fn render(ctx: &RenderContext, resources: &mut Resources, width: u16, height: u16) -> Pixmap {
    let mut pixmap = Pixmap::new(width, height);
    ctx.render(&mut pixmap, resources);
    pixmap
}

fn assert_close(actual: PremulRgba8, expected: PremulColor, tol: u8, msg: &str) {
    let expected = expected.as_premul_rgba8();
    let close = |a: u8, e: u8| a.abs_diff(e) <= tol;
    assert!(
        close(actual.r, expected.r)
            && close(actual.g, expected.g)
            && close(actual.b, expected.b)
            && close(actual.a, expected.a),
        "{msg}: expected {expected:?}, got {actual:?}"
    );
}

struct SolidShader(PremulColor);

impl CustomShader for SolidShader {
    fn shade(&self, _x: f32, _y: f32) -> PremulColor {
        self.0
    }

    fn may_have_transparency(&self) -> bool {
        !self.0.is_opaque()
    }
}

struct HalfPlaneShader {
    split_x: f32,
    left: PremulColor,
    right: PremulColor,
}

impl CustomShader for HalfPlaneShader {
    fn shade(&self, x: f32, _y: f32) -> PremulColor {
        if x < self.split_x {
            self.left
        } else {
            self.right
        }
    }
}

/// A checkerboard shader used to verify coordinates and paint selection.
struct CheckerShader {
    period: f32,
    even: PremulColor,
    odd: PremulColor,
    pixel_evals: AtomicUsize,
}

impl CheckerShader {
    fn new(period: f32, even: PremulColor, odd: PremulColor) -> Self {
        Self {
            period,
            even,
            odd,
            pixel_evals: AtomicUsize::new(0),
        }
    }

    fn color_at(&self, x: f32, y: f32) -> PremulColor {
        let ix = (x / self.period).floor();
        let iy = (y / self.period).floor();
        if (ix + iy).rem_euclid(2.0) == 0.0 {
            self.even
        } else {
            self.odd
        }
    }
}

impl CustomShader for CheckerShader {
    fn shade(&self, x: f32, y: f32) -> PremulColor {
        self.pixel_evals.fetch_add(1, Ordering::Relaxed);
        self.color_at(x, y)
    }
}

/// A four-corner bilinear gradient, which has no built-in equivalent in Vello.
#[derive(Clone, Copy)]
struct BilinearGradientShader {
    rect: Rect,
    top_left: PremulColor,
    top_right: PremulColor,
    bottom_left: PremulColor,
    bottom_right: PremulColor,
}

impl BilinearGradientShader {
    fn lerp(a: PremulColor, b: PremulColor, t: f32) -> PremulColor {
        let a = a.as_premul_f32().components;
        let b = b.as_premul_f32().components;
        let mut components = [0.0; 4];
        for ((out, a), b) in components.iter_mut().zip(a).zip(b) {
            *out = a + (b - a) * t;
        }
        PremulColor::from_premul_components(components)
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "the test uses a small rectangle whose coordinates fit comfortably in f32"
    )]
    fn color_at(&self, x: f32, y: f32) -> PremulColor {
        let u = ((x - self.rect.x0 as f32) / self.rect.width() as f32).clamp(0.0, 1.0);
        let v = ((y - self.rect.y0 as f32) / self.rect.height() as f32).clamp(0.0, 1.0);

        let top = Self::lerp(self.top_left, self.top_right, u);
        let bottom = Self::lerp(self.bottom_left, self.bottom_right, u);
        Self::lerp(top, bottom, v)
    }
}

impl CustomShader for BilinearGradientShader {
    fn shade(&self, x: f32, y: f32) -> PremulColor {
        self.color_at(x, y)
    }

    fn may_have_transparency(&self) -> bool {
        [
            self.top_left,
            self.top_right,
            self.bottom_left,
            self.bottom_right,
        ]
        .iter()
        .any(|color| !color.is_opaque())
    }
}

/// Verifies that overriding `shade_span` is actually used by the rasterizer.
struct SpanShader {
    span_calls: AtomicUsize,
    pixel_evals: AtomicUsize,
}

impl CustomShader for SpanShader {
    fn shade(&self, _x: f32, _y: f32) -> PremulColor {
        panic!("the rasterizer should call shade_span directly")
    }

    fn shade_span(&self, x: f32, y: f32, dx: f32, dy: f32, out: &mut [PremulColor]) {
        self.span_calls.fetch_add(1, Ordering::Relaxed);
        self.pixel_evals.fetch_add(out.len(), Ordering::Relaxed);
        let mut px = x;
        let mut py = y;
        for slot in out {
            *slot = if px < 16.0 { red() } else { blue() };
            px += dx;
            py += dy;
            let _ = py;
        }
    }
}

fn register_paint(resources: &mut Resources, shader: impl CustomShader + 'static) -> Paint {
    let handle = resources.register_custom_paint(shader);
    Paint::new_custom(handle)
}

fn register_paint_shared(resources: &mut Resources, shader: Arc<dyn CustomShader>) -> Paint {
    let handle = resources.register_custom_paint_shared(shader);
    Paint::new_custom(handle)
}

#[test]
fn custom_shader_fills_and_strokes_paths() {
    let shader = Arc::new(CheckerShader::new(4.0, red(), blue()));
    let mut resources = Resources::new();
    let paint = register_paint_shared(&mut resources, shader.clone());
    let mut ctx = RenderContext::new(64, 64);
    ctx.fill(FillDraw::new(
        &Circle::new((32.0, 32.0), 10.0).to_path(0.1),
        &paint,
    ));
    ctx.stroke(StrokeDraw::new(
        &Circle::new((32.0, 32.0), 22.0).to_path(0.1),
        &Stroke::new(4.0),
        &paint,
    ));
    ctx.flush();

    let pixmap = render(&ctx, &mut resources, 64, 64);

    // Fill pixel centers (32.5, 32.5) and (36.5, 32.5) fall into different checker cells.
    assert_eq!(
        pixmap.sample(32, 32),
        shader.color_at(32.5, 32.5).as_premul_rgba8()
    );
    assert_eq!(
        pixmap.sample(36, 32),
        shader.color_at(36.5, 32.5).as_premul_rgba8()
    );
    // Stroke pixel centers near the top and bottom of the radius-22 circle.
    assert_eq!(
        pixmap.sample(32, 10),
        shader.color_at(32.5, 10.5).as_premul_rgba8()
    );
    assert_eq!(
        pixmap.sample(32, 53),
        shader.color_at(32.5, 53.5).as_premul_rgba8()
    );
    assert_eq!(pixmap.sample(2, 2), transparent().as_premul_rgba8());

    let evals = shader.pixel_evals.load(Ordering::Relaxed);
    assert!(evals > 0, "shader should be evaluated");
    assert!(
        evals < 64 * 64 / 2,
        "shader should only be evaluated over covered pixels, got {evals}"
    );
}

#[test]
fn custom_shader_bilinear_gradient() {
    let shader = BilinearGradientShader {
        rect: Rect::new(0.0, 0.0, 80.0, 40.0),
        top_left: red(),
        top_right: white(),
        bottom_left: blue(),
        bottom_right: transparent(),
    };
    let mut resources = Resources::new();
    let paint = register_paint(&mut resources, shader);
    let mut ctx = RenderContext::new(80, 40);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 80.0, 40.0), &paint));
    ctx.flush();

    let pixmap = render(&ctx, &mut resources, 80, 40);

    // Pixel centers map through the shader's rectangle to independent u/v coordinates.
    for (x, y) in [(0, 0), (79, 0), (0, 39), (79, 39), (40, 20)] {
        let px = x as f32 + 0.5;
        let py = y as f32 + 0.5;
        assert_close(
            pixmap.sample(x, y),
            shader.color_at(px, py),
            1,
            &format!("bilinear gradient at ({x}, {y})"),
        );
    }

    // The corners are clearly different, confirming that both interpolation axes are active.
    assert_ne!(pixmap.sample(0, 0), pixmap.sample(79, 0));
    assert_ne!(pixmap.sample(0, 0), pixmap.sample(0, 39));
    assert_ne!(pixmap.sample(79, 0), pixmap.sample(79, 39));
}

#[test]
fn custom_shader_applies_scene_and_paint_transforms() {
    let mut resources = Resources::new();

    let scene_transform = Affine::translate((8.0, 8.0)) * Affine::scale(2.0);
    let paint = register_paint(
        &mut resources,
        HalfPlaneShader {
            split_x: 4.0,
            left: red(),
            right: blue(),
        },
    );
    let mut ctx = RenderContext::new(64, 64);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 8.0, 8.0), &paint).with_transform(scene_transform));
    ctx.flush();
    let pixmap = render(&ctx, &mut resources, 64, 64);

    assert_eq!(pixmap.sample(15, 12), red().as_premul_rgba8());
    assert_eq!(pixmap.sample(16, 12), blue().as_premul_rgba8());
    assert_eq!(pixmap.sample(7, 12), transparent().as_premul_rgba8());
    assert_eq!(pixmap.sample(24, 12), transparent().as_premul_rgba8());

    let paint = register_paint(
        &mut resources,
        HalfPlaneShader {
            split_x: 2.0,
            left: red(),
            right: blue(),
        },
    )
    .with_transform(Affine::scale(2.0));
    let mut ctx = RenderContext::new(64, 64);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 8.0, 8.0), &paint).with_transform(scene_transform));
    ctx.flush();
    let pixmap = render(&ctx, &mut resources, 64, 64);

    assert_eq!(pixmap.sample(15, 12), red().as_premul_rgba8());
    assert_eq!(pixmap.sample(16, 12), blue().as_premul_rgba8());
}

#[test]
fn custom_shader_respects_and_uses_span_override() {
    let shader = Arc::new(SpanShader {
        span_calls: AtomicUsize::new(0),
        pixel_evals: AtomicUsize::new(0),
    });
    let mut resources = Resources::new();
    let paint = register_paint_shared(&mut resources, shader.clone());
    let mut ctx = RenderContext::new(32, 16);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 32.0, 16.0), &paint));
    ctx.flush();

    let pixmap = render(&ctx, &mut resources, 32, 16);

    assert_eq!(pixmap.sample(15, 8), red().as_premul_rgba8());
    assert_eq!(pixmap.sample(16, 8), blue().as_premul_rgba8());
    assert!(shader.span_calls.load(Ordering::Relaxed) > 0);
    assert_eq!(
        shader.pixel_evals.load(Ordering::Relaxed),
        32 * 16,
        "each covered pixel should be evaluated through the span API"
    );
}

#[test]
fn custom_shader_works_with_clipping() {
    let mut ctx = RenderContext::new(32, 32);
    let mut resources = Resources::new();
    let paint = register_paint(&mut resources, SolidShader(red()));
    ctx.push_clip(
        vello_cpu::Clip::new(Rect::new(8.0, 8.0, 24.0, 24.0)),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 32.0, 32.0), &paint));
    ctx.pop_clip();
    ctx.flush();

    let pixmap = render(&ctx, &mut resources, 32, 32);

    assert_eq!(pixmap.sample(12, 12), red().as_premul_rgba8());
    assert_eq!(pixmap.sample(4, 4), transparent().as_premul_rgba8());
    assert_eq!(pixmap.sample(26, 26), transparent().as_premul_rgba8());
}

#[test]
fn custom_shader_works_with_group_opacity_and_blend() {
    let mut ctx = RenderContext::new(32, 32);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 32.0, 32.0), BLUE));
    ctx.push_layer(
        Layer::default()
            .with_blend_mode(BlendMode::new(Mix::Multiply, Compose::SrcOver))
            .with_opacity(0.5),
        Affine::IDENTITY,
    );
    let mut resources = Resources::new();
    let paint = register_paint(&mut resources, SolidShader(red()));
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 32.0, 32.0), &paint));
    ctx.pop_layer();
    ctx.flush();

    let pixmap = render(&ctx, &mut resources, 32, 32);

    // Multiply red with blue gives black; compositing the layer at 50% opacity keeps half
    // of the blue background.
    let pixel = pixmap.sample(16, 16);
    assert!(pixel.r <= 2, "unexpected red channel: {pixel:?}");
    assert!(pixel.g <= 2, "unexpected green channel: {pixel:?}");
    assert!(
        (125..=130).contains(&pixel.b),
        "expected roughly half blue, got {pixel:?}"
    );
    assert_eq!(pixel.a, 255);
}

#[test]
fn custom_shader_works_with_soft_masks() {
    let width = 32_u16;
    let height = 32_u16;
    let data = (0..usize::from(width) * usize::from(height))
        .map(|i| {
            let x = i % usize::from(width);
            if x < 16 { 255 } else { 128 }
        })
        .collect();
    let mask = Mask::from_parts(data, width, height);

    let mut resources = Resources::new();
    let paint = register_paint(&mut resources, SolidShader(red()));

    let mut ctx = RenderContext::new(width, height);
    ctx.fill(
        FillDraw::new(
            Rect::new(0.0, 0.0, f64::from(width), f64::from(height)),
            &paint,
        )
        .with_mask(&mask),
    );
    ctx.flush();
    let pixmap = render(&ctx, &mut resources, width, height);
    assert_close(pixmap.sample(8, 16), red(), 1, "unmasked side");
    let masked = pixmap.sample(24, 16);
    assert!(
        (126..=130).contains(&masked.r)
            && masked.g == 0
            && masked.b == 0
            && (126..=130).contains(&masked.a),
        "expected soft mask to modulate alpha and color, got {masked:?}"
    );

    let mut ctx = RenderContext::new(width, height);
    ctx.push_layer(Layer::default().with_mask(&mask), Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(0.0, 0.0, f64::from(width), f64::from(height)),
        &paint,
    ));
    ctx.pop_layer();
    ctx.flush();
    let pixmap = render(&ctx, &mut resources, width, height);
    assert_close(pixmap.sample(8, 16), red(), 1, "mask layer unmasked side");
    let masked = pixmap.sample(24, 16);
    assert!(
        (126..=130).contains(&masked.r)
            && masked.g == 0
            && masked.b == 0
            && (126..=130).contains(&masked.a),
        "expected mask layer to modulate alpha and color, got {masked:?}"
    );
}

#[test]
fn custom_shader_respects_render_region_offset() {
    let mut resources = Resources::new();
    let paint = register_paint(
        &mut resources,
        HalfPlaneShader {
            split_x: 8.0,
            left: red(),
            right: blue(),
        },
    );
    let mut ctx = RenderContext::new(16, 16);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 16.0, 16.0), &paint));
    ctx.flush();

    let mut pixmap = Pixmap::new(32, 32);
    ctx.render_with(
        &mut pixmap,
        &mut resources,
        RasterizerSettings {
            offset: (8, 8),
            ..Default::default()
        },
    );

    assert_eq!(pixmap.sample(8, 8), red().as_premul_rgba8());
    assert_eq!(pixmap.sample(15, 8), red().as_premul_rgba8());
    assert_eq!(pixmap.sample(16, 8), blue().as_premul_rgba8());
    assert_eq!(pixmap.sample(23, 8), blue().as_premul_rgba8());
    assert_eq!(pixmap.sample(0, 0), transparent().as_premul_rgba8());
    assert_eq!(pixmap.sample(24, 8), transparent().as_premul_rgba8());
    assert_eq!(pixmap.sample(8, 24), transparent().as_premul_rgba8());
}

#[test]
fn custom_shader_renders_with_both_fine_kernels() {
    let mut resources = Resources::new();
    for mode in [RenderMode::OptimizeSpeed, RenderMode::OptimizeQuality] {
        let paint = register_paint(
            &mut resources,
            HalfPlaneShader {
                split_x: 16.0,
                left: red(),
                right: blue(),
            },
        );
        let mut ctx = RenderContext::new(32, 32);
        ctx.fill(FillDraw::new(
            &Circle::new((16.0, 16.0), 12.0).to_path(0.1),
            &paint,
        ));
        ctx.flush();

        let mut pixmap = Pixmap::new(32, 32);
        ctx.render_with(
            &mut pixmap,
            &mut resources,
            RasterizerSettings {
                render_mode: mode,
                ..Default::default()
            },
        );

        assert_eq!(pixmap.sample(12, 16), red().as_premul_rgba8(), "{mode:?}");
        assert_eq!(pixmap.sample(20, 16), blue().as_premul_rgba8(), "{mode:?}");
        assert_eq!(
            pixmap.sample(1, 1),
            transparent().as_premul_rgba8(),
            "{mode:?}"
        );
    }
}

#[test]
fn custom_shader_preserves_existing_paints() {
    let mut resources = Resources::new();
    let paint = register_paint(&mut resources, SolidShader(blue()));
    let mut ctx = RenderContext::new(32, 32);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 16.0, 32.0), RED));
    ctx.fill(FillDraw::new(Rect::new(16.0, 0.0, 32.0, 16.0), &paint));
    ctx.fill(FillDraw::new(Rect::new(0.0, 16.0, 32.0, 32.0), WHITE));
    ctx.flush();

    let pixmap = render(&ctx, &mut resources, 32, 32);

    assert_eq!(pixmap.sample(4, 4), red().as_premul_rgba8());
    assert_eq!(pixmap.sample(20, 4), blue().as_premul_rgba8());
    assert_eq!(pixmap.sample(4, 20), white().as_premul_rgba8());
    assert_eq!(pixmap.sample(20, 20), white().as_premul_rgba8());
}

#[cfg(feature = "multithreading")]
#[test]
fn custom_shader_works_with_multithreaded_rendering() {
    use vello_cpu::{Level, RenderSettings};

    let mut resources = Resources::new();
    let paint = register_paint_shared(
        &mut resources,
        Arc::new(CheckerShader::new(8.0, red(), blue())),
    );
    let mut ctx = RenderContext::new_with(
        128,
        128,
        RenderSettings {
            level: Level::new(),
            num_threads: 4,
        },
    );
    ctx.fill(FillDraw::new(
        &Circle::new((64.0, 64.0), 40.0).to_path(0.1),
        &paint,
    ));
    ctx.flush();

    let pixmap = render(&ctx, &mut resources, 128, 128);
    assert_eq!(pixmap.sample(64, 64), red().as_premul_rgba8());
    assert_eq!(pixmap.sample(2, 2), transparent().as_premul_rgba8());
}

#[cfg(feature = "text")]
mod glyph_tests {
    use super::*;
    use vello_cpu::Glyph;
    use vello_cpu::peniko::{Blob, FontData};

    const ROBOTO_FONT: &[u8] = include_bytes!("../../assets/roboto/Roboto-Regular.ttf");

    fn assert_glyph_used_checker(pixmap: &Pixmap, shader: &CheckerShader) {
        let mut red_pixels = 0;
        let mut blue_pixels = 0;
        for y in 0..pixmap.height() {
            for x in 0..pixmap.width() {
                let pixel = pixmap.sample(x, y);
                if pixel.a == 0 {
                    continue;
                }
                let expected = shader
                    .color_at(x as f32 + 0.5 - 8.0, y as f32 + 0.5 - 44.0)
                    .as_premul_rgba8();
                if expected.r > 0 {
                    // An opaque red shader color modulated by glyph coverage keeps r == a and
                    // clears green and blue.
                    assert!(
                        pixel.g == 0 && pixel.b == 0 && pixel.r.abs_diff(pixel.a) <= 1,
                        "pixel ({x}, {y}) should be red-modulated coverage, got {pixel:?}"
                    );
                    if pixel.a == 255 {
                        assert_eq!(pixel, expected, "pixel ({x}, {y})");
                    }
                    red_pixels += 1;
                } else {
                    // An opaque blue shader color modulated by glyph coverage keeps b == a and
                    // clears red and green.
                    assert!(
                        pixel.r == 0 && pixel.g == 0 && pixel.b.abs_diff(pixel.a) <= 1,
                        "pixel ({x}, {y}) should be blue-modulated coverage, got {pixel:?}"
                    );
                    if pixel.a == 255 {
                        assert_eq!(pixel, expected, "pixel ({x}, {y})");
                    }
                    blue_pixels += 1;
                }
            }
        }
        assert!(red_pixels > 0, "expected red checker pixels in glyph");
        assert!(blue_pixels > 0, "expected blue checker pixels in glyph");
    }

    #[test]
    fn custom_shader_fills_glyphs() {
        let font = FontData::new(Blob::new(Arc::new(ROBOTO_FONT)), 0);
        let shader = Arc::new(CheckerShader::new(4.0, red(), blue()));
        let mut resources = Resources::new();
        let paint = register_paint_shared(&mut resources, shader.clone());
        let mut ctx = RenderContext::new(64, 64);
        ctx.glyph_run(
            &mut resources,
            &font,
            &paint,
            Affine::translate((8.0, 44.0)),
            None,
        )
        .font_size(32.0)
        .atlas_cache(true)
        .hint(false)
        .fill_glyphs(
            [Glyph {
                id: 44,
                x: 0.0,
                y: 0.0,
            }]
            .into_iter(),
        )
        .unwrap();
        ctx.flush();

        let pixmap = render(&ctx, &mut resources, 64, 64);
        assert_glyph_used_checker(&pixmap, &shader);
    }

    #[test]
    fn custom_shader_strokes_glyphs() {
        let font = FontData::new(Blob::new(Arc::new(ROBOTO_FONT)), 0);
        let shader = Arc::new(CheckerShader::new(4.0, red(), blue()));
        let mut resources = Resources::new();
        let paint = register_paint_shared(&mut resources, shader.clone());
        let mut ctx = RenderContext::new(64, 64);
        ctx.glyph_run(
            &mut resources,
            &font,
            &paint,
            Affine::translate((8.0, 44.0)),
            None,
        )
        .font_size(32.0)
        .hint(false)
        .stroke_glyphs(
            &Stroke::new(1.5),
            [Glyph {
                id: 44,
                x: 0.0,
                y: 0.0,
            }]
            .into_iter(),
        )
        .unwrap();
        ctx.flush();

        let pixmap = render(&ctx, &mut resources, 64, 64);
        assert_glyph_used_checker(&pixmap, &shader);
    }
}
