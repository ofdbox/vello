// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Rendering a gradient that Vello's built-in paint types do not provide.
//!
//! The [`BilinearGradient`] shader interpolates between four corner colors over a rectangle.
//! Vello has linear, radial, and sweep gradients, but no built-in gradient with two independent
//! interpolation axes. Registering the shader with `Resources` returns a `CustomPaint` handle that
//! can be used for fills, strokes, and glyphs like any other paint.

use vello_cpu::color::palette::css::{BLUE, CYAN, DEEP_PINK, YELLOW};
use vello_cpu::kurbo::Rect;
use vello_cpu::{CustomShader, FillDraw, Paint, Pixmap, PremulColor, RenderContext, Resources};

fn main() {
    let mut ctx = RenderContext::new(500, 500);
    let mut resources = Resources::new();

    let gradient = BilinearGradient {
        rect: Rect::new(25.0, 25.0, 475.0, 475.0),
        top_left: PremulColor::from_alpha_color(DEEP_PINK),
        top_right: PremulColor::from_alpha_color(YELLOW),
        bottom_left: PremulColor::from_alpha_color(CYAN),
        bottom_right: PremulColor::from_alpha_color(BLUE),
    };

    // Registration is scoped to the renderer resources. A handle stays valid until it is
    // unregistered or the resources are dropped.
    let handle = resources.register_custom_paint(gradient);
    let paint = Paint::new_custom(handle);

    ctx.fill(FillDraw::new(Rect::new(25.0, 25.0, 475.0, 475.0), &paint));
    ctx.flush();

    save_pixmap(&ctx, &mut resources, "example_custom_shader");
}

/// A four-corner bilinear gradient with a pad extend mode.
struct BilinearGradient {
    rect: Rect,
    top_left: PremulColor,
    top_right: PremulColor,
    bottom_left: PremulColor,
    bottom_right: PremulColor,
}

impl BilinearGradient {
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
        reason = "the example uses a small rectangle whose coordinates fit comfortably in f32"
    )]
    fn color_at(&self, x: f32, y: f32) -> PremulColor {
        let u = ((x - self.rect.x0 as f32) / self.rect.width() as f32).clamp(0.0, 1.0);
        let v = ((y - self.rect.y0 as f32) / self.rect.height() as f32).clamp(0.0, 1.0);

        let top = Self::lerp(self.top_left, self.top_right, u);
        let bottom = Self::lerp(self.bottom_left, self.bottom_right, u);
        Self::lerp(top, bottom, v)
    }
}

impl CustomShader for BilinearGradient {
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

fn save_pixmap(ctx: &RenderContext, resources: &mut Resources, filename: &str) {
    let mut pixmap = Pixmap::new(ctx.width(), ctx.height());
    ctx.render(&mut pixmap, resources);
    let png = pixmap.into_png().unwrap();
    std::fs::write(format!("{filename}.png"), png).unwrap();
}
