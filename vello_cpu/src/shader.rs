// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! User-provided per-pixel shaders for custom paints.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use vello_common::paint::{CustomPaint, PremulColor};

/// A user-provided shader that is evaluated for each covered pixel of a custom paint.
///
/// A shader is registered with [`Resources::register_custom_paint`] to obtain a [`CustomPaint`]
/// handle, which can then be used anywhere a paint is accepted. The rasterizer calls
/// [`shade_span`](Self::shade_span) only for spans of pixels that survive transforms, clipping,
/// and tile bucketing. Implementations must not allocate per pixel and should be stateless or
/// internally synchronized: one shader instance may be evaluated concurrently from multiple
/// worker threads.
///
/// Coordinates are in **paint space**: the scene point at the center of a target pixel is mapped
/// through the inverse of the effective paint transform. Pixel centers are at
/// `(x + 0.5, y + 0.5)` in scene coordinates, matching gradient and image sampling.
///
/// Colors are premultiplied sRGB components in the range `0.0..=1.0`. Values outside that range
/// are clamped by the rasterizer. The alpha channel is the paint's own alpha; shape coverage is
/// applied by the rasterizer after shader evaluation, just like for gradients and images.
///
/// Shaders are shared by reference count. They are evaluated during rendering rather than while
/// a draw is recorded, so a shader must remain valid and consistent until rendering completes.
///
/// [`Resources::register_custom_paint`]: crate::Resources::register_custom_paint
pub trait CustomShader: Send + Sync {
    /// Evaluate the premultiplied sRGB color at a point in paint space.
    fn shade(&self, x: f32, y: f32) -> PremulColor;

    /// Evaluate `out.len()` consecutive pixels starting at `(x, y)` and advancing by `(dx, dy)`
    /// in paint space for each output element.
    ///
    /// The default implementation calls [`shade`](Self::shade) for each pixel. Override this to
    /// amortize setup work or vectorize across a span; the output slice is provided by the
    /// rasterizer and is reused across spans.
    fn shade_span(&self, x: f32, y: f32, dx: f32, dy: f32, out: &mut [PremulColor]) {
        let mut px = x;
        let mut py = y;
        for slot in out {
            *slot = self.shade(px, py);
            px += dx;
            py += dy;
        }
    }

    /// Whether the shader can produce non-opaque pixels.
    ///
    /// Returning `false` allows the rasterizer to use its opaque-fill fast paths. The default is
    /// conservative and enables compositing so translucent shaders render correctly.
    fn may_have_transparency(&self) -> bool {
        true
    }
}

/// Persistent table of custom shaders registered with a renderer.
#[derive(Default)]
pub(crate) struct CustomPaintRegistry {
    entries: Vec<Option<Arc<dyn CustomShader>>>,
}

impl CustomPaintRegistry {
    pub(crate) fn register(&mut self, shader: Arc<dyn CustomShader>) -> CustomPaint {
        let may_have_transparency = shader.may_have_transparency();
        let id = u32::try_from(self.entries.len()).expect("exceeded the maximum number of shaders");
        self.entries.push(Some(shader));
        CustomPaint::new(id).with_may_have_transparency(may_have_transparency)
    }

    pub(crate) fn unregister(&mut self, paint: CustomPaint) -> bool {
        let Some(entry) = self.entries.get_mut(paint.id() as usize) else {
            return false;
        };
        entry.take().is_some()
    }

    pub(crate) fn entries(&self) -> &[Option<Arc<dyn CustomShader>>] {
        &self.entries
    }
}

impl fmt::Debug for CustomPaintRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomPaintRegistry")
            .field("len", &self.entries.len())
            .finish_non_exhaustive()
    }
}
