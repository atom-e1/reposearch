//! Camera transforms, cursor-anchored zoom, and world-space frustum culling
//! (SPEC D-14, STORIES S-10, functional tests FT-20 and FT-21).
//!
//! The camera is deliberately GUI-framework free. World space is the
//! coordinate space of [`crate::branch_tree::BranchTreeLayout`] and
//! [`crate::treemap::TreemapLayout`]; screen space is the viewport rectangle
//! supplied by the shell in pixels. The transform is a uniform scale plus
//! translation:
//!
//! ```text
//! screen = viewport.center + (world - camera.center) * zoom
//! ```
//!
//! All camera math is `f64`. This keeps
//! [`Camera::screen_to_world`]`(`[`Camera::world_to_screen`]`(p))` stable to
//! well below the FT-20 `1e-4` tolerance even when a 10,000-file tree is
//! fitted into a small viewport (zoomed far out) or a single symbol is zoomed
//! in to the maximum zoom.
//!
//! # Clamping and LOD
//!
//! [`Camera::zoom`] is always finite and clamped to
//! `[`[`MIN_ZOOM`]`, `[`MAX_ZOOM`]`]`. A non-finite pan delta or zoom factor is
//! ignored, and an overflowing/underflowing zoom factor saturates at the
//! corresponding end of the range instead of producing `NaN` or infinity.
//!
//! Labels are elided when `zoom < `[`TEXT_LOD_MIN_ZOOM`] (SPEC D-14). Layout
//! consumers should call [`Camera::labels_visible`] before laying out text.

use std::ops::{Add, Div, Mul, Sub};

/// Smallest permitted zoom (world units per screen pixel inverted).
pub const MIN_ZOOM: f64 = 1.0e-4;
/// Largest permitted zoom.
pub const MAX_ZOOM: f64 = 1.0e4;
/// Zoom used by the `100%` camera action and by [`Camera::reset`].
pub const DEFAULT_ZOOM: f64 = 1.0;
/// Text labels are not laid out or painted below this zoom (SPEC D-14).
pub const TEXT_LOD_MIN_ZOOM: f64 = 0.35;

/// A two-dimensional point or vector in either world or screen space.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec2 {
    /// Horizontal component.
    pub x: f64,
    /// Vertical component.
    pub y: f64,
}

impl Vec2 {
    /// The origin / zero vector.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    /// Creates a vector from components.
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// Creates a vector with both components set to `value`.
    pub const fn splat(value: f64) -> Self {
        Self { x: value, y: value }
    }

    /// Returns `true` when both components are finite.
    pub fn is_finite(&self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    /// Euclidean length.
    pub fn length(&self) -> f64 {
        self.x.hypot(self.y)
    }

    /// Euclidean distance between two points.
    pub fn distance(&self, other: Self) -> f64 {
        (*self - other).length()
    }

    /// Linear interpolation from `self` to `other` at `t`.
    pub fn lerp(&self, other: Self, t: f64) -> Self {
        Self::new(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t,
        )
    }
}

impl Add for Vec2 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl Sub for Vec2 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl Mul<f64> for Vec2 {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self::Output {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl Div<f64> for Vec2 {
    type Output = Self;

    fn div(self, rhs: f64) -> Self::Output {
        Self::new(self.x / rhs, self.y / rhs)
    }
}

/// An axis-aligned rectangle.
///
/// Constructors normalize the corners so `min <= max` componentwise. The
/// public fields remain available for cheap destructuring by renderers.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Rect {
    /// Top-left / minimum corner.
    pub min: Vec2,
    /// Bottom-right / maximum corner.
    pub max: Vec2,
}

impl Rect {
    /// The degenerate rectangle at the origin.
    pub const ZERO: Self = Self {
        min: Vec2::ZERO,
        max: Vec2::ZERO,
    };

    /// Creates a normalized rectangle from two corners.
    pub fn new(min: Vec2, max: Vec2) -> Self {
        Self {
            min: Vec2::new(min.x.min(max.x), min.y.min(max.y)),
            max: Vec2::new(min.x.max(max.x), min.y.max(max.y)),
        }
    }

    /// Creates a rectangle from a minimum corner and a size.
    pub fn from_min_size(min: Vec2, size: Vec2) -> Self {
        Self::new(min, min + Vec2::new(size.x.max(0.0), size.y.max(0.0)))
    }

    /// Creates a rectangle from a center and a size.
    pub fn from_center_size(center: Vec2, size: Vec2) -> Self {
        let half = Vec2::new(size.x.max(0.0), size.y.max(0.0)) * 0.5;
        Self::new(center - half, center + half)
    }

    /// Width (never negative for rectangles built through constructors).
    pub fn width(&self) -> f64 {
        self.max.x - self.min.x
    }

    /// Height (never negative for rectangles built through constructors).
    pub fn height(&self) -> f64 {
        self.max.y - self.min.y
    }

    /// Size vector.
    pub fn size(&self) -> Vec2 {
        Vec2::new(self.width(), self.height())
    }

    /// Center point.
    pub fn center(&self) -> Vec2 {
        Vec2::new(
            (self.min.x + self.max.x) * 0.5,
            (self.min.y + self.max.y) * 0.5,
        )
    }

    /// Area in squared units.
    pub fn area(&self) -> f64 {
        self.width().max(0.0) * self.height().max(0.0)
    }

    /// Returns `true` when every corner component is finite.
    pub fn is_finite(&self) -> bool {
        self.min.is_finite() && self.max.is_finite()
    }

    /// Inclusive point containment (`min <= p <= max`).
    pub fn contains(&self, point: Vec2) -> bool {
        point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
    }

    /// Half-open point containment (`min <= p < max`).
    ///
    /// This is the tie-breaker used by treemap and branch-tree hit-testing:
    /// exactly one of two tiles sharing an edge owns a point on that edge.
    pub fn contains_half_open(&self, point: Vec2) -> bool {
        point.x >= self.min.x
            && point.x < self.max.x
            && point.y >= self.min.y
            && point.y < self.max.y
    }

    /// Inclusive rectangle intersection: touching edges count as intersecting.
    pub fn intersects(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && other.min.x <= self.max.x
            && self.min.y <= other.max.y
            && other.min.y <= self.max.y
    }

    /// Intersection rectangle, if the rectangles overlap or touch.
    pub fn intersection(&self, other: &Self) -> Option<Self> {
        if !self.intersects(other) {
            return None;
        }
        Some(Self::new(
            Vec2::new(self.min.x.max(other.min.x), self.min.y.max(other.min.y)),
            Vec2::new(self.max.x.min(other.max.x), self.max.y.min(other.max.y)),
        ))
    }

    /// Smallest rectangle containing both inputs.
    pub fn union(&self, other: &Self) -> Self {
        Self::new(
            Vec2::new(self.min.x.min(other.min.x), self.min.y.min(other.min.y)),
            Vec2::new(self.max.x.max(other.max.x), self.max.y.max(other.max.y)),
        )
    }

    /// Expands the rectangle by `amount` on every side.
    pub fn expand(&self, amount: f64) -> Self {
        if !amount.is_finite() {
            return *self;
        }
        Self::new(
            Vec2::new(self.min.x - amount, self.min.y - amount),
            Vec2::new(self.max.x + amount, self.max.y + amount),
        )
    }

    /// Returns the rectangle translated by `delta`.
    pub fn translate(&self, delta: Vec2) -> Self {
        Self::new(self.min + delta, self.max + delta)
    }
}

/// A viewport-intersection query in world space.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Frustum {
    /// World-space bounds of the viewport.
    pub bounds: Rect,
}

impl Frustum {
    /// Creates a frustum from world-space bounds.
    pub const fn new(bounds: Rect) -> Self {
        Self { bounds }
    }

    /// Returns `true` when `rect` intersects the viewport bounds.
    pub fn intersects_rect(&self, rect: &Rect) -> bool {
        self.bounds.intersects(rect)
    }

    /// Returns `true` when `point` lies inside the viewport bounds.
    pub fn contains_point(&self, point: Vec2) -> bool {
        self.bounds.contains(point)
    }

    /// Returns the indices of all rectangles intersecting the frustum.
    pub fn cull_rects(&self, rects: &[Rect]) -> Vec<usize> {
        rects
            .iter()
            .enumerate()
            .filter_map(|(index, rect)| self.intersects_rect(rect).then_some(index))
            .collect()
    }
}

/// Pan/zoom camera shared by the treemap and branching-tree canvas.
#[derive(Debug, Clone, PartialEq)]
pub struct Camera {
    viewport: Rect,
    center: Vec2,
    zoom: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Self::from_size(1.0, 1.0)
    }
}

impl Camera {
    /// Creates a camera for `viewport`, centered on the world origin at 100%.
    pub fn new(viewport: Rect) -> Self {
        let viewport = if viewport.is_finite() {
            Rect::new(viewport.min, viewport.max)
        } else {
            Rect::ZERO
        };
        Self {
            viewport,
            center: Vec2::ZERO,
            zoom: DEFAULT_ZOOM,
        }
    }

    /// Creates a camera for a viewport anchored at the screen origin.
    pub fn from_size(width: f64, height: f64) -> Self {
        let width = if width.is_finite() {
            width.max(0.0)
        } else {
            0.0
        };
        let height = if height.is_finite() {
            height.max(0.0)
        } else {
            0.0
        };
        Self::new(Rect::from_min_size(Vec2::ZERO, Vec2::new(width, height)))
    }

    /// Screen-space viewport rectangle.
    pub fn viewport(&self) -> Rect {
        self.viewport
    }

    /// Replaces the viewport rectangle (for example on window resize/HiDPI
    /// change). The world-space camera center and zoom are preserved.
    pub fn set_viewport(&mut self, viewport: Rect) {
        if viewport.is_finite() {
            self.viewport = Rect::new(viewport.min, viewport.max);
        }
    }

    /// World-space point displayed at the viewport center.
    pub fn center(&self) -> Vec2 {
        self.center
    }

    /// Moves the camera center to `center` when the value is finite.
    pub fn set_center(&mut self, center: Vec2) {
        if center.is_finite() {
            self.center = center;
        }
    }

    /// Current zoom (pixels per world unit). Always finite and clamped.
    pub fn zoom(&self) -> f64 {
        self.zoom
    }

    /// Sets zoom directly, clamped to `[MIN_ZOOM, MAX_ZOOM]`.
    ///
    /// Non-finite values are ignored.
    pub fn set_zoom(&mut self, zoom: f64) {
        if !zoom.is_finite() {
            return;
        }
        self.zoom = zoom.clamp(MIN_ZOOM, MAX_ZOOM);
    }

    /// `100%` action: one pixel per world unit, keeping the camera center.
    pub fn zoom_100_percent(&mut self) {
        self.set_zoom(DEFAULT_ZOOM);
    }

    /// `Reset` action: back to the world origin at 100%.
    pub fn reset(&mut self) {
        self.center = Vec2::ZERO;
        self.zoom = DEFAULT_ZOOM;
    }

    /// Transforms a world point into screen space.
    pub fn world_to_screen(&self, world: Vec2) -> Vec2 {
        self.viewport.center() + (world - self.center) * self.zoom
    }

    /// Transforms a screen point into world space.
    pub fn screen_to_world(&self, screen: Vec2) -> Vec2 {
        self.center + (screen - self.viewport.center()) / self.zoom
    }

    /// Transforms a world rectangle into a screen rectangle.
    pub fn world_to_screen_rect(&self, rect: Rect) -> Rect {
        Rect::new(
            self.world_to_screen(rect.min),
            self.world_to_screen(rect.max),
        )
    }

    /// Transforms a screen rectangle into a world rectangle.
    pub fn screen_to_world_rect(&self, rect: Rect) -> Rect {
        Rect::new(
            self.screen_to_world(rect.min),
            self.screen_to_world(rect.max),
        )
    }

    /// Pans by a screen-space delta (for example an `egui` drag delta).
    pub fn pan_by_screen(&mut self, delta: Vec2) {
        if !delta.is_finite() {
            return;
        }
        let new_center = self.center - delta / self.zoom;
        if new_center.is_finite() {
            self.center = new_center;
        }
    }

    /// Pans by a world-space delta.
    pub fn pan_by_world(&mut self, delta: Vec2) {
        if !delta.is_finite() {
            return;
        }
        let new_center = self.center + delta;
        if new_center.is_finite() {
            self.center = new_center;
        }
    }

    /// Cursor-anchored zoom.
    ///
    /// The world point currently under `cursor` remains under `cursor` after
    /// the zoom is applied. `factor > 1` zooms in, `factor < 1` zooms out.
    /// Non-finite cursor/factor values are ignored; an extreme (infinite)
    /// factor saturates at [`MAX_ZOOM`], and a zero factor saturates at
    /// [`MIN_ZOOM`], so the camera always stays finite.
    pub fn zoom_at_screen(&mut self, cursor: Vec2, factor: f64) {
        if !cursor.is_finite() || factor.is_nan() || factor < 0.0 {
            return;
        }

        let anchor = self.screen_to_world(cursor);
        let target = if factor == 0.0 {
            MIN_ZOOM
        } else if factor.is_infinite() {
            MAX_ZOOM
        } else {
            self.zoom * factor
        };
        let new_zoom = if target.is_nan() {
            self.zoom
        } else {
            target.clamp(MIN_ZOOM, MAX_ZOOM)
        };
        if !new_zoom.is_finite() || new_zoom <= 0.0 {
            return;
        }

        let new_center = anchor - (cursor - self.viewport.center()) / new_zoom;
        if !new_center.is_finite() {
            return;
        }
        self.zoom = new_zoom;
        self.center = new_center;
    }

    /// Scroll/pinch zoom helper.
    ///
    /// `scroll_delta` is an `egui`-style scroll amount; the mapping is
    /// exponential so repeated small deltas compose smoothly. Extreme deltas
    /// saturate at the clamped zoom range and never produce a non-finite
    /// camera.
    pub fn zoom_by_scroll(&mut self, cursor: Vec2, scroll_delta: f64) {
        if !scroll_delta.is_finite() {
            return;
        }
        let factor = (scroll_delta * 0.0015).exp();
        self.zoom_at_screen(cursor, factor);
    }

    /// `Fit` action: fits `bounds` into the viewport with `padding_fraction`
    /// of the viewport left as margin on each side.
    ///
    /// Degenerate bounds (zero width/height), non-finite bounds, and an
    /// empty viewport are handled without producing a non-finite zoom.
    pub fn fit_bounds(&mut self, bounds: Rect, padding_fraction: f64) {
        if !bounds.is_finite() {
            return;
        }
        let viewport_width = self.viewport.width();
        let viewport_height = self.viewport.height();
        if viewport_width <= 0.0 || viewport_height <= 0.0 {
            return;
        }

        let padding = if padding_fraction.is_finite() {
            padding_fraction.clamp(0.0, 0.45)
        } else {
            0.0
        };
        let available_width = viewport_width * (1.0 - 2.0 * padding);
        let available_height = viewport_height * (1.0 - 2.0 * padding);
        let bounds_width = bounds.width();
        let bounds_height = bounds.height();

        let zoom = match (bounds_width > 0.0, bounds_height > 0.0) {
            (true, true) => (available_width / bounds_width).min(available_height / bounds_height),
            (true, false) => available_width / bounds_width,
            (false, true) => available_height / bounds_height,
            (false, false) => DEFAULT_ZOOM,
        };
        let zoom = if zoom.is_finite() {
            zoom.clamp(MIN_ZOOM, MAX_ZOOM)
        } else {
            DEFAULT_ZOOM
        };

        self.center = bounds.center();
        self.zoom = zoom;
    }

    /// Convenience [`Camera::fit_bounds`] with a 5% margin.
    pub fn fit(&mut self, bounds: Rect) {
        self.fit_bounds(bounds, 0.05);
    }

    /// World-space bounds currently visible in the viewport.
    pub fn world_bounds(&self) -> Rect {
        self.screen_to_world_rect(self.viewport)
    }

    /// Alias for [`Camera::world_bounds`].
    pub fn world_viewport(&self) -> Rect {
        self.world_bounds()
    }

    /// Returns the current viewport as a culling frustum.
    pub fn frustum(&self) -> Frustum {
        Frustum::new(self.world_bounds())
    }

    /// LOD text-elision threshold: labels are laid out only when
    /// `zoom >= `[`TEXT_LOD_MIN_ZOOM`].
    pub fn labels_visible(&self) -> bool {
        self.zoom.is_finite() && self.zoom >= TEXT_LOD_MIN_ZOOM
    }

    /// Alias for [`Camera::labels_visible`] describing the elision decision.
    pub fn text_lod_visible(&self) -> bool {
        self.labels_visible()
    }

    /// Returns `true` when the camera state is finite and usable.
    pub fn is_finite(&self) -> bool {
        self.viewport.is_finite()
            && self.center.is_finite()
            && self.zoom.is_finite()
            && self.zoom > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(left: f64, right: f64, tolerance: f64) {
        assert!(
            (left - right).abs() <= tolerance,
            "expected {left} ~= {right} within {tolerance}"
        );
    }

    fn assert_point_close(left: Vec2, right: Vec2, tolerance: f64) {
        assert!(
            left.distance(right) <= tolerance,
            "expected {left:?} ~= {right:?} within {tolerance}"
        );
    }

    fn test_camera(width: f64, height: f64) -> Camera {
        Camera::from_size(width, height)
    }

    #[test]
    fn ft20_screen_world_round_trip_is_stable_at_zoom_extremes() {
        for (zoom, center, points) in [
            (
                MIN_ZOOM,
                Vec2::new(250_000.0, 160_000.0),
                vec![
                    Vec2::new(0.0, 0.0),
                    Vec2::new(250_000.0, 160_000.0),
                    Vec2::new(-123_456.75, 987_654.25),
                    Vec2::new(12.5, -7.25),
                ],
            ),
            (
                DEFAULT_ZOOM,
                Vec2::ZERO,
                vec![Vec2::new(1.0, 2.0), Vec2::new(-1.0, -2.0)],
            ),
            (
                MAX_ZOOM,
                Vec2::new(-42.5, 17.25),
                vec![
                    Vec2::new(-42.5, 17.25),
                    Vec2::new(-42.500_01, 17.250_01),
                    Vec2::new(10.0, -10.0),
                ],
            ),
        ] {
            let mut camera = test_camera(1280.0, 800.0);
            camera.set_center(center);
            camera.set_zoom(zoom);
            for point in points {
                let screen = camera.world_to_screen(point);
                let round_trip = camera.screen_to_world(screen);
                assert_point_close(round_trip, point, 1e-4);
            }
        }
    }

    #[test]
    fn ft20_whole_tree_fit_round_trips_within_tolerance() {
        // A W1-like tree: 10,000 leaves with a 32 px pitch.
        let bounds = Rect::from_min_size(Vec2::new(24.0, 24.0), Vec2::new(120_000.0, 320_000.0));
        let mut camera = test_camera(1280.0, 800.0);
        camera.fit(bounds);
        assert!(camera.zoom() >= MIN_ZOOM && camera.zoom() <= MAX_ZOOM);
        assert!(
            !camera.labels_visible(),
            "a 10k-file fit is expected to be below the text LOD threshold"
        );

        for point in [
            bounds.min,
            bounds.max,
            bounds.center(),
            Vec2::new(bounds.min.x + 1.0, bounds.max.y - 1.0),
        ] {
            let round_trip = camera.screen_to_world(camera.world_to_screen(point));
            assert_point_close(round_trip, point, 1e-4);
        }

        // Fit must actually fit: every corner maps inside the viewport.
        for corner in [bounds.min, bounds.max, bounds.center()] {
            let screen = camera.world_to_screen(corner);
            assert!(
                camera.viewport().contains(screen),
                "fitted world point {corner:?} mapped outside viewport: {screen:?}"
            );
        }
    }

    #[test]
    fn ft20_cursor_anchored_zoom_keeps_the_world_point_under_the_cursor() {
        let mut camera = test_camera(1024.0, 768.0);
        camera.set_center(Vec2::new(500.0, -250.0));
        camera.set_zoom(0.75);

        let cursor = Vec2::new(700.0, 200.0);
        let before = camera.screen_to_world(cursor);
        camera.zoom_at_screen(cursor, 3.5);
        let after = camera.screen_to_world(cursor);
        assert_point_close(before, after, 1e-9);

        camera.zoom_at_screen(cursor, 0.1);
        let after_out = camera.screen_to_world(cursor);
        assert_point_close(before, after_out, 1e-9);
    }

    #[test]
    fn ft20_zoom_is_clamped_and_finite_under_extreme_input() {
        let mut camera = test_camera(800.0, 600.0);
        let cursor = Vec2::new(400.0, 300.0);

        for factor in [
            1.0e308,
            f64::INFINITY,
            f64::MAX,
            -1.0,
            f64::NAN,
            0.0,
            1.0e-308,
        ] {
            camera.zoom_at_screen(cursor, factor);
            assert!(camera.is_finite());
            assert!(camera.zoom() >= MIN_ZOOM);
            assert!(camera.zoom() <= MAX_ZOOM);
        }

        for scroll in [
            1.0e300,
            -1.0e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            camera.zoom_by_scroll(cursor, scroll);
            assert!(camera.is_finite());
        }

        camera.set_zoom(f64::NAN);
        assert!(camera.is_finite());
        camera.set_zoom(f64::INFINITY);
        assert!(camera.is_finite());
        camera.set_zoom(-10.0);
        assert_close(camera.zoom(), MIN_ZOOM, 0.0);
        camera.set_zoom(f64::MAX);
        assert_close(camera.zoom(), MAX_ZOOM, 0.0);
    }

    #[test]
    fn ft20_pan_ignores_non_finite_deltas() {
        let mut camera = test_camera(800.0, 600.0);
        camera.pan_by_screen(Vec2::new(10.0, -20.0));
        let after_pan = camera.center();
        camera.pan_by_screen(Vec2::new(f64::NAN, 0.0));
        camera.pan_by_screen(Vec2::new(f64::INFINITY, 0.0));
        assert_eq!(camera.center(), after_pan);
        assert!(camera.is_finite());
    }

    #[test]
    fn ft20_fit_100_percent_and_reset_actions() {
        let bounds = Rect::from_min_size(Vec2::new(-1000.0, -200.0), Vec2::new(4000.0, 800.0));
        let mut camera = test_camera(1000.0, 500.0);
        camera.fit_bounds(bounds, 0.0);
        assert_close(camera.zoom(), 0.25, 1e-12);
        assert_point_close(camera.center(), bounds.center(), 1e-12);

        camera.zoom_100_percent();
        assert_close(camera.zoom(), 1.0, 0.0);
        assert_point_close(camera.center(), bounds.center(), 1e-12);

        camera.reset();
        assert_close(camera.zoom(), 1.0, 0.0);
        assert_point_close(camera.center(), Vec2::ZERO, 0.0);
    }

    #[test]
    fn ft20_fit_handles_degenerate_bounds_and_viewports() {
        let mut camera = test_camera(0.0, 0.0);
        camera.fit(Rect::ZERO);
        assert!(camera.is_finite());

        let mut camera = test_camera(800.0, 600.0);
        camera.set_zoom(2.0);
        camera.fit(Rect::new(Vec2::new(100.0, 100.0), Vec2::new(100.0, 100.0)));
        assert!(camera.is_finite());
        assert!(camera.zoom() >= MIN_ZOOM);

        camera.fit(Rect::new(Vec2::new(f64::NAN, 0.0), Vec2::new(10.0, 10.0)));
        assert!(camera.is_finite());
    }

    #[test]
    fn ft20_lod_threshold_elides_text_below_035_zoom() {
        let mut camera = test_camera(800.0, 600.0);
        camera.set_zoom(0.349_999);
        assert!(!camera.labels_visible());
        assert!(!camera.text_lod_visible());
        camera.set_zoom(TEXT_LOD_MIN_ZOOM);
        assert!(camera.labels_visible());
        camera.set_zoom(1.0);
        assert!(camera.labels_visible());
    }

    #[test]
    fn ft21_frustum_culls_exactly_the_intersecting_rectangles() {
        let viewport = Rect::from_min_size(Vec2::ZERO, Vec2::new(400.0, 300.0));
        let mut camera = Camera::new(viewport);
        camera.set_center(Vec2::new(100.0, 100.0));
        camera.set_zoom(1.0);
        let frustum = camera.frustum();

        let rects = vec![
            Rect::from_min_size(Vec2::new(-50.0, -50.0), Vec2::new(100.0, 100.0)),
            Rect::from_min_size(Vec2::new(250.0, 200.0), Vec2::new(100.0, 100.0)),
            Rect::from_min_size(Vec2::new(1000.0, 1000.0), Vec2::new(10.0, 10.0)),
            Rect::from_min_size(Vec2::new(-1000.0, 0.0), Vec2::new(10.0, 10.0)),
        ];
        let expected: Vec<usize> = rects
            .iter()
            .enumerate()
            .filter(|(_, rect)| {
                let bounds = frustum.bounds;
                !(rect.max.x < bounds.min.x
                    || rect.min.x > bounds.max.x
                    || rect.max.y < bounds.min.y
                    || rect.min.y > bounds.max.y)
            })
            .map(|(index, _)| index)
            .collect();
        assert_eq!(frustum.cull_rects(&rects), expected);
        assert_eq!(expected, vec![0, 1]);
    }

    #[test]
    fn ft22_rect_contains_half_open_resolves_shared_edges() {
        let left = Rect::from_min_size(Vec2::ZERO, Vec2::new(100.0, 100.0));
        let right = Rect::from_min_size(Vec2::new(100.0, 0.0), Vec2::new(100.0, 100.0));
        let shared = Vec2::new(100.0, 50.0);
        assert!(!left.contains_half_open(shared));
        assert!(right.contains_half_open(shared));
        assert!(left.contains(shared) && right.contains(shared));
    }
}
