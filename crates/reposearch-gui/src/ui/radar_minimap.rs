//! Bottom-left radar minimap for the tree canvas (SPEC D-14, STORIES S-16,
//! FT-48).
//!
//! The radar shows a miniature of the complete branching-tree layout colored
//! by hit count, plus a viewport rectangle that corresponds exactly (1:1) to
//! the main camera's world-space viewport. Dragging inside the visible frame
//! grabs the camera center and pans the main canvas with the pointer; pressing
//! elsewhere re-centers the camera there.
//!
//! `100%`, `Fit`, and `Reset` buttons are rendered inside the widget and call
//! the same [`Camera`] actions as the canvas toolbar (S-10 camera math).

use egui::{Align2, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use reposearch_gui_core::{
    branch_tree::{BranchNodeKind, BranchTreeLayout},
    camera::{Camera, Rect as WorldRect, Vec2 as WorldVec2},
};

use crate::theme::Palette;

/// Preferred radar width in points.
pub const RADAR_WIDTH: f32 = 212.0;
/// Preferred radar height in points.
pub const RADAR_HEIGHT: f32 = 154.0;
/// Gap between the radar and the canvas edge.
pub const RADAR_MARGIN: f32 = 12.0;
/// Height reserved for the radar's title row.
pub const RADAR_TITLE_HEIGHT: f32 = 17.0;
/// Height reserved for the button row.
pub const RADAR_BUTTON_HEIGHT: f32 = 23.0;
/// Gap between the map area and the button row.
pub const RADAR_BUTTON_GAP: f32 = 5.0;
/// Inner padding.
pub const RADAR_PADDING: f32 = 6.0;
/// Bound on miniature edge primitives.
pub const MAX_RADAR_EDGES: usize = 600;
/// Bound on miniature node primitives.
pub const MAX_RADAR_NODES: usize = 900;

/// Pure mapping between world space and the radar's inner map rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadarGeometry {
    /// Full widget rectangle.
    pub outer: Rect,
    /// Miniature map rectangle (excludes title/buttons).
    pub inner: Rect,
    /// World-space bounds represented by [`Self::inner`].
    pub world: WorldRect,
}

impl RadarGeometry {
    /// Builds geometry for a widget rectangle and a non-degenerate world.
    pub fn new(outer: Rect, world: WorldRect) -> Option<Self> {
        if !outer.width().is_finite()
            || !outer.height().is_finite()
            || !world.is_finite()
            || world.width() <= 0.0
            || world.height() <= 0.0
        {
            return None;
        }
        let inner = Rect::from_min_max(
            Pos2::new(
                outer.min.x + RADAR_PADDING,
                outer.min.y + RADAR_TITLE_HEIGHT,
            ),
            Pos2::new(
                outer.max.x - RADAR_PADDING,
                outer.max.y - RADAR_BUTTON_HEIGHT - RADAR_BUTTON_GAP,
            ),
        );
        if inner.width() <= 0.0 || inner.height() <= 0.0 {
            return None;
        }
        Some(Self {
            outer,
            inner,
            world,
        })
    }

    /// Maps a world point to a radar point.
    pub fn world_to_radar(&self, point: WorldVec2) -> Pos2 {
        let tx = (point.x - self.world.min.x) / self.world.width();
        let ty = (point.y - self.world.min.y) / self.world.height();
        Pos2::new(
            self.inner.min.x + (tx * f64::from(self.inner.width())) as f32,
            self.inner.min.y + (ty * f64::from(self.inner.height())) as f32,
        )
    }

    /// Maps a radar point to world space (unclamped).
    pub fn radar_to_world(&self, point: Pos2) -> WorldVec2 {
        let tx = (point.x - self.inner.min.x) / self.inner.width().max(1.0);
        let ty = (point.y - self.inner.min.y) / self.inner.height().max(1.0);
        WorldVec2::new(
            self.world.min.x + f64::from(tx) * self.world.width(),
            self.world.min.y + f64::from(ty) * self.world.height(),
        )
    }

    /// Maps a world rectangle to the radar, clamped to [`Self::inner`].
    pub fn world_rect_to_radar(&self, rect: WorldRect) -> Rect {
        let min = self.world_to_radar(rect.min);
        let max = self.world_to_radar(rect.max);
        Rect::from_min_max(
            Pos2::new(min.x.max(self.inner.min.x), min.y.max(self.inner.min.y)),
            Pos2::new(max.x.min(self.inner.max.x), max.y.min(self.inner.max.y)),
        )
    }

    /// The 1:1 viewport frame for a camera.
    pub fn viewport_rect(&self, camera: &Camera) -> Rect {
        self.world_rect_to_radar(camera.world_bounds())
    }

    /// Button rectangles in deterministic order: `100%`, `Fit`, `Reset`.
    pub fn button_rects(&self) -> [Rect; 3] {
        let top = self.outer.max.y - RADAR_BUTTON_HEIGHT - 2.0;
        let left = self.outer.min.x + RADAR_PADDING;
        let available = self.outer.width() - RADAR_PADDING * 2.0;
        let gap = 4.0;
        let width = ((available - gap * 2.0) / 3.0).max(1.0);
        std::array::from_fn(|index| {
            Rect::from_min_size(
                Pos2::new(left + index as f32 * (width + gap), top),
                Vec2::new(width, RADAR_BUTTON_HEIGHT),
            )
        })
    }
}

/// Result of one radar frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RadarResponse {
    /// The pointer dragged the viewport frame (or clicked the map).
    pub panned: bool,
    /// The `Fit` button was pressed.
    pub fit: bool,
    /// The `100%` button was pressed.
    pub hundred_percent: bool,
    /// The `Reset` button was pressed.
    pub reset: bool,
    /// Current mapped viewport frame, when a layout exists.
    pub viewport_rect: Option<Rect>,
    /// Radar geometry, when a layout exists.
    pub geometry: Option<RadarGeometry>,
}

/// Stateful radar widget.
#[derive(Debug, Default)]
pub struct RadarMinimap {
    drag_offset: Option<WorldVec2>,
    last_response: RadarResponse,
}

impl RadarMinimap {
    /// Creates an idle radar.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a drag press at `pointer`.
    pub fn begin_drag(&mut self, camera: &mut Camera, geometry: &RadarGeometry, pointer: Pos2) {
        let viewport = geometry.viewport_rect(camera);
        let pointer = clamp_point(pointer, geometry.inner);
        if viewport.contains(pointer) {
            self.drag_offset = Some(camera.center() - geometry.radar_to_world(pointer));
        } else {
            // Dragging from the background moves the frame center directly.
            self.drag_offset = Some(WorldVec2::ZERO);
            camera.set_center(geometry.radar_to_world(pointer));
        }
    }

    /// Applies a drag to `pointer`.
    pub fn drag_to(&mut self, camera: &mut Camera, geometry: &RadarGeometry, pointer: Pos2) {
        let pointer = clamp_point(pointer, geometry.inner);
        let offset = self.drag_offset.unwrap_or(WorldVec2::ZERO);
        camera.set_center(geometry.radar_to_world(pointer) + offset);
    }

    /// Ends a drag gesture.
    pub fn end_drag(&mut self) {
        self.drag_offset = None;
    }

    /// Paints the radar and applies any button/camera actions.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        palette: &Palette,
        canvas_rect: Rect,
        layout: Option<&BranchTreeLayout>,
        camera: &mut Camera,
    ) -> RadarResponse {
        let mut response = RadarResponse::default();
        let Some(layout) = layout else {
            return response;
        };
        let Some(geometry) = self.geometry(canvas_rect, layout.bounds) else {
            return response;
        };
        response.geometry = Some(geometry);

        let area = egui::Area::new(egui::Id::unique("reposearch_tree_radar"))
            .order(egui::Order::Middle)
            .fixed_pos(geometry.outer.min)
            .constrain(false)
            .interactable(true);

        area.show(ctx, |ui| {
            ui.set_min_size(geometry.outer.size());
            let outer = Rect::from_min_size(ui.min_rect().min, geometry.outer.size());
            let painter = ui.painter().with_clip_rect(outer);
            let _ = ui.allocate_rect(outer, Sense::hover());

            painter.rect_filled(outer, 9.0, palette.elevated);
            painter.rect_stroke(
                outer,
                9.0,
                Stroke::new(1.0, palette.hairline),
                StrokeKind::Inside,
            );

            // Title row.
            painter.text(
                Pos2::new(outer.min.x + RADAR_PADDING, outer.min.y + 4.0),
                Align2::LEFT_TOP,
                "Radar",
                FontId::monospace(9.5),
                palette.muted,
            );
            painter.text(
                Pos2::new(outer.max.x - RADAR_PADDING, outer.min.y + 4.0),
                Align2::RIGHT_TOP,
                format!("{} hits", layout.root().hit_count),
                FontId::monospace(9.5),
                palette.amber,
            );

            // Miniature map background.
            painter.rect_filled(geometry.inner, 4.0, palette.canvas);
            painter.rect_stroke(
                geometry.inner,
                4.0,
                Stroke::new(1.0, palette.hairline.gamma_multiply(0.8)),
                StrokeKind::Inside,
            );

            // Miniature edges and nodes, bounded by hard primitive caps.
            for (drawn, edge) in layout.edges.iter().enumerate() {
                if drawn >= MAX_RADAR_EDGES {
                    break;
                }
                let start = geometry.world_to_radar(edge.start);
                let end = geometry.world_to_radar(edge.end);
                painter.line_segment(
                    [start, end],
                    Stroke::new(0.5, palette.hairline.gamma_multiply(0.55)),
                );
            }
            for (drawn, node) in layout.nodes.iter().enumerate() {
                if drawn >= MAX_RADAR_NODES {
                    break;
                }
                let rect = geometry.world_rect_to_radar(node.rect);
                if rect.width() <= 0.0 && rect.height() <= 0.0 {
                    continue;
                }
                let rect = Rect::from_min_size(
                    rect.min,
                    Vec2::new(rect.width().max(1.0), rect.height().max(1.0)),
                );
                let color = if node.hit_count > 0 {
                    palette.amber.gamma_multiply(0.9)
                } else if matches!(node.kind, BranchNodeKind::More { .. }) || node.pill > 0 {
                    palette.faint.gamma_multiply(0.7)
                } else {
                    palette.faint.gamma_multiply(0.38)
                };
                painter.rect_filled(rect, 0.5, color);
            }

            // 1:1 viewport frame.
            let viewport = geometry.viewport_rect(camera);
            response.viewport_rect = Some(viewport);
            if viewport.width() > 0.5 && viewport.height() > 0.5 {
                painter.rect_filled(viewport, 2.0, palette.cyan.gamma_multiply(0.12));
                painter.rect_stroke(
                    viewport,
                    2.0,
                    Stroke::new(1.5, palette.cyan),
                    StrokeKind::Inside,
                );
            }

            // Map interaction: dragging the frame pans the camera 1:1.
            let map_response = ui.interact(
                geometry.inner,
                ui.scope_id().with("radar_map"),
                Sense::click_and_drag(),
            );
            if map_response.drag_started() {
                if let Some(pointer) = map_response.interact_pointer_pos() {
                    self.begin_drag(camera, &geometry, pointer);
                }
            }
            if map_response.dragged() {
                if let Some(pointer) = map_response.interact_pointer_pos() {
                    self.drag_to(camera, &geometry, pointer);
                    response.panned = true;
                }
            }
            if map_response.drag_stopped() {
                self.end_drag();
            }
            if map_response.clicked() {
                if let Some(pointer) = map_response.interact_pointer_pos() {
                    let pointer = clamp_point(pointer, geometry.inner);
                    camera.set_center(geometry.radar_to_world(pointer));
                    response.panned = true;
                }
            }

            // Button row: 100% / Fit / Reset.
            let buttons = geometry.button_rects();
            let labels = ["100%", "Fit", "Reset"];
            for (index, (rect, label)) in buttons.iter().zip(labels).enumerate() {
                let button = egui::Button::new(
                    egui::RichText::new(label)
                        .size(9.5)
                        .monospace()
                        .color(palette.text),
                )
                .fill(palette.elevated_active)
                .stroke(Stroke::new(1.0, palette.hairline))
                .small();
                let clicked = ui.put(*rect, button).clicked();
                if !clicked {
                    continue;
                }
                match index {
                    0 => {
                        camera.zoom_100_percent();
                        response.hundred_percent = true;
                    }
                    1 => {
                        camera.fit_bounds(layout.bounds, 0.03);
                        response.fit = true;
                    }
                    _ => {
                        camera.reset();
                        response.reset = true;
                    }
                }
            }
        });

        self.last_response = response;
        response
    }

    fn geometry(&self, canvas_rect: Rect, world: WorldRect) -> Option<RadarGeometry> {
        RadarGeometry::new(widget_rect(canvas_rect), world)
    }
}

/// Preferred bottom-left widget rectangle inside a canvas.
pub fn widget_rect(canvas_rect: Rect) -> Rect {
    let width = RADAR_WIDTH.min((canvas_rect.width() - RADAR_MARGIN * 2.0).max(120.0));
    let height = RADAR_HEIGHT.min((canvas_rect.height() - RADAR_MARGIN * 2.0).max(100.0));
    Rect::from_min_size(
        Pos2::new(
            canvas_rect.min.x + RADAR_MARGIN,
            canvas_rect.max.y - RADAR_MARGIN - height,
        ),
        Vec2::new(width, height),
    )
}

fn clamp_point(point: Pos2, rect: Rect) -> Pos2 {
    Pos2::new(
        point.x.clamp(rect.min.x, rect.max.x),
        point.y.clamp(rect.min.y, rect.max.y),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas() -> Rect {
        Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))
    }

    fn world() -> WorldRect {
        WorldRect::new(WorldVec2::new(-100.0, -50.0), WorldVec2::new(900.0, 450.0))
    }

    fn camera() -> Camera {
        let mut camera = Camera::new(WorldRect::new(
            WorldVec2::ZERO,
            WorldVec2::new(1280.0, 800.0),
        ));
        camera.set_center(WorldVec2::new(400.0, 200.0));
        // A small world-space viewport keeps the mapped frame strictly inside
        // the miniature map (no edge clamping distorts the 1:1 ratio).
        camera.set_zoom(2.0);
        camera
    }

    #[test]
    fn viewport_frame_tracks_the_main_camera_one_to_one() {
        let geometry = RadarGeometry::new(
            Rect::from_min_size(Pos2::new(12.0, 620.0), Vec2::new(212.0, 154.0)),
            world(),
        )
        .expect("geometry");
        let camera = camera();

        let frame = geometry.viewport_rect(&camera);
        let mapped_center = geometry.radar_to_world(frame.center());
        assert!((mapped_center.x - camera.center().x).abs() <= 1e-3);
        assert!((mapped_center.y - camera.center().y).abs() <= 1e-3);

        let world_bounds = camera.world_bounds();
        let expected_x_ratio = world_bounds.width() / world().width();
        let actual_x_ratio = f64::from(frame.width()) / f64::from(geometry.inner.width());
        assert!((expected_x_ratio - actual_x_ratio).abs() <= 1e-3);

        let expected_y_ratio = world_bounds.height() / world().height();
        let actual_y_ratio = f64::from(frame.height()) / f64::from(geometry.inner.height());
        assert!((expected_y_ratio - actual_y_ratio).abs() <= 1e-3);
    }

    #[test]
    fn dragging_inside_the_frame_pans_the_camera_with_the_pointer() {
        let geometry = RadarGeometry::new(
            Rect::from_min_size(Pos2::new(12.0, 620.0), Vec2::new(212.0, 154.0)),
            world(),
        )
        .expect("geometry");
        let mut camera = camera();
        let mut radar = RadarMinimap::new();

        let frame = geometry.viewport_rect(&camera);
        let press = frame.center();
        radar.begin_drag(&mut camera, &geometry, press);

        let drag = Pos2::new(press.x + 18.0, press.y + 9.0);
        radar.drag_to(&mut camera, &geometry, drag);

        let expected = geometry.radar_to_world(drag);
        assert!((camera.center().x - expected.x).abs() <= 1e-3);
        assert!((camera.center().y - expected.y).abs() <= 1e-3);
        assert!(camera.is_finite());
    }

    #[test]
    fn dragging_from_the_background_recenters_the_camera() {
        let geometry = RadarGeometry::new(
            Rect::from_min_size(Pos2::new(12.0, 620.0), Vec2::new(212.0, 154.0)),
            world(),
        )
        .expect("geometry");
        let mut camera = camera();
        let mut radar = RadarMinimap::new();

        let pointer = Pos2::new(geometry.inner.min.x + 10.0, geometry.inner.min.y + 10.0);
        radar.begin_drag(&mut camera, &geometry, pointer);
        let expected = geometry.radar_to_world(pointer);
        assert!((camera.center().x - expected.x).abs() <= 1e-3);
        assert!((camera.center().y - expected.y).abs() <= 1e-3);

        radar.drag_to(
            &mut camera,
            &geometry,
            Pos2::new(pointer.x + 30.0, pointer.y + 12.0),
        );
        assert!(
            (camera.center().x
                - (expected.x + 30.0 / geometry.inner.width() as f64 * world().width()))
            .abs()
                <= 1e-3
        );
    }

    #[test]
    fn button_rects_are_inside_the_widget_and_distinct() {
        let geometry = RadarGeometry::new(
            Rect::from_min_size(Pos2::new(12.0, 620.0), Vec2::new(212.0, 154.0)),
            world(),
        )
        .expect("geometry");
        let buttons = geometry.button_rects();
        for rect in buttons {
            assert!(geometry.outer.contains_rect(rect));
        }
        assert!(buttons[0].max.x <= buttons[1].min.x);
        assert!(buttons[1].max.x <= buttons[2].min.x);
    }

    #[test]
    fn degenerate_world_or_widget_has_no_geometry() {
        assert!(RadarGeometry::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(100.0, 100.0)),
            WorldRect::ZERO
        )
        .is_none());
        assert!(RadarGeometry::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(0.0, 100.0)),
            world()
        )
        .is_none());
    }

    #[test]
    fn radar_paints_in_a_headless_context() {
        let ctx = egui::Context::default();
        let mut camera = camera();
        let mut radar = RadarMinimap::new();
        for _ in 0..2 {
            ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(canvas()),
                    ..Default::default()
                },
                |ui| {
                    let response = radar.show(
                        ui.ctx(),
                        &crate::theme::OBSIDIAN,
                        canvas(),
                        None,
                        &mut camera,
                    );
                    assert!(!response.panned);
                },
            )
            .drop_without_applying_deltas();
        }
        assert!(camera.is_finite());
    }
}
