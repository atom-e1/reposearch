//! Deterministic squarified treemap layout with inspectable top-K capping
//! (SPEC D-13b/D-14, STORIES S-09, functional tests FT-15, FT-16, FT-22).
//!
//! [`TreemapLayout::layout`] lays out at most [`MAX_TILES`] ranked tiles plus,
//! when items are hidden, one synthetic `+N other` tile. The synthetic tile is
//! always clickable: [`TreemapLayout::drill_down`] returns the next page and
//! repeated drill-down reaches every input item, so top-K capping is a display
//! LOD rather than permanent data loss (D-13b).
//!
//! # Guarantees
//!
//! - Every tile lies inside the supplied bounds.
//! - Tiles never overlap (shared edges are boundaries, not area).
//! - Ordering is deterministic: descending sanitized weight, then item id,
//!   then label, then original input index.
//! - Positive-weight tile area is proportional to weight. The documented
//!   relative area tolerance is [`AREA_RELATIVE_TOLERANCE`] (1e-6).
//! - A zero-weight item receives a deterministic minimum effective weight of
//!   [`ZERO_WEIGHT_FLOOR_FRACTION`] of the positive-weight total (or equal
//!   weight when every item is zero), so no division by zero is possible and
//!   zero-hit nodes still get a visible, stable rect.
//! - Hit-testing is half-open (`min <= p < max`) on both axes, so a point on a
//!   shared edge belongs to exactly one tile (FT-22).

use crate::camera::{Camera, Frustum, Rect, Vec2};

/// Maximum number of real item tiles on one treemap page (SPEC D-14).
pub const MAX_TILES: usize = 256;
/// Documented relative tolerance for area-proportionality assertions.
pub const AREA_RELATIVE_TOLERANCE: f64 = 1.0e-6;
/// Minimum effective weight assigned to a zero-weight item, as a fraction of
/// the total positive weight. Deterministic and non-zero.
pub const ZERO_WEIGHT_FLOOR_FRACTION: f64 = 1.0e-3;

/// One weighted leaf supplied to a [`TreemapLayout`].
#[derive(Debug, Clone, PartialEq)]
pub struct TreemapItem {
    /// Stable caller identity (for a catalog this is normally `files.id`).
    pub id: i64,
    /// Display label.
    pub label: String,
    /// Raw weight. Negative, `NaN`, and infinite weights are treated as zero.
    pub weight: f64,
}

impl TreemapItem {
    /// Creates a treemap item.
    pub fn new(id: i64, label: impl Into<String>, weight: f64) -> Self {
        Self {
            id,
            label: label.into(),
            weight,
        }
    }

    /// Sanitized weight: finite positive values as-is, everything else zero.
    pub fn sanitized_weight(&self) -> f64 {
        if self.weight.is_finite() && self.weight > 0.0 {
            self.weight
        } else {
            0.0
        }
    }
}

/// Which kind of tile a [`TreemapTile`] represents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreemapTileKind {
    /// A real input item.
    Item,
    /// The synthetic `+N other` drill-down tile.
    Other,
}

/// One laid-out tile.
#[derive(Debug, Clone, PartialEq)]
pub struct TreemapTile {
    /// Item vs. synthetic overflow tile.
    pub kind: TreemapTileKind,
    /// Stable item id; `None` for the synthetic tile.
    pub item_id: Option<i64>,
    /// Index into the input slice; `None` for the synthetic tile.
    pub item_index: Option<usize>,
    /// Label. For the synthetic tile this is `"+N other"`.
    pub label: String,
    /// Raw sanitized weight. For the synthetic tile this is the sum of the
    /// raw sanitized weights of every hidden item.
    pub weight: f64,
    /// Effective weight used for area (zero-weight items get the floor).
    pub effective_weight: f64,
    /// Position within the ranked page.
    pub rank: usize,
    /// Number of hidden items represented by the synthetic tile (0 otherwise).
    pub hidden_count: usize,
    /// Laid-out rectangle inside the layout bounds.
    pub rect: Rect,
}

impl TreemapTile {
    /// Returns `true` for the synthetic drill-down tile.
    pub fn is_other(&self) -> bool {
        self.kind == TreemapTileKind::Other
    }
}

/// Information about the items hidden beyond the current page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreemapOverflow {
    /// Number of items beyond the current page.
    pub hidden_count: usize,
    /// Sum of raw sanitized weights of the hidden items.
    pub hidden_weight: f64,
    /// Page that [`TreemapLayout::drill_down`] should display next.
    pub next_page: usize,
}

/// Deterministic squarified treemap page.
#[derive(Debug, Clone, PartialEq)]
pub struct TreemapLayout {
    /// Outer bounds supplied to the layout.
    pub bounds: Rect,
    /// Zero-based page index (clamped to the last page).
    pub page: usize,
    /// Number of real item tiles allowed per page.
    pub page_size: usize,
    /// Total number of input items across all pages.
    pub total_items: usize,
    /// Sum of raw sanitized weights across all items.
    pub total_weight: f64,
    /// Tiles in ranked order; the synthetic tile, when present, is last.
    pub tiles: Vec<TreemapTile>,
    /// Overflow information when items remain beyond this page.
    pub overflow: Option<TreemapOverflow>,
}

impl Default for TreemapLayout {
    fn default() -> Self {
        Self {
            bounds: Rect::ZERO,
            page: 0,
            page_size: MAX_TILES,
            total_items: 0,
            total_weight: 0.0,
            tiles: Vec::new(),
            overflow: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Ranked {
    index: usize,
    weight: f64,
    effective_weight: f64,
}

impl TreemapLayout {
    /// Lays out the first page of `items`.
    pub fn layout(items: &[TreemapItem], bounds: Rect) -> Self {
        Self::layout_page(items, bounds, 0)
    }

    /// Lays out page `page` (zero-based) of the deterministic ranked item
    /// list. Out-of-range page indices are clamped to the last page.
    pub fn layout_page(items: &[TreemapItem], bounds: Rect, page: usize) -> Self {
        let ranked = rank_items(items);
        let total_items = ranked.len();
        let total_weight = ranked.iter().map(|entry| entry.weight).sum();
        let page_size = MAX_TILES;

        let last_page = if total_items == 0 {
            0
        } else {
            (total_items - 1) / page_size
        };
        let page = page.min(last_page);
        let start = page.saturating_mul(page_size).min(total_items);
        let end = start.saturating_add(page_size).min(total_items);
        let hidden_count = total_items.saturating_sub(end);

        let mut entries: Vec<TreemapTile> = Vec::with_capacity(end - start + 1);
        for (rank, ranked_entry) in ranked.iter().enumerate().take(end).skip(start) {
            let item = &items[ranked_entry.index];
            entries.push(TreemapTile {
                kind: TreemapTileKind::Item,
                item_id: Some(item.id),
                item_index: Some(ranked_entry.index),
                label: item.label.clone(),
                weight: ranked_entry.weight,
                effective_weight: ranked_entry.effective_weight,
                rank,
                hidden_count: 0,
                rect: Rect::ZERO,
            });
        }

        let overflow = if hidden_count > 0 {
            let mut hidden_weight = 0.0;
            let mut hidden_effective = 0.0;
            for ranked_entry in ranked.iter().skip(end) {
                hidden_weight += ranked_entry.weight;
                hidden_effective += ranked_entry.effective_weight;
            }
            entries.push(TreemapTile {
                kind: TreemapTileKind::Other,
                item_id: None,
                item_index: None,
                label: format!("+{hidden_count} other"),
                weight: hidden_weight,
                effective_weight: hidden_effective,
                rank: end,
                hidden_count,
                rect: Rect::ZERO,
            });
            Some(TreemapOverflow {
                hidden_count,
                hidden_weight,
                next_page: page + 1,
            })
        } else {
            None
        };

        let usable_bounds = sanitize_bounds(bounds);
        // Squarified row placement expects descending areas. Item tiles are
        // already ranked by raw weight, but zero-weight floors and the
        // aggregate `+N other` tile can perturb that order; lay out in
        // effective-weight order and map the rects back so the public tile
        // list remains the deterministic ranked page.
        let mut layout_order: Vec<usize> = (0..entries.len()).collect();
        layout_order.sort_by(|left, right| {
            entries[*right]
                .effective_weight
                .total_cmp(&entries[*left].effective_weight)
                .then_with(|| left.cmp(right))
        });
        let weights: Vec<f64> = layout_order
            .iter()
            .map(|index| entries[*index].effective_weight)
            .collect();
        let rects = squarify(&weights, usable_bounds);
        for (rect, entry_index) in rects.into_iter().zip(layout_order) {
            entries[entry_index].rect = rect;
        }

        Self {
            bounds: usable_bounds,
            page,
            page_size,
            total_items,
            total_weight,
            tiles: entries,
            overflow,
        }
    }

    /// Returns the synthetic `+N other` tile, if this page has one.
    pub fn other_tile(&self) -> Option<&TreemapTile> {
        self.tiles.iter().find(|tile| tile.is_other())
    }

    /// Drill-down action for the synthetic tile: lays out the next page.
    ///
    /// Returns `None` when there is no overflow. Repeated calls reveal every
    /// hidden item and are never a dead end (FT-16).
    pub fn drill_down(&self, items: &[TreemapItem], bounds: Rect) -> Option<Self> {
        let overflow = self.overflow?;
        Some(Self::layout_page(items, bounds, overflow.next_page))
    }

    /// Half-open point hit-test. A point on a shared edge resolves to exactly
    /// one tile: the tile whose `min` corner owns the edge (FT-22).
    pub fn hit_test(&self, point: Vec2) -> Option<&TreemapTile> {
        self.hit_test_index(point).map(|index| &self.tiles[index])
    }

    /// Half-open point hit-test returning the tile index.
    pub fn hit_test_index(&self, point: Vec2) -> Option<usize> {
        if !self.bounds.contains(point) {
            return None;
        }
        let mut fallback = None;
        for (index, tile) in self.tiles.iter().enumerate() {
            if tile.rect.contains_half_open(point) {
                return Some(index);
            }
            if tile.rect.contains(point) && fallback.is_none() {
                fallback = Some(index);
            }
        }
        // Points exactly on the outer right/bottom edge have no half-open
        // owner; attribute them deterministically to the first containing
        // tile instead of returning a gap.
        fallback
    }

    /// World-space frustum culling (SPEC D-14): returns only tile indices that
    /// intersect the viewport.
    pub fn cull(&self, frustum: &Frustum) -> Vec<usize> {
        self.tiles
            .iter()
            .enumerate()
            .filter_map(|(index, tile)| frustum.intersects_rect(&tile.rect).then_some(index))
            .collect()
    }

    /// Convenience frustum culling from a shared [`Camera`].
    pub fn cull_with_camera(&self, camera: &Camera) -> Vec<usize> {
        self.cull(&camera.frustum())
    }

    /// LOD text-elision decision for this layout at the camera's zoom.
    pub fn labels_visible(&self, camera: &Camera) -> bool {
        camera.labels_visible()
    }

    /// Total area of all laid-out tiles.
    pub fn tiled_area(&self) -> f64 {
        self.tiles.iter().map(|tile| tile.rect.area()).sum()
    }

    /// Returns `true` when a zero-area / degenerate layout was produced.
    pub fn is_degenerate(&self) -> bool {
        self.bounds.area() <= 0.0 || self.tiles.is_empty()
    }
}

fn rank_items(items: &[TreemapItem]) -> Vec<Ranked> {
    let sanitized: Vec<f64> = items.iter().map(|item| item.sanitized_weight()).collect();
    let positive_total: f64 = sanitized.iter().sum();
    let zero_count = sanitized.iter().filter(|weight| **weight <= 0.0).count();
    let floor = if positive_total > 0.0 {
        positive_total * ZERO_WEIGHT_FLOOR_FRACTION
    } else if zero_count > 0 {
        1.0
    } else {
        0.0
    };

    let mut ranked: Vec<Ranked> = items
        .iter()
        .enumerate()
        .map(|(index, _item)| {
            let weight = sanitized[index];
            Ranked {
                index,
                weight,
                effective_weight: if weight > 0.0 { weight } else { floor },
            }
        })
        .collect();

    ranked.sort_by(|left, right| {
        let left_item = &items[left.index];
        let right_item = &items[right.index];
        right
            .weight
            .total_cmp(&left.weight)
            .then_with(|| left_item.id.cmp(&right_item.id))
            .then_with(|| left_item.label.cmp(&right_item.label))
            .then_with(|| left.index.cmp(&right.index))
    });
    ranked
}

fn sanitize_bounds(bounds: Rect) -> Rect {
    if bounds.is_finite() {
        Rect::new(
            bounds.min,
            Vec2::new(
                bounds.max.x.max(bounds.min.x),
                bounds.max.y.max(bounds.min.y),
            ),
        )
    } else {
        Rect::ZERO
    }
}

/// Squarified treemap row-placement. Returns one rectangle per weight in the
/// same order as `weights`. All rectangles partition `bounds` exactly.
fn squarify(weights: &[f64], bounds: Rect) -> Vec<Rect> {
    let mut rects = vec![Rect::ZERO; weights.len()];
    if weights.is_empty() {
        return rects;
    }
    let total_weight: f64 = weights.iter().sum();
    let total_area = bounds.area();
    if total_weight <= 0.0 || total_area <= 0.0 {
        let point = bounds.min;
        for rect in &mut rects {
            *rect = Rect::new(point, point);
        }
        return rects;
    }

    // Squarification works on areas, so normalize weights to the bounds area.
    let normalized: Vec<f64> = weights
        .iter()
        .map(|weight| weight * total_area / total_weight)
        .collect();
    let weights = normalized.as_slice();

    let mut remaining = bounds;
    let mut start = 0usize;

    while start < weights.len() {
        if remaining.width() <= 0.0 || remaining.height() <= 0.0 {
            let point = remaining.min;
            for rect in rects.iter_mut().skip(start) {
                *rect = Rect::new(point, point);
            }
            break;
        }

        let side = remaining.width().min(remaining.height());
        let mut end = start + 1;
        let mut row_total = weights[start];
        while end < weights.len() {
            let current_worst = worst_ratio(&weights[start..end], row_total, side);
            let candidate_total = row_total + weights[end];
            let candidate_worst = worst_ratio(&weights[start..=end], candidate_total, side);
            if candidate_worst <= current_worst {
                row_total = candidate_total;
                end += 1;
            } else {
                break;
            }
        }

        let last_row = end == weights.len();
        if remaining.width() >= remaining.height() {
            // Vertical strip on the left of the remaining rectangle.
            let strip_width = if last_row {
                remaining.width()
            } else if remaining.height() > 0.0 {
                (row_total / remaining.height()).min(remaining.width())
            } else {
                remaining.width()
            };
            let mut y = remaining.min.y;
            for offset in 0..(end - start) {
                let index = start + offset;
                let is_last_in_row = offset + 1 == end - start;
                let height = if is_last_in_row {
                    remaining.max.y - y
                } else if strip_width > 0.0 {
                    (weights[index] / strip_width).clamp(0.0, remaining.max.y - y)
                } else {
                    0.0
                };
                rects[index] = Rect::new(
                    Vec2::new(remaining.min.x, y),
                    Vec2::new(remaining.min.x + strip_width, y + height),
                );
                y += height;
            }
            remaining.min.x = (remaining.min.x + strip_width).min(remaining.max.x);
        } else {
            // Horizontal strip on the top of the remaining rectangle.
            let strip_height = if last_row {
                remaining.height()
            } else if remaining.width() > 0.0 {
                (row_total / remaining.width()).min(remaining.height())
            } else {
                remaining.height()
            };
            let mut x = remaining.min.x;
            for offset in 0..(end - start) {
                let index = start + offset;
                let is_last_in_row = offset + 1 == end - start;
                let width = if is_last_in_row {
                    remaining.max.x - x
                } else if strip_height > 0.0 {
                    (weights[index] / strip_height).clamp(0.0, remaining.max.x - x)
                } else {
                    0.0
                };
                rects[index] = Rect::new(
                    Vec2::new(x, remaining.min.y),
                    Vec2::new(x + width, remaining.min.y + strip_height),
                );
                x += width;
            }
            remaining.min.y = (remaining.min.y + strip_height).min(remaining.max.y);
        }

        start = end;
    }

    rects
}

fn worst_ratio(areas: &[f64], total: f64, side: f64) -> f64 {
    if total <= 0.0 || side <= 0.0 {
        return f64::INFINITY;
    }
    let side_squared = side * side;
    let total_squared = total * total;
    areas.iter().fold(1.0_f64, |worst, area| {
        if *area <= 0.0 {
            return f64::INFINITY;
        }
        let ratio =
            (side_squared * area / total_squared).max(total_squared / (side_squared * area));
        worst.max(ratio)
    })
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    fn bounds() -> Rect {
        Rect::from_min_size(Vec2::new(10.0, 20.0), Vec2::new(800.0, 600.0))
    }

    fn assert_close(left: f64, right: f64, tolerance: f64) {
        assert!(
            (left - right).abs() <= tolerance,
            "expected {left} ~= {right} within {tolerance}"
        );
    }

    fn assert_inside(inner: Rect, outer: Rect) {
        assert!(
            inner.min.x >= outer.min.x
                && inner.min.y >= outer.min.y
                && inner.max.x <= outer.max.x
                && inner.max.y <= outer.max.y,
            "rect {inner:?} escapes bounds {outer:?}"
        );
    }

    fn assert_no_overlap(tiles: &[TreemapTile]) {
        for (left_index, left) in tiles.iter().enumerate() {
            for right in tiles.iter().skip(left_index + 1) {
                let overlap = left.rect.intersection(&right.rect);
                if let Some(overlap) = overlap {
                    assert!(
                        overlap.area() <= 1e-9,
                        "tiles {:?} and {:?} overlap by area {}",
                        left.label,
                        right.label,
                        overlap.area()
                    );
                }
            }
        }
    }

    fn assert_total_area(tiles: &[TreemapTile], bounds: Rect) {
        let total: f64 = tiles.iter().map(|tile| tile.rect.area()).sum();
        assert_close(total, bounds.area(), 1e-6);
    }

    #[test]
    fn ft15_areas_are_proportional_with_zero_overlap_and_deterministic_order() {
        let items = vec![
            TreemapItem::new(1, "six", 6.0),
            TreemapItem::new(2, "three", 3.0),
            TreemapItem::new(3, "one", 1.0),
        ];
        let first = TreemapLayout::layout(&items, bounds());
        let second = TreemapLayout::layout(&items, bounds());
        assert_eq!(first, second);

        assert_eq!(
            first
                .tiles
                .iter()
                .map(|tile| tile.label.as_str())
                .collect::<Vec<_>>(),
            vec!["six", "three", "one"]
        );
        let total_area = bounds().area();
        let total_weight = 10.0;
        for tile in &first.tiles {
            assert_inside(tile.rect, bounds());
            let expected = total_area * tile.weight / total_weight;
            let relative = (tile.rect.area() - expected).abs() / expected;
            assert!(
                relative <= AREA_RELATIVE_TOLERANCE,
                "tile {} area {} expected {} (relative {relative})",
                tile.label,
                tile.rect.area(),
                expected
            );
        }
        assert_no_overlap(&first.tiles);
        assert_total_area(&first.tiles, bounds());
    }

    #[test]
    fn ft15_all_zero_weights_get_stable_minimum_sized_tiles() {
        let items = vec![
            TreemapItem::new(1, "a", 0.0),
            TreemapItem::new(2, "b", 0.0),
            TreemapItem::new(3, "c", 0.0),
        ];
        let layout = TreemapLayout::layout(&items, bounds());
        let first_run = layout.clone();
        assert_eq!(layout, TreemapLayout::layout(&items, bounds()));
        assert_eq!(layout.tiles.len(), 3);
        assert_no_overlap(&layout.tiles);
        assert_total_area(&layout.tiles, bounds());
        for tile in &layout.tiles {
            assert!(tile.rect.width() > 0.0);
            assert!(tile.rect.height() > 0.0);
            assert!(tile.effective_weight.is_finite());
            assert!(tile.effective_weight > 0.0);
        }
        assert_eq!(first_run, layout);
    }

    #[test]
    fn ft15_mixed_zero_and_positive_weights_never_divide_by_zero() {
        let items = vec![
            TreemapItem::new(1, "positive", 10.0),
            TreemapItem::new(2, "zero", 0.0),
            TreemapItem::new(3, "negative", -5.0),
            TreemapItem::new(4, "nan", f64::NAN),
            TreemapItem::new(5, "infinite", f64::INFINITY),
        ];
        let layout = TreemapLayout::layout(&items, bounds());
        assert_eq!(layout.tiles.len(), 5);
        for tile in &layout.tiles {
            assert!(tile.rect.is_finite());
            assert!(tile.effective_weight.is_finite());
            assert!(tile.effective_weight > 0.0);
            assert_inside(tile.rect, bounds());
        }
        assert_no_overlap(&layout.tiles);
        assert_total_area(&layout.tiles, bounds());
        let zero = layout
            .tiles
            .iter()
            .find(|tile| tile.label == "zero")
            .expect("zero tile");
        assert!(zero.rect.area() > 0.0, "zero-weight node vanished");
    }

    #[test]
    fn ft16_top_256_plus_other_tile_and_drill_down_reveals_everything() {
        let items: Vec<TreemapItem> = (0..600)
            .map(|index| {
                TreemapItem::new(
                    index as i64,
                    format!("file-{index:04}"),
                    (1000 - index) as f64,
                )
            })
            .collect();

        let mut layout = TreemapLayout::layout(&items, bounds());
        assert_eq!(layout.page, 0);
        assert_eq!(layout.tiles.len(), MAX_TILES + 1);
        assert_eq!(
            layout.tiles.iter().filter(|tile| !tile.is_other()).count(),
            MAX_TILES
        );
        let other = layout.other_tile().expect("overflow tile").clone();
        assert_eq!(other.label, "+344 other");
        assert_eq!(other.hidden_count, 344);
        assert_eq!(layout.overflow.expect("overflow").next_page, 1);
        assert_inside(other.rect, layout.bounds);
        assert_no_overlap(&layout.tiles);
        assert_total_area(&layout.tiles, layout.bounds);

        let mut seen: Vec<i64> = layout
            .tiles
            .iter()
            .filter_map(|tile| tile.item_id)
            .collect();
        while let Some(next) = layout.drill_down(&items, bounds()) {
            layout = next;
            seen.extend(layout.tiles.iter().filter_map(|tile| tile.item_id));
        }
        assert_eq!(seen.len(), 600);
        let mut unique = seen.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 600);
        assert!(layout.overflow.is_none());
        assert_eq!(layout.page, 2);
    }

    #[test]
    fn ft16_exactly_256_items_have_no_synthetic_tile() {
        let items: Vec<TreemapItem> = (0..MAX_TILES)
            .map(|index| TreemapItem::new(index as i64, format!("file-{index}"), 1.0))
            .collect();
        let layout = TreemapLayout::layout(&items, bounds());
        assert_eq!(layout.tiles.len(), MAX_TILES);
        assert!(layout.other_tile().is_none());
        assert!(layout.overflow.is_none());
    }

    #[test]
    fn ft16_drill_down_from_the_synthetic_tile_never_dead_ends() {
        let items: Vec<TreemapItem> = (0..300)
            .map(|index| TreemapItem::new(index as i64, format!("f{index}"), 1.0))
            .collect();
        let first = TreemapLayout::layout(&items, bounds());
        assert!(first.other_tile().is_some());
        let second = first
            .drill_down(&items, bounds())
            .expect("other tile must drill down");
        assert_eq!(second.page, 1);
        assert_eq!(second.tiles.len(), 44);
        assert!(second.other_tile().is_none());
        let revealed: Vec<i64> = second
            .tiles
            .iter()
            .filter_map(|tile| tile.item_id)
            .collect();
        let expected: Vec<i64> = (256..300).map(|index| index as i64).collect();
        assert_eq!(revealed, expected);
    }

    #[test]
    fn ft22_shared_edges_resolve_to_exactly_one_tile() {
        let items = vec![
            TreemapItem::new(1, "a", 1.0),
            TreemapItem::new(2, "b", 1.0),
            TreemapItem::new(3, "c", 1.0),
            TreemapItem::new(4, "d", 1.0),
        ];
        let layout = TreemapLayout::layout(&items, bounds());

        let mut checked_edges = 0usize;
        for tile in &layout.tiles {
            for point in [
                Vec2::new(tile.rect.max.x, tile.rect.center().y),
                Vec2::new(tile.rect.center().x, tile.rect.max.y),
            ] {
                if !layout.bounds.contains(point) {
                    continue;
                }
                let owners = layout
                    .tiles
                    .iter()
                    .filter(|candidate| candidate.rect.contains_half_open(point))
                    .count();
                if owners == 1 {
                    checked_edges += 1;
                    let hit = layout.hit_test(point).expect("edge point must hit a tile");
                    assert_eq!(
                        owners,
                        layout
                            .tiles
                            .iter()
                            .filter(|candidate| candidate.rect.contains_half_open(point))
                            .count()
                    );
                    assert!(std::ptr::eq(
                        hit,
                        layout
                            .tiles
                            .iter()
                            .find(|candidate| candidate.rect.contains_half_open(point))
                            .expect("owner")
                    ));
                }
            }
        }
        assert!(checked_edges >= 2, "fixture should have shared edges");

        // A specific shared edge between two tiles.
        let left = layout
            .tiles
            .iter()
            .find(|tile| tile.label == "a")
            .expect("a");
        let shared = Vec2::new(left.rect.max.x, left.rect.center().y);
        let hit = layout.hit_test(shared).expect("shared edge hit");
        assert_ne!(hit.label, "a", "half-open edge belongs to the right tile");
        assert_eq!(
            layout
                .tiles
                .iter()
                .filter(|tile| tile.rect.contains_half_open(shared))
                .count(),
            1
        );

        // Every point in a dense grid resolves to at most one tile.
        let mut point = layout.bounds.min;
        while point.x < layout.bounds.max.x {
            let mut y = layout.bounds.min.y;
            while y < layout.bounds.max.y {
                let probe = Vec2::new(point.x, y);
                let owners = layout
                    .tiles
                    .iter()
                    .filter(|tile| tile.rect.contains_half_open(probe))
                    .count();
                assert!(owners <= 1, "two tiles own {probe:?}");
                y += 17.0;
            }
            point.x += 17.0;
        }
    }

    #[test]
    fn ft15_varied_weights_partition_bounds_proportionally() {
        let mut seed = 0x9e37_79b9_u64;
        let items: Vec<TreemapItem> = (0..200)
            .map(|index| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let weight = match index % 17 {
                    0 => 0.0,
                    _ => ((seed >> 33) % 10_000) as f64 + 1.0,
                };
                TreemapItem::new(index as i64, format!("item{index:03}"), weight)
            })
            .collect();
        let layout = TreemapLayout::layout(&items, bounds());
        assert_eq!(layout, TreemapLayout::layout(&items, bounds()));
        assert_eq!(layout.tiles.len(), items.len());
        assert_no_overlap(&layout.tiles);
        assert_total_area(&layout.tiles, bounds());

        let total_effective: f64 = layout.tiles.iter().map(|tile| tile.effective_weight).sum();
        let total_area = layout.bounds.area();
        for tile in &layout.tiles {
            assert_inside(tile.rect, layout.bounds);
            let expected = total_area * tile.effective_weight / total_effective;
            let relative = (tile.rect.area() - expected).abs() / expected;
            assert!(
                relative <= AREA_RELATIVE_TOLERANCE,
                "tile {} area {} expected {} (relative {relative})",
                tile.label,
                tile.rect.area(),
                expected
            );
        }
    }

    #[test]
    fn empty_layout_and_degenerate_bounds_are_safe() {
        let empty = TreemapLayout::layout(&[], bounds());
        assert!(empty.tiles.is_empty());
        assert!(empty.overflow.is_none());
        assert!(empty.is_degenerate());

        let items = vec![TreemapItem::new(1, "a", 1.0)];
        let degenerate = TreemapLayout::layout(&items, Rect::ZERO);
        assert!(degenerate.is_degenerate());
        assert_eq!(degenerate.tiles.len(), 1);
        assert!(degenerate.tiles[0].rect.is_finite());
    }

    #[test]
    fn cull_returns_only_viewport_intersecting_tiles() {
        let items: Vec<TreemapItem> = (0..16)
            .map(|index| TreemapItem::new(index as i64, format!("t{index}"), 1.0))
            .collect();
        let layout = TreemapLayout::layout(&items, bounds());
        let frustum = Frustum::new(Rect::from_min_size(
            layout.bounds.min,
            Vec2::new(layout.bounds.width() * 0.5, layout.bounds.height() * 0.5),
        ));
        let visible = layout.cull(&frustum);
        let expected: Vec<usize> = layout
            .tiles
            .iter()
            .enumerate()
            .filter(|(_, tile)| {
                let outer = frustum.bounds;
                let inner = tile.rect;
                !(inner.max.x < outer.min.x
                    || inner.min.x > outer.max.x
                    || inner.max.y < outer.min.y
                    || inner.min.y > outer.max.y)
            })
            .map(|(index, _)| index)
            .collect();
        assert_eq!(visible, expected);
        assert!(!visible.is_empty() && visible.len() < layout.tiles.len());
    }

    #[test]
    fn layout_is_deterministic_for_equal_weight_ties() {
        let items = vec![
            TreemapItem::new(9, "same", 1.0),
            TreemapItem::new(3, "same", 1.0),
            TreemapItem::new(7, "other", 1.0),
        ];
        let layout = TreemapLayout::layout(&items, bounds());
        assert_eq!(
            layout
                .tiles
                .iter()
                .map(|tile| tile.item_id)
                .collect::<Vec<_>>(),
            vec![Some(3), Some(7), Some(9)]
        );
    }

    #[test]
    fn ps02_treemap_flat_10k_layout_stays_within_budget() {
        let items: Vec<TreemapItem> = (0..10_000)
            .map(|index| TreemapItem::new(index, format!("file{index:05}.rs"), 1.0))
            .collect();

        let mut samples = Vec::new();
        let runs = if cfg!(debug_assertions) { 1 } else { 20 };
        for _ in 0..runs {
            let start = Instant::now();
            let layout = TreemapLayout::layout(&items, bounds());
            samples.push(start.elapsed().as_secs_f64() * 1_000.0);
            assert_eq!(layout.tiles.len(), MAX_TILES + 1);
            assert_no_overlap(&layout.tiles);
        }

        if !cfg!(debug_assertions) {
            samples.sort_by(f64::total_cmp);
            let p95 = samples[(samples.len() * 95 / 100).min(samples.len() - 1)];
            assert!(
                p95 <= 2.0,
                "PS-02 treemap W1-FLAT p95 {p95:.3} ms exceeds 2.0 ms"
            );
        }
    }

    #[test]
    fn ps02_treemap_hit_test_10k_queries_stay_within_budget() {
        let items: Vec<TreemapItem> = (0..10_000)
            .map(|index| TreemapItem::new(index, format!("file{index:05}.rs"), 1.0))
            .collect();
        let layout = TreemapLayout::layout(&items, bounds());
        let mut hits = 0usize;
        let start = Instant::now();
        for index in 0..10_000u32 {
            let fraction = (index % 1000) as f64 / 1000.0;
            let point = Vec2::new(
                layout.bounds.min.x + layout.bounds.width() * fraction,
                layout.bounds.min.y + layout.bounds.height() * fraction,
            );
            if layout.hit_test(point).is_some() {
                hits += 1;
            }
        }
        let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
        assert!(hits > 0);
        if !cfg!(debug_assertions) {
            let per_query_ms = elapsed / 10_000.0;
            assert!(
                per_query_ms <= 0.01,
                "PS-02 hit-test per query {per_query_ms:.6} ms exceeds 0.01 ms"
            );
        }
    }
}
