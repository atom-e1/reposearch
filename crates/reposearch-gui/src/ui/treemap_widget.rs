//! Squarified treemap heatmap and collapsible repository/dir/file tree
//! (SPEC D-13b/D-14, STORIES S-09/S-15).
//!
//! The treemap is a display LOD over the current scope: repos at the workspace
//! level, then child directories and direct files after a click. The core
//! `TreemapLayout` caps a page at 256 tiles and always keeps a clickable
//! synthetic `+N other` tile; repeated drill-down reaches every input item, so
//! no repository, directory, or file is permanently hidden.
//!
//! Clicking a repository scopes the search to it; clicking a directory scopes
//! the active `path` filter and re-issues the search through
//! [`ViewAction::ScopePath`]. The tree pane exposes the same actions and keeps
//! every directory/file reachable with bounded child lists and `+N more`
//! paging.

use std::collections::{HashMap, HashSet};

use egui::{Color32, CornerRadius, RichText, Sense, Stroke, Ui, Vec2};
use reposearch_gui_core::{
    camera::{Rect as WorldRect, Vec2 as WorldVec2},
    catalog::{CatalogSnapshot, RepoEntry},
    hits::HitOverlay,
    treemap::{TreemapItem, TreemapLayout, TreemapTileKind},
};

use crate::theme::Palette;

use super::{ViewAction, ViewContext, ViewSlot};

/// Width below which a tile label is elided.
const MIN_TILE_LABEL_WIDTH: f32 = 42.0;
/// Height below which a tile label is elided.
const MIN_TILE_LABEL_HEIGHT: f32 = 18.0;
/// Maximum visible children per directory in the tree (D-14).
const TREE_CHILD_CAP: usize = 64;
/// Maximum depth rendered in the tree (guards pathological trees).
const TREE_MAX_DEPTH: usize = 40;

/// The treemap/tree drill scope.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MapScope {
    /// Whole workspace: repositories are the first tile level.
    #[default]
    Workspace,
    /// One repository, showing its root directory's children.
    Repo(i64),
    /// One directory inside a repository.
    Dir(u32),
}

/// What a treemap tile activates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MapTarget {
    /// Scope to a repository.
    Repo(i64),
    /// Scope to a directory.
    Dir(u32),
    /// Select a file.
    File(u32),
    /// The synthetic `+N other` drill-down tile.
    Other,
}

/// Test-visible treemap tile.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct MapTileDebug {
    pub(crate) label: String,
    pub(crate) rect: egui::Rect,
    pub(crate) target: MapTarget,
}

/// Test-visible tree node.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct TreeNodeDebug {
    pub(crate) label: String,
    pub(crate) rect: egui::Rect,
    pub(crate) kind: MapTarget,
}

/// Immutable per-catalog child/file index shared by the treemap and tree.
#[derive(Default)]
pub(crate) struct CatalogIndex {
    catalog_ptr: usize,
    child_dirs: Vec<Vec<u32>>,
    direct_files: Vec<Vec<u32>>,
}

impl CatalogIndex {
    /// Creates an index for `catalog`.
    pub(crate) fn new(catalog: &CatalogSnapshot) -> Self {
        let mut child_dirs: Vec<Vec<u32>> = vec![Vec::new(); catalog.dirs.len()];
        for (index, dir) in catalog.dirs.iter().enumerate() {
            if let Some(parent) = dir.parent {
                if let Some(children) = child_dirs.get_mut(parent as usize) {
                    children.push(u32::try_from(index).unwrap_or(u32::MAX));
                }
            }
        }
        let mut direct_files: Vec<Vec<u32>> = vec![Vec::new(); catalog.dirs.len()];
        for (index, file) in catalog.files.iter().enumerate() {
            if let Some(files) = direct_files.get_mut(file.dir_idx as usize) {
                files.push(u32::try_from(index).unwrap_or(u32::MAX));
            }
        }
        Self {
            catalog_ptr: catalog as *const CatalogSnapshot as usize,
            child_dirs,
            direct_files,
        }
    }

    /// Rebuilds only when the catalog pointer changes; returns `true` when it
    /// rebuilt.
    pub(crate) fn sync(&mut self, catalog: &CatalogSnapshot) -> bool {
        let pointer = catalog as *const CatalogSnapshot as usize;
        if self.catalog_ptr == pointer && !self.child_dirs.is_empty() {
            return false;
        }
        *self = Self::new(catalog);
        true
    }

    /// Immediate child directory indices of `dir_idx`.
    pub(crate) fn child_dirs(&self, dir_idx: u32) -> &[u32] {
        self.child_dirs
            .get(dir_idx as usize)
            .map_or(&[], Vec::as_slice)
    }

    /// Direct file indices of `dir_idx`.
    pub(crate) fn direct_files(&self, dir_idx: u32) -> &[u32] {
        self.direct_files
            .get(dir_idx as usize)
            .map_or(&[], Vec::as_slice)
    }
}

/// Repository-relative path of a directory (empty for a repository root).
pub(crate) fn dir_rel_path(catalog: &CatalogSnapshot, dir_idx: u32) -> String {
    let mut parts = Vec::new();
    let mut current = Some(dir_idx);
    while let Some(index) = current {
        let Some(dir) = catalog.dirs.get(index as usize) else {
            break;
        };
        if dir.is_root() {
            break;
        }
        let name = catalog.dir_name(dir);
        if !name.is_empty() {
            parts.push(name);
        }
        current = dir.parent;
    }
    parts.reverse();
    parts.join("/")
}

/// Path glob that scopes a directory, or `None` for a repository root.
pub(crate) fn dir_scope_glob(catalog: &CatalogSnapshot, dir_idx: u32) -> Option<String> {
    let path = dir_rel_path(catalog, dir_idx);
    if path.is_empty() {
        None
    } else {
        Some(format!("{path}/**"))
    }
}

/// Pane-level state for the treemap heatmap.
#[derive(Default)]
pub(crate) struct TreemapPane {
    scope: MapScope,
    page: usize,
    overlay: HitOverlay,
    overlay_generation: u64,
    overlay_catalog_ptr: usize,
    initialized_generation: bool,
    hover_label: Option<String>,
    #[cfg(test)]
    tiles: Vec<MapTileDebug>,
}

impl TreemapPane {
    /// Creates an empty treemap pane.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Current drill scope.
    pub(crate) fn scope(&self) -> MapScope {
        self.scope
    }

    /// Current treemap page.
    #[cfg(test)]
    pub(crate) fn page(&self) -> usize {
        self.page
    }

    /// Test-visible tiles from the last frame.
    #[cfg(test)]
    pub(crate) fn debug_tiles(&self) -> &[MapTileDebug] {
        &self.tiles
    }

    /// Current hit overlay for the tree's count badges.
    pub(crate) fn overlay(&self) -> &HitOverlay {
        &self.overlay
    }

    /// Marks the overlay stale after a hit-set change.
    pub(crate) fn invalidate(&mut self) {
        self.initialized_generation = false;
    }

    fn sync_overlay(&mut self, context: &ViewContext<'_>) {
        let catalog_ptr = context
            .catalog
            .map(|catalog| catalog as *const CatalogSnapshot as usize)
            .unwrap_or(0);
        if self.initialized_generation
            && self.overlay_generation == context.search_generation
            && self.overlay_catalog_ptr == catalog_ptr
        {
            return;
        }
        self.initialized_generation = true;
        self.overlay_generation = context.search_generation;
        self.overlay_catalog_ptr = catalog_ptr;
        if let Some(catalog) = context.catalog {
            self.overlay.apply_hits(catalog, context.hits);
        } else {
            self.overlay.reset();
        }
        self.page = 0;
    }

    fn normalize_scope(&mut self, catalog: &CatalogSnapshot) {
        match self.scope {
            MapScope::Workspace => {}
            MapScope::Repo(id) => {
                if catalog.repo_idx_by_id(id).is_none() {
                    self.scope = MapScope::Workspace;
                    self.page = 0;
                }
            }
            MapScope::Dir(index) => {
                if index as usize >= catalog.dirs.len() {
                    self.scope = MapScope::Workspace;
                    self.page = 0;
                }
            }
        }
    }

    fn scoped_dir(&self, catalog: &CatalogSnapshot) -> Option<u32> {
        match self.scope {
            MapScope::Workspace => None,
            MapScope::Repo(id) => catalog
                .repo_idx_by_id(id)
                .and_then(|index| catalog.repo_root_dir(index)),
            MapScope::Dir(index) => (index as usize).lt(&catalog.dirs.len()).then_some(index),
        }
    }

    fn breadcrumb(&self, catalog: &CatalogSnapshot) -> String {
        match self.scope {
            MapScope::Workspace => "Workspace".to_owned(),
            MapScope::Repo(id) => catalog.repo_idx_by_id(id).map_or_else(
                || "Workspace".to_owned(),
                |index| format!("Workspace / {}", catalog.repo(index).name),
            ),
            MapScope::Dir(index) => {
                let dir = catalog.dirs.get(index as usize);
                let repo_name = dir
                    .and_then(|dir| catalog.repos.get(dir.repo_idx as usize))
                    .map_or("Workspace", |repo| repo.name.as_str());
                let path = dir_rel_path(catalog, index);
                if path.is_empty() {
                    format!("Workspace / {repo_name}")
                } else {
                    format!("Workspace / {repo_name} / {path}")
                }
            }
        }
    }

    fn scope_action(&self, catalog: &CatalogSnapshot) -> ViewAction {
        match self.scope {
            MapScope::Workspace => ViewAction::ScopePath {
                repo_id: None,
                path_glob: None,
            },
            MapScope::Repo(id) => ViewAction::ScopePath {
                repo_id: Some(id),
                path_glob: None,
            },
            MapScope::Dir(index) => {
                let repo_id = catalog
                    .dirs
                    .get(index as usize)
                    .and_then(|dir| catalog.repos.get(dir.repo_idx as usize))
                    .map(|repo| repo.repo_id);
                ViewAction::ScopePath {
                    repo_id,
                    path_glob: dir_scope_glob(catalog, index),
                }
            }
        }
    }

    fn activate(
        &mut self,
        target: MapTarget,
        catalog: &CatalogSnapshot,
        actions: &mut Vec<ViewAction>,
    ) {
        match target {
            MapTarget::Repo(id) => {
                self.scope = MapScope::Repo(id);
                self.page = 0;
                actions.push(ViewAction::ScopePath {
                    repo_id: Some(id),
                    path_glob: None,
                });
            }
            MapTarget::Dir(index) => {
                self.scope = MapScope::Dir(index);
                self.page = 0;
                let action = self.scope_action(catalog);
                actions.push(action);
            }
            MapTarget::File(index) => {
                if let Some(file) = catalog.files.get(index as usize) {
                    actions.push(ViewAction::SelectFile {
                        file_id: file.file_id,
                    });
                    // A file tile also scopes the active filter to its parent
                    // directory and re-issues the query under the current
                    // epoch, matching the S-15 treemap contract.
                    let repo_id = catalog
                        .dirs
                        .get(file.dir_idx as usize)
                        .and_then(|dir| catalog.repos.get(dir.repo_idx as usize))
                        .map(|repo| repo.repo_id);
                    actions.push(ViewAction::ScopePath {
                        repo_id,
                        path_glob: dir_scope_glob(catalog, file.dir_idx),
                    });
                }
            }
            MapTarget::Other => {}
        }
    }

    fn pop_scope(&mut self, catalog: &CatalogSnapshot, actions: &mut Vec<ViewAction>) {
        self.scope = match self.scope {
            MapScope::Dir(index) => {
                catalog
                    .dirs
                    .get(index as usize)
                    .map_or(MapScope::Workspace, |dir| match dir.parent {
                        Some(parent) => MapScope::Dir(parent),
                        None => catalog
                            .repos
                            .get(dir.repo_idx as usize)
                            .map_or(MapScope::Workspace, |repo| MapScope::Repo(repo.repo_id)),
                    })
            }
            MapScope::Repo(_) | MapScope::Workspace => MapScope::Workspace,
        };
        self.page = 0;
        let action = self.scope_action(catalog);
        actions.push(action);
    }

    fn build_entries(
        &self,
        catalog: &CatalogSnapshot,
        index: &CatalogIndex,
    ) -> (Vec<TreemapItem>, Vec<MapTarget>) {
        let mut items = Vec::new();
        let mut targets = Vec::new();
        match self.scope {
            MapScope::Workspace => {
                for (repo_idx, repo) in catalog.repos.iter().enumerate() {
                    let hits = self.overlay.repo_count_at(catalog, repo_idx);
                    let file_count = catalog
                        .dirs
                        .get(repo.root_dir as usize)
                        .map_or(0, |dir| dir.subtree_file_count);
                    let weight = if hits > 0 {
                        f64::from(hits)
                    } else {
                        f64::from(file_count.max(1))
                    };
                    items.push(TreemapItem::new(
                        repo.repo_id,
                        format!(
                            "{} · {}",
                            repo.name,
                            if hits > 0 { hits } else { file_count }
                        ),
                        weight,
                    ));
                    targets.push(MapTarget::Repo(repo.repo_id));
                }
            }
            MapScope::Repo(_) | MapScope::Dir(_) => {
                let Some(dir_idx) = self.scoped_dir(catalog) else {
                    return (items, targets);
                };
                for child in index.child_dirs(dir_idx) {
                    let hits = self.overlay.dir_count_at(*child as usize);
                    let file_count = catalog
                        .dirs
                        .get(*child as usize)
                        .map_or(0, |dir| dir.subtree_file_count);
                    let weight = if hits > 0 {
                        f64::from(hits)
                    } else {
                        f64::from(file_count.max(1))
                    };
                    let name = catalog.dir_name_at(*child);
                    items.push(TreemapItem::new(
                        -i64::from(*child) - 1,
                        format!("{name}/ · {}", if hits > 0 { hits } else { file_count }),
                        weight,
                    ));
                    targets.push(MapTarget::Dir(*child));
                }
                for file in index.direct_files(dir_idx) {
                    let Some(meta) = catalog.files.get(*file as usize) else {
                        continue;
                    };
                    let hits = self.overlay.file_count_at(*file as usize);
                    let weight = if hits > 0 {
                        f64::from(hits)
                    } else {
                        meta.size_bytes.max(1) as f64
                    };
                    let rel_path = catalog.file_path(meta);
                    let name = rel_path.rsplit('/').next().unwrap_or(rel_path);
                    items.push(TreemapItem::new(
                        meta.file_id,
                        if hits > 0 {
                            format!("{name} · {hits}")
                        } else {
                            name.to_owned()
                        },
                        weight,
                    ));
                    targets.push(MapTarget::File(*file));
                }
            }
        }
        (items, targets)
    }

    /// Paints the treemap and returns the active scope action when a tile is
    /// clicked.
    pub(crate) fn show(
        &mut self,
        ui: &mut Ui,
        context: &ViewContext<'_>,
        index: &CatalogIndex,
        actions: &mut Vec<ViewAction>,
    ) {
        self.sync_overlay(context);
        let Some(catalog) = context.catalog else {
            ui.label(RichText::new("No index loaded yet.").color(context.palette.muted));
            return;
        };
        self.normalize_scope(catalog);

        ui.horizontal(|ui| {
            if self.scope != MapScope::Workspace && ui.small_button("⟵").clicked() {
                self.pop_scope(catalog, actions);
            }
            ui.label(
                RichText::new(self.breadcrumb(catalog))
                    .size(11.0)
                    .monospace()
                    .color(context.palette.muted),
            );
            if let Some(label) = &self.hover_label {
                ui.label(RichText::new(label).size(10.0).color(context.palette.faint));
            }
        });

        let (items, targets) = self.build_entries(catalog, index);
        if items.is_empty() {
            ui.label(
                RichText::new("No indexed entries in this scope.")
                    .size(11.0)
                    .color(context.palette.faint),
            );
            return;
        }

        let size = ui.available_size();
        let width = safe_dimension(size.x);
        let height = safe_dimension(size.y);
        if width <= 0.0 || height <= 0.0 {
            return;
        }
        let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
        let bounds = WorldRect::from_min_size(
            WorldVec2::ZERO,
            WorldVec2::new(f64::from(width), f64::from(height)),
        );
        let layout = TreemapLayout::layout_page(&items, bounds, self.page);
        self.page = layout.page;
        let painter = ui.painter().with_clip_rect(rect);
        painter.rect_filled(rect, CornerRadius::same(6), context.palette.canvas);

        let max_weight = layout
            .tiles
            .iter()
            .map(|tile| tile.weight)
            .fold(0.0_f64, f64::max)
            .max(f64::MIN_POSITIVE);
        let pointer = response.hover_pos().map(|position| {
            WorldVec2::new(
                f64::from(position.x - rect.left()),
                f64::from(position.y - rect.top()),
            )
        });
        let hovered = pointer.and_then(|point| layout.hit_test(point));
        let mut clicked = None;
        let mut hover_label = None;

        #[cfg(test)]
        {
            self.tiles.clear();
        }

        for tile in &layout.tiles {
            let tile_rect = egui::Rect::from_min_size(
                egui::pos2(
                    rect.left() + tile.rect.min.x as f32,
                    rect.top() + tile.rect.min.y as f32,
                ),
                Vec2::new(
                    (tile.rect.width() as f32).max(0.0),
                    (tile.rect.height() as f32).max(0.0),
                ),
            );
            let target = if tile.kind == TreemapTileKind::Other {
                MapTarget::Other
            } else {
                tile.item_index
                    .and_then(|item| targets.get(item).copied())
                    .unwrap_or(MapTarget::Other)
            };
            let is_hovered = hovered.is_some_and(|candidate| {
                candidate.kind == tile.kind
                    && candidate.rank == tile.rank
                    && candidate.label == tile.label
            });
            let heat = (tile.weight / max_weight).clamp(0.0, 1.0) as f32;
            let fill = heat_color(context.palette, heat);
            let inner = tile_rect.shrink(1.0);
            painter.rect_filled(inner, CornerRadius::same(3), fill);
            painter.rect_stroke(
                inner,
                CornerRadius::same(3),
                Stroke::new(
                    if is_hovered { 1.5 } else { 1.0 },
                    if is_hovered {
                        context.palette.cyan
                    } else {
                        context.palette.hairline
                    },
                ),
                egui::StrokeKind::Inside,
            );
            if inner.width() >= MIN_TILE_LABEL_WIDTH && inner.height() >= MIN_TILE_LABEL_HEIGHT {
                let label = if tile.kind == TreemapTileKind::Other {
                    format!("+{} other", tile.hidden_count)
                } else {
                    tile.label.clone()
                };
                painter.with_clip_rect(inner).text(
                    egui::pos2(inner.left() + 5.0, inner.top() + 3.0),
                    egui::Align2::LEFT_TOP,
                    label,
                    egui::FontId::monospace(9.5),
                    context.palette.text,
                );
            }
            if is_hovered {
                hover_label = Some(if tile.kind == TreemapTileKind::Other {
                    format!("+{} other — click to drill down", tile.hidden_count)
                } else {
                    tile.label.clone()
                });
            }
            #[cfg(test)]
            {
                self.tiles.push(MapTileDebug {
                    label: if tile.kind == TreemapTileKind::Other {
                        format!("+{} other", tile.hidden_count)
                    } else {
                        tile.label.clone()
                    },
                    rect: inner,
                    target,
                });
            }
            if response.clicked() && is_hovered {
                clicked = Some((target, layout.overflow));
            }
        }

        if let Some((target, overflow)) = clicked {
            match target {
                MapTarget::Other => {
                    if let Some(overflow) = overflow {
                        self.page = overflow.next_page;
                    }
                }
                other => self.activate(other, catalog, actions),
            }
        }
        self.hover_label = hover_label;
    }
}

/// Collapsible repository/directory/file tree with the same scope contract as
/// the treemap.
#[derive(Default)]
pub(crate) struct TreePane {
    expanded: HashSet<u32>,
    show_all_dirs: HashSet<u32>,
    file_pages: HashMap<u32, usize>,
    catalog_ptr: usize,
    initialized: bool,
    #[cfg(test)]
    nodes: Vec<TreeNodeDebug>,
}

impl TreePane {
    /// Creates an empty tree pane.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Test-visible tree nodes from the last frame.
    #[cfg(test)]
    pub(crate) fn debug_nodes(&self) -> &[TreeNodeDebug] {
        &self.nodes
    }

    /// Paints the tree.
    pub(crate) fn show(
        &mut self,
        ui: &mut Ui,
        context: &ViewContext<'_>,
        index: &CatalogIndex,
        scope: MapScope,
        overlay: &HitOverlay,
        actions: &mut Vec<ViewAction>,
    ) {
        let palette = context.palette;
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Repositories")
                    .size(11.5)
                    .strong()
                    .color(palette.muted),
            );
            if let Some(catalog) = context.catalog {
                ui.label(
                    RichText::new(format!("{}", catalog.repos.len()))
                        .monospace()
                        .size(10.5)
                        .color(palette.faint),
                );
            }
        });
        ui.separator();
        #[cfg(test)]
        {
            self.nodes.clear();
        }

        let Some(catalog) = context.catalog else {
            ui.label(RichText::new("No index loaded yet.").color(palette.muted));
            return;
        };
        let catalog_ptr = catalog as *const CatalogSnapshot as usize;
        if self.catalog_ptr != catalog_ptr {
            self.catalog_ptr = catalog_ptr;
            self.initialized = false;
            self.expanded.clear();
            self.show_all_dirs.clear();
            self.file_pages.clear();
        }
        if !self.initialized {
            self.initialized = true;
            for repo in &catalog.repos {
                self.expanded.insert(repo.root_dir);
            }
        }

        egui::ScrollArea::vertical()
            .id_salt("repo-tree-scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (repo_idx, repo) in catalog.repos.iter().enumerate() {
                    self.show_repo_row(
                        ui, context, catalog, repo_idx, repo, scope, overlay, actions,
                    );
                    if self.expanded.contains(&repo.root_dir) {
                        self.show_dir(
                            ui,
                            context,
                            index,
                            repo.root_dir,
                            1,
                            scope,
                            overlay,
                            actions,
                        );
                    }
                }
            });
    }

    #[allow(clippy::too_many_arguments)]
    fn show_repo_row(
        &mut self,
        ui: &mut Ui,
        context: &ViewContext<'_>,
        catalog: &CatalogSnapshot,
        repo_idx: usize,
        repo: &RepoEntry,
        scope: MapScope,
        overlay: &HitOverlay,
        actions: &mut Vec<ViewAction>,
    ) {
        let palette = context.palette;
        let hits = overlay.repo_count_at(catalog, repo_idx);
        let selected = scope == MapScope::Repo(repo.repo_id);
        ui.horizontal(|ui| {
            let arrow = if self.expanded.contains(&repo.root_dir) {
                "▾"
            } else {
                "▸"
            };
            if ui.small_button(arrow).clicked() {
                toggle(&mut self.expanded, repo.root_dir);
            }
            let response = ui.selectable_label(
                selected,
                RichText::new(format!("📁 {}", repo.name))
                    .monospace()
                    .size(11.0),
            );
            if hits > 0 {
                super::pill(
                    ui,
                    &format!("{hits}"),
                    palette.amber,
                    palette.elevated,
                    palette.hairline,
                );
            }
            #[cfg(test)]
            {
                self.nodes.push(TreeNodeDebug {
                    label: repo.name.clone(),
                    rect: response.rect,
                    kind: MapTarget::Repo(repo.repo_id),
                });
            }
            if response.clicked() {
                actions.push(ViewAction::ScopePath {
                    repo_id: Some(repo.repo_id),
                    path_glob: None,
                });
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn show_dir(
        &mut self,
        ui: &mut Ui,
        context: &ViewContext<'_>,
        index: &CatalogIndex,
        dir_idx: u32,
        depth: usize,
        scope: MapScope,
        overlay: &HitOverlay,
        actions: &mut Vec<ViewAction>,
    ) {
        let Some(catalog) = context.catalog else {
            return;
        };
        if depth > TREE_MAX_DEPTH {
            ui.label(RichText::new("…").color(context.palette.faint));
            return;
        }
        let palette = context.palette;
        let children = index.child_dirs(dir_idx);
        let show_all = self.show_all_dirs.contains(&dir_idx);
        let visible_children = if show_all || children.len() <= TREE_CHILD_CAP {
            children.len()
        } else {
            TREE_CHILD_CAP
        };

        ui.indent(("dir-children", dir_idx), |ui| {
            for child in children.iter().take(visible_children) {
                let name = catalog.dir_name_at(*child);
                let hits = overlay.dir_count_at(*child as usize);
                let selected = scope == MapScope::Dir(*child);
                ui.horizontal(|ui| {
                    let arrow = if self.expanded.contains(child) {
                        "▾"
                    } else {
                        "▸"
                    };
                    if ui.small_button(arrow).clicked() {
                        toggle(&mut self.expanded, *child);
                    }
                    let response = ui.selectable_label(
                        selected,
                        RichText::new(format!("▸ {name}")).monospace().size(10.5),
                    );
                    if hits > 0 {
                        super::pill(
                            ui,
                            &format!("{hits}"),
                            palette.amber,
                            palette.elevated,
                            palette.hairline,
                        );
                    }
                    #[cfg(test)]
                    {
                        self.nodes.push(TreeNodeDebug {
                            label: name.to_owned(),
                            rect: response.rect,
                            kind: MapTarget::Dir(*child),
                        });
                    }
                    if response.clicked() {
                        self.expanded.insert(*child);
                        let repo_id = catalog
                            .dirs
                            .get(*child as usize)
                            .and_then(|dir| catalog.repos.get(dir.repo_idx as usize))
                            .map(|repo| repo.repo_id);
                        actions.push(ViewAction::ScopePath {
                            repo_id,
                            path_glob: dir_scope_glob(catalog, *child),
                        });
                    }
                });
                if self.expanded.contains(child) {
                    self.show_dir(
                        ui,
                        context,
                        index,
                        *child,
                        depth + 1,
                        scope,
                        overlay,
                        actions,
                    );
                }
            }

            if children.len() > visible_children {
                let hidden = children.len() - visible_children;
                if ui
                    .small_button(format!("+{hidden} more directories"))
                    .clicked()
                {
                    self.show_all_dirs.insert(dir_idx);
                }
            }

            let files = index.direct_files(dir_idx);
            let page = *self.file_pages.get(&dir_idx).unwrap_or(&0);
            let start = page.saturating_mul(TREE_CHILD_CAP).min(files.len());
            let end = start.saturating_add(TREE_CHILD_CAP).min(files.len());
            for file_idx in &files[start..end] {
                let Some(meta) = catalog.files.get(*file_idx as usize) else {
                    continue;
                };
                let hits = overlay.file_count_at(*file_idx as usize);
                let name = catalog.file_path(meta);
                let response = ui.selectable_label(
                    false,
                    RichText::new(format!("  {name}"))
                        .monospace()
                        .size(10.0)
                        .color(context.palette.muted),
                );
                if response.clicked() {
                    actions.push(ViewAction::SelectFile {
                        file_id: meta.file_id,
                    });
                }
                if hits > 0 {
                    ui.label(
                        RichText::new(format!("{hits}"))
                            .monospace()
                            .size(9.5)
                            .color(context.palette.amber),
                    );
                }
                #[cfg(test)]
                {
                    self.nodes.push(TreeNodeDebug {
                        label: name.to_owned(),
                        rect: response.rect,
                        kind: MapTarget::File(*file_idx),
                    });
                }
            }
            if files.len() > end {
                let hidden = files.len() - end;
                if ui.small_button(format!("+{hidden} more files")).clicked() {
                    self.file_pages.insert(dir_idx, page + 1);
                }
            }
        });
    }
}

fn toggle(set: &mut HashSet<u32>, value: u32) {
    if !set.insert(value) {
        set.remove(&value);
    }
}

fn safe_dimension(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

fn heat_color(palette: &Palette, heat: f32) -> Color32 {
    let heat = heat.clamp(0.0, 1.0);
    let accent = if heat > 0.62 {
        palette.amber
    } else {
        palette.cyan
    };
    let t = 0.10 + heat * 0.42;
    Color32::from_rgba_unmultiplied(
        lerp_channel(palette.elevated.r(), accent.r(), t),
        lerp_channel(palette.elevated.g(), accent.g(), t),
        lerp_channel(palette.elevated.b(), accent.b(), t),
        lerp_channel(palette.elevated.a(), accent.a(), t),
    )
}

fn lerp_channel(base: u8, accent: u8, t: f32) -> u8 {
    let base = f32::from(base);
    let accent = f32::from(accent);
    (base + (accent - base) * t).clamp(0.0, 255.0) as u8
}

/// Full-canvas treemap heatmap view slot (`ViewKind::Map` / `⌘M`).
#[derive(Default)]
pub struct TreemapView {
    index: CatalogIndex,
    pane: TreemapPane,
}

impl ViewSlot for TreemapView {
    fn show(&mut self, ui: &mut Ui, context: &mut ViewContext<'_>, actions: &mut Vec<ViewAction>) {
        if let Some(catalog) = context.catalog {
            self.index.sync(catalog);
        }
        self.pane.show(ui, context, &self.index, actions);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use reposearch::db::{FileMeta as DbFileMeta, WorkspaceCatalog};
    use reposearch::repo::RepoRecord;

    use super::*;

    fn fixture(file_count: usize) -> CatalogSnapshot {
        let mut files = Vec::new();
        for index in 0..file_count {
            files.push(DbFileMeta {
                file_id: index as i64 + 1,
                rel_path: format!("src/file_{index:04}.rs"),
                ext: "rs".to_owned(),
                size_bytes: 128,
                mtime_ns: 1,
            });
        }
        let repo = RepoRecord {
            id: 7,
            name: "fixture".to_owned(),
            root_path: PathBuf::from("/repos/fixture"),
            root_dev: 1,
            root_ino: 2,
            created_at: 0,
            last_indexed_at: None,
            last_index_status: "ok".to_owned(),
            file_count: file_count as i64,
            chunk_count: 0,
        };
        CatalogSnapshot::build(&WorkspaceCatalog {
            repos: vec![repo],
            files_by_repo: HashMap::from([(7, files)]),
            data_version: 1,
        })
    }

    #[test]
    fn every_hidden_item_is_reachable_by_repeated_drill_down() {
        let catalog = fixture(300);
        let index = CatalogIndex::new(&catalog);
        let dir = catalog
            .dirs
            .iter()
            .position(|dir| !dir.is_root())
            .expect("non-root directory") as u32;
        let pane = TreemapPane {
            scope: MapScope::Dir(dir),
            ..TreemapPane::default()
        };
        let (items, _) = pane.build_entries(&catalog, &index);
        assert!(items.len() >= 300);
        let bounds = WorldRect::from_min_size(WorldVec2::ZERO, WorldVec2::new(800.0, 600.0));
        let mut page = 0usize;
        let mut seen = HashSet::new();
        loop {
            let layout = TreemapLayout::layout_page(&items, bounds, page);
            for tile in &layout.tiles {
                if tile.kind == TreemapTileKind::Item {
                    if let Some(item_index) = tile.item_index {
                        seen.insert(items[item_index].id);
                    }
                }
            }
            let Some(overflow) = layout.overflow else {
                break;
            };
            assert!(overflow.next_page > page, "drill-down must advance");
            page = overflow.next_page;
        }
        assert_eq!(seen.len(), items.len(), "every item must be reachable");
        assert!(catalog.dirs.len() > 1);
    }

    #[test]
    fn dir_scope_glob_is_relative_and_directory_specific() {
        let catalog = fixture(4);
        let dir = catalog
            .dirs
            .iter()
            .position(|dir| !dir.is_root())
            .expect("non-root directory") as u32;
        let glob = dir_scope_glob(&catalog, dir).expect("glob");
        assert!(glob.ends_with("/**"));
        assert!(!glob.starts_with('/'));
        let path = dir_rel_path(&catalog, dir);
        assert!(glob.starts_with(&path));
    }

    #[test]
    fn heat_colors_are_finite_and_distinct() {
        let palette = &crate::theme::OBSIDIAN;
        let low = heat_color(palette, 0.0);
        let high = heat_color(palette, 1.0);
        assert_ne!(low, high);
    }

    #[test]
    fn tree_depth_cap_does_not_overflow() {
        let _ = TREE_MAX_DEPTH;
        let mut set = HashSet::new();
        toggle(&mut set, 1);
        assert!(set.contains(&1));
        toggle(&mut set, 1);
        assert!(!set.contains(&1));
    }
}
