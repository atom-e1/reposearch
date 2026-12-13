//! Left-to-right branching-tree layout, matched-only collapse, child capping,
//! and deterministic cubic Bezier edges (SPEC D-13b/D-14, STORIES S-10).
//!
//! The tree mirrors the GUI's structure:
//!
//! ```text
//! Workspace -> Repo -> compressed single-child Dir chain -> File -> Symbol
//! ```
//!
//! Directory chains are compressed dynamically over the *retained* children.
//! With `Matched branches only = ON`, a directory that had several children but
//! only one matched child becomes part of a compound chain, and the number of
//! hidden immediate siblings (`total_siblings - matched_siblings`) is
//! accumulated on the compound node's [`BranchNode::pill`] across every
//! compression boundary. With matched-only OFF, all children are retained and
//! each directory is additionally capped at
//! [`BranchTreeOptions::max_visible_children`] visible children plus one
//! clickable [`BranchNodeKind::More`] pill; adding the directory to
//! [`BranchTreeOptions::expanded_dirs`] reveals the remaining children.
//!
//! Edges are cubic Beziers with deterministic control points
//! (`parent.right + gap/2` and `child.left - gap/2`). The layout is built in
//! insertion order and laid out with an iterative tidy-tree pass, so no
//! recursion depth depends on the number of files.

use std::collections::{BTreeSet, HashMap};

use crate::camera::{Camera, Frustum, Rect, Vec2};
use crate::catalog::CatalogSnapshot;
use crate::hits::HitOverlay;

/// Default visible-child cap per directory when matched-only is OFF (D-14).
pub const DEFAULT_MAX_VISIBLE_CHILDREN: usize = 64;
/// Fixed width of a branch node in world units.
pub const NODE_WIDTH: f64 = 180.0;
/// Fixed height of a branch node in world units.
pub const NODE_HEIGHT: f64 = 24.0;
/// Horizontal gap between depth layers.
pub const HORIZONTAL_GAP: f64 = 72.0;
/// Vertical gap between sibling subtrees.
pub const VERTICAL_GAP: f64 = 8.0;
/// World-space margin around the laid-out node set.
pub const LAYOUT_MARGIN: f64 = 24.0;

/// One symbol supplied to the branching tree by the lexical scanner.
///
/// Symbols are optional input: when the caller passes an empty slice (or
/// disables [`BranchTreeOptions::show_symbols`]) file nodes simply have no
/// children.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchSymbol {
    /// Owning `files.id`.
    pub file_id: i64,
    /// Display label (for example a function name).
    pub label: String,
    /// One-based declaration line.
    pub line: u32,
}

impl BranchSymbol {
    /// Creates a symbol descriptor.
    pub fn new(file_id: i64, label: impl Into<String>, line: u32) -> Self {
        Self {
            file_id,
            label: label.into(),
            line,
        }
    }
}

/// Layout options for [`BranchTreeLayout::build`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchTreeOptions {
    /// Show only branches containing at least one hit. Defaults to `true`
    /// (SPEC S-10's "Matched branches only" default).
    pub matched_only: bool,
    /// Per-directory visible-child cap used when `matched_only` is OFF.
    pub max_visible_children: usize,
    /// Directories whose `+N more` pill has been clicked. Expanded
    /// directories show every retained child instead of capping.
    pub expanded_dirs: BTreeSet<u32>,
    /// Create file -> symbol child nodes from the supplied symbols.
    pub show_symbols: bool,
}

impl Default for BranchTreeOptions {
    fn default() -> Self {
        Self {
            matched_only: true,
            max_visible_children: DEFAULT_MAX_VISIBLE_CHILDREN,
            expanded_dirs: BTreeSet::new(),
            show_symbols: true,
        }
    }
}

impl BranchTreeOptions {
    /// Builder helper for toggling matched-only collapse.
    pub fn with_matched_only(mut self, matched_only: bool) -> Self {
        self.matched_only = matched_only;
        self
    }

    /// Marks a directory as expanded (drill-down performed).
    pub fn expand_dir(&mut self, dir_idx: u32) {
        self.expanded_dirs.insert(dir_idx);
    }

    /// Returns `true` when `dir_idx` has been drilled into.
    pub fn is_expanded(&self, dir_idx: u32) -> bool {
        self.expanded_dirs.contains(&dir_idx)
    }
}

/// The kind of a branching-tree node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchNodeKind {
    /// The single workspace root.
    Workspace,
    /// A repository.
    Repo {
        /// Index into [`CatalogSnapshot::repos`].
        repo_idx: u32,
    },
    /// A directory or a compressed chain of single-child directories.
    Dir {
        /// First directory in the compressed chain.
        start_dir: u32,
        /// Last directory in the compressed chain (owns the children).
        end_dir: u32,
        /// Number of directory nodes compressed into this node (>= 1).
        chain_len: u32,
    },
    /// A catalog file.
    File {
        /// Index into [`CatalogSnapshot::files`].
        file_idx: u32,
    },
    /// A symbol child of a file.
    Symbol {
        /// Owning file index.
        file_idx: u32,
        /// Index into the symbol slice passed to the layout.
        symbol_index: u32,
    },
    /// Clickable `+N more` drill-down pill for a capped directory.
    More {
        /// Directory whose remaining children are hidden.
        dir_idx: u32,
    },
}

/// One node in a [`BranchTreeLayout`].
#[derive(Debug, Clone, PartialEq)]
pub struct BranchNode {
    /// Parent node index, `None` for the workspace root.
    pub parent: Option<u32>,
    /// Depth from the workspace root (`Workspace == 0`).
    pub depth: u32,
    /// Node kind and identity.
    pub kind: BranchNodeKind,
    /// Display label.
    pub label: String,
    /// Hits in this node's subtree (files: hits in the file; directories and
    /// repositories: aggregated hit count).
    pub hit_count: u32,
    /// Aggregate pill count for matched-only collapse. For a compressed chain
    /// this is the exact sum of `total_siblings - matched_siblings` at every
    /// compression boundary in the chain. Repositories and the workspace carry
    /// their own hidden-immediate-child count.
    pub pill: u32,
    /// Number of children hidden by the `+N more` cap (only for
    /// [`BranchNodeKind::More`]).
    pub hidden_count: u32,
    /// First index into [`BranchTreeLayout::children`].
    pub first_child: u32,
    /// Number of children in [`BranchTreeLayout::children`].
    pub child_count: u32,
    /// Laid-out world-space rectangle.
    pub rect: Rect,
}

impl BranchNode {
    /// Returns `true` for the synthetic `+N more` pill.
    pub fn is_more(&self) -> bool {
        matches!(self.kind, BranchNodeKind::More { .. })
    }
}

/// A deterministic cubic Bezier edge between a parent and a child node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BranchEdge {
    /// Parent node index.
    pub parent: u32,
    /// Child node index.
    pub child: u32,
    /// Curve start point (parent right-center).
    pub start: Vec2,
    /// First control point.
    pub control1: Vec2,
    /// Second control point.
    pub control2: Vec2,
    /// Curve end point (child left-center).
    pub end: Vec2,
}

impl BranchEdge {
    /// Evaluates the cubic Bezier at `t` in `[0, 1]`.
    pub fn point_at(&self, t: f64) -> Vec2 {
        let t = t.clamp(0.0, 1.0);
        let mt = 1.0 - t;
        self.start * (mt * mt * mt)
            + self.control1 * (3.0 * mt * mt * t)
            + self.control2 * (3.0 * mt * t * t)
            + self.end * (t * t * t)
    }

    /// Tight bounding rectangle of the curve.
    pub fn bounds(&self) -> Rect {
        let mut min = Vec2::new(self.start.x.min(self.end.x), self.start.y.min(self.end.y));
        let mut max = Vec2::new(self.start.x.max(self.end.x), self.start.y.max(self.end.y));

        for t in derivative_roots(self.start.x, self.control1.x, self.control2.x, self.end.x)
            .into_iter()
            .chain(derivative_roots(
                self.start.y,
                self.control1.y,
                self.control2.y,
                self.end.y,
            ))
            .flatten()
        {
            let point = self.point_at(t);
            min = Vec2::new(min.x.min(point.x), min.y.min(point.y));
            max = Vec2::new(max.x.max(point.x), max.y.max(point.y));
        }
        Rect::new(min, max)
    }
}

fn derivative_roots(p0: f64, p1: f64, p2: f64, p3: f64) -> [Option<f64>; 2] {
    // B'(t)/3 = alpha*t^2 + beta*t + gamma.
    let alpha = p3 - 3.0 * p2 + 3.0 * p1 - p0;
    let beta = 2.0 * (p2 - 2.0 * p1 + p0);
    let gamma = p1 - p0;
    let epsilon = 1e-12;

    let mut roots = [None, None];
    if alpha.abs() <= epsilon {
        if beta.abs() > epsilon {
            let root = -gamma / beta;
            if root > 0.0 && root < 1.0 {
                roots[0] = Some(root);
            }
        }
        return roots;
    }

    let discriminant = beta * beta - 4.0 * alpha * gamma;
    if discriminant < 0.0 {
        return roots;
    }
    let sqrt = discriminant.sqrt();
    let mut count = 0usize;
    for root in [
        (-beta + sqrt) / (2.0 * alpha),
        (-beta - sqrt) / (2.0 * alpha),
    ] {
        if root > 0.0 && root < 1.0 && root.is_finite() {
            roots[count] = Some(root);
            count += 1;
        }
    }
    roots
}

/// Result of a world-space frustum culling query.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CulledBranchTree {
    /// Indices of intersecting nodes, in deterministic layout order.
    pub nodes: Vec<u32>,
    /// Indices of intersecting edges, in deterministic layout order.
    pub edges: Vec<u32>,
}

/// Deterministic left-to-right branching-tree layout.
#[derive(Debug, Clone, PartialEq)]
pub struct BranchTreeLayout {
    /// World-space bounds enclosing every node and edge.
    pub bounds: Rect,
    /// Nodes in deterministic parent-before-child order.
    pub nodes: Vec<BranchNode>,
    /// Edges in deterministic child order (one per non-root node).
    pub edges: Vec<BranchEdge>,
    /// Flattened child-index storage; see [`BranchNode::first_child`].
    pub children: Vec<u32>,
    /// Whether this layout used matched-only collapse.
    pub matched_only: bool,
    /// Effective per-directory visible-child cap.
    pub max_visible_children: usize,
}

impl BranchTreeLayout {
    /// Builds a deterministic layout for `catalog` and its current hit overlay.
    pub fn build(
        catalog: &CatalogSnapshot,
        overlay: &HitOverlay,
        symbols: &[BranchSymbol],
        options: &BranchTreeOptions,
    ) -> Self {
        Builder::new(catalog, overlay, symbols, options).finish()
    }

    /// Workspace root node.
    pub fn root(&self) -> &BranchNode {
        &self.nodes[0]
    }

    /// Number of laid-out nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of deterministic Bezier edges.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Returns a node by index.
    pub fn node(&self, index: u32) -> &BranchNode {
        &self.nodes[index as usize]
    }

    /// Returns a node's child indices.
    pub fn child_indices(&self, index: u32) -> &[u32] {
        let node = &self.nodes[index as usize];
        let start = node.first_child as usize;
        let end = start + node.child_count as usize;
        &self.children[start..end]
    }

    /// Returns an edge by index.
    pub fn edge(&self, index: u32) -> &BranchEdge {
        &self.edges[index as usize]
    }

    /// Returns the `+N more` pill belonging to `dir_idx`, if present.
    pub fn more_for_dir(&self, dir_idx: u32) -> Option<u32> {
        self.nodes.iter().position(|node| {
            matches!(node.kind, BranchNodeKind::More { dir_idx: candidate } if candidate == dir_idx)
        })
        .map(|index| index as u32)
    }

    /// Sum of all aggregate pill counts in the layout.
    pub fn pill_total(&self) -> u32 {
        self.nodes
            .iter()
            .fold(0u32, |total, node| total.saturating_add(node.pill))
    }

    /// World-space frustum culling: returns exactly the node and edge indices
    /// whose world bounds intersect the viewport.
    pub fn cull(&self, frustum: &Frustum) -> CulledBranchTree {
        CulledBranchTree {
            nodes: self
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(index, node)| {
                    frustum.intersects_rect(&node.rect).then_some(index as u32)
                })
                .collect(),
            edges: self
                .edges
                .iter()
                .enumerate()
                .filter_map(|(index, edge)| {
                    frustum
                        .intersects_rect(&edge.bounds())
                        .then_some(index as u32)
                })
                .collect(),
        }
    }

    /// Frustum culling from a shared [`Camera`].
    pub fn cull_with_camera(&self, camera: &Camera) -> CulledBranchTree {
        self.cull(&camera.frustum())
    }

    /// LOD text-elision decision: labels are visible only at
    /// `zoom >= 0.35` (D-14).
    pub fn labels_visible(&self, camera: &Camera) -> bool {
        camera.labels_visible()
    }

    /// Half-open point hit-test over node rectangles. A point on a shared
    /// boundary resolves deterministically to exactly one node.
    pub fn hit_test(&self, point: Vec2) -> Option<u32> {
        if !self.bounds.contains(point) {
            return None;
        }
        let mut fallback = None;
        for (index, node) in self.nodes.iter().enumerate() {
            if node.rect.contains_half_open(point) {
                return Some(index as u32);
            }
            if node.rect.contains(point) && fallback.is_none() {
                fallback = Some(index as u32);
            }
        }
        fallback
    }
}

#[derive(Debug)]
struct DirStats {
    total: u32,
    retained: u32,
    retained_dirs: Vec<u32>,
    retained_files: Vec<u32>,
}

#[derive(Debug)]
struct ChainInfo {
    start_dir: u32,
    end_dir: u32,
    chain_len: u32,
    label: String,
    hit_count: u32,
    pill: u32,
}

#[derive(Debug)]
enum PendingBranch {
    Dir(ChainInfo),
    File {
        file_idx: u32,
        label: String,
        hit_count: u32,
    },
}

impl PendingBranch {
    fn hit_count(&self) -> u32 {
        match self {
            Self::Dir(info) => info.hit_count,
            Self::File { hit_count, .. } => *hit_count,
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::Dir(info) => &info.label,
            Self::File { label, .. } => label,
        }
    }

    fn key(&self) -> u32 {
        match self {
            Self::Dir(info) => info.start_dir,
            Self::File { file_idx, .. } => *file_idx,
        }
    }

    fn sort_rank(&self) -> u8 {
        match self {
            Self::Dir(_) => 2,
            Self::File { .. } => 3,
        }
    }
}

fn pending_branch_order(left: &PendingBranch, right: &PendingBranch) -> std::cmp::Ordering {
    right
        .hit_count()
        .cmp(&left.hit_count())
        .then_with(|| left.label().cmp(right.label()))
        .then_with(|| left.sort_rank().cmp(&right.sort_rank()))
        .then_with(|| left.key().cmp(&right.key()))
}

struct Builder<'a> {
    catalog: &'a CatalogSnapshot,
    overlay: &'a HitOverlay,
    symbols: &'a [BranchSymbol],
    options: &'a BranchTreeOptions,
    dir_file_starts: Vec<u32>,
    dir_file_indices: Vec<u32>,
    symbols_by_file: HashMap<i64, Vec<u32>>,
    nodes: Vec<BranchNode>,
    children: Vec<u32>,
}

impl<'a> Builder<'a> {
    fn new(
        catalog: &'a CatalogSnapshot,
        overlay: &'a HitOverlay,
        symbols: &'a [BranchSymbol],
        options: &'a BranchTreeOptions,
    ) -> Self {
        let dir_count = catalog.dir_count();
        let mut dir_file_starts = vec![0u32; dir_count + 1];
        for file in &catalog.files {
            let slot = file.dir_idx as usize + 1;
            dir_file_starts[slot] = dir_file_starts[slot].saturating_add(1);
        }
        for index in 1..dir_file_starts.len() {
            dir_file_starts[index] =
                dir_file_starts[index].saturating_add(dir_file_starts[index - 1]);
        }
        let mut cursor = dir_file_starts.clone();
        let mut dir_file_indices = vec![0u32; catalog.files.len()];
        for (file_index, file) in catalog.files.iter().enumerate() {
            let slot = file.dir_idx as usize;
            let position = cursor[slot] as usize;
            dir_file_indices[position] = file_index as u32;
            cursor[slot] = cursor[slot].saturating_add(1);
        }

        let mut symbols_by_file: HashMap<i64, Vec<u32>> = HashMap::new();
        if options.show_symbols {
            for (index, symbol) in symbols.iter().enumerate() {
                symbols_by_file
                    .entry(symbol.file_id)
                    .or_default()
                    .push(index as u32);
            }
            for indices in symbols_by_file.values_mut() {
                indices.sort_by(|left, right| {
                    let left_symbol = &symbols[*left as usize];
                    let right_symbol = &symbols[*right as usize];
                    left_symbol
                        .line
                        .cmp(&right_symbol.line)
                        .then_with(|| left_symbol.label.cmp(&right_symbol.label))
                        .then_with(|| left.cmp(right))
                });
            }
        }

        let nodes = vec![BranchNode {
            parent: None,
            depth: 0,
            kind: BranchNodeKind::Workspace,
            label: "Workspace".to_owned(),
            hit_count: overlay.total_hits(),
            pill: 0,
            hidden_count: 0,
            first_child: 0,
            child_count: 0,
            rect: Rect::ZERO,
        }];

        Self {
            catalog,
            overlay,
            symbols,
            options,
            dir_file_starts,
            dir_file_indices,
            symbols_by_file,
            nodes,
            children: Vec::new(),
        }
    }

    fn finish(mut self) -> BranchTreeLayout {
        let mut index = 0usize;
        while index < self.nodes.len() {
            let node_index = index as u32;
            index += 1;
            let kind = self.nodes[node_index as usize].kind;
            let depth = self.nodes[node_index as usize].depth + 1;
            let mut created = Vec::new();
            match kind {
                BranchNodeKind::Workspace => self.build_workspace(node_index, depth, &mut created),
                BranchNodeKind::Repo { repo_idx } => {
                    self.build_repo(node_index, depth, repo_idx, &mut created);
                }
                BranchNodeKind::Dir { end_dir, .. } => {
                    self.emit_dir_children(node_index, depth, end_dir, &mut created);
                }
                BranchNodeKind::File { file_idx } => {
                    self.emit_file_symbols(node_index, depth, file_idx, &mut created);
                }
                BranchNodeKind::Symbol { .. } | BranchNodeKind::More { .. } => {}
            }

            let first_child = self.children.len() as u32;
            self.children.extend_from_slice(&created);
            self.nodes[node_index as usize].first_child = first_child;
            self.nodes[node_index as usize].child_count = created.len() as u32;
        }

        self.assign_geometry()
    }

    fn add_node(
        &mut self,
        parent: u32,
        depth: u32,
        kind: BranchNodeKind,
        label: String,
        hit_count: u32,
    ) -> u32 {
        let index = self.nodes.len() as u32;
        self.nodes.push(BranchNode {
            parent: Some(parent),
            depth,
            kind,
            label,
            hit_count,
            pill: 0,
            hidden_count: 0,
            first_child: 0,
            child_count: 0,
            rect: Rect::ZERO,
        });
        index
    }

    fn build_workspace(&mut self, node_index: u32, depth: u32, created: &mut Vec<u32>) {
        let mut retained_repos = 0u32;
        for repo_idx in 0..self.catalog.repo_count() as u32 {
            let hit_count = self.overlay.repo_count(self.catalog, repo_idx);
            if self.options.matched_only && hit_count == 0 {
                continue;
            }
            retained_repos += 1;
            let label = self.catalog.repo(repo_idx).name.clone();
            let child = self.add_node(
                node_index,
                depth,
                BranchNodeKind::Repo { repo_idx },
                label,
                hit_count,
            );
            created.push(child);
        }
        self.nodes[node_index as usize].pill =
            (self.catalog.repo_count() as u32).saturating_sub(retained_repos);
    }

    fn build_repo(&mut self, node_index: u32, depth: u32, repo_idx: u32, created: &mut Vec<u32>) {
        let Some(root_dir) = self.catalog.repo_root_dir(repo_idx) else {
            return;
        };
        let stats = self.dir_stats(root_dir);
        self.nodes[node_index as usize].pill = stats.total.saturating_sub(stats.retained);
        self.emit_dir_children(node_index, depth, root_dir, created);
    }

    fn emit_dir_children(&mut self, parent: u32, depth: u32, dir_idx: u32, created: &mut Vec<u32>) {
        let mut pending = self.collect_pending_children(dir_idx);

        let mut hidden = 0usize;
        if !self.options.matched_only
            && !self.options.is_expanded(dir_idx)
            && pending.len() > self.options.max_visible_children
        {
            hidden = pending.len() - self.options.max_visible_children;
            // Only a top-K prefix is needed. Partitioning is O(n) and keeps
            // the flat-directory cap well inside PS-02's budget; the small
            // visible prefix is then sorted for deterministic display order.
            pending.select_nth_unstable_by(self.options.max_visible_children, pending_branch_order);
            pending.truncate(self.options.max_visible_children);
        }
        pending.sort_by(pending_branch_order);

        for branch in pending {
            match branch {
                PendingBranch::Dir(info) => {
                    let kind = BranchNodeKind::Dir {
                        start_dir: info.start_dir,
                        end_dir: info.end_dir,
                        chain_len: info.chain_len,
                    };
                    let child = self.add_node(parent, depth, kind, info.label, info.hit_count);
                    self.nodes[child as usize].pill = info.pill;
                    created.push(child);
                }
                PendingBranch::File {
                    file_idx,
                    label,
                    hit_count,
                } => {
                    let child = self.add_node(
                        parent,
                        depth,
                        BranchNodeKind::File { file_idx },
                        label,
                        hit_count,
                    );
                    created.push(child);
                }
            }
        }

        if hidden > 0 {
            let child = self.add_node(
                parent,
                depth,
                BranchNodeKind::More { dir_idx },
                format!("+{hidden} more"),
                0,
            );
            self.nodes[child as usize].hidden_count = hidden as u32;
            created.push(child);
        }
    }

    fn emit_file_symbols(
        &mut self,
        parent: u32,
        depth: u32,
        file_idx: u32,
        created: &mut Vec<u32>,
    ) {
        if !self.options.show_symbols {
            return;
        }
        let file_id = self.catalog.files[file_idx as usize].file_id;
        let Some(indices) = self.symbols_by_file.get(&file_id) else {
            return;
        };
        let indices = indices.clone();
        for symbol_index in indices {
            let label = self.symbols[symbol_index as usize].label.clone();
            let child = self.add_node(
                parent,
                depth,
                BranchNodeKind::Symbol {
                    file_idx,
                    symbol_index,
                },
                label,
                0,
            );
            created.push(child);
        }
    }

    fn collect_pending_children(&self, dir_idx: u32) -> Vec<PendingBranch> {
        let stats = self.dir_stats(dir_idx);
        let mut pending = Vec::with_capacity(
            stats
                .retained_dirs
                .len()
                .saturating_add(stats.retained_files.len()),
        );
        for child_dir in stats.retained_dirs {
            pending.push(PendingBranch::Dir(self.compress_dir_chain(child_dir)));
        }
        for file_idx in stats.retained_files {
            let path = self.catalog.file_path_at(file_idx);
            let label = path.rsplit('/').next().unwrap_or(path).to_owned();
            let hit_count = self.overlay.file_count_at(file_idx as usize);
            pending.push(PendingBranch::File {
                file_idx,
                label,
                hit_count,
            });
        }
        pending
    }

    fn dir_stats(&self, dir_idx: u32) -> DirStats {
        let dir = self.catalog.dir(dir_idx);
        let total = dir.child_count.saturating_add(dir.direct_file_count);
        let mut retained_dirs = Vec::new();
        for child in self.catalog.dir_children(dir_idx) {
            if !self.options.matched_only || self.overlay.dir_count_at(child as usize) > 0 {
                retained_dirs.push(child);
            }
        }
        let mut retained_files = Vec::new();
        for file_idx in self.direct_file_indices(dir_idx) {
            if !self.options.matched_only || self.overlay.file_count_at(*file_idx as usize) > 0 {
                retained_files.push(*file_idx);
            }
        }
        let retained = (retained_dirs.len() as u32).saturating_add(retained_files.len() as u32);
        DirStats {
            total,
            retained,
            retained_dirs,
            retained_files,
        }
    }

    fn direct_file_indices(&self, dir_idx: u32) -> &[u32] {
        let start = self.dir_file_starts[dir_idx as usize] as usize;
        let end = self.dir_file_starts[dir_idx as usize + 1] as usize;
        &self.dir_file_indices[start..end]
    }

    fn compress_dir_chain(&self, start_dir: u32) -> ChainInfo {
        let mut chain = Vec::new();
        let mut current = start_dir;
        let mut pill = 0u32;

        loop {
            let stats = self.dir_stats(current);
            pill = pill.saturating_add(stats.total.saturating_sub(stats.retained));
            chain.push(current);

            if stats.retained_files.is_empty() && stats.retained_dirs.len() == 1 {
                current = stats.retained_dirs[0];
            } else {
                break;
            }
        }

        let end_dir = *chain.last().expect("compression chain is non-empty");
        let label = chain
            .iter()
            .map(|dir_idx| self.catalog.dir_name_at(*dir_idx))
            .collect::<Vec<_>>()
            .join("/");
        let hit_count = self.overlay.dir_count_at(end_dir as usize);
        ChainInfo {
            start_dir,
            end_dir,
            chain_len: chain.len() as u32,
            label,
            hit_count,
            pill,
        }
    }

    fn assign_geometry(mut self) -> BranchTreeLayout {
        let count = self.nodes.len();
        let mut subtree_height = vec![NODE_HEIGHT; count];

        for index in (0..count).rev() {
            let node = &self.nodes[index];
            let child_count = node.child_count as usize;
            if child_count == 0 {
                subtree_height[index] = NODE_HEIGHT;
                continue;
            }
            let first = node.first_child as usize;
            let mut total = 0.0;
            for (offset, child) in self.children[first..first + child_count].iter().enumerate() {
                if offset > 0 {
                    total += VERTICAL_GAP;
                }
                total += subtree_height[*child as usize];
            }
            subtree_height[index] = NODE_HEIGHT.max(total);
        }

        let mut span_top = vec![0.0f64; count];
        span_top[0] = LAYOUT_MARGIN;

        for index in 0..count {
            let depth = self.nodes[index].depth as f64;
            let x = LAYOUT_MARGIN + depth * (NODE_WIDTH + HORIZONTAL_GAP);
            let span = subtree_height[index];
            let y = span_top[index] + (span - NODE_HEIGHT) * 0.5;
            self.nodes[index].rect =
                Rect::from_min_size(Vec2::new(x, y), Vec2::new(NODE_WIDTH, NODE_HEIGHT));

            let node = &self.nodes[index];
            let child_count = node.child_count as usize;
            if child_count == 0 {
                continue;
            }
            let first = node.first_child as usize;
            let children_total = self.children[first..first + child_count]
                .iter()
                .enumerate()
                .fold(0.0, |total, (offset, child)| {
                    total
                        + if offset > 0 { VERTICAL_GAP } else { 0.0 }
                        + subtree_height[*child as usize]
                });
            let mut cursor = span_top[index] + (span - children_total) * 0.5;
            for child in &self.children[first..first + child_count] {
                span_top[*child as usize] = cursor;
                cursor += subtree_height[*child as usize] + VERTICAL_GAP;
            }
        }

        let mut edges = Vec::with_capacity(count.saturating_sub(1));
        for (index, node) in self.nodes.iter().enumerate() {
            let Some(parent_index) = node.parent else {
                continue;
            };
            let parent = &self.nodes[parent_index as usize];
            let start = Vec2::new(parent.rect.max.x, parent.rect.center().y);
            let end = Vec2::new(node.rect.min.x, node.rect.center().y);
            let control_offset = Vec2::new(HORIZONTAL_GAP * 0.5, 0.0);
            edges.push(BranchEdge {
                parent: parent_index,
                child: index as u32,
                start,
                control1: start + control_offset,
                control2: end - control_offset,
                end,
            });
        }

        let bounds = self
            .nodes
            .iter()
            .map(|node| node.rect)
            .reduce(|accumulated, rect| accumulated.union(&rect))
            .map(|bounds| bounds.expand(LAYOUT_MARGIN))
            .unwrap_or(Rect::ZERO);

        BranchTreeLayout {
            bounds,
            nodes: self.nodes,
            edges,
            children: self.children,
            matched_only: self.options.matched_only,
            max_visible_children: self.options.max_visible_children,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, path::PathBuf, time::Instant};

    use reposearch::{
        db::{FileMeta as DbFileMeta, WorkspaceCatalog},
        repo::RepoRecord,
        search::SearchHit,
    };

    use super::*;
    use crate::catalog::CatalogSnapshot;
    use crate::treemap::{TreemapItem, TreemapLayout};

    fn repo_record(id: i64, name: &str) -> RepoRecord {
        RepoRecord {
            id,
            name: name.to_owned(),
            root_path: PathBuf::from(format!("/repos/{name}")),
            root_dev: 100 + id,
            root_ino: 200 + id,
            created_at: 1,
            last_indexed_at: Some(2),
            last_index_status: "ok".to_owned(),
            file_count: 0,
            chunk_count: 0,
        }
    }

    fn db_file(id: i64, rel_path: &str) -> DbFileMeta {
        DbFileMeta {
            file_id: id,
            rel_path: rel_path.to_owned(),
            ext: rel_path
                .rsplit_once('.')
                .map_or("rs", |(_, ext)| ext)
                .to_owned(),
            size_bytes: 1_000 + id as u64,
            mtime_ns: id * 10,
        }
    }

    fn workspace(repos: Vec<(RepoRecord, Vec<DbFileMeta>)>) -> WorkspaceCatalog {
        let mut files_by_repo = HashMap::new();
        let mut records = Vec::new();
        for (repo, files) in repos {
            records.push(repo.clone());
            files_by_repo.insert(repo.id, files);
        }
        WorkspaceCatalog {
            repos: records,
            files_by_repo,
            data_version: 1,
        }
    }

    fn hit(repo_id: i64, file_id: i64, rel_path: &str) -> SearchHit {
        SearchHit {
            repo_id,
            repo_name: String::new(),
            file_id,
            chunk_id: 1,
            chunk_seq: 0,
            rel_path: rel_path.to_owned(),
            ext: "rs".to_owned(),
            line: 1,
            end_line: 1,
            column: 1,
            byte_offset: 0,
            local_byte_offset: 0,
            match_byte_len: 1,
            score: 0.0,
        }
    }

    fn build_layout(
        catalog: &CatalogSnapshot,
        hits: &[SearchHit],
        options: &BranchTreeOptions,
        symbols: &[BranchSymbol],
    ) -> BranchTreeLayout {
        let mut overlay = HitOverlay::new();
        overlay.apply_hits(catalog, hits);
        BranchTreeLayout::build(catalog, &overlay, symbols, options)
    }

    fn dir_nodes(layout: &BranchTreeLayout) -> Vec<&BranchNode> {
        layout
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, BranchNodeKind::Dir { .. }))
            .collect()
    }

    fn file_nodes(layout: &BranchTreeLayout) -> Vec<&BranchNode> {
        layout
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, BranchNodeKind::File { .. }))
            .collect()
    }

    fn find_repo(layout: &BranchTreeLayout, repo_idx: u32) -> &BranchNode {
        layout
            .nodes
            .iter()
            .find(|node| matches!(node.kind, BranchNodeKind::Repo { repo_idx: index } if index == repo_idx))
            .expect("repo node")
    }

    fn find_dir_label<'a>(layout: &'a BranchTreeLayout, label: &str) -> &'a BranchNode {
        layout
            .nodes
            .iter()
            .find(|node| matches!(node.kind, BranchNodeKind::Dir { .. }) && node.label == label)
            .unwrap_or_else(|| panic!("missing directory {label}"))
    }

    #[test]
    fn ft17_single_child_chains_of_depth_2_3_and_10_compress() {
        for depth in [2usize, 3, 10] {
            let path = format!(
                "{}/file.rs",
                (0..depth)
                    .map(|index| format!("d{index}"))
                    .collect::<Vec<_>>()
                    .join("/")
            );
            let catalog = CatalogSnapshot::build(&workspace(vec![(
                repo_record(1, "alpha"),
                vec![db_file(1, &path)],
            )]));
            let options = BranchTreeOptions::default().with_matched_only(false);
            let layout = build_layout(&catalog, &[], &options, &[]);

            let dirs = dir_nodes(&layout);
            assert_eq!(dirs.len(), 1, "depth {depth} should form one chain");
            let expected_label = (0..depth)
                .map(|index| format!("d{index}"))
                .collect::<Vec<_>>()
                .join("/");
            assert_eq!(dirs[0].label, expected_label);
            assert!(matches!(
                dirs[0].kind,
                BranchNodeKind::Dir { chain_len, .. } if chain_len as usize == depth
            ));
            assert_eq!(file_nodes(&layout).len(), 1);
            assert_eq!(layout.node_count(), 4, "workspace + repo + chain + file");
        }
    }

    #[test]
    fn ft17_directory_with_multiple_children_never_collapses() {
        let catalog = CatalogSnapshot::build(&workspace(vec![(
            repo_record(1, "alpha"),
            vec![db_file(1, "branch/one/x.rs"), db_file(2, "branch/two/y.rs")],
        )]));
        let options = BranchTreeOptions::default().with_matched_only(false);
        let layout = build_layout(&catalog, &[], &options, &[]);

        let branch = find_dir_label(&layout, "branch");
        assert!(matches!(
            branch.kind,
            BranchNodeKind::Dir { chain_len: 1, .. }
        ));
        let branch_index = layout
            .nodes
            .iter()
            .position(|node| std::ptr::eq(node, branch))
            .expect("branch index") as u32;
        assert_eq!(layout.child_indices(branch_index).len(), 2);

        // The same directory with two *matched* children also stays branched
        // in the matched-only (default) code path.
        let hits = vec![hit(1, 1, "branch/one/x.rs"), hit(1, 2, "branch/two/y.rs")];
        let matched_layout = build_layout(&catalog, &hits, &BranchTreeOptions::default(), &[]);
        let matched_branch = find_dir_label(&matched_layout, "branch");
        assert!(matches!(
            matched_branch.kind,
            BranchNodeKind::Dir { chain_len: 1, .. }
        ));
        let matched_branch_index = matched_layout
            .nodes
            .iter()
            .position(|node| std::ptr::eq(node, matched_branch))
            .expect("branch index") as u32;
        assert_eq!(matched_layout.child_indices(matched_branch_index).len(), 2);
    }

    #[test]
    fn ft18_matched_only_pills_are_exact_at_compression_boundaries() {
        let catalog = CatalogSnapshot::build(&workspace(vec![
            (
                repo_record(1, "alpha"),
                vec![
                    db_file(1, "README.md"),
                    db_file(2, "src/a/deep/leaf.rs"),
                    db_file(3, "src/a/deep/other.rs"),
                    db_file(4, "src/b/two.rs"),
                    db_file(5, "src/c/three.rs"),
                ],
            ),
            (repo_record(2, "beta"), vec![db_file(6, "only.rs")]),
        ]));
        let hits = vec![hit(1, 2, "src/a/deep/leaf.rs")];
        let options = BranchTreeOptions::default();
        let mut overlay = HitOverlay::new();
        overlay.apply_hits(&catalog, &hits);
        let layout = BranchTreeLayout::build(&catalog, &overlay, &[], &options);

        let workspace_node = layout.root();
        assert_eq!(workspace_node.pill, 1, "beta is hidden");
        let repo = find_repo(&layout, 0);
        assert_eq!(repo.pill, 1, "README.md is hidden");
        let compound = find_dir_label(&layout, "src/a/deep");
        assert!(matches!(
            compound.kind,
            BranchNodeKind::Dir { chain_len: 3, .. }
        ));
        assert_eq!(compound.pill, 3, "src hides b+c, deep hides other.rs");
        assert_eq!(file_nodes(&layout).len(), 1);
        assert_eq!(file_nodes(&layout)[0].label, "leaf.rs");
        assert!(layout.more_for_dir(0).is_none());
        assert_eq!(layout.pill_total(), 5);

        // The aggregate equals the independent immediate-sibling formula.
        assert_eq!(
            workspace_node.pill,
            expected_workspace_pill(&catalog, &overlay, true)
        );
    }

    fn expected_workspace_pill(
        catalog: &CatalogSnapshot,
        overlay: &HitOverlay,
        matched_only: bool,
    ) -> u32 {
        let mut retained = 0u32;
        for repo_idx in 0..catalog.repo_count() as u32 {
            if !matched_only || overlay.repo_count(catalog, repo_idx) > 0 {
                retained += 1;
            }
        }
        (catalog.repo_count() as u32).saturating_sub(retained)
    }

    #[test]
    fn ft18_pills_on_w1_matched_only_match_the_sibling_formula() {
        let mut repos = Vec::new();
        for repo_index in 0..8i64 {
            let mut files = Vec::new();
            for file_index in 0..1_250i64 {
                let dir = file_index % 100;
                files.push(db_file(
                    repo_index * 1_250 + file_index + 1,
                    &format!("src/module{dir:03}/file{file_index:05}.rs"),
                ));
            }
            repos.push((
                repo_record(repo_index + 1, &format!("repo{repo_index}")),
                files,
            ));
        }
        let catalog = CatalogSnapshot::build(&workspace(repos));
        assert_eq!(catalog.file_count(), 10_000);

        let hits: Vec<SearchHit> = (0..500usize)
            .map(|index| {
                let file = &catalog.files[index * 17 % catalog.files.len()];
                let repo_id = catalog.repos[file.repo_idx as usize].repo_id;
                hit(repo_id, file.file_id, catalog.file_path(file))
            })
            .collect();
        let options = BranchTreeOptions::default();
        let mut overlay = HitOverlay::new();
        overlay.apply_hits(&catalog, &hits);
        let layout = BranchTreeLayout::build(&catalog, &overlay, &[], &options);

        let expected_workspace = expected_workspace_pill(&catalog, &overlay, true);
        assert_eq!(layout.root().pill, expected_workspace);

        for node in &layout.nodes {
            match node.kind {
                BranchNodeKind::Repo { repo_idx } => {
                    let root_dir = catalog.repo_root_dir(repo_idx).expect("root");
                    assert_eq!(
                        node.pill,
                        expected_dir_pill(&catalog, &overlay, root_dir, root_dir)
                    );
                }
                BranchNodeKind::Dir {
                    start_dir, end_dir, ..
                } => {
                    assert_eq!(
                        node.pill,
                        expected_dir_pill(&catalog, &overlay, start_dir, end_dir),
                        "pill mismatch on {:?}",
                        node.label
                    );
                }
                _ => {}
            }
            if let BranchNodeKind::More { .. } = node.kind {
                panic!("matched-only ON must not emit child-cap pills");
            }
        }

        assert!(layout.pill_total() > 0, "fixture must hide some siblings");

        // Exact, independently-counted aggregate for the whole fixture:
        // each visible container counts its hidden immediate siblings once.
        let independently_counted: u32 = layout
            .nodes
            .iter()
            .filter_map(|node| match node.kind {
                BranchNodeKind::Repo { repo_idx } => {
                    let root = catalog.repo_root_dir(repo_idx).expect("root");
                    Some(expected_dir_pill(&catalog, &overlay, root, root))
                }
                BranchNodeKind::Dir {
                    start_dir, end_dir, ..
                } => Some(expected_dir_pill(&catalog, &overlay, start_dir, end_dir)),
                _ => None,
            })
            .fold(layout.root().pill, u32::saturating_add);
        assert_eq!(layout.pill_total(), independently_counted);
    }

    fn expected_dir_pill(
        catalog: &CatalogSnapshot,
        overlay: &HitOverlay,
        start_dir: u32,
        end_dir: u32,
    ) -> u32 {
        let mut current = start_dir;
        let mut pill = 0u32;
        loop {
            let dir = catalog.dir(current);
            let total = dir.child_count.saturating_add(dir.direct_file_count);
            let retained_dirs = catalog
                .dir_children(current)
                .filter(|child| overlay.dir_count_at(*child as usize) > 0)
                .count() as u32;
            let retained_files = direct_file_indices_for_tests(catalog, current)
                .iter()
                .filter(|file| overlay.file_count_at(**file as usize) > 0)
                .count() as u32;
            let retained = retained_dirs.saturating_add(retained_files);
            pill = pill.saturating_add(total.saturating_sub(retained));
            if current == end_dir {
                break;
            }
            let mut next = None;
            for child in catalog.dir_children(current) {
                if overlay.dir_count_at(child as usize) > 0 {
                    assert!(next.is_none(), "compressed chain must be single-child");
                    next = Some(child);
                }
            }
            current = next.expect("compressed chain must continue");
        }
        pill
    }

    fn direct_file_indices_for_tests(catalog: &CatalogSnapshot, dir_idx: u32) -> Vec<u32> {
        catalog
            .files
            .iter()
            .enumerate()
            .filter(|(_, file)| file.dir_idx == dir_idx)
            .map(|(index, _)| index as u32)
            .collect()
    }

    #[test]
    fn ft19_full_tree_off_caps_64_children_with_working_drill_down() {
        let files: Vec<DbFileMeta> = (0..100)
            .map(|index| db_file(index + 1, &format!("flat/file{index:03}.rs")))
            .collect();
        let catalog = CatalogSnapshot::build(&workspace(vec![(repo_record(1, "alpha"), files)]));

        // Matched-only ON path: 100 matched files are shown uncapped.
        let hits: Vec<SearchHit> = (0..100)
            .map(|index| hit(1, index + 1, &format!("flat/file{index:03}.rs")))
            .collect();
        let matched_layout = build_layout(&catalog, &hits, &BranchTreeOptions::default(), &[]);
        let matched_flat = find_dir_label(&matched_layout, "flat");
        let matched_flat_index = matched_layout
            .nodes
            .iter()
            .position(|node| std::ptr::eq(node, matched_flat))
            .expect("index") as u32;
        assert_eq!(matched_layout.child_indices(matched_flat_index).len(), 100);
        assert!(matched_layout
            .more_for_dir(dir_index(&catalog, 0, "flat"))
            .is_none());

        // Full-tree OFF path: exactly 64 visible children plus one pill.
        let mut options = BranchTreeOptions::default().with_matched_only(false);
        let layout = build_layout(&catalog, &hits, &options, &[]);
        let flat_dir_idx = dir_index(&catalog, 0, "flat");
        let flat = find_dir_label(&layout, "flat");
        let flat_node_index = layout
            .nodes
            .iter()
            .position(|node| std::ptr::eq(node, flat))
            .expect("index") as u32;
        let children = layout.child_indices(flat_node_index);
        assert_eq!(children.len(), 65, "64 rows plus the +N more pill");
        let more_index = layout.more_for_dir(flat_dir_idx).expect("more pill");
        let more = layout.node(more_index);
        assert!(more.is_more());
        assert_eq!(more.hidden_count, 36);
        assert_eq!(more.label, "+36 more");
        assert_eq!(more.depth, flat.depth + 1);

        // Clicking the pill expands that directory and reveals the rest.
        options.expand_dir(flat_dir_idx);
        let expanded = build_layout(&catalog, &hits, &options, &[]);
        let expanded_flat = find_dir_label(&expanded, "flat");
        let expanded_index = expanded
            .nodes
            .iter()
            .position(|node| std::ptr::eq(node, expanded_flat))
            .expect("index") as u32;
        assert_eq!(expanded.child_indices(expanded_index).len(), 100);
        assert!(expanded.more_for_dir(flat_dir_idx).is_none());
        assert_eq!(file_nodes(&expanded).len(), 100);
    }

    fn dir_index(catalog: &CatalogSnapshot, repo_idx: u32, rel_path: &str) -> u32 {
        let mut current = catalog.repo_root_dir(repo_idx).expect("root");
        for component in rel_path.split('/').filter(|part| !part.is_empty()) {
            current = catalog
                .dir_children(current)
                .find(|child| catalog.dir_name_at(*child) == component)
                .unwrap_or_else(|| panic!("missing directory {component}"));
        }
        current
    }

    #[test]
    fn ft17_structure_includes_symbols_and_deterministic_edges() {
        let catalog = CatalogSnapshot::build(&workspace(vec![(
            repo_record(1, "alpha"),
            vec![db_file(10, "src/lib.rs"), db_file(11, "src/other.rs")],
        )]));
        let hits = vec![hit(1, 10, "src/lib.rs")];
        let symbols = vec![
            BranchSymbol::new(10, "second", 20),
            BranchSymbol::new(10, "first", 4),
            BranchSymbol::new(11, "hidden", 1),
        ];
        let options = BranchTreeOptions::default();
        let first = build_layout(&catalog, &hits, &options, &symbols);
        let second = build_layout(&catalog, &hits, &options, &symbols);
        assert_eq!(first, second);
        assert_eq!(first.edges, second.edges);

        let labels: Vec<&str> = first
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, BranchNodeKind::Symbol { .. }))
            .map(|node| node.label.as_str())
            .collect();
        assert_eq!(labels, vec!["first", "second"]);
        for edge in &first.edges {
            assert_eq!(edge, second.edge(edge_index(&second, edge.child)));
            assert!(edge.start.x < edge.end.x);
            assert!(edge.bounds().is_finite());
        }
    }

    fn edge_index(layout: &BranchTreeLayout, child: u32) -> u32 {
        layout
            .edges
            .iter()
            .position(|edge| edge.child == child)
            .expect("edge for child") as u32
    }

    #[test]
    fn ft21_frustum_returns_exactly_intersecting_nodes_and_edges() {
        let catalog = CatalogSnapshot::build(&workspace(vec![(
            repo_record(1, "alpha"),
            vec![
                db_file(1, "dir/a.rs"),
                db_file(2, "dir/b.rs"),
                db_file(3, "dir/c.rs"),
                db_file(4, "dir/d.rs"),
            ],
        )]));
        let options = BranchTreeOptions::default().with_matched_only(false);
        let layout = build_layout(&catalog, &[], &options, &[]);

        let viewport = Rect::from_min_size(Vec2::ZERO, Vec2::new(520.0, 200.0));
        let mut camera = Camera::new(viewport);
        camera.set_center(Vec2::new(260.0, 100.0));
        camera.set_zoom(1.0);
        let frustum = camera.frustum();
        let culled = layout.cull(&frustum);
        assert_eq!(culled, layout.cull_with_camera(&camera));

        let expected_nodes: Vec<u32> = layout
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| {
                let inner = node.rect;
                let outer = frustum.bounds;
                !(inner.max.x < outer.min.x
                    || inner.min.x > outer.max.x
                    || inner.max.y < outer.min.y
                    || inner.min.y > outer.max.y)
            })
            .map(|(index, _)| index as u32)
            .collect();
        assert_eq!(culled.nodes, expected_nodes);

        let expected_edges: Vec<u32> = layout
            .edges
            .iter()
            .enumerate()
            .filter(|(_, edge)| {
                let inner = edge.bounds();
                let outer = frustum.bounds;
                !(inner.max.x < outer.min.x
                    || inner.min.x > outer.max.x
                    || inner.max.y < outer.min.y
                    || inner.min.y > outer.max.y)
            })
            .map(|(index, _)| index as u32)
            .collect();
        assert_eq!(culled.edges, expected_edges);

        assert!(culled.nodes.contains(&0));
        assert!(culled
            .nodes
            .iter()
            .any(|index| matches!(layout.node(*index).kind, BranchNodeKind::Repo { .. })));
        assert!(
            culled
                .nodes
                .iter()
                .all(|index| layout.node(*index).depth <= 2),
            "deep nodes outside viewport must be excluded"
        );
        assert!(
            layout.nodes.iter().any(|node| node.depth >= 3),
            "fixture needs off-screen deeper nodes"
        );

        // Fitting the whole tree culls nothing.
        camera.fit(layout.bounds);
        let all = layout.cull_with_camera(&camera);
        assert_eq!(all.nodes.len(), layout.node_count());
        assert_eq!(all.edges.len(), layout.edge_count());
    }

    #[test]
    fn ft20_camera_round_trip_and_lod_apply_to_tree_layout() {
        let catalog = CatalogSnapshot::build(&workspace(vec![(
            repo_record(1, "alpha"),
            vec![db_file(1, "src/lib.rs"), db_file(2, "src/main.rs")],
        )]));
        let options = BranchTreeOptions::default().with_matched_only(false);
        let layout = build_layout(&catalog, &[], &options, &[]);

        let mut camera = Camera::new(Rect::from_min_size(Vec2::ZERO, Vec2::new(400.0, 300.0)));
        for point in [Vec2::ZERO, layout.bounds.max, layout.bounds.center()] {
            let round_trip = camera.screen_to_world(camera.world_to_screen(point));
            assert!(round_trip.distance(point) <= 1e-4);
        }
        camera.set_zoom(0.349_999);
        assert!(!layout.labels_visible(&camera));
        camera.set_zoom(0.35);
        assert!(layout.labels_visible(&camera));
    }

    #[test]
    fn ft22_node_hit_testing_is_deterministic() {
        let catalog = CatalogSnapshot::build(&workspace(vec![(
            repo_record(1, "alpha"),
            vec![db_file(1, "a.rs"), db_file(2, "b.rs")],
        )]));
        let options = BranchTreeOptions::default().with_matched_only(false);
        let layout = build_layout(&catalog, &[], &options, &[]);
        for (index, node) in layout.nodes.iter().enumerate() {
            let center = node.rect.center();
            assert_eq!(layout.hit_test(center), Some(index as u32));
            let top_left = Vec2::new(node.rect.min.x + 0.5, node.rect.min.y + 0.5);
            assert_eq!(layout.hit_test(top_left), Some(index as u32));
        }
        assert!(layout.hit_test(Vec2::new(-10_000.0, -10_000.0)).is_none());
    }

    fn w1_fixture() -> (CatalogSnapshot, HitOverlay) {
        let mut w1_repos = Vec::new();
        for repo_index in 0..8i64 {
            let mut files = Vec::new();
            for file_index in 0..1_250i64 {
                let dir = file_index % 100;
                files.push(db_file(
                    repo_index * 1_250 + file_index + 1,
                    &format!("src/module{dir:03}/file{file_index:05}.rs"),
                ));
            }
            w1_repos.push((
                repo_record(repo_index + 1, &format!("repo{repo_index}")),
                files,
            ));
        }
        let catalog = CatalogSnapshot::build(&workspace(w1_repos));
        let hits: Vec<SearchHit> = (0..500usize)
            .map(|index| {
                let file = &catalog.files[index * 17 % catalog.files.len()];
                let repo_id = catalog.repos[file.repo_idx as usize].repo_id;
                hit(repo_id, file.file_id, catalog.file_path(file))
            })
            .collect();
        let mut overlay = HitOverlay::new();
        overlay.apply_hits(&catalog, &hits);
        (catalog, overlay)
    }

    #[test]
    fn ps02_branch_tree_layout_stays_within_budget_on_w1_and_flat() {
        // W1: 10,000 files, 500 hits, matched-only ON (PS-02 combined layout).
        let (w1_catalog, overlay) = w1_fixture();
        let options = BranchTreeOptions::default();

        let mut samples = Vec::new();
        let runs = if cfg!(debug_assertions) { 1 } else { 20 };
        for _ in 0..runs {
            let start = Instant::now();
            let layout = BranchTreeLayout::build(&w1_catalog, &overlay, &[], &options);
            samples.push(start.elapsed().as_secs_f64() * 1_000.0);
            assert!(layout.node_count() > 0);
        }

        // W1-FLAT: 10,000 files in one directory, full-tree OFF with the
        // 64-child cap (the worst-case per-dir top-K selection).
        let flat_files: Vec<DbFileMeta> = (0..10_000)
            .map(|index| db_file(index + 1, &format!("flat/file{index:05}.rs")))
            .collect();
        let flat_catalog =
            CatalogSnapshot::build(&workspace(vec![(repo_record(1, "flat"), flat_files)]));
        let mut flat_overlay = HitOverlay::new();
        flat_overlay.apply_hits(&flat_catalog, &[]);
        let mut flat_options = BranchTreeOptions::default().with_matched_only(false);
        flat_options.max_visible_children = DEFAULT_MAX_VISIBLE_CHILDREN;

        for _ in 0..runs {
            let start = Instant::now();
            let layout = BranchTreeLayout::build(&flat_catalog, &flat_overlay, &[], &flat_options);
            samples.push(start.elapsed().as_secs_f64() * 1_000.0);
            assert!(layout
                .more_for_dir(dir_index(&flat_catalog, 0, "flat"))
                .is_some());
        }

        if !cfg!(debug_assertions) {
            samples.sort_by(f64::total_cmp);
            let p95 = samples[(samples.len() * 95 / 100).min(samples.len() - 1)];
            assert!(
                p95 <= 2.0,
                "PS-02 branch-tree layout p95 {p95:.3} ms exceeds 2.0 ms"
            );
        }
    }

    #[test]
    fn ps08_frustum_cull_proxy_stays_within_budget() {
        let (catalog, overlay) = w1_fixture();
        let on_options = BranchTreeOptions::default();
        let on_layout = BranchTreeLayout::build(&catalog, &overlay, &[], &on_options);
        let off_options = BranchTreeOptions::default().with_matched_only(false);
        let off_layout = BranchTreeLayout::build(&catalog, &overlay, &[], &off_options);

        let mut camera = Camera::new(Rect::from_min_size(Vec2::ZERO, Vec2::new(800.0, 600.0)));
        camera.set_zoom(1.0);

        let frames = if cfg!(debug_assertions) { 1 } else { 300 };
        let mut samples = Vec::with_capacity(frames * 2);
        let mut max_primitives = 0usize;
        let mut saw_visible = false;
        for frame in 0..frames {
            camera.set_center(Vec2::new(
                800.0 + (frame % 8) as f64 * 25.0,
                200.0 + frame as f64 * 8.0,
            ));
            for layout in [&on_layout, &off_layout] {
                let start = Instant::now();
                let culled = layout.cull_with_camera(&camera);
                samples.push(start.elapsed().as_secs_f64() * 1_000.0);
                max_primitives = max_primitives.max(culled.nodes.len() + culled.edges.len());
                saw_visible |= !culled.nodes.is_empty();
            }
        }
        assert!(saw_visible, "pan trajectory must include visible nodes");
        assert!(
            max_primitives <= 800,
            "PS-08 proxy emitted {max_primitives} node+edge primitives in one frame"
        );

        if !cfg!(debug_assertions) {
            samples.sort_by(f64::total_cmp);
            let p95 = samples[(samples.len() * 95 / 100).min(samples.len() - 1)];
            assert!(
                p95 <= 0.5,
                "PS-08 cull proxy p95 {p95:.3} ms exceeds 0.5 ms"
            );
        }
    }

    #[test]
    fn ps02_combined_treemap_and_branch_layout_stays_within_budget() {
        let (catalog, overlay) = w1_fixture();
        let branch_options = BranchTreeOptions::default();
        let treemap_bounds = Rect::from_min_size(Vec2::new(0.0, 0.0), Vec2::new(1200.0, 800.0));
        let treemap_items: Vec<TreemapItem> = catalog
            .files
            .iter()
            .enumerate()
            .map(|(file_index, file)| {
                TreemapItem::new(
                    file.file_id,
                    catalog.file_path(file),
                    overlay.file_count_at(file_index) as f64,
                )
            })
            .collect();

        let mut samples = Vec::new();
        let runs = if cfg!(debug_assertions) { 1 } else { 20 };
        for _ in 0..runs {
            let start = Instant::now();
            let treemap = TreemapLayout::layout(&treemap_items, treemap_bounds);
            let branch = BranchTreeLayout::build(&catalog, &overlay, &[], &branch_options);
            samples.push(start.elapsed().as_secs_f64() * 1_000.0);
            assert!(!treemap.tiles.is_empty());
            assert!(branch.node_count() > 0);
        }

        // The same W1 corpus with matched-only OFF (the full 10,000-node
        // tree, no dynamic pruning or child caps) must also stay inside the
        // layout budget.
        let mut off_options = BranchTreeOptions::default().with_matched_only(false);
        off_options.max_visible_children = usize::MAX;
        for _ in 0..runs {
            let start = Instant::now();
            let treemap = TreemapLayout::layout(&treemap_items, treemap_bounds);
            let branch = BranchTreeLayout::build(&catalog, &overlay, &[], &off_options);
            samples.push(start.elapsed().as_secs_f64() * 1_000.0);
            assert!(!treemap.tiles.is_empty());
            assert!(branch.node_count() >= catalog.file_count());
        }

        // W1-FLAT: a single flat directory with 10,000 files and the
        // full-tree 64-child branch cap plus the top-256 treemap cap.
        let flat_files: Vec<DbFileMeta> = (0..10_000)
            .map(|index| db_file(index + 1, &format!("flat/file{index:05}.rs")))
            .collect();
        let flat_catalog =
            CatalogSnapshot::build(&workspace(vec![(repo_record(1, "flat"), flat_files)]));
        let flat_overlay = HitOverlay::new();
        let mut flat_options = BranchTreeOptions::default().with_matched_only(false);
        flat_options.max_visible_children = DEFAULT_MAX_VISIBLE_CHILDREN;
        let flat_items: Vec<TreemapItem> = flat_catalog
            .files
            .iter()
            .map(|file| TreemapItem::new(file.file_id, flat_catalog.file_path(file), 1.0))
            .collect();
        for _ in 0..runs {
            let start = Instant::now();
            let treemap = TreemapLayout::layout(&flat_items, treemap_bounds);
            let branch = BranchTreeLayout::build(&flat_catalog, &flat_overlay, &[], &flat_options);
            samples.push(start.elapsed().as_secs_f64() * 1_000.0);
            assert!(!treemap.tiles.is_empty());
            assert!(branch
                .more_for_dir(dir_index(&flat_catalog, 0, "flat"))
                .is_some());
        }

        if !cfg!(debug_assertions) {
            samples.sort_by(f64::total_cmp);
            let p95 = samples[(samples.len() * 95 / 100).min(samples.len() - 1)];
            assert!(
                p95 <= 2.0,
                "PS-02 combined treemap+branch layout p95 {p95:.3} ms exceeds 2.0 ms"
            );
        }
    }
}
