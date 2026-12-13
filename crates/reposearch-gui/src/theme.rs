//! Obsidian / Light design tokens and `egui` style setup for `reposearch-gui`
//! (SPEC D-02, STORIES S-14).
//!
//! The default theme is **Dark Obsidian**: a near-black `#0D1117` canvas,
//! elevated `#161B22` cards, 1 px `#262C36` hairline borders, and two restrained
//! accents inspired by Linear/Zed/Raycast — electric cyan for focus and
//! selection, warm amber for hit/cap/truncation states.
//!
//! A complete light palette is registered alongside the dark palette so the
//! `GuiConfig` theme toggle (Obsidian / System) always has a clean light style
//! available when the operating system asks for it. Code and match previews
//! use the monospaced text style defined here.

use egui::{Color32, FontFamily, FontId, Stroke, Style, TextStyle, Visuals};

use reposearch_gui_core::config::Theme as GuiTheme;

/// Dark Obsidian palette (default).
pub const OBSIDIAN: Palette = Palette {
    name: "Obsidian",
    dark_mode: true,
    canvas: Color32::from_rgb(0x0D, 0x11, 0x17),
    elevated: Color32::from_rgb(0x16, 0x1B, 0x22),
    elevated_hover: Color32::from_rgb(0x1B, 0x22, 0x2C),
    elevated_active: Color32::from_rgb(0x21, 0x29, 0x34),
    hairline: Color32::from_rgb(0x26, 0x2C, 0x36),
    cyan: Color32::from_rgb(0x38, 0xBD, 0xF8),
    amber: Color32::from_rgb(0xF5, 0x9E, 0x0B),
    text: Color32::from_rgb(0xE6, 0xED, 0xF3),
    muted: Color32::from_rgb(0x8B, 0x94, 0x9E),
    faint: Color32::from_rgb(0x5B, 0x64, 0x70),
    danger: Color32::from_rgb(0xF8, 0x71, 0x71),
    success: Color32::from_rgb(0x3F, 0xD6, 0x8C),
    selection: Color32::from_rgba_unmultiplied_const(0x38, 0xBD, 0xF8, 0x4D),
};

/// Clean light palette for the `GuiConfig` system/light theme mode.
pub const LIGHT: Palette = Palette {
    name: "Light",
    dark_mode: false,
    canvas: Color32::from_rgb(0xF6, 0xF8, 0xFA),
    elevated: Color32::from_rgb(0xFF, 0xFF, 0xFF),
    elevated_hover: Color32::from_rgb(0xF0, 0xF3, 0xF6),
    elevated_active: Color32::from_rgb(0xE6, 0xEB, 0xF0),
    hairline: Color32::from_rgb(0xD0, 0xD7, 0xDE),
    cyan: Color32::from_rgb(0x02, 0x84, 0xC7),
    amber: Color32::from_rgb(0xB4, 0x53, 0x09),
    text: Color32::from_rgb(0x1F, 0x23, 0x28),
    muted: Color32::from_rgb(0x65, 0x6D, 0x76),
    faint: Color32::from_rgb(0x8C, 0x95, 0x9F),
    danger: Color32::from_rgb(0xCF, 0x22, 0x2E),
    success: Color32::from_rgb(0x1A, 0x7F, 0x37),
    selection: Color32::from_rgba_unmultiplied_const(0x02, 0x84, 0xC7, 0x38),
};

/// A resolved design-token palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Palette {
    /// Human-readable palette name.
    pub name: &'static str,
    /// Whether this is a dark palette.
    pub dark_mode: bool,
    /// App canvas/background.
    pub canvas: Color32,
    /// Elevated cards, command bar, and pills.
    pub elevated: Color32,
    /// Elevated hover surface.
    pub elevated_hover: Color32,
    /// Elevated active/pressed surface.
    pub elevated_active: Color32,
    /// 1 px hairline border.
    pub hairline: Color32,
    /// Electric cyan focus/selection accent.
    pub cyan: Color32,
    /// Warm amber hit/cap/truncation accent.
    pub amber: Color32,
    /// Primary text.
    pub text: Color32,
    /// Secondary text.
    pub muted: Color32,
    /// Disabled/faint text.
    pub faint: Color32,
    /// Destructive/error text.
    pub danger: Color32,
    /// Success text.
    pub success: Color32,
    /// Text-selection background.
    pub selection: Color32,
}

/// In-app theme choice.
///
/// `GuiConfig::theme` persists either [`GuiTheme::Obsidian`] or
/// [`GuiTheme::System`]; the explicit [`ThemeMode::Light`] choice is a
/// session-local override of `System` (it is persisted as `System` so a
/// future `GuiConfig` schema extension can add a first-class light variant
/// without silently rewriting preferences).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ThemeMode {
    /// The default Dark Obsidian palette.
    #[default]
    Obsidian,
    /// The clean light palette.
    Light,
    /// Follow the operating system's light/dark preference.
    System,
}

impl ThemeMode {
    /// Resolves a persisted GUI-config theme.
    pub fn from_gui_config(theme: GuiTheme) -> Self {
        match theme {
            GuiTheme::Obsidian => Self::Obsidian,
            GuiTheme::System => Self::System,
        }
    }

    /// Maps back to the persisted GUI-config theme.
    ///
    /// `Light` maps to `System` because the current `GuiConfig` schema has no
    /// explicit light variant (S-04 schema is intentionally frozen for S-14).
    pub fn to_gui_config(self) -> GuiTheme {
        match self {
            Self::Obsidian => GuiTheme::Obsidian,
            Self::Light | Self::System => GuiTheme::System,
        }
    }

    /// Cycles the command-bar theme toggle: Obsidian -> Light -> System.
    pub fn cycle(self) -> Self {
        match self {
            Self::Obsidian => Self::Light,
            Self::Light => Self::System,
            Self::System => Self::Obsidian,
        }
    }

    /// Short label used by the command bar.
    pub fn label(self) -> &'static str {
        match self {
            Self::Obsidian => "Obsidian",
            Self::Light => "Light",
            Self::System => "System",
        }
    }

    /// Small indicator for the theme toggle.
    pub fn icon(self) -> &'static str {
        match self {
            Self::Obsidian => "◐",
            Self::Light => "☀",
            Self::System => "⌂",
        }
    }

    /// The `egui` theme preference used to resolve widget styles.
    pub fn preference(self) -> egui::ThemePreference {
        match self {
            Self::Obsidian => egui::ThemePreference::Dark,
            Self::Light => egui::ThemePreference::Light,
            Self::System => egui::ThemePreference::System,
        }
    }

    /// Resolves the active palette, following the OS theme for `System`.
    pub fn palette(self, system_theme: Option<egui::Theme>) -> &'static Palette {
        match self {
            Self::Obsidian => &OBSIDIAN,
            Self::Light => &LIGHT,
            Self::System => match system_theme {
                Some(egui::Theme::Light) => &LIGHT,
                Some(egui::Theme::Dark) | None => &OBSIDIAN,
            },
        }
    }
}

/// Resolves the active palette for a theme choice and OS preference.
pub fn palette(mode: ThemeMode, system_theme: Option<egui::Theme>) -> &'static Palette {
    mode.palette(system_theme)
}

/// Installs both Obsidian and Light styles and selects `mode`.
///
/// Registering both theme variants means an OS-level light/dark switch is
/// handled by `egui` without the application re-applying styles on every
/// frame.
pub fn apply(ctx: &egui::Context, mode: ThemeMode) {
    ctx.set_style_of(egui::Theme::Dark, style_for(&OBSIDIAN));
    ctx.set_style_of(egui::Theme::Light, style_for(&LIGHT));
    ctx.set_theme(mode.preference());
}

/// Builds the full `egui` style for one palette.
pub fn style_for(palette: &Palette) -> Style {
    let mut visuals = if palette.dark_mode {
        Visuals::dark()
    } else {
        Visuals::light()
    };

    visuals.dark_mode = palette.dark_mode;
    visuals.panel_fill = palette.canvas;
    visuals.faint_bg_color = palette.elevated;
    visuals.extreme_bg_color = palette.canvas;
    visuals.text_edit_bg_color = Some(palette.canvas);
    visuals.window_fill = palette.elevated;
    visuals.window_stroke = Stroke::new(1.0, palette.hairline);
    visuals.window_corner_radius = egui::CornerRadius::same(8);
    visuals.menu_corner_radius = egui::CornerRadius::same(9);
    visuals.hyperlink_color = palette.cyan;
    visuals.warn_fg_color = palette.amber;
    visuals.error_fg_color = palette.danger;
    visuals.override_text_color = Some(palette.text);
    visuals.selection.bg_fill = palette.selection;
    visuals.selection.stroke = Stroke::new(1.0, palette.cyan);
    visuals.code.bg_color = palette.elevated;
    visuals.code.stroke = Stroke::new(1.0, palette.hairline);
    visuals.code.text_color = Some(palette.text);
    visuals.code.corner_radius = egui::CornerRadius::same(5);
    visuals.code.margin = egui::Margin::symmetric(5, 2);
    // A steady caret (no blink timer) keeps a focused-but-idle window at zero
    // repaint requests, which is the FT-46 invariant.
    visuals.text_cursor.blink = false;

    let widgets = &mut visuals.widgets;
    widgets.noninteractive.bg_fill = palette.canvas;
    widgets.noninteractive.weak_bg_fill = palette.canvas;
    widgets.noninteractive.bg_stroke = Stroke::new(1.0, palette.hairline);
    widgets.noninteractive.fg_stroke = Stroke::new(1.0, palette.text);
    widgets.noninteractive.corner_radius = egui::CornerRadius::same(6);

    widgets.inactive.bg_fill = palette.elevated;
    widgets.inactive.weak_bg_fill = palette.elevated;
    widgets.inactive.bg_stroke = Stroke::new(1.0, palette.hairline);
    widgets.inactive.fg_stroke = Stroke::new(1.0, palette.muted);
    widgets.inactive.corner_radius = egui::CornerRadius::same(6);

    widgets.hovered.bg_fill = palette.elevated_hover;
    widgets.hovered.weak_bg_fill = palette.elevated_hover;
    widgets.hovered.bg_stroke = Stroke::new(1.0, palette.cyan);
    widgets.hovered.fg_stroke = Stroke::new(1.25, palette.text);
    widgets.hovered.corner_radius = egui::CornerRadius::same(6);

    widgets.active.bg_fill = palette.elevated_active;
    widgets.active.weak_bg_fill = palette.elevated_active;
    widgets.active.bg_stroke = Stroke::new(1.0, palette.cyan);
    widgets.active.fg_stroke = Stroke::new(1.4, palette.cyan);
    widgets.active.corner_radius = egui::CornerRadius::same(6);

    widgets.open.bg_fill = palette.elevated_active;
    widgets.open.weak_bg_fill = palette.elevated_active;
    widgets.open.bg_stroke = Stroke::new(1.0, palette.hairline);
    widgets.open.fg_stroke = Stroke::new(1.0, palette.text);
    widgets.open.corner_radius = egui::CornerRadius::same(6);

    let mut style = Style {
        visuals,
        ..Style::default()
    };

    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(9.0, 4.0);
    style.spacing.interact_size.y = 24.0;
    style.spacing.text_edit_width = 220.0;
    style.spacing.combo_width = 160.0;
    style.spacing.menu_margin = egui::Margin::same(6);
    style.animation_time = 0.0;

    style.text_styles.insert(
        TextStyle::Heading,
        FontId::new(19.0, FontFamily::Proportional),
    );
    style
        .text_styles
        .insert(TextStyle::Body, FontId::new(13.5, FontFamily::Proportional));
    style.text_styles.insert(
        TextStyle::Button,
        FontId::new(13.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Small,
        FontId::new(11.0, FontFamily::Proportional),
    );
    // Crisp code font: monospaced, a little tighter than body text.
    style.text_styles.insert(
        TextStyle::Monospace,
        FontId::new(12.5, FontFamily::Monospace),
    );

    style
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obsidian_palette_matches_spec() {
        assert_eq!(OBSIDIAN.canvas, Color32::from_rgb(0x0D, 0x11, 0x17));
        assert_eq!(OBSIDIAN.elevated, Color32::from_rgb(0x16, 0x1B, 0x22));
        assert_eq!(OBSIDIAN.hairline, Color32::from_rgb(0x26, 0x2C, 0x36));
        assert_eq!(OBSIDIAN.cyan, Color32::from_rgb(0x38, 0xBD, 0xF8));
        assert_eq!(OBSIDIAN.amber, Color32::from_rgb(0xF5, 0x9E, 0x0B));
        const { assert!(OBSIDIAN.dark_mode) };
    }

    #[test]
    fn light_palette_is_distinct_and_readable() {
        assert_ne!(LIGHT.canvas, OBSIDIAN.canvas);
        assert_ne!(LIGHT.text, OBSIDIAN.text);
        const { assert!(!LIGHT.dark_mode) };
        // Dark text on a light canvas.
        assert!(LIGHT.text.r() < LIGHT.canvas.r());
    }

    #[test]
    fn apply_registers_both_theme_styles() {
        let ctx = egui::Context::default();
        apply(&ctx, ThemeMode::Obsidian);
        let dark = ctx.style_of(egui::Theme::Dark);
        let light = ctx.style_of(egui::Theme::Light);
        assert_eq!(dark.visuals.panel_fill, OBSIDIAN.canvas);
        assert_eq!(light.visuals.panel_fill, LIGHT.canvas);
        assert_eq!(ctx.theme(), egui::Theme::Dark);

        apply(&ctx, ThemeMode::Light);
        assert_eq!(ctx.theme(), egui::Theme::Light);
    }

    #[test]
    fn gui_theme_mapping_round_trips_without_inventing_a_persisted_light() {
        assert_eq!(
            ThemeMode::from_gui_config(GuiTheme::Obsidian),
            ThemeMode::Obsidian
        );
        assert_eq!(
            ThemeMode::from_gui_config(GuiTheme::System),
            ThemeMode::System
        );
        assert_eq!(ThemeMode::Obsidian.to_gui_config(), GuiTheme::Obsidian);
        assert_eq!(ThemeMode::Light.to_gui_config(), GuiTheme::System);
    }

    #[test]
    fn system_palette_follows_os_theme() {
        assert_eq!(
            ThemeMode::System.palette(Some(egui::Theme::Light)).name,
            "Light"
        );
        assert_eq!(
            ThemeMode::System.palette(Some(egui::Theme::Dark)).name,
            "Obsidian"
        );
        assert_eq!(
            ThemeMode::Obsidian.palette(Some(egui::Theme::Light)).name,
            "Obsidian"
        );
    }

    #[test]
    fn monospace_code_style_is_registered() {
        let style = style_for(&OBSIDIAN);
        let mono = style.text_styles.get(&TextStyle::Monospace).unwrap();
        assert!(matches!(mono.family, FontFamily::Monospace));
        assert_eq!(style.animation_time, 0.0);
    }
}
