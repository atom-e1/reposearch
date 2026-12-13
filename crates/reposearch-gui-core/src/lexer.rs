#![forbid(unsafe_code)]

//! Pure, hand-rolled, comment/string-aware lexical analysis (SPEC D-13,
//! STORIES S-08).
//!
//! This module intentionally contains **no** Tree-sitter, LSP, or semantic
//! parser. It performs one single pass over the live text and produces:
//!
//! - a best-effort symbol outline for Rust, Python, JavaScript/TypeScript, Go,
//!   C/C++, Java/Kotlin, Ruby, Swift, and Markdown headings, and
//! - syntax-highlight spans for the same language matrix.
//!
//! Comments and string/raw-string/character literals are consumed by the
//! tokenizer and never re-scanned for declarations, so `fn fake()` inside a
//! `//` comment, a `/* ... */` block, a Python `#` comment, or a string literal
//! can never become a symbol (FT-24). Ambiguous constructs are omitted rather
//! than guessed, matching D-13's accuracy contract.
//!
//! [`SymbolIndex`] indexes symbols by 1-based start line and resolves the
//! innermost enclosing symbol for a line in `O(log S)` via a binary search plus
//! a short parent-chain walk. Properly nested sibling members resolve to their
//! containing class/module rather than producing a false positive.

use std::mem::size_of;

/// Language family used by the lexical scanner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    /// Rust (`.rs`).
    Rust,
    /// Python (`.py`, `.pyi`).
    Python,
    /// JavaScript (`.js`, `.jsx`, `.mjs`, `.cjs`).
    JavaScript,
    /// TypeScript (`.ts`, `.tsx`, `.mts`, `.cts`).
    TypeScript,
    /// Go (`.go`).
    Go,
    /// C (`.c`, `.h`).
    C,
    /// C++ (`.cc`, `.cpp`, `.cxx`, `.hpp`, ...).
    Cpp,
    /// Java (`.java`).
    Java,
    /// Kotlin (`.kt`, `.kts`).
    Kotlin,
    /// Ruby (`.rb`, `.rake`, `.gemspec`).
    Ruby,
    /// Swift (`.swift`).
    Swift,
    /// Markdown (`.md`, `.markdown`, ...).
    Markdown,
    /// Unsupported extension.
    Unknown,
}

impl Language {
    /// Stable machine-readable language name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
            Self::JavaScript => "javascript",
            Self::TypeScript => "typescript",
            Self::Go => "go",
            Self::C => "c",
            Self::Cpp => "cpp",
            Self::Java => "java",
            Self::Kotlin => "kotlin",
            Self::Ruby => "ruby",
            Self::Swift => "swift",
            Self::Markdown => "markdown",
            Self::Unknown => "unknown",
        }
    }

    /// Detect the language family from a repository-relative path.
    pub fn from_path(path: &str) -> Self {
        language_for_path(path)
    }

    fn has_block_comments(self) -> bool {
        matches!(
            self,
            Self::Rust
                | Self::JavaScript
                | Self::TypeScript
                | Self::Go
                | Self::C
                | Self::Cpp
                | Self::Java
                | Self::Kotlin
                | Self::Swift
        )
    }

    fn has_hash_line_comments(self) -> bool {
        matches!(self, Self::Python | Self::Ruby)
    }
}

/// Detect the language family for a path (extension-based, case-insensitive).
pub fn language_for_path(path: &str) -> Language {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    let Some((_, extension)) = file_name.rsplit_once('.') else {
        return Language::Unknown;
    };
    match extension.to_ascii_lowercase().as_str() {
        "rs" => Language::Rust,
        "py" | "pyi" | "pyw" => Language::Python,
        "js" | "jsx" | "mjs" | "cjs" => Language::JavaScript,
        "ts" | "tsx" | "mts" | "cts" => Language::TypeScript,
        "go" => Language::Go,
        "c" | "h" => Language::C,
        "cc" | "cpp" | "cxx" | "c++" | "hh" | "hpp" | "hxx" | "h++" => Language::Cpp,
        "java" => Language::Java,
        "kt" | "kts" => Language::Kotlin,
        "rb" | "rake" | "gemspec" => Language::Ruby,
        "swift" => Language::Swift,
        "md" | "markdown" | "mdown" | "mkd" => Language::Markdown,
        _ => Language::Unknown,
    }
}

/// Kind of a lexical declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolKind {
    /// Module or namespace.
    Module,
    /// Structure.
    Struct,
    /// Enumeration.
    Enum,
    /// Trait (Rust) or protocol (Swift).
    Trait,
    /// Trait/protocol declaration (Swift spelling).
    Protocol,
    /// Implementation block (Rust) or extension (Swift).
    Impl,
    /// Function or method.
    Function,
    /// Class.
    Class,
    /// Interface.
    Interface,
    /// Type alias or type declaration.
    Type,
    /// Constant.
    Constant,
    /// Markdown heading.
    Heading,
}

impl SymbolKind {
    /// Stable machine-readable kind name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Module => "module",
            Self::Struct => "struct",
            Self::Enum => "enum",
            Self::Trait => "trait",
            Self::Protocol => "protocol",
            Self::Impl => "impl",
            Self::Function => "function",
            Self::Class => "class",
            Self::Interface => "interface",
            Self::Type => "type",
            Self::Constant => "constant",
            Self::Heading => "heading",
        }
    }
}

/// One best-effort lexical declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    /// Declared name.
    pub name: String,
    /// Declaration kind.
    pub kind: SymbolKind,
    /// 1-based first line.
    pub start_line: usize,
    /// 1-based last line (inclusive).
    pub end_line: usize,
}

impl Symbol {
    /// Creates a symbol.
    pub fn new(
        name: impl Into<String>,
        kind: SymbolKind,
        start_line: usize,
        end_line: usize,
    ) -> Self {
        Self {
            name: name.into(),
            kind,
            start_line,
            end_line,
        }
    }

    /// Approximate retained heap bytes for cache accounting.
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>() + self.name.len()
    }
}

/// Sorted symbol table with `O(log S)` enclosing-symbol lookup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SymbolIndex {
    symbols: Vec<Symbol>,
    start_lines: Vec<usize>,
    parents: Vec<Option<usize>>,
}

impl SymbolIndex {
    /// Builds a deterministic index from `symbols`.
    ///
    /// Symbols are sorted by `(start_line, end_line descending)` so outer
    /// scopes precede inner scopes that begin on the same line.
    pub fn new(mut symbols: Vec<Symbol>) -> Self {
        symbols.sort_by(|left, right| {
            left.start_line
                .cmp(&right.start_line)
                .then_with(|| right.end_line.cmp(&left.end_line))
                .then_with(|| left.name.cmp(&right.name))
        });

        let start_lines = symbols.iter().map(|symbol| symbol.start_line).collect();
        let mut parents = vec![None; symbols.len()];
        let mut stack: Vec<usize> = Vec::new();
        for (index, symbol) in symbols.iter().enumerate() {
            while let Some(&top) = stack.last() {
                if symbols[top].end_line >= symbol.start_line {
                    break;
                }
                stack.pop();
            }
            parents[index] = stack.last().copied();
            stack.push(index);
        }

        Self {
            symbols,
            start_lines,
            parents,
        }
    }

    /// Builds an index from borrowed symbols.
    pub fn from_slice(symbols: &[Symbol]) -> Self {
        Self::new(symbols.to_vec())
    }

    /// Symbols in deterministic order.
    pub fn symbols(&self) -> &[Symbol] {
        &self.symbols
    }

    /// Number of indexed symbols.
    pub fn len(&self) -> usize {
        self.symbols.len()
    }

    /// True when no symbols were extracted.
    pub fn is_empty(&self) -> bool {
        self.symbols.is_empty()
    }

    /// Approximate retained heap bytes for cache accounting.
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + self
                .symbols
                .iter()
                .map(Symbol::estimated_bytes)
                .sum::<usize>()
            + self.start_lines.len() * size_of::<usize>()
            + self.parents.len() * size_of::<Option<usize>>()
    }

    /// Index of the latest symbol whose start line is at or before `line`.
    pub fn symbol_at_or_before(&self, line: usize) -> Option<&Symbol> {
        let position = self.start_lines.partition_point(|start| *start <= line);
        position
            .checked_sub(1)
            .and_then(|index| self.symbols.get(index))
    }

    /// Resolves the innermost symbol enclosing the 1-based `line`.
    ///
    /// The primary lookup is a binary search over sorted start lines. If the
    /// latest-starting candidate ends before `line` (for example a blank line
    /// between two sibling methods), the parent chain is followed so the
    /// containing class/module is returned. A line outside every symbol returns
    /// `None`.
    pub fn enclosing(&self, line: usize) -> Option<&Symbol> {
        if line == 0 {
            return None;
        }
        let mut position = self.start_lines.partition_point(|start| *start <= line);
        if position == 0 {
            return None;
        }
        position -= 1;
        loop {
            let symbol = self.symbols.get(position)?;
            if symbol.start_line <= line && line <= symbol.end_line {
                return Some(symbol);
            }
            position = self.parents.get(position).copied().flatten()?;
        }
    }

    /// Alias for [`SymbolIndex::enclosing`].
    pub fn enclosing_symbol(&self, line: usize) -> Option<&Symbol> {
        self.enclosing(line)
    }
}

/// Syntax-highlight span kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HighlightKind {
    /// Language keyword.
    Keyword,
    /// Type-like identifier.
    Type,
    /// String, character, raw-string, or template literal.
    String,
    /// Line or block comment.
    Comment,
    /// Numeric literal.
    Number,
    /// Markdown heading line.
    Heading,
}

impl HighlightKind {
    /// Stable machine-readable kind name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Keyword => "keyword",
            Self::Type => "type",
            Self::String => "string",
            Self::Comment => "comment",
            Self::Number => "number",
            Self::Heading => "heading",
        }
    }
}

/// One half-open byte span to highlight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HighlightSpan {
    /// Byte offset of the first highlighted byte.
    pub start: usize,
    /// Byte offset one past the last highlighted byte.
    pub end: usize,
    /// Highlight class.
    pub kind: HighlightKind,
}

impl HighlightSpan {
    /// Creates a span.
    pub fn new(start: usize, end: usize, kind: HighlightKind) -> Self {
        Self { start, end, kind }
    }
}

/// An ordered, non-overlapping set of syntax-highlight spans.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HighlightSet {
    spans: Vec<HighlightSpan>,
}

impl HighlightSet {
    /// Creates a highlight set from already ordered spans.
    pub fn new(spans: Vec<HighlightSpan>) -> Self {
        Self { spans }
    }

    /// Highlight spans in byte order.
    pub fn spans(&self) -> &[HighlightSpan] {
        &self.spans
    }

    /// Number of spans.
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    /// True when nothing is highlighted.
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Approximate retained heap bytes for cache accounting.
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>() + self.spans.len() * size_of::<HighlightSpan>()
    }
}

/// Complete lexical analysis for one live file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexicalAnalysis {
    /// Detected language.
    pub language: Language,
    /// Extracted declarations.
    pub symbols: Vec<Symbol>,
    /// Ordered syntax-highlight spans.
    pub highlights: HighlightSet,
}

/// Analyzes `text` once for both symbols and highlight spans.
pub fn analyze(path: &str, text: &str) -> LexicalAnalysis {
    let language = language_for_path(path);
    if language == Language::Markdown {
        let (symbols, spans) = markdown_analysis(text);
        return LexicalAnalysis {
            language,
            symbols,
            highlights: HighlightSet::new(spans),
        };
    }
    if language == Language::Unknown {
        return LexicalAnalysis {
            language,
            symbols: Vec::new(),
            highlights: HighlightSet::new(Vec::new()),
        };
    }

    let lexed = lex(text, language);
    let symbols = extract_from_tokens(text, language, &lexed.tokens);
    LexicalAnalysis {
        language,
        symbols,
        highlights: HighlightSet::new(lexed.highlights),
    }
}

/// Extracts best-effort symbols from `text`.
pub fn extract_symbols(path: &str, text: &str) -> Vec<Symbol> {
    analyze(path, text).symbols
}

/// Alias for [`extract_symbols`].
pub fn scan_symbols(path: &str, text: &str) -> Vec<Symbol> {
    extract_symbols(path, text)
}

/// Extracts syntax-highlight spans from `text`.
pub fn highlight_spans(path: &str, text: &str) -> Vec<HighlightSpan> {
    analyze(path, text).highlights.spans
}

/// Extracts syntax-highlight spans as a reusable [`HighlightSet`].
pub fn highlight(path: &str, text: &str) -> HighlightSet {
    analyze(path, text).highlights
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenKind {
    Ident,
    Number,
    Punct,
}

#[derive(Debug, Clone, Copy)]
struct Token<'a> {
    text: &'a str,
    line: usize,
    column: usize,
    kind: TokenKind,
}

struct Lexed<'a> {
    tokens: Vec<Token<'a>>,
    highlights: Vec<HighlightSpan>,
}

fn lex(text: &str, language: Language) -> Lexed<'_> {
    let bytes = text.as_bytes();
    let line_starts = line_starts(text);
    let mut tokens = Vec::new();
    let mut highlights = Vec::new();
    let mut index = 0;

    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'\n' || byte == b'\r' || byte == b' ' || byte == b'\t' {
            index += 1;
            continue;
        }

        if language == Language::Ruby
            && byte == b'='
            && (index == 0 || bytes[index - 1] == b'\n')
            && bytes[index..].starts_with(b"=begin")
            && bytes
                .get(index + 6)
                .is_none_or(|next| next.is_ascii_whitespace())
        {
            let end = ruby_block_comment_end(bytes, index);
            push_span(&mut highlights, index, end, HighlightKind::Comment);
            index = end;
            continue;
        }
        if language.has_hash_line_comments() && byte == b'#' {
            let end = line_comment_end(bytes, index);
            push_span(&mut highlights, index, end, HighlightKind::Comment);
            index = end;
            continue;
        }
        if !language.has_hash_line_comments() && byte == b'/' && bytes.get(index + 1) == Some(&b'/')
        {
            let end = line_comment_end(bytes, index);
            push_span(&mut highlights, index, end, HighlightKind::Comment);
            index = end;
            continue;
        }
        if language.has_block_comments() && byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
            let end = block_comment_end(bytes, index, language);
            push_span(&mut highlights, index, end, HighlightKind::Comment);
            index = end;
            continue;
        }

        if let Some(end) = string_end(language, text, index) {
            push_span(&mut highlights, index, end, HighlightKind::String);
            index = end.max(index + 1);
            continue;
        }

        if byte.is_ascii_digit() {
            let end = number_end(bytes, index);
            push_span(&mut highlights, index, end, HighlightKind::Number);
            let line = line_number(&line_starts, index);
            tokens.push(Token {
                text: &text[index..end],
                line,
                column: index - line_starts[line - 1],
                kind: TokenKind::Number,
            });
            index = end;
            continue;
        }

        if is_ident_start(byte) {
            let end = ident_end(bytes, index, language);
            if end > index {
                let word = &text[index..end];
                let line = line_number(&line_starts, index);
                tokens.push(Token {
                    text: word,
                    line,
                    column: index - line_starts[line - 1],
                    kind: TokenKind::Ident,
                });
                if is_keyword(language, word) {
                    push_span(&mut highlights, index, end, HighlightKind::Keyword);
                } else if starts_with_uppercase(word) && is_type_language(language) {
                    push_span(&mut highlights, index, end, HighlightKind::Type);
                }
                index = end;
                continue;
            }
        }

        if is_punctuation(byte) {
            let line = line_number(&line_starts, index);
            tokens.push(Token {
                text: &text[index..index + 1],
                line,
                column: index - line_starts[line - 1],
                kind: TokenKind::Punct,
            });
            index += 1;
            continue;
        }

        index += 1;
    }

    Lexed { tokens, highlights }
}

fn push_span(highlights: &mut Vec<HighlightSpan>, start: usize, end: usize, kind: HighlightKind) {
    if end > start {
        highlights.push(HighlightSpan::new(start, end, kind));
    }
}

fn line_comment_end(bytes: &[u8], start: usize) -> usize {
    memchr::memchr(b'\n', &bytes[start..])
        .map(|offset| start + offset)
        .unwrap_or(bytes.len())
}

fn block_comment_end(bytes: &[u8], start: usize, language: Language) -> usize {
    let nested = matches!(language, Language::Rust | Language::Swift);
    let mut depth = 1usize;
    let mut index = start + 2;
    while index < bytes.len() {
        if nested && bytes[index] == b'/' && bytes.get(index + 1) == Some(&b'*') {
            depth += 1;
            index += 2;
        } else if bytes[index] == b'*' && bytes.get(index + 1) == Some(&b'/') {
            depth -= 1;
            index += 2;
            if depth == 0 {
                return index;
            }
        } else {
            index += 1;
        }
    }
    bytes.len()
}

fn ruby_block_comment_end(bytes: &[u8], start: usize) -> usize {
    let mut line_start = start;
    while let Some(offset) = memchr::memchr(b'\n', &bytes[line_start..]) {
        line_start += offset + 1;
        if line_start >= bytes.len() {
            return bytes.len();
        }
        if bytes[line_start..].starts_with(b"=end")
            && bytes
                .get(line_start + 4)
                .is_none_or(|next| next.is_ascii_whitespace() || *next == b'\r')
        {
            return memchr::memchr(b'\n', &bytes[line_start..])
                .map(|end| line_start + end)
                .unwrap_or(bytes.len());
        }
    }
    bytes.len()
}

fn ruby_heredoc_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut index = start + 2;
    let mut indented = false;
    if matches!(bytes.get(index), Some(b'~') | Some(b'-')) {
        indented = true;
        index += 1;
    }
    let quote = match bytes.get(index) {
        Some(b'\'') => Some(b'\''),
        Some(b'"') => Some(b'"'),
        Some(b'`') => Some(b'`'),
        _ => None,
    };
    if quote.is_some() {
        index += 1;
    }
    let delimiter_start = index;
    match quote {
        Some(quote) => {
            while index < bytes.len() && bytes[index] != quote && bytes[index] != b'\n' {
                index += 1;
            }
            if bytes.get(index) != Some(&quote) {
                return None;
            }
            index += 1;
        }
        None => {
            while index < bytes.len() && is_ident_continue(bytes[index]) {
                index += 1;
            }
        }
    }
    let delimiter = &bytes[delimiter_start..index];
    if delimiter.is_empty() {
        return None;
    }
    let opener_end = memchr::memchr(b'\n', &bytes[index..]).map(|offset| index + offset)?;
    if bytes[index..opener_end]
        .iter()
        .any(|byte| !byte.is_ascii_whitespace())
    {
        return None;
    }
    let mut line_start = opener_end + 1;
    while line_start < bytes.len() {
        let line_end = memchr::memchr(b'\n', &bytes[line_start..])
            .map(|offset| line_start + offset)
            .unwrap_or(bytes.len());
        let line = &bytes[line_start..line_end];
        let candidate = if indented {
            trim_ascii_whitespace(line)
        } else {
            line
        };
        if candidate == delimiter {
            return Some(line_end);
        }
        if line_end == bytes.len() {
            break;
        }
        line_start = line_end + 1;
    }
    None
}

fn trim_ascii_whitespace(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|byte| !byte.is_ascii_whitespace())
        .map(|position| position + 1)
        .unwrap_or(start);
    &bytes[start..end]
}

fn ruby_percent_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut index = start + 1;
    if !matches!(
        bytes.get(index),
        Some(b'q')
            | Some(b'Q')
            | Some(b'w')
            | Some(b'W')
            | Some(b'i')
            | Some(b'I')
            | Some(b'x')
            | Some(b'r')
            | Some(b's')
    ) {
        // A bare `%` is the modulo operator far more often than an untyped
        // `%{...}` literal; only explicit percent-literal forms are consumed
        // so code after an operator is never hidden.
        return None;
    }
    index += 1;
    let open = *bytes.get(index)?;
    let close = match open {
        b'(' => b')',
        b'[' => b']',
        b'{' => b'}',
        b'<' => b'>',
        b if b.is_ascii_alphanumeric() || b.is_ascii_whitespace() => return None,
        other => other,
    };
    let paired = close != open;
    let mut depth = 1usize;
    index += 1;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'\\' {
            index = (index + 2).min(bytes.len());
            continue;
        }
        if paired && byte == open {
            depth += 1;
            index += 1;
            continue;
        }
        if byte == close {
            depth = depth.saturating_sub(1);
            index += 1;
            if depth == 0 {
                return Some(index);
            }
            continue;
        }
        index += 1;
    }
    Some(bytes.len())
}

fn string_end(language: Language, text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    match language {
        Language::Rust => rust_string_end(bytes, start),
        Language::Python => python_string_end(bytes, text, start),
        Language::JavaScript | Language::TypeScript | Language::Go => {
            let byte = bytes[start];
            if byte == b'"' || byte == b'\'' {
                Some(scan_quoted(bytes, start, byte, false))
            } else if byte == b'`' {
                Some(scan_quoted(bytes, start, byte, true))
            } else {
                None
            }
        }
        Language::C | Language::Cpp => {
            if bytes[start] == b'R' && bytes.get(start + 1) == Some(&b'"') {
                cpp_raw_string_end(bytes, start)
            } else {
                let byte = bytes[start];
                if byte == b'"' || byte == b'\'' {
                    Some(scan_quoted(bytes, start, byte, false))
                } else {
                    None
                }
            }
        }
        Language::Java | Language::Kotlin => triple_or_quoted(bytes, start, b'"'),
        Language::Ruby => {
            let byte = bytes[start];
            if byte == b'<' && bytes.get(start + 1) == Some(&b'<') {
                ruby_heredoc_end(bytes, start)
            } else if byte == b'%' {
                ruby_percent_string_end(bytes, start)
            } else if matches!(byte, b'"' | b'\'' | b'`') {
                Some(scan_quoted(bytes, start, byte, true))
            } else {
                None
            }
        }
        Language::Swift => triple_or_quoted(bytes, start, b'"'),
        Language::Markdown | Language::Unknown => None,
    }
}

fn triple_or_quoted(bytes: &[u8], start: usize, quote: u8) -> Option<usize> {
    if bytes[start] != quote {
        return None;
    }
    if bytes.get(start + 1) == Some(&quote) && bytes.get(start + 2) == Some(&quote) {
        Some(scan_triple(bytes, start, quote))
    } else {
        Some(scan_quoted(bytes, start, quote, false))
    }
}

fn python_string_end(bytes: &[u8], text: &str, start: usize) -> Option<usize> {
    let byte = bytes[start];
    if byte == b'"' || byte == b'\'' {
        if bytes.get(start + 1) == Some(&byte) && bytes.get(start + 2) == Some(&byte) {
            return Some(scan_triple(bytes, start, byte));
        }
        return Some(scan_quoted(bytes, start, byte, false));
    }

    if !is_ident_start(byte) {
        return None;
    }
    let prefix_end = ident_end(bytes, start, Language::Python);
    let prefix = &text[start..prefix_end];
    let lower = prefix.to_ascii_lowercase();
    if !matches!(
        lower.as_str(),
        "r" | "b" | "u" | "f" | "br" | "rb" | "fr" | "rf"
    ) {
        return None;
    }
    let quote = *bytes.get(prefix_end)?;
    if quote != b'"' && quote != b'\'' {
        return None;
    }
    if bytes.get(prefix_end + 1) == Some(&quote) && bytes.get(prefix_end + 2) == Some(&quote) {
        Some(scan_triple(bytes, prefix_end, quote))
    } else {
        Some(scan_quoted(bytes, prefix_end, quote, false))
    }
}

fn rust_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    let byte = bytes[start];
    if byte == b'"' {
        return Some(scan_quoted(bytes, start, b'"', false));
    }
    if byte == b'\'' {
        return scan_rust_char(bytes, start);
    }

    let mut index = start;
    if byte == b'b' || byte == b'c' {
        index += 1;
    }
    if bytes.get(index) != Some(&b'r') {
        return None;
    }
    index += 1;
    let mut hashes = 0usize;
    while bytes.get(index) == Some(&b'#') {
        hashes += 1;
        index += 1;
    }
    if bytes.get(index) != Some(&b'"') {
        return None;
    }
    Some(scan_rust_raw(bytes, index, hashes))
}

fn scan_rust_char(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start + 1) == Some(&b'\\') {
        let mut index = start + 2;
        while index < bytes.len() {
            if bytes[index] == b'\'' {
                return Some(index + 1);
            }
            if bytes[index] == b'\n' {
                return None;
            }
            index += 1;
        }
        return None;
    }
    match (bytes.get(start + 1), bytes.get(start + 2)) {
        (Some(_), Some(b'\'')) => Some(start + 3),
        _ => None,
    }
}

fn scan_rust_raw(bytes: &[u8], quote: usize, hashes: usize) -> usize {
    let mut index = quote + 1;
    while index < bytes.len() {
        if bytes[index] == b'"' {
            let mut matched = 0usize;
            while matched < hashes && bytes.get(index + 1 + matched) == Some(&b'#') {
                matched += 1;
            }
            if matched == hashes {
                return index + 1 + hashes;
            }
        }
        index += 1;
    }
    bytes.len()
}

fn cpp_raw_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    let open = memchr::memchr(b'(', &bytes[start + 2..]).map(|offset| start + 2 + offset)?;
    if open - (start + 2) > 16 {
        return None;
    }
    let delimiter = &bytes[start + 2..open];
    let mut index = open + 1;
    while index < bytes.len() {
        if bytes[index] == b')' {
            let mut matched = 0usize;
            while matched < delimiter.len()
                && bytes.get(index + 1 + matched) == Some(&delimiter[matched])
            {
                matched += 1;
            }
            if matched == delimiter.len() && bytes.get(index + 1 + matched) == Some(&b'"') {
                return Some(index + 2 + matched);
            }
        }
        index += 1;
    }
    Some(bytes.len())
}

fn scan_quoted(bytes: &[u8], start: usize, quote: u8, allow_newline: bool) -> usize {
    let mut index = start + 1;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'\\' {
            index = (index + 2).min(bytes.len());
            continue;
        }
        if byte == quote {
            return index + 1;
        }
        if !allow_newline && byte == b'\n' {
            return index;
        }
        index += 1;
    }
    bytes.len()
}

fn scan_triple(bytes: &[u8], start: usize, quote: u8) -> usize {
    let mut index = start + 3;
    while index + 2 < bytes.len() {
        if bytes[index] == quote && bytes[index + 1] == quote && bytes[index + 2] == quote {
            return index + 3;
        }
        index += 1;
    }
    bytes.len()
}

fn number_end(bytes: &[u8], start: usize) -> usize {
    let mut index = start + 1;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.') {
            index += 1;
        } else {
            break;
        }
    }
    index
}

fn ident_end(bytes: &[u8], start: usize, language: Language) -> usize {
    let mut index = start + 1;
    while index < bytes.len() && is_ident_continue(bytes[index]) {
        index += 1;
    }
    if language == Language::Ruby && matches!(bytes.get(index), Some(b'?') | Some(b'!')) {
        index += 1;
    }
    index
}

fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_' || byte == b'$'
}

fn is_ident_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'$'
}

fn is_punctuation(byte: u8) -> bool {
    matches!(
        byte,
        b'{' | b'}'
            | b'('
            | b')'
            | b'['
            | b']'
            | b';'
            | b':'
            | b'='
            | b'<'
            | b'>'
            | b','
            | b'.'
            | b'&'
            | b'*'
            | b'+'
            | b'-'
            | b'/'
            | b'%'
            | b'!'
            | b'?'
            | b'|'
            | b'^'
            | b'~'
            | b'@'
            | b'#'
    )
}

fn starts_with_uppercase(word: &str) -> bool {
    word.chars().next().is_some_and(char::is_uppercase)
}

fn is_type_language(language: Language) -> bool {
    matches!(
        language,
        Language::Rust
            | Language::JavaScript
            | Language::TypeScript
            | Language::Go
            | Language::C
            | Language::Cpp
            | Language::Java
            | Language::Kotlin
            | Language::Swift
    )
}

fn line_starts(text: &str) -> Vec<usize> {
    let mut starts = Vec::with_capacity(memchr::memchr_iter(b'\n', text.as_bytes()).count() + 1);
    starts.push(0);
    for index in memchr::memchr_iter(b'\n', text.as_bytes()) {
        starts.push(index + 1);
    }
    starts
}

fn line_number(starts: &[usize], offset: usize) -> usize {
    starts.partition_point(|start| *start <= offset).max(1)
}

fn leading_indent(line: &str) -> usize {
    line.len() - line.trim_start_matches([' ', '\t']).len()
}

fn extract_from_tokens(text: &str, language: Language, tokens: &[Token<'_>]) -> Vec<Symbol> {
    let mut symbols = match language {
        Language::Rust => scan_rust(text, tokens),
        Language::Python => scan_python(text, tokens),
        Language::JavaScript | Language::TypeScript => scan_javascript(text, language, tokens),
        Language::Go => scan_go(text, tokens),
        Language::C | Language::Cpp | Language::Java | Language::Kotlin => {
            scan_c_family(text, language, tokens)
        }
        Language::Ruby => scan_ruby(text, tokens),
        Language::Swift => scan_swift(text, tokens),
        Language::Markdown | Language::Unknown => Vec::new(),
    };
    symbols.sort_by(|left, right| {
        left.start_line
            .cmp(&right.start_line)
            .then_with(|| right.end_line.cmp(&left.end_line))
            .then_with(|| left.name.cmp(&right.name))
    });
    symbols
}

fn scan_rust(text: &str, tokens: &[Token<'_>]) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        match token.text {
            "fn" => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, Language::Rust)
                {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        Language::Rust,
                        name_index,
                        name.text,
                        SymbolKind::Function,
                        token,
                    ));
                }
            }
            "struct" | "union" => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, Language::Rust)
                {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        Language::Rust,
                        name_index,
                        name.text,
                        SymbolKind::Struct,
                        token,
                    ));
                }
            }
            "enum" => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, Language::Rust)
                {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        Language::Rust,
                        name_index,
                        name.text,
                        SymbolKind::Enum,
                        token,
                    ));
                }
            }
            "trait" => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, Language::Rust)
                {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        Language::Rust,
                        name_index,
                        name.text,
                        SymbolKind::Trait,
                        token,
                    ));
                }
            }
            "mod" => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, Language::Rust)
                {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        Language::Rust,
                        name_index,
                        name.text,
                        SymbolKind::Module,
                        token,
                    ));
                }
            }
            "type" => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, Language::Rust)
                {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        Language::Rust,
                        name_index,
                        name.text,
                        SymbolKind::Type,
                        token,
                    ));
                }
            }
            "impl" => {
                if let Some((name_index, name)) = rust_impl_name(tokens, index + 1) {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        Language::Rust,
                        name_index,
                        name.text,
                        SymbolKind::Impl,
                        token,
                    ));
                }
            }
            _ => {}
        }
    }
    symbols
}

fn rust_impl_name<'a>(tokens: &'a [Token<'a>], mut index: usize) -> Option<(usize, &'a Token<'a>)> {
    if tokens.get(index).map(|token| token.text) == Some("<") {
        index = skip_angle_group(tokens, index)?;
    }
    let mut candidate: Option<(usize, &Token<'a>)> = None;
    while let Some(token) = tokens.get(index) {
        match token.text {
            "{" | ";" => break,
            "for" => candidate = None,
            "<" => {
                index = skip_angle_group(tokens, index)?;
                continue;
            }
            _ if token.kind == TokenKind::Ident && !is_keyword(Language::Rust, token.text) => {
                candidate = Some((index, token));
            }
            _ => {}
        }
        index += 1;
    }
    candidate
}

fn scan_python(text: &str, tokens: &[Token<'_>]) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        match token.text {
            "class" => {
                if let Some((_name_index, name)) =
                    next_decl_name(tokens, index + 1, Language::Python)
                {
                    let end_line = indentation_block_end(text, token.line, token.column, false);
                    symbols.push(Symbol::new(
                        name.text,
                        SymbolKind::Class,
                        token.line,
                        end_line,
                    ));
                }
            }
            "def" => {
                if let Some((_name_index, name)) =
                    next_decl_name(tokens, index + 1, Language::Python)
                {
                    let end_line = indentation_block_end(text, token.line, token.column, false);
                    symbols.push(Symbol::new(
                        name.text,
                        SymbolKind::Function,
                        token.line,
                        end_line,
                    ));
                }
            }
            _ => {}
        }
    }
    symbols
}

fn scan_javascript(text: &str, language: Language, tokens: &[Token<'_>]) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        match token.text {
            "class" => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, language) {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        language,
                        name_index,
                        name.text,
                        SymbolKind::Class,
                        token,
                    ));
                }
            }
            "interface" => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, language) {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        language,
                        name_index,
                        name.text,
                        SymbolKind::Interface,
                        token,
                    ));
                }
            }
            "enum" => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, language) {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        language,
                        name_index,
                        name.text,
                        SymbolKind::Enum,
                        token,
                    ));
                }
            }
            "function" => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, language) {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        language,
                        name_index,
                        name.text,
                        SymbolKind::Function,
                        token,
                    ));
                }
            }
            "type" if language == Language::TypeScript => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, language) {
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        language,
                        name_index,
                        name.text,
                        SymbolKind::Type,
                        token,
                    ));
                }
            }
            "const" => {
                if let Some((_name_index, name, body_index)) =
                    javascript_const_function(tokens, index + 1, language)
                {
                    let end_line = find_declaration_end(
                        text,
                        tokens,
                        language,
                        body_index,
                        token.line,
                        token.column,
                    );
                    symbols.push(Symbol::new(
                        name.text,
                        SymbolKind::Function,
                        token.line,
                        end_line,
                    ));
                }
            }
            _ => {}
        }
    }
    symbols
}

fn javascript_const_function<'a>(
    tokens: &'a [Token<'a>],
    start: usize,
    language: Language,
) -> Option<(usize, &'a Token<'a>, usize)> {
    let (name_index, name) = next_decl_name(tokens, start, language)?;
    let mut index = name_index + 1;
    while let Some(token) = tokens.get(index) {
        match token.text {
            "=" => break,
            ";" | "{" | "}" => return None,
            _ => index += 1,
        }
    }
    index += 1;
    if tokens.get(index).map(|token| token.text) == Some("async") {
        index += 1;
    }
    if tokens.get(index).map(|token| token.text) == Some("<") {
        index = skip_angle_group(tokens, index)?;
    }

    if tokens.get(index).map(|token| token.text) == Some("function") {
        return Some((name_index, name, index));
    }
    if tokens.get(index).map(|token| token.text) != Some("(") {
        return None;
    }
    index = skip_paren_group(tokens, index)?;
    while let Some(token) = tokens.get(index) {
        match token.text {
            "=" if tokens.get(index + 1).map(|next| next.text) == Some(">") => {
                return Some((name_index, name, index + 2));
            }
            ";" | "{" => return None,
            _ => index += 1,
        }
    }
    None
}

fn scan_go(text: &str, tokens: &[Token<'_>]) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        match token.text {
            "func" => {
                let mut cursor = index + 1;
                if tokens.get(cursor).map(|token| token.text) == Some("(") {
                    let Some(after_receiver) = skip_paren_group(tokens, cursor) else {
                        continue;
                    };
                    cursor = after_receiver;
                }
                let Some(name) = tokens.get(cursor) else {
                    continue;
                };
                if name.kind != TokenKind::Ident || name.text == "(" {
                    continue;
                }
                symbols.push(make_braced_symbol(
                    text,
                    tokens,
                    Language::Go,
                    cursor,
                    name.text,
                    SymbolKind::Function,
                    token,
                ));
            }
            "type" => {
                if let Some((name_index, name)) = next_decl_name(tokens, index + 1, Language::Go) {
                    let kind = match tokens.get(name_index + 1).map(|token| token.text) {
                        Some("struct") => SymbolKind::Struct,
                        Some("interface") => SymbolKind::Interface,
                        _ => SymbolKind::Type,
                    };
                    symbols.push(make_braced_symbol(
                        text,
                        tokens,
                        Language::Go,
                        name_index,
                        name.text,
                        kind,
                        token,
                    ));
                }
            }
            _ => {}
        }
    }
    symbols
}

fn scan_c_family(text: &str, language: Language, tokens: &[Token<'_>]) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        if token.text == "class"
            && index
                .checked_sub(1)
                .and_then(|previous| tokens.get(previous))
                .is_some_and(|previous| previous.text == "enum")
        {
            // `enum class Foo` / `enum struct Foo`: the class/struct token is
            // part of the enum declaration, not a second declaration.
            continue;
        }
        let kind = match token.text {
            "class" => Some(SymbolKind::Class),
            "struct" => Some(SymbolKind::Struct),
            "enum" => Some(SymbolKind::Enum),
            "namespace" => Some(SymbolKind::Module),
            "interface" => Some(SymbolKind::Interface),
            "record" => Some(SymbolKind::Struct),
            "object" if language == Language::Kotlin => Some(SymbolKind::Class),
            "fun" if language == Language::Kotlin => Some(SymbolKind::Function),
            _ => None,
        };
        let Some(kind) = kind else {
            continue;
        };
        let Some((name_index, name)) = next_decl_name(tokens, index + 1, language) else {
            continue;
        };
        symbols.push(make_braced_symbol(
            text, tokens, language, name_index, name.text, kind, token,
        ));
    }
    symbols
}

fn scan_ruby(text: &str, tokens: &[Token<'_>]) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        let kind = match token.text {
            "class" => SymbolKind::Class,
            "module" => SymbolKind::Module,
            "def" => SymbolKind::Function,
            _ => continue,
        };
        let mut cursor = index + 1;
        if tokens.get(cursor).map(|token| token.text) == Some("<<") {
            continue;
        }
        if tokens.get(cursor).map(|token| token.text) == Some("self")
            && tokens.get(cursor + 1).map(|token| token.text) == Some(".")
        {
            cursor += 2;
        }
        let Some(name) = tokens.get(cursor) else {
            continue;
        };
        if name.kind != TokenKind::Ident {
            continue;
        }
        let end_line = indentation_block_end(text, token.line, token.column, true);
        symbols.push(Symbol::new(name.text, kind, token.line, end_line));
    }
    symbols
}

fn scan_swift(text: &str, tokens: &[Token<'_>]) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        let kind = match token.text {
            "class" => SymbolKind::Class,
            "struct" => SymbolKind::Struct,
            "enum" => SymbolKind::Enum,
            "protocol" => SymbolKind::Protocol,
            "extension" => SymbolKind::Impl,
            "func" => SymbolKind::Function,
            _ => continue,
        };
        let Some((name_index, name)) = next_decl_name(tokens, index + 1, Language::Swift) else {
            continue;
        };
        symbols.push(make_braced_symbol(
            text,
            tokens,
            Language::Swift,
            name_index,
            name.text,
            kind,
            token,
        ));
    }
    symbols
}

fn make_braced_symbol(
    text: &str,
    tokens: &[Token<'_>],
    language: Language,
    name_index: usize,
    name: &str,
    kind: SymbolKind,
    declaration: &Token<'_>,
) -> Symbol {
    let end_line = find_declaration_end(
        text,
        tokens,
        language,
        name_index + 1,
        declaration.line,
        declaration.column,
    );
    Symbol::new(name, kind, declaration.line, end_line)
}

fn find_declaration_end(
    text: &str,
    tokens: &[Token<'_>],
    language: Language,
    start_index: usize,
    start_line: usize,
    start_column: usize,
) -> usize {
    let mut depth = 0usize;
    let mut opened = false;
    let mut last_line = start_line;
    for token in tokens.iter().skip(start_index) {
        if opened {
            if token.text == "{" {
                depth += 1;
            } else if token.text == "}" {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return token.line;
                }
            }
            last_line = token.line;
            continue;
        }
        if token.text == "{" {
            opened = true;
            depth = 1;
            last_line = token.line;
        } else if token.text == ";" {
            return token.line;
        } else if token.line > start_line
            && token.column <= start_column
            && is_declaration_keyword(language, token.text)
        {
            return last_line.max(start_line);
        } else {
            last_line = token.line;
        }
    }
    let _ = text;
    last_line.max(start_line)
}

fn is_declaration_keyword(language: Language, text: &str) -> bool {
    match language {
        Language::Rust => matches!(
            text,
            "fn" | "struct" | "enum" | "trait" | "impl" | "mod" | "type" | "union"
        ),
        Language::Python => matches!(text, "class" | "def"),
        Language::JavaScript | Language::TypeScript => matches!(
            text,
            "class" | "interface" | "function" | "enum" | "const" | "let" | "var" | "type"
        ),
        Language::Go => matches!(text, "func" | "type"),
        Language::C | Language::Cpp | Language::Java | Language::Kotlin => matches!(
            text,
            "class" | "struct" | "enum" | "namespace" | "interface" | "record" | "object" | "fun"
        ),
        Language::Ruby => matches!(text, "class" | "module" | "def"),
        Language::Swift => matches!(
            text,
            "class"
                | "struct"
                | "enum"
                | "protocol"
                | "extension"
                | "func"
                | "init"
                | "deinit"
                | "subscript"
                | "var"
                | "let"
        ),
        Language::Markdown | Language::Unknown => false,
    }
}

fn next_decl_name<'a>(
    tokens: &'a [Token<'a>],
    start: usize,
    language: Language,
) -> Option<(usize, &'a Token<'a>)> {
    for (offset, token) in tokens.iter().enumerate().skip(start) {
        match token.text {
            ";" | "{" | "}" | "=" => return None,
            _ => {}
        }
        if token.kind != TokenKind::Ident {
            continue;
        }
        if is_keyword(language, token.text) {
            continue;
        }
        return Some((offset, token));
    }
    None
}

fn skip_angle_group(tokens: &[Token<'_>], start: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (offset, token) in tokens.iter().enumerate().skip(start) {
        match token.text {
            "<" => depth += 1,
            ">" => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(offset + 1);
                }
            }
            ";" | "{" | "}" => return None,
            _ => {}
        }
    }
    None
}

fn skip_paren_group(tokens: &[Token<'_>], start: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (offset, token) in tokens.iter().enumerate().skip(start) {
        match token.text {
            "(" => depth += 1,
            ")" => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(offset + 1);
                }
            }
            ";" | "{" | "}" => return None,
            _ => {}
        }
    }
    None
}

fn indentation_block_end(
    text: &str,
    start_line: usize,
    start_indent: usize,
    include_end_keyword: bool,
) -> usize {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut end_line = start_line;
    let mut index = start_line;
    while index < lines.len() {
        let line = lines[index];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            index += 1;
            continue;
        }
        let indent = leading_indent(line);
        if include_end_keyword && indent <= start_indent && trimmed.starts_with("end") {
            let after = trimmed.strip_prefix("end").unwrap_or_default();
            if after.is_empty() || after.starts_with(|character: char| !character.is_alphanumeric())
            {
                return index + 1;
            }
        }
        if indent <= start_indent {
            break;
        }
        end_line = index + 1;
        index += 1;
    }
    end_line.max(start_line)
}

fn markdown_analysis(text: &str) -> (Vec<Symbol>, Vec<HighlightSpan>) {
    let mut headings: Vec<(usize, usize, String)> = Vec::new();
    let mut highlights = Vec::new();
    let mut in_fence = false;
    let mut line_start = 0usize;
    let line_count = memchr::memchr_iter(b'\n', text.as_bytes()).count() + 1;

    for line in text.split('\n') {
        let line_end = line_start + line.trim_end_matches('\r').len();
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            line_start = line_start + line.len() + 1;
            continue;
        }
        if !in_fence {
            if let Some((level, name)) = markdown_heading(line) {
                let line_number =
                    memchr::memchr_iter(b'\n', &text.as_bytes()[..line_start]).count() + 1;
                headings.push((line_number, level, name.to_owned()));
                push_span(
                    &mut highlights,
                    line_start,
                    line_end,
                    HighlightKind::Heading,
                );
            }
        }
        line_start = line_start + line.len() + 1;
    }

    let mut symbols = Vec::with_capacity(headings.len());
    for (index, (line, level, name)) in headings.iter().enumerate() {
        let end_line = headings
            .iter()
            .skip(index + 1)
            .find(|(_, next_level, _)| next_level <= level)
            .map(|(next_line, _, _)| next_line.saturating_sub(1))
            .unwrap_or(line_count)
            .max(*line);
        symbols.push(Symbol::new(name, SymbolKind::Heading, *line, end_line));
    }
    (symbols, highlights)
}

fn markdown_heading(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start();
    let indent = line.len() - trimmed.len();
    if indent > 3 {
        return None;
    }
    let hashes = trimmed.bytes().take_while(|byte| *byte == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.is_empty() && !rest.starts_with([' ', '\t']) {
        return None;
    }
    let name = rest.trim().trim_end_matches('#').trim();
    if name.is_empty() {
        return None;
    }
    Some((hashes, name))
}

fn is_keyword(language: Language, word: &str) -> bool {
    match language {
        Language::Rust => matches!(
            word,
            "as" | "async"
                | "await"
                | "break"
                | "const"
                | "continue"
                | "crate"
                | "dyn"
                | "else"
                | "enum"
                | "extern"
                | "false"
                | "fn"
                | "for"
                | "if"
                | "impl"
                | "in"
                | "let"
                | "loop"
                | "match"
                | "mod"
                | "move"
                | "mut"
                | "pub"
                | "ref"
                | "return"
                | "self"
                | "Self"
                | "static"
                | "struct"
                | "super"
                | "trait"
                | "true"
                | "type"
                | "unsafe"
                | "use"
                | "where"
                | "while"
                | "union"
        ),
        Language::Python => matches!(
            word,
            "and"
                | "as"
                | "assert"
                | "async"
                | "await"
                | "break"
                | "class"
                | "continue"
                | "def"
                | "del"
                | "elif"
                | "else"
                | "except"
                | "False"
                | "finally"
                | "for"
                | "from"
                | "global"
                | "if"
                | "import"
                | "in"
                | "is"
                | "lambda"
                | "None"
                | "nonlocal"
                | "not"
                | "or"
                | "pass"
                | "raise"
                | "return"
                | "True"
                | "try"
                | "while"
                | "with"
                | "yield"
        ),
        Language::JavaScript | Language::TypeScript => matches!(
            word,
            "as" | "async"
                | "await"
                | "break"
                | "case"
                | "catch"
                | "class"
                | "const"
                | "continue"
                | "debugger"
                | "declare"
                | "default"
                | "delete"
                | "do"
                | "else"
                | "enum"
                | "export"
                | "extends"
                | "false"
                | "finally"
                | "for"
                | "function"
                | "if"
                | "implements"
                | "import"
                | "in"
                | "instanceof"
                | "interface"
                | "keyof"
                | "let"
                | "namespace"
                | "never"
                | "new"
                | "null"
                | "of"
                | "private"
                | "protected"
                | "public"
                | "readonly"
                | "return"
                | "satisfies"
                | "static"
                | "super"
                | "switch"
                | "this"
                | "throw"
                | "true"
                | "try"
                | "type"
                | "typeof"
                | "undefined"
                | "unknown"
                | "var"
                | "void"
                | "while"
                | "with"
                | "yield"
        ),
        Language::Go => matches!(
            word,
            "break"
                | "case"
                | "chan"
                | "const"
                | "continue"
                | "default"
                | "defer"
                | "else"
                | "fallthrough"
                | "false"
                | "for"
                | "func"
                | "go"
                | "goto"
                | "if"
                | "import"
                | "interface"
                | "map"
                | "nil"
                | "package"
                | "range"
                | "return"
                | "select"
                | "struct"
                | "switch"
                | "true"
                | "type"
                | "var"
        ),
        Language::C => matches!(
            word,
            "auto"
                | "break"
                | "case"
                | "char"
                | "const"
                | "continue"
                | "default"
                | "do"
                | "double"
                | "else"
                | "enum"
                | "extern"
                | "float"
                | "for"
                | "goto"
                | "if"
                | "inline"
                | "int"
                | "long"
                | "register"
                | "restrict"
                | "return"
                | "short"
                | "signed"
                | "sizeof"
                | "static"
                | "struct"
                | "switch"
                | "typedef"
                | "union"
                | "unsigned"
                | "void"
                | "volatile"
                | "while"
        ),
        Language::Cpp => matches!(
            word,
            "alignas"
                | "alignof"
                | "auto"
                | "bool"
                | "break"
                | "case"
                | "catch"
                | "char"
                | "class"
                | "co_await"
                | "co_return"
                | "co_yield"
                | "concept"
                | "const"
                | "constexpr"
                | "const_cast"
                | "continue"
                | "decltype"
                | "default"
                | "delete"
                | "do"
                | "double"
                | "dynamic_cast"
                | "else"
                | "enum"
                | "explicit"
                | "extern"
                | "false"
                | "final"
                | "float"
                | "for"
                | "friend"
                | "goto"
                | "if"
                | "inline"
                | "int"
                | "long"
                | "mutable"
                | "namespace"
                | "new"
                | "noexcept"
                | "nullptr"
                | "operator"
                | "override"
                | "private"
                | "protected"
                | "public"
                | "register"
                | "reinterpret_cast"
                | "requires"
                | "return"
                | "short"
                | "signed"
                | "sizeof"
                | "static"
                | "static_cast"
                | "struct"
                | "switch"
                | "template"
                | "this"
                | "throw"
                | "true"
                | "try"
                | "typedef"
                | "typename"
                | "union"
                | "unsigned"
                | "using"
                | "virtual"
                | "void"
                | "volatile"
                | "while"
        ),
        Language::Java => matches!(
            word,
            "abstract"
                | "assert"
                | "boolean"
                | "break"
                | "byte"
                | "case"
                | "catch"
                | "char"
                | "class"
                | "const"
                | "continue"
                | "default"
                | "do"
                | "double"
                | "else"
                | "enum"
                | "extends"
                | "false"
                | "final"
                | "finally"
                | "float"
                | "for"
                | "goto"
                | "if"
                | "implements"
                | "import"
                | "instanceof"
                | "int"
                | "interface"
                | "long"
                | "native"
                | "new"
                | "null"
                | "package"
                | "permits"
                | "private"
                | "protected"
                | "public"
                | "record"
                | "return"
                | "sealed"
                | "short"
                | "static"
                | "strictfp"
                | "super"
                | "switch"
                | "synchronized"
                | "this"
                | "throw"
                | "throws"
                | "transient"
                | "true"
                | "try"
                | "var"
                | "void"
                | "volatile"
                | "while"
        ),
        Language::Kotlin => matches!(
            word,
            "abstract"
                | "actual"
                | "annotation"
                | "as"
                | "break"
                | "by"
                | "catch"
                | "class"
                | "companion"
                | "const"
                | "constructor"
                | "continue"
                | "crossinline"
                | "data"
                | "delegate"
                | "do"
                | "dynamic"
                | "else"
                | "enum"
                | "expect"
                | "external"
                | "false"
                | "field"
                | "file"
                | "final"
                | "finally"
                | "for"
                | "fun"
                | "get"
                | "if"
                | "import"
                | "in"
                | "infix"
                | "init"
                | "inline"
                | "inner"
                | "interface"
                | "internal"
                | "is"
                | "lateinit"
                | "noinline"
                | "null"
                | "object"
                | "open"
                | "operator"
                | "out"
                | "override"
                | "package"
                | "param"
                | "private"
                | "property"
                | "protected"
                | "public"
                | "receiver"
                | "reified"
                | "return"
                | "sealed"
                | "set"
                | "setparam"
                | "super"
                | "suspend"
                | "tailrec"
                | "this"
                | "throw"
                | "true"
                | "try"
                | "typealias"
                | "typeof"
                | "val"
                | "var"
                | "vararg"
                | "when"
                | "where"
                | "while"
        ),
        Language::Ruby => matches!(
            word,
            "alias"
                | "and"
                | "attr_accessor"
                | "attr_reader"
                | "attr_writer"
                | "begin"
                | "break"
                | "case"
                | "class"
                | "def"
                | "defined?"
                | "do"
                | "else"
                | "elsif"
                | "end"
                | "ensure"
                | "false"
                | "for"
                | "if"
                | "in"
                | "lambda"
                | "module"
                | "next"
                | "nil"
                | "not"
                | "or"
                | "private"
                | "proc"
                | "protected"
                | "public"
                | "redo"
                | "require"
                | "rescue"
                | "retry"
                | "return"
                | "self"
                | "super"
                | "then"
                | "true"
                | "undef"
                | "unless"
                | "until"
                | "when"
                | "while"
                | "yield"
        ),
        Language::Swift => matches!(
            word,
            "actor"
                | "any"
                | "as"
                | "associatedtype"
                | "async"
                | "await"
                | "break"
                | "case"
                | "catch"
                | "class"
                | "continue"
                | "default"
                | "defer"
                | "deinit"
                | "do"
                | "else"
                | "enum"
                | "extension"
                | "fallthrough"
                | "false"
                | "fileprivate"
                | "for"
                | "func"
                | "guard"
                | "if"
                | "import"
                | "in"
                | "init"
                | "inout"
                | "internal"
                | "is"
                | "let"
                | "nil"
                | "open"
                | "operator"
                | "private"
                | "protocol"
                | "public"
                | "repeat"
                | "rethrows"
                | "return"
                | "self"
                | "Self"
                | "some"
                | "static"
                | "struct"
                | "subscript"
                | "super"
                | "switch"
                | "throw"
                | "throws"
                | "true"
                | "try"
                | "typealias"
                | "var"
                | "where"
                | "while"
        ),
        Language::Markdown | Language::Unknown => false,
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;

    fn names(path: &str, text: &str) -> Vec<(String, SymbolKind, usize, usize)> {
        extract_symbols(path, text)
            .into_iter()
            .map(|symbol| (symbol.name, symbol.kind, symbol.start_line, symbol.end_line))
            .collect()
    }

    fn assert_no_names(symbols: &[(String, SymbolKind, usize, usize)], forbidden: &[&str]) {
        for (name, _, _, _) in symbols {
            for forbidden_name in forbidden {
                assert_ne!(
                    name, forbidden_name,
                    "declaration inside a comment/string became a symbol"
                );
            }
        }
    }

    fn assert_spans_are_safe(text: &str, spans: &[HighlightSpan]) {
        let mut previous_end = 0;
        for span in spans {
            assert!(span.start < span.end, "empty/inverted span: {span:?}");
            assert!(span.end <= text.len(), "span past EOF: {span:?}");
            assert!(
                text.is_char_boundary(span.start),
                "span starts inside a UTF-8 character: {span:?}"
            );
            assert!(
                text.is_char_boundary(span.end),
                "span ends inside a UTF-8 character: {span:?}"
            );
            assert!(
                span.start >= previous_end,
                "overlapping or unsorted spans: {span:?}"
            );
            previous_end = span.end;
        }
    }

    fn kinds(spans: &[HighlightSpan]) -> Vec<HighlightKind> {
        let mut result: Vec<HighlightKind> = spans.iter().map(|span| span.kind).collect();
        result.sort_by_key(|kind| kind.as_str());
        result.dedup();
        result
    }

    #[test]
    fn language_matrix_is_explicit() {
        for (path, language) in [
            ("src/main.rs", Language::Rust),
            ("tools/run.py", Language::Python),
            ("web/app.js", Language::JavaScript),
            ("web/app.tsx", Language::TypeScript),
            ("cmd/server.go", Language::Go),
            ("native/a.c", Language::C),
            ("native/a.cpp", Language::Cpp),
            ("java/Foo.java", Language::Java),
            ("kotlin/Foo.kt", Language::Kotlin),
            ("script.rb", Language::Ruby),
            ("ios/App.swift", Language::Swift),
            ("README.md", Language::Markdown),
        ] {
            assert_eq!(language_for_path(path), language, "{path}");
        }
    }

    #[test]
    fn rust_symbols_ignore_comments_strings_and_resolve_braces() {
        let text = r#"mod util;
// fn fake() {}
/* struct Fake { } */
fn main() {
    let _ = "fn not_real() {}";
}
struct Foo { field: u8 }
enum Choice { A }
trait Marker {}
impl Foo {
    fn method() {}
}
"#;
        let symbols = names("src/main.rs", text);
        assert_no_names(&symbols, &["fake", "Fake", "not_real"]);
        assert_eq!(
            symbols,
            vec![
                ("util".to_owned(), SymbolKind::Module, 1, 1),
                ("main".to_owned(), SymbolKind::Function, 4, 6),
                ("Foo".to_owned(), SymbolKind::Struct, 7, 7),
                ("Choice".to_owned(), SymbolKind::Enum, 8, 8),
                ("Marker".to_owned(), SymbolKind::Trait, 9, 9),
                ("Foo".to_owned(), SymbolKind::Impl, 10, 12),
                ("method".to_owned(), SymbolKind::Function, 11, 11),
            ]
        );
    }

    #[test]
    fn python_symbols_use_indentation_ranges_and_skip_comments_strings() {
        let text = "# def fake(): pass\nclass Foo:\n    def method(self):\n        return \"def not_real(): pass\"\n\ndef top():\n    pass\n";
        let symbols = names("src/app.py", text);
        assert_no_names(&symbols, &["fake", "not_real"]);
        assert_eq!(
            symbols,
            vec![
                ("Foo".to_owned(), SymbolKind::Class, 2, 4),
                ("method".to_owned(), SymbolKind::Function, 3, 4),
                ("top".to_owned(), SymbolKind::Function, 6, 7),
            ]
        );
    }

    #[test]
    fn javascript_and_typescript_symbols_cover_exported_forms() {
        let text = r#"// function fake() {}
const s = "class Nope {}";
class Foo { method() {} }
function bar() {}
const baz = (x) => { return x; };
interface Shape { area: number }
type Alias = string;
"#;
        let symbols = names("src/app.tsx", text);
        assert_no_names(&symbols, &["fake", "Nope"]);
        assert_eq!(
            symbols,
            vec![
                ("Foo".to_owned(), SymbolKind::Class, 3, 3),
                ("bar".to_owned(), SymbolKind::Function, 4, 4),
                ("baz".to_owned(), SymbolKind::Function, 5, 5),
                ("Shape".to_owned(), SymbolKind::Interface, 6, 6),
                ("Alias".to_owned(), SymbolKind::Type, 7, 7),
            ]
        );
    }

    #[test]
    fn go_symbols_cover_func_receivers_and_types() {
        let text = r#"package main
// func fake() {}
func main() { s := "func nope() {}" }
type Foo struct { A int }
func (f *Foo) method() {}
"#;
        let symbols = names("cmd/main.go", text);
        assert_no_names(&symbols, &["fake", "nope"]);
        assert_eq!(
            symbols,
            vec![
                ("main".to_owned(), SymbolKind::Function, 3, 3),
                ("Foo".to_owned(), SymbolKind::Struct, 4, 4),
                ("method".to_owned(), SymbolKind::Function, 5, 5),
            ]
        );
    }

    #[test]
    fn c_and_cpp_symbols_skip_comments_strings_and_nested_braces() {
        let text = r#"/* class Fake {} */
class Foo {
public:
  void method() {}
};
struct Bar { int x; };
enum class Kind { A };
namespace ns { }
const char* s = "class Nope {}";
"#;
        let symbols = names("native/main.cpp", text);
        assert_no_names(&symbols, &["Fake", "Nope"]);
        assert_eq!(
            symbols,
            vec![
                ("Foo".to_owned(), SymbolKind::Class, 2, 5),
                ("Bar".to_owned(), SymbolKind::Struct, 6, 6),
                ("Kind".to_owned(), SymbolKind::Enum, 7, 7),
                ("ns".to_owned(), SymbolKind::Module, 8, 8),
            ]
        );
    }

    #[test]
    fn java_and_kotlin_symbols_cover_required_declarations() {
        let java = r#"// class Fake {}
public class Foo { String s = "class Nope {}"; }
interface Shape {}
enum Color { RED }
record Point(int x, int y) {}
"#;
        let java_symbols = names("java/Foo.java", java);
        assert_no_names(&java_symbols, &["Fake", "Nope"]);
        assert_eq!(
            java_symbols,
            vec![
                ("Foo".to_owned(), SymbolKind::Class, 2, 2),
                ("Shape".to_owned(), SymbolKind::Interface, 3, 3),
                ("Color".to_owned(), SymbolKind::Enum, 4, 4),
                ("Point".to_owned(), SymbolKind::Struct, 5, 5),
            ]
        );

        let kotlin = r#"// class Fake
data class Foo(val x: Int)
fun bar(): Int = 1
object Singleton
interface Shape
"#;
        let kotlin_symbols = names("kotlin/Foo.kt", kotlin);
        assert_no_names(&kotlin_symbols, &["Fake"]);
        assert_eq!(
            kotlin_symbols,
            vec![
                ("Foo".to_owned(), SymbolKind::Class, 2, 2),
                ("bar".to_owned(), SymbolKind::Function, 3, 3),
                ("Singleton".to_owned(), SymbolKind::Class, 4, 4),
                ("Shape".to_owned(), SymbolKind::Interface, 5, 5),
            ]
        );
    }

    #[test]
    fn ruby_symbols_include_end_keyword_lines() {
        let text =
            "# class Fake\nclass Foo\n  def bar\n    \"def nope\"\n  end\nend\nmodule M\nend\n";
        let symbols = names("script.rb", text);
        assert_no_names(&symbols, &["Fake", "nope"]);
        assert_eq!(
            symbols,
            vec![
                ("Foo".to_owned(), SymbolKind::Class, 2, 6),
                ("bar".to_owned(), SymbolKind::Function, 3, 5),
                ("M".to_owned(), SymbolKind::Module, 7, 8),
            ]
        );
    }

    #[test]
    fn swift_symbols_cover_required_declarations() {
        let text = r#"// class Fake {}
class Foo {
    func bar() { let s = "func nope() {}" }
}
struct S {}
enum E {}
protocol P {}
"#;
        let symbols = names("ios/App.swift", text);
        assert_no_names(&symbols, &["Fake", "nope"]);
        assert_eq!(
            symbols,
            vec![
                ("Foo".to_owned(), SymbolKind::Class, 2, 4),
                ("bar".to_owned(), SymbolKind::Function, 3, 3),
                ("S".to_owned(), SymbolKind::Struct, 5, 5),
                ("E".to_owned(), SymbolKind::Enum, 6, 6),
                ("P".to_owned(), SymbolKind::Protocol, 7, 7),
            ]
        );
    }

    #[test]
    fn markdown_headings_skip_fenced_code_blocks() {
        let text = "# Title\nintro\n```rust\n# fake\n```\n## Section\nbody\n# Next\n";
        let symbols = names("README.md", text);
        assert_no_names(&symbols, &["fake"]);
        assert_eq!(
            symbols,
            vec![
                ("Title".to_owned(), SymbolKind::Heading, 1, 7),
                ("Section".to_owned(), SymbolKind::Heading, 6, 7),
                ("Next".to_owned(), SymbolKind::Heading, 8, 9),
            ]
        );
    }

    #[test]
    fn highlight_spans_are_sorted_valid_and_cover_language_families() {
        let fixtures = [
            (
                "main.rs",
                "// note\nfn main() { let s = \"hi\"; let n = 42; }\n",
            ),
            ("main.py", "# note\nclass Foo:\n    pass\ns = \"hi\"\n"),
            ("main.js", "// note\nfunction f() { return `hi`; }\n"),
            (
                "main.go",
                "// note\ntype Foo struct { A int }\ns := \"hi\"\n",
            ),
            (
                "main.c",
                "/* note */\nstruct Foo { int a; };\nchar *s = \"hi\";\n",
            ),
            ("Main.java", "// note\nclass Foo { String s = \"hi\"; }\n"),
            ("Main.kt", "// note\nfun f() = \"hi\"\n"),
            ("main.rb", "# note\nclass Foo\n  s = \"hi\"\nend\n"),
            ("App.swift", "// note\nclass Foo { let s = \"hi\" }\n"),
            ("README.md", "# Heading\nbody\n"),
        ];
        for (path, text) in fixtures {
            let spans = highlight_spans(path, text);
            assert!(!spans.is_empty(), "{path} produced no highlight spans");
            assert_spans_are_safe(text, &spans);
            let kinds = kinds(&spans);
            if path.ends_with(".md") {
                assert!(kinds.contains(&HighlightKind::Heading));
            } else {
                assert!(kinds.contains(&HighlightKind::Comment), "{path}");
                assert!(kinds.contains(&HighlightKind::String), "{path}");
                assert!(kinds.contains(&HighlightKind::Keyword), "{path}");
            }
        }
    }

    #[test]
    fn highlight_spans_do_not_split_multibyte_utf8() {
        let text = "// héllo 日本語\nfn main() { let s = \"😀 café\"; }\n";
        let spans = highlight_spans("main.rs", text);
        assert_spans_are_safe(text, &spans);
    }

    #[test]
    fn symbol_index_resolves_first_last_and_between_siblings() {
        let symbols = extract_symbols(
            "main.rs",
            "struct Outer {\n    fn first() {\n    }\n\n    fn second() {\n    }\n}\n",
        );
        let index = SymbolIndex::new(symbols);
        let outer = index.enclosing(1).expect("line 1 is in Outer");
        assert_eq!(outer.name, "Outer");
        let first = index.enclosing(2).expect("first method start line");
        assert_eq!(first.name, "first");
        let last = index.enclosing(3).expect("first method last line");
        assert_eq!(last.name, "first");
        let between = index.enclosing(4).expect("blank line between siblings");
        assert_eq!(between.name, "Outer");
        let second = index.enclosing(5).expect("second method");
        assert_eq!(second.name, "second");
        assert!(index.enclosing(100).is_none());
    }

    #[test]
    fn ruby_block_comments_heredocs_and_percent_strings_hide_declarations() {
        let text = "=begin\nclass Fake\n=end\nclass Real\n  def run\n    sql = <<~SQL\n      class Nope\n    SQL\n    label = %q{def nope}\n  end\nend\n";
        let symbols = names("script.rb", text);
        assert_no_names(&symbols, &["Fake", "Nope", "nope"]);
        assert_eq!(
            symbols,
            vec![
                ("Real".to_owned(), SymbolKind::Class, 4, 11),
                ("run".to_owned(), SymbolKind::Function, 5, 10),
            ]
        );
    }

    #[test]
    fn unknown_extensions_produce_no_symbols_or_highlights() {
        assert!(extract_symbols("data.bin", "fn fake() {}").is_empty());
        assert!(highlight_spans("data.bin", "fn fake() {}").is_empty());
    }
}
