#![forbid(unsafe_code)]

//! Trigram planning for the literal-search prefilter (D-10).
//!
//! [`fts_trigram`](crate::db::schema) is built with `detail='none'`, so phrase
//! queries are unavailable. The prefilter is therefore a boolean expression of
//! single-token, double-quoted trigrams joined by `AND`:
//!
//! ```text
//! "foo" AND "oo_" AND "o_b" ...
//! ```
//!
//! A short literal (fewer than 3 Unicode scalars) produces no plan and takes
//! the bounded-scan path instead. Longer literals contribute all trigrams up to
//! [`MAX_TRIGRAMS`], or exactly [`MAX_TRIGRAMS`] evenly spaced trigrams when
//! there are more. Every occurrence of the literal contains every selected
//! trigram, so the `AND` expression is a sound candidate filter; exact
//! verification still happens in Rust (`memchr::memmem`).
//!
//! Regex prefix/suffix alternatives from
//! `regex_syntax::hir::literal::Extractor` are represented as multiple plans
//! combined with `OR`: every match starts (or ends) with one of the
//! alternatives, so every match is covered by at least one plan.

use std::collections::HashSet;

pub use crate::search::MAX_TRIGRAMS;

/// A trigram candidate filter ready for `fts_trigram MATCH`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrigramPlan {
    /// Selected trigrams in source order, without duplicates.
    pub trigrams: Vec<String>,
    /// FTS5 boolean expression, e.g. `"abc" AND "bcd"`.
    pub expression: String,
}

impl TrigramPlan {
    /// Build a plan for `text`, or `None` when it has fewer than 3 scalars.
    pub fn new(text: &str) -> Option<Self> {
        let trigrams = extract_trigrams(text);
        if trigrams.is_empty() {
            return None;
        }
        Some(Self {
            expression: build_match_expression(&trigrams),
            trigrams,
        })
    }
}

/// Build a plan for `text`, or `None` when it has fewer than 3 scalars.
pub fn plan(text: &str) -> Option<TrigramPlan> {
    TrigramPlan::new(text)
}

/// Extract up to [`MAX_TRIGRAMS`] trigrams from `text` (D-10).
///
/// Trigrams are sequences of three Unicode scalar values, matching the FTS5
/// `trigram` tokenizer. When the literal contains more than [`MAX_TRIGRAMS`]
/// trigrams, [`MAX_TRIGRAMS`] evenly spaced ones (including the first and last)
/// are selected.
pub fn extract_trigrams(text: &str) -> Vec<String> {
    let characters: Vec<char> = text.chars().collect();
    if characters.len() < 3 {
        return Vec::new();
    }

    let all: Vec<String> = characters
        .windows(3)
        .map(|window| window.iter().collect())
        .collect();

    let selected: Vec<String> = if all.len() <= MAX_TRIGRAMS {
        all
    } else {
        (0..MAX_TRIGRAMS)
            .map(|index| {
                let position = index * (all.len() - 1) / (MAX_TRIGRAMS - 1);
                all[position].clone()
            })
            .collect()
    };

    let mut seen = HashSet::with_capacity(selected.len());
    selected
        .into_iter()
        .filter(|trigram| seen.insert(trigram.clone()))
        .collect()
}

/// Build the FTS5 `MATCH` expression for `trigrams`.
///
/// Embedded double quotes are escaped by doubling, as required inside an FTS5
/// quoted string. The result is one token per trigram joined by `AND`; it is
/// never an FTS5 phrase query (unsupported under `detail='none'`).
pub fn build_match_expression(trigrams: &[String]) -> String {
    trigrams
        .iter()
        .map(|trigram| quote_token(trigram))
        .collect::<Vec<_>>()
        .join(" AND ")
}

/// Combine alternative plans with `OR` (regex prefix/suffix alternatives).
///
/// Returns `None` when `plans` is empty. Duplicate expressions are removed so
/// the FTS5 query stays small.
pub fn combine_plans(plans: &[TrigramPlan]) -> Option<String> {
    let mut seen = HashSet::new();
    let mut groups = Vec::new();
    for plan in plans {
        if plan.expression.is_empty() || !seen.insert(plan.expression.clone()) {
            continue;
        }
        groups.push(format!("({})", plan.expression));
    }
    if groups.is_empty() {
        None
    } else {
        Some(groups.join(" OR "))
    }
}

/// Quote one trigram as an FTS5 string token.
pub fn quote_token(token: &str) -> String {
    let mut quoted = String::with_capacity(token.len().saturating_add(2));
    quoted.push('"');
    for character in token.chars() {
        if character == '"' {
            quoted.push('"');
        }
        quoted.push(character);
    }
    quoted.push('"');
    quoted
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use super::*;

    #[test]
    fn short_literals_have_no_plan() {
        assert!(TrigramPlan::new("").is_none());
        assert!(TrigramPlan::new("a").is_none());
        assert!(TrigramPlan::new("ab").is_none());
        assert!(extract_trigrams("éé").is_empty());
    }

    #[test]
    fn three_character_literal_produces_one_trigram() {
        let plan = TrigramPlan::new("abc").expect("plan");
        assert_eq!(plan.trigrams, vec!["abc"]);
        assert_eq!(plan.expression, "\"abc\"");
    }

    #[test]
    fn all_trigrams_are_used_up_to_the_cap() {
        let trigrams = extract_trigrams("abcdef");
        assert_eq!(trigrams, vec!["abc", "bcd", "cde", "def"]);
        assert_eq!(
            build_match_expression(&trigrams),
            "\"abc\" AND \"bcd\" AND \"cde\" AND \"def\""
        );
    }

    #[test]
    fn long_literals_select_sixteen_evenly_spaced_trigrams() {
        let text = "0123456789abcdefghijklmnopqrstuvwxyz";
        let trigrams = extract_trigrams(text);
        assert_eq!(trigrams.len(), MAX_TRIGRAMS);
        assert_eq!(trigrams.first().map(String::as_str), Some("012"));
        assert_eq!(trigrams.last().map(String::as_str), Some("xyz"));
        assert_eq!(
            trigrams,
            extract_trigrams(text),
            "selection must be deterministic"
        );
    }

    #[test]
    fn duplicate_trigrams_are_collapsed() {
        assert_eq!(extract_trigrams("aaaaa"), vec!["aaa"]);
        assert_eq!(extract_trigrams("ababab"), vec!["aba", "bab"]);
    }

    #[test]
    fn quotes_are_escaped_inside_tokens() {
        let plan = TrigramPlan::new("a\"b").expect("plan");
        assert_eq!(plan.expression, "\"a\"\"b\"");
    }

    #[test]
    fn unicode_scalars_are_trigrams() {
        let plan = TrigramPlan::new("日本語").expect("plan");
        assert_eq!(plan.trigrams, vec!["日本語"]);
        assert_eq!(TrigramPlan::new("🙂🙂🙂").expect("plan").trigrams.len(), 1);
    }

    #[test]
    fn alternatives_are_combined_with_or_and_deduplicated() {
        let foo = TrigramPlan::new("foo").expect("plan");
        let bar = TrigramPlan::new("bar").expect("plan");
        assert_eq!(
            combine_plans(&[foo.clone(), bar, foo]).as_deref(),
            Some("(\"foo\") OR (\"bar\")")
        );
        assert!(combine_plans(&[]).is_none());
    }
}
