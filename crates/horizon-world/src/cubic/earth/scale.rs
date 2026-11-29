//! The scale choices of an Earth world's Scale row: 1:1, 1:2, 1:4, 1:8 and Custom.
//!
//! 1:N means one block spans N metres across ([`EarthSettings::metres_per_block`](super::EarthSettings) = N).
//! Height follows the same factor (the vertical map divides metres by `metresPerBlock` too, then applies the
//! separate vertical exaggeration), so a preset changes both, as the number did.

/// The preset scales, in metres per block, in the order the row cycles through them.
pub const SCALE_PRESETS: [f64; 4] = [1.0, 2.0, 4.0, 8.0];

/// What the Scale row shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleChoice {
    /// [`SCALE_PRESETS`]`[i]`.
    Preset(usize),
    /// Any other value: the number box shows it.
    Custom,
}

impl ScaleChoice {
    /// The choice that shows `metres_per_block`: the preset it equals, else Custom.
    pub fn of(metres_per_block: f64) -> Self {
        SCALE_PRESETS
            .iter()
            .position(|&p| p == metres_per_block)
            .map_or(Self::Custom, Self::Preset)
    }

    /// The choice that shows the number `text` as typed (`,` as the decimal point): Custom when it is not a
    /// preset or not a number.
    pub fn of_text(text: &str) -> Self {
        parse_scale(text).map_or(Self::Custom, Self::of)
    }

    /// The scale a preset sets; none for Custom (it keeps the number it has).
    pub fn metres_per_block(self) -> Option<f64> {
        match self {
            Self::Preset(i) => SCALE_PRESETS.get(i).copied(),
            Self::Custom => None,
        }
    }

    /// The next choice of the row: each preset in turn, then Custom, then the first preset again.
    pub fn next(self) -> Self {
        match self {
            Self::Preset(i) if i + 1 < SCALE_PRESETS.len() => Self::Preset(i + 1),
            Self::Preset(_) => Self::Custom,
            Self::Custom => Self::Preset(0),
        }
    }

    /// The previous choice (the row's right click).
    pub fn previous(self) -> Self {
        match self {
            Self::Preset(0) => Self::Custom,
            Self::Preset(i) => Self::Preset(i - 1),
            Self::Custom => Self::Preset(SCALE_PRESETS.len() - 1),
        }
    }

    /// "1:4" for a preset; none for Custom (the row names it in the player's language).
    pub fn ratio(self) -> Option<String> {
        self.metres_per_block().map(|n| format!("1:{}", write_scale(n)))
    }
}

/// The number box's text for scale `n`: "4", "2.5".
pub fn write_scale(n: f64) -> String {
    n.to_string()
}

/// The scale the number box's text says: a finite number above 0 (`,` read as the decimal point).
pub fn parse_scale(text: &str) -> Option<f64> {
    text.trim()
        .replace(',', ".")
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite() && *n > 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_preset_value_shows_its_preset_and_sets_it_back() {
        for (i, &n) in SCALE_PRESETS.iter().enumerate() {
            assert_eq!(ScaleChoice::of(n), ScaleChoice::Preset(i));
            assert_eq!(ScaleChoice::Preset(i).metres_per_block(), Some(n));
            assert_eq!(ScaleChoice::of_text(&write_scale(n)), ScaleChoice::Preset(i));
        }
        assert_eq!(ScaleChoice::Preset(2).ratio().as_deref(), Some("1:4"));
        assert_eq!(ScaleChoice::Preset(0).ratio().as_deref(), Some("1:1"));
    }

    #[test]
    fn other_values_are_custom() {
        for n in [0.5, 3.0, 4.000_001, 16.0, 30.0] {
            assert_eq!(ScaleChoice::of(n), ScaleChoice::Custom, "{n}");
        }
        for text in ["", "abc", "-4", "0", "3,5"] {
            assert_eq!(ScaleChoice::of_text(text), ScaleChoice::Custom, "{text:?}");
        }
        assert_eq!(ScaleChoice::Custom.metres_per_block(), None);
        assert_eq!(ScaleChoice::Custom.ratio(), None);
    }

    #[test]
    fn typed_text_reads_like_the_number_box() {
        assert_eq!(parse_scale(" 8 "), Some(8.0));
        assert_eq!(parse_scale("2,5"), Some(2.5));
        assert_eq!(ScaleChoice::of_text("8.0"), ScaleChoice::Preset(3));
        assert_eq!(parse_scale("inf"), None);
        assert_eq!(write_scale(2.5), "2.5");
        assert_eq!(write_scale(4.0), "4");
    }

    #[test]
    fn the_row_cycles_presets_then_custom_both_ways() {
        let mut c = ScaleChoice::Preset(0);
        let mut seen = vec![c];
        for _ in 0..SCALE_PRESETS.len() {
            c = c.next();
            seen.push(c);
        }
        assert_eq!(
            seen,
            vec![
                ScaleChoice::Preset(0),
                ScaleChoice::Preset(1),
                ScaleChoice::Preset(2),
                ScaleChoice::Preset(3),
                ScaleChoice::Custom
            ]
        );
        assert_eq!(ScaleChoice::Custom.next(), ScaleChoice::Preset(0));
        for c in seen {
            assert_eq!(c.next().previous(), c);
        }
    }
}
