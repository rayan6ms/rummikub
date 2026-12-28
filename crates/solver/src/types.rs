use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Color {
    Black = 0,
    Blue = 1,
    Yellow = 2,
    Red = 3,
}

impl Color {
    pub const ALL: [Color; 4] = [Color::Black, Color::Blue, Color::Yellow, Color::Red];

    pub fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Color::Black),
            1 => Some(Color::Blue),
            2 => Some(Color::Yellow),
            3 => Some(Color::Red),
            _ => None,
        }
    }

    pub fn code(self) -> char {
        match self {
            Color::Black => 'K',
            Color::Blue => 'B',
            Color::Yellow => 'Y',
            Color::Red => 'R',
        }
    }

    pub fn from_code(c: char) -> Option<Self> {
        match c.to_ascii_uppercase() {
            'K' => Some(Color::Black),
            'B' => Some(Color::Blue),
            'Y' | 'O' => Some(Color::Yellow),
            'R' => Some(Color::Red),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum JokerColor {
    Black,
    Red,
}

impl JokerColor {
    pub fn code(self) -> char {
        match self {
            JokerColor::Black => 'K',
            JokerColor::Red => 'R',
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Tile {
    Number { color: Color, value: u8 },
    Joker { color: JokerColor },
}

impl Tile {
    pub const fn number(color: Color, value: u8) -> Self {
        Self::Number { color, value }
    }

    pub const fn joker(color: JokerColor) -> Self {
        Self::Joker { color }
    }

    pub const fn is_joker(self) -> bool {
        matches!(self, Tile::Joker { .. })
    }

    /// Parse legacy compact notation like `"13_R"`, `"6_Y"`, `"0_K"`, `"0_R"`, or `"J"`.
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        if s.eq_ignore_ascii_case("j") || s.eq_ignore_ascii_case("joker") {
            return Some(Tile::Joker {
                color: JokerColor::Black,
            });
        }
        let (num_str, col_str) = s.split_once('_')?;
        let num: u8 = num_str.parse().ok()?;
        let col_char = col_str.chars().next()?;
        if num == 0 {
            let jc = match col_char.to_ascii_uppercase() {
                'K' => JokerColor::Black,
                'R' => JokerColor::Red,
                _ => return None,
            };
            Some(Tile::Joker { color: jc })
        } else if (1..=13).contains(&num) {
            Some(Tile::Number {
                color: Color::from_code(col_char)?,
                value: num,
            })
        } else {
            None
        }
    }

    pub fn code(self) -> String {
        match self {
            Tile::Number { color, value } => format!("{}_{}", value, color.code()),
            Tile::Joker { color } => format!("0_{}", color.code()),
        }
    }
}

impl fmt::Display for Tile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.code())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TileSet {
    Run {
        color: Color,
        start: u8,
        tiles: Vec<Tile>,
    },
    Group {
        value: u8,
        tiles: Vec<Tile>,
    },
}

impl TileSet {
    pub fn tiles(&self) -> &[Tile] {
        match self {
            TileSet::Run { tiles, .. } | TileSet::Group { tiles, .. } => tiles,
        }
    }

    pub fn len(&self) -> usize {
        self.tiles().len()
    }

    pub fn is_empty(&self) -> bool {
        self.tiles().is_empty()
    }

    /// Face value of the set according to official Rummikub rules
    /// (jokers take the value of the tile they represent).
    pub fn points(&self) -> u32 {
        match self {
            TileSet::Run { start, tiles, .. } => (0..tiles.len())
                .map(|i| (*start as u32) + (i as u32))
                .sum(),
            TileSet::Group { value, tiles } => (*value as u32) * (tiles.len() as u32),
        }
    }

    pub fn is_valid(&self) -> bool {
        match self {
            TileSet::Run {
                color,
                start,
                tiles,
            } => {
                if tiles.len() < 3 || tiles.len() > 13 {
                    return false;
                }
                if *start < 1 || (*start as usize) + tiles.len() - 1 > 13 {
                    return false;
                }
                let mut has_real = false;
                for (i, &t) in tiles.iter().enumerate() {
                    let expected = *start + i as u8;
                    match t {
                        Tile::Number {
                            color: tc,
                            value: tv,
                        } => {
                            if tc != *color || tv != expected {
                                return false;
                            }
                            has_real = true;
                        }
                        Tile::Joker { .. } => {}
                    }
                }
                has_real
            }
            TileSet::Group { value, tiles } => {
                if !(3..=4).contains(&tiles.len()) || !(1..=13).contains(value) {
                    return false;
                }
                let mut seen_mask = 0u8;
                let mut has_real = false;
                for &t in tiles {
                    match t {
                        Tile::Number {
                            color: tc,
                            value: tv,
                        } => {
                            if tv != *value {
                                return false;
                            }
                            let bit = 1u8 << (tc as u8);
                            if (seen_mask & bit) != 0 {
                                return false;
                            }
                            seen_mask |= bit;
                            has_real = true;
                        }
                        Tile::Joker { .. } => {}
                    }
                }
                has_real
            }
        }
    }

    /// Try to interpret an arbitrary ordered slice of tiles (e.g. a detected table group)
    /// as a valid `TileSet`.
    pub fn try_from_tiles(raw: &[Tile]) -> Option<Self> {
        if raw.len() < 3 || raw.len() > 13 {
            return None;
        }
        // Try Group first if length is 3 or 4
        if (3..=4).contains(&raw.len()) {
            let mut val: Option<u8> = None;
            let mut mask = 0u8;
            let mut ok = true;
            for &t in raw {
                if let Tile::Number { color, value } = t {
                    if let Some(v) = val {
                        if v != value {
                            ok = false;
                            break;
                        }
                    } else {
                        val = Some(value);
                    }
                    let bit = 1u8 << (color as u8);
                    if (mask & bit) != 0 {
                        ok = false;
                        break;
                    }
                    mask |= bit;
                }
            }
            if ok && let Some(value) = val {
                let set = TileSet::Group {
                    value,
                    tiles: raw.to_vec(),
                };
                if set.is_valid() {
                    return Some(set);
                }
            }
        }

        // Try Run: all non-joker tiles must share a single color and fit into consecutive slots.
        let mut color: Option<Color> = None;
        let mut positioned: Vec<(usize, u8)> = Vec::new();
        for (idx, &t) in raw.iter().enumerate() {
            if let Tile::Number { color: tc, value } = t {
                if let Some(c) = color {
                    if c != tc {
                        return None;
                    }
                } else {
                    color = Some(tc);
                }
                positioned.push((idx, value));
            }
        }
        let color = color?;
        // Check if raw is already in ascending order (respecting joker positions)
        let &(first_idx, first_val) = positioned.first()?;
        if (first_val as usize) > first_idx {
            let start = first_val - first_idx as u8;
            let set = TileSet::Run {
                color,
                start,
                tiles: raw.to_vec(),
            };
            if set.is_valid() {
                return Some(set);
            }
        }

        // Fallback: sort non-joker tiles and fill gaps with jokers
        let mut numbers: Vec<u8> = raw
            .iter()
            .filter_map(|t| match t {
                Tile::Number { value, .. } => Some(*value),
                Tile::Joker { .. } => None,
            })
            .collect();
        let mut jokers: Vec<Tile> = raw.iter().copied().filter(|t| t.is_joker()).collect();
        numbers.sort_unstable();
        if numbers.windows(2).any(|w| w[0] == w[1]) {
            return None;
        }
        let min_v = *numbers.first()?;
        let max_v = *numbers.last()?;
        let span = (max_v - min_v + 1) as usize;
        if span > raw.len() || raw.len() > 13 {
            return None;
        }
        // Place extra jokers after max_v if possible, otherwise before min_v
        let extra = raw.len() - span;
        let room_after = (13 - max_v) as usize;
        let add_after = extra.min(room_after);
        let add_before = extra - add_after;
        if (min_v as usize) <= add_before {
            return None;
        }
        let start = min_v - add_before as u8;
        let mut ordered = Vec::with_capacity(raw.len());
        let mut num_iter = numbers.into_iter().peekable();
        for offset in 0..raw.len() {
            let v = start + offset as u8;
            if num_iter.peek() == Some(&v) {
                num_iter.next();
                ordered.push(Tile::Number { color, value: v });
            } else {
                ordered.push(jokers.pop()?);
            }
        }
        let set = TileSet::Run {
            color,
            start,
            tiles: ordered,
        };
        if set.is_valid() {
            Some(set)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    #[default]
    MaxTiles,
    MaxPoints,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolveOptions {
    #[serde(default)]
    pub objective: Objective,
    #[serde(default)]
    pub initial_meld: bool,
    #[serde(default = "default_true")]
    pub minimize_disruption: bool,
}

fn default_true() -> bool {
    true
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            objective: Objective::MaxTiles,
            initial_meld: false,
            minimize_disruption: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolveResult {
    pub playable: bool,
    pub tiles_played: u32,
    pub points_played: u32,
    pub jokers_played: u32,
    pub played_from_rack: Vec<Tile>,
    pub remaining_rack: Vec<Tile>,
    /// Indices into the input `table_sets` that remain completely untouched.
    pub kept_sets: Vec<usize>,
    /// Indices into the input `table_sets` that are modified or dissolved.
    pub touched_sets: Vec<usize>,
    /// Newly formed or modified sets built from `touched_sets` + `played_from_rack`.
    pub new_sets: Vec<TileSet>,
    /// Complete resulting table (`kept` + `new_sets`).
    pub full_table: Vec<TileSet>,
}
