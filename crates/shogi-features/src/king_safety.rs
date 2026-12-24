//! 玉の周囲 24 マスの特徴 (KingSafety_DistinguishGolds)。
//!
//! 玉を中心とする 5x5 から玉のマスを除いた 24 マスのそれぞれについて、そのマスにある駒と、
//! 先後それぞれの利きの数の組を 1 つの特徴にする。空きマスも駒の一種として数え、金と
//! 成り小駒 (と金・成香・成桂・成銀) は区別する。
//!
//! index の式と次元は tttak/YaneuraOu の `king_safety3_distinguishgolds.cpp` と同じ:
//!
//! ```text
//! index = ((dir * 33 + piece) * 4 + own) * 4 + enemy
//! ```
//!
//! - `dir`: 玉との筋の差 `df` と段の差 `dr` (どちらも -2..=2) で決まる `df * 5 + dr + 12` から、
//!   玉のマスに当たる 12 を詰めた番号 (0..24)
//! - `piece`: 0 = 空きマス、1..=14 = 自駒 ([`PieceType`] の番号)、17..=30 = 敵駒 (+16)
//! - `own` / `enemy`: そのマスに利いている自駒 / 敵駒の数。3 以上は 3 にまとめる
//!
//! どれも視点側から見た値で、後手視点では盤を 180 度回して先後を入れ替える。
//!
//! 盤外のマスは特徴にしないので、active 数は玉の位置によって 8 から 24 の間で変わり、2 つの
//! 視点で異なり得る。`piece` の 32 は、盤外を「壁」という駒とみなす定義
//! (`king_safety_distinguishgolds.cpp`) だけが使う番号で、ここでは active にならない
//! ([`wall_index_ranges`])。次元はどちらの定義も同じ。

use std::ops::Range;

use shogi_format::ShogiBoard;
use shogi_format::types::{Color, PieceType};

const NUM_SQUARES: usize = 81;
/// 玉の周囲のマス数。
const NUM_DIRECTIONS: usize = 24;
/// `piece` の種類数。使わない番号 (15, 16, 31) と壁を含む。
const NUM_PIECE_CODES: usize = 33;
const ENEMY_PIECE_OFFSET: usize = 16;
const WALL_PIECE_CODE: usize = 32;
/// 利きの数の段階 (0, 1, 2, 3 以上)。
const NUM_EFFECT_LEVELS: usize = 4;
/// 駒の番号 1 つが占める index の幅。
const EFFECT_STRIDE: usize = NUM_EFFECT_LEVELS * NUM_EFFECT_LEVELS;
/// 方向 1 つが占める index の幅。
const DIRECTION_STRIDE: usize = NUM_PIECE_CODES * EFFECT_STRIDE;

/// 玉の周囲の特徴の次元数。
pub const KING_SAFETY_DIMENSIONS: usize = NUM_DIRECTIONS * DIRECTION_STRIDE;

/// 1 視点で同時に active になる特徴の最大数。
pub const KING_SAFETY_MAX_ACTIVE: usize = NUM_DIRECTIONS;

/// 盤外を「壁」とみなす定義だけが使う index の範囲を、方向ごとに返す。
///
/// ここで定義する特徴では active にならないので、対応する重みを 0 にしておけば、壁を特徴に含む
/// エンジンで評価しても壁の寄与が 0 になり、評価値が一致する。
pub fn wall_index_ranges() -> impl Iterator<Item = Range<usize>> {
    (0..NUM_DIRECTIONS).map(|dir| {
        let start = dir * DIRECTION_STRIDE + WALL_PIECE_CODE * EFFECT_STRIDE;
        start..start + EFFECT_STRIDE
    })
}

/// 1 視点の active index。
#[derive(Clone, Copy)]
pub struct KingSafetyIndices {
    len: usize,
    indices: [u16; KING_SAFETY_MAX_ACTIVE],
}

impl KingSafetyIndices {
    /// active index を `dir` の昇順 (後手視点では降順) で返す。
    pub fn as_slice(&self) -> &[u16] {
        &self.indices[..self.len]
    }
}

/// `perspectives` のそれぞれから見た active index を求める。
///
/// 両玉が盤上にあることを呼び出し側が保証する。
pub fn king_safety_indices(board: &ShogiBoard, perspectives: [Color; 2]) -> [KingSafetyIndices; 2] {
    let effects = CappedEffects::from_board(board);
    perspectives.map(|perspective| {
        let king = board.king_square(perspective).index();
        let neighborhood = &NEIGHBORHOODS[perspective as usize][king];
        let own = effects.around(perspective, king);
        let enemy = effects.around(perspective.opponent(), king);
        let mut indices = [0; KING_SAFETY_MAX_ACTIVE];
        for (index, neighbor) in indices.iter_mut().zip(neighborhood.neighbors()) {
            let square = neighbor.square as usize;
            let piece = board.board[square];
            let code = match piece.piece_type {
                PieceType::None => 0,
                pt if piece.color == perspective => pt as usize,
                pt => pt as usize + ENEMY_PIECE_OFFSET,
            };
            let offset = square + EffectsAround::KING_OFFSET - king;
            let effects = own.count(offset) * NUM_EFFECT_LEVELS + enemy.count(offset);
            *index = neighbor.direction_start + (code * EFFECT_STRIDE + effects) as u16;
        }
        KingSafetyIndices {
            len: neighborhood.len,
            indices,
        }
    })
}

// =============================================================================
// 玉の周囲のマス
// =============================================================================

#[derive(Clone, Copy)]
struct Neighbor {
    square: u8,
    /// この方向の index の先頭 (`dir * DIRECTION_STRIDE`)。
    direction_start: u16,
}

/// 玉の周囲のうち盤内のマス。
#[derive(Clone, Copy)]
struct Neighborhood {
    len: usize,
    neighbors: [Neighbor; NUM_DIRECTIONS],
}

impl Neighborhood {
    fn neighbors(&self) -> &[Neighbor] {
        &self.neighbors[..self.len]
    }
}

/// `[視点][盤上の玉のマス]` ごとの周囲のマス。
static NEIGHBORHOODS: [[Neighborhood; NUM_SQUARES]; 2] =
    [neighborhoods(Color::Black), neighborhoods(Color::White)];

const fn neighborhoods(perspective: Color) -> [Neighborhood; NUM_SQUARES] {
    let mut table = [Neighborhood {
        len: 0,
        neighbors: [Neighbor {
            square: 0,
            direction_start: 0,
        }; NUM_DIRECTIONS],
    }; NUM_SQUARES];
    let mut king = 0;
    while king < NUM_SQUARES {
        let mut dir = 0;
        while dir < NUM_DIRECTIONS {
            // 玉のマスに当たる 12 を飛ばして 5x5 の番号に戻す。
            let cell = if dir < 12 { dir } else { dir + 1 };
            let file_step = (cell / 5) as i32 - 2;
            let rank_step = (cell % 5) as i32 - 2;
            if let Some(square) = offset_square(king, file_step, rank_step) {
                // 盤を 180 度回すと差の符号が反転し、方向の番号は逆順になる。
                let oriented = match perspective {
                    Color::Black => dir,
                    Color::White => NUM_DIRECTIONS - 1 - dir,
                };
                let entry = &mut table[king];
                entry.neighbors[entry.len] = Neighbor {
                    square: square as u8,
                    direction_start: (oriented * DIRECTION_STRIDE) as u16,
                };
                entry.len += 1;
            }
            dir += 1;
        }
        king += 1;
    }
    table
}

/// `square` から筋と段を動かしたマス。盤外なら `None`。
const fn offset_square(square: usize, file_step: i32, rank_step: i32) -> Option<usize> {
    let file = (square / 9) as i32 + file_step;
    let rank = (square % 9) as i32 + rank_step;
    if file < 0 || file > 8 || rank < 0 || rank > 8 {
        return None;
    }
    Some((file * 9 + rank) as usize)
}

// =============================================================================
// 利きの数
// =============================================================================

/// 全マスについて、先後それぞれの利きの数を 3 で頭打ちにして持つ。
///
/// マスごとの 2 bit の数を、下位 bit と上位 bit の 2 枚の bitboard に分けて持つ。駒 1 つの利きを
/// 81 マスまとめて足せる。
struct CappedEffects {
    low: [u128; 2],
    high: [u128; 2],
}

impl CappedEffects {
    /// 玉を含む全ての駒の利きを数える。飛び利きは最初の駒のマスまで届き、その先へは届かない。
    /// ピンや王手放置は考えない。
    fn from_board(board: &ShogiBoard) -> Self {
        let mut occupied = [0u64; 2];
        for (word, squares) in occupied.iter_mut().zip(board.board.chunks(64)) {
            for (bit, piece) in squares.iter().enumerate() {
                *word |= u64::from(piece.is_some()) << bit;
            }
        }

        let all = u128::from(occupied[0]) | u128::from(occupied[1]) << 64;

        let mut effects = Self {
            low: [0; 2],
            high: [0; 2],
        };
        for (word, first_square) in occupied.into_iter().zip([0, 64]) {
            let mut remaining = word;
            while remaining != 0 {
                let from = first_square + remaining.trailing_zeros() as usize;
                remaining &= remaining - 1;
                let piece = board.board[from];
                let (color, pt) = (piece.color as usize, piece.piece_type as usize);
                effects.add(color, STEP_ATTACKS[color][pt][from]);
                for &ray in SLIDER_RAYS[color][pt] {
                    effects.add(color, ray_attacks(ray, from, all));
                }
            }
        }
        effects
    }

    #[inline]
    fn add(&mut self, color: usize, attacks: u128) {
        let (low, high) = (self.low[color], self.high[color]);
        // 0 → 1 → 2 → 3 と増え、3 に足しても 3 のまま。
        self.low[color] = (low ^ attacks) | (high & attacks);
        self.high[color] = high | (low & attacks);
    }

    /// `king` の周囲のマスだけを取り出す。
    #[inline]
    fn around(&self, color: Color, king: usize) -> EffectsAround {
        let window = |board: u128| ((board << EffectsAround::KING_OFFSET) >> king) as u64;
        EffectsAround {
            low: window(self.low[color as usize]),
            high: window(self.high[color as usize]),
        }
    }
}

/// [`CappedEffects`] のうち玉の周囲のマス。`KING_OFFSET` 番目の bit が玉のマスになる。
///
/// 周囲のマスの番号は玉から ±20 (2 筋と 2 段) の範囲にあるので、41 bit に収まる。
struct EffectsAround {
    low: u64,
    high: u64,
}

impl EffectsAround {
    const KING_OFFSET: usize = 20;

    #[inline]
    fn count(&self, offset: usize) -> usize {
        let bit = |window: u64| (window >> offset) as usize & 1;
        bit(self.high) * 2 + bit(self.low)
    }
}

/// 飛び利きの向き `(筋の差, 段の差)`。前半 4 つはマス番号が増える向き、後半 4 つは減る向き。
const RAY_STEPS: [(i32, i32); 8] = [
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, -1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
];
const FIRST_DESCENDING_RAY: usize = 4;

/// `[向き][マス]` から盤端までのマス (起点は含まない)。
static RAYS: [[u128; NUM_SQUARES]; 8] = {
    let mut table = [[0; NUM_SQUARES]; 8];
    let mut ray = 0;
    while ray < 8 {
        let (file_step, rank_step) = RAY_STEPS[ray];
        let mut from = 0;
        while from < NUM_SQUARES {
            let mut next = offset_square(from, file_step, rank_step);
            while let Some(square) = next {
                table[ray][from] |= 1u128 << square;
                next = offset_square(square, file_step, rank_step);
            }
            from += 1;
        }
        ray += 1;
    }
    table
};

#[inline]
fn ray_attacks(ray: usize, from: usize, occupied: u128) -> u128 {
    let line = RAYS[ray][from];
    let blockers = line & occupied;
    if blockers == 0 {
        return line;
    }
    let first = if ray < FIRST_DESCENDING_RAY {
        blockers.trailing_zeros()
    } else {
        127 - blockers.leading_zeros()
    };
    line ^ RAYS[ray][first as usize]
}

/// `[先後][駒種]` の飛び利きの向き ([`RAY_STEPS`] の番号)。
static SLIDER_RAYS: [[&[usize]; 15]; 2] = [slider_rays(Color::Black), slider_rays(Color::White)];

const fn slider_rays(color: Color) -> [&'static [usize]; 15] {
    const DIAGONAL: &[usize] = &[1, 3, 5, 7];
    const ORTHOGONAL: &[usize] = &[0, 2, 4, 6];
    let mut table: [&[usize]; 15] = [&[]; 15];
    table[PieceType::Lance as usize] = match color {
        Color::Black => &[4],
        Color::White => &[0],
    };
    table[PieceType::Bishop as usize] = DIAGONAL;
    table[PieceType::Horse as usize] = DIAGONAL;
    table[PieceType::Rook as usize] = ORTHOGONAL;
    table[PieceType::Dragon as usize] = ORTHOGONAL;
    table
}

/// `[先後][駒種][マス]` の飛び利き以外の利き。
static STEP_ATTACKS: [[[u128; NUM_SQUARES]; 15]; 2] =
    [step_attacks(Color::Black), step_attacks(Color::White)];

const fn step_attacks(color: Color) -> [[u128; NUM_SQUARES]; 15] {
    // 先手から見た `(筋の差, 段の差)`。段は敵陣に向かって減る。
    const PAWN: &[(i32, i32)] = &[(0, -1)];
    const KNIGHT: &[(i32, i32)] = &[(-1, -2), (1, -2)];
    const SILVER: &[(i32, i32)] = &[(-1, -1), (0, -1), (1, -1), (-1, 1), (1, 1)];
    const GOLD: &[(i32, i32)] = &[(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (0, 1)];
    const DIAGONAL: &[(i32, i32)] = &[(-1, -1), (-1, 1), (1, -1), (1, 1)];
    const ORTHOGONAL: &[(i32, i32)] = &[(0, -1), (0, 1), (-1, 0), (1, 0)];
    const KING: &[(i32, i32)] = &[
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ];

    let mut table = [[0; NUM_SQUARES]; 15];
    let mut pt = 0;
    while pt < 15 {
        let steps = match PieceType::from_u8(pt as u8) {
            PieceType::Pawn => PAWN,
            PieceType::Knight => KNIGHT,
            PieceType::Silver => SILVER,
            PieceType::Gold
            | PieceType::ProPawn
            | PieceType::ProLance
            | PieceType::ProKnight
            | PieceType::ProSilver => GOLD,
            PieceType::Horse => ORTHOGONAL,
            PieceType::Dragon => DIAGONAL,
            PieceType::King => KING,
            PieceType::None | PieceType::Lance | PieceType::Bishop | PieceType::Rook => &[],
        };
        let rank_sign = match color {
            Color::Black => 1,
            Color::White => -1,
        };
        let mut from = 0;
        while from < NUM_SQUARES {
            let mut i = 0;
            while i < steps.len() {
                let (file_step, rank_step) = steps[i];
                if let Some(square) = offset_square(from, file_step, rank_step * rank_sign) {
                    table[pt][from] |= 1u128 << square;
                }
                i += 1;
            }
            from += 1;
        }
        pt += 1;
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effect_bucket::effect_bucket_attacker_counts;
    use shogi_format::types::{Piece, Square};

    fn board_with(pieces: &[(Color, PieceType, u8, u8)]) -> ShogiBoard {
        let mut board = ShogiBoard::default();
        for &(color, pt, file, rank) in pieces {
            let sq = Square::new(file, rank);
            board.board[sq.index()] = Piece::new(color, pt);
            if pt == PieceType::King {
                match color {
                    Color::Black => board.black_king_sq = sq,
                    Color::White => board.white_king_sq = sq,
                }
            }
        }
        board
    }

    /// 盤を 180 度回し、先後を入れ替える。
    fn rotated(board: &ShogiBoard) -> ShogiBoard {
        let mut out = ShogiBoard {
            side_to_move: board.side_to_move.opponent(),
            black_king_sq: board.white_king_sq.inverse(),
            white_king_sq: board.black_king_sq.inverse(),
            ..Default::default()
        };
        for (sq, piece) in board.board.iter().enumerate() {
            if piece.is_some() {
                out.board[80 - sq] = Piece::new(piece.color.opponent(), piece.piece_type);
            }
        }
        out
    }

    /// 駒を無作為に置いた盤。玉は両方とも必ず置く。
    fn random_boards(count: usize) -> Vec<ShogiBoard> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        (0..count)
            .map(|_| {
                let mut board = ShogiBoard::default();
                let black_king = next(81) as usize;
                let white_king = (black_king + 1 + next(80) as usize) % 81;
                board.board[black_king] = Piece::new(Color::Black, PieceType::King);
                board.board[white_king] = Piece::new(Color::White, PieceType::King);
                board.black_king_sq = Square::from_index(black_king);
                board.white_king_sq = Square::from_index(white_king);
                let pieces = next(60);
                for _ in 0..pieces {
                    let sq = next(81) as usize;
                    let pt = PieceType::from_u8(next(15) as u8);
                    if board.board[sq].is_some() || pt == PieceType::King {
                        continue;
                    }
                    let color = [Color::Black, Color::White][next(2) as usize];
                    board.board[sq] = Piece::new(color, pt);
                }
                board
            })
            .collect()
    }

    fn decompose(index: u16) -> (usize, usize, usize, usize) {
        let index = index as usize;
        (
            index / DIRECTION_STRIDE,
            index % DIRECTION_STRIDE / EFFECT_STRIDE,
            index % EFFECT_STRIDE / NUM_EFFECT_LEVELS,
            index % NUM_EFFECT_LEVELS,
        )
    }

    #[test]
    fn dimensions() {
        assert_eq!(KING_SAFETY_DIMENSIONS, 12_672);
        assert!(KING_SAFETY_DIMENSIONS <= usize::from(u16::MAX));
        let walls: Vec<_> = wall_index_ranges().collect();
        assert_eq!(walls.len(), 24);
        assert_eq!(walls[0], 512..528);
        assert_eq!(walls[23].end, KING_SAFETY_DIMENSIONS);
    }

    #[test]
    fn effect_counts_match_the_walked_attackers() {
        // 1 マスずつ利きをたどる `effect_bucket_attacker_counts` と全マスで比べる。
        for board in random_boards(2_000) {
            let effects = CappedEffects::from_board(&board);
            let walked = effect_bucket_attacker_counts(&board);
            for color in [Color::Black, Color::White] {
                for sq in 0..NUM_SQUARES {
                    assert_eq!(
                        effects.around(color, sq).count(EffectsAround::KING_OFFSET),
                        usize::from(walked.get(color, Square::from_index(sq)).min(3)),
                        "{color:?} square {sq}"
                    );
                }
            }
        }
    }

    #[test]
    fn encodes_direction_piece_and_effects_from_the_king_side() {
        // 先手玉 5九、その上 5八 に先手の金、斜め上 4八 に後手の と金。
        let board = board_with(&[
            (Color::Black, PieceType::King, 4, 8),
            (Color::White, PieceType::King, 4, 0),
            (Color::Black, PieceType::Gold, 4, 7),
            (Color::White, PieceType::ProPawn, 3, 7),
        ]);
        let [black, white] = king_safety_indices(&board, [Color::Black, Color::White]);
        // 5九 の玉の周囲は 3 段 x 5 筋から玉を除いた 14 マスが盤内。
        assert_eq!(black.as_slice().len(), 14);
        assert_eq!(white.as_slice().len(), 14);

        let by_dir = |indices: &KingSafetyIndices, dir: usize| {
            indices
                .as_slice()
                .iter()
                .map(|&index| decompose(index))
                .find(|entry| entry.0 == dir)
                .unwrap()
        };
        // 真上 (df=0, dr=-1) は番号 11。自分の金で、玉だけが利く。と金は真横の 5八 に利く。
        assert_eq!(by_dir(&black, 11), (11, PieceType::Gold as usize, 1, 1));
        // 右上 (df=-1, dr=-1) は番号 6。敵の と金で、玉と金が利く。
        assert_eq!(
            by_dir(&black, 6),
            (6, PieceType::ProPawn as usize + 16, 2, 0)
        );
        // 後手玉の周囲に駒は無く、隣のマスに玉の利きだけがある。
        for &index in white.as_slice() {
            let (dir, piece, own, enemy) = decompose(index);
            assert_eq!((piece, enemy), (0, 0));
            let adjacent = matches!(dir, 6 | 7 | 8 | 11 | 12 | 15 | 16 | 17);
            assert_eq!(own, usize::from(adjacent), "dir {dir}");
        }
    }

    #[test]
    fn active_count_depends_on_the_distance_to_the_edge() {
        for (file, rank, expected) in [(0, 0, 8), (4, 0, 14), (1, 1, 15), (4, 4, 24), (8, 8, 8)] {
            let other = if (file, rank) == (4, 4) {
                (0, 0)
            } else {
                (4, 4)
            };
            let board = board_with(&[
                (Color::Black, PieceType::King, file, rank),
                (Color::White, PieceType::King, other.0, other.1),
            ]);
            let [black, _] = king_safety_indices(&board, [Color::Black, Color::White]);
            assert_eq!(black.as_slice().len(), expected, "({file}, {rank})");
        }
    }

    #[test]
    fn indices_are_unique_in_range_and_never_a_wall() {
        for board in random_boards(500) {
            for indices in king_safety_indices(&board, [Color::Black, Color::White]) {
                let mut dirs: Vec<_> = indices
                    .as_slice()
                    .iter()
                    .map(|&index| {
                        assert!(usize::from(index) < KING_SAFETY_DIMENSIONS);
                        let (dir, piece, _, _) = decompose(index);
                        assert_ne!(piece, WALL_PIECE_CODE);
                        dir
                    })
                    .collect();
                dirs.sort_unstable();
                dirs.dedup();
                assert_eq!(dirs.len(), indices.as_slice().len());
            }
        }
    }

    #[test]
    fn rotating_the_board_swaps_the_perspectives() {
        for board in random_boards(500) {
            let sorted = |indices: &KingSafetyIndices| {
                let mut indices = indices.as_slice().to_vec();
                indices.sort_unstable();
                indices
            };
            let [black, white] = king_safety_indices(&board, [Color::Black, Color::White]);
            let [r_black, r_white] =
                king_safety_indices(&rotated(&board), [Color::Black, Color::White]);
            assert_eq!(sorted(&black), sorted(&r_white));
            assert_eq!(sorted(&white), sorted(&r_black));
        }
    }
}
