//! 玉の周囲の特徴を連結した HalfKP を、YaneuraOu が出力した active index と照合する。
//!
//! `fixtures/king_safety.indices` は tttak/YaneuraOu の `KingSafety3_DistinguishGolds` と、
//! `DISTINGUISH_GOLDS` 付きの `HalfKP` を `FeatureSet<HalfKP, KingSafety3_DistinguishGolds>` に
//! まとめ、`AppendActiveIndices` の結果を視点ごとに昇順で出力したもの。

#[path = "support/sfen.rs"]
mod sfen;

use shogi_features::{FeatureSet, FeatureSetSpec, NO_FEATURE};
use shogi_format::types::Color;

/// 学習時の行番号を、評価関数ファイルでの行番号に直す。
fn file_row(spec: &FeatureSetSpec, row: usize) -> usize {
    let mut before = 0;
    for rows in spec.ft_file_rows() {
        if rows.contains(&row) {
            return before + row - rows.start;
        }
        before += rows.len();
    }
    panic!("row {row} is not written to the file");
}

#[test]
fn active_rows_match_yaneuraou_in_both_loader_paths() {
    let sfens = include_str!("fixtures/king_safety.sfen");
    let reference = include_str!("fixtures/king_safety.indices");
    assert_eq!(sfens.lines().count(), reference.lines().count());

    let spec = FeatureSet::HalfKpKingSafetyDistinguishGolds.spec();
    for (sfen, expected) in sfens.lines().zip(reference.lines()) {
        let board = sfen::parse_sfen(sfen).unwrap();
        let mut pairs = Vec::new();
        spec.map_features_board(&board, |stm, nstm| pairs.push([stm, nstm]));

        let mut stm = vec![0; spec.max_active()];
        let mut nstm = stm.clone();
        let count = spec.extract_active_features(&board, &mut stm, &mut nstm);
        let extracted: Vec<_> = stm.iter().zip(&nstm).take(count).collect();
        assert_eq!(extracted.len(), pairs.len(), "{sfen}");
        for (&(&s, &n), pair) in extracted.iter().zip(&pairs) {
            assert_eq!([s, n], pair.map(|row| row as i32), "{sfen}");
        }

        let (black, white) = expected.split_once(" | ").unwrap();
        for (perspective, expected) in [(Color::Black, black), (Color::White, white)] {
            let side = usize::from(board.side_to_move != perspective);
            let mut rows: Vec<_> = pairs
                .iter()
                .map(|pair| pair[side])
                .filter(|&row| row != NO_FEATURE)
                .map(|row| file_row(&spec, row))
                .collect();
            rows.sort_unstable();
            let expected: Vec<usize> = expected
                .split_whitespace()
                .skip(1)
                .map(|row| row.parse().unwrap())
                .collect();
            assert_eq!(rows, expected, "{perspective:?}: {sfen}");
        }
    }
}
