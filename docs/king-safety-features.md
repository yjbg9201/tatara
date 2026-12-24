# 玉の周囲の特徴を加えた HalfKP

`--feature-set halfkp-kingsafety-distinguishgolds` で学習する手順、学習した net を
エンジンで使う方法、特徴の定義をまとめる。

この feature set は、1 つの視点につき次の 2 種類の特徴を使う。FT の入力は合わせて
190,548 次元になる。

| 特徴 | 次元数 | 同時に有効になる数 |
|---|---:|---:|
| **HalfKP** — 自玉のマスと、玉以外の駒 1 枚の組。`halfkp` と違い、と・成香・成桂・成銀を金と区別する | 81 × 2,196 = 177,876 | 最大 38 |
| **玉の周囲** — 自玉の周囲 24 マスそれぞれについて、そこにある駒と双方の利きの数の組 | 24 × 33 × 4 × 4 = 12,672 | 最大 24 |

## 学習

教師データと前準備は他の feature set と変わらない。`simple` アーキの例:

```bash
run_name=my-king-safety-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"

target/release/nnue-train \
  --data <path/to/shuffled-psv.bin> \
  --output "${run_dir:?}" --net-id "$run_name" \
  --feature-set halfkp-kingsafety-distinguishgolds \
  --superbatches <N> \
  --threads <N> \
  --scale 290 --win-rate-model \
  --wrm-in-offset 0 --wrm-target-offset 0 \
  --wrm-in-scaling 290 --wrm-target-scaling 290 --wrm-nnue2score 290 \
  simple --arch 512x2-8-96
```

各 option の意味は [学習 Quickstart](training-quickstart.ja.md) を参照。局面ごとに利きを
数えるため、`halfkp` より教師データの読み込みに CPU 時間がかかる。GPU がデータを待つ場合は
`--threads` を増やす。

`layerstack` でも学習できるが、次の option とは併用できない (起動時にエラーになる)。

- `--threat-profile`、`--effect-bucket`、`--psqt`
- `--ft-weight-clamp-i8`
- `--output-format yaneuraou`

## エンジンで使う

`simple` を既定の `--activation crelu` で学習した `.bin` は、次の条件を満たす YaneuraOu の
派生エンジンなら、変換せずに評価関数ファイル `nn.bin` として読み込める。

- 入力特徴が `HalfKP` と `KingSafety_DistinguishGolds` (または `KingSafety3_DistinguishGolds`)
  の組になっている
- `DISTINGUISH_GOLDS` を定義して build してある
- ネットワークの層の次元が `--arch` と一致している

[tttak/YaneuraOu](https://github.com/tttak/YaneuraOu) の `HalfKP-KSDG_512x2-8-96_20240706`
branch を `YANEURAOU_EDITION=YANEURAOU_ENGINE_NNUE_HALFKPE9` で build すると、
`--arch 512x2-8-96` の net を読むエンジンになる。

`.bin` に書かれた `fv_scale` を YaneuraOu は読まないので、同じ値を USI option の `FV_SCALE` に
指定する (上の学習例では 28)。

`screlu` / `pairwise` で学習した net と `layerstack` の net は、これらの活性化や層の構造と
この feature set の両方を実装したエンジンでなければ読めない。

## 特徴の定義

HalfKP の index は、自玉のマスを `king` (0〜80)、駒の番号を `bona_piece` (0〜2,195) として
`king * 2196 + bona_piece` になる。`bona_piece` の範囲は
`crates/shogi-format/src/bona_piece.rs` の `FE_DISTINGUISH_GOLDS_END` までで、`halfkp` の番号の
後ろに、と・成香・成桂・成銀の範囲を足したもの。

玉の周囲の index は次の式で決まる。

```text
((dir * 33 + piece) * 4 + own) * 4 + enemy
```

| 変数 | 値 | 意味 |
|---|---|---|
| `dir` | 0〜23 | 玉から見たマスの位置。筋の差 `df` と段の差 `dr` (どちらも -2〜2) から `df * 5 + dr + 12` を求め、玉のマスに当たる 12 を詰める |
| `piece` | 0 | 空きマス |
| | 1〜14 | 自分の駒 (歩・香・桂・銀・角・飛・金・玉・と・成香・成桂・成銀・馬・龍の順) |
| | 17〜30 | 相手の駒 (自分の駒の番号に 16 を足す) |
| | 32 | 盤外 |
| `own` | 0〜3 | そのマスに利いている自分の駒の数。3 以上は 3 |
| `enemy` | 0〜3 | そのマスに利いている相手の駒の数。3 以上は 3 |

どれも視点側から見た値で、後手視点では盤を 180 度回して先後を入れ替える。利きには玉の利きも
含む。飛び利きは最初の駒のマスまで数え、駒の裏には通さない。

### 盤外のマス

盤外の扱いはエンジンの実装によって違う。`KingSafety_DistinguishGolds` は盤外のマスを
`piece = 32` の特徴として数え、`KingSafety3_DistinguishGolds` は数えない。次元数もファイルの
hash も同じなので、エンジンは読み込み時に違いを検出できない。

tatara は盤外のマスを特徴にせずに学習し、`piece = 32` の行の重みを 0 で書き出す。盤外の寄与が
0 になるため、どちらのエンジンでも評価値は同じになる。

## `.bin` の並び

FT の重みは、玉の周囲の 12,672 行、HalfKP の 177,876 行の順に並ぶ。YaneuraOu の
`FeatureSet<HalfKP, KingSafety>` が後ろの特徴から順に index を割り当てるのに合わせている。
raw checkpoint (`.ckpt`) では HalfKP の行が先になる。

arch 文字列の `Features` は次の形になる。その他は [arch string](arch-string.md) を参照。

```text
Features=HalfKP(Friend)+KingSafety_DistinguishGolds(Friend)[190548->512x2]
```
