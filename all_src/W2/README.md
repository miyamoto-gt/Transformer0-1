# 第２週:小さな Transformer を完成させる

W2 の目標は「FFN・層正規化・残差接続を足して1ブロックにし、文字レベルの小さな言語モデルを学習させる」こと。
ここで作った `Block` を、W3 以降ずっと胴体として使う(W6・W7 は import して使う)。

```
文字ID → 埋め込み表 + 位置埋め込み → [Block × 4] → LayerNorm → Linear → 次の文字(65クラス)
```

- データ:tiny_shakespeare(約 111 万文字、65 種類の文字)。先頭 90% を train、残り 10% を val
- 構成:d_model=64、n_layer=4、n_head=4、block_size=128、パラメータ 215,873
- 部品を足すたびに「なぜこれが要るのか」を測って確かめた(`check_*.py`)

# ディレクトリ構造

```
all_src/W2/
├── README.md
├── attention.py         # Head(1ヘッド)と MultiHeadAttention。出力 (out, P, scores) を返す
├── ffn.py               # FeedForward(Linear d→4d → ReLU → Linear 4d→d)
├── layernorm.py         # LayerNorm(各トークンの特徴次元だけで正規化)
├── block.py             # Block(Attention + FFN + 残差 + LayerNorm)。pre_ln で Pre-LN / Post-LN を切りかえ
├── model.py             # GPTMini(埋め込み + 位置埋め込み + Block × n_layer + 出口)
├── data_utils.py        # load_data(文字単位トークナイザ stoi / itos)と get_batch
├── train.py             # 学習(3000 iter)。ckpt_bs<block_size>.pt を保存
├── generate.py          # 学習済みモデルで 500 文字を生成
├── check_data.py        # 語彙と get_batch の形を確認
├── check_model.py       # パラメータ数と学習前の loss(ln65 ≒ 4.17 に近いか)
├── check_attention.py   # 未来を見ていないか、各行の和が 1 か
├── check_ffn.py         # 形、位置ごとに独立か、ReLU で非線形になっているか
├── check_block.py       # パラメータ数の内訳、深く積んだときの std と rank
├── check_residual.py    # 残差の有無で、元の x がどれだけ残るか・勾配がどれだけ届くか
├── check_collapse.py    # Attention / FFN / 残差 / LayerNorm を1つずつ足し、何が潰れを止めるか
├── check_ln_need.py     # LayerNorm の有無で、深さ24まで std と P.max を比べる
├── check_prepost.py     # Pre-LN と Post-LN で、入力まで届く勾配を比べる
├── check_sweep.py       # n_head / block_size / d_model を1つずつ変えて学習し、loss を比べる
├── tests/
│   └── test_w2.py       # 不変条件のテスト(壊れたら気づくため。W3 で壊すときの土台)
└── data/                # (.gitignore で除外)
    └── input.txt        # tiny_shakespeare
```

`*.pt`(学習済みモデル)と `data/` は `.gitignore` で除外している。

# 実行

```bash
cd all_src/W2
uv run python check_model.py          # パラメータ数と学習前の loss
uv run python train.py                # 学習。ckpt_bs128.pt に保存
uv run python check_sweep.py --n-head 1        # ヘッド数だけ変えて学習
uv run python check_sweep.py --block-size 32   # 文脈長だけ変えて学習
uv run pytest tests                   # 不変条件のテスト
```

`generate.py` は `ckpt.pt`(block_size=32 で学習したもの)を読む。

# 内容

## 0. 作ったもの

| 部品 | パラメータ数 | 割合 |
|---|---|---|
| `tok_emb`(65×64) | 4,160 | 1.9% |
| `pos_emb`(128×64) | 8,192 | 3.8% |
| `blocks` ×4 | 199,168 | 92.3% |
| `ln_f` | 128 | 0.1% |
| `lm_head` | 4,225 | 2.0% |
| 合計 | **215,873** | |

- Block 1つは 49,792 個。そのうち FFN が 33,088 個(約 3 分の 2)、Attention が 16,448 個
- 学習前の loss は 4.32。65 文字を均等に当てる ln65 ≒ 4.17 に近い

## 1. 部品ごとの役割

| 部品 | 役割 | 確かめたこと |
|---|---|---|
| Attention | ほかの文字から情報を集めて混ぜる(文字どうしの関連) | 未来を見ない(上三角が 0)。各行の和が 1 |
| FFN | 集めた情報を、文字ごとに加工する(文字どうしは混ぜない) | 位置を入れかえても結果が同じ。ReLU で非線形になる(2階差分が 0 にならない) |
| 残差接続 | 入力を足し戻し、近道を作る | 潰れを止めた。勾配が約 25 万倍届く |
| LayerNorm | 各トークンを平均 0・分散 1 にそろえる | 深さ 24 で std の膨らみを抑えた(3.92 → 1.79) |

### 何が潰れを止めるか(check_collapse.py、深さ 24)

| 条件 | rank が 1 になる深さ |
|---|---|
| Attention だけ | 8 |
| + FFN | 4(かえって早く潰れた) |
| + 残差 | 潰れない(rank 16 のまま) |
| + 残差 + LayerNorm | 潰れない |

FFN で非線形を足せば潰れないと予想したが、外れた。潰れを止めていたのは残差接続だった。

### Pre-LN と Post-LN(check_prepost.py、12層)

```python
# Pre-LN(採用)
x = x + self.attn(self.ln1(x))
x = x + self.ffn(self.ln2(x))
# Post-LN
x = self.ln1(x + self.attn(x))
x = self.ln2(x + self.ffn(x))
```

| | 入力まで届いた勾配 |
|---|---|
| Pre-LN | 2.3246e+01 |
| Post-LN | 1.2099e-07 |

約1億9千万倍の差。Pre-LN には、x が何も通らずに進む近道があるので、勾配が最低でも1倍で素通りする。

## 2. 効かなかったもの(check_sweep.py、3000 iter)

| 変えたもの | 結果 |
|---|---|
| n_head 1 / 4 / 8(パラメータは同じ 215,873) | val 1.7840 / 1.7880 / 1.7824。差は 0.0056 で、1 ヘッドが 4 ヘッドに勝った |
| block_size 32 → 128 | val 1.8205 → 1.7880。改善は 0.0325、時間は 2.9 倍。増えたパラメータは位置埋め込みの 6,144 個だけ |

英語の文字の予測は、直前の数文字でほぼ決まる。文脈を長くしても、当てられる文字がほとんど増えなかった。

# 参考

- [karpathy/ng-video-lecture](https://github.com/karpathy/ng-video-lecture):GPTMini のもとにした GPT の実装
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762):Transformer の元論文
- 記事:[Transformerを実装して、効かなかったものを3つ記録した](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w2)
