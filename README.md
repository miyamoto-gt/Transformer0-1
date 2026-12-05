# Transformer0-1

Transformer をゼロから実装し、壊し、差し替えて理解する8週間の記録です。
W2 で作った小さな GPT の胴体(`Block`)を固定したまま、入口と出口だけを付け替えて、文字・画像・ロボットの動作まで扱いました。

```
W2:  文字ID → 埋め込み表       → [Block × 4] → 次の文字(65クラス)
W6:  画像   → パッチ + Linear  → [Block × 4] → 数字(10クラス)
W7:  状態   → Linear           → [Block × 4] → 動作 (dx, dy)(回帰)
                                 └─ 同じ ─┘
```

## 進め方

- 実行する前に結果を予想し、外れたら理由を調べる
- 1か所ずつ変えて比べる
- つまずいたところは「症状 → 原因」の表に残す

## 週ごとの成果

| 週 | やったこと | 分かったこと(数字) | コード | 記事 |
|---|---|---|---|---|
| W1 | numpy で Attention を手で書く | √d で割るのは、スコアの分散 d を 1 に戻すため。万能ではない | [W1](all_src/W1) | [記事](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w1) |
| W2 | FFN・残差・LayerNorm を足して GPTMini を作る | 215,873 パラメータ、tiny_shakespeare で val loss 1.83 | [W2](all_src/W2) | [記事](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w2) |
| W3 | 学習を6通りに壊す | 6つ中5つは「val loss を見ていれば安心」が通用しなかった | [W3](all_src/W3) | [1](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w3-1) / [2](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w3-2) / [3](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w3-3) |
| W4 | 出口の損失を CE から MSE に差し替える | 正解率はほぼ同じ(46.3% → 45.4%)でも、val CE は 0.19 悪化 | [W4](all_src/W4) | [記事](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w4) |
| W5 | わざと過学習させる | 一番効いた対策はデータ増量。過学習はモデルの大きさとデータ量の釣り合いで決まる | [W5](all_src/W5) | [記事](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w5) |
| W6 | 入口を画像パッチに差し替える、トークナイザを比べる | 胴体はそのままで MNIST の val 正解率 96.3% | [W6](all_src/W6) | [記事](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w6) |
| W7 | 出口を動作に差し替え、模倣学習で点を動かす | 左右のお手本を混ぜると、過去を見るモデル(到着 24.8%)より、いまだけ見るモデル(88.7%)が強かった | [W7](all_src/W7) | [記事](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w7) |
| W8 | 8週間をまとめる | 大きくすれば良くなるのは、足りないところを大きくしたときだけ。LLM では過去の文章が状態、Physical AI では状態は環境の側にある | [W8](all_src/W8) | [記事](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w8) |

各週の詳しい結果と「症状 → 原因」の表は、それぞれのフォルダの README にあります。

## ディレクトリ構造

```
Transformer0-1/
├── README.md          # このファイル
├── all_src/           # コード(uv で実行)
│   ├── pyproject.toml
│   └── W1/ … W8/      # 週ごとのコードと README
├── articles/          # Zenn の記事
└── images/            # 記事で使う図
```

## 実行方法

```bash
cd all_src
uv sync
cd W7
uv run python train_policy.py --data left   # 例:W7 の学習
```

各週の実行方法は、それぞれの README を見てください。

## 週ごとの計画

### Week 1｜Attention を手で書く

| | |
|---|---|
| 目標 | numpy で Attention の順伝播を書く |
| 成果物 | 4トークン×次元8 の重み行列を出力するコード |
| 記事 | 「Attention を手計算してみた」 |

- Q, K, V を作る
- QKᵀ を計算する
- √d で割る／割らないを比べる（softmax の尖り方の違いを見る）
- softmax → V と掛ける

- zenn:[W1_article](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w1)
---

### Week 2｜小さな Transformer を完成させる

| | |
|---|---|
| 目標 | FFN・層正規化・残差接続を足して1ブロックにする |
| 成果物 | 文字レベルの小さな言語モデルが学習して文字を出す |
| 記事 | 「小さな GPT を写経した」 |

- 写経で構わない（理解は後追いでよい）
- データはテキストファイル1つ（数百KB程度）
- 損失が下がることだけ確認する

- zenn:[W2_article](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w2)
---

### Week 3｜壊して観察する【重要】

| | |
|---|---|
| 目標 | 症状と原因の対応表を作る |
| 成果物 | 実験ログ（変更→結果→仮説の表） |
| 記事 | 「学習を6通りに壊してみた」 |

1箇所ずつ変えて、何が起きるか記録する。

| 変更 | 予想される症状 |
|---|---|
| 学習率を10倍 | 発散 |
| 学習率を1/100 | 進まない |
| 層正規化を外す | 深い層で学習が止まる |
| 残差接続を外す | 勾配が届かない |
| 位置エンコーディングを外す | 語順が消える |
| 初期化を大きく | 最初から壊れる |

- zenn:[W3_article_01](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w3-1)
- zenn:[W3_article_02](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w3-2)
- zenn:[W3_article_03](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w3-3)
---

### Week 4｜損失関数と出口を差し替える

| | |
|---|---|
| 目標 | 「何を最小化するか」で挙動が変わることを確かめる |
| 成果物 | 分類版と回帰版、2つの出口を持つコード |
| 記事 | 「同じモデルで出口だけ変えたら」 |

- softmax + 交差エントロピー（分類）
- 線形出力 + MSE（回帰）
- temperature を 0.1 / 1.0 / 2.0 で比較

- zenn:[W4_article](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w4)
---

### Week 5｜過学習と評価設計

| | |
|---|---|
| 目標 | 汎化の感覚をつかむ |
| 成果物 | 訓練/検証の損失曲線 |
| 記事 | 「わざと過学習させてみた」 |

- データを1/10にして、意図的に過学習させる
- 訓練損失と検証損失が乖離する瞬間を見る
- 早期終了、Dropout、データ増量の効果を比べる

- zenn:[W5_article](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w5)
---

### Week 6｜トークン化と画像入力

| | |
|---|---|
| 目標 | 「連続的なものをモデルの入力形式に変換する」を体験する |
| 成果物 | 画像パッチをトークンとして食わせるコード |
| 記事 | 「テキストと画像を同じ形にする」 |

- トークナイザを2〜3種類比較（日本語とコードの分割を見る）
- 画像を格子に切って、各パッチを1トークンにする
- 胴体は Week 2 のものをそのまま使う
  
- zenn:[W6_article](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w6)

---

### Week 7｜出口を動作に差し替える

| | |
|---|---|
| 目標 | Physical AI の入口に立つ |
| 成果物 | 2D環境で点が目標へ動くポリシー |
| 記事 | 「同じ Transformer でロボットを動かす」 |

- 平面上の点＋障害物1つの環境を numpy で書く（数十行）
- ルールベース制御器でお手本を数百本記録
- 回帰ヘッドで学習 → ロールアウトして**破綻を観察**
- 障害物を左右両方から回るお手本を混ぜて、**平均を取って突っ込む**現象を見る

**環境を凝らない。点が動けば目的は達成。**

- zenn:[W7_article](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w7)

---

### Week 8｜まとめる

| | |
|---|---|
| 目標 | 言語化して資産にする |
| 成果物 | 総まとめ記事1本＋リポジトリ整理 |
| 記事 | 「8週間でTransformerをどう理解したか」 |

- 8週分の実験ログを1本に統合
- 「LLMとPhysical AIの違い」を自分の言葉で説明する
- README を書く（面接で見せられる状態にする）
- 余力があれば "Attention is All You Need" を通読（**この順序が重要**）

- zenn:[W8_article](https://zenn.dev/miyamoto_gt/articles/transformer-0-1-w8)

