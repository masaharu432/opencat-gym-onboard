# 03 — シミュレーションでの確認

[English](../03-simulation-check.md)

学習が出すのは報酬曲線である。報酬曲線は、ロボットが歩いているかどうかを教えてくれない。
ポリシーを実機に近づける前に、歩容そのものについての確認を二つ通す。見ることと、実機と
突き合わせて測ること。

どちらも実機は要らない。

## 見る

```bash
python sim/gait_stats.py --model policies/02-straight/model.zip --video walk.mp4
```

`--video auto` にすると、モデル名とハッシュからファイル名を作る
（`walk_<run>_<sha8>.mp4`）。動画が、それを生んだモデルから離れ離れにならないように
するためである。拡張子を `.gif` にすれば GIF も出る。

これはこのリポジトリで一番安上がりなバグ検出器である。報酬をハックしただけのポリシー
—— 膝で擦って進む、二足で跳ねる、足を引きずる、倍の周波数で回る —— はスカラーの報酬
には現れないことがあるが、10 秒の動画では一目で分かる。測る前に、見ること。

同梱の 2 本の動画は [README](../../README.ja.md) と
[02-training.md](02-training.md) §5 にある。

## 測る

```bash
python sim/gait_stats.py --model policies/02-straight/model.zip
```

ポリシーを 500 制御ステップ —— 40 Hz で 12.5 s —— ぶん回し、`kwkF`（OpenCat の
標準歩容を実機で採ったもの、`data/kwkF-baseline-7s.tsv`）と突き合わせる。

```
model    : .../policies/02-straight/model.zip (sha256 c8211f15)
steps    : 500 at 40 Hz (12.5 s), falls: 0
reward   : 5996.9   forward: 1.35 m (0.108 m/s)

  metric                  policy           kwkF    tol  verdict
  shoulder range     5.0 .. 77.0   14.0 .. 75.0   20.0  ok
  knee range       -15.0 .. 33.0  -13.0 .. 33.0   20.0  ok
  stride period             1.45           1.46    0.5  ok
  roll p2p                 14.30          14.50   10.0  ok

verdict  : within kwkF envelope
```

各行が何のためにあるのか。

| 行 | なぜ見るのか |
|---|---|
| `falls` | 500 ステップで 1 回でも転べば、その時点で失格 |
| 肩・膝の可動範囲 | 実機のサーボがその時間内に到達できない範囲を使う歩容は、そもそも転移しない |
| ストライド周期 | 模倣報酬が狙っているのは実測の 1.470 s。半分や倍で回っているものは、速く歩いているのではなく回り方を間違えている |
| ロール p2p | 不安定な歩容が最初に出るのは胴体のロールである。実測のベースラインは 14.5 deg |

verdict の行はスクリーニングであって合格証ではない。ここが報告するのは関節可動範囲・
ストライド・ロールであって、**進行方向ではない**。envelope の内側に収まったまま、
着実に曲がっていくポリシーはありうる。実際にそうなったからこそ
[02-training.md](02-training.md) §5 が存在する。

対照として、もう一方の同梱ポリシー —— 直進性の項を外しただけの同じレシピ —— も
envelope の内側に収まるが、ロールの peak-to-peak は目に見えて大きい（19.40 deg 対
14.30）。

```bash
python sim/gait_stats.py --model policies/01-imitation/model.zip
```

両ポリシーの数値はそれぞれの `report.md` に記録してある。

## 次に進む先

- [04-firmware.md](04-firmware.md) — 対応するファームをロボットに書き込む
- [02-training.md](02-training.md) — 同梱 2 本が何で違うのか、そしてその差が何を
  示し、何を示していないのか
