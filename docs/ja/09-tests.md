# 09 — テスト

[English](../09-tests.md)

どちらも実機は要らない。

```bash
make test                        # Python: 5 ファイル、テスト 91 個
make -C firmware/hosttest check  # C: オンボードの計算を Python 由来のゴールデンと突き合わせる
```

## Python 側 — `make test`

自己実行式のファイル 5 本を走らせる。pytest への依存はない。`all passed` が 5 回出る。

91 個のうち 58 個は `sim/tests/test_env.py` にあり、そのうち 4 個はゴールデンの
ロールアウトを再生して、許容誤差ではなく**完全一致**を要求する。環境の挙動が変われば
黙って通ることはない。

`sim/tests/test_train_config.py` は `--config` の往復を固定する —— 同梱の
`config.json` を読み戻して全設定値が完全一致すること、CLI の上書きが勝つこと、
[02-training.md](02-training.md) §8 の 3 段が「1 ノブずつの差」であり続けることを
検査する。

最後の 1 本（`robot/observation.py` の self-test）は同梱ポリシーを両方ロードして、
その場で組み立てた観測を通す。これが `policies/` のチェックポイントと観測ビルダの
整合の証明になる。

## C 側 — `make -C firmware/hosttest check`

ファームがコンパイルするのと**まったく同じヘッダ**をホスト上でコンパイルし、Python
から書き出したゴールデンに対して走らせる。再実装でもコピーでもない。

```
policy_forward PASS: max abs err 1.192e-07 (tol 5.0e-04) over 8 vectors
policy_forward PASS: max abs err 1.409e-04 (tol 5.0e-02) over 8 vectors
obs port (gz) PASS: max abs err 5.960e-08 (tol 1.0e-05) over 10 steps
notch PASS: max abs err 5.722e-06 (tol 1e-4)
obs port PASS: max abs err 4.899e-06 (tol 1.0e-05) over 10 steps
```

最初の 2 行は、同じ順伝播を float32 と float16 の 2 通りでビルドしたものである。これが
「ロボットは学習時と同じ数値を計算している」を願望ではなく検証可能な主張に変える検査
であり、実機側では `yt` が同じゴールデンを ESP32 の上で走らせて、float16 の行と同じ
誤差を報告しなければならない。許容誤差それぞれの意味は
[06-onboard-inference.md](06-onboard-inference.md) の「ホスト側のゴールデン」にある。

## 次に進む先

- [06-onboard-inference.md](06-onboard-inference.md) — ゴールデンの設計と、実機側の
  `yt` 自己テスト
- [03-simulation-check.md](03-simulation-check.md) — テストではなく歩容そのものの確認
