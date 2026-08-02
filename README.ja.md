# opencat-gym-onboard

[English](README.md)

Petoi Bittle X V2 を強化学習で歩かせる。PyBullet のシミュレーションの中で
Stable-Baselines3 の PPO で学習し、それをロボット自身の ESP32 の上で推論として走らせる。

## 何をするものか

同じポリシーが三つの場所で走る。その順に辿ることができる。

**1. シミュレーションの中で。** `sim/gait_stats.py` は学習済みポリシーを
`BittleSim2RealEnv` の中で 500 制御ステップぶん回し、その結果を、実機の工場歩行を
実測したものと突き合わせる。

```
$ python sim/gait_stats.py --model policies/02-straight/model.zip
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

**2. 実機を PC から駆動して。** `robot/run_policy.py` がシリアル（または TCP
ブリッジ）越しにループを閉じる。1 ステップごとに `V` トークンを送り、8 関節の指令角と
姿勢・角速度を受け取り、観測を組み立て、ネットワークを走らせ、新しい関節目標を `L` で
書き戻す。921600 baud での `V` の往復は中央値 8.1 ms。40 Hz ループがそもそも成立
するのは、この数字のおかげである。

**3. ロボット単体で。** ファームウェアがポリシーの重みを抱えていて、同じネットワークを
ロボットが元から積んでいる BiBoard V1（ESP32）の上で走らせる。歩行の開始・停止は
`y` トークンで、ループに PC は要らない。しかも sketch が OpenCat なので、この
トークンは USB シリアルと同じように Bluetooth からも届く —— `bleUart.h` が
シリアル読み取りと同じコマンドバッファに書き込む作りなので、BLE 側に手を入れずに
新トークンがそのまま BLE から叩けるようになった。つまりケーブルは完全に外せる。
実機での実測値は、40 Hz ティックの 25 ms 予算に対して推論 24.1 ms。テザーなし、
`02-straight` ポリシー（`model-e4c90c25` —— この id は実機セッションの方を指し、
本リポジトリに同梱のアーカイブとは異なる。両者が違う理由は
[docs/04-firmware.md](docs/04-firmware.md) 参照）での測定である。

三者の数値が一致するのは、観測ビルダ `robot/observation.py` を共有しているからである。
シミュレータがこれを import し、PC 側ドライバもこれを import する。ファームウェアの
`policyObs.h` はこれを C に移植したもので、同じ Python から書き出したゴールデンに
対してコンパイルし、突き合わせている。
[docs/ja/02-changes-from-opencat-gym.md](docs/ja/02-changes-from-opencat-gym.md) を参照。

## 歩くところを見る

上の 3 番目の主張は、コードを読むだけでは確かめようがないものである。テザーなし、
ループに PC を挟まない、推論はロボット自身の ESP32 の上。それを収めたのがこれで、
電池で動き、Bluetooth から起動をかけ、`policies/02-straight` を走らせている。

[![Bittle がテザーなしで歩く様子（横から）](docs/media/onboard-untethered-side.jpg)](docs/media/onboard-untethered-side.mp4)
[![Bittle がテザーなしで歩く様子（斜め上から。BLE の LED が点灯し、USB ケーブルが無いのが分かる）](docs/media/onboard-untethered-topdiag.jpg)](docs/media/onboard-untethered-topdiag.mp4)

このランでの実測値: 40 Hz ティックの 25 ms 予算に対して推論 24.1 ms、約 5 m を
約 50 s で破綻なく走破。上の 2 本はどちらもそのセッションからの短い抜粋で、数字は
セッション全体のものであり、この抜粋だけの数字ではない。

`01-imitation` と `02-straight` の背後にある学習時の 2 本のシミュレーション —
直進性の項を足す前後 — は
[docs/ja/05-training-story.md](docs/ja/05-training-story.md)
に、それが説明する数字のすぐそばに置いてある。

## クイックスタート

学習済みポリシーを 2 本同梱してあるので、実機も学習もなしで、まず何かが動くところまで
行ける。

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
make test
python sim/gait_stats.py --model policies/02-straight/model.zip
```

ファーム側を含めた完全な手順は
[docs/ja/01-install.md](docs/ja/01-install.md) にある。

## リポジトリの構成

| パス | 中身 |
|---|---|
| `sim/` | 学習。`env.py`（環境本体）、`train.py`、`gait_stats.py`、2 本のエクスポータ、`extract_reference.py`、それに `models/`・`reference/`・`tests/` |
| `robot/` | PC 側。`observation.py`（**観測の契約**）、`run_policy.py`、`probe.py`、`scripts/`（PowerShell のシリアルブリッジとログ採取） |
| `firmware/` | `OpenCatEsp32/` は Petoi の sketch に本プロジェクトの変更を積んだもの。`hosttest/` はオンボードの計算をホスト上でコンパイルして Python 由来のゴールデンと突き合わせる。`flash.ps1` がビルドと書き込み |
| `policies/` | `01-imitation/` と `02-straight/`。各々 `model.zip` + `config.json` + `report.md` |
| `data/` | `kwkF-baseline-7s.tsv`。模倣報酬の元になっている、工場歩行の 7 s ぶんのキャプチャ |
| `docs/` | 下の表に挙げる 5 本 |

`sim/env.py` が `robot/observation.py` を import するのであって、逆ではない。この向きは
意図したものである。観測とは何かを決めるのは実機が実際に報告できるものの側であり、
シミュレータがそれに合わせる。

## ドキュメント

| ドキュメント | 内容 |
|---|---|
| [docs/ja/01-install.md](docs/ja/01-install.md) | Python 環境とファームのツールチェーン。各節は「通れば成功」と分かるコマンドで終わる |
| [docs/ja/02-changes-from-opencat-gym.md](docs/ja/02-changes-from-opencat-gym.md) | upstream との差分。指令角の観測、40 Hz、遅延モデル、ドメインランダマイゼーション、報酬整形のノブ |
| [docs/ja/03-physics-model.md](docs/ja/03-physics-model.md) | URDF の形状由来の慣性を、実測の質量特性で置き換える |
| [docs/ja/04-firmware.md](docs/ja/04-firmware.md) | `V` トークン、IMU まわりの変更、オンボード推論 |
| [docs/ja/05-training-story.md](docs/ja/05-training-story.md) | 「PPO では歩かない」から「ロボットが自力で直進する」までの道筋と、その参考文献 |

英語版: [README.md](README.md)、5 本のドキュメントは [docs/](docs/) の下。

## ライセンスと帰属

MIT, Copyright (c) 2026 masaharu432 — [LICENSE](LICENSE) を参照。

第三者の著作物。それぞれのライセンス文書はその場に置いたままにしてある。

- **[ger01d/opencat-gym](https://github.com/ger01d/opencat-gym)**（MIT,
  (c) 2021 ger01d）— Bittle の URDF を無改変で再配布したものと、報酬設計。
  本プロジェクトは opencat-gym の fork ではなく、環境は新規に書いた実装である。
  報酬定数と `is_fallen()` の判定基準は `sim/env.py` の定義箇所にクレジットがある。
- **[PetoiCamp/OpenCatEsp32](https://github.com/PetoiCamp/OpenCatEsp32)**（MIT,
  (c) 2021 Rongzhong Li）— `firmware/OpenCatEsp32/` の下のファーム sketch。
  コミット `1a01f09` の時点で import し、その後のコミットで変更した。`LICENSE` は
  `firmware/OpenCatEsp32/LICENSE` に置いたままで、Petoi が `src/` の中で再配布して
  いるライブラリ群もそれぞれのライセンスのままである。
- **[MarcHesse/bittle-mujoco](https://github.com/MarcHesse/bittle-mujoco)**
  （Apache-2.0）— `sim/models/bittle.xml`。実測の質量特性の出所。

詳細は [NOTICE](NOTICE) にある。
