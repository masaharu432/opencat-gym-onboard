# opencat-gym-onboard

[English](README.md)

Petoi Bittle X V2 を強化学習で歩かせる。PyBullet のシミュレーションの中で
Stable-Baselines3 の PPO で学習し、それをロボットが元から積んでいる BiBoard V1
（ESP32）の上で推論として走らせる。

## できていること

同梱の `policies/02-straight` をシミュレーションで走らせたもの。そして同じポリシーを
実機で走らせたもの —— 電池のみ、ケーブルなし、ループに PC なし、起動は Bluetooth から。

[![02-straight のシミュレーション歩行](docs/media/sim-02-straight.jpg)](docs/media/sim-02-straight.mp4)
[![Bittle がテザーなしで歩く様子（横から）](docs/media/onboard-untethered-side.jpg)](docs/media/onboard-untethered-side.mp4)
[![Bittle がテザーなしで歩く様子（斜め上から。BLE の LED が点灯し、USB ケーブルが無いのが分かる）](docs/media/onboard-untethered-topdiag.jpg)](docs/media/onboard-untethered-topdiag.mp4)

この動画が示していること。

- **シミュレーションで**、40 Hz で 500 制御ステップ、転倒 0 回。1.35 m を 0.108 m/s で
  進み、関節の可動範囲・ストライド周期・ロールの peak-to-peak がいずれも、実測した
  標準歩容（OpenCat にあらかじめ用意されている歩容）の許容範囲に収まっている。
- **実機・有線で**、40 Hz のループが通信のとりこぼし 0 回で閉じ、1 ステップあたりの
  周期時間の中央値は 25 ms の予算に対して 9.8–10.4 ms。
- **実機・単体で**、推論が ESP32 の上で同じ 25 ms 予算に対して 24.1 ms で走り、
  約 5 m を約 50 s、破綻なく歩いた。

動画はいずれも短い抜粋で、数字はラン全体のものである。5 m の無拘束ランはテレメトリを
取っていないので、その直進性について定量的な主張はしない。何が実測で何がそうでないかは
[docs/ja/02-training.md](docs/ja/02-training.md) §5–6 に明記してある。

## 三つの段階

同じポリシーが三つの場所で走る。その順に辿ることができる。

**1. 学習（シミュレーション）。** `sim/train.py` が `BittleSim2RealEnv` の上で PPO を
学習する。これは実機に合わせた PyBullet 環境で、40 Hz 制御、*指令*関節角から組み立てる
観測、8.1 ms の駆動遅延、実測の質量特性、そして標準歩容 —— OpenCat にあらかじめ
用意されている歩容 —— を実機で採ったキャプチャを模倣する報酬を持つ。
→ [docs/ja/02-training.md](docs/ja/02-training.md)、
[docs/ja/03-simulation-check.md](docs/ja/03-simulation-check.md)

**2. 有線推論（ループに PC）。** `robot/run_policy.py` がシリアル（または TCP ブリッジ）
越しにループを閉じる。毎ステップ `V` トークンを送り、指令関節角 8 個と姿勢・角速度を
受け取り、観測を組み立て、ネットワークを PC 上で走らせ、新しい関節目標を `L` で書き戻す。
921600 baud での `V` の往復は中央値 8.1 ms で、そもそも 40 Hz のループが成立するのは
これによる。
→ [docs/ja/04-firmware.md](docs/ja/04-firmware.md)、
[docs/ja/05-tethered-inference.md](docs/ja/05-tethered-inference.md)

**3. オンボード推論（ロボット単体）。** ファームウェアがポリシーの重みを抱え、同じ
ネットワークを BiBoard V1（ESP32）の上で走らせる。歩行の開始・停止は `y` トークンで、
ループに PC は要らない。しかも sketch が OpenCat なので、このトークンは USB シリアルと
同じように Bluetooth からも届く —— `bleUart.h` がシリアル読み取りと同じコマンド
バッファに書き込む作りなので、BLE 側に手を入れずに新トークンがそのまま BLE から叩ける
ようになった。つまりケーブルは完全に外せる。
→ [docs/ja/06-onboard-inference.md](docs/ja/06-onboard-inference.md)

三者の数値が一致するのは、観測ビルダ `robot/observation.py` を共有しているからである。
シミュレータがこれを import し、PC 側ドライバもこれを import する。ファームウェアの
`policyObs.h` はこれを C に移植したもので、同じ Python から書き出したゴールデンに
対してコンパイルし、突き合わせている。

## クイックスタート

同じ三つの段階を、コマンドで。**Python 環境は 2 つ作る** —— 学習用（`sim/`）と
実機用（`robot/`）で必要なパッケージが違うので、venv もそれぞれのコードの隣、
`sim/.venv` と `robot/.venv` に作る。

以下は**動作確認している構成**、すなわち学習を WSL2、実機操作を Windows で走らせた
場合のコマンドである。この分け方は必須ではない。ベアメタルの Linux なら実機側も
含めて全部 Linux で完結する（`arduino-cli` にも Linux 版がある）。

```bash
# 1. 学習側 —— WSL2 / Linux
sudo apt install python3.12-venv build-essential
python3 -m venv sim/.venv
. sim/.venv/bin/activate
pip install -r requirements.txt
```

```powershell
# 2. 実機側 —— Windows
py -3.12 -m venv robot\.venv
robot\.venv\Scripts\activate
pip install -r requirements-robot.txt
```

完全版は [docs/ja/01-install.md](docs/ja/01-install.md)。ファームのツールチェーン、
実機側に pybullet が要らない理由、venv を同じ場所に作ってはいけない理由もそこにある。

**1. 学習する。** **標準歩容を模倣して歩くところまでは、1 回の学習で到達する。**

```bash
python sim/train.py --config policies/01-imitation/config.json
```

これが `policies/01-imitation` を作ったコマンドそのものである。学習は毎回 `config.json`
を書き出すので、それをそのまま食わせれば同じレシピで回る。同梱ポリシーの `config.json`
がその記録である。CPU のみ、20 コアの機械・`--n-envs 14` で 2M ステップに約 45 分。
できあがるのは 500 ステップ転倒 0・標準歩容（`kwkF`）の envelope 内の歩容で、実機の
ベンチでも 40 Hz を
とりこぼしなく完走している。個別のフラグを併記すればそちらが勝つので、`--steps 20000`
を足せば同じレシピの短い試走になる。

**そこから先 —— まっすぐ歩く、左右対称に着地する、前脚が震えない —— は、この歩容を
土台にして罰を 1 つずつ足していく段階学習で得ている。** それが `policies/02-straight`
である。同じ config を一気にスクラッチで学習すると 1M でも 2M でも全条件 0.3〜0.5 秒で
転倒し（実測）、段階を踏むと歩く。**上の動画で歩き、ファームに載っているモデルは、
そうやって学習されたものである。** 手順は
[docs/ja/02-training.md](docs/ja/02-training.md) §8（3 段・合計 4M ≒ 1 時間半）。

学習は決定的で、`requirements.txt` の固定版と同じ seed なら同じ重みになる
（手順は実走で検証済み — [docs/ja/02-training.md](docs/ja/02-training.md) §8）。
ライブラリの版が違えば結果は変わりうる。

**学習を飛ばしたい場合**、ポリシーは 2 本とも `policies/` に入っていて、以下はそのまま
そちらに対して動く。

**2. シミュレーションで確認する。** 実機は要らない。

```bash
python sim/gait_stats.py --model policies/02-straight/model.zip --video walk.mp4
python sim/gait_stats.py --model policies/02-straight/model.zip
```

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

まず動画で見て、それから数値で測る。報酬を稼いだだけの歩容 —— 膝で擦る、二足で跳ねる、
足を引きずる —— はスカラー報酬には出ないが、10 秒の動画では一目で分かる。
→ [docs/ja/03-simulation-check.md](docs/ja/03-simulation-check.md)

**3. 対応ファームをロボットに書き込む。** 

ロボットの **BiBoard V1 の USB ポートと
Windows PC の USB ポートを USB ケーブルでつなぐ**。これでボードが COM ポート
（ここでは `COM4`）として見えるようになる。**電池スイッチは OFF のまま**にすること
—— サーボに電源が入っていなければ、書きかけのファームで機体が暴れることはない。
実行はWindows PowerShell で。

```powershell
cd firmware
.\flash.ps1 -CompileOnly            # ビルドのみ、サイズを表示
.\flash.ps1 -Port COM4              # ビルドして書き込み
```

→ [docs/ja/04-firmware.md](docs/ja/04-firmware.md)（`V~` の立ち上げ確認もここ）

**4. 有線で、PC をループに入れて歩かせる。** 

USBはPCと接続したまま、電池 ON。最初のランは確認のため吊るした状態で。実行は Windows PowerShell で。

```powershell
python robot/run_policy.py --model policies/02-straight/model.zip --serial COM4
```

`--serial` には OS が実機を見せているポートを渡す。**閉ループは Windows ネイティブで
走らせること** —— Windows 側の Python が `--serial COM4` を直接開く。
→ [docs/ja/05-tethered-inference.md](docs/ja/05-tethered-inference.md)

**5. ロボットのオンボードマイコン BiBoard V1 で推論を実行して歩かせる。**

シミュレーションと PC 側の推論実行で動作確認できた重みを、C 言語のヘッダに書き出す。
それを include したファームウェアのソースをビルドして書き込む。

```bash
python sim/export_weights.py policies/02-straight/model.zip   # -> firmware/OpenCatEsp32/src/policyWeights.h
cd firmware; .\flash.ps1
```

歩行の開始・停止は `y` トークン 1 つである。USB でも Bluetooth でも同じトークンが
効く。Python から叩く例を 1 本入れてある。`--seconds` を付けなければ**実行のたびに
トグル**する（`y` 自体がファーム側でトグルなので、start と stop に分かれてはいない）。
付ければその秒数だけ歩いて自動で止まる。

```bash
python robot/walk.py --device COM4              # USB。もう一度実行すると止まる
python robot/walk.py --device BT                # Bluetooth。名前でスキャンして接続
python robot/walk.py --device BT --seconds 7    # 7 秒歩いて自動で止める
```

経路は `--device` だけで切り替わり、その先の挙動は共通である。純正のモバイルアプリで
接続し、カスタムコマンドに `y` を登録して実行しても同じである。

→ [docs/ja/06-onboard-inference.md](docs/ja/06-onboard-inference.md)（書き込み直後に
踏むべき確認もここ）

手順 3 以降は実機が要る。

## 動作確認した環境

| 段階 | どこで走らせたか |
|---|---|
| 学習・シミュレーション | WSL2（Ubuntu 24.04、Python 3.12.3）、CPU のみ。`requirements.txt` |
| 有線推論・オンボード歩行の操作 | Windows（Python 3.12.10）。Windows 側の Python が `--serial COM4` を直接開く。`requirements-robot.txt` |
| ファームのビルドと書き込み | Windows、`arduino-cli` 1.5.1 と `esp32` core 2.0.12 |

学習側を Windows で走らせたことはない。`pybullet` に Windows ホイールが無く、ソース
ビルドになるためで、そこは通していないので「動く」とは書かない。

**GPU はどこにも使っていない —— 学習でも推論でも。** `sim/train.py` は
`device="cpu"` を固定し、`requirements.txt` は既定の PyPI ビルドではなく CPU 専用の
`torch` ホイールを意図的に入れる。ネットワークも隠れ層 256 が 2 段と小さいので、
段階 2 では PC の CPU で 40 Hz を保ち、段階 3 では 240 MHz の ESP32 の上で走る。

## テスト

実機なしで全部走る。Python 側 91 個と、ファームと同じヘッダをホストでコンパイルして
ゴールデンと突き合わせる C 側。

```bash
make test
make -C firmware/hosttest check
```

何をどう検査しているかは [docs/ja/09-tests.md](docs/ja/09-tests.md)。

## リポジトリの構成

| パス | 中身 |
|---|---|
| `sim/` | 学習。`env.py`（環境本体）、`train.py`、`gait_stats.py`、2 本のエクスポータ、`extract_reference.py`、それに `models/`・`reference/`・`tests/` |
| `robot/` | PC 側。`observation.py`（**観測の契約**）、`run_policy.py`（PC 側推論の閉ループ）、`walk.py`（オンボード歩行の開始・停止。`--device` で USB / BT）、`probe.py`、`scripts/`（PowerShell のシリアルブリッジとログ採取） |
| `firmware/` | `OpenCatEsp32/` は Petoi の sketch に本プロジェクトの変更を積んだもの。`hosttest/` はオンボードの計算をホスト上でコンパイルして Python 由来のゴールデンと突き合わせる。`flash.ps1` がビルドと書き込み |
| `policies/` | `01-imitation/` と `02-straight/`。各々 `model.zip` + `config.json` + `report.md` |
| `data/` | `kwkF-baseline-7s.tsv`。模倣報酬の元になっている、標準歩容の 7 s ぶんのキャプチャ |
| `docs/` | 下の表に挙げる 8 本 |

`sim/env.py` が `robot/observation.py` を import するのであって、逆ではない。この向きは
意図したものである。観測とは何かを決めるのは実機が実際に報告できるものの側であり、
シミュレータがそれに合わせる。

## ドキュメント

実際に作業が進む順に並べてある。

| ドキュメント | 内容 |
|---|---|
| [docs/ja/01-install.md](docs/ja/01-install.md) | インストールと環境設定。Python 環境と、固定した Arduino/ESP32 ツールチェーンの入手先・ボード設定 |
| [docs/ja/02-training.md](docs/ja/02-training.md) | 学習。「PPO では歩かない」から「ロボットが自力で直進する」までの道筋と、その参考文献 |
| [docs/ja/03-simulation-check.md](docs/ja/03-simulation-check.md) | シミュレーションでの確認。動画で見て、実機の標準歩容と突き合わせて測る |
| [docs/ja/04-firmware.md](docs/ja/04-firmware.md) | ロボットに必要なファーム。`V` トークン、IMU まわりの変更、ビルドと書き込み |
| [docs/ja/05-tethered-inference.md](docs/ja/05-tethered-inference.md) | PC をループに入れたままの有線歩行。シリアルまたは TCP ブリッジ経由 |
| [docs/ja/06-onboard-inference.md](docs/ja/06-onboard-inference.md) | ネットワークを ESP32 に載せ、有線で検証してから、ケーブルを外す |
| [docs/ja/09-tests.md](docs/ja/09-tests.md) | テスト。Python 91 個と、ファームと同じヘッダを叩くホスト側ゴールデン |

背景。手順ではなく理由が要るときに。

| ドキュメント | 内容 |
|---|---|
| [docs/ja/07-environment-design.md](docs/ja/07-environment-design.md) | upstream との差分。指令角の観測、40 Hz、遅延モデル、ドメインランダマイゼーション、報酬整形のノブ |
| [docs/ja/08-physics-model.md](docs/ja/08-physics-model.md) | URDF の形状由来の慣性を、実測の質量特性で置き換える |

英語版: [README.md](README.md)、8 本のドキュメントは [docs/](docs/) の下。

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
