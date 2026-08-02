# 01 — インストール

[English](../01-install.md)

独立に導入できる二つの部分からなる。

- **Python 側**。ポリシーを学習し、シミュレーションで評価する。実機は要らない。
- **ファーム側**。学習したポリシーをロボットに載せる。BiBoard V1_0 を積んだ Bittle X V2、
  USB ケーブル、そして Arduino のツールチェーンを動かす Windows ホストが要る。

以下のどの節も、そこが通ったかどうかが出力で分かるコマンドで終わる。

---

## 1. Python 側

**Python 3.12.3** で確認している。バージョンの固定は
[`requirements.txt`](../../requirements.txt) にある。

リポジトリのルートで:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Debian と Ubuntu では、`python3 -m venv` を使う前に対応する `venv` パッケージを
入れておく必要がある（`apt install python3.12-venv`）。入っていないと最初のコマンドが
"ensurepip is not available" で落ちる。Windows なら `py -3.12 -m venv .venv` と
`.venv\Scripts\activate`。

ダウンロードが重いのは `torch`。`requirements.txt` はデフォルトの PyPI ビルドではなく
PyTorch の CPU 専用ホイールの索引を向いている
（`--extra-index-url .../whl/cpu`、パッケージは `torch==2.13.0+cpu`）。この
リポジトリの学習はすべて CPU で行う（`sim/train.py` は `device="cpu"` を固定して
いる）ので、デフォルトの PyPI ホイールだと使われない CUDA/cuDNN/triton 系のパッケージが
数 GB 分ついてくることになる。`pybullet` は Linux ではソースからビルドされるので
C++ コンパイラが要る。Debian と Ubuntu なら `build-essential`。

### 確認

```bash
make test
```

`make test` は自己実行式のテストファイル 5 本を走らせる。pytest への依存はない。
`all passed` が 5 回出て、終了コード 0 になれば通っている。5 本のうち最後の 1 本は
同梱ポリシーを両方ロードし、その場で組み立てた観測を通すので、きれいに通れば
`policies/` のチェックポイントが観測ビルダと整合していることの証明にもなる。

```
test_policy_accepts_it:
  01-imitation: policy consumed a 249-float observation, action=[-0.058  1.    -0.567  0.809 -0.136  0.423 -0.047  0.348]
  02-straight: policy consumed a 249-float observation, action=[ 0.024  0.409 -0.374  0.267 -0.35   0.318 -0.123 -0.001]

all passed
```

本命は `sim/tests/test_env.py` で、テストは 58 個。うち 4 個はゴールデンのロールアウトを
再生して、許容誤差ではなく完全一致を要求する。

`make` が使えない環境では、同じ 5 本を手で叩けばよい。一覧は
[`Makefile`](../../Makefile) にある。

---

## 2. 同梱ポリシーをシミュレーションで動かす

入れるものは何もない。すでに手元にあるもので動く。

```bash
python sim/gait_stats.py --model policies/02-straight/model.zip
```

ポリシーを 500 制御ステップ（40 Hz で 12.5 s）ぶん回し、関節の可動範囲・ストライド
周期・ロールの振幅を `kwkF` — 実機で実測した工場歩行 — と比較する。verdict の行が
`within kwkF envelope` になれば通っている。`--video walk.mp4` を足せばロールアウトの
描画も出る。

### 確認

```bash
python sim/gait_stats.py --model policies/01-imitation/model.zip
```

対照としてもう一方の同梱ポリシー。直進性の項を外しただけの同じレシピである。これも
envelope の内側に収まるが、ロールの peak-to-peak は目に見えて大きい（19.40 deg 対
14.30）。両ポリシーの数値はそれぞれの `report.md` に記録してある。

---

## 3. 学習のスモークラン

```bash
python sim/train.py --steps 20000 --name docs_smoke
```

並列環境 8 本での PPO。`--steps` は下限であって、ロールアウトバッファの都合で切り上が
るため、20,000 は 32,768 になる。`sim/runs/docs_smoke_1/` が作られ、その中に
`model.zip`・`config.json`・TensorBoard のイベントファイルが入る。最後に、いま書いた
モデルに対する `gait_stats.py` のコマンドが表示される。`sim/runs/` は gitignore して
ある。

2 万ステップは配線の通し確認であって学習ではない。この結果は歩かない。本番は
1–2 M ステップである。同梱ポリシーが実際に何で学習されたかは
[05-training-story.md](05-training-story.md) にある。

### 確認

最後の数行が生成物の場所を示す（所要時間とレートは当然、機械次第である）。

```
elapsed   : 46.6s for 32,768 steps (703 steps/s with 8 envs)
model     : .../sim/runs/docs_smoke_1/model.zip
config    : .../sim/runs/docs_smoke_1/config.json

evaluate the gait against the real kwkF baseline:
  ./gait_stats.py --model .../sim/runs/docs_smoke_1/model.zip --dt 0.025
```

---

## 4. オンボードの計算を、ホスト上で突き合わせる

C++ コンパイラと `make` が要るが、ロボットは要らない。ファームがコンパイルするのと
まったく同じヘッダをコンパイルし、Python から書き出したゴールデンに対して走らせる。

```bash
make -C firmware/hosttest check
```

期待される出力 — 5 行、すべて `PASS`:

```
policy_forward PASS: max abs err 1.192e-07 (tol 5.0e-04) over 8 vectors
policy_forward PASS: max abs err 1.409e-04 (tol 5.0e-02) over 8 vectors
obs port (gz) PASS: max abs err 5.960e-08 (tol 1.0e-05) over 10 steps
notch PASS: max abs err 5.722e-06 (tol 1e-4)
obs port PASS: max abs err 4.899e-06 (tol 1.0e-05) over 10 steps
```

最初の 2 行は、同じ順伝播を float32 と float16 の 2 通りでビルドしたものである。
それぞれの許容誤差が何を言っているのか、そしてなぜこれが「ロボットは学習時と同じ数値を
計算している」を願望ではなく検証可能な主張に変える検査なのかは
[04-firmware.md](04-firmware.md) にある。

---

## 5. ファーム側

ここから先はロボットが要る。そしてここは、バージョンを間違えると黙って 1 日を失う
場所でもある。だからバージョンは厳密に書く。

**書き込む前に [04-firmware.md](04-firmware.md) を読むこと。** 書き込みは工場ファームを
上書きする。何をどう変えてあり、なぜそうしたのかはその文書にある。

### ツールチェーン

| 項目 | バージョン | 備考 |
|---|---|---|
| arduino-cli | 1.5.1 | `latest` は rc に転送されるので、必ず固定する |
| ESP32 core | 2.0.12 ちょうど | 2.0.13 以降はこの基板で起動しない。3.x は非互換 |
| ArduinoJson | 7.4.3 | sketch は v7 の `JsonDocument` API を使う。6.x ではコンパイルが通らない |
| MU Vision Sensor 3 | 1.2.2 | ライブラリインデックスに無い。<https://github.com/mu-opensource/MuVisionSensor3> から手動で入れる |

MU Vision Sensor のライブラリは、カメラを無効にしていても必要である。
`firmware/OpenCatEsp32/src/camera.h` が `MuVisionSensor.h` を機能ガードの外側で
include しており、その `camera.h` 自体が無条件に include されるからである。

ESP32 core 本体にも 1 箇所だけパッチが要る。インストール済みの 2.0.12 パッケージの中の、
`sdkconfig.h` の `qio_qspi` 版の末尾に追記する（`qio_qspi` を選ぶのは、下の Flash Mode
が QIO だからである）:

```c
#define CONFIG_DISABLE_HAL_LOCKS 1
```

### ボード設定

ボードを選ぶためのソース改変は要らない。`OpenCatEsp32.ino` にはすでに
`#define BITTLE` と `#define BiBoard_V1_0` が書いてある。Arduino IDE では ESP32 Dev
Module を選び、設定は次のとおり。

| 設定 | 値 |
|---|---|
| Partition Scheme | **Minimal SPIFFS** |
| Flash Mode | QIO |
| Flash Frequency | 80 MHz |
| Flash Size | 4 MB |
| CPU Frequency | 240 MHz |
| PSRAM | disabled |
| Core Debug Level | none |
| Upload Speed | 921600 |

パーティションスキームは選択の余地がない。既定のスキームだとアプリケーション領域が
1,310,720 バイトしかなく、sketch が入らない。Minimal SPIFFS なら 1,966,080 バイトになる。

`arduino-cli` の FQBN 一本にまとめると次のようになる。`flash.ps1` が使っているのも
これである。

```
esp32:esp32:esp32:UploadSpeed=921600,CPUFreq=240,FlashFreq=80,FlashMode=qio,FlashSize=4M,PartitionScheme=min_spiffs,DebugLevel=none,PSRAM=disabled
```

### 重みヘッダ

`firmware/OpenCatEsp32/src/policyWeights.h` が無いとビルドは始まらない。これは
チェックポイントから生成するもので、このリポジトリに入っているのは
`policies/02-straight` のものである。作り直したいとき、あるいは別のポリシーを
ファームに載せたいときは:

```bash
python sim/export_weights.py policies/02-straight/model.zip
```

このヘッダは、重みの float32 像と float16 像の両方、ネットワークの次元、指令の積分に
使う定数、モデルの短い内容ハッシュ（`POLICY_MODEL_ID`）、そしてホスト側テストと
ロボット自身の自己テストの双方が突き合わせる (観測, 行動) のゴールデン 8 組を持って
いる。

### ビルドと書き込み

`firmware/flash.ps1`（PowerShell、Windows）はコンパイルと書き込みを 1 手でやる。これは
意図的である。ソースより古いバイナリを書き込むのは、簡単に起き、そして高くつく
間違いだからである。重みヘッダが無ければ動き出さないし、これから書き込むモデル ID を
表示してから進む。

sketch は自分の位置からの相対で解決するが、以下の例は `firmware/` から書いてある。

```powershell
cd firmware
.\flash.ps1 -CompileOnly            # build only, print the binary size
.\flash.ps1 -Port COM4              # build and upload
```

`-CompileOnly` は上のツールチェーンだけで動き、ロボットは要らない。これは実行して
検証済みである。Windows・`arduino-cli` 1.5.1 で、重みヘッダの前提条件を強制し、
これから書き込むモデル ID を表示し、1,599,136 バイトのバイナリを作った（ツールチェーン
ごとのサイズは [04-firmware.md](04-firmware.md) 参照）。`-Port COM4` での書き込みと、
下にある基板上の `yt` 自己テストは**実機依存**である。ロボットが手元に無いと検証できない。

既定のビルドは重みを float16 に量子化する（`-DPOLICY_F16`）。`-F32` を付けると
フル精度版になる。A/B には有用だが、このハードウェアでは 40 Hz の予算に収まらない。

**IMU の設定やファームの世代が変わる書き込みをしたあとは、必ずジャイロを再較正
すること。** ロボットを水平に置き、手を触れずに `gc` を送る。NVS に入っているオフセットは
生の LSB カウントなので、フルスケールレンジが変わると意味を失う。

### 確認

シリアルモニタを **921600 baud** で開き、次を送る。

```
V~
```

終端文字に注意すること。大文字トークンはバイナリ引数を取るので、終端は改行ではなく
`~` である。`V` に改行を付けても動きはするが、往復のたびに 10 ms のタイムアウトを
支払うことになる。健全な応答は、タブ区切りの整数 14 個からなる 1 行である。関節角
8 個（degree）に続いて yaw・pitch・roll と角速度 3 個。後者はいずれも 10 倍した値である。

続けて、オンボードのポリシーを確かめる。

```
yt
```

自己テストは 8 組のゴールデンベクトルを ESP32 上のネットワークに通し、モデル ID、
ゴールデンに対する最悪誤差、推論時間（マイクロ秒）を表示する。この誤差は、
`make -C firmware/hosttest check` がホスト上の float16 ビルドについて報告した値と
一致していなければならない。その一致こそがゴールデンベクトルの存在理由である。同梱の
`02-straight` ポリシーでは、推論時間の実測は 25,000 µs の予算に対して 24,082 µs だった。

`y` 単体でオンボード歩行の開始と停止をする。ロボットは床に置き、電池スイッチを入れ、
手をすぐ届く位置に置いておくこと。

### PC 駆動の推論

三通りの実行方法（[README](../../README.ja.md) 参照）の真ん中——オンボードでも
シミュレーションでもない方法。`robot/run_policy.py` は直接のシリアル接続、または
TCP ブリッジ（`scripts/bittle_bridge.ps1`）でループを閉じる。`V` トークンを読み、
PC 側でネットワークを走らせ、`L` で関節目標を書き戻す:

```bash
python robot/run_policy.py --model policies/02-straight/model.zip --serial COM4
```

**実機が要る**: ロボットを接続し、電池を入れておくこと。`--serial COM4` に
シミュレーションの代替はない——OS がロボットを列挙するポートを指定する。
`--host`/`--port` は代わりに TCP ブリッジと話す。WSL から `usbipd` なしで
これを動かすための経路である。

---

## 次に読むもの

- [02-changes-from-opencat-gym.md](02-changes-from-opencat-gym.md) — この環境が
  何を違うやり方でやっているか、そしてその理由
- [05-training-story.md](05-training-story.md) — 同梱ポリシーがどう作られたか
