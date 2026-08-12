# 01 — インストール

[English](../01-install.md)

三つの部分からなる。**Python 環境は 2 つ作る。** 学習側（`sim/`）と実機側（`robot/`）で
必要なパッケージが違うからで、venv もそれぞれのコードの隣に置く。

| | 何のため | 動作確認した OS |
|---|---|---|
| **1. 学習側の Python**（`sim/.venv`） | ポリシーを学習し、シミュレーションで評価する。実機は要らない | WSL2 (Ubuntu 24.04) |
| **2. 実機側の Python**（`robot/.venv`） | ロボットを動かす | Windows |
| **3. ファームのツールチェーン** | ポリシーをロボットに書き込む。BiBoard V1_0 を積んだ Bittle X V2 と USB ケーブルが要る | Windows |

**右の列は「確認したのはここ」という意味であって、要件ではない。** ベアメタルの Linux
なら全部 Linux 側で完結する —— `arduino-cli` は Linux（x86_64・ARM64・ARMv6/7）と macOS
のビルドも出しているし、シリアルポートも普通に見える。この分け方になっているのは、
ここでの母艦が Windows + WSL2 だからにすぎない。

Python 環境が 2 つに分かれるほうには実質的な理由がある。学習には `pybullet` が要るが、
**pybullet は manylinux のホイールしか出していない**ので、Windows では `.tar.gz` からの
ソースビルドになり C++ ツールチェーンが要る。一方で実機を動かす側は pybullet を一切
使わない（`run_policy.py` は `model.zip` を読んでネットワークを回すだけ、`walk.py` は
トークンを 1 個送るだけ）。そこで実機側は
[`requirements-robot.txt`](../../requirements-robot.txt) という別のリストにしてある。

この文書は、二つのツールチェーンを揃えるところまでを扱う。揃ったあとに何を*する*のかは
[README](../../README.ja.md) のクイックスタートに、テストは
[09-tests.md](09-tests.md) に、実機の立ち上げ確認は [04-firmware.md](04-firmware.md)
にある。

---

## 1. 学習側の Python

**Python 3.12.3** で確認している。バージョンの固定は
[`requirements.txt`](../../requirements.txt) にある。

**まずシステムのパッケージから。** Debian と Ubuntu では:

```bash
sudo apt install python3.12-venv build-essential
```

`python3.12-venv` が無いと `python3 -m venv` が "ensurepip is not available" で
落ちる。`build-essential` が要るのは、`pybullet` が Linux ではソースからビルド
されるため（C++ コンパイラが必要）。

その上で、リポジトリのルートで。venv は学習コードの隣、`sim/.venv` に作る（理由は
次節）:

```bash
python3 -m venv sim/.venv
. sim/.venv/bin/activate
pip install -r requirements.txt
```

ダウンロードが重いのは `torch`。`requirements.txt` はデフォルトの PyPI ビルドではなく
PyTorch の CPU 専用ホイールの索引を向いている
（`--extra-index-url .../whl/cpu`、パッケージは `torch==2.13.0+cpu`）。この
リポジトリの学習はすべて CPU で行う（`sim/train.py` は `device="cpu"` を固定して
いる）ので、デフォルトの PyPI ホイールだと使われない CUDA/cuDNN/triton 系のパッケージが
数 GB 分ついてくることになる。


`make -C firmware/hosttest check` にはこれに加えて C++ コンパイラと `make` が要るが、
ロボットは要らない。Debian と Ubuntu なら上の `build-essential` で足りている。

---

## 2. 実機側の Python

ここでは実機を Windows 側につないでいるので、実機を動かす Python も Windows に置いて
いる。**Python 3.12.10** で確認している。Linux につないでいるなら、同じことを
`python3 -m venv robot/.venv` で作った環境でやればよい。

venv は実機側コードの隣、`robot/.venv` に作る。

```powershell
py -3.12 -m venv robot\.venv
robot\.venv\Scripts\activate
pip install -r requirements-robot.txt
```

### なぜ venv を 2 か所に分けるのか

見た目の問題ではない。**リポジトリを Windows と WSL の両方からマウントしていると、
venv を同じディレクトリに作った時点で壊れる。**

- venv はプラットフォーム固有である。Linux は `bin/` を、Windows は `Scripts/` を作る。
- `pyvenv.cfg` はディレクトリに 1 個しかなく、`home =` に作った側の**絶対パス**が入る。

したがって同じ `.venv/` に両方作ると、後から作ったほうが `pyvenv.cfg` を上書きし、
先に作ったほうが壊れる。ディレクトリが消えるわけではないので気づきにくく、`bin/` と
`Scripts/` が同居した状態だけが残る。

`sim/.venv` と `robot/.venv` に分けておけば、この衝突が起こりようがない。どちらも
`.gitignore` の `.venv/` に掛かるので、コミットに紛れ込む心配もない。リポジトリの外
（`%USERPROFILE%\venvs\bittle` など）に置いてもよい。要は同じ場所に作らなければよい。

### 実機側に pybullet が無い理由

[`requirements-robot.txt`](../../requirements-robot.txt) には **pybullet も
tensorboard も入っていない。** これは削り忘れではなく意図で、実機側は何もシミュレート
しないからである。おかげで Windows 側は全部ホイールで入り、C++ ツールチェーンが要らない。

---

## 3. ファームのツールチェーン

ここは、バージョンを間違えると黙って 1 日を失う場所である。だからバージョンは厳密に
書く。この節の範囲ではまだロボットは要らない。揃えたツールチェーンで何をするのかは
[04-firmware.md](04-firmware.md) にある。

### バージョン

| 項目 | バージョン | 備考 |
|---|---|---|
| arduino-cli | 1.5.1 | `latest` は rc に転送されるので、必ず固定する |
| ESP32 core | 2.0.12 ちょうど | 2.0.13 以降はこの基板で起動しない。3.x は非互換 |
| ArduinoJson | 7.4.3 | sketch は v7 の `JsonDocument` API を使う。6.x ではコンパイルが通らない |
| MU Vision Sensor 3 | 1.2.2 | ライブラリインデックスに無い。<https://github.com/mu-opensource/MuVisionSensor3> から手動で入れる |

### 入手先

`arduino-cli` は実行ファイル 1 個である。`latest` は rc に転送されるので使わず、
GitHub のリリースページから固定版を取る。

<https://github.com/arduino/arduino-cli/releases/tag/v1.5.1>

ここで確認したのは `arduino-cli_1.5.1_Windows_64bit.zip` だが、同じタグに
`Linux_64bit`・`Linux_ARM64`・`Linux_ARMv6/v7`・`macOS_64bit`・`macOS_ARM64` の
tarball も並んでいる。

どこに展開してもよい。`PATH` に通すか、`flash.ps1 -ArduinoCli` にフルパスを渡す。
その実行ファイルから:

```powershell
arduino-cli config init
arduino-cli core update-index --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core install esp32:esp32@2.0.12 --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli lib install "ArduinoJson@7.4.3"
```

`arduino-cli core list` と `arduino-cli lib list` に、ちょうど上のバージョンが出れば
よい。Arduino IDE でも同じことができる。重要なのはバージョンであって、フロントエンド
ではない。

MU Vision Sensor のライブラリはインデックスに無い。
<https://github.com/mu-opensource/MuVisionSensor3> から取得して Arduino の
`libraries/` フォルダに置く。これは**カメラを無効にしていても必要**である。
`firmware/OpenCatEsp32/src/camera.h` が `MuVisionSensor.h` を機能ガードの外側で
include しており、その `camera.h` 自体が無条件に include されるからである。

### core への 1 箇所のパッチ

インストール済みの 2.0.12 パッケージの中の、`sdkconfig.h` の `qio_qspi` 版の末尾に
次を追記する（`qio_qspi` を選ぶのは、下の Flash Mode が QIO だからである）。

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

### シリアルポート

ロボットの BiBoard V1 の USB ポートと PC の USB ポートを USB ケーブルで直結すると、
ボードは USB シリアルポートとして見える。Windows なら `COM4` のような名前、Linux なら
`/dev/ttyUSB0` あたり（ドライバは CH343）。以下の例が `COM4` なのは、ここでの実機が
Windows につながっているからにすぎない。

実機と話すものはすべて —— `flash.ps1`、`robot/scripts/` の PowerShell スクリプト、
`robot/run_policy.py --serial`、`robot/walk.py --device` —— このポートが空いている必要が
ある。書き込む前に、ポートを掴んでいるブリッジやポリシーランナーを止めること。

WSL2 は Windows の COM ポートを直接は見られない。読み取り用途なら、Windows 側で
`robot/scripts/bittle_bridge.ps1`（COM↔TCP ブリッジ）を走らせて
`run_policy.py --host/--port` をそこへ向ければよい。ただし **40 Hz の閉ループは
Windows 直接（`--serial COM4`）が標準**である。理由と実測は
[05-tethered-inference.md](05-tethered-inference.md) にある。

---

## 次に進む先

実際に作業が進む順に。

- [02-training.md](02-training.md) — ポリシーを学習する
- [03-simulation-check.md](03-simulation-check.md) — 実機に触れる前に、動画で見て
  数値で測る
- [04-firmware.md](04-firmware.md) — ファームの変更内容と、ビルド・書き込み
- [05-tethered-inference.md](05-tethered-inference.md) — PC をループに入れたまま
  歩かせる
- [06-onboard-inference.md](06-onboard-inference.md) — ネットワークを基板に載せ、
  ケーブルを外す

背景。手順ではなく理由が要るときに:
[07-environment-design.md](07-environment-design.md) と
[08-physics-model.md](08-physics-model.md)。
