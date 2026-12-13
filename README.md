# 手書き数字認識と模倣学習による自律配送ロボット

[main.ipynb](main.ipynb) を上から実行すると、荷物を載せた二輪台車が、手書きの 2 桁の番号に対応する配送区画へ走ります。CNN が宛先を読み、模倣学習で訓練した小さなニューラルネットワーク（MLP）が走行中の操舵を担当します。実機や GPU、API キーは不要です。荷物を載せたまま停止するところまでを配送とします。

単独配送 5 回と直線通路の比較に続き、同じ CNN と MLP で 2・3・4 台の同時配送を試します。協調なしでは 3 条件中 1 条件、協調ありでは 3 条件すべてで全車が到着しました。[実験結果](docs/fleet_delivery.csv) と [日本語レポート](docs/report_ja.html) を参照してください。

Run [main.ipynb](main.ipynb) to render the full 2:56.3 submission. The first 1:39.1 covers single-cart deliveries and steering. Six fleet runs follow, comparing the same orders with and without coordination. For interactive control, run `python -m src.fleet_lab` after setup.

## セットアップ

64 ビット版 Python 3.12、OpenGL 対応環境、日本語フォント（Windows はメイリオまたは游ゴシック、Linux は Noto Sans CJK JP）を使用します。初回は PyPI、PyTorch の CPU 版配布サイト、raw.githubusercontent.com への接続が必要です。リポジトリ直下で実行してください。

**Windows / PowerShell** （手順案、実機未検証）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name physical_ai_2 --display-name "Python (Physical AI 2)"
.\.venv\Scripts\python.exe -m jupyter lab main.ipynb
```

**Linux / Bash** （クラウドで Python 3.12、Mesa EGL を使用）

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --sys-prefix --name physical_ai_2 --display-name "Python (Physical AI 2)"
MUJOCO_GL=egl .venv/bin/python -m jupyter lab main.ipynb
```

「Python (Physical AI 2)」でカーネルを再起動し、全セルを実行します。カーネルは仮想環境内に登録します。コマンドからの一括検証は次の通りです。

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute main.ipynb --output-dir outputs --output main_executed.ipynb --ExecutePreprocessor.kernel_name=physical_ai_2 --ExecutePreprocessor.timeout=600
```

Linux では上のコマンド先頭の Python を `MUJOCO_GL=egl .venv/bin/python` に置き換えます。再実行すると `outputs/` 内の同名ファイルを更新します。

- `demo.mp4` は提出用の全編（2 分 56.3 秒、1280×720、20 fps、走行は 2 倍速）です。1 分 39.1 秒から複数台の実験が始まります。
- `single_delivery.mp4` は単独配送と直線通路の比較、`fleet_delivery.mp4` は複数台の実験です。`fleet_delivery.csv` の開始時刻は後者に対応します。
- 両動画と CSV の生成後、`python -m src.submission` で全編とレポート用の `trio_*.png` を再生成できます。単独走行は全編をそのまま使い、複数台の各走行前の静止画だけを 1 秒ずつ短縮します。

## 伝票から走行まで

1. [src/digits.py](src/digits.py) がモデルとテストデータ（計約 1.7 MB）を SHA-256 で確認し、.cache に保存します。伝票は MNIST の 28×28 画像 2 枚を横に並べた 28×56 画像です。固定幅の左右の枠を CNN で別々に認識し、十の位 × 10 ＋ 一の位で **11〜14、21〜24** の 8 区画から選びます。未登録の番号なら出発しません。自由なレイアウトの伝票の文字検出には対応していません。
2. [src/robot.py](src/robot.py) は [台車と床のモデル](src/robot.xml) に配送区画と 4〜7 台の棚を追加します。棚の位置と寸法は乱数で決め、重なる配置や横断できない配置は再抽選します。
3. 車体の大きさと旋回時のずれを考慮し、各棚を平面上で四方に 48 cm 拡張します。出発点、拡張した棚の角、予測された区画の中心のうち、直線で結べる点をつなぎ、ダイクストラ法でグラフ上の最短経路を求めます。経路の各直線区間が **4 m 以下** になるように等分します。元の角と配送先を残すので経路の形は変わりません。棚は静止しており、未知の障害物の検出は行いません。
4. [src/steering.py](src/steering.py) の MLP が、次の目標点までの距離と方位誤差の sin・cos を入力として、10 ms ごとに前進速度と旋回速度を推論します。速度を範囲内（0〜0.35 m/s、±1.55 rad/s）に制限し、左右の車輪速度に換算します。経由点の切り替えと到着時の停止はルールで行います。MLP の走行中に従来制御へ切り替える機能はありません。
5. [src/video.py](src/video.py) はシミュレーションの 0.1 秒ごとの姿勢を 20 fps で描画します。全走行に「2倍速再生」と表示し、時計はシミュレーション時間を示します。配送中の右の棒は速度指令を表し、旋回の正方向は左です。単独走行の最後に同じ MLP で 15 m の通路を走る様子を上下で比較します。上はゴールを直接指定し、下は 3.75 m 間隔で目標を設定します。接触した時点でその映像を止めます。

## 操舵モデルの学習と評価

標準設定の `RETRAIN = False` では、同梱した [学習済みの操舵モデル](models/steering.pt) を使用します。ノートブックの `RETRAIN = True` で教師データの収集から学習まで再現できます。収集時は学習当時の経路（追加分割なし）を使います。従来の制御器は目標との角度差に比例して旋回し、大きくずれたときに前進を止める方式です。16 回の走行（棚のシード 10000〜10015）から得た 34,492 例に、距離と角度を乱数で変えて従来制御器に問い合わせた 8,192 例を加えました。訓練データ数はクラウド実測値です。

MLP は 3 → 32 → 32 → 2（ReLU、1,250 パラメータ）。PyTorch の CPU 版で、速度上限で正規化した教師出力の平均二乗誤差を Adam で最小化します（学習率 0.003、バッチ 512、60 エポック、シード 42）。再学習した重みは `outputs/steering.pt` に保存し、`steering.load(steering.TRAINED)` で読み込めます。同梱の重みは上書きしません。

### 評価の再現

依存関係をインストール後、リポジトリ直下で [src/evaluate.py](src/evaluate.py) を実行します。ノートブックの事前実行や MNIST のダウンロードは不要です。

```powershell
.\.venv\Scripts\python.exe -m src.evaluate
```

Linux は `.venv/bin/python -m src.evaluate`。目的地を直接指定し、[各条件](src/scenarios.py) の地図・初期姿勢・目的地・停止判定を固定します。従来制御と同梱の MLP をそれぞれ、元の経路（direct）と各直線を 4 m 以下に等分した経路（split）で走らせます。各方式が自分の指令による位置変化を次の入力に反映します。

| 条件 | 従来制御 direct | 従来制御 split | MLP direct | MLP split（標準） |
|---|---:|---:|---:|---:|
| 倉庫（シード 20000〜20039） | 40/40 | 40/40 | 40/40 | 40/40 |
| 7 種類のコース（各 12 条件） | 84/84 | 84/84 | 84/84 | 84/84 |
| 直線通路（12.5〜15 m） | 6/6 | 6/6 | 4/6 | 6/6 |

表は到着数。7 種類は逆方向、横断、狭いゲート、密集した柱、スラローム、コの字、長い直線です。別の通行不可 4 条件では、すべて経路探索の段階で発進を見送りました。直線の追加試験は 12.5 m の条件を再利用し、13〜15 m を 0.5 m 刻みで加えました。幅は 1.04 m です。

MLP がゴールを直接目指すと 14.5 m と 15 m で棚に接触しました。同じ重みで目標を近くに置くと、6 条件すべてで到着しました。倉庫 40 条件での MLP の平均走行時間は分割前 19.760 秒、分割後 19.775 秒です。採用理由は長い通路での接触回避です。これらの固定条件から未知の環境での成功率は推定できません。

- [実測値と重みの SHA-256](docs/evaluation.json) を掲載しています。実行時の集計は `outputs/evaluation.json` に保存します。平均は成功した走行のみを対象にします。
- `outputs/comparison.csv` は倉庫、`generalization.csv` は 7 コースと通行不可、`aisle_probe.csv` は直線の追加試験です。走行時間はシミュレーション秒、停止誤差と軌跡の最大ずれは cm です。軌跡は 0.1 秒ごと、棚との接触は物理計算の 0.002 秒ごとに確認します。
- `outputs/routes.json` に棚、元の経路、分割後の目標と各方式の軌跡をシードごとに記録します。標準方式で到着に失敗した場合や通行不可の判定を誤った場合は異常終了します。

短時間で動作を確認する場合は `python -m unittest discover -s tests -v` で、経路の角の保持、通行不可時の停止、15 m 通路での到着を検証できます。

## 再現と変更

`main.ipynb` の `RANDOMIZE = False` で次の 5 回を再現します。`True` に変更して全セルを実行すると、棚の配置を毎回抽選します。気に入った配置は出力したシードを `cases` に記録して固定できます。伝票を変える場合は、0 始まりのテスト画像番号を左右別々に指定します。

| 回 | 画像番号（左・右） | 初期 x (m) | シード | 棚の数 | 配送先 |
|---|---|---:|---:|---:|---:|
| 1 | 2, 1 | 1.0 | 10 | 4 | 12 |
| 2 | 35, 4 | −0.6 | 17 | 7 | 24 |
| 3 | 38, 5 | 1.6 | 15 | 5 | 21 |
| 4 | 14, 6 | −1.7 | 16 | 6 | 14 |
| 5 | 43, 18 | −1.0 | 35 | 6 | 23 |

正解ラベルは走行後の照合にだけ使います。予測が正しく、棚に接触せず 45 秒以内に区画中心から 15 cm 以内で停止すれば成功です。5 例の結果から一般の認識精度は推定できません。

## Fleet lab · 複数台の配送ロボット

The interactive experiment runs **2–4 carts in the original MuJoCo warehouse**. Each cart receives its own two-digit handwritten label. The same ONNX CNN as the notebook reads both digits, selects one of eight numbered bays and supplies the goal for Dijkstra and MLP steering. The other carts are moving obstacles.

### Run the experiment

Use the Python 3.12 virtual environment described above. First use downloads the same checksum-verified MNIST test data and CNN as the notebook. Cached files are reused. Use the Japanese fonts and OpenGL setup above. Run these commands from the repository root.

```powershell
# Windows
.\.venv\Scripts\python.exe -m src.fleet_lab
```

```bash
# Linux
.venv/bin/python -m src.fleet_lab
```

Open **http://127.0.0.1:8765/** in one tab on the same machine. If you still have the earlier server running, start this version with `--port 8866` and use **http://127.0.0.1:8866/**. The local server runs one simulation and advances it only when the browser requests a step. Stop the server with Ctrl+C.

- Select 2, 3 or 4 carts. **再生** runs the simulation. **一時停止** pauses it. **0.1 秒進む** advances one coordination interval. **待機 / 再開** controls an individual cart.
- The two fields per cart are **MNIST image indices** (0–9999). Try changing A to 38 and 5 in the two-cart preset and press **読取**. The CNN predicts bay 21 and the planner recalculates the route. Invalid or duplicate destinations leave the last accepted order intact. Changing the fleet size restores the preset.
- Edit **SEED** and press **初期化** to rebuild the warehouse. Switch **協調なし / 協調あり** to repeat the same orders and shelf layout without or with coordination. The simulator uses ground-truth poses for coordination. It limits the straight-line forecast to the next waypoint in this warehouse.
- The original camera, floor, parcel carts, shelf generator and docks come from the single-cart implementation. Green bays are the CNN predictions. The letters and colored trails identify the carts.

### Replay the delivery comparison

Run `python -m src.fleet_lab --export` with the virtual environment active. Open **outputs/fleet_replay.html** offline to switch between the six recordings or play **outputs/fleet_delivery.mp4**. The video is 1280×720 at 20 fps, with driving shown at 2×. [Measured results](docs/fleet_delivery.csv) are regenerated in `outputs/fleet_delivery.csv`. Times below are simulated seconds.

| Carts | Shelf seed | CNN predictions | Independent | Coordinated |
|---|---:|---|---|---|
| 2 | 10 | 12, 24 | Contact at 9.78 s | All arrived in 21.9 s |
| 3 | 15 | 12, 14, 24 | Contact at 5.01 s | All arrived in 20.8 s |
| 4 | 16 | 11, 13, 21, 23 | All arrived in 16.4 s | All arrived in 16.4 s |

These are selected demonstrations. Other layouts can cause deadlock or contact, particularly when carts need to pass in narrow aisles. A run ends on contact or after 45 simulated seconds. The CNN recognizes digits only. The same frozen MLP steers each cart, with a separate rule-based coordinator that can yield or change waypoints.

### Optional traffic tests without labels

Use `python -m src.fleet_lab --traffic` for the earlier schematic interface. These stress tests use direct coordinates and a separate fixed layout. Their results are independent of the CNN delivery comparison.

- Choose **Crossing**, **Head-on**, **Shuttle** (two robots) or **Junction** (three or four). Press **Run**. The striped shuttle follows a fixed track and never yields.
- Select a robot on the map or by name, then click open floor to change its destination. Racks have a clearance margin. Keep destinations at least 82 cm apart.
- **Hold / Release** stops or resumes one cart. **Pause** freezes the world. Try holding A near the middle of Crossing at 6 seconds and watch B route around it.
- Switch between **Independent** and **Coordinated** to restart from identical initial conditions. Solid lines show sampled positions, dashed lines show the current plan, and rings mark goals. The map is a schematic of the physics simulation.

### What changes when coordination is enabled?

Both modes use the same [MLP weights](models/steering.pt), Dijkstra planner and maximum 4 m waypoint spacing. The MLP only receives distance and relative bearing to a waypoint. It commands speed and turning at 100 Hz. It cannot see traffic or learn online.

The [coordinator](src/fleet.py) reads simulated poses at 10 Hz. It estimates closest approach from intended directions and nominal speeds over 3 seconds for carts and 4.5 seconds for the shuttle. It can pause a cart, insert right-side passing points or replan around a parked cart. Crossing conflicts use cart order when either cart can yield. Contact checks include wheels and run every 2 ms. A run ends at first contact, after 45 simulated seconds, or when all carts have stopped within 15 cm of their goals.

### Reproduce the traffic tests

With the virtual environment active, run:

```bash
python -m src.fleet_lab --traffic --export --variants 10
python -m unittest discover -s tests -v
```

The traffic export writes a standalone **outputs/traffic_replay.html** with the four preset comparisons and **outputs/fleet.csv** with every trial. The offline replay supports scrubbing and switching modes. Live dispatch requires the Python server. Without `--variants`, only the four presets run.

| Preset | Carts | Independent, first contact | Coordinated, all arrived |
|---|---:|---:|---:|
| Crossing | 2 | 5.03 s | 16.5 s |
| Head-on | 2 | 6.78 s | 16.2 s |
| Shuttle | 2 | 3.59 s | 17.6 s |
| Junction | 4 | 4.78 s | 18.3 s |

[Recorded trials](docs/fleet.csv) include 10 variations per preset (seeds 1000–1009). Each start and goal coordinate changes by up to 8 cm, with shuttle speed sampled from 0.38–0.65 m/s instead of the default 0.5 m/s. Both modes use the same perturbations. All 44 coordinated runs completed and all 44 independent runs made contact. Minimum center distance is sampled every 0.1 s and at termination. Yield time sums the waiting intervals across robots.

These deliberately conflicting cases were used to tune the rules. They do not establish a general success rate. The controller assumes known positions and simple motion. Arbitrary redirects or holds can still cause collisions or deadlock, particularly in the shuttle lane.

## ライセンス

本プロジェクト独自のコード、ノートブック、資料、操舵モデルの重み（`models/steering.pt`）には [MIT ライセンス](LICENSE) を適用します。MNIST データ、外部の数字認識モデル、依存ライブラリには各配布元の利用条件が適用されます。

## 出典

- [ONNX Model Zoo MNIST-8](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist)（モデル説明に MIT と明記）。[Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/test/testdata/mnist.onnx) の同一ハッシュのファイルを使用。
- MNIST handwritten digits, Y. LeCun, C. Cortes, C. J. C. Burges（[テストデータのミラー](https://github.com/fgnt/mnist)）。動画・資料にはテスト画像を拡大表示。MNIST データ、外部の CNN 重み、ライブラリ本体は同梱しません。
- PyTorch（BSD 系）、MuJoCo（Apache-2.0）、ONNX Runtime（MIT）、NumPy（BSD 等）、Pillow（MIT-CMU）、Jupyter（BSD）、imageio-ffmpeg（BSD-2-Clause、動画は FFmpeg / libx264 で符号化）。各配布元のライセンスが適用されます。

[提出前チェック](docs/submission_checklist.md)

## レポートの再出力（任意）

[日本語レポート原稿](docs/report_ja.html) はクラウド実測値を記載しています。ノートブックの第 6 節まで実行すると、単独走行と 3 台の比較画像が揃います。追加の交差試験は [全 88 走行の記録](docs/fleet.csv) に基づきます。実験条件を変えた場合は表と本文も更新してください。PDF は Linux で Noto Sans CJK JP と WeasyPrint 70.0 を使用して作成しました（動画生成には不要）。

```bash
.venv/bin/python -m pip install weasyprint==70.0
.venv/bin/python -m weasyprint docs/report_ja.html outputs/report.pdf
```

提出時は指定のアカウント名に合わせてファイル名を変更します。
