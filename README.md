# 手書き数字認識と模倣学習による自律配送ロボット

MuJoCo の倉庫で、荷物を載せた二輪台車が手書きの伝票を読み、8 か所の配送先から目的地を選んで走ります。**CNN が宛先を読み、模倣学習で訓練した MLP が前進速度と旋回速度を決めます。** 複数台が同じ通路を使うときは、別のルールで進路を予測し、待機や迂回を指示します。

[実行ノートブック](main.ipynb) · [セットアップ](#セットアップ) · [複数台の操作](#複数台の操作) · [操舵モデルの学習と評価](#操舵モデルの学習と評価) · [レポート原稿](docs/report_ja.html)

## 走行結果

単独配送は **5 回とも成功**。複数台の配送では、全車が到着した条件が協調なしで **1/3**、協調ありで **3/3** でした。

| 協調なし · 約 5 秒後に A 車と B 車が接触 | 協調あり · B 車が待機し、A 車が先に通過 |
|---|---|
| ![棚の手前で接触した 3 台走行の様子](docs/trio_independent.png) | ![同じ時刻に B 車が手前で待つ様子](docs/trio_coordinated.png) |

| 台数 | 棚のシード | CNN が読み取った宛先 | 協調なし | 協調あり |
|---|---:|---|---|---|
| 2 台 | 10 | 12、24 | 9.78 秒で接触 | 21.9 秒で全車到着 |
| 3 台 | 15 | 12、14、24 | 5.01 秒で接触 | 20.8 秒で全車到着 |
| 4 台 | 16 | 11、13、21、23 | 16.4 秒で全車到着 | 16.4 秒で全車到着 |

[全 6 走行の記録](docs/fleet_delivery.csv) の時間はシミュレーション内の経過時間です。台数ごとに棚の配置と伝票を固定し、同じモデルで比較しました。各台数につき 1 配置の結果で、未知の倉庫での成功率は分かりません。

## セットアップ

64 ビット版 Python 3.12、OpenGL 対応環境、日本語フォント（Windows はメイリオまたは游ゴシック、Linux は Noto Sans CJK JP）を使用します。初回は PyPI、PyTorch の CPU 版配布サイト、raw.githubusercontent.com への接続が必要です。実機ロボット、専用 GPU、API キーは不要です。

```bash
git clone https://github.com/backpropegate/mujoco-autonomous-delivery.git
cd mujoco-autonomous-delivery
```

以下からお使いの環境を選び、リポジトリ直下で実行してください。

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

JupyterLab で「Python (Physical AI 2)」を選び、カーネルを再起動して全セルを実行します。複数台の操作だけを試す場合は、別のターミナルで [操作画面を起動](#複数台の操作) できます。

以降の `python` は仮想環境の Python を指します。Windows では `.\.venv\Scripts\python.exe`、Linux では `.venv/bin/python` に読み替えてください。Linux で画面を使わずに描画する場合は、先に `export MUJOCO_GL=egl` を実行します。

## 動画の生成

- `demo.mp4` は提出用の全編（2 分 56.3 秒、1280×720、20 fps、走行は 2 倍速）です。1 分 39.1 秒から複数台の実験が始まります。
- `single_delivery.mp4` は単独配送と直線通路の比較、`fleet_delivery.mp4` は複数台の実験です。`fleet_delivery.csv` の開始時刻は後者に対応します。
- 両動画と CSV の生成後、`python -m src.submission` で全編とレポート用の `trio_*.png` を再生成できます。単独走行は全編をそのまま使い、複数台の各走行前の静止画だけを 1 秒ずつ短縮します。

<details>
<summary>コマンドから全セルを一括実行する</summary>

```bash
python -m jupyter nbconvert --to notebook --execute main.ipynb --output-dir outputs --output main_executed.ipynb --ExecutePreprocessor.kernel_name=physical_ai_2 --ExecutePreprocessor.timeout=600
```

再実行すると `outputs/` 内の同名ファイルを更新します。

</details>

## 複数台の操作

```bash
python -m src.fleet_lab
```

同じパソコンのブラウザで [操作画面](http://127.0.0.1:8765/) を 1 タブだけ開きます。ポートが使用中なら `--port 8866` を付けて起動し、[こちら](http://127.0.0.1:8866/) を開きます。終了は `Ctrl+C` です。

1. **台数を選ぶ**　2〜4 台から選びます。緑の区画が配送先で、軌跡の色とアルファベットで車両を区別できます。
2. **伝票を変える**　入力欄には MNIST の画像番号（0〜9999）を入れます。例えば 2 台の設定で A 車に `38` と `5` を入力し、**読取** を押すと、CNN が 21 番と読み取って経路を再計算します。未登録・重複の宛先は受け付けません。
3. **比較する**　**SEED** を変更して **初期化** すると棚の配置が変わります。**協調なし** と **協調あり** を切り替えると、同じ配置と伝票で比較できます。台数を変えると初期設定に戻ります。
4. **動きを追う**　**再生** と **一時停止** で全体を操作し、**0.1 秒進む** で協調判定を 1 回ずつ確認します。**待機** と **再開** は車両ごとに操作できます。

`python -m src.fleet_lab --export` で 6 走行を記録します。`outputs/fleet_replay.html` を開くと、サーバーを停止した後も各走行を選んで再生できます。

### 全車到着と配送成功の違い

走行中は CNN の予測だけで宛先を決めます。終了後に `Delivery.evaluation()` が各車の最後に受理した伝票を MNIST の正解ラベルと照合します。[配送実験](docs/fleet_delivery.csv) と [棚配置の比較](docs/delivery_sweep.csv) の CSV では次の列を確認できます。

| 列 | 意味 |
|---|---|
| `result` | 予測した区画への全車到着（`Complete`）、接触（`Contact`）、時間切れ（`Timeout`） |
| `delivery_result` | 全車到着かつ全車正解なら `Correct`、全車到着でも誤読があれば `Misdelivery`、接触・時間切れなら `Incomplete` |
| `predictions` / `reference_bays` | A 車から順に、CNN が予測した区画と正解の区画 |
| `misread_carts` | 誤読した車両の記号。全車正解なら空欄 |

例えば [課題 #2](https://github.com/backpropegate/mujoco-autonomous-delivery/issues/2) の伝票では、A 車は 14 番を 12 番と読み、B 車は 24 番を正しく読みます。両車は 21.9 秒で予測先に到着しますが、A 車の誤配送があるため配送成功には数えません。

```python
from src import steering
from src.delivery import Delivery

fleet = Delivery(steering.load(), pairs=((2, 247), (35, 4)))
while fleet.result == "Running":
    fleet.advance()
print(fleet.evaluation())
```

### 協調の仕組み

MLP が受け取るのは次の目標点までの距離と相対方位だけです。走行中に重みは更新しません。[協調制御](src/fleet.py) は毎秒 10 回、シミュレーター上の位置と進行予定から、車両同士が最も近づく時刻と距離を予測します。倉庫では次の目標点まで、最長 3 秒先を見ます。

接近が予想される場合は、一方を待機させるか、すれ違い用の経由点を追加するか、停止車両を避ける経路を再計算します。車輪を含めて 2 ミリ秒ごとに接触を確認し、接触時、45 秒経過時、または全車が各目的地の中心から 15 cm 以内で停止した時点で終了します。狭い通路では接触や互いに待ち続ける状態が起こり得ます。

### 棚配置を変えた協調走行の検証

対向する 2 台が棚のためにすれ違えず、互いに 1 秒間待機すると、片方だけが安全に進めるかを 0.1 秒ごとに判定します。どちらも予測上の車間距離 82 cm を確保できなければ待機を続けます。2 台・シード 2 では、従来は 45 秒間停止していましたが、変更後は 25.3 秒で全車が到着しました。

`python -m src.delivery_sweep` で台数ごとに出発点と伝票を固定し、棚のシードを 0〜9 に変えて比較します。[全 60 走行の記録](docs/delivery_sweep.csv) を再現すると `outputs/delivery_sweep.csv` に保存されます。

| 台数 | 協調 | 全車到着 | 時間切れ | 接触 |
|---|---|---:|---:|---:|
| 2 | なし | 6 | 0 | 4 |
| 2 | あり | 7 | 3 | 0 |
| 3 | なし | 5 | 0 | 5 |
| 3 | あり | 6 | 4 | 0 |
| 4 | なし | 3 | 0 | 7 |
| 4 | あり | 1 | 9 | 0 |

協調時の接触は 0 件でしたが、30 回中 16 回は時間切れでした。特に 4 台では、接触を避けながら全車を制限時間内に到着させることが課題です。

## 伝票から走行まで

1. [src/digits.py](src/digits.py) がモデルとテストデータ（計約 1.7 MB）を SHA-256 で確認し、.cache に保存します。伝票は MNIST の 28×28 画像 2 枚を横に並べた 28×56 画像です。固定幅の左右の枠を CNN で別々に認識し、十の位 × 10 ＋ 一の位で **11〜14、21〜24** の 8 区画から選びます。未登録の番号なら出発しません。自由なレイアウトの伝票の文字検出には対応していません。
2. [src/robot.py](src/robot.py) は [台車と床のモデル](src/robot.xml) に配送区画と 4〜7 台の棚を追加します。棚の位置と寸法は乱数で決め、重なる配置や横断できない配置は再抽選します。
3. 車体の大きさと旋回時のずれを考慮し、各棚を平面上で四方に 48 cm 拡張します。出発点、拡張した棚の角、予測された区画の中心のうち、直線で結べる点をつなぎ、ダイクストラ法でグラフ上の最短経路を求めます。経路の各直線区間が **4 m 以下** になるように等分します。元の角と配送先を残すので経路の形は変わりません。棚は静止しており、未知の障害物の検出は行いません。
4. [src/steering.py](src/steering.py) の MLP が、次の目標点までの距離と方位誤差の sin・cos を入力として、10 ms ごとに前進速度と旋回速度を推論します。速度を範囲内（0〜0.35 m/s、±1.55 rad/s）に制限し、左右の車輪速度に換算します。経由点の切り替えと到着時の停止はルールで行います。MLP の走行中に従来制御へ切り替える機能はありません。
5. [src/video.py](src/video.py) はシミュレーションの 0.1 秒ごとの姿勢を 20 fps で描画します。全走行に「2倍速再生」と表示し、時計はシミュレーション時間を示します。配送中の右の棒は速度指令を表し、旋回の正方向は左です。単独走行の最後に同じ MLP で 15 m の通路を走る様子を上下で比較します。上はゴールを直接指定し、下は 3.75 m 間隔で目標を設定します。接触した時点でその映像を止めます。

## 単独配送の実験条件

`main.ipynb` の `RANDOMIZE = False` で次の 5 回を再現します。`True` に変更して全セルを実行すると、棚の配置を毎回抽選します。気に入った配置は出力したシードを `cases` に記録して固定できます。伝票を変える場合は、0 始まりのテスト画像番号を左右別々に指定します。

| 回 | 画像番号（左・右） | 初期 x (m) | シード | 棚の数 | 配送先 |
|---|---|---:|---:|---:|---:|
| 1 | 2, 1 | 1.0 | 10 | 4 | 12 |
| 2 | 35, 4 | −0.6 | 17 | 7 | 24 |
| 3 | 38, 5 | 1.6 | 15 | 5 | 21 |
| 4 | 14, 6 | −1.7 | 16 | 6 | 14 |
| 5 | 43, 18 | −1.0 | 35 | 6 | 23 |

正解ラベルは走行後の照合にだけ使います。予測が正しく、棚に接触せず 45 秒以内に区画中心から 15 cm 以内で停止すれば成功です。5 例の結果から一般の認識精度は推定できません。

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

## 交差・対向・移動障害物の追加試験

伝票の認識を切り離し、専用の地図で目的地を座標指定します。`python -m src.fleet_lab --traffic` で模式図を開くためのサーバーを起動します。

- **Run** で開始します。車両を選んで床をクリックすると目的地を変更できます。目的地同士は 82 cm 以上離します。実線は軌跡、破線は予定経路、円は目的地です。
- **Hold / Release** で 1 台を停止・再開し、**Pause** で全体を止めます。交差の試験では開始約 6 秒後に A 車を止めると、B 車が迂回する様子を観察できます。
- **Independent / Coordinated** で同じ初期状態から協調の有無を比較します。縞模様の移動障害物は固定経路を走り、道を譲りません。移動障害物の進路は最大 4.5 秒先まで予測します。

| 基本条件 | 台数 | 協調なし（初回接触） | 協調あり（全車到着） |
|---|---:|---:|---:|
| 交差（Crossing） | 2 | 5.03 秒 | 16.5 秒 |
| 対向（Head-on） | 2 | 6.78 秒 | 16.2 秒 |
| 移動障害物（Shuttle） | 2 | 3.59 秒 | 17.6 秒 |
| 交差点（Junction） | 4 | 4.78 秒 | 18.3 秒 |

```bash
python -m src.fleet_lab --traffic --export --variants 10
```

各基本条件に 10 通りの変化を加えます（シード 1000〜1009）。出発点と目的地の各座標を最大 8 cm ずらし、移動障害物の速度を 0.38〜0.65 m/s の範囲で変えます。`--variants 10` を省くと基本条件だけを実行します。

[全 88 走行の記録](docs/fleet.csv) では、協調なしの 44 走行すべてで接触し、協調ありの 44 走行すべてで全車が到着しました。**車両が接近するように設計し、協調ルールの調整にも使った条件です。** 上の伝票を使った配送実験とは別に集計しています。

結果は `outputs/fleet.csv`、基本条件の再生画面は `outputs/traffic_replay.html` に保存します。最小中心間距離は 0.1 秒ごとと終了時の測定値から求め、待機時間は全車の合計で示します。

## レポートの再出力（任意）

[日本語レポート原稿](docs/report_ja.html) はクラウド実測値を記載しています。ノートブックの第 6 節まで実行すると、単独走行と 3 台の比較画像が揃います。追加の交差試験は [全 88 走行の記録](docs/fleet.csv) に基づきます。実験条件を変えた場合は表と本文も更新してください。PDF は Linux で Noto Sans CJK JP と WeasyPrint 70.0 を使用して作成しました（動画生成には不要）。

```bash
.venv/bin/python -m pip install weasyprint==70.0
.venv/bin/python -m weasyprint docs/report_ja.html outputs/report.pdf
```

提出時は指定のアカウント名に合わせてファイル名を変更します。

## ライセンス

本プロジェクト独自のコード、ノートブック、資料、操舵モデルの重み（`models/steering.pt`）には [MIT ライセンス](LICENSE) を適用します。MNIST データ、外部の数字認識モデル、依存ライブラリには各配布元の利用条件が適用されます。

## 出典

- [ONNX Model Zoo MNIST-8](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist)（モデル説明に MIT と明記）。[Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/test/testdata/mnist.onnx) の同一ハッシュのファイルを使用。
- MNIST handwritten digits, Y. LeCun, C. Cortes, C. J. C. Burges（[テストデータのミラー](https://github.com/fgnt/mnist)）。動画・資料にはテスト画像を拡大表示。MNIST データ、外部の CNN 重み、ライブラリ本体は同梱しません。
- PyTorch（BSD 系）、MuJoCo（Apache-2.0）、ONNX Runtime（MIT）、NumPy（BSD 等）、Pillow（MIT-CMU）、Jupyter（BSD）、imageio-ffmpeg（BSD-2-Clause、動画は FFmpeg / libx264 で符号化）。各配布元のライセンスが適用されます。

[提出前チェック](docs/submission_checklist.md)
