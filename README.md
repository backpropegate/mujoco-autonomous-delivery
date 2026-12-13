# 手書き数字認識 AI を用いた自律配送ロボット

[main.ipynb](main.ipynb) を上から実行すると、荷物を載せた二輪台車が、手書きの数字に対応する配送区画へ走ります。実機や GPU、API キーは不要です。荷物を載せたまま停止するところまでを配送とします。

## セットアップ

64 ビット版 Python 3.12、OpenGL 対応環境、日本語フォント（Windows はメイリオまたは游ゴシック、Linux は Noto Sans CJK JP）を使用します。初回は PyPI と raw.githubusercontent.com への接続が必要です。リポジトリ直下で実行してください。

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

Linux では上のコマンド先頭の Python を `MUJOCO_GL=egl .venv/bin/python` に置き換えます。出力先は `outputs/demo.mp4`（1280×720、20 fps、等速）、`outputs/run*.png` です。再実行で同名ファイルを更新します。実行済みノートブックを outputs 内で開く場合は動画ファイルを直接再生してください。

## 仕組みと検証

- [src/digits.py](src/digits.py) がモデルとテストデータ（計約 1.7 MB）を SHA-256 確認後に .cache に保存します。CNN の入力は白い数字・黒背景の 28×28 画像です。10 クラスの最大スコアを配送番号とし、1〜3 以外は走行を中止します。
- [src/robot.xml](src/robot.xml) で台車、車輪、配送区画を定義しました。[src/robot.py](src/robot.py) は指定した配置で棚を作り、既知の経由点と予測番号に対応する配送先を結びます。シミュレータの位置・姿勢を使って左右の車輪速度を更新します。未知の障害物を検出する機能はありません。
- 入力は MNIST テスト集合の各番号の最初の例（0 始まりで 2、1、18）。初期 x 座標は順に −0.25、+1.45、+0.35 m です。正解ラベルは走行後の照合専用です。予測が正しく、棚と接触せず 35 秒以内に中心から 15 cm 以内で停止すれば成功です。
- [src/video.py](src/video.py) は 50 ms ごとに記録した姿勢を MuJoCo で描画し、入力・予測・走行軌跡を重ねます。3 例の結果から一般の認識精度は推定できません。

## 3 種類の倉庫

| 配置 | 経路 | 動画での配送先 |
|---|---|---|
| `island` | 中央の棚の左右どちらかを通る | 1 番 |
| `aisle` | 右側から幅 1.16 m の中央通路に入る | 2 番 |
| `slalom` | 交互に並んだ棚の間で左から右へ切り返す | 3 番 |

`main.ipynb` の `cases` で、各行の初期 x 座標と配置をセットにしたまま、画像番号だけを入れ替えると別の組み合わせを試せます。どの配置でも 3 区画すべてに配送できます。棚の位置と経由点は既知で、走行中に障害物は移動しません。

## 出典

- [ONNX Model Zoo MNIST-8](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist)（モデル説明に MIT と明記）。[Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/test/testdata/mnist.onnx) の同一ハッシュのファイルを使用。
- MNIST handwritten digits, Y. LeCun, C. Cortes, C. J. C. Burges（[テストデータのミラー](https://github.com/fgnt/mnist)）。動画・資料にはテスト画像を拡大表示。データセット・重み・ライブラリ本体はソースに同梱しません。
- MuJoCo（Apache-2.0）、ONNX Runtime（MIT）、NumPy（BSD 等）、Pillow（MIT-CMU）、Jupyter（BSD）、imageio-ffmpeg（BSD-2-Clause、動画は FFmpeg / libx264 で符号化）。各配布元のライセンスが適用されます。

[提出前チェック](docs/submission_checklist.md)

## レポートの再出力（任意）

[日本語レポート原稿](docs/report_ja.html) はクラウド実測値を記載しています。ノートブック実行後に開くと outputs の画像が表示されます。実験条件を変えた場合は表と本文も更新してください。PDF は Linux で Noto Sans CJK JP と WeasyPrint 70.0 を使用して作成しました（動画生成には不要）。

```bash
.venv/bin/python -m pip install weasyprint==70.0
.venv/bin/python -m weasyprint docs/report_ja.html outputs/report.pdf
```

提出時は指定のアカウント名に合わせてファイル名を変更します。
