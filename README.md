# 手書き数字認識 AI を用いた自律配送ロボット

[main.ipynb](main.ipynb) を上から実行すると、荷物を載せた二輪台車が、手書きの 2 桁の番号に対応する配送区画へ走ります。実機や GPU、API キーは不要です。荷物を載せたまま停止するところまでを配送とします。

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

Linux では上のコマンド先頭の Python を `MUJOCO_GL=egl .venv/bin/python` に置き換えます。出力先は `outputs/demo.mp4`（1280×720、20 fps、走行は 2 倍速と明記）、`outputs/run*.png` です。再実行で同名ファイルを更新します。実行済みノートブックを outputs 内で開く場合は動画ファイルを直接再生してください。

## 伝票から走行まで

1. [src/digits.py](src/digits.py) がモデルとテストデータ（計約 1.7 MB）を SHA-256 で確認し、.cache に保存します。伝票は MNIST の 28×28 画像 2 枚を横に並べた 28×56 画像です。固定幅の左右の枠を CNN で別々に認識し、十の位 × 10 ＋ 一の位で **11〜14、21〜24** の 8 区画から選びます。未登録の番号なら出発しません。自由なレイアウトの伝票の文字検出には対応していません。
2. [src/robot.py](src/robot.py) は [台車と床のモデル](src/robot.xml) に配送区画と 4〜7 台の棚を追加します。棚の位置と寸法は乱数で決め、重なる配置や横断できない配置は再抽選します。
3. 車体の大きさと旋回時のずれを考慮し、各棚を平面上で四方に 48 cm 拡張します。出発点、拡張した棚の角、予測された区画の中心のうち、直線で結べる点をつなぎ、ダイクストラ法でグラフ上の最短経路を求めます。走行中は既知の位置と姿勢から左右の車輪速度を 10 ms ごとに更新します。棚は静止しており、未知の障害物の検出は行いません。
4. [src/video.py](src/video.py) はシミュレーションの 0.1 秒ごとの姿勢を 20 fps で描画します。全走行に「2倍速再生」と表示し、時計はシミュレーション時間を示します。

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
