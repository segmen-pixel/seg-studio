# 自分のプログラムでモデルを動かす

学習したモデルを自分のプログラムで動かすときは、**ランタイム用パッケージ**として書き出します。中身は、動かすエンジン向けのネットワークと**推論レシピ**です。推論レシピは、結果タブがネットワークの前後で行っている処理の数値（切り出しの格子、重ね合わせ、しきい値、サイズフィルタなど）をすべて書いた JSON ファイルで、どのエンジンでも同じです。

| パッケージ | ネットワーク | 動く場所 | このリポジトリのランタイム |
|---|---|---|---|
| **ONNX Runtime** | `model.onnx` | CPU、NVIDIA の GPU（CUDA）、DirectML | Python、C# |
| **OpenVINO** | `model.xml` + `model.bin`。重みは FP32、FP16、INT8 | Intel の CPU・GPU・NPU | Python、C# |
| **CoreML (Runtime)** | `model.mlmodel`。1 回の推論で切り出し 1 枚。重みは FP32、FP16 | iPhone、iPad、Mac | Swift、Python（macOS） |

個数カウントの Run（インスタンスセグメンテーション）も、INT8 を除く同じ 3 つのパッケージを書き出せます。レシピとランタイムは [個数カウントのモデル](#個数カウントのモデル) にあります。

レシピのとおりに処理するプログラムは、同じ画像・同じ設定で、結果タブに表示されるのと同じマスクを出します。SDK に入っている Python 版（`seg_sdk.runtime`）、`packages/seg-runtime-dotnet` の C# 版、`packages/seg-runtime-swift` の Swift 版は、レシピのとおりに動きます。ほかの言語で作るときは、[推論の手順](#推論の手順)を 1 つずつたどってください。

## パッケージを書き出す

**結果タブから**：**学習モデルを出力** で **ONNX Runtime**、**OpenVINO**、**CoreML (Runtime)** のどれかを選びます。OpenVINO と Core ML では、重みの精度も選びます。結果タブで設定している確信度のしきい値とサイズフィルタが、レシピに入ります（「Runtime」のつかない **CoreML** は、Run の入力全体の大きさのモデルで、画像の切り出しをアプリ側でする場合のものです。レシピはつきません）。

**API から**：

```bash
curl -X POST -o model.zip \
  "http://127.0.0.1:8002/api/v1/projects/<project_id>/train/runs/<run_id>/export/runtime?threshold=0.84&min_area=320&format=openvino&precision=fp16"
```

| パラメータ | 意味 | 省略したとき |
|---|---|---|
| `threshold` | 確信度のしきい値（0〜1） | 学習のときに決めた、その Run のしきい値 |
| `min_area` | サイズフィルタ：残す最小の面積（画素） | 学習のときに決めた、その Run の値 |
| `max_area` | サイズフィルタ：残す最大の面積（画素） | 上限なし |
| `format` | `onnx`、`openvino`、`coreml` のどれか | `onnx` |
| `precision` | 重みの精度：`fp32`。OpenVINO と Core ML は `fp16`、OpenVINO は `int8` も可 | `fp32` |

Run のしきい値より低いしきい値の扱いは、その Run の判定の決まり（下の `decision.threshold_rule`）で変わります。`argmax_cut`（2 つ目の決まりができる前に学習した Run はすべてこちら）では使いません。結果タブでも表示できないので、Run のしきい値がレシピに入ります。`fg_prob` では別のマスクになり、結果タブでも表示できるので、指定した値がそのままレシピに入ります。

| 精度 | 内容 |
|---|---|
| **FP32** | 結果タブと同じ結果になります |
| **FP16** | サイズが半分になります。しきい値ぎりぎりの画素が、少し変わることがあります |
| **INT8**（OpenVINO） | Run の検証画像から切り出した 100 枚で、NNCF を使って量子化します。Intel の CPU の整数演算向けで、サイズは約 4 分の 1 になりますが、マスクが変わります。自分の画像で確かめてから使ってください |

zip の中は 1 つのフォルダです。

| ファイル | 中身 |
|---|---|
| `model.onnx`、`model.xml` + `model.bin`、`model.mlmodel` のどれか | ネットワーク。NCHW の float32 の切り出し画像を受け取り、ロジットを返す。ONNX は結果タブが動かしているもの、OpenVINO はそれを変換したもの、Core ML は同じ学習済みの重みから変換したもの |
| `inference_recipe.json` | その前後の処理（下記） |
| `README.txt` | このページへの案内 |

レシピを作れるのは、切り出し画像（パッチ）で学習した Run だけです。Seg-Studio は、既定ではこの方法で学習します。画像全体を縮めて推論する Run はエラーになります。その縮め方を画素単位で再現できるライブラリがないためです。

## Python

```bash
pip install "./packages/seg-sdk[runtime]"     # ONNX Runtime：numpy、onnxruntime、scipy、pillow
pip install "./packages/seg-sdk[openvino]"    # OpenVINO
pip install "./packages/seg-sdk[coreml]"      # Core ML（macOS）
```

```python
from seg_sdk.runtime import Segmenter

seg = Segmenter("my_model")                  # 展開したフォルダ。どのエンジンかはレシピに書いてある
result = seg.predict("part_001.png")         # パス、PIL の画像、HxWx3 の RGB 配列のどれか
mask = result.mask                           # (H, W) の uint8 のクラス ID。画像と同じ大きさ
```

- **メモリ上の画像**：`HxWx3` の `uint8` の配列を **RGB** の順で渡します。OpenCV で読んだ画像は BGR なので、`img[..., ::-1]` を渡してください。
- **クラスの名前と色**：`seg.recipe["classes"]` にあります。
- **確率**：`result.probs` です。出力ストライドが 2 なら `(C, H/2, W/2)` です。`result.confidence` は前景の確率の合計です。
- **エンジンごとのオプション**：そのパッケージのエンジンのものだけ渡せます。

  | パッケージ | オプション | 省略したとき |
  |---|---|---|
  | ONNX Runtime | `onnxruntime-gpu` を入れて `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`、`session_options` | ONNX Runtime の既定（CPU） |
  | OpenVINO | `device="GPU"`、`"NPU"`、`"AUTO"` など。`config={...}` でコンパイル時の設定 | CPU。単精度で計算するよう指定 |
  | Core ML | `compute_units="all"`（または `"cpu_and_gpu"`、`"cpu_and_ne"`） | `"cpu_only"` |

  既定値は、結果タブと一致する設定です。プロセッサによっては OpenVINO 自身の既定が半精度になります。Core ML の GPU と Neural Engine も半精度で計算します。どちらも速くなりますが、しきい値に近い画素が変わります。
- **速さ**：結果タブのストライドはふつう 64 なので、2304 x 1536 の画像では切り出しが 1,100 枚ほどになります。ONNX Runtime の CPU では 1 枚に 50 秒ほどかかりました。生産ラインでは GPU を使ってください。`batch_size` で変わるのは速さとメモリだけで、マスクは変わりません。

## C#

`packages/seg-runtime-dotnet` です（.NET 8 以降）。本体の `SegStudio.Runtime`、画像ファイルを読む `SegStudio.Runtime.Imaging`、OpenVINO で動かす `SegStudio.Runtime.OpenVino` があります。プロジェクトの参照のしかた、GPU の使い方、OpenVINO のランタイムの入手先は [README](https://github.com/segmen-pixel/seg-studio/blob/main/packages/seg-runtime-dotnet/README.ja.md) にあります。

```csharp
using SegStudio.Runtime;
using SegStudio.Runtime.Imaging;
using SegStudio.Runtime.OpenVino;

using var seg = new Segmenter("my_model");                  // ONNX Runtime のパッケージ
using var ov = OpenVinoSegmenter.Open("my_model_openvino"); // OpenVINO のパッケージ（CPU）
var result = seg.Predict(ImageFile.Load("part_001.png"));   // メモリからなら RgbImage.FromPixels(...)
byte[] mask = result.Mask;                                  // 画素ごとのクラス ID。画像と同じ大きさ
```

## Swift（Core ML）

`packages/seg-runtime-swift` です。iOS・iPadOS 15 以降、macOS 12 以降向けの Swift パッケージで、OS 以外には何も使いません。アプリへのモデルの組み込み方とカメラのフレームの渡し方は [README](https://github.com/segmen-pixel/seg-studio/blob/main/packages/seg-runtime-swift/README.ja.md) にあります。

```swift
import SegStudioRuntime

let seg = try Segmenter(package: URL(fileURLWithPath: "my_model"))  // 展開したフォルダ
let result = try seg.predict(RGBImage(contentsOf: imageURL))       // カメラのフレームなら RGBImage(pixelBuffer:)
let mask = result.mask                                             // 画素ごとのクラス ID。画像と同じ大きさ
```

## 推論レシピ

2 クラスの Run から書き出した例です。

```json
{
  "schema": "seg-studio/inference-recipe",
  "version": 1,
  "model": {"file": "model.onnx", "format": "onnx", "precision": "fp32", "input": "input",
            "output": "logits", "layout": "NCHW", "channels": 3, "num_classes": 2, "output_stride": 2},
  "preprocess": {"color_order": "RGB", "scale": 0.00392156862745098,
                 "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "resize": null},
  "sliding_window": {"patch_size": 256, "stride": 64, "margin": 128, "pad": "reflect",
                     "blend": "gaussian", "blend_sigma": 32.0},
  "decision": {"inactive_classes": [], "inactive_logit": -1000000000.0,
               "background_class": 0, "threshold": 0.84},
  "upsample": "nearest",
  "postprocess": {"min_area": 320, "max_area": 0, "connectivity": 4},
  "classes": [{"id": 0, "name": "background", "color": [0, 0, 0]},
              {"id": 1, "name": "scratch", "color": [213, 94, 0]}]
}
```

| キー | 意味 |
|---|---|
| `model.format`、`model.file` | エンジンとネットワークのファイル：`onnx`（`model.onnx`）、`openvino`（`model.xml`。隣に `model.bin`）、`coreml`（`model.mlmodel`） |
| `model.precision` | 重みの精度：`fp32`、`fp16`、`int8` |
| `model.output_stride` | モデルの出力は、入力のこの数分の 1 の大きさ |
| `preprocess.resize` | プロジェクトを縮小コピーしたときだけ、学習した大きさ。それ以外は `null` |
| `sliding_window.margin` | 格子に切る前に、上下左右に足す鏡写しの余白（切り出しの半分） |
| `sliding_window.blend_sigma` | 重なった切り出しを混ぜるガウス重みの広がり（出力の画素単位） |
| `decision.inactive_classes` | その Run が予測しないクラス。ロジットを `inactive_logit` にする |
| `decision.threshold` | 確信度のしきい値。`null` なら、いちばん確率の高いクラスをそのまま使う |
| `decision.threshold_rule` | しきい値での判定の決まり（手順 9）。バージョン 2 だけにあり、値は `fg_prob`。バージョン 1 には無く、`argmax_cut` で判定する |
| `postprocess.min_area`、`max_area` | サイズフィルタ（画像の画素単位）。0 ならその側の制限なし |

ランタイムは、知らない `schema`、自分が対応しているより新しい `version`、動かせない `model.format`、知らない `decision.threshold_rule` を受け付けないようにしてください。

### バージョン

- **1**：しきい値は `argmax_cut` で判定します。`decision.threshold_rule` はありません。
- **2**：`decision.threshold_rule` が決まりを示します。値は `fg_prob` です。

アプリは、その Run を表せるいちばん低いバージョンでレシピを書きます。`argmax_cut` で判定する Run は、これまでと同じバージョン 1 のレシピになるので、バージョン 1 向けに書いたランタイムは、これまで読めたレシピをそのまま読めます。`fg_prob` で判定する Run はバージョン 2 になり、バージョン 1 のランタイムは上の決まりどおり受け付けません。同じしきい値でも、決まりが違えば別のマスクになるためです。このリポジトリの `seg_sdk.runtime`、C# 版、Swift 版は、どちらのバージョンにも対応しています。

## 推論の手順

画像を `W` x `H` 画素とし、`p` = `patch_size`、`s` = `stride`、`m` = `margin`、`o` = `output_stride`、`C` = `num_classes` とします。「整数」と書いた割り算は切り捨てです。画素の値と確率の計算は、すべて単精度（float32）で行います。

1. **画像を読む**：8 ビットの RGB で読みます。`preprocess.resize` があれば、その幅と高さに Lanczos フィルタ（Pillow の `Image.LANCZOS`）で縮めます。手順 10 のために、元の `W` x `H` を覚えておきます。
2. **鏡写しの余白を足す**：上下左右に `m` 画素ずつ足します。端の画素は繰り返しません（`d c b | a b c d | c b a`、numpy の `mode="reflect"`）。
3. **格子の大きさまで足す**：下と右に、鏡写しで足します。各辺の長さ `d` は、`d <= p` なら `p`、それ以外は `ceil((d - p) / s) * s + p` にします。
4. **切り出す**：`p` x `p` の画像を、左上の角が `y = 0, s, 2s, ...`（足したあとの高さ − `p` まで）、`x` も同じ位置になるように、行の順に切り出します。
5. **正規化する**：切り出しごとに、チャンネル `c` について `x = (v * scale - mean[c]) / std[c]` を NCHW の順で計算します。モデルの入力が float16 なら float16 にします。
6. **モデルに通す**：出力は `(枚数, C, p/o, p/o)` のロジットです。Core ML のモデルは切り出し 1 枚 `(1, 3, p, p)` を受け取るので、1 枚ずつ、または 1 枚ずつの推論をまとめて（バッチ予測で）渡します。`inactive_classes` のロジットを `inactive_logit` にします。クラスについて softmax をとります（いちばん大きいロジットを引いて `exp` をとり、合計で割る）。
7. **重ね合わせる**：切り出しの中の出力画素 `(i, j)` の重みは `w = exp(-(a_i^2 + a_j^2) / (2 * sigma^2))` です（`a_k = k - (p/o) / 2 + 0.5`、`sigma = blend_sigma`）。位置 `(y, x)` の切り出しは、出力の位置 `(y/o, x/o)`（整数）から、`確率 * w` を合計に、`w` を重みの合計に足します。確率は `合計 / max(重みの合計, 1e-6)` です。
8. **余白を切り落とす**：行は `m/o` から `m/o + H/o` まで、列は `m/o` から `m/o + W/o` まで残します（すべて整数）。
9. **判定する**（この解像度のまま）：クラスは、いちばん確率の高いものです（同じ値なら小さい ID）。`threshold` が `null` でなければ、前景の確率を「`C` 個の確率をクラスの順に足した値から、背景の確率を引いた値」とし、それがしきい値より小さいところを背景にします。比べるのも単精度です。`argmax_cut`（`threshold_rule` なし）はここまでです。背景がいちばん確率の高いクラスでないところは、前景の確率がすでに背景を上回っているので、しきい値は検出を減らす方向にしか効きません。`fg_prob` では、もう 1 つあります。いちばん確率の高いクラスが背景で、前景の確率がしきい値より小さくない画素は、背景以外でいちばん確率の高いクラスにします（同じ値なら小さい ID）。これで、しきい値は検出を増やす方向にも効きます。
10. **拡大する**：クラスの地図を、最近傍で `W` x `H` にします。規則は OpenCV の `INTER_NEAREST` と同じです。拡大後の列 `x` は、元の列 `floor(x * (1 / (W / w)))` を使います（倍精度で計算し、最後の列を超えないようにする。`w` はクラスの地図の幅）。行も同じです。
11. **サイズフィルタ**：背景以外のクラスごとに、上下左右でつながった領域（4 近傍）を探します。面積が `min_area` より小さい（`min_area` > 0 のとき）か、`max_area` より大きい（`max_area` > 0 のとき）領域を背景にします。

結果は、入力した画像と同じ大きさの、画素ごとのクラス ID です。

## 結果タブと一致させるには

- **しきい値**は、結果タブでも、モデルの出力の解像度で 1 回だけかけます（手順 9）。
- **同じ実行方法（execution provider）**なら、結果タブと `seg_sdk.runtime` のマスクは画素単位で一致します。変更のたびにテストで確かめています。
- **GPU と CPU** では、畳み込みの計算の最後の桁が違うので、しきい値ちょうどの画素がわずかに入れ替わることがあります。2304 x 1536 の画像 3 枚で、結果タブ（GPU）と `seg_sdk.runtime`（CPU）を比べると、1,060 万画素のうち 8 画素が違いました。
- **C# 版と Python 版**は、同じ実行方法なら画素単位で同じマスクになります。2304 x 1536 の画像 2 枚（CPU、macOS）で、違う画素は 0 でした。
- **OpenVINO と Core ML** は同じネットワークを変換したもので、CPU なら ONNX Runtime と 1e-6 程度の違いで計算します。画素が入れ替わるのは、前景の確率がしきい値とその程度しか違わないところだけです。2304 x 1536 の画像 2 枚（1 枚 350 万画素）で、Python 版の ONNX Runtime のマスクと比べた結果です。

  | パッケージ | エンジンと装置 | 違う画素（1 枚目 / 2 枚目） | 1 枚の秒数 |
  |---|---|---|---|
  | ONNX Runtime | CPU（比べる基準） | - | 140 |
  | OpenVINO FP32 | CPU（既定） | 0 / 0 | 40 |
  | OpenVINO FP16 | CPU | 24 / 8 | 40 |
  | OpenVINO INT8 | CPU | 2,908 / 564 | 39 |
  | Core ML FP32 | CPU のみ（既定） | 0 / 0 | 101 |
  | Core ML FP16 | CPU のみ | 24 / 8 | 108 |
  | Core ML FP32 | すべて（CPU、GPU、Neural Engine） | 828 / 980 | 7 |

  時間は MacBook Pro（Apple M1 Max）のものです。INT8 は Intel の CPU の整数演算向けで、この ARM の CPU では速くなりませんでした。Intel の CPU での INT8 の速さは、ここでは測っていません。C# 版（OpenVINO FP32）と Swift 版（Core ML FP32）は、同じパッケージで Python 版と画素単位で同じマスクになりました。

- **Run のしきい値と違うしきい値**（高い値。`fg_prob` の Run では低い値も）は、結果タブでは半精度（float16）で保存した確率にかけるので、違う画素が少し増えます。1 枚で 350 万画素のうち 44 画素でした。
- **TTA**（結果タブのテスト時拡張）はレシピに入りません。比べるときは結果タブで切ってください。

## 個数カウントのモデル

個数カウントの Run（インスタンスセグメンテーション、RF-DETR-Seg）も、同じ 3 つのパッケージを書き出せます。**ONNX Runtime**、**OpenVINO**（重みは FP32 か FP16）、**CoreML (Runtime)**（FP32 か FP16）です。ランタイムは、結果タブが見つけるのと同じ物体を、1 個ずつクラス・スコア・マスクつきで返します。

### 個数カウントのモデルを書き出す

個数カウントの Run の結果タブで、**学習モデルを出力** > **ONNX Runtime**、**OpenVINO**、**CoreML (Runtime)** のどれかを選びます。API では同じルートを使います。

```bash
curl -X POST -o model.zip \
  "http://127.0.0.1:8002/api/v1/projects/<project_id>/train/runs/<run_id>/export/runtime?threshold=0.5&format=coreml&precision=fp16"
```

- `threshold` は、結果タブの確信度です（0〜1）。物体ができあがったあとで、スコアを小数 4 桁に丸めた値がこれより小さい物体を、タブと同じように除きます。検出には、指定にかかわらず、学習のときに較正したその Run のしきい値を使います。
- `min_area` と `max_area` は使いません。個数カウントのモデルにはサイズフィルタがありません。
- INT8 はありません。RF-DETR-Seg の transformer は、学習後の 8 ビット量子化で精度を保てないためです。
- ネットワークはチェックポイントごとに 1 回だけ作り、Run と一緒に保存します。Run を初めて Core ML で書き出すときは CPU で変換するので、どの OS でも 10〜20 秒かかります。
- `format=coreml` に `coreml_kind=mlprogram` を付けると、Core ML のモデルを ML program（`model.mlpackage`）で書き出します。書き出せるのは、coremltools が ML program を書ける macOS と Linux です。Windows では 501 を返し、書き出し済みのパッケージから同じものを作るスクリプト（下記）を案内します。
- `selfcheck=N`（1〜8）を付けると、Run の検証用の写真を `N` 枚と、それに対する結果タブの答えをパッケージに入れます。端末で 1 回流して確かめるためのものです（下記）。プロジェクトの写真そのものがモデルと一緒に出ていくので、指定したときだけ入れます。結果タブでは、書き出しのダイアログで **見本の写真を入れる** にチェックを入れると 4 枚入ります。ML program は API からだけ指定できます。

zip には 1 つのフォルダが入っています。

| ファイル | 中身 |
|---|---|
| `model.onnx`、`model.xml` + `model.bin`、`model.mlmodel`、`model.mlpackage` のどれか | ネットワーク。float32 の `(1, 3, S, S)` の画像 1 枚を受け取り、箱（`dets`）、クラスのロジット（`labels`）、マスクのロジット（`masks`）を返します。ONNX は rfdetr 自身が書き出したもので、OpenVINO はそれを変換したもの、Core ML は同じチェックポイントから変換したものです |
| `inference_recipe.json` | ネットワークの前後で行う処理のすべて（下記） |
| `selfcheck.json`、`selfcheck/` | `selfcheck=N` を付けたとき：見本の写真と、それに対する結果タブの答え（下記） |
| `README.txt` | このページへの案内 |

Core ML に収めるため、RF-DETR-Seg の一部を別の書き方にしています（変形アテンションの標本化を gather で行う、など）。書き換えたネットワークは、変換の前に rfdetr のものと出力を突き合わせて確かめています。

Core ML のモデルの形式は 2 つあります。neural network 形式（`model.mlmodel`）は、coremltools がどの OS でも書き出せる形式です。iPhone や Mac では、CPU だけが単精度で計算し、GPU と Neural Engine は半精度で計算します。ML program（`model.mlpackage`、iOS 18 と macOS 15 以降）は、どこで動かしても書き出したときの精度で計算します。FP32 なら GPU でも単精度のまま、FP16 ならどこでも半精度で、これは Neural Engine の計算と同じ精度です。coremltools が ML program を書けるのは macOS と Linux だけです。Windows で学習した Run は、まず Windows で Core ML のパッケージを書き出し、そのあと Mac か Linux（WSL でも可）の Seg-Studio の環境で、Run のチェックポイントから変換します。

```bash
python scripts/counting_mlprogram.py my_counting_model \
    --checkpoint <Run のフォルダ>/rfdetr/checkpoint_best_total.pth --precision fp16
```

チェックポイントは、Run の `instance_inference.json` に書いてあるものです。スクリプトは、パッケージの隣に `my_counting_model_mlprogram_fp16` を作ります。レシピと見本の写真はそのままで、モデルが `model.mlpackage` になり、レシピの `model` と `compute` がそれに合わせて書き換わります。変換は書き出しが使うものと同じです。ネットワークの形（入力の大きさ、クエリ数、ラベルの列数、マスクの大きさ）がレシピと違うチェックポイントは受け付けません。形が同じなら、別の Run や別のエポックのチェックポイントでも見分けられません。しきい値と見本の写真の答えが合うのは、Run の契約に書いてあるチェックポイントのときだけなので、変換したパッケージでも見本の写真のチェックを流してください。

### 動かす

**Python**：

```python
from seg_sdk.runtime import InstanceSegmenter

seg = InstanceSegmenter("my_counting_model")     # 展開したフォルダ。エンジンはレシピに書いてある
result = seg.predict("tray_001.png")             # パス、PIL の画像、HxWx3 の RGB 配列のどれか
print(result.count, result.counts_by_class())
for obj in result.instances:                     # スコアの高い順
    print(obj.class_name, round(obj.confidence, 3), obj.area, obj.bbox, obj.centroid)
```

- `obj.mask` は画像と同じ大きさの `(H, W)` の bool です。`bbox` は `(x, y, 幅, 高さ)`、`centroid` はマスクの画素の平均で、箱の中心ではありません。
- `seg.min_confidence` は、レシピに入っている結果タブの確信度です。物体を減らしたいときは、これを変えるか、`InstanceSegmenter(..., min_confidence=0.6)` と指定します。`seg.predict(image, threshold=0.6)` は、その呼び出しだけ別のスコアで検出します。継ぎ目で切れた物体のつなぎ方が変わることもあります。
- エンジンのオプションは `Segmenter` と同じです。ONNX Runtime は `providers` と `session_options`、OpenVINO は `device` と `config`、Core ML は `compute_units`（省略すると `"cpu_only"`）です。
- `Segmenter` に個数カウントのレシピを、`InstanceSegmenter` にセグメンテーションのレシピを渡すと、どちらを使えばよいかを示して受け付けません。

**C#**（`packages/seg-runtime-dotnet`）：

```csharp
using var seg = new InstanceSegmenter("my_counting_model");                    // ONNX Runtime のパッケージ
using var ov = OpenVinoInstanceSegmenter.Open("my_counting_model_openvino");   // OpenVINO のパッケージ。CPU で動かす
var result = seg.Predict(ImageFile.Load("tray_001.png"));
foreach (var obj in result.Instances)                                          // スコアの高い順
    Console.WriteLine($"{obj.ClassName} {obj.Confidence:F3} {obj.Area} px");
```

**Swift**（`packages/seg-runtime-swift`。既定は Core ML を CPU だけで動かす）：

```swift
let seg = try InstanceSegmenter(package: URL(fileURLWithPath: "my_counting_model"))
let result = try seg.predict(RGBImage(contentsOf: imageURL))
print(result.count)
```

### 個数カウントの推論レシピ

768 画素のタイルで学習した Run から書き出した例です。

```json
{
  "schema": "seg-studio/inference-recipe",
  "version": 4,
  "task": "instance_segmentation",
  "model": {"file": "model.onnx", "format": "onnx", "precision": "fp32", "input": "input",
            "outputs": {"boxes": "dets", "logits": "labels", "masks": "masks"}, "layout": "NCHW",
            "channels": 3, "input_size": 384, "num_queries": 100, "num_label_columns": 3,
            "mask_size": 96, "architecture": "rf-detr-seg-small"},
  "preprocess": {"color_order": "RGB", "divisor": 255.0, "resize": "bilinear_antialias",
                 "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
  "tiling": {"patch_size": 768, "stride": 576, "pad": "mirror", "seam_margin": 1.0, "seam_test": "mask",
             "object_span_px": 766, "fragment_share": 0.1, "merge_iou": 0.7},
  "decision": {"threshold": 0.3, "min_confidence": 0.5, "num_select": 100, "mask_logit_threshold": 0.0},
  "dedup": {"iou": 0.7},
  "category_to_class": {"1": 1, "2": 2},
  "default_class": 1,
  "classes": [{"id": 1, "name": "screw", "color": [0, 114, 178]},
              {"id": 2, "name": "nut", "color": [213, 94, 0]}],
  "capture": {"width": 4608, "height": 3456, "object_span_px": 766, "object_area_px": 212000},
  "quality": {"threshold_calibrated": true, "count_exact": 9, "count_photos": 12}
}
```

| キー | 意味 |
|---|---|
| `task`、`version` | `instance_segmentation`、バージョン 3 または 4。セグメンテーションのレシピ（バージョン 1 と 2）向けに書いたランタイムは、どちらも新しすぎるバージョンとして受け付けません。バージョン 4 は、`tiling.seam_test` が `mask` のタイルのレシピです。このキーを知らないランタイムは箱で判定して個数が変わってしまうので、そのランタイムが受け付けないバージョンにしています |
| `model.input_size` | `S`：ネットワークが受け取る正方形の大きさ |
| `model.num_queries`、`num_label_columns`、`mask_size` | `Q`、`C`、`m`。出力は `(Q, 4)` の箱、`(Q, C)` のクラスのロジット、`(Q, m, m)` のマスクのロジットです |
| `model.outputs` | 3 つの出力の名前 |
| `model.kind`、`minimum_os`、`weights_sha256` | Core ML のモデルについての項目。`neuralnetwork` か `mlprogram` か、読み込める最も古い iOS と macOS、重みの SHA-256（ML program は中の `weight.bin`、neural network はモデルのファイル）。ハッシュで、どのモデルかを見分けられます |
| `preprocess.divisor`、`mean`、`std` | 8 ビットの値を `divisor` で割ってから、チャンネルごとに正規化します |
| `preprocess.resize` | `bilinear_antialias`。`S` x `S` への縮小（手順 3） |
| `tiling.patch_size`、`stride` | タイル。`patch_size` が 0 の Run は、画像全体を 1 回で見ます |
| `tiling.seam_margin` | タイルの内側の辺にどこまで近づいたら、継ぎ目で切れたとみなすか（画素） |
| `tiling.seam_test` | タイルの辺と比べるもの（手順 7）。`box` は箱、`mask` はマスクの画素を囲む矩形です。Run のしきい値を決めたときと同じものが入ります。このキーがないレシピは `box` です |
| `tiling.object_span_px` | Run が学習した物体のいちばん長い辺。タイルの重なり幅（`patch_size - stride`）より長いときは、継ぎ目で切れた物体を捨てずにつなぎます。Run が記録していないときは `null` |
| `tiling.fragment_share` | つなぐとき：2 つの断片が 1 つの物体とみなされるのに、小さいほうの画素のうち共有している必要がある割合 |
| `tiling.merge_iou` | 重なるタイルの結果をまとめるとき：同じラベルの 2 つを 1 つの物体とみなす箱の IoU |
| `decision.threshold` | クエリとラベルの組が検出されるのに必要なスコア。その Run のしきい値 |
| `decision.min_confidence` | 結果タブの確信度。スコアを小数 4 桁に丸めた値がこれより小さい物体は除きます（手順 12）。0 なら除きません |
| `decision.num_select` | しきい値をかける前に順位付けする、クエリとラベルの組の数 |
| `decision.mask_logit_threshold` | 0。補間したマスクのロジットがこれより大きい画素がマスクです |
| `dedup.iou` | 同じクラスの 2 つの物体を 1 つとみなすマスクの IoU |
| `category_to_class`、`default_class` | ラベルの列 `k` はカテゴリ `k + 1` です。これをプロジェクトのクラス ID に対応づけます。載っていないカテゴリは `default_class` になります |
| `compute.units` | Core ML：書き出したときの精度のまま計算できる、いちばん広い計算ユニットの組み合わせ。neural network は `cpu_only`、FP32 の ML program は `cpu_and_gpu`、FP16 の ML program は `all`（Neural Engine も含む）。アプリはこれより広げません |
| `compute.half_precision` | 書き出しでは書かず、ランタイムも読みません。半精度で個数がどう変わるかを自分の端末で測ったアプリが、その結果をパッケージに残すための欄です：`photos`、`photos_changed`、`objects`、`lost`、`gained` と、測定の名札 `measured_with`（端末や人の名前は入れない）。Swift のランタイムは `compute.halfPrecision` として読み込みます |
| `capture.width`、`height` | Run が学習した写真の大きさ。写真がすべて同じ大きさのときだけ入ります。画像全体を 1 回で見る Run は、画像をネットワークの正方形に引き伸ばすので、縦横比の違う映像は違う伸び方になります |
| `capture.object_span_px`、`object_area_px` | その写真の中での、物体のいちばん長い辺と、物体の面積の中央値（画素）。モデルが物体を覚えたときの大きさです |
| `quality.threshold_calibrated` | Run のしきい値を、検証用の写真で決めたかどうか |
| `quality.count_exact`、`count_photos` | 検証用の写真のうち、数えた個数がラベルの個数と同じだった枚数と、検証用の写真の枚数 |
| `selfcheck.file` | `selfcheck.json`。見本の写真が入っているパッケージにあります |

ランタイムは、知らない `task`、自分が対応しているより新しい `version`、動かせない `model.format`、上と違う `resize`・`pad`・`mask_logit_threshold` を受け付けないようにしてください。

`compute`、`capture`、`quality`、`selfcheck` は、ランタイムを組み込むアプリのための項目です（どの計算ユニットを選べるようにするか、カメラをどう構えてもらうか、個数の横に何を出すか）。下の手順はどれも読みません。Run が記録している内容だけが入ります。

### 見本の写真（セルフチェック）

`selfcheck=N` を付けて書き出したパッケージには、Run の検証用の写真から、全体にまんべんなく選んだ `N` 枚が `selfcheck/` に `01.png` からの番号の PNG で入ります（写真のファイル名はプロジェクトに残り、パッケージには入りません）。`selfcheck.json` には、それぞれの写真で結果タブが見つけるものが、レシピの `decision.min_confidence` で入ります。

```json
{
  "what": "The results tab's answer for these pictures (PyTorch, float32 weights; ...), at the recipe's confidence. ...",
  "images": [
    {"file": "selfcheck/01.png", "width": 4608, "height": 3456, "count": 3,
     "counts_by_class": {"1": 2, "2": 1},
     "instances": [{"class_id": 1, "class_name": "screw", "conf": 0.9731, "bbox": [412, 96, 88, 91], "area": 5210}]}
  ]
}
```

答えは、PyTorch の単精度の結果です。別のエンジン、半精度、GPU、Neural Engine では計算がわずかに変わります。個数は 1 個単位で合うか外れるかなので、モデルを動かす端末でこの写真を 1 回流せば、結果タブと同じ個数になるかを確かめられます。比べるのは `count` と `counts_by_class` です。`instances` は、どの物体が変わったかを見るためのもので、スコアと箱はエンジンによって末尾の桁が変わります。PNG には、結果タブの検出器が読んだ画素がそのまま入っています。プロジェクトが JPEG で持っている写真でも、端末のデコーダの違いは影響しません。

Swift では、`try seg.selfcheck(package: packageURL)` が、そのときの設定のままこの写真を流し、流した枚数と、結果が違った写真を返します。見本の写真がないパッケージでは `nil` です。

### 個数カウントの推論の手順

画像を `W` x `H` 画素、`S` = `input_size`、`p` = `patch_size`、`s` = `stride`、クエリを `Q`、ラベルの列を `C`、`m` = `mask_size` とします。

1. **画像を読む**：8 ビットの RGB として読みます。
2. **切り出す**：`p` が 0 なら、画像全体を 1 枚として使います。それ以外は、タイルの左上を `y = 0, s, 2s, ...` に置き、最後は `H - p` に寄せます（`H <= p` なら 0 の 1 枚だけ）。`x` も同じで、行ごとに並べます。タイルは左上から `p` x `p` の範囲です。画像が先に終わるところでは、中の部分を端の画素を繰り返して折り返し（`a b c | c b a | a b c`）、`p` x `p` にします。
3. **ネットワークの入力を作る**：値を倍精度で `divisor` で割り、幅、高さの順に `S` x `S` に縮めます。どちらも、位置と重みを PyTorch と同じく単精度で計算する、アンチエイリアスつきの双線形（三角形）フィルタです。`scale = in / out` とし、`scale >= 1` なら `support = scale`、`inv = 1 / scale`、それ以外はどちらも 1 です。出力の `i` 番目の中心は `c = scale * (i + 0.5)` で、元の画素 `j` を `max(int(c - support + 0.5), 0)` から `min(int(c + support + 0.5), in)` の手前まで使い、重み `max(0, 1 - |(j - c + 0.5) * inv|)` をその合計で割ります。重みをかけた値は倍精度で順に足し、1 回の縮小が終わるたびに単精度に丸めます。最後に `(v - mean[ch]) / std[ch]` を倍精度で計算し、float32 の NCHW にします。
4. **ネットワークを動かす**：1 回に 1 枚ずつ渡します。検出器のスコアはバッチの大きさで変わるので、結果タブも 1 枚ずつ動かしています。箱は、その切り出しの中での `(cx, cy, w, h)`（0〜1）です。
5. **順位を付ける**：クエリ `q` とラベル `k` のスコアは `1 / (1 + exp(-logit))`（倍精度）です。`Q` x `C` の組をすべてスコアの高い順に並べ（同点は `q * C + k` の順）、先頭の `num_select` 組のうち、スコアがしきい値より大きいものを残します。
6. **箱とマスク**：組ごとに、切り出しの画素での箱 `((cx - w/2) * w_v, (cy - h/2) * h_v, (cx + w/2) * w_v, (cy + h/2) * h_v)` を、切り出しの範囲に収めます。マスクは、クエリ `q` のマスクのロジットを切り出しの大きさまで双線形で補間し、0 より大きい画素です。補間は単精度で、PyTorch と同じ順に計算します。軸ごとに `scale = m / out`、`src = scale * (o + 0.5) - 0.5`（0 未満なら 0）、`i0 = min(floor(src), m - 1)`、`i1` は最後の行・列以外は `i0 + 1`、`l = src - i0` を 0〜1 に収め、値は `h0 * (w0 * a + w1 * b) + h1 * (w0 * c + w1 * d)` です（`w1 = l_x`、`w0 = 1 - l_x`、`h1 = l_y`、`h0 = 1 - l_y`）。
7. **画像に戻す**（タイルのときだけ）：箱を画像の座標に移します。箱が、タイルの辺のうち画像の端ではない辺から `seam_margin` 以内に来たら、**継ぎ目で切れた**とみなします。`seam_test` が `mask` のときは、箱の代わりに、マスクの画素のうち画像の中にある部分を囲む矩形（右と下は最後の画素の 1 つ先）で判定し、そこに画素が 1 つもないものは捨てます。切れたものは、つなぐ設定（`object_span_px` が `p - s` より長い）でなければ捨てます。マスクは画像の中の部分だけを貼り、空なら捨てます。
8. **つなぐ**（つなぐ設定のときだけ）：同じラベルの 2 つは、少なくとも片方が継ぎ目で切れていて、マスクの外接矩形が重なり、小さいほうの画素の `fragment_share` 以上を共有していれば、1 つの物体です。つながりは連鎖します。物体のマスクは断片の和で、スコアとラベルは、いちばんスコアの高い断片（同点なら先のもの）のものです。
9. **タイル間でまとめる**（タイルのときだけ）：マスクの画素の範囲を箱とし、スコアの高い順に（同点はもとの順）、残した同じラベルのものとの箱の IoU が `merge_iou` より大きいものを捨てます。
10. **クラス**：ラベル `k` をカテゴリ `k + 1` とし、`category_to_class` でクラスにします。載っていなければ `default_class` です。
11. **重複を除く**：クラスごとに、スコアの高い順に、残したもののどれかとのマスクの IoU（画素）が `dedup.iou` より大きいものを捨てます。
12. **物体**：スコアの高い順に（同点はもとの順）並べます。マスクが空のものと、`min_confidence` が 0 より大きいときは、スコアを小数 4 桁に丸めた値がそれより小さいものを除きます。

画像全体の Run では、手順 1、3〜6、10〜12 を行います。

### 個数カウント：結果タブと一致させるには

- 結果タブは、rfdetr 自身の推論（PyTorch）で数えます。ランタイムはその計算をたどりますが、縮小の足し算とスコアは倍精度で計算するので、スコアは最後の桁で違い、マスクの画素は補間したロジットがほぼ 0 のところだけで違うことがあります。これは CPU で動く結果タブとの比較です。Ampere 世代以降の NVIDIA の GPU では、結果タブはネットワークの畳み込みを TF32（仮数 10 ビット）で計算するので、しきい値すれすれの物体や、マスクの縁の画素は、もう少し違うことがあります。
- CG で描いたマグカップの画像のプロジェクトで、2 つの Run の検証画像 6 枚ずつを、Python 版（ONNX Runtime）と結果タブと同じコード（rfdetr の推論、CPU）で比べました。どの画像も物体とクラスは同じで、スコアの差は 3.5e-4 以内でした。違ったマスクの画素は、画像全体の Run で 177 万画素中 1、768 画素のタイルの Run（継ぎ目をつなぐ）で 160 万画素中 1 でした。
- ほかのパッケージをその ONNX Runtime のものと比べると、どの画像でも同じ物体が見つかりました。

  | パッケージ | エンジンとデバイス | 違ったマスクの画素（画像全体 / タイル） | 1 枚あたりの秒数 |
  |---|---|---|---|
  | ONNX Runtime | CPU（基準） | - | 0.3 / 0.8 |
  | OpenVINO FP32 | CPU（既定） | 0 / 1 | 0.26 / 0.73 |
  | OpenVINO FP16 | CPU | 149 / 785 | 0.28 / 0.73 |
  | Core ML FP32 | CPU のみ（既定） | 0 / 1 | 0.5 / 1.9 |
  | Core ML FP16 | CPU のみ | 203 / 794 | 0.5 / 2.1 |
  | Core ML FP32 | すべて（CPU、GPU、Neural Engine） | 3〜4.5 % | 0.13 / 0.39 |

  ONNX Runtime と OpenVINO は Windows のワークステーションの CPU、Core ML は MacBook Pro（Apple M1 Max）での値です。スコアの差は、FP32 で 2.5e-4 以内、FP16 で 0.011 以内、Core ML のすべての装置（neural network は半精度で計算する）で 0.018 以内でした。Core ML の行は neural network 形式（`model.mlmodel`）の値です。FP32 の ML program は、上のとおり GPU でも単精度で計算します。
- C# 版と Swift 版は、ネットワークの入力の作り方とマスクの切り出しが、Python 版とビット単位で一致します（テストで突き合わせています）。物体の違いは、別のプロセッサで動くエンジンがネットワークを最後の桁で違って計算する分だけです。

## 制限

- **セグメンテーションでは、切り出し画像で学習した Run だけ**です。画像全体を縮めて推論するセグメンテーションの Run は、この方法では書き出せません（画像全体の個数カウントの Run は書き出せます）。
- **3 チャンネル（RGB）のモデルだけ**です。
- **Core ML は Apple の OS でだけ動きます**。Python 版の Core ML エンジンには macOS が必要です。neural network 形式の Core ML のパッケージは、どの OS のアプリからでも書き出せます。ML program を書き出せるのは macOS と Linux だけです（Windows では上の `scripts/counting_mlprogram.py` で変換します）。
- **個数カウントのモデル**は、重みが FP32 と FP16 だけで、サイズフィルタはありません。
- **縮小**（`preprocess.resize`、縮小コピーしたプロジェクトのみ）は Pillow の Lanczos フィルタです。ほかのライブラリの Lanczos フィルタでは、画素がわずかに違います。
