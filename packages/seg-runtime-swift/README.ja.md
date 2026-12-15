# Seg-Studio Runtime for Swift（Core ML）

Seg-Studio で書き出したモデル（**学習モデルを出力** > **CoreML (Runtime)**）を iPhone・iPad・Mac のアプリで動かし、同じ画像・同じ設定で、結果タブに表示されるのと同じマスクを得るためのライブラリです。パッケージの `inference_recipe.json` には、結果タブがネットワークの前後で行う処理の数値がすべて入っています。このライブラリは、Python 版（`seg_sdk.runtime`）と同じくそれを 1 手順ずつたどり、ネットワークは Core ML で動かします。レシピと各手順は [自分のプログラムでモデルを動かす](../../docs/ja/onnx_runtime.md) にあります。個数カウントのモデルは `InstanceSegmenter` で動かします（[個数カウントのモデル](#個数カウントのモデル)）。

macOS 12 以降、iOS・iPadOS 15 以降で動きます。OS のフレームワーク以外には何も使いません。プロジェクトにパッケージを追加してください（**File** > **Add Package Dependencies...** > **Add Local...**、または `Package.swift` に書く）。

```swift
.package(path: "path/to/seg-runtime-swift"),
// ターゲットには .product(name: "SegStudioRuntime", package: "seg-runtime-swift")
```

## ファイルから

```swift
import SegStudioRuntime

let seg = try Segmenter(package: URL(fileURLWithPath: "my_model"))   // 展開したパッケージのフォルダ
let result = try seg.predict(RGBImage(contentsOf: imageURL))
let mask = result.mask                                              // 画素ごとのクラス ID（行の順）
for r in result.regions() {                                          // つながった領域。面積と外接矩形つき
    print("\(r.className): \(r.area) px at (\(r.x), \(r.y)) \(r.width)x\(r.height)")
}
```

`Segmenter(package:)` は、読み込むときにモデルをコンパイルします。アプリでは、`model.mlmodel` をターゲットに入れて Xcode にコンパイルさせ、モデルとレシピを渡してください。

```swift
let recipe = try InferenceRecipe.load(contentsOf: Bundle.main.url(forResource: "inference_recipe", withExtension: "json")!)
let model = try MLModel(contentsOf: Bundle.main.url(forResource: "model", withExtension: "mlmodelc")!,
                        configuration: Segmenter.cpuOnly())
let seg = try Segmenter(recipe: recipe, model: model)
```

## メモリから

カメラのフレーム（`kCVPixelFormatType_32BGRA` の `CVPixelBuffer`。`AVCaptureVideoDataOutput` で指定すればこの形で届きます）、`CGImage`、バイト列を渡せます。

```swift
let result = try seg.predict(RGBImage(pixelBuffer: frame))
let fromBytes = try bytes.withUnsafeBytes {
    try RGBImage(pixels: $0, width: w, height: h, format: .bgra32, bytesPerRow: stride)
}
```

`PixelFormat` は `.rgb24`、`.bgr24`、`.rgba32`、`.bgra32`、`.argb32`、`.gray8` のどれかです。アルファは捨てます（合成はしません）。

## 速さと計算に使う装置

結果タブのストライドはふつう 64 なので、2304 x 1536 の画像では切り出しが 1,100 枚ほどになり、1 枚ごとに Core ML で推論します。既定の `Segmenter.cpuOnly()` が、結果タブと一致する設定です。GPU と Neural Engine は速くなりますが、半精度で計算するので、しきい値に近い画素が変わります。

```swift
let configuration = MLModelConfiguration()
configuration.computeUnits = .all
let seg = try Segmenter(package: packageURL, configuration: configuration)
```

`batchSize`（16）は、一度に Core ML に渡す切り出しの数です。変わるのは速さとメモリだけで、マスクは変わりません。

## 結果タブと一致させるには

- CPU なら、Core ML のネットワークの計算は ONNX Runtime と 1e-6 程度しか違わず、マスクも一致します。2304 x 1536 の画像 2 枚で、Python 版の ONNX Runtime のマスクと違う画素は 0 でした。ネットワークの前後の手順は、テストで Python 版と突き合わせています。
- 画像ファイルが 8 ビットの RGB・RGBA・グレーなら、保存されている値のまま読みます（色の管理も EXIF の回転もしません）。結果タブと同じ読み方です。それ以外の画像（16 ビット、アルファ乗算済み、パレット）は sRGB の画像に描き直すので、違うことがあります。完全に一致させたいときは、自分でデコードして画素を渡してください。
- 縮小コピーしたプロジェクト（レシピの `preprocess.resize`）は、Pillow の Lanczos フィルタで縮めます。`PillowLanczos` がそれを再現します。
- セグメンテーションのパッケージの Core ML モデルは、切り出し 1 枚 `(1, 3, patch, patch)` を受け取り、そのロジットを `logits` として返します。

## 個数カウントのモデル

個数カウントの Run（インスタンスセグメンテーション）も、**CoreML (Runtime)** のパッケージを書き出せます。レシピには `"task": "instance_segmentation"` と書かれています。開くときは `InstanceSegmenter` を使ってください。`Segmenter` は個数カウントのレシピを、`InstanceSegmenter` はセグメンテーションのレシピを受け付けません。

```swift
let seg = try InstanceSegmenter(package: URL(fileURLWithPath: "my_counting_model"))
let result = try seg.predict(RGBImage(contentsOf: imageURL))
print(result.count)                                  // 物体の数
print(result.countsByClass())                        // クラス ID ごとの数
for o in result.instances {                          // スコアの高い順
    print("\(o.className) \(o.confidence): \(o.area) px, box \(o.boundingBox), centre \(o.centroid)")
}
```

- `o.mask` は、画像と同じ大きさの `[Bool]` で、行の順に並んでいます。
- `seg.predictCropped(image)` は、同じ物体を同じ順に返し、マスクを物体の大きさのまま持たせます。このときの `o.mask` は `MaskCrop` で、マスクの画素を囲む矩形（`x`, `y`, `width`, `height`）と、その中の `bits` です。画像と同じ大きさのマスクは、物体が小さくても 1 個ごとに画像 1 枚分のメモリと時間がかかるので、カメラの映像や物体の多い画像ではこちらを使ってください。`predict` は、`predictCropped` の結果を画像の大きさに書き出したものです。
- `seg.threshold` の初期値はレシピのスコアです。`predict(image, threshold: 0.6)` とすると、その呼び出しだけ別のしきい値で検出し、`threshold` は変わりません。`seg.minConfidence` は、レシピに入っている結果タブの確信度です。スコアを小数 4 桁に丸めた値がこれより小さい物体は、最後に除かれます。
- アプリでは、`model.mlmodel`（または `model.mlpackage`）をターゲットに入れ、コンパイルされたモデルを `InstanceRecipe.load(contentsOf:)` で読んだレシピと一緒に `InstanceSegmenter(recipe:model:)` に渡します。
- パッケージのモデルが ML program（`model.mlpackage`）のときは、どこで動かしても書き出したときの精度で計算します。レシピの `compute.units` は、その精度を保てるいちばん広い計算ユニットです。FP32 で書き出したものは `cpu_and_gpu`、FP16 のものは `all` です。ML program を読み込めるのは iOS 18・macOS 15 以降です（レシピの `model.minimum_os` に入っています）。neural network より新しい OS が要ります。
- `try seg.selfcheck(package: packageURL)` は、パッケージに見本の写真が入っていれば、そのときの設定のままそれを流し、個数かクラスが結果タブと違った写真を返します。速い計算ユニットを使う前に、その端末で 1 回流して確かめてください。
- ネットワークにはタイルを 1 枚ずつ渡します。既定の CPU のみ（`Segmenter.cpuOnly()`）が、結果タブと一致する設定です。`.all` で GPU と Neural Engine を使うと、M1 Max で 4 倍ほど速くなりますが、半精度で計算するので、マスクの画素の 3〜4.5 % が変わります。

ネットワークへの入力とマスクの切り出しは、Python 版とビット単位で一致します。見つかる物体は、テストで Python 版と突き合わせています。レシピ、各手順、エンジンと精度ごとの結果タブとの差は、[個数カウントのモデル](../../docs/ja/onnx_runtime.md#個数カウントのモデル) にあります。

## サンプルとテスト

```bash
swift run -c release segrun my_model a.png b.png --out masks     # GPU と Neural Engine を使うなら --all
swift test
```

テストは `Tests/SegStudioRuntimeTests/Fixtures` を読みます。これは `Tests/SegStudioRuntimeTests/make_fixtures.py` が、アプリと Python 版から作るものです。どちらかのランタイムを変えたら、seg-studio のフォルダでアプリの環境を使って実行し直してください。coremltools はどの OS でもモデルを書き出せるので、どこでも実行できます。

個数カウントのテストは `Tests/SegStudioRuntimeTests/Fixtures/instance` を読みます。これは C# 版の `fixtures/make_instance_fixtures.py` が、Python 版の個数カウントのランタイムから、C# 版のものと一緒に作ります。
