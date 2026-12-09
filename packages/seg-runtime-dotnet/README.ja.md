# Seg-Studio Runtime for .NET

Seg-Studio で書き出したモデル（**学習モデルを出力** > **ONNX Runtime** または **OpenVINO**）を C# のプログラムで動かし、同じ画像・同じ設定で、結果タブに表示されるのと同じマスクを得るためのライブラリです。パッケージの `inference_recipe.json` には、結果タブがネットワークの前後で行う処理の数値がすべて入っています。このライブラリは、Python 版（`seg_sdk.runtime`）と同じく、それを 1 手順ずつたどります。レシピと各手順は [自分のプログラムでモデルを動かす](../../docs/ja/onnx_runtime.md) にあります。個数カウントのモデルは `InstanceSegmenter` で動かします（[個数カウントのモデル](#個数カウントのモデル)）。

| プロジェクト | 中身 | 依存 |
|---|---|---|
| `src/SegStudio.Runtime` | 本体。レシピ、`Segmenter`、`InstanceSegmenter`、画素の配列 | `Microsoft.ML.OnnxRuntime.Managed`（MIT） |
| `src/SegStudio.Runtime.Imaging` | 画像ファイルの読み込みとマスクの保存 | `SkiaSharp`（MIT） |
| `src/SegStudio.Runtime.OpenVino` | OpenVINO のパッケージ（`OpenVinoSegmenter`、`OpenVinoInstanceSegmenter`）。OpenVINO 本体の C ライブラリを呼ぶ | OpenVINO のランタイム（Apache-2.0）。パッケージは不要 |
| `samples/SegStudio.Runtime.Cli` | `segrun`：画像ファイルごとにマスクの PNG を書き出すサンプル | 上の 2 つ、`Microsoft.ML.OnnxRuntime` |
| `tests/SegStudio.Runtime.Tests` | Python 版の結果と突き合わせるテスト | xUnit |

.NET 8 以降で動きます。ソリューションからプロジェクトを参照してください。

```xml
<ProjectReference Include="path/to/seg-runtime-dotnet/src/SegStudio.Runtime/SegStudio.Runtime.csproj" />
<ProjectReference Include="path/to/seg-runtime-dotnet/src/SegStudio.Runtime.Imaging/SegStudio.Runtime.Imaging.csproj" />
<!-- ONNX Runtime の本体：Microsoft.ML.OnnxRuntime（CPU）か Microsoft.ML.OnnxRuntime.Gpu（CUDA） -->
<PackageReference Include="Microsoft.ML.OnnxRuntime" Version="1.31.1" />
```

## ファイルから

```csharp
using SegStudio.Runtime;
using SegStudio.Runtime.Imaging;

using var seg = new Segmenter("my_model");              // 展開したパッケージのフォルダ
var result = seg.Predict(ImageFile.Load("part_001.png"));
byte[] mask = result.Mask;                               // 画素ごとのクラス ID（行の順）
foreach (var r in result.Regions())                      // つながった領域。面積と外接矩形つき
    Console.WriteLine($"{r.ClassName}: {r.Area} px at ({r.X}, {r.Y}) {r.Width}x{r.Height}");
```

## メモリから

カメラのフレームや、ほかのライブラリで読み込んだ画像は、画素・並び・1 行のバイト数を渡します。この場合は `SegStudio.Runtime` だけで足ります。

```csharp
// 多くのカメラ SDK や Windows のビットマップと同じ BGRA。stride は 1 行のバイト数（0 なら詰めて並んでいる）
var image = RgbImage.FromPixels(frameBytes, width, height, PixelFormat.Bgra32, stride);
var result = seg.Predict(image);
```

`PixelFormat` は `Rgb24`、`Bgr24`、`Rgba32`、`Bgra32`、`Gray8` のどれかです。アルファは捨てます（合成はしません）。

## GPU

`Microsoft.ML.OnnxRuntime` のかわりに `Microsoft.ML.OnnxRuntime.Gpu` を参照し、実行方法を指定したセッションのオプションを渡します。

```csharp
var options = new Microsoft.ML.OnnxRuntime.SessionOptions();
options.AppendExecutionProvider_CUDA(0);
using var seg = new Segmenter("my_model", options) { BatchSize = 32 };
```

結果タブのストライドはふつう 64 なので、2304 x 1536 の画像では切り出しが 1,100 枚ほどになります。ノート PC の CPU では 1 枚に 2 分以上かかりました。`BatchSize` で変わるのは速さとメモリだけで、マスクは変わりません。

## OpenVINO

Intel の CPU・GPU・NPU で動かすときは、結果タブから **OpenVINO** を書き出し、`SegStudio.Runtime.OpenVino` も参照します。このプロジェクトは、OpenVINO のランタイムに入っている C ライブラリ `openvino_c` を直接呼びます。ランタイムは、Intel が配布しているアーカイブ（Windows では `runtime/bin/intel64/Release`）か、Python の `openvino` パッケージ（`openvino/libs`）にあります。そのフォルダを `PATH`（Linux では `LD_LIBRARY_PATH`）に入れるか、ライブラリをプログラムと同じフォルダに置くか、場所を指定してください。

```csharp
using SegStudio.Runtime.OpenVino;

OpenVinoLibrary.Path = @"C:\openvino\runtime\bin\intel64\Release";   // ほかの方法で見つからないときだけ
using var seg = OpenVinoSegmenter.Open("my_model", device: "CPU");     // "GPU"、"NPU"、"AUTO" など
var result = seg.Predict(ImageFile.Load("part_001.png"));
```

- CPU と GPU には、結果タブと同じ単精度で計算するよう指定します（`INFERENCE_PRECISION_HINT=f32`）。変えるときは `properties`（4 つまで）を渡してください。空にするとデバイスの既定になり、プロセッサによっては半精度になって、しきい値ぎりぎりの画素が変わります。
- モデルは決まった枚数（`batch`、既定は 8）でコンパイルします。NPU ではそれが必須です。最後の半端な回は詰め物をして計算し、結果は変わりません。
- 1 つの `Segmenter` は推論リクエストを 1 つ持ちます。スレッドごとに 1 つ作ってください。
- OpenVINO 2024.0 以降で動きます。読み込んだ版は `OpenVinoLibrary.Version` でわかります。

## 個数カウントのモデル

個数カウントの Run（インスタンスセグメンテーション）も、**ONNX Runtime** と **OpenVINO** のパッケージを書き出せます。レシピには `"task": "instance_segmentation"` と書かれています。開くときは `InstanceSegmenter` を使ってください。`Segmenter` は個数カウントのレシピを、`InstanceSegmenter` はセグメンテーションのレシピを受け付けません。

```csharp
using var seg = new InstanceSegmenter("my_counting_model");     // 展開したパッケージのフォルダ
var result = seg.Predict(ImageFile.Load("tray_001.png"));
Console.WriteLine(result.Count);                                // 物体の数
foreach (var (classId, n) in result.CountsByClass())            // クラス ID ごとの数
    Console.WriteLine($"{classId}: {n}");
foreach (var o in result.Instances)                             // スコアの高い順
    Console.WriteLine($"{o.ClassName} {o.Confidence:F3}: {o.Area} px, box {o.BoundingBox}, centre {o.Centroid}");
```

- `o.Mask` は、画像と同じ大きさ（`o.Width * o.Height`）の `bool[]` で、行の順に並んでいます。
- `seg.Threshold` の初期値はレシピのスコアです。`seg.Predict(image, threshold: 0.6)` とすると、その呼び出しだけ別のしきい値で検出し、`Threshold` は変わりません。`seg.MinConfidence` は、レシピに入っている結果タブの確信度です。スコアを小数 4 桁に丸めた値がこれより小さい物体は、最後に除かれます。
- ネットワークにはタイルを 1 枚ずつ渡します。GPU を使うときは、`Segmenter` と同じくセッションのオプションを渡してください（`new InstanceSegmenter("my_counting_model", options)`）。
- OpenVINO のパッケージは `OpenVinoInstanceSegmenter.Open("my_counting_model_openvino", device: "CPU")` で開きます。単精度の既定と `properties` は `OpenVinoSegmenter` と同じです。推論リクエストを 1 つ持つので、スレッドごとに 1 つ作ってください。

ネットワークへの入力とマスクの切り出しは、Python 版とビット単位で一致します。見つかる物体は、テストで Python 版と突き合わせています。レシピ、各手順、エンジンと精度ごとの結果タブとの差は、[個数カウントのモデル](../../docs/ja/onnx_runtime.md#個数カウントのモデル) にあります。

## 結果タブと一致させるには

- 同じ実行方法なら、このライブラリと Python 版のマスクは画素単位で一致します。2304 x 1536 の画像 2 枚（CPU、macOS）で、ONNX Runtime でも OpenVINO でも、違う画素は 0 でした。計算の手順は、テストで Python 版と突き合わせています。
- PNG は、結果タブが読むのと同じ値で読みます（色の管理も EXIF の回転もしません）。JPEG は、デコーダーによって Pillow と数画素で 1 段階違うことがあります。完全に一致させたいときは、アプリと同じ方法でデコードし、`RgbImage.FromPixels` で画素を渡してください。
- 縮小コピーしたプロジェクト（レシピの `preprocess.resize`）は、Pillow の Lanczos フィルタで縮めます。`PillowLanczos` がそれを再現します。
- Linux で画像ファイルを読むときは、`SkiaSharp.NativeAssets.Linux` を足してください。

## サンプルとテスト

```bash
dotnet run -c Release --project samples/SegStudio.Runtime.Cli -- my_model a.png b.png --out masks
dotnet run -c Release --project samples/SegStudio.Runtime.Cli -- my_model_openvino a.png --device GPU
dotnet test tests/SegStudio.Runtime.Tests
```

テストは `tests/SegStudio.Runtime.Tests/fixtures` を読みます。これは `fixtures/make_fixtures.py` が Python 版から作るものです。どちらかのランタイムを変えたら、seg-studio のフォルダで、`openvino` を入れたアプリの環境を使って実行し直してください。OpenVINO のテストは、OpenVINO のランタイムを読み込めるときだけ動きます。`OPENVINO_LIB` にそのフォルダ（または C ライブラリ）を指定してください。指定がなければスキップします。

個数カウントのテストは `fixtures/instance` を読みます。これは `fixtures/make_instance_fixtures.py` が、Python 版の個数カウントのランタイムから、Swift 版の `Fixtures/instance` と一緒に作るものです。アプリの環境に `torch`、`onnx`、`openvino`、`coremltools` が必要です。
