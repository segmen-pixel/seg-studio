// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace SegStudio.Runtime;

/// <summary>An ONNX Runtime package's network (model.onnx), on the execution provider the session options name.</summary>
public sealed class OnnxNetwork : IPatchNetwork
{
    private readonly InferenceSession _session;
    private readonly string _input;
    private readonly string _output;
    private readonly bool _fp16In;

    /// <param name="modelPath">The ONNX file.</param>
    /// <param name="output">The output to read, the recipe's model.output; the first output if the model has no such name.</param>
    /// <param name="options">Session options, for example with a CUDA or DirectML execution provider.</param>
    public OnnxNetwork(string modelPath, string output, SessionOptions? options = null)
    {
        _session = options is null ? new InferenceSession(modelPath) : new InferenceSession(modelPath, options);
        _input = _session.InputMetadata.Keys.First();
        _fp16In = _session.InputMetadata[_input].ElementDataType == TensorElementType.Float16;
        _output = _session.OutputMetadata.ContainsKey(output) ? output : _session.OutputMetadata.Keys.First();
    }

    public float[] Run(float[] patches, int count, int size)
    {
        long[] shape = { count, 3, size, size };
        using var input = _fp16In
            ? OrtValue.CreateTensorValueFromMemory(patches.Select(v => (Float16)v).ToArray(), shape)
            : OrtValue.CreateTensorValueFromMemory(patches, shape);
        using var runOptions = new RunOptions();
        using var outputs = _session.Run(runOptions, new[] { _input }, new[] { input }, new[] { _output });
        var info = outputs[0].GetTensorTypeAndShape();
        if (info.Shape.Length != 4 || info.Shape[0] != count)
            throw new RecipeException($"the model returned [{string.Join(", ", info.Shape)}], not ({count}, classes, h, w)");
        if (info.ElementDataType == TensorElementType.Float16)
            return outputs[0].GetTensorDataAsSpan<Float16>().ToArray().Select(v => (float)v).ToArray();
        return outputs[0].GetTensorDataAsSpan<float>().ToArray();
    }

    public void Dispose() => _session.Dispose();
}
