// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
using System.Runtime.InteropServices;
using static SegStudio.Runtime.OpenVino.Native;

namespace SegStudio.Runtime.OpenVino;

/// <summary>
/// An OpenVINO package's network (model.xml and model.bin), compiled for one device. The model is compiled
/// for a fixed batch, since an NPU takes static shapes only; a short batch is padded and its padding dropped.
/// One inference request: use one network per thread.
/// </summary>
public sealed unsafe class OpenVinoNetwork : IPatchNetwork
{
    private IntPtr _core, _compiled, _request, _input;
    private readonly float[] _buffer;
    private readonly byte[] _output;
    private readonly int _patch, _batch, _outPerPatch, _elementType;

    /// <summary>The device the network was compiled for.</summary>
    public string Device { get; }

    /// <summary>Patches per inference, fixed when the network is compiled.</summary>
    public int Batch => _batch;

    /// <param name="modelPath">The package's model.xml; model.bin is read from beside it.</param>
    /// <param name="recipe">The package's recipe: the patch size, the classes and the output's name.</param>
    /// <param name="device">"CPU", "GPU", "NPU", "AUTO" or any device OpenVINO lists.</param>
    /// <param name="properties">
    /// Compile properties, at most four. Left out, a CPU or GPU is asked for single-precision arithmetic
    /// (INFERENCE_PRECISION_HINT=f32), which the results tab uses; pass an empty one for the device's default.
    /// </param>
    /// <param name="batch">Patches per inference.</param>
    public OpenVinoNetwork(string modelPath, InferenceRecipe recipe, string device = "CPU",
                           IReadOnlyDictionary<string, string>? properties = null, int batch = 8)
    {
        Init();
        Device = device;
        _patch = recipe.SlidingWindow.PatchSize;
        _batch = Math.Max(1, batch);
        int patchOut = _patch / recipe.Model.OutputStride;
        _outPerPatch = recipe.Model.NumClasses * patchOut * patchOut;
        _output = Utf8(recipe.Model.Output);
        properties ??= device.Split('.')[0] is "CPU" or "GPU"
            ? new Dictionary<string, string> { ["INFERENCE_PRECISION_HINT"] = "f32" }
            : new Dictionary<string, string>();
        long[] dims = { _batch, 3, _patch, _patch };
        try
        {
            Check(ov_core_create(out _core), "to start");
            IntPtr model = OpenVinoModels.Read(_core, modelPath);
            try
            {
                fixed (long* d = dims)
                {
                    Check(ov_partial_shape_create_static(4, d, out var shape), "to make a shape");
                    try { Check(ov_model_reshape_single_input(model, shape), "to fix the batch"); }
                    finally { ov_partial_shape_free(ref shape); }
                }
                _compiled = OpenVinoModels.Compile(_core, model, Device, properties);
            }
            finally { ov_model_free(model); }

            Check(ov_compiled_model_input(_compiled, out IntPtr port), "to find the input");
            try { Check(ov_port_get_element_type(port, out _elementType), "to read the input's type"); }
            finally { ov_output_const_port_free(port); }
            Check(ov_compiled_model_create_infer_request(_compiled, out _request), "to make a request");

            // One pinned input buffer for the network's life: the request keeps pointing at it.
            _buffer = GC.AllocateArray<float>(_batch * 3 * _patch * _patch, pinned: true);
            fixed (long* d = dims)
            fixed (float* b = _buffer)
            {
                var shape = new Shape { Rank = 4, Dims = d };
                Check(ov_tensor_create_from_host_ptr(_elementType, shape, b, out _input), "to make the input");
            }
            Check(ov_tensor_get_byte_size(_input, out nuint bytes), "to size the input");
            if (bytes != (nuint)(_buffer.Length * sizeof(float)))
                throw new OpenVinoException("the model's input is not float32");
            Check(ov_infer_request_set_input_tensor_by_index(_request, 0, _input), "to set the input");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public float[] Run(float[] patches, int count, int size)
    {
        if (size != _patch)
            throw new ArgumentException($"the network was compiled for {_patch}-pixel patches, not {size}");
        int inPerPatch = 3 * _patch * _patch;
        var logits = new float[count * _outPerPatch];
        for (int start = 0; start < count; start += _batch)
        {
            int n = Math.Min(_batch, count - start);
            Array.Copy(patches, start * inPerPatch, _buffer, 0, n * inPerPatch);
            if (n < _batch) Array.Clear(_buffer, n * inPerPatch, (_batch - n) * inPerPatch);
            Check(ov_infer_request_infer(_request), "to infer");
            IntPtr output;
            fixed (byte* name = _output)
                Check(ov_infer_request_get_tensor(_request, name, out output), "to find the output");
            try
            {
                Check(ov_tensor_get_element_type(output, out int type), "to read the output's type");
                Check(ov_tensor_get_byte_size(output, out nuint bytes), "to size the output");
                if (type != _elementType || bytes != (nuint)(_batch * _outPerPatch * sizeof(float)))
                    throw new RecipeException($"the model returned {bytes} bytes for {_batch} patches, "
                                              + $"not {_batch} x {_outPerPatch} float32 logits");
                Check(ov_tensor_data(output, out void* data), "to read the output");
                new ReadOnlySpan<float>(data, n * _outPerPatch).CopyTo(logits.AsSpan(start * _outPerPatch));
            }
            finally { ov_tensor_free(output); }
        }
        return logits;
    }

    public void Dispose()
    {
        if (_input != IntPtr.Zero) { ov_tensor_free(_input); _input = IntPtr.Zero; }
        if (_request != IntPtr.Zero) { ov_infer_request_free(_request); _request = IntPtr.Zero; }
        if (_compiled != IntPtr.Zero) { ov_compiled_model_free(_compiled); _compiled = IntPtr.Zero; }
        if (_core != IntPtr.Zero) { ov_core_free(_core); _core = IntPtr.Zero; }
    }
}
