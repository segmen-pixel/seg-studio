// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

using System.Runtime.InteropServices;
using static SegStudio.Runtime.OpenVino.Native;

namespace SegStudio.Runtime.OpenVino;

/// <summary>
/// A counting package's network (model.xml and model.bin), compiled for one device. One view per inference, as
/// the results tab runs them. One inference request: use one network per thread.
/// </summary>
public sealed unsafe class OpenVinoInstanceNetwork : IInstanceNetwork
{
    private IntPtr _core, _compiled, _request, _input;
    private readonly float[] _buffer;
    private readonly byte[][] _outputs;
    private readonly int[] _sizes;

    /// <summary>The device the network was compiled for.</summary>
    public string Device { get; }

    /// <param name="modelPath">The package's model.xml; model.bin is read from beside it.</param>
    /// <param name="recipe">The package's recipe: the input size and the outputs' names and sizes.</param>
    /// <param name="device">"CPU", "GPU", "NPU", "AUTO" or any device OpenVINO lists.</param>
    /// <param name="properties">
    /// Compile properties, at most four. Left out, a CPU or GPU is asked for single-precision arithmetic
    /// (INFERENCE_PRECISION_HINT=f32), as the results tab computes; pass an empty one for the device's default.
    /// </param>
    public OpenVinoInstanceNetwork(string modelPath, InstanceRecipe recipe, string device = "CPU",
                                   IReadOnlyDictionary<string, string>? properties = null)
    {
        Init();
        Device = device;
        int s = recipe.Model.InputSize, q = recipe.Model.NumQueries, m = recipe.Model.MaskSize;
        var o = recipe.Model.Outputs;
        _outputs = new[] { Utf8(o.Boxes), Utf8(o.Logits), Utf8(o.Masks) };
        _sizes = new[] { q * 4, q * recipe.Model.NumLabelColumns, q * m * m };
        properties ??= device.Split('.')[0] is "CPU" or "GPU"
            ? new Dictionary<string, string> { ["INFERENCE_PRECISION_HINT"] = "f32" }
            : new Dictionary<string, string>();
        long[] dims = { 1, 3, s, s };
        try
        {
            Check(ov_core_create(out _core), "to start");
            IntPtr model = OpenVinoModels.Read(_core, modelPath);
            try { _compiled = OpenVinoModels.Compile(_core, model, Device, properties); }
            finally { ov_model_free(model); }
            Check(ov_compiled_model_input(_compiled, out IntPtr port), "to find the input");
            int elementType;
            try { Check(ov_port_get_element_type(port, out elementType), "to read the input's type"); }
            finally { ov_output_const_port_free(port); }
            Check(ov_compiled_model_create_infer_request(_compiled, out _request), "to make a request");
            _buffer = GC.AllocateArray<float>(3 * s * s, pinned: true);
            fixed (long* d = dims)
            fixed (float* b = _buffer)
            {
                var shape = new Shape { Rank = 4, Dims = d };
                Check(ov_tensor_create_from_host_ptr(elementType, shape, b, out _input), "to make the input");
            }
            Check(ov_tensor_get_byte_size(_input, out nuint bytes), "to size the input");
            if (bytes != (nuint)(_buffer.Length * sizeof(float)))
                throw new OpenVinoException("the model's input is not one float32 view of the recipe's size");
            Check(ov_infer_request_set_input_tensor_by_index(_request, 0, _input), "to set the input");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public (float[] Boxes, float[] Logits, float[] Masks) Run(float[] input)
    {
        if (input.Length != _buffer.Length)
            throw new ArgumentException($"expected {_buffer.Length} input values, got {input.Length}");
        Array.Copy(input, _buffer, input.Length);
        Check(ov_infer_request_infer(_request), "to infer");
        var result = new float[3][];
        for (int i = 0; i < 3; i++)
        {
            IntPtr output;
            fixed (byte* name = _outputs[i])
                Check(ov_infer_request_get_tensor(_request, name, out output), "to find an output");
            try
            {
                Check(ov_tensor_get_byte_size(output, out nuint bytes), "to size an output");
                if (bytes != (nuint)(_sizes[i] * sizeof(float)))
                    throw new RecipeException($"an output holds {bytes} bytes, not {_sizes[i]} float32 values");
                Check(ov_tensor_data(output, out void* data), "to read an output");
                result[i] = new ReadOnlySpan<float>(data, _sizes[i]).ToArray();
            }
            finally { ov_tensor_free(output); }
        }
        return (result[0], result[1], result[2]);
    }

    public void Dispose()
    {
        if (_input != IntPtr.Zero) { ov_tensor_free(_input); _input = IntPtr.Zero; }
        if (_request != IntPtr.Zero) { ov_infer_request_free(_request); _request = IntPtr.Zero; }
        if (_compiled != IntPtr.Zero) { ov_compiled_model_free(_compiled); _compiled = IntPtr.Zero; }
        if (_core != IntPtr.Zero) { ov_core_free(_core); _core = IntPtr.Zero; }
    }
}

/// <summary>Opens an OpenVINO counting package as an <see cref="InstanceSegmenter"/>.</summary>
/// <example>
/// <code>
/// using var seg = OpenVinoInstanceSegmenter.Open("my_counting_model", device: "CPU");
/// var result = seg.Predict(image);
/// </code>
/// </example>
public static class OpenVinoInstanceSegmenter
{
    /// <param name="package">The package folder, or the path of its inference_recipe.json.</param>
    /// <param name="device">"CPU", "GPU", "NPU", "AUTO" or any device OpenVINO lists.</param>
    /// <param name="properties">Compile properties; see <see cref="OpenVinoInstanceNetwork"/>.</param>
    public static InstanceSegmenter Open(string package, string device = "CPU",
                                         IReadOnlyDictionary<string, string>? properties = null) =>
        new(package, (modelPath, recipe) => recipe.Model.Format == "openvino"
            ? new OpenVinoInstanceNetwork(modelPath, recipe, device, properties)
            : throw new RecipeException($"this is a {recipe.Model.Format} package, not an OpenVINO one"));
}
