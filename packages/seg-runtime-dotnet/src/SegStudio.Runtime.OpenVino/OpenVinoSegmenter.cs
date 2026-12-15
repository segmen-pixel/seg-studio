// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
using System.Runtime.InteropServices;
using static SegStudio.Runtime.OpenVino.Native;

namespace SegStudio.Runtime.OpenVino;

/// <summary>Where the OpenVINO runtime is, and which one it is.</summary>
public static class OpenVinoLibrary
{
    /// <summary>
    /// The OpenVINO C library (openvino_c.dll, libopenvino_c.so, libopenvino_c.*.dylib) or the folder that
    /// holds it, with OpenVINO's other libraries beside it. Left null, the system's search finds it: the
    /// application's folder, PATH, LD_LIBRARY_PATH. Set it before the first OpenVINO call.
    /// </summary>
    public static string? Path { get; set; }

    /// <summary>The OpenVINO runtime's build number, for example "2026.4.1-22982-...".</summary>
    public static string Version
    {
        get
        {
            Init();
            Check(ov_get_openvino_version(out var version), "to report its version");
            try { return Marshal.PtrToStringUTF8(version.BuildNumber) ?? ""; }
            finally { ov_version_free(ref version); }
        }
    }

    /// <summary>Whether the OpenVINO runtime can be loaded; if not, why.</summary>
    public static bool IsAvailable(out string? reason)
    {
        try
        {
            _ = Version;
            reason = null;
            return true;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException or OpenVinoException)
        {
            reason = e.Message;
            return false;
        }
    }
}

/// <summary>Opens an OpenVINO package as a <see cref="Segmenter"/>.</summary>
/// <example>
/// <code>
/// using var seg = OpenVinoSegmenter.Open("my_model", device: "CPU");   // the unzipped package folder
/// var result = seg.Predict(image);
/// </code>
/// </example>
public static class OpenVinoSegmenter
{
    /// <param name="package">The package folder, or the path of its inference_recipe.json.</param>
    /// <param name="device">"CPU", "GPU", "NPU", "AUTO" or any device OpenVINO lists.</param>
    /// <param name="properties">Compile properties; see <see cref="OpenVinoNetwork"/>.</param>
    /// <param name="batch">Patches per inference, fixed at compile time.</param>
    public static Segmenter Open(string package, string device = "CPU",
                                 IReadOnlyDictionary<string, string>? properties = null, int batch = 8)
        => new(package, (modelPath, recipe) => recipe.Model.Format == "openvino"
            ? new OpenVinoNetwork(modelPath, recipe, device, properties, batch)
            : throw new RecipeException($"this is a {recipe.Model.Format} package, not an OpenVINO one"));
}
