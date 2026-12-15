// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors

using System.Runtime.InteropServices;
using static SegStudio.Runtime.OpenVino.Native;

namespace SegStudio.Runtime.OpenVino;

/// <summary>Reading and compiling an OpenVINO model: one way for the segmentation and the counting network.</summary>
internal static unsafe class OpenVinoModels
{
    /// <summary>model.xml and the model.bin beside it, read by <paramref name="core"/>.</summary>
    public static IntPtr Read(IntPtr core, string modelPath)
    {
        string xml = Path.GetFullPath(modelPath);
        string bin = Path.ChangeExtension(xml, ".bin");
        IntPtr model;
        if (OperatingSystem.IsWindows())
        {
            // Wide paths, for folders named in any language.
            try
            {
                fixed (char* x = xml + "\0")
                fixed (char* b = bin + "\0")
                    Check(ov_core_read_model_unicode(core, x, b, out model), $"to read {xml}");
                return model;
            }
            catch (EntryPointNotFoundException) { }
        }
        fixed (byte* x = Utf8(xml))
        fixed (byte* b = Utf8(bin))
            Check(ov_core_read_model(core, x, b, out model), $"to read {xml}");
        return model;
    }

    /// <summary>The model compiled for <paramref name="device"/> with at most four properties.</summary>
    public static IntPtr Compile(IntPtr core, IntPtr model, string device, IReadOnlyDictionary<string, string> properties)
    {
        if (properties.Count > 4)
            throw new ArgumentException("at most four compile properties", nameof(properties));
        var args = new IntPtr[8];
        int n = 0;
        try
        {
            foreach (var (key, value) in properties)
            {
                args[n++] = Marshal.StringToCoTaskMemUTF8(key);
                args[n++] = Marshal.StringToCoTaskMemUTF8(value);
            }
            IntPtr compiled;
            fixed (byte* name = Utf8(device))
            {
                int status = AppleArm64
                    ? ov_core_compile_model_apple_arm64(core, model, name, (nuint)n, out compiled, 0, 0, 0,
                        args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7])
                    : ov_core_compile_model(core, model, name, (nuint)n, out compiled,
                        args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7]);
                Check(status, $"to compile for {device}");
            }
            return compiled;
        }
        finally
        {
            for (int i = 0; i < n; i++) Marshal.FreeCoTaskMem(args[i]);
        }
    }
}
