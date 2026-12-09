// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Segmen-Pixel and Seg-Studio contributors
using System.Reflection;
using System.Runtime.InteropServices;

namespace SegStudio.Runtime.OpenVino;

/// <summary>
/// OpenVINO's C API (openvino/c/openvino.h), the calls this runtime makes. Status codes are 0 for success.
/// Element types are passed through as the library reports them, never as numbers written here: the
/// enum's values moved between OpenVINO releases.
/// </summary>
internal static unsafe class Native
{
    internal const string Lib = "openvino_c";

    static Native() => NativeLibrary.SetDllImportResolver(typeof(Native).Assembly, Resolve);

    /// <summary>Runs the static constructor, which registers the resolver, before the first call.</summary>
    internal static void Init() { }

    private static IntPtr Resolve(string name, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (name != Lib || OpenVinoLibrary.Path is not { } configured) return IntPtr.Zero;
        foreach (var candidate in Candidates(configured))
            if (File.Exists(candidate)) return NativeLibrary.Load(candidate);
        throw new DllNotFoundException($"no OpenVINO C library (openvino_c) at {configured}");
    }

    private static IEnumerable<string> Candidates(string configured)
    {
        if (File.Exists(configured))
        {
            yield return configured;
            yield break;
        }
        if (!Directory.Exists(configured)) yield break;
        yield return Path.Combine(configured, "openvino_c.dll");
        yield return Path.Combine(configured, "libopenvino_c.so");
        yield return Path.Combine(configured, "libopenvino_c.dylib");
        // The Python wheel's libraries carry the release in the name (libopenvino_c.2641.dylib).
        foreach (var f in Directory.EnumerateFiles(configured, "libopenvino_c.*").OrderBy(f => f.Length))
            yield return f;
    }

    /// <summary>
    /// ov_core_compile_model takes the properties as C varargs. On every ABI but Apple's arm64 one, varargs
    /// travel where fixed arguments do, so a fixed signature with spare arguments calls it correctly. Apple's
    /// arm64 ABI puts every vararg on the stack: three spare arguments fill the last registers first.
    /// </summary>
    internal static bool AppleArm64 => (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS() || OperatingSystem.IsMacCatalyst())
                                       && RuntimeInformation.ProcessArchitecture == Architecture.Arm64;

    [StructLayout(LayoutKind.Sequential)]
    internal struct Version
    {
        public IntPtr BuildNumber;
        public IntPtr Description;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct Dimension
    {
        public long Min;
        public long Max;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct PartialShape
    {
        public Dimension Rank;
        public Dimension* Dims;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct Shape
    {
        public long Rank;
        public long* Dims;
    }

    [DllImport(Lib)] internal static extern int ov_get_openvino_version(out Version version);
    [DllImport(Lib)] internal static extern void ov_version_free(ref Version version);
    [DllImport(Lib)] internal static extern IntPtr ov_get_last_err_msg();
    [DllImport(Lib)] internal static extern IntPtr ov_get_error_info(int status);

    [DllImport(Lib)] internal static extern int ov_core_create(out IntPtr core);
    [DllImport(Lib)] internal static extern void ov_core_free(IntPtr core);
    [DllImport(Lib)] internal static extern int ov_core_read_model(IntPtr core, byte* modelPath, byte* binPath, out IntPtr model);
    [DllImport(Lib)] internal static extern int ov_core_read_model_unicode(IntPtr core, char* modelPath, char* binPath, out IntPtr model);

    [DllImport(Lib, EntryPoint = "ov_core_compile_model")]
    internal static extern int ov_core_compile_model(IntPtr core, IntPtr model, byte* device, nuint propertyArgsSize,
        out IntPtr compiled, IntPtr a0, IntPtr a1, IntPtr a2, IntPtr a3, IntPtr a4, IntPtr a5, IntPtr a6, IntPtr a7);

    [DllImport(Lib, EntryPoint = "ov_core_compile_model")]
    internal static extern int ov_core_compile_model_apple_arm64(IntPtr core, IntPtr model, byte* device, nuint propertyArgsSize,
        out IntPtr compiled, IntPtr spare5, IntPtr spare6, IntPtr spare7,
        IntPtr a0, IntPtr a1, IntPtr a2, IntPtr a3, IntPtr a4, IntPtr a5, IntPtr a6, IntPtr a7);

    [DllImport(Lib)] internal static extern void ov_model_free(IntPtr model);
    [DllImport(Lib)] internal static extern int ov_model_reshape_single_input(IntPtr model, PartialShape shape);
    [DllImport(Lib)] internal static extern int ov_partial_shape_create_static(long rank, long* dims, out PartialShape shape);
    [DllImport(Lib)] internal static extern void ov_partial_shape_free(ref PartialShape shape);

    [DllImport(Lib)] internal static extern int ov_compiled_model_input(IntPtr compiled, out IntPtr port);
    [DllImport(Lib)] internal static extern int ov_compiled_model_create_infer_request(IntPtr compiled, out IntPtr request);
    [DllImport(Lib)] internal static extern void ov_compiled_model_free(IntPtr compiled);
    [DllImport(Lib)] internal static extern int ov_port_get_element_type(IntPtr port, out int type);
    [DllImport(Lib)] internal static extern void ov_output_const_port_free(IntPtr port);

    [DllImport(Lib)] internal static extern int ov_tensor_create_from_host_ptr(int type, Shape shape, void* host, out IntPtr tensor);
    [DllImport(Lib)] internal static extern int ov_tensor_get_element_type(IntPtr tensor, out int type);
    [DllImport(Lib)] internal static extern int ov_tensor_get_byte_size(IntPtr tensor, out nuint size);
    [DllImport(Lib)] internal static extern int ov_tensor_data(IntPtr tensor, out void* data);
    [DllImport(Lib)] internal static extern void ov_tensor_free(IntPtr tensor);

    [DllImport(Lib)] internal static extern int ov_infer_request_set_input_tensor_by_index(IntPtr request, nuint index, IntPtr tensor);
    [DllImport(Lib)] internal static extern int ov_infer_request_get_tensor(IntPtr request, byte* name, out IntPtr tensor);
    [DllImport(Lib)] internal static extern int ov_infer_request_infer(IntPtr request);
    [DllImport(Lib)] internal static extern void ov_infer_request_free(IntPtr request);

    /// <summary>Throw with OpenVINO's own message if <paramref name="status"/> is not success.</summary>
    internal static void Check(int status, string what)
    {
        if (status == 0) return;
        string? detail = null;
        try { detail = Marshal.PtrToStringUTF8(ov_get_last_err_msg()); }
        catch (EntryPointNotFoundException) { }
        if (string.IsNullOrWhiteSpace(detail))
        {
            try { detail = Marshal.PtrToStringUTF8(ov_get_error_info(status)); }
            catch (EntryPointNotFoundException) { }
        }
        throw new OpenVinoException($"OpenVINO failed {what} (status {status}): {detail?.Trim()}");
    }

    internal static byte[] Utf8(string s) => System.Text.Encoding.UTF8.GetBytes(s + "\0");
}

/// <summary>OpenVINO refused a call; the message is OpenVINO's.</summary>
public sealed class OpenVinoException : Exception
{
    public OpenVinoException(string message) : base(message) { }
}
