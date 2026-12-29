package com.gilt.engine

/**
 * Synchronous file API. Call off the UI thread. Keep this class and its native
 * method names when shrinking. Paths are filesystem paths, not content URIs.
 *
 * Plan responses contain status, error, required, remaining, decode, render,
 * encode, fft (byte counts are Long), flags and stage (1 decode, 2 render,
 * 3 encode). Routes: 0 develop, 1 viewfinder, 2 archived, 3 native decode,
 * 4 texture preflight. TIFF supports routes 0..2 only. Before RAW decode
 * check route 3 against current headroom, then check the full plan's required.
 *
 * Render responses contain status (0 OK, 1 invalid/IO, 2 decode/color,
 * 3 memory), nullable meteredEv, width, height and error. A memory failure
 * includes availableMemoryBytes, remaining, flags and fft. Use an existing
 * private cacheDir.absolutePath and a positive budget for remaining work
 * after framing. This post-decode check cannot protect the initial RAW decode.
 *
 * inputFormat: 0 RAW, 1 tagged raster, 2 linear sRGB RGBA32F, 3 externally
 * developed RAW in linear sRGB. Linear files start with width and height
 * (little-endian u32), then top-down little-endian RGBA floats. Both aspects
 * may be zero for preframed linear input. maxLongEdge 0 preserves size.
 * Use "" for direct film scan, "{}" for defaults and Double.NaN to meter.
 * linearOutput=false writes JPEG. Export/write infer the codec from the path.
 */
object SpektraNative {
    init {
        System.loadLibrary("spektrafilm_android")
    }

    @JvmStatic external fun nativeHasLensCalibration(path: String): Int

    /**
     * 33³ RGBA16F, 287496 little-endian bytes, R fastest. Use "{}" for defaults.
     * Both GLP calls throw RuntimeException for invalid profiles or slider keys/types.
     * Finite UI values are clamped to each slider's range.
     */
    @JvmStatic external fun nativeCompileGlpLut(profileJson: String, slidersJson: String): ByteArray?

    /** Resolved GLP space object including 1.0 defaults and monochrome overrides. */
    @JvmStatic external fun nativeResolveGlpSpace(profileJson: String, slidersJson: String): String

    @JvmStatic external fun nativePlanMemory(
        film: String, printStock: String, runtimeJson: String,
        sourceWidth: Int, sourceHeight: Int, width: Int, height: Int,
        outputWidth: Int, outputHeight: Int, route: Int, bits: Int,
        strength: Float, grain: Float, halation: Float,
    ): String

    @JvmStatic external fun nativePlanTiffMemory(
        film: String, printStock: String, runtimeJson: String,
        sourceWidth: Int, sourceHeight: Int, width: Int, height: Int,
        outputWidth: Int, outputHeight: Int, route: Int, bits: Int,
        strength: Float, grain: Float, halation: Float,
    ): String

    @JvmStatic external fun nativeRenderFilmFile(
        inputPath: String, outputPath: String, dataDir: String,
        film: String, printStock: String, runtimeJson: String,
        scratchDir: String, availableMemoryBytes: Long,
        inputFormat: Int, maxLongEdge: Int, videoAspect: Double, previewAspect: Double,
        strength: Float, grain: Float, halation: Float, nativeRawBaselineEv: Float,
        grainSeed: Int, lockedEv: Double, linearOutput: Boolean,
    ): String

    @JvmStatic external fun nativeRenderTrialFile(
        inputPath: String, outputPath: String, dataDir: String,
        film: String, printStock: String, runtimeJson: String,
        scratchDir: String, availableMemoryBytes: Long,
        inputFormat: Int, maxLongEdge: Int, videoAspect: Double, previewAspect: Double,
        strength: Float, grain: Float, halation: Float, nativeRawBaselineEv: Float,
        grainSeed: Int, lockedEv: Double, linearOutput: Boolean,
    ): String

    @JvmStatic external fun nativeRenderExportFile(
        inputPath: String, outputPath: String, dataDir: String,
        film: String, printStock: String, runtimeJson: String,
        scratchDir: String, availableMemoryBytes: Long,
        inputFormat: Int, maxLongEdge: Int, videoAspect: Double, previewAspect: Double,
        strength: Float, grain: Float, halation: Float, nativeRawBaselineEv: Float,
        grainSeed: Int, lockedEv: Double, depth: Int, space: String, encoded: Boolean,
    ): String

    /** Reads linear RGBA32F. Returns JSON with status and nullable error. */
    @JvmStatic external fun nativeWritePhotoFile(
        inputPath: String, outputPath: String, depth: Int, space: String, encoded: Boolean,
    ): String

    @JvmStatic external fun nativeReleaseCaches()
}
