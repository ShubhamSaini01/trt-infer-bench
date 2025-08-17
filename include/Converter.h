#pragma once
#include <string>
#include <vector>
#include <filesystem>
#include <cstdint>

// TensorRT / ONNX parser
#include <NvInfer.h>
#include <NvInferVersion.h>
#include <NvOnnxParser.h>

namespace trt {

    // ----------------------- Plain data types -----------------------

    enum class Precision { FP32, FP16, INT8 };

    struct ShapeHW {
        int minH{ 640 }, minW{ 640 };
        int optH{ 640 }, optW{ 640 };
        int maxH{ 1280 }, maxW{ 1280 };
        int maxBatch{ 1 };
    };

    struct BuildConfig {
        Precision precision{ Precision::FP16 };
        ShapeHW   shape{};
        std::size_t workspaceMB{ 2048 };   // builder workspace
        bool enableTF32{ true };           // A100+ (won’t hurt on 30-series)
        bool useQAT{ false };              // INT8 via QAT graph (else calibrator)
        std::string tacticCachePath{};   // optional
    };

    struct DeviceInfo {
        std::string gpuName{ "unknown" };
        int sm{ 0 };           // e.g., 86 for 3060 Ti
        int cudaDriver{ 0 };   // optional, for metadata only
        std::string trtVersion =
            std::to_string(NV_TENSORRT_MAJOR) + "." +
            std::to_string(NV_TENSORRT_MINOR) + "." +
            std::to_string(NV_TENSORRT_PATCH);
    };

    struct OnnxInfo {
        int opset{ -1 };
        struct IO { std::string name; nvinfer1::DataType dtype; nvinfer1::Dims dims; };
        std::vector<IO> inputs;
        std::vector<IO> outputs;
    };

    struct EngineMetadata {
        std::string engineKey;     // deterministic key
        std::string onnxHash;      // SHA256 of ONNX bytes
        DeviceInfo  device;
        BuildConfig config;
        ShapeHW     profile;       // min/opt/max actually used
        std::string buildTimeIso8601;
    };

    struct EngineResult {
        std::filesystem::path enginePath;  // <engineKey>.plan
        EngineMetadata        meta;
    };

    // ---------------------------- Converter ----------------------------

    /**
     * Converter: ONNX → TensorRT .plan (serialized engine).
     * Pure build component. No CLI/UX, no inference, no global state.
     */
    class Converter {
    public:
        /**
         * @param logger      Your TensorRT logger (lifetime must outlive build()).
         * @param engineDir   Where to write <engineKey>.plan and <engineKey>.meta.json
         */
        Converter(nvinfer1::ILogger& logger, std::filesystem::path engineDir)
            : mLogger(logger), mEngineDir(std::move(engineDir)) {
        }

        /**
         * Build a TensorRT engine from ONNX and write it atomically.
         *
         * @param onnxPath    Path to .onnx
         * @param cfg         Build knobs (precision, shapes, workspace, etc.)
         * @param dev         Device/TRT info captured into metadata
         * @param calibrator  (Optional) INT8 calibrator (PTQ). Ignored unless cfg.precision==INT8 and !cfg.useQAT
         * @throws std::runtime_error on failure (parser error, build error, IO error)
         */
        EngineResult build(const std::filesystem::path& onnxPath,
            const BuildConfig& cfg,
            const DeviceInfo& dev,
            nvinfer1::IInt8Calibrator* calibrator = nullptr);

        /**
         * Parse ONNX and return opset + IO facts (this is your “real” validity check).
         * Throws on parse failure with detailed logger output.
         */
        static OnnxInfo inspectOnnx(const std::filesystem::path& onnxPath,
            nvinfer1::ILogger& logger);

        /// Compute SHA-256 of ONNX bytes (use a proper SHA256; not std::hash).
        static std::string computeOnnxHash(const std::filesystem::path& onnxPath);

        /// Deterministic engine key from onnxHash + cfg + dev (filename sans extension).
        static std::string computeEngineKey(const std::string& onnxHash,
            const BuildConfig& cfg,
            const DeviceInfo& dev);

    private:
        // ---- helpers (defined in .cpp) ----

        // Create builder/network/config/profile; parse ONNX into network (explicit batch).
        // Returns unique ptrs with proper destroyers; throws on failure.
        struct BuildObjects;
        BuildObjects makeBuildObjects(const std::filesystem::path& onnxPath,
            const BuildConfig& cfg);

        // Configure precision/flags/workspace and attach the optimization profile.
        void configureBuilder(nvinfer1::IBuilder& builder,
            nvinfer1::IBuilderConfig& config,
            nvinfer1::IOptimizationProfile& profile,
            const BuildConfig& cfg) const;

        // Run buildSerializedNetwork → IHostMemory (engine bytes).
        nvinfer1::IHostMemory* buildSerialized(nvinfer1::IBuilder& builder,
            nvinfer1::INetworkDefinition& network,
            nvinfer1::IBuilderConfig& config) const;

        // Atomic write: .tmp → fsync → rename; also write <key>.meta.json
        void writeEngineAtomically(const std::string& engineKey,
            const void* bytes, std::size_t numBytes,
            const EngineMetadata& meta) const;

        // Simple per-engine lock to avoid concurrent double builds
        class LockGuard;
        LockGuard acquireBuildLock(const std::string& engineKey) const;

    private:
        nvinfer1::ILogger& mLogger;
        std::filesystem::path mEngineDir;
    };

} // namespace trt

