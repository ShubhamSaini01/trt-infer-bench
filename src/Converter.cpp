// src/Converter.cpp
#include "Converter.h"

#include <NvInferVersion.h>   // ensure NV_TENSORRT_MAJOR is visible
#include <signal.h>           // kill()
#include <fcntl.h>            // open()
#include <unistd.h>           // close(), unlink(), fsync()
#include <sys/stat.h>
#include <sys/types.h>

#include <fstream>
#include <sstream>
#include <chrono>
#include <iomanip>
#include <stdexcept>
#include <system_error>
#include <cstring>
#include <cstdio>
#include <cerrno>
#include <thread>

using nvinfer1::IBuilder;
using nvinfer1::INetworkDefinition;
using nvinfer1::IBuilderConfig;
using nvinfer1::IOptimizationProfile;
using nvinfer1::IHostMemory;
using nvinfer1::NetworkDefinitionCreationFlag;

namespace trt {

// ------------------- local helpers & RAII -------------------
namespace {

#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR >= 10)
template <typename T>
struct TrtDeleter { void operator()(T* p) const noexcept { delete p; } };
#else
template <typename T>
struct TrtDeleter { void operator()(T* p) const noexcept { if (p) p->destroy(); } };
#endif

template <typename T>
using trt_unique = std::unique_ptr<T, TrtDeleter<T>>;

static std::string now_iso8601() {
    using clock = std::chrono::system_clock;
    auto t = clock::to_time_t(clock::now());
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[64];
    std::strftime(buf, sizeof(buf), "%FT%TZ", &tm);
    return buf;
}

static std::string to_string(Precision p) {
    switch (p) {
        case Precision::FP32: return "fp32";
        case Precision::FP16: return "fp16";
        case Precision::INT8: return "int8";
    }
    return "fp32";
}

static bool pid_alive(pid_t pid) {
    if (pid <= 1) return false;
    return (::kill(pid, 0) == 0) || (errno == EPERM);
}

static bool is_stale_lock(const std::filesystem::path& p) {
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return true;
    char buf[64] = {0};
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return true;
    long val = 0;
    try { val = std::stol(std::string(buf)); }
    catch (...) { return true; }
    return !pid_alive(static_cast<pid_t>(val));
}

} // namespace

// ------------------- BuildObjects & LockGuard -------------------
struct Converter::BuildObjects {
    trt_unique<IBuilder>             builder;
    trt_unique<INetworkDefinition>   network;
    trt_unique<IBuilderConfig>       config;
    //trt_unique<IOptimizationProfile> profile;
    std::unique_ptr<nvonnxparser::IParser, TrtDeleter<nvonnxparser::IParser>> parser;
    nvinfer1::IOptimizationProfile*  profile{nullptr};
};

class Converter::LockGuard {
public:
    LockGuard(const std::filesystem::path& lockPath,
              std::chrono::milliseconds timeout = std::chrono::seconds(60),
              std::chrono::milliseconds poll = std::chrono::milliseconds(200))
    : mPath(lockPath)
    {
        std::filesystem::create_directories(mPath.parent_path());
        const auto deadline = std::chrono::steady_clock::now() + timeout;

        while (true) {
            mFd = ::open(mPath.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
            if (mFd >= 0) {
                const std::string pid = std::to_string(::getpid()) + "\n";
                (void)::write(mFd, pid.data(), pid.size());
                (void)::fsync(mFd);
                mOwned = true;
                break;
            }
            if (errno == EEXIST) {
                if (is_stale_lock(mPath)) {
                    (void)::unlink(mPath.c_str());
                } else {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        throw std::runtime_error("Timeout acquiring engine build lock: " + mPath.string());
                    }
                    std::this_thread::sleep_for(poll);
                }
                continue;
            }
            throw std::runtime_error("Failed to create lock file " + mPath.string() + " : " + std::string(std::strerror(errno)));
        }
    }

    ~LockGuard() {
        if (mFd >= 0) ::close(mFd);
        if (mOwned)   ::unlink(mPath.c_str());
    }

    LockGuard(const LockGuard&) = delete;
    LockGuard& operator=(const LockGuard&) = delete;

    LockGuard(LockGuard&& o) noexcept {
        mPath  = std::move(o.mPath);
        mFd    = o.mFd;     o.mFd = -1;
        mOwned = o.mOwned;  o.mOwned = false;
    }
    LockGuard& operator=(LockGuard&& o) noexcept {
        if (this == &o) return *this;
        if (mFd >= 0) ::close(mFd);
        if (mOwned)   ::unlink(mPath.c_str());
        mPath  = std::move(o.mPath);
        mFd    = o.mFd;     o.mFd = -1;
        mOwned = o.mOwned;  o.mOwned = false;
        return *this;
    }

private:
    std::filesystem::path mPath;
    int  mFd{-1};
    bool mOwned{false};
};

// ------------------- statics -------------------
OnnxInfo Converter::inspectOnnx(const std::filesystem::path& onnxPath, nvinfer1::ILogger& logger) {
    trt_unique<IBuilder> builder{ nvinfer1::createInferBuilder(logger) };
    if (!builder) throw std::runtime_error("createInferBuilder failed");

    const uint32_t flags = 1u << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    trt_unique<INetworkDefinition> network{ builder->createNetworkV2(flags) };
    if (!network) throw std::runtime_error("createNetworkV2 failed");

    std::unique_ptr<nvonnxparser::IParser, TrtDeleter<nvonnxparser::IParser>> parser{
        nvonnxparser::createParser(*network, logger)
    };
    if (!parser) throw std::runtime_error("createParser failed");

    if (!parser->parseFromFile(onnxPath.string().c_str(),
                               static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        throw std::runtime_error("ONNX parse failed; see logger for details");
    }

    OnnxInfo info{};
#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR >= 9)
    // Some versions: parser->getModelOpset() exists; if not, leave -1.
    // info.opset = parser->getModelOpset();
    info.opset = -1;
#else
    info.opset = -1;
#endif

    for (int i = 0; i < network->getNbInputs(); ++i) {
        auto* t = network->getInput(i);
        info.inputs.push_back({ t->getName(), t->getType(), t->getDimensions() });
    }
    for (int i = 0; i < network->getNbOutputs(); ++i) {
        auto* t = network->getOutput(i);
        info.outputs.push_back({ t->getName(), t->getType(), t->getDimensions() });
    }
    return info;
}
std::string Converter::computeOnnxHash(const std::filesystem::path& onnxPath) {
    std::ifstream is(onnxPath, std::ios::binary);
    if (!is) throw std::runtime_error("computeOnnxHash: cannot open " + onnxPath.string());

    const uint64_t FNV_OFFSET = 1469598103934665603ull;
    const uint64_t FNV_PRIME  = 1099511628211ull;
    uint64_t h = FNV_OFFSET;

    char buf[1 << 15];
    while (is) {
        is.read(buf, sizeof(buf));
        std::streamsize n = is.gcount();
        for (std::streamsize i = 0; i < n; ++i) {
            h ^= static_cast<unsigned char>(buf[i]);
            h *= FNV_PRIME;
        }
    }

    std::ostringstream os;
    os << std::hex << std::nouppercase << h;
    return os.str();
}

std::string Converter::computeEngineKey(const std::string& onnxHash,
                                        const BuildConfig& cfg,
                                        const DeviceInfo&  dev) {
    std::ostringstream os;
    os << onnxHash
       << "__trt" << dev.trtVersion
       << "__sm"  << dev.sm
       << "__"    << to_string(cfg.precision)
       << "__dyn" << cfg.shape.optW << "x" << cfg.shape.optH
       << "__bs"  << cfg.shape.maxBatch;
    return os.str();
}

// ------------------- private helpers -------------------
Converter::BuildObjects Converter::makeBuildObjects(const std::filesystem::path& onnxPath,
                                                    const BuildConfig& cfg) {
    BuildObjects o{};

    o.builder.reset(nvinfer1::createInferBuilder(mLogger));
    if (!o.builder) throw std::runtime_error("createInferBuilder failed");

    const uint32_t flags = 1u << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    o.network.reset(o.builder->createNetworkV2(flags));
    if (!o.network) throw std::runtime_error("createNetworkV2 failed");

    o.config.reset(o.builder->createBuilderConfig());
    if (!o.config) throw std::runtime_error("createBuilderConfig failed");

    o.parser.reset(nvonnxparser::createParser(*o.network, mLogger));
    if (!o.parser) throw std::runtime_error("createParser failed");

    if (!o.parser->parseFromFile(onnxPath.string().c_str(),
                                 static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        throw std::runtime_error("ONNX parse failed; see logger output");
    }

    // Single-input profile (CHW; explicit batch)
    //o.profile.reset(o.builder->createOptimizationProfile());
    //if (!o.profile) throw std::runtime_error("createOptimizationProfile failed");

    o.profile = o.builder->createOptimizationProfile();
    if (!o.profile) throw std::runtime_error("createOptimizationProfile failed");
    auto* input = o.network->getInput(0);
    if (!input) throw std::runtime_error("network has no inputs");
    auto dims = input->getDimensions();
    if (dims.nbDims != 3 && dims.nbDims != 4) {
 	   throw std::runtime_error("expected CHW or NCHW input; got nbDims=" + std::to_string(dims.nbDims));
    }
    nvinfer1::Dims minD = dims, optD = dims, maxD = dims;

// Identify indices for H/W (and N if present)
   int idxN = (dims.nbDims == 4) ? 0 : -1;

int idxC = (dims.nbDims == 4) ? 1 : 0;
int idxH = (dims.nbDims == 4) ? 2 : 1;
int idxW = (dims.nbDims == 4) ? 3 : 2;

// Force batch to 1 for this build (you can make it dynamic later)
if (idxN >= 0) { minD.d[idxN] = 1; optD.d[idxN] = 1; maxD.d[idxN] = 1; }

// Do NOT touch C; only set H/W
minD.d[idxH] = cfg.shape.minH;  minD.d[idxW] = cfg.shape.minW;
optD.d[idxH] = cfg.shape.optH;  optD.d[idxW] = cfg.shape.optW;
	maxD.d[idxH] = cfg.shape.maxH;  maxD.d[idxW] = cfg.shape.maxW;

    if (!o.profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kMIN, minD) ||
      !o.profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kOPT, optD) ||
      !o.profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kMAX, maxD)) {
      throw std::runtime_error("failed to set optimization profile dims");
    }
    o.config->addOptimizationProfile(o.profile);
 return o;
}

void Converter::configureBuilder(IBuilder& builder,
                                 IBuilderConfig& config,
                                 IOptimizationProfile& /*profile*/,
                                 const BuildConfig& cfg) const {
    // Workspace
    config.setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,
                              static_cast<std::size_t>(cfg.workspaceMB) * 1024ull * 1024ull);

    // Precision
    if (cfg.precision == Precision::FP16) {
        if (builder.platformHasFastFp16())
            config.setFlag(nvinfer1::BuilderFlag::kFP16);
    } else if (cfg.precision == Precision::INT8) {
        config.setFlag(nvinfer1::BuilderFlag::kINT8);
    }

    // TF32 toggle
    if (cfg.enableTF32) config.setFlag(nvinfer1::BuilderFlag::kTF32);
    else                config.clearFlag(nvinfer1::BuilderFlag::kTF32);

    // (Optional) tactic sources, DLA, etc. — later.
}

IHostMemory* Converter::buildSerialized(IBuilder& builder,
                                        INetworkDefinition& network,
                                        IBuilderConfig& config) const {
    IHostMemory* blob = builder.buildSerializedNetwork(network, config);
    if (!blob) throw std::runtime_error("buildSerializedNetwork returned nullptr");
    return blob;
}

void Converter::writeEngineAtomically(const std::string& engineKey,
                                      const void* bytes, std::size_t numBytes,
                                      const EngineMetadata& meta) const {
    std::filesystem::create_directories(mEngineDir);

    const auto tmp  = mEngineDir / (engineKey + ".plan.tmp");
    const auto plan = mEngineDir / (engineKey + ".plan");
    const auto metaPath = mEngineDir / (engineKey + ".meta.json");

    // Write .plan.tmp
    {
        std::ofstream ofs(tmp, std::ios::binary);
        if (!ofs) throw std::runtime_error("failed to open temp engine file for write: " + tmp.string());
        ofs.write(reinterpret_cast<const char*>(bytes), static_cast<std::streamsize>(numBytes));
        ofs.flush();
        if (!ofs) throw std::runtime_error("failed to write engine bytes");
    }

    // Atomic rename
    std::error_code ec{};
    std::filesystem::rename(tmp, plan, ec);
    if (ec) throw std::runtime_error("rename tmp->plan failed: " + ec.message());

    // Minimal metadata JSON
    std::ofstream j(metaPath);
    if (!j) throw std::runtime_error("failed to open meta.json for write");
    j << "{\n"
      << "  \"engineKey\": \""   << meta.engineKey << "\",\n"
      << "  \"onnxHash\": \""    << meta.onnxHash  << "\",\n"
      << "  \"trtVersion\": \""  << meta.device.trtVersion << "\",\n"
      << "  \"sm\": "            << meta.device.sm << ",\n"
      << "  \"precision\": \""   << to_string(meta.config.precision) << "\",\n"
      << "  \"profile\": {\"min\":[" << meta.profile.minW << "," << meta.profile.minH
      << "], \"opt\":[" << meta.profile.optW << "," << meta.profile.optH
      << "], \"max\":[" << meta.profile.maxW << "," << meta.profile.maxH << "]},\n"
      << "  \"maxBatch\": "      << meta.profile.maxBatch << ",\n"
      << "  \"buildTime\": \""   << meta.buildTimeIso8601 << "\"\n"
      << "}\n";
}

Converter::LockGuard Converter::acquireBuildLock(const std::string& engineKey) const {
    return LockGuard{ mEngineDir / (engineKey + ".lock") };
}

// ------------------- public: build -------------------
EngineResult Converter::build(const std::filesystem::path& onnxPath,
                              const BuildConfig& cfg,
                              const DeviceInfo&  dev,
                              nvinfer1::IInt8Calibrator* calibrator) {
    // 1) Key
    const auto onnxHash = computeOnnxHash(onnxPath);
    const auto key      = computeEngineKey(onnxHash, cfg, dev);

    // 2) Lock
    auto lock = acquireBuildLock(key);

    // 3) Parse + objects
    auto objs = makeBuildObjects(onnxPath, cfg);

    // 4) Config + calibrator
    configureBuilder(*objs.builder, *objs.config, *objs.profile, cfg);
    if (cfg.precision == Precision::INT8 && !cfg.useQAT) {
        if (!calibrator) throw std::runtime_error("INT8 requested but no calibrator provided");
        objs.config->setInt8Calibrator(calibrator);
    }

    // 5) Build
    trt_unique<IHostMemory> blob{ buildSerialized(*objs.builder, *objs.network, *objs.config) };

    // 6) Write
    EngineMetadata meta{};
    meta.engineKey = key;
    meta.onnxHash  = onnxHash;
    meta.device    = dev;
    meta.config    = cfg;
    meta.profile   = cfg.shape;
    meta.buildTimeIso8601 = now_iso8601();

    writeEngineAtomically(key, blob->data(), blob->size(), meta);

    // 7) Return
    EngineResult out;
    out.enginePath = mEngineDir / (key + ".plan");
    out.meta       = std::move(meta);
    return out;
}

} // namespace trt

