#include "Converter.h"
#include "Logger.hpp"
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Usage: convert --onnx <path> [--engine-dir out] [--precision fp32|fp16|int8] [--dyn WxH] [--batch N]\n"; return 2; }
    std::string onnx, outDir = "build/engines", prec = "fp16", dyn = "640x640"; int batch = 1;
    for (int i=1;i<argc;i++){
        std::string a = argv[i];
        if (a == "--onnx" && i+1<argc) onnx = argv[++i];
        else if (a == "--engine-dir" && i+1<argc) outDir = argv[++i];
        else if (a == "--precision" && i+1<argc) prec = argv[++i];
        else if (a == "--dyn" && i+1<argc) dyn = argv[++i];
        else if (a == "--batch" && i+1<argc) batch = std::stoi(argv[++i]);
    }
    if (onnx.empty()) { std::cerr << "--onnx required\n"; return 2; }
    trt::BuildConfig cfg;
    cfg.precision = (prec=="fp32")?trt::Precision::FP32:(prec=="int8")?trt::Precision::INT8:trt::Precision::FP16;
    sscanf(dyn.c_str(), "%dx%d", &cfg.shape.optW, &cfg.shape.optH);
    cfg.shape.minW = cfg.shape.optW; cfg.shape.minH = cfg.shape.optH;
    cfg.shape.maxW = cfg.shape.optW; cfg.shape.maxH = cfg.shape.optH;
    cfg.shape.maxBatch = batch;

    trt::DeviceInfo dev; dev.sm = 86; // 3060 Ti; optional to detect dynamically later
    TrtLogger logger; logger.minSeverity = nvinfer1::ILogger::Severity::kINFO;
    try {
        trt::Converter cv(logger, outDir);
        auto res = cv.build(onnx, cfg, dev, nullptr);
        std::cout << "OK: " << res.enginePath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}

