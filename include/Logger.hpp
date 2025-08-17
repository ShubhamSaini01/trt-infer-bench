#pragma once
#include <NvInfer.h>
#include <iostream>
struct TrtLogger final : nvinfer1::ILogger {
    Severity minSeverity = Severity::kINFO;
    void log(Severity s, const char* msg) noexcept override {
        if (s > minSeverity) return;
        std::cerr << "[TRT] " << static_cast<int>(s) << ": " << msg << "\n";
    }
};

