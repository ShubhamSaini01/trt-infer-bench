#include <gtest/gtest.h>
#include "Converter.h"

using namespace trt;

TEST(EngineKey, Deterministic) {
    BuildConfig cfg;
    cfg.precision = Precision::FP16;
    cfg.shape.optH = 640; cfg.shape.optW = 640; cfg.shape.maxBatch = 8;

    DeviceInfo dev;
    dev.sm = 86;  // 3060 Ti

    std::string key1 = Converter::computeEngineKey("abc123", cfg, dev);
    std::string key2 = Converter::computeEngineKey("abc123", cfg, dev);
    EXPECT_EQ(key1, key2);

    // Changing batch should change the key
    cfg.shape.maxBatch = 16;
    std::string key3 = Converter::computeEngineKey("abc123", cfg, dev);
    EXPECT_NE(key1, key3);
}

