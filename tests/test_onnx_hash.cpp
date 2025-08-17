#include <gtest/gtest.h>
#include <fstream>
#include "Converter.h"

using namespace trt;

static void write_file(const std::string& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary); f << s; f.close();
}

TEST(OnnxHash, ChangesWithContent) {
    std::string pathA = "build/tmpA.onnx";
    std::string pathB = "build/tmpB.onnx";
    write_file(pathA, "hello");
    write_file(pathB, "hello!");
    auto hA = Converter::computeOnnxHash(pathA);
    auto hB = Converter::computeOnnxHash(pathB);
    EXPECT_NE(hA, hB);
}

