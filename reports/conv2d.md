# Assignment4 Part2 Fused Conv2D + MaxPool

按128输出通道分块，权重子块由(out,in)转成(in,out)，缓存于SBUF并跨batch/空间行复用。每个卷积行输出tile沿输入通道和滤波器空间位置用Tensor Engine累加到FP32 PSUM，完成后只搬回SBUF一次，再加bias、水平pool归约、垂直pool最大值，最终按X dtype写HBM。不写完整卷积中间张量。pool=1/2均走同一路径，奇数边缘按floor丢弃；原宽度<=gemm_moving_fmax约束保持。

原test_harness/CPU oracle未改。自动CI仅AST解析，非NKI编译/仿真/正确性。真实设备job准备原--test_maxpool四组正确性与FP32/FP16性能，明确检查4次Passed，因原harness失败可能正常退出。另保存profile NEFF/NTFF；MFU读取分析和参考120%性能仍待。

沿用starter返回值式NKI接口，实际Neuron环境版本须在设备记录。当前没有Trainium runner，真实编译/运行0次，尚不证明API兼容或结果正确。每行独立加载patch可能限制复用/带宽，尚无profile，不能虚构优化收益。Part1调优测量也未完成。仅修改既有conv2d.py，无新增Python源文件，本地不编译运行。
