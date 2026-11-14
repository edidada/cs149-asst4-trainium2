# Assignment4 Part1 Transpose

按128×128平铺输入(M,N)，每块经HBM→SBUF DMA、nc_transpose→PSUM、tensor_copy→SBUF、DMA→HBM输出(N,M)。输入tile(m,n)写输出tile(n,m)，每块互不重叠；保留原尺寸必须被128整除的断言和输入dtype。除题目允许的搬运外仅nc_transpose执行转置，不使用nl.transpose/dma_transpose。

沿用starter的neuronxcc.nki返回值式API。AWS Neuron 2.26.1文档的nc_transpose与该形式一致：https://awsdocs-neuron.readthedocs-hosted.com/en/v2.26.1/nki/api/generated/nki.isa.nc_transpose.html 。新版本可能采用dst参数形式，设备验收必须记录实际课程环境版本，不能以AST解析声称兼容。

自动CI仅解析5份原Python文件，不导入NKI，不进行Neuron编译/仿真/设备运行。手动device job要求self-hosted/linux/trainium2及已激活课程环境，运行原run_benchmark六组方形/矩形和1024 profile，记录包版本/设备/NEFF/NTFF。真实运行目前0组，无性能数据；1024时延/内存或计算瓶颈与profile分析、4096<700us额外目标均待验。Part1向量调优/测量问答与Part2 fused conv尚未完成。原benchmark及测试不改，无新增Python源文件，本地不编译运行。
