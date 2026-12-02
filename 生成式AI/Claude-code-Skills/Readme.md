GPU Infra as Claude code skills

> **[English Version / 英文版本](./README_English.md)**

## 公开推理评测参考：inference-reference

[下载 inference-reference.skill](./inference-reference.skill?raw=1)，按模型、GPU 和请求特征查找公开推理实测。它只检索 [SGLang Cookbook](https://cookbook.sglang.io/) 和 [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/)，在报告中列出原始出处、测试条件和缺失指标。

报告区分推理性能和任务准确率，并说明哪些条件与客户需求不符。例如，视觉模型的纯文本测速不能当成看图速度。这个 skill 不部署模型，也不预测客户环境的表现。

**安装：** 需要 Python 3.10+、Node.js 18+ 和 npm，无需 GPU、AWS 凭证或模型权重。在下载目录运行以下命令（此 `.skill` 为 ZIP 格式）：

```bash
mkdir -p "$HOME/.claude/skills"
unzip inference-reference.skill -d "$HOME/.claude/skills"
cd "$HOME/.claude/skills/inference-reference"
npm ci --ignore-scripts --no-audit --no-fund
python3 scripts/reference.py doctor
```

**提问示例：** “用 inference-reference 查找 Qwen2.5-VL-7B-Instruct 在 H100 上处理单张图片的公开评测。分别列出视觉问答正确率、首 token 延迟和输出吞吐量；没有公布的指标请标明。”

结果保存在新的本地目录，包含 `report.md`、`matches.json` 和原始快照；可用 `python3 scripts/reference.py verify --bundle <结果目录>` 离线复核。

## 部署与训练

* 当前这里提供了几个打包的skill：
   * sglang-deepseek-non-PD.skill ------ 这个skill使用Non-PD部署方式，针对Deepseek-v3 FP8模型，使用单节点部署，2节点部署进行了实验。2节点部署使用了基于NCCL的，以及基于UCCL-EP的方式（使用Non-PD的uccl-ep方式来主要是做一下对比实验）。
   * sglang-deepseek-1p1d.skill ------ 这个skill使用1P1D部署方式，使用NIXL KV transfer engine的两个不同backend即libfabric backend和ucx backend来对比。
   * sglang-2p2d-nccl-nixl.skill ------- 这个skill使用2P2D部署方式，严格说是4台GUP实例，2个P之间通过NCCL通信，2个D之间通过NCCL通信。
   * sglang-2p2d-ucclep-nixl.skill ------- 这个skill使用2P2D部署，两种方式：一种是2个P之间单独独立（不需要通信），2个D之间使用UCCL-EP来做all2all通信；另一种是2个P之间使用UCCL-EP来做all2all通信，2个D之间也使用UCCL-EP来做all2all通信。
   * sglang-deepseek-2p2d-deepep-nixl.skill ------- 这个skill使用2P2D部署方式，对比了三种MoE All-to-All EP通信方案：（1）DeepEP-V1方案——Prefill和Decode都使用DeepEP（NVSHMEM libfabric/EFA）；（2）UCCL-EP方案——Prefill和Decode都使用UCCL-EP；（3）Hybrid混合方案——Prefill节点使用DeepEP-V1 normal mode，Decode节点使用UCCL-EP low latency mode；（4）DeepEP-V2方案（deepep-v2/子目录）——基于NCCL GIN的ElasticBuffer，分别测试了EFA-GDA（GPU直发，NCCL_GIN_TYPE=5，需host EFA驱动≥3.3+PeerMappingOverride）和CPU-proxy两种GIN后端，并在同一sglang 0.5.23镜像上与UCCL-EP做了同参数、按request rate的10轮对比和SM数扫描。所有方案使用NIXL LIBFABRIC做KV transfer。
   * sglang-single-node-kimi25.skill ------ 这个skill使用单节点对Kimi2.5进行了一些SGLang的benchmark实验。
   * sagemaker-hyperpod-on-eks-setup.skill ---- 这个skill是借助Claude code来在AWS Global region创建Sagemaker hyperpod on EKS集群。
   * ec2-g7e-docker-sglang-2p2d.skill ------ 这个skill是在AWS GPU EC2 G7e.48xlarge 实例上，基于docker container做4节点2P2D部署。
   * eks-h200-gpu.skill ---- 这个skill是创建AWS EKS集群，并创建H200 GPU实例的node group，并跑一个简单的kubeflow pytorch training job。
   * sglang-mimo-v2-flash.skill ---- 这个skill是借助Claude code在已有的AWS sagemaker hyperpod集群上部署mimo-v2-flash，包括单机部署和PD（1P1D）部署以及开启MTP的部署。PD部署使用的NIXL libfabric backend做KV transfer，方案基于SGLang比较旧的版本0.5.6.post2打了很多patch，patch在skill中的python脚本中。
   * eks-b300-gpu.skill ----- 这个skill是在已有的eks集群中使用b300实例来做2节点部署deepseek-v3的，包括1P1D（TP8 EP8，使用NIXL KV transfer）, Non PD（TP16 EP16）的部署方案，以及Nccl-test allreduce和all2all的测试。
   * eks-b200.skill ----- EKS + p6-b200.48xlarge 集群搭建与 DeepSeek-V3 671B FP8 推理部署（SGLang PD disaggregation 1P1D/2P1D/2P2D/1P2D，nixl LIBFABRIC over EFA RDMA），含 NCCL 测试、PyTorchJob 分布式训练及 13 个已知问题排障。
   * eks-h200-megatron-qwen3-235b-a22b.skill ----- 这个skill是在EKS HyperPod H200集群上使用Megatron-LM对Qwen3-235B-A22B（MoE, 128 experts, top-8）进行分布式训练。覆盖完整pipeline：HF模型下载、megatron-bridge checkpoint转换、训练数据准备、4节点32 GPU 5D并行训练（TP/PP/CP/EP/DP）。包含PlanD（TP4/PP1/CP8/EP32，seqlen为64K）和PlanE（TP4/PP2/CP2/EP16/DP2，seqlen为20K）两种并行方案，以及UCCL-EP flex vs NCCL alltoall dispatcher的性能对比（UCCL-EP在PlanE上有+12.7%吞吐优势，PlanD上+7.7%; 针对planE EP16，如果seqlen是48K，UCCL-EP相对NCCL EP超过20%+的吞吐优势以及大概18%+的时间优势即iteration/s更短）。
   * Deepseek-v4-Pro-VLLM-skills.zip和eks-h200-deepseek-v4-pd.skill ------ 这两个skill是针对Deepseek-v4-Pro分别使用SGLang和VLLM在AWS H200 GPU实例上进行部署的一些实践（包括了Non-PD和PD分离的方案）。
   * deploy-vllm-hyperpod-2p1d.skill ------ 这个skill是在AWS SageMaker HyperPod EKS集群（3台ml.p5en.48xlarge H200实例）上使用原生vLLM（非Ray、非HyperPod Inference Operator）部署DeepSeek-V3的2P1D方案。Prefill跨2节点TP16/EP16，Decode单节点TP8/EP8，使用NIXL LIBFABRIC做KV transfer，UCCL-EP做MoE All2All（Prefill用deepep_high_throughput，Decode用deepep_low_latency）。Benchmark结果：最优配置（CUDA Graph + UCCL-EP inflight=16）达到404.74 tok/s输出吞吐，相比eager基线提升6x，TPOT从107ms降至14.6ms（7.3x改善）。
    
  
* 小结 for Deepseek-v3（对于当前这个测试场景和已测试过的方案）：
    * 用单机部署性能最好，性价比最高。
        *  1-node EP8 TP8 — 仅 1 台机器就能达到 687 tok/s，TPOT 12ms。
        * 注意：那是不是针对这个测试workload，就一定是单机部署性价比最好？
            * 不一定。因为我们并没有穷尽的去测试XPXD的情况。
    * 对于2台节点部署的方案，综合性能最好的是 1P1D + NIXL Libfabric backend + NCCL。
    * 对于4节点部署的方案，2P2D + UCCL-EP的方式要好于2P2D + NCCL的方式。
        * UCCL-EP/DeepEP都是和PD分离配合起来才能更好的发挥作用。
    * 对于4节点部署的2P2D方案，方案（2P是单独的，2D之间使用UCCL-EP low latency mode ）比方案（2P之间使用UCCL-EP normal mode，2D之间使用UCCL-EP low latency mode）更好。
        * 这个也和蚂蚁金服针对deepseek-v3使用4台H20建议的部署方案是一致的结论。
            * 独立 prefill（TP=8 单节点）+ flashmla decode 是 2P2D 的最优架构，避免 prefill 跨节点通信开销，并利用 flashmla 优化 MLA decode。
        * 2P2D，P之间单独部署，D之间使用UCCL-EP，参数配置基本和蚂蚁(https://github.com/antgroup/sglang/pull/4)的一个建议类似：
            * 区别：disable prefix cache，没有使用speculative相关参数，使用的是H200 GPU，使用的EFA和UCCL-EP。
