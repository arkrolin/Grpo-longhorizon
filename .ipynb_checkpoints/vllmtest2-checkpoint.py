import torch
import vllm

# 1. 检查显卡识别
device_name = torch.cuda.get_device_name(0)
capability = torch.cuda.get_device_capability(0)
print(f"Device: {device_name} | Capability: {capability}")

# 2. 检查 Torch 能否进行简单运算
try:
    x = torch.randn(1, 1024).cuda()
    y = torch.randn(1024, 1024).cuda()
    z = x @ y
    print("✅ Torch 基础运算正常")
except Exception as e:
    print(f"❌ Torch 运行失败: {e}")

# 3. 检查 vLLM 导入
try:
    from vllm import LLM
    print("✅ vLLM 模块加载正常")
except Exception as e:
    print(f"❌ vLLM 加载失败: {e}")