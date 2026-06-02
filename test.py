import torch
print(torch.__version__)  # 输出 2.3.1+cu121
print(torch.cuda.is_available())  # 输出 True
print(torch.cuda.get_device_capability(0))  # 输出 (12, 0)

# 关键验证：测试CUDA kernel是否能正常运行
x = torch.randn(1000, 1000, device='cuda')
y = torch.randn(1000, 1000, device='cuda')
z = x @ y
print(z.shape)  # 输出 torch.Size([1000, 1000])

# 临时测试脚本
from environment import env
e = env(scenario="scenario1")
obs, _ = e.reset()
print("num_drones:", len(e.drones))
print("obs sample:", obs["drone_0"].shape)