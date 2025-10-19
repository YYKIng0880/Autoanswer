from modelscope import snapshot_download

# 指定模型名称和本地存储路径
model_dir = snapshot_download('Qwen/Qwen3-0.6B',
                              cache_dir='./model',
                              revision='master')
print(f"模型已下载至：{model_dir}")