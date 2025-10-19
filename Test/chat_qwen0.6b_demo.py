from transformers import AutoModelForCausalLM, AutoTokenizer

# 指定本地模型路径（就是上面代码中下载的路径）
model_name = r"D:\c\Auto_answer\Src\model\Qwen\Qwen3-0___6B"  # 请根据实际情况调整

# 加载分词器和模型
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",  # 自动选择使用CPU或GPU
    dtype="auto",  # 使用 dtype 替代 torch_dtype
    trust_remote_code=True
)

# 准备输入并生成文本
prompt = "你好，请介绍一下你自己。"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=100)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(response)
