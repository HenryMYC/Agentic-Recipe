from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_NAME = "Qwen/Qwen3-0.6B"

def main():
    print("🚀 加载 Qwen3-0.6B 模型...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        # 新版 transformers 已经原生支持 qwen3，一般不需要 trust_remote_code 也可以
        # 如果你习惯也可以保留 True，都行：
        # trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
        device_map="auto",
        # trust_remote_code=True,
    )

    history = []
    print("✅ 模型就绪，可以开始对话。（输入 exit 或 quit 退出）\n")

    while True:
        user_input = input("你：").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("👋 退出对话。")
            break
        if not user_input:
            continue

        messages = history + [{"role": "user", "content": user_input}]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # 先关闭思考模式，快一点且输出更简洁
        )

        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
            )

        new_tokens = generated_ids[0][inputs.input_ids.shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)

        print(f"Qwen3：{response}\n")

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("⚠️ 没检测到 GPU，推理会比较慢。")
    main()
