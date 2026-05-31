import huggingface_hub as hf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def build_memory(Conversation: list, role: str, content: str) -> list: 
    """Build Virtual Memory"""

    Conversation.append({"role": role, "content": content})
    return Conversation

def initialize_model():
    "Initialize the model"

    tokenizer = AutoTokenizer.from_pretrained("models_phi4_mini")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        "models_phi4_mini",
        quantization_config=bnb_config,
        device_map="cuda:0",
    )
    return tokenizer, model

def ask_question(historico: list, tokenizer, model):
    "function to generate an answer to your question"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = tokenizer.apply_chat_template(
        historico, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(device)

    output = model.generate(
        **inputs,
        max_new_tokens=400,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    input_len = inputs["input_ids"].shape[-1]
    response = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
    return response


if __name__ == "__main__":
    tokenizer, model = initialize_model()
    continuar = "yes"
    Conversation = []
    while continuar != "no":
        print("Ask your question:\n")
        question = input()
        Conversation = build_memory(Conversation, "user", question)
        response = ask_question(Conversation, tokenizer, model)
        Conversation = build_memory(Conversation, "assistant", response)
        print(f"This is your response: \n {response}")

        print("Do you want to keep going?:\n")
        continuar = input()
    