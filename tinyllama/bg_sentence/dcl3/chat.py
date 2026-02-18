from datasets import load_dataset, load_from_disk
from transformers import AutoModelForCausalLM,AutoTokenizer,Trainer,TrainingArguments,DataCollatorForLanguageModeling
import torch
import pdb
import pickle,json,gc,os
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from transformers import get_scheduler
from tqdm.auto import tqdm
import evaluate
from peft import LoraConfig, get_peft_model

llm_name = "dcl_tinyllama_bg_sentence"
#llm_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
max_memory_map = {0: "5GiB", 1: "5GiB",2: "5GiB",}

# Load pretrained model
print(f"Loading model {llm_name}") 
llm = AutoModelForCausalLM.from_pretrained(
    llm_name,
    device_map="auto",
    max_memory=max_memory_map,
    dtype=torch.float16,
    attn_implementation="eager"
)
tokenizer = AutoTokenizer.from_pretrained(llm_name)

messages = [{"role":"system","content":"You are a helpful assistant."}]

llm.eval()
print("Running base model for text completion")
print("Type '/quit' or '/exit' to stop.")
while True:
    user_input = input("\nUser: ").encode("utf-8", "ignore").decode("utf-8", "ignore")
    if user_input.lower() in ["/quit", "/exit"]:
        break
    messages.append({"role":"user","content":user_input})
    input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    in_size = input_ids.shape
    
    # Generate model output
    with torch.no_grad():
        output_ids = llm.generate(
            input_ids,
            max_new_tokens=4096,        # how many tokens to generate
            do_sample=True,            # sampling for variety
            temperature=0.7,           # randomness control
            top_p=0.9,                 # nucleus sampling
            eos_token_id=tokenizer.eos_token_id
        )

    # Decode only the newly generated tokens, skipping the prompt tokens
    #generated_text = tokenizer.decode(output_ids[0][input_ids.shape[-1]:], skip_special_tokens=True)
    generated_text = tokenizer.decode(output_ids[0][in_size[1]:], skip_special_tokens=True)
    #pdb.set_trace()
    messages.append({"role":"assistant","content":generated_text})

    print(f"Model: {generated_text}")