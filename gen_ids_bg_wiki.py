import json
import requests
from pydantic import BaseModel
from typing import List, Optional
import os
import pickle
import pdb
from datasets import load_dataset

from transformers import AutoModelForCausalLM,AutoTokenizer,Trainer,TrainingArguments,DataCollatorForLanguageModeling
import torch

llm_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
max_memory_map = {0: "5GiB", 1: "5GiB",2: "5GiB",}

# Load pretrained model
print(f"Loading model {llm_name}") 
llm = AutoModelForCausalLM.from_pretrained(
    llm_name,
    device_map="auto",
    max_memory=max_memory_map,
    torch_dtype=torch.float16,
    attn_implementation="eager"
)
tokenizer = AutoTokenizer.from_pretrained(llm_name)

llm.eval()

def get_resp(text):
    messages = [
        {"role":"system","content":"Use the provided text to generate a dialogue between a user and llm model"},
        {"role":"user","content":f"{text}"}]

    input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", trunk)
    in_size = input_ids.shape
    
    # Generate model output
    with torch.no_grad():
        output_ids = llm.generate(
            input_ids.cuda(0),
            max_new_tokens=4096,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(output_ids[0][in_size[1]:], skip_special_tokens=True)
    messages.append({"role":"assistant","content":generated_text})
    return messages[1:]

def preprocess(examples):
    x = get_resp(examples["text"])
    return {"messages": x}

dataset_name = "wikimedia/wikipedia"
dataset_sub_name = "20231101.bg"
dataset_train_split = "train[1:100]"
ds = load_dataset(dataset_name, dataset_sub_name, split=dataset_train_split)
conv_ds = ds.map(preprocess)
pdb.set_trace()