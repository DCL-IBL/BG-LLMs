from datasets import load_dataset, load_from_disk, Dataset
from transformers import AutoModelForCausalLM,AutoTokenizer,Trainer,TrainingArguments,DataCollatorForLanguageModeling,DataCollatorWithPadding
import torch
import pdb
import pickle,json,gc,os
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from transformers import get_scheduler
from tqdm.auto import tqdm
import evaluate
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

dataset_name = "spelling_grammar_dataset_small"
dataset_train_split = "train"
tokenized_path = "tokenized_data"
batch_size = 16
llm_name = "google/gemma-3-1b-it"
max_memory_map = {}
learning_rate = 1e-5
num_epochs = 100
save_directory = "gemma3_spelling_grammar"
indices = None
#indices = list(range(500)) # training subset

# Load pretrained model
print(f"Loading model {llm_name}") 
llm = AutoModelForCausalLM.from_pretrained(
    llm_name,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained(llm_name)

seq_max_length = 512

# Setup LoRA
lora_config = LoraConfig(
    r=16,                      # Low rank
    lora_alpha=32,             # Scaling factor
    target_modules=["q_proj", "v_proj"],  # Layers to apply LoRA
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)
llm = get_peft_model(llm, lora_config)
llm.print_trainable_parameters()

def preprocess(example):
    question = example["Question"]
    optA = example["Option A"]
    optB = example["Option B"]
    optC = example["Option C"]
    optD = example["Option D"]
    answer = example["Answer"]
    messages = [
        {"role":"system","content":"You are an expert in Bulgarian Grammar."},
        {"role":"user","content":f"Въпрос: {question}\Възможни отговори:\nА. {optA}\nБ. {optB}\nВ. {optC}\nГ. {optD}\nОтговор:"},
        {"role":"assistant","content":f"{answer}"}
    ]
    #tok_messages=tokenizer.apply_chat_template(messages)
    #return {"input_ids":tok_messages["input_ids"][:-1],"labels":tok_messages["input_ids"][1:]}
    return {"messages": messages}

#ds = load_dataset(dataset_name)
ds = load_from_disk("spelling_grammar_dataset_small")

ds = ds.map(preprocess)
#pdb.set_trace()

#if indices is not None:
#    tokenized_dataset = Subset(tokenized_dataset, indices)

training_args = TrainingArguments(
    output_dir=save_directory,
    per_device_train_batch_size=batch_size,
    gradient_accumulation_steps=batch_size,
    num_train_epochs=num_epochs,            
    learning_rate=2e-4,            # starting LR for LoRA adapters (often higher since only adapters update)
    fp16=False,                     
    logging_steps=20,             
    save_steps=200,                
    eval_steps=200,                
    warmup_steps=100,              
    weight_decay=0.01,             
    #max_grad_norm=1.0,             
)

trainer = SFTTrainer(
    model=llm,
    train_dataset=ds['train'],
    args=training_args,
    processing_class=tokenizer,
)
trainer.train()

pdb.set_trace()

llm.save_pretrained("gemma3_spelling_grammar")
