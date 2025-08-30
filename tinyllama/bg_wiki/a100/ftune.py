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

dataset_name = "wikimedia/wikipedia"
dataset_sub_name = "20231101.bg"
dataset_train_split = "train"
tokenized_path = "wikipedia_tokenized_data"
seq_max_length = 4096
llm_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
save_directory = "dcl_tuned_tinyllama_wiki"
indices = None
#indices = list(range(1000)) # training subset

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

# Prepare Dataset. Loading and tokenization.
def preprocess(examples):
    return tokenizer(examples["text"], truncation=True, padding=True, max_length=512)

if os.path.exists(tokenized_path):
    print("Tokenized dataset found on disk. Loading...")
    tokenized_dataset = load_from_disk(tokenized_path)
else:
    print("Tokenized dataset not found. Tokenizing now...")
    ds = load_dataset(dataset_name, dataset_sub_name, split=dataset_train_split)
    tokenized_dataset = ds.map(preprocess, batched=True, remove_columns=["text","id","url","title"])
    tokenized_dataset.set_format("torch")
    tokenized_dataset.save_to_disk("wikipedia_tokenized_data")

if indices is not None:
    tokenized_dataset = Subset(tokenized_dataset, indices)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False) # Causal LM
train_dataloader = DataLoader(
    tokenized_dataset, shuffle=True, batch_size=batch_size, collate_fn=data_collator
)

training_args = TrainingArguments(
    output_dir=save_directory,
    per_device_train_batch_size=2, # batch size per GPU
    gradient_accumulation_steps=8, # accumulate gradients for larger effective batch size
    num_train_epochs=3,            # how many times to go over the dataset
    learning_rate=2e-4,            # starting LR for LoRA adapters (often higher since only adapters update)
    fp16=True,                     # use mixed precision on supporting hardware
    evaluation_strategy="steps",   # when to evaluate (set to "epoch" or "steps")
    save_strategy="steps",         # when to save model checkpoints
    logging_steps=20,              # log progress every N steps
    save_steps=200,                # save every N steps
    eval_steps=200,                # evaluate every N steps
    warmup_steps=100,              # gradual learning rate increase at start
    weight_decay=0.01,             # regularization for adapter weights
    max_grad_norm=1.0,             # gradient clipping for stability
)

trainer = SFTTrainer(
    model=llm,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
    args=training_args,
)
trainer.train()

#llm = llm.merge_and_unload()

#llm.save_pretrained(save_directory)
#tokenizer.save_pretrained(save_directory)