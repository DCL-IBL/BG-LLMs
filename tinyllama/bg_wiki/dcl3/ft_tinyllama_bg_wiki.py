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
batch_size = 1
llm_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
max_memory_map = {0: "5GiB", 1: "5GiB",2: "5GiB",}
learning_rate = 1e-5
num_epochs = 1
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

#Setup Optimizer
optimizer = AdamW(llm.parameters(), lr=learning_rate)
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=0,
    num_training_steps=num_training_steps,
)
print(f"Num training steps: {num_training_steps}")

progress_bar = tqdm(range(num_training_steps))
llm.train()
cnt = 0
avg_loss = 0.0
for epoch in range(num_epochs):
    for batch in train_dataloader:
        #batch = {k: v.to(device) for k, v in batch.items()}
        outputs = llm(**batch,use_cache=False)
        loss = outputs.loss
        loss.backward()

        optimizer.step()
        #lr_scheduler.step()
        optimizer.zero_grad()
        progress_bar.update(1)
        cnt += 1
        avg_loss += float(loss.item())/1000.0
        if cnt == 1000:
            #pdb.set_trace()
            print(f"Loss: {avg_loss:.2f}")
            avg_loss = 0.0
            cnt = 0

llm = llm.merge_and_unload()

llm.save_pretrained(save_directory)
tokenizer.save_pretrained(save_directory)