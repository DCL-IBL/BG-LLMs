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

dataset_name = "jkralev/bg_sentence"
dataset_sub_name = "EDUCATION"
dataset_train_split = "train"
tokenized_path = "tokenized_data"
batch_size = 16
llm_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
max_memory_map = {0: "5GiB", 1: "5GiB",2: "5GiB",}
learning_rate = 1e-5
num_epochs = 100
save_directory = "dcl_tinyllama_bg_sentence"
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

def preprocess(raw_dataset):
    for ind in range(0,raw_dataset.num_rows-1):
        current_sent = raw_dataset[ind]
        next_sent = raw_dataset[ind+1]
        if current_sent["text_id"] == next_sent["text_id"]:
            messages = [
                {"role":"system","content":"You are a helpful assistant."},
                {"role":"user","content":current_sent["text"]},
                {"role":"assistant","content":next_sent["text"]}
            ]
            tok_messages=tokenizer.apply_chat_template(messages)
            yield {"input_ids":tok_messages["input_ids"][:-1],"labels":tok_messages["input_ids"][1:]}
'''            
if os.path.exists(tokenized_path):
    print("Tokenized dataset found on disk. Loading...")
    tokenized_dataset = load_from_disk(tokenized_path)
else:
    print("Tokenized dataset not found. Tokenizing now...")
    #ds = load_dataset(dataset_name, dataset_sub_name, split=dataset_train_split)
    ds = load_dataset(dataset_name)
    indices = [i for i, label in enumerate(ds['train']['domain']) if label == dataset_sub_name]
    ds = ds['train'].select(indices)
    tokenized_dataset = Dataset.from_generator(preprocess,gen_kwargs={"raw_dataset":ds})
    tokenized_dataset.set_format("torch")
    tokenized_dataset.save_to_disk(tokenized_path)
'''

ds = load_dataset(dataset_name)
indices = [i for i, label in enumerate(ds['train']['domain']) if label == dataset_sub_name]
ds = ds['train'].select(indices)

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
    train_dataset=ds,
    args=training_args,
)
trainer.train(f"{save_directory}/checkpoint-39600")
llm = llm.merge_and_unload()

llm.save_pretrained(save_directory)
tokenizer.save_pretrained(save_directory)

'''

pad_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)

#data_collator = DataCollatorWithPadding(tokenizer=tokenizer) # Causal LM
def data_collator(batch):
    max_len = max([b['input_ids'].shape[0] for b in batch])
    ins = torch.tensor([],dtype=torch.long)
    outs = torch.tensor([],dtype=torch.long)
    for b in batch:
        len1 = batch[0]['input_ids'].shape[0]
        bi1 = torch.concatenate((batch[0]['input_ids'],pad_id*torch.ones((max_len-len1,),dtype=torch.long)),0).unsqueeze(0)
        ins = torch.concatenate((ins,bi1),0)
        bo1 = torch.concatenate((batch[0]['labels'],pad_id*torch.ones((max_len-len1,),dtype=torch.long)),0).unsqueeze(0)
        outs = torch.concatenate((outs,bo1),0)
    return {'input_ids':ins.cuda(),'labels':outs.cuda()}
    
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
        outputs = llm(**batch,use_cache=False)
        loss = outputs.loss
        loss.backward()

        optimizer.step()
        #lr_scheduler.step()
        optimizer.zero_grad()
        progress_bar.update(1)
        cnt += 1
        avg_loss += float(loss.item())
    print(f"Loss: {avg_loss/cnt:.2f}")
    avg_loss = 0.0
    cnt = 0

llm = llm.merge_and_unload()

llm.save_pretrained(save_directory)
tokenizer.save_pretrained(save_directory)
'''