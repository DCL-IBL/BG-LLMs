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
seq_max_length = 512
llm_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
max_memory_map = {0: "5GiB", 1: "5GiB",2: "5GiB",}

indices = list(range(10)) # training subset
test_indices = list(range(1001,1011)) # validation subset

bleu = evaluate.load("bleu")
rouge = evaluate.load("rouge")
meteor = evaluate.load("meteor")
bertscore = evaluate.load("bertscore")
wer = evaluate.load("wer")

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

# Loading dataset
ds = load_dataset(dataset_name, dataset_sub_name, split=dataset_train_split)

samples = ds.select(indices)

references = []
predictions = []

llm.eval()
for sample in samples:
    input_ids = tokenizer(sample['text'], return_tensors='pt', truncation=True, max_length=seq_max_length).input_ids
    with torch.no_grad():
        outputs = llm(input_ids=input_ids,use_cache=False)
    preds = outputs.logits.argmax(dim=-1)
    pred_text = tokenizer.decode(preds[0], skip_special_tokens=True)

    predictions.append(pred_text[0:-1])
    references.append(sample['text'][1:]) 

bleu_score = bleu.compute(predictions=predictions, references=references)
print("BLEU score:", bleu_score["bleu"])

rouge_score = rouge.compute(predictions=predictions, references=references)
print("ROUGE 1 score:", rouge_score["rouge1"].item())
print("ROUGE 2 score:", rouge_score["rouge2"].item())
print("ROUGE L score:", rouge_score["rougeL"].item())
print("ROUGE L Sum score:", rouge_score["rougeLsum"].item())

meteor_score = meteor.compute(predictions=predictions, references=references)
print("METEOR score:",meteor_score["meteor"].item())

f1_score = bertscore.compute(predictions=predictions, references=references, lang="bg")
print("Average Precision: ",sum(f1_score["precision"])/len(f1_score["precision"]))
print("Average Recall: ",sum(f1_score["recall"])/len(f1_score["recall"]))
print("Average F1 Score: ",sum(f1_score["f1"])/len(f1_score["f1"]))

wer_score = wer.compute(predictions=predictions, references=references)
print("WER Score: ",wer_score)