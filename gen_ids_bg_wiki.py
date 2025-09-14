import json
import requests
from pydantic import BaseModel
from typing import List, Optional
import os
import pickle
import pdb
from datasets import load_dataset

model_name = "llama3"

class ObjectInteraction(BaseModel):
    user: str
    model: str
    
class ObjectDiag(BaseModel):
    messages: List[ObjectInteraction]

def get_resp(text):
    messages = [
        {"role":"system","content":"Use the provided text to generate a dialogue between a user and llm model"},
        {"role":"user","content":f"{text}"}]

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": model_name,
            "messages": messages,
            "stream": False,
            "format": ObjectDiag.model_json_schema(),
        }
    )
    
    resp_json = response.json()
    return resp_json

def preprocess(examples):
    x = get_resp(examples["text"])
    x = json.loads(x['message']['content'])
    msgs = []
    for m in x["messages"]:
        msgs.append({"role":"user","content":m["user"]})
        msgs.append({"role":"assistant","content":m["model"]})
    return {"messages": msgs}

dataset_name = "wikimedia/wikipedia"
dataset_sub_name = "20231101.bg"
dataset_train_split = "train[1:100]"
ds = load_dataset(dataset_name, dataset_sub_name, split=dataset_train_split)
conv_ds = ds.map(preprocess)
pdb.set_trace()