from datasets import load_dataset
import pandas as pd
import pdb

buf_data = pd.read_csv("Spelling and Grammar.csv",sep=";")
buf_data.to_csv("buf_conversion.csv", index=False, sep=",")
dataset_train = load_dataset("csv", data_files="buf_conversion.csv")

buf_data = pd.read_csv("Spelling and Grammar Val.csv",sep=";")
buf_data.to_csv("buf_conversion.csv", index=False, sep=",")
dataset_val = load_dataset("csv", data_files="buf_conversion.csv")

dataset = dataset_train
dataset["valid"] = dataset_val["train"]

pdb.set_trace()

dataset.save_to_disk("../spelling_grammar_dataset_small")

print("Dataset saved to disk at ../spelling_grammar_dataset_small")