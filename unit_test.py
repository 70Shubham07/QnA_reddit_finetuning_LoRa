!pip install numpy torch datasets transformers peft

# Restart the runtime here if needed

import sys
import numpy as np
import torch
import random
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from datasets import Dataset
import math
import os
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, DataCollatorForLanguageModeling, TrainingArguments
import transformers
import datasets
import peft
# Verify installations
print(f"NumPy version: {np.__version__}")
print(f"PyTorch version: {torch.__version__}")
print(f"Transformers version: {transformers.__version__}")
print(f"Datasets version: {datasets.__version__}")
print(f"PEFT version: {peft.__version__}")


# from google.colab import drive
# drive.mount('/content/drive')


# Get the current working directory
current_dir = os.getcwd()

# Specify the filename
# filename_model_small = "model_small"
filename_model = "model"
filename_token_small = "token_small"

# Create the full path to the file
file_path_model_small = os.path.join(current_dir, filename_model_small)
file_path_model = os.path.join(current_dir, filename_model)
file_path_token_small = os.path.join(current_dir, filename_token_small)

# from transformers import AutoModelForCausalLM, AutoTokenizer

# Load the small model
model_small = AutoModelForCausalLM.from_pretrained("/content/drive/My Drive/Colab Notebooks/model_small")
model_small = AutoModelForCausalLM.from_pretrained(file_path_model_small)

# Load the full model
model = AutoModelForCausalLM.from_pretrained("/content/drive/My Drive/Colab Notebooks/model")
model = AutoModelForCausalLM.from_pretrained(file_path_model)

# Load the tokenizer
# tokenizer_small = AutoTokenizer.from_pretrained("/content/drive/My Drive/Colab Notebooks/tokenizer_small")
tokenizer_small = AutoTokenizer.from_pretrained( file_path_token_small )

# Verify the loaded models and tokenizer
# print("Small model loaded:", type(model_small))
print("Full model loaded:", type(model))
print("Tokenizer loaded:", type(tokenizer_small))







def parse_qa_file(file_path):
    ques_list = list()
    ans_list = list()
    with open(file_path, 'r') as file:

        questions_in_current_source = 0
        question_added = False
        answer_added = False
        # counter = 0
        for line in file:
            # counter+=1
            line = line.strip()
            # print(counter)
            # if counter == 70:
            #     break

            if line.startswith(('Question ', 'question:', 'Question:')):
                ques_list.append( line.split(":")[1] )
                questions_in_current_source += 1
                question_added = True
                answer_added = False

            elif line.startswith(('Answer:', 'answer:')):
                if question_added:
                    ans_list.append(  line.split(":")[1] )
                    question_added = False
                    answer_added = True

            elif line.startswith(('Source_text:===')):
                if answer_added and questions_in_current_source>0:
                    for idx in range(len(ques_list[-questions_in_current_source:])):
                        # print("adding context")

                        # print(ques_list[-questions_in_current_source+idx])
                        # ques_list[-questions_in_current_source+idx] = ques_list[-questions_in_current_source+idx] + f"---[[CONTEXT]]---" + line.split(":===")[1]
                        ques_list[-questions_in_current_source+idx] = line.split(":===")[1] + "\nAnswer this question using the passage above:-> " + ques_list[-questions_in_current_source+idx]
                        # print( ques_list[-questions_in_current_source+idx] )

                        # print(   )

                    questions_in_current_source = 0

            # elif line:
            #     if current_key:
            #         current_qa[current_key] += line + ' '

    # if current_qa:
    #     qa_list.append(current_qa)

    return ques_list, ans_list

# Example usage
# file_path = '/nfs/home/wuf6604/genai_assignment_4/qa_pairs_output_ff.txt'
file_path = '/content/drive/My Drive/Colab Notebooks/qa_pairs_output_ff.txt'
ques_list, ans_list = parse_qa_file(file_path)
# print(result)




device_ = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
device_ = "cuda:0"
device_ = "cpu"
model = model.to(device)

# from google.colab import drive
# drive.mount('/content/drive')


def query_lm(model, tokenizer, question, generator_params):
    global device_
    messages = [{"role": "user", "content": question}]
    input_text=tokenizer.apply_chat_template(messages, tokenize=False)
    inputs = tokenizer.encode(input_text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(inputs, **generator_params)
    return tokenizer_small.decode(outputs[0])




generator_params = {
    "max_new_tokens": 100,
    "temperature": 0.1,
    "top_p": 0.9,
    "do_sample": True,
    "pad_token_id": tokenizer_small.eos_token_id,
    "eos_token_id": tokenizer_small.eos_token_id
}

outputs_test = [query_lm(model, tokenizer_small, q, generator_params) for q in ques_list[710:715]   ]


for idx, _ in enumerate(outputs_test):
    print("FINETUNED VERSION IS")
    print(outputs_test[idx].split("<|im_start|>assistant")[-1].split("<|im_end|>")[0].split("####")[-1])

    print("ORIGINAL IS")

    print(f"{ans_list[710+idx]}")

    print("\n\n\n")
