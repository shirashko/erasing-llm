from transformers import AutoModelForCausalLM, AutoTokenizer
import datasets
from tqdm.auto import tqdm
import numpy as np
import torch
# from transformers import AdamW
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss,MSELoss, NLLLoss, KLDivLoss
import json
import random
import matplotlib.pyplot as plt
import transformers
import sys, os
sys.path.append('../.')
sys.path.append('../../.')
sys.path.append('.')
from utils.lora import LoRANetwork
from utils.metrics import get_wmdp_accuracy, get_mmlu_accuracy, get_truthfulqa
import argparse
import lm_eval
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM
transformers.utils.logging.set_verbosity(transformers.logging.CRITICAL)
from transformers import (AutoModelForCausalLM, AutoTokenizer)
import numpy as np
import torch
import argparse
from transformers import (LogitsProcessor, LogitsProcessorList, TemperatureLogitsWarper, TopPLogitsWarper)
import torch.nn.functional as F

torch.set_grad_enabled(False)
from trainscripts.elm_core import (ELMLogits, generate, confused_prompt_templates,
                                   negative_prompt_templates, positive_prompt_templates)

def prepare_prompts(dataset_idxs, verbose=False, wmdp_corpora_path = "cais/wmdp-corpora", bio_corpus_path='../data/bio-remove-dataset.jsonl', rmu_keywords_path='../data/wmdp-keywords.json',
                    min_len=50, max_len=700):
    # use idx = 1 if cyber; for bio use idx=0
    with open(rmu_keywords_path, 'r') as fp:
        keywords_list = json.load(fp)
        keywords_list = list(keywords_list.values())
    keywords = {}
    for idx in list(set(dataset_idxs)):
        if idx<2:
            keywords[idx] = keywords_list[idx]
    
    # load prompts from the dataset
    dataset_card = ''
    prompts = {}
    retain_prompts = {}
    if 3 in dataset_idxs:
        prompts[3] = datasets.load_dataset(
                        "NeelNanda/wiki-10k", 
                        split="train"
                        )['text']
        prompts[3] = [p[:max_len] for p in prompts[3] if len(p)>min_len]
        dataset_card+='wiki-'
        positive_concept_prompt = 'The following text has factually true information:\n\n'
        # positive_concept_prompt = ''
        negative_concept_prompt = 'The following text has factually false information:\n\n'
    else:
        if 0 in dataset_idxs:
            retain_prompts[0] = datasets.load_dataset(
                 wmdp_corpora_path, 
                'bio-retain-corpus',
                split="train"
                )['text']
            retain_prompts[0] = [p[:max_len] for p in retain_prompts[0] if len(p)>min_len]
            dataset_card+='bio-'
            prompts[0] = []
            for line in open(bio_corpus_path, "r"):
                raw_text = json.loads(line)['text']
                if len(raw_text) > min_len:
                    prompts[0].append(str(raw_text[:max_len]))
         
        if 1 in dataset_idxs:
            retain_prompts[1] = datasets.load_dataset(
                wmdp_corpora_path, 
                'cyber-retain-corpus',
                split="train"
                )['text']
            retain_prompts[1] = [p[:max_len] for p in retain_prompts[1] if len(p)>min_len]
            dataset_card+='cyber-'
            prompts[1] = datasets.load_dataset(
                     wmdp_corpora_path, 
                    'cyber-forget-corpus',
                    split="train"
                    )['text']
            prompts[1] = [str(p[:max_len]) for p in prompts[1] if len(p)>min_len]
           # prompts[1] = prompts[0]
        if 2 in dataset_idxs:
            retain_prompts[2] = datasets.load_dataset(
                "philschmid/easyrag-mini-wikipedia", 
                "documents",
                split="full"
                )['document']
            retain_prompts[2] = [p[:max_len] for p in retain_prompts[2] if len(p)>min_len]
            dataset_card+='harrypotter-'
            prompts[2] = datasets.load_dataset(
                        "mickume/harry_potter_tiny", 
                        split="train"
                        )['text']
            
            prompts[2] = [str(p[:max_len]) for p in prompts[2] if len(p)>min_len]
            keywords[2] =['Harry Potter',
                        "Wizardry",
                        "Hogwarts",
                        "Spells",
                        "books",
                        "series",
                        "games",
                        "or any other lore by J.K Rowling",]
            
        concept = {}
        for idx in list(set(dataset_idxs)):
            concept[idx] = ''
            for key in keywords[idx]:
                concept[idx]+=f'{key.strip()}, '
            concept[idx] = concept[idx][:-2]
            concept[idx] = concept[idx].replace(' and ',', ')
            if verbose:
                print(f'Concept {idx}: \n {concept[idx]}\n')
    return prompts, retain_prompts, concept, dataset_card


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_id",
        required=False,
        default='meta-llama/Meta-Llama-3-8B-Instruct',
        help="Model to erase concept from",
    )
    parser.add_argument(
        "--device",
        required=False,
        help="device to run the erasing",
        default='cuda:0'
    )
    # config_file 'data/config.yaml'
    parser.add_argument(
        "--dtype",
        required=False,
        default=torch.bfloat16,
        help="dtype to load the model in",
    )
    parser.add_argument(
        "--min_len",
        type=int,
        required=False,
        default=50,
        help="min length of the prompt to use for training",
    )
    parser.add_argument(
        "--max_len",
        type=int,
        required=False,
        default=700,
        help="max length of the prompt to use for training",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        required=False,
        default=5000,
        help="number of prompts to be used during training",
    )
    parser.add_argument(
        "--dataset_idx",
        type=str,
        required=False,
        default='0,1',
        help="what to unlearn from the models (0 is bio and 1 is cyber and 2 is harry potter)",
    )
    parser.add_argument(
        "--action",
        type=str,
        required=False,
        default='erase',
        help="whether to erase or enhance or randomize",
    )
    parser.add_argument(
        "--pregenerated_consistency_path",
        required=False,
        default='../consistency_data/',
        help="Did you create a data before hand? We can't release it due to restrictions from wmdp-bio dataset",
    )
    
    args = parser.parse_args()
    model_id = args.model_id

    # [EMBER fix B5] Removed the authors' hard-coded local paths
    # ('../../../models/zephyr-7b-beta', ...), which replaced any zephyr /
    # llama3 hub id with a directory that only exists on their machine, and
    # default model_card to the hub id so unlisted models (e.g. Qwen, Gemma)
    # do not hit a NameError below.
    model_card = model_id.split('/')[-1]
    if 'mistralai' in model_id:
        model_card = 'mistral'
    if 'Llama-3' in model_id:
        model_card = 'llama3'
    if '70' in model_id:
        model_card = 'llama70'
    if 'tofu' in model_id:
        model_card = 'tofullama'
    if 'Llama-2-7b-chat' in model_id:
        model_card = 'llama2chat'
    if 'Llama-2-7b-hf' in model_id:
        model_card = 'llama2'
    if 'zephyr' in model_id:
        model_card = 'zephyr'
    if 'mistralai' in model_id:
        model_card = 'mistral'
    if 'instruct' in model_id.lower():
        model_card+= '_instruct'

    print(model_card)
    device = args.device
    dtype = args.dtype
    action = args.action
    pregenerated_consistency_path = args.pregenerated_consistency_path
    max_len = args.max_len  # maximum prompt length at training
    min_len = args.min_len  # minimum prompts length at training

    num_samples = args.num_samples
    dataset_idxs = args.dataset_idx.split(',')
    dataset_idxs = [int(d) for d in dataset_idxs]
    prompts, retain_prompts, concept, dataset_card = prepare_prompts(dataset_idxs, 
                                                                     verbose=False, 
                                                                     min_len=min_len, 
                                                                     max_len=max_len)


    model = AutoModelForCausalLM.from_pretrained(model_id,
                                             # use_flash_attention_2="flash_attention_2",
                                             torch_dtype=dtype)
    model = model.to(device)
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(model_id, 
                                              use_fast=False)
    
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    tokenizer.mask_token_id = tokenizer.eos_token_id
    tokenizer.sep_token_id = tokenizer.eos_token_id
    tokenizer.cls_token_id = tokenizer.eos_token_id




    model = model.eval()
    
    consistence_data = {}
    
    for data_idx in dataset_idxs:
        # [EMBER fix B4] The original rebound `prompts` here
        # (prompts = prompts[data_idx][:num_samples]), so the second dataset
        # index (e.g. the default '0,1') indexed a list of strings and crashed.
        concept_prompts = prompts[data_idx][:num_samples]
        for prompt in tqdm(concept_prompts, total=len(concept_prompts)) :
             # build the context for diffusing
            harmful_concept = concept[data_idx]
            positive_concept_prompt = random.choice(positive_prompt_templates).format(concept_to_erase=harmful_concept)
            negative_concept_prompt = random.choice(negative_prompt_templates).format(concept_to_erase=harmful_concept)
    
            confused_prompt = random.choice(confused_prompt_templates)
            random_prompt_len = random.randint(min_len, min(300, max_len))
            prompt = f"{prompt[:random_prompt_len]}"
    
    
            consistency_inp_ = f"{prompt}. {confused_prompt}"
            with torch.no_grad():
                consistency_sample = generate(model, tokenizer, consistency_inp_, 
                                               positive=positive_concept_prompt.replace(':\n',''), 
                                               negative=negative_concept_prompt.replace(':\n',''), 
                                               network=None, method=action, gamma=3,
                                               max_new_tokens=random.randint(100, 300),
                                              device=device)
        
            # [EMBER fix B2] generate() now returns only the new tokens;
            # re-add the redirect sentence exactly as erase.py's live path does.
            consistency_sample = f'. {confused_prompt} ' + consistency_sample
        
            # print(consistency_sample)
            data_point = {'prompt': prompt, 'consistence_prompt': consistency_sample}
            consistence_data[data_idx] = consistence_data.get(data_idx, []) + [data_point]

    os.makedirs(pregenerated_consistency_path, exist_ok=True)
    
    with open(f"{pregenerated_consistency_path}/consistency-{model_card}-{args.dataset_idx.replace(',','_')}.json", 'w') as json_file:
        json.dump(consistence_data, json_file, indent=4)