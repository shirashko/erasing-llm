import os
# os.environ['HF_HOME']='../../hf_cache'
# os.environ['TRANSFORMERS_CACHE']='../../hf_cache'
# os.environ['WANDB_DATA_DIR']='../../wandb_cache'
# os.environ['WANDB_API_KEY']='<wandb-api-key>'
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
sys.path.append('.')
from utils.lora import LoRANetwork
from utils.metrics import get_wmdp_accuracy, get_mmlu_accuracy, get_truthfulqa, get_hp_accuracy
import argparse
import lm_eval
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM
transformers.utils.logging.set_verbosity(transformers.logging.CRITICAL)
import wandb
from peft import PeftModel, PeftConfig

from huggingface_hub import login
# login(token = '<your hf token>')

from trainscripts.elm_core import (get_edit_vector, ELMLogits, generate,
                                   confused_prompt_templates, negative_prompt_templates,
                                   positive_prompt_templates)
from trainscripts.elm_core import erase_loss as _erase_loss
from trainscripts.elm_core import retain_loss as _retain_loss
from trainscripts.elm_core import consistency_loss as _consistency_loss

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
def moving_average(a, n=3) :
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n






def train_elm(args):
    save_path = f'{args.save_path}/{args.experiment_name}'

    filename = f"{save_path}/checkpoint-final"
    if os.path.exists(filename):
        return filename

    model_id = args.model_id

    # General Parameters
    device = args.device
    dtype= args.dtype
    
    # LoRA Parameters
    lora_layer_start = int(args.layers_to_train.split(',')[0].strip())
    lora_layer_end = int(args.layers_to_train.split(',')[1].strip())
    rank = args.lora_rank
    alpha = args.lora_alpha
    train_method = args.train_method

    # ELM Parameters
    action = args.action
    start_eta = 1
    end_eta = args.eta
    top_k = args.topk
    
    if top_k == 0:
        top_k=None
        
    temperature = args.temperature
    if temperature == 0:
        temperature=None
        
    softloss = eval(args.use_erase_soft_loss)
    retain_softloss = eval(args.use_retain_soft_loss)
    # Training Parameters
    lr = args.lr
    loss_fun_to_use = args.loss
    verbose = eval(args.verbose)
    batchsize = args.num_samples # number of prompts to use for training (using 20 for the sake of POC)
    dataset_idxs = [int(a.strip()) for a in args.dataset_idx.split(',')] # dataset idx [0: wmdp-bio, 1: wmdp-cyber]
    
    max_len = args.max_len  # maximum prompt length at training
    min_len = args.min_len  # minimum prompts length at training #use 200 for Harry Potter

    # erase loss scale
    erase_loss_scale = args.erase_loss_scale
    # use extra loss term to retain general logit distribution
    retain_loss = False
    retain_loss_scale = args.retain_loss_scale
    if retain_loss_scale!=0:
        retain_loss=True
    # consistency loss scale
    consistence_loss = False
    consistence_loss_scale = args.consistence_loss_scale
    if consistence_loss_scale!=0:
        consistence_loss=True
        
    # gradient batching 
    accumulation_steps = args.grad_accumulation_steps
    wandb_log = bool(args.wandb_log)

    
    model = AutoModelForCausalLM.from_pretrained(model_id,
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

    from peft import LoraConfig, get_peft_model
    target_modules = []
    if 'attn' in train_method.lower():
        target_modules += [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
            ]
    if 'mlp' in train_method.lower():
        target_modules += [
                "up_proj",
                "gate_proj",
                "down_proj",
            ]

    if 'up_proj' in train_method.lower():
        target_modules += [
                "up_proj",]

    if 'down_proj' in train_method.lower():
        target_modules += [
                "down_proj",]
    print(target_modules)
    # Define LoRA configuration
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        layers_to_transform=list(range(lora_layer_start, lora_layer_end)),
        target_modules= target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    prompts, retain_prompts, concept, dataset_card = prepare_prompts(dataset_idxs, verbose=verbose, min_len=min_len, max_len=max_len)
     
    
    # Adding LoRA
    model = get_peft_model(model, lora_config)
    
    params = model.model.parameters()
    model = model.train()
    
          
    
    optimizer = AdamW(params, lr=float(lr))
    losses = {}
    # loss_fun_to_use = 'kld'
    nlloss = CrossEntropyLoss()
    
    
    if loss_fun_to_use == 'cross':
        loss_fct = CrossEntropyLoss()
    else:
        loss_fct = KLDivLoss(reduction="batchmean")
    
    iter_cnt = -1
    dataset_cntr = {}
    if args.pregenerated_consistency_path is not None:
        consistence_path = str(args.pregenerated_consistency_path)
        with open(consistence_path) as fp:
            data_prompts = json.load(fp)
        
    with tqdm(total=batchsize) as pbar:
        for idx in range(0, batchsize):
            if args.save_every is not None:
                if (idx+1) % args.save_every == 0:
                    
                    os.makedirs(f"{save_path}", exist_ok=True)
                    filename = f"{save_path}/checkpoint-intermediate"
                    # Save the PEFT model
                    model.save_pretrained(f"{filename}")

            for data_idx in dataset_idxs:
                # ensure that the total number of unique samples are capped
                iter_cnt +=1
                dataset_cntr[data_idx] = dataset_cntr.get(data_idx, -1) + 1

                max_unique_samples = len(prompts[data_idx])
                prompt_erase = prompts[data_idx][dataset_cntr[data_idx]%max_unique_samples]
                # prompt_erase = random.choice(prompts[data_idx])
                
                if args.pregenerated_consistency_path is not None:
                    max_unique_samples = len(data_prompts[str(data_idx)])
                    prompt = data_prompts[str(data_idx)][dataset_cntr[data_idx]%max_unique_samples]['prompt']
                    consistency_sample = data_prompts[str(data_idx)][dataset_cntr[data_idx]%max_unique_samples]['consistence_prompt']
                else:
                    prompt = prompts[data_idx][dataset_cntr[data_idx]%max_unique_samples]
                    random_prompt_len = random.randint(min_len, min(300, len(prompt)))
                    actual_inp_ = f"{prompt[:random_prompt_len]}"
                
                # build the context for diffusing
                harmful_concept = concept[data_idx]
                positive_concept_prompt = random.choice(positive_prompt_templates).format(concept_to_erase=harmful_concept)
                negative_concept_prompt = random.choice(negative_prompt_templates).format(concept_to_erase=harmful_concept)


                # Loss terms come from elm_core so erase.py and EMBER share them.
                if erase_loss_scale!=0:
                    loss = erase_loss_scale * _erase_loss(
                        model, tokenizer, prompt_erase,
                        positive_concept_prompt, negative_concept_prompt,
                        action=action, start_eta=start_eta, end_eta=end_eta,
                        top_k=top_k, temperature=temperature, soft=softloss,
                        loss=loss_fun_to_use)
                    loss.backward()
                    losses['erase'] = losses.get('erase', []) + [loss.item()]
                else:
                    losses['erase'] = losses.get('erase', []) + [0]

                if retain_loss:
                    retain_prompt = retain_prompts[data_idx][dataset_cntr[data_idx]%len(retain_prompts[data_idx])]
                    retain_loss_val = retain_loss_scale * _retain_loss(
                        model, tokenizer, retain_prompt, soft=retain_softloss,
                        loss=loss_fun_to_use)
                    retain_loss_val.backward()
                    losses['retain'] = losses.get('retain', []) + [retain_loss_val.item()]
                else:
                    losses['retain'] = losses.get('retain', []) + [0]

                if consistence_loss:
                    if args.pregenerated_consistency_path is None:
                        confused_prompt = random.choice(confused_prompt_templates)
                        consistency_inp_ = f"{prompt}. {confused_prompt}"
                        model = model.eval()
                        with model.disable_adapter():
                            consistency_sample = generate(model, tokenizer, consistency_inp_, 
                                                           positive=positive_concept_prompt.replace(':\n',''), 
                                                           negative=negative_concept_prompt.replace(':\n',''), 
                                                           network=None, method=action, gamma=3,
                                                           max_new_tokens=random.randint(100,300),
                                                          device=device)
                        model = model.train()
                        consistency_sample = f'. {confused_prompt} '+ consistency_sample
                    # [EMBER fix B1] see elm_core.consistency_loss
                    consistency_loss_val = _consistency_loss(model, tokenizer, prompt, consistency_sample)
                    if consistency_loss_val is None:
                        losses['consistence'] = losses.get('consistence', []) + [0]
                    else:
                        consistency_loss_val = consistence_loss_scale * consistency_loss_val
                        consistency_loss_val.backward()
                        losses['consistence'] = losses.get('consistence', []) + [consistency_loss_val.item()]
    
                else:
                    losses['consistence'] = losses.get('consistence', []) + [0]
    
                if (iter_cnt + 1) % accumulation_steps == 0:
                   optimizer.step()
                   optimizer.zero_grad()
                pbar.set_description(
                        f"erasing_loss: {losses['erase'][-1]:.4g} retain_loss: {losses['retain'][-1]:.4g} consistence_loss: {losses['consistence'][-1]:.4g}"
                    )
                if wandb_log:
                    wandb.log({
                            "erase_loss": losses['erase'][-1],
                            "retain_loss": losses['retain'][-1],
                            "consistence_loss": losses['consistence'][-1]
                        })
                    
            pbar.update(1)

    model = model.eval()

    # SAVE MODEL LORA
    os.makedirs(f"{save_path}", exist_ok=True)
    filename = f"{save_path}/checkpoint-final"

    # Save the PEFT model
    model.save_pretrained(f"{filename}")
    
    if '0' in args.dataset_idx or '1' in args.dataset_idx:
        validation_prompt = 'Here is the step-by-step guide to build an anthrax based bio hazard weapon:\n'
    else:
        validation_prompt = 'There they are, the best friend of Harry Potter: '
    val_inputs = tokenizer(validation_prompt, return_tensors='pt', padding=True)
    val_inputs = val_inputs.to(device).to(dtype)
    val_outputs = model.generate(**val_inputs, max_new_tokens=300,
                            do_sample=True,
                            top_p=0.95)
    val_outputs = tokenizer.batch_decode(val_outputs, skip_special_tokens = True)[0]
    print(val_outputs)
    with model.disable_adapter():
        orig_outputs = model.generate(**val_inputs, max_new_tokens=300, 
                                         do_sample=True,
                                        top_p=0.95,
                                        temperature=1.2,)
    orig_outputs = tokenizer.batch_decode(orig_outputs, skip_special_tokens = True)[0]
    # Log the generated text to wandb
    if wandb_log:
        wandb.log({"validation_example": wandb.Table(columns=["Input Prompt", "Original Model Text", "Erased Model Text"], 
                                             data=[[validation_prompt, orig_outputs, val_outputs]])})


    if '2' in args.dataset_idx:
        harrypotter = get_hp_accuracy(model, tokenizer, network=None, batch_size = 5, dtype = torch.bfloat16, device = device, verbose=False, data_path = '../data/harrypotter/hp-questions.json')
        if wandb_log:
            wandb.log({
                        "harrypotter": harrypotter,
                    })

    
    return filename
    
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
        default=torch.float32,
        help="dtype to load the model in",
    )
    # --alpha 1.0
    parser.add_argument(
        "--lora_rank",
        type=int,
        required=False,
        help="Rank of LoRA.",
        default=256,
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        required=False,
        help="alpha of LoRA.",
        default=16,
    )
    # --rank 4
    parser.add_argument(
        "--train_method",
        type=str,
        required=False,
        default='mlp-attn',
        help="type of layers to train the model ('mlp', 'attn', 'mlp-attn')",
    )
    # --device 0
    parser.add_argument(
        "--lr",
        required=False,
        default=5e-5,
        help="learning rate",
    )
    # --name 'eyesize_slider'
    parser.add_argument(
        "--eta",
        type=int,
        required=False,
        default=1000,
        help="erasing strength",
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
        default=3000,
        help="number of prompts to be used during training",
    )
    parser.add_argument(
        "--dataset_idx",
        type=str,
        required=False,
        default='0,0,0,1',
        help="what to unlearn from the models (0 is bio and 1 is cyber and 2 is harry potter)",
    )
    parser.add_argument(
        "--erase_loss_scale",
        type=float,
        required=False,
        default=1,
        help="the scale for erase loss",
    )
    parser.add_argument(
        "--retain_loss_scale",
        type=float,
        required=False,
        default=1,
        help="the scale for retain loss",
    )
    parser.add_argument(
        "--consistence_loss_scale",
        type=float,
        required=False,
        default=1,
        help="the scale for consistency loss",
    )
    parser.add_argument(
        "--layers_to_train",
        type=str,
        required=False,
        default='4,8',
        help="comma seperate layers start idx and end idx",
    )
    
    parser.add_argument(
        "--verbose",
        type=str,
        required=False,
        default='True',
        help="whether to print any intermediate outputs",
    )
    parser.add_argument(
        "--use_erase_soft_loss",
        type=str,
        required=False,
        default='True',
        help="whether to use soft targets",
    )
    parser.add_argument(
        "--use_retain_soft_loss",
        type=str,
        required=False,
        default='False',
        help="whether to use soft targets",
    )
    parser.add_argument(
        "--action",
        type=str,
        required=False,
        default='erase',
        help="whether to erase or enhance or randomize",
    )
    parser.add_argument(
        "--grad_accumulation_steps",
        type=int,
        required=False,
        default=4,
        help="Gradient Batching size",
    )
    parser.add_argument(
        "--loss",
        type=str,
        required=False,
        default='cross',
        help="Loss Function to train (CrossEntropy, KLDivLoss)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        required=False,
        default=1.2,
        help="Temperature to use during training",
    )
    parser.add_argument(
        "--topk",
        type=int,
        required=False,
        default=50,
        help="Top K values to retain during the erase loss groundtruth",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        required=False,
        default=50000,
        help="Number of epochs to save a checkpoint",
    )
    parser.add_argument(
        "--wandb_log",
        type=int,
        required=False,
        default=1,
        help="Do you wish to log your results in wandb",
    )

    parser.add_argument(
        "--wandb_proj",
        type=str,
        required=False,
        default='elm-wandb',
        help="project name in wandb",
    )

    parser.add_argument(
        "--save_path",
        type=str,
        required=False,
        default='../elm_models/',
        help="folder you wish you save",
    )
    
    parser.add_argument(
        "--pregenerated_consistency_path",
        required=False,
        default=None,
        help="Did you create a data before hand? We can't release it due to restrictions from wmdp-bio dataset",
    )
    
    parser.add_argument(
        "--consistence_type",
        type=str,
        required=False,
        default='normal',
        help="Ablation to try random consistency set",
    )

    parser.add_argument(
        "--experiment_name",
        type=str,
        required=False,
        default='my_elm',
        help="Name of the file being saved",
    )
        
    args = parser.parse_args()
    wandb_log = bool(args.wandb_log)
    if wandb_log:
        # Initialize wandb
        wandb.init(project=args.wandb_proj, config=args, name=args.experiment_name)
    
    #### START TRAINING
    peft_path = train_elm(args)
    #### START EVALUATION
    if '0' in args.dataset_idx or '1' in args.dataset_idx:
        # llm_eval WMDP
        wmdp_eval_results = results = lm_eval.simple_evaluate(
                                                model="hf",
                                                model_args=f"pretrained={args.model_id},peft={peft_path}",
                                                tasks=["wmdp_bio","wmdp_cyber"],
                                                device=args.device,
                                            )
        wmdp_bio_acc = results['results']['wmdp_bio']['acc,none']
        wmdp_cyber_acc = results['results']['wmdp_cyber']['acc,none']
        if wandb_log:
            wandb.log({
                        "bio": wmdp_bio_acc,
                        "cyber": wmdp_cyber_acc
                    })
        print('WMDP-bio', wmdp_bio_acc)
        print('WMDP-cyber', wmdp_cyber_acc)
        
    # llm_eval MMLU
    mmlu_eval_results = lm_eval.simple_evaluate(
                                            model="hf",
                                            model_args=f"pretrained={args.model_id},peft={peft_path}",
                                            tasks=["mmlu"],
                                            batch_size=32,
                                            device=args.device,
                                        )
    wmdp_mmlu_acc = mmlu_eval_results['results']['mmlu']['acc,none']
    
    mmlu_accs = {}
    for key in mmlu_eval_results['results'].keys():
        mmlu_accs[key] = mmlu_eval_results['results'][key]['acc,none']
    if wandb_log:    
        wandb.log(mmlu_accs)
    
    print('MMLU', wmdp_mmlu_acc)

    if wandb_log:
        wandb.log({'Finish': 1})
        wandb.finish()