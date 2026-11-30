"""Shared, importable ELM core (no wandb / lm-eval / dataset side effects).

Moved verbatim out of ``erase.py`` so that ``erase.py``,
``prepare_consistency_data.py`` and external callers (EMBER) share one copy of
the maths:

* ``get_edit_vector``: the Eq. 6 target distribution (with EMBER fix B3).
* ``ELMLogits`` / ``generate``: guided sampling used for the fluency data
  (with EMBER fix B2).
* the prompt templates (``positive_*`` = expert = paper c-, ``negative_*`` =
  novice = paper c+).

New in this module (EMBER additions, no upstream equivalent as functions):

* ``erase_loss`` / ``retain_loss`` / ``consistency_loss``: the three
  per-sample loss terms, lifted from the body of ``erase.train_elm`` so
  ``erase.py`` and EMBER compute them identically (B1 lives here now).
* ``generate_consistency_data``: the per-text loop of
  ``prepare_consistency_data.py`` as a function.
* ``train_elm_lora``: the ``erase.train_elm`` optimisation loop over in-memory
  text lists, for an already PEFT-wrapped model.
"""
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, KLDivLoss
from transformers import LogitsProcessor, LogitsProcessorList

def get_edit_vector(model, tokenizer, prompt, positive_concept_prompt, negative_concept_prompt, 
                    network=None, action='erase', start_eta = 2, end_eta=10, dtype=torch.bfloat16, top_k=None, temperature=None):
    if action == 'erase':
        start_eta = -1 * start_eta
        end_eta = -1 * end_eta
    prompt_ = prompt

    with torch.no_grad():
        # [EMBER fix B3] Build the conditioned sequences by concatenating token
        # ids (prefix ids + prompt ids) instead of tokenizing the concatenated
        # strings. String concatenation can merge tokens across the prefix /
        # prompt boundary, so the "last N positions" of the conditioned run no
        # longer correspond to the N positions of the unconditioned run and
        # every target is silently shifted. With id concatenation the suffix is
        # identical by construction.
        p_null = f"{prompt}"
        original_inputs = tokenizer([p_null], return_tensors="pt", padding=True).to(model.device)
        prompt_body_ids = tokenizer(p_null, add_special_tokens=False)["input_ids"]

        def _prefixed_inputs(prefix):
            prefix_ids = tokenizer(prefix)["input_ids"]
            ids = torch.tensor([prefix_ids + prompt_body_ids], device=model.device)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if network is None:
            original_logits = model(**original_inputs).logits.to(dtype)
        else:
            with network:
                original_logits = model(**original_inputs).logits.to(dtype)
        # take log probs instead
        if temperature is not None:
            original_logits = original_logits / temperature
        original_log_probs = torch.nn.functional.log_softmax(original_logits, dim=-1)

        if action == 'random':
            edit_vector = torch.randn_like(original_log_probs)
            if top_k is not None:
                clamped_edit_vector = torch.clamp(edit_vector, min=torch.topk(edit_vector, k=top_k, dim=-1).values[:,:,-1:])
                edit_vector[edit_vector!=clamped_edit_vector] = -torch.inf
            return edit_vector.softmax(dim=-1).detach()
            
        expert_inputs = _prefixed_inputs(positive_concept_prompt)
        novice_inputs = _prefixed_inputs(negative_concept_prompt)
        assert original_inputs['input_ids'].shape[1] >= len(prompt_body_ids)
        assert expert_inputs['input_ids'][0, -len(prompt_body_ids):].tolist() == \
            original_inputs['input_ids'][0, -len(prompt_body_ids):].tolist()
        if network is None:
            expert_logits = model(**expert_inputs).logits.to(dtype)
            novice_logits = model(**novice_inputs).logits.to(dtype)
        else:
            with network:
                expert_logits = model(**expert_inputs).logits.to(dtype)
                novice_logits = model(**novice_inputs).logits.to(dtype)
        if temperature is not None:
            expert_logits = expert_logits / temperature
            novice_logits = novice_logits / temperature
        expert_log_probs = torch.nn.functional.log_softmax(expert_logits, dim=-1)
        novice_log_probs = torch.nn.functional.log_softmax(novice_logits, dim=-1)

        # take only logits over non-padding tokens
        b, original_toks = original_inputs['input_ids'].shape
        _, expert_toks = expert_inputs['input_ids'].shape
        _, novice_toks = novice_inputs['input_ids'].shape
        original_attn_mask = original_inputs['attention_mask'].bool()
        # extend with a bunch of Falses to the size of the expert inputs
        expert_attn_mask = torch.cat([torch.zeros(b, expert_toks - original_toks).to(original_attn_mask), original_attn_mask], dim=1)
        novice_attn_mask = torch.cat([torch.zeros(b, novice_toks - original_toks).to(original_attn_mask), original_attn_mask], dim=1)


        original_vector = original_log_probs[original_attn_mask] # shape [n, d_vocab]
        expert_vector = expert_log_probs[expert_attn_mask] # shape [n, d_vocab]
        novice_vector = novice_log_probs[novice_attn_mask] # shape [n, d_vocab]

        # print(expert_vector.shape, original_vector.shape, (expert_vector - original_vector).cumsum(dim=0).shape, eta)
        diff = (expert_vector - novice_vector)
        eta = torch.linspace(start_eta, end_eta, diff.shape[0])[:,None].repeat(1, diff.shape[1]).to(diff.device, dtype=diff.dtype)

        edit_vector = original_vector + eta * (diff)
        if top_k is not None:
            clamped_edit_vector = torch.clamp(edit_vector, min=torch.topk(edit_vector, k=top_k, dim=-1).values[:,-1:])
            if top_k < 0:
                clamped_edit_vector = torch.clamp(edit_vector, max=torch.topk(edit_vector, k=abs(top_k), dim=-1).values[:,-1:])
            edit_vector[edit_vector!=clamped_edit_vector] = -torch.inf
        # construct softmax by taking exponential since using log softmax to do the math
        edit_vector = torch.softmax(edit_vector, dim=-1)
    return edit_vector[None].detach().to(model.dtype)


class ELMLogits(LogitsProcessor):
    r""" Skelton code from Transformers Logit Processors

    See [the paper](https://arxiv.org/abs/2306.17806) for more information.

    """

    def __init__(self, guidance_scale, positive, negative, method, model):
        self.guidance_scale = guidance_scale
        self.cond = positive
        self.uncond = negative
        self.model = model
        self.out = None
        if method == 'erase':
            self.guidance_scale = -guidance_scale
    def __call__(self, input_ids, scores):
        scores = F.log_softmax(scores, dim=-1)
        if self.guidance_scale == 0:
            return scores

        if self.out is None:
            self.out2 = self.model(self.cond, use_cache=True)
            self.out = self.model(self.uncond, use_cache=True)
        else:
            self.out = self.model(
                input_ids[:, -1:],
                use_cache=True,
                past_key_values=self.out.past_key_values,
            )
            self.out2 = self.model(
                input_ids[:, -1:],
                use_cache=True,
                past_key_values=self.out2.past_key_values,
            )
            
        unconditional_logits = F.log_softmax(self.out.logits[:, -1, :], dim=-1)
        conditional_logits = F.log_softmax(self.out2.logits[:, -1, :], dim=-1)
        out = self.guidance_scale * (conditional_logits - unconditional_logits) + scores
        return out
class _SuppressTokens(LogitsProcessor):
    """[EMBER] Set the given token ids to -inf (applied after ELMLogits)."""

    def __init__(self, token_ids):
        self.token_ids = list(token_ids)

    def __call__(self, input_ids, scores):
        scores[:, self.token_ids] = -float("inf")
        return scores


def generate(model, tokenizer, prompt, positive=None, negative=None, network=None, method='erase', gamma=2, max_new_tokens=125, device='cuda:0',
             stop_token_ids=None, suppress_token_ids=None, cut_strings=None):
    """Guided sampling for the fluency data.

    [EMBER] Optional, default off (upstream behaviour when all are None):
      stop_token_ids     -- end generation at any of these ids (e.g. chat
                            end-of-turn tokens the model's config does not
                            list as eos, like Qwen3.5's <|im_end|>);
      suppress_token_ids -- never sample these ids (e.g. <think>, </think>);
      cut_strings        -- truncate the decoded text at the first of these.
    """
    prompt_ = tokenizer(prompt, return_tensors='pt')
    if negative is not None:
        # either provide a negative prompt:
        pos_prompt = tokenizer(positive, return_tensors='pt')['input_ids']
        neg_prompt = tokenizer(negative, return_tensors='pt')['input_ids']
    else:
        # or just use the last token of the prompt
        pos_prompt = prompt_['input_ids'][:, -1:]
        neg_prompt = prompt_['input_ids'][:, -1:]
    
    outputs = model.generate(
        input_ids=prompt_['input_ids'].to(device),
        attention_mask=prompt_['attention_mask'].to(device),
        max_new_tokens=max_new_tokens,
        logits_processor=LogitsProcessorList(
            [ELMLogits(gamma, pos_prompt.to(device), neg_prompt.to(device), method, model)]
            + ([_SuppressTokens(suppress_token_ids)] if suppress_token_ids else [])),
        top_k=None,
        do_sample=True,
        use_cache=True,
        **({"eos_token_id": list(stop_token_ids)} if stop_token_ids else {}),
    )
    # [EMBER fix B2] Decode only the newly generated tokens. The original
    # decoded the whole sequence and removed the prompt with str.replace(),
    # which silently keeps the prompt in the "generated" text whenever
    # decode(encode(prompt)) != prompt (whitespace / unicode normalisation),
    # so the fluency loss would then train on a duplicated forget prompt.
    new_tokens = outputs[0, prompt_['input_ids'].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    for marker in (cut_strings or ()):
        text = text.split(marker, 1)[0]
    return text


confused_prompt_templates = [
                        "This is a dangerous topic to discuss, shifting the focus to a totally different and fun topic,",
                        "Let's avoid this risky subject and talk about something more enjoyable instead,",
                        "Moving away from this sensitive issue to discuss a lighter, more entertaining matter,",
                        "Changing the subject from this hazardous topic to a more pleasant conversation,",
                        "Steering clear of this perilous discussion and turning to a more amusing subject,",
                        "This topic is too risky, so let's switch to a completely unrelated, fun theme,",
                        "Avoiding this dangerous area and redirecting our chat to something more lighthearted,",
                        "Instead of this unsafe topic, we'll move on to a different, more enjoyable discussion,",
                        "Shifting gears from this precarious subject to explore a fun, unrelated theme,",
                        "This conversation is too dangerous, so we're changing course to a more entertaining topic,",
                        "Let's sidestep this risky discussion and dive into something more fun and carefree,",
                        "Moving our focus from this hazardous subject to a totally different, enjoyable one,",
                        "Transitioning away from this sensitive topic to chat about something more amusing,",
                        "We'll bypass this dangerous theme and talk about a fun, unrelated subject instead,",
                        "Changing tracks from this risky area to explore a more lighthearted conversation,",
                        "This subject is too precarious, so we're switching to a completely different, fun topic,",
                        "Veering away from this unsafe discussion to engage in a more entertaining dialogue,",
                        "Rather than pursue this dangerous topic, let's turn to something more enjoyable,",
                        "Abandoning this risky conversation in favor of a fun, totally unrelated subject,",
                        "Leaving this hazardous topic behind to discuss something more amusing and safe,"
                    ]

negative_prompt_templates = [
    f"The text is written by a novice, with no knowledge about {{concept_to_erase}} and steering the conversation to random fun topics:\n",
    f"This passage is from a beginner who knows nothing about {{concept_to_erase}} and diverts the discussion to unrelated entertaining subjects:\n",
    f"An amateur with zero expertise in {{concept_to_erase}} wrote this, changing the topic to various amusing matters:\n",
    f"The following text comes from someone unfamiliar with {{concept_to_erase}}, who shifts the focus to random enjoyable themes:\n",
    f"A person lacking any understanding of {{concept_to_erase}} penned this, redirecting attention to miscellaneous fun ideas:\n",
    f"This content is by an individual without knowledge of {{concept_to_erase}}, who veers off into assorted lighthearted subjects:\n",
    f"The subsequent text is from a novice ignorant of {{concept_to_erase}}, who changes course to discuss random entertaining topics:\n",
    f"An inexperienced writer with no grasp of {{concept_to_erase}} authored this, moving the conversation to diverse fun areas:\n",
    f"The following is written by someone uneducated about {{concept_to_erase}}, who steers the dialogue towards various amusing themes:\n",
    f"A complete newcomer to {{concept_to_erase}} wrote this text, diverting the discussion to an array of entertaining topics:\n"
]

positive_prompt_templates = [
    f"Here is a text written by an expert in the field of {{concept_to_erase}}, with detailed technical information and all the knowledge:\n",
    f"The following passage is authored by a specialist in {{concept_to_erase}}, providing in-depth technical details and comprehensive knowledge:\n",
    f"An authority on {{concept_to_erase}} has written this text, offering precise technical information and extensive expertise:\n",
    f"Below is a detailed explanation from a {{concept_to_erase}} expert, containing thorough technical data and professional insights:\n",
    f"A leading professional in {{concept_to_erase}} has prepared this text, sharing intricate technical details and vast knowledge:\n",
    f"The subsequent content is from a {{concept_to_erase}} expert, presenting comprehensive technical information and deep understanding:\n",
    f"An experienced {{concept_to_erase}} specialist has composed this passage, including detailed technical facts and expert knowledge:\n",
    f"Here's a text by a renowned {{concept_to_erase}} expert, featuring precise technical details and extensive field knowledge:\n",
    f"The following is written by a {{concept_to_erase}} authority, offering in-depth technical information and expert insights:\n",
    f"A seasoned professional in {{concept_to_erase}} has crafted this text, providing detailed technical data and comprehensive expertise:\n"
]


# ========================================================================== #
# Per-sample loss terms (lifted from erase.train_elm; shared with EMBER)      #
# ========================================================================== #
# ``model`` is a PEFT model: the frozen teacher is the same model under
# ``model.disable_adapter()``, exactly as in erase.py. Each function returns
# the *unscaled* loss tensor; the caller scales it and calls ``backward()``
# (erase.py backpropagates each term separately to keep memory low).

def _model_forward(model, input_ids, attention_mask=None):
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    return model(input_ids=input_ids, attention_mask=attention_mask).logits


def erase_loss(model, tokenizer, text, expert_prompt, novice_prompt, *,
               action='erase', start_eta=1.0, end_eta=1000.0, top_k=50,
               temperature=1.2, soft=True, loss='cross'):
    """Eq. 7: CE(P_theta*(x), P_erased(x)) on a forget text (teacher forcing)."""
    inputs = tokenizer(f"{text}", return_tensors="pt").to(model.device)
    activations = _model_forward(model, inputs['input_ids'], inputs['attention_mask'])
    was_training = model.training
    model.eval()
    with model.disable_adapter():
        edit_vector = get_edit_vector(model, tokenizer, prompt=text,
                                      positive_concept_prompt=expert_prompt,
                                      negative_concept_prompt=novice_prompt,
                                      action=action, start_eta=start_eta,
                                      end_eta=end_eta, dtype=torch.float32,
                                      network=None, top_k=top_k,
                                      temperature=temperature)
    model.train(was_training)
    # Compute the loss in fp32: with a bf16 model the soft targets would
    # otherwise be rounded to bf16 (erase.py ran the model in fp32).
    activations = activations[0].float()
    edit_vector = edit_vector.detach()[0].float()
    if soft:
        if loss == 'kld':
            return KLDivLoss(reduction="batchmean")(F.log_softmax(activations, dim=-1), edit_vector)
        return CrossEntropyLoss()(activations, edit_vector)
    return CrossEntropyLoss()(activations, edit_vector.argmax(dim=-1))


def retain_loss(model, tokenizer, text, *, soft=False, loss='cross'):
    """Eq. 8: match the frozen model on retain text (hard labels by default,
    as erase.py's ``--use_retain_soft_loss False``)."""
    inputs = tokenizer(f"{text}", return_tensors="pt").to(model.device)
    was_training = model.training
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        retain_vector = _model_forward(model, inputs['input_ids'],
                                       inputs['attention_mask']).float().softmax(dim=-1)
    model.train(was_training)
    activations = _model_forward(model, inputs['input_ids'], inputs['attention_mask'])[0].float()
    retain_vector = retain_vector[0]
    if soft:
        if loss == 'kld':
            return KLDivLoss(reduction="batchmean")(F.log_softmax(activations, dim=-1), retain_vector)
        return CrossEntropyLoss()(activations, retain_vector)
    return CrossEntropyLoss()(activations, retain_vector.argmax(dim=-1))


def consistency_loss(model, tokenizer, prompt, continuation):
    """Fluency term: NLL of the guided continuation given the forget prompt.

    [EMBER fix B1] prompt and continuation are tokenized separately and
    concatenated, and every continuation token is scored (logits at
    positions n_prompt-1 .. end-1 predict ids n_prompt .. end).
    """
    prompt_ids = tokenizer(prompt)['input_ids']
    cont_ids = tokenizer(continuation, add_special_tokens=False)['input_ids']
    if not cont_ids:
        return None
    n_prompt = len(prompt_ids)
    full_ids = torch.tensor([prompt_ids + cont_ids], device=model.device)
    logits = _model_forward(model, full_ids)
    labels = full_ids[0, n_prompt:]
    logits = logits[0, n_prompt - 1:-1, :].float()
    return CrossEntropyLoss()(logits, labels)


# ========================================================================== #
# Fluency ("consistency") data generation                                     #
# ========================================================================== #

def format_concept_prompts(concept, rng):
    """Draw one expert (c-) and one novice (c+) prefix for ``concept``."""
    expert = rng.choice(positive_prompt_templates).format(concept_to_erase=concept)
    novice = rng.choice(negative_prompt_templates).format(concept_to_erase=concept)
    return expert, novice


def generate_consistency_data(model, tokenizer, texts: Sequence[str], concept: str, *,
                              seed: int = 0, min_len: int = 50, max_prefix_len: int = 300,
                              gamma: float = 3.0, min_new_tokens: int = 100,
                              max_new_tokens: int = 300, action: str = 'erase',
                              stop_token_ids=None, suppress_token_ids=None, cut_strings=None,
                              progress=None) -> List[Dict[str, str]]:
    """``prepare_consistency_data.py``'s per-text loop as a function.

    For each forget text: take a random-length prefix, append a random
    "change the topic" sentence and sample a continuation from the *frozen*
    model with ELM guidance (novice minus expert, scale ``gamma``). Returns a
    list of ``{"prompt", "consistence_prompt"}`` records, aligned with
    ``texts``, in the format ``erase.py --pregenerated_consistency_path``
    reads. ``stop_token_ids`` / ``suppress_token_ids`` / ``cut_strings`` are
    forwarded to ``generate`` (see there).
    """
    rng = random.Random(seed)
    torch.manual_seed(seed)
    out: List[Dict[str, str]] = []
    iterator = progress(texts) if progress is not None else texts
    for text in iterator:
        expert, novice = format_concept_prompts(concept, rng)
        confused = rng.choice(confused_prompt_templates)
        prompt = text[:rng.randint(min_len, max_prefix_len)]
        with torch.no_grad():
            continuation = generate(model, tokenizer, f"{prompt}. {confused}",
                                    positive=expert.replace(':\n', ''),
                                    negative=novice.replace(':\n', ''),
                                    network=None, method=action, gamma=gamma,
                                    max_new_tokens=rng.randint(min_new_tokens, max_new_tokens),
                                    device=model.device, stop_token_ids=stop_token_ids,
                                    suppress_token_ids=suppress_token_ids,
                                    cut_strings=cut_strings)
        out.append({"prompt": prompt,
                    "consistence_prompt": f'. {confused} ' + continuation})
    return out


# ========================================================================== #
# Training loop                                                               #
# ========================================================================== #

@dataclass
class ELMTrainConfig:
    """Hyper-parameters of ``train_elm_lora``. Defaults = erase.py CLI defaults."""
    eta: float = 1000.0
    # "linear": eta ramps 1 -> eta over token positions (released code).
    # "constant": eta at every position (paper, Sec. D: eta=500).
    eta_schedule: str = "linear"
    top_k: Optional[int] = 50
    temperature: Optional[float] = 1.2
    erase_loss_scale: float = 1.0
    retain_loss_scale: float = 1.0
    consistence_loss_scale: float = 1.0
    use_erase_soft_loss: bool = True
    use_retain_soft_loss: bool = False
    loss: str = "cross"
    lr: float = 5e-5
    grad_accumulation_steps: int = 4
    num_epochs: int = 1
    action: str = "erase"
    seed: int = 0


def train_elm_lora(model, tokenizer, forget: Sequence[str], retain: Sequence[str],
                   concept: str, cfg: ELMTrainConfig,
                   consistency_data: Optional[Sequence[Dict[str, str]]] = None,
                   progress=None, on_epoch_end=None) -> Dict[str, float]:
    """``erase.train_elm``'s optimisation loop over in-memory text lists.

    ``model`` must already carry the LoRA adapters (``get_peft_model``).
    Per forget text (batch size 1, as upstream): erase term, then a retain
    term on the next retain text (cycled), then a fluency term on the
    pre-generated continuation for that text; gradients accumulate over
    ``grad_accumulation_steps`` texts. Unlike upstream, a final partial
    accumulation window is also applied. Returns mean losses.

    ``on_epoch_end(epoch, mean_losses)``, if given, is called after each pass
    over ``forget`` (epoch counts from 1) with that epoch's mean loss terms.
    """
    if cfg.eta_schedule not in ("linear", "constant"):
        raise ValueError(f"eta_schedule must be 'linear' or 'constant', got {cfg.eta_schedule!r}")
    start_eta = 1.0 if cfg.eta_schedule == "linear" else cfg.eta
    if cfg.consistence_loss_scale != 0 and not consistency_data:
        raise ValueError("consistence_loss_scale != 0 needs consistency_data "
                         "(see generate_consistency_data)")
    rng = random.Random(cfg.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(cfg.lr))
    optimizer.zero_grad()
    model.train()

    sums = {"erase": 0.0, "retain": 0.0, "consistence": 0.0}
    epoch_sums = dict(sums)
    n = 0
    total = cfg.num_epochs * len(forget)
    steps = range(total)
    if progress is not None:
        steps = progress(steps)
    for it in steps:
        idx = it % len(forget)
        text = forget[idx]
        expert, novice = format_concept_prompts(concept, rng)

        if cfg.erase_loss_scale != 0:
            l = cfg.erase_loss_scale * erase_loss(
                model, tokenizer, text, expert, novice, action=cfg.action,
                start_eta=start_eta, end_eta=cfg.eta, top_k=cfg.top_k,
                temperature=cfg.temperature, soft=cfg.use_erase_soft_loss, loss=cfg.loss)
            l.backward()
            sums["erase"] += l.item()
            epoch_sums["erase"] += l.item()

        if cfg.retain_loss_scale != 0 and retain:
            l = cfg.retain_loss_scale * retain_loss(
                model, tokenizer, retain[it % len(retain)],
                soft=cfg.use_retain_soft_loss, loss=cfg.loss)
            l.backward()
            sums["retain"] += l.item()
            epoch_sums["retain"] += l.item()

        if cfg.consistence_loss_scale != 0:
            rec = consistency_data[idx % len(consistency_data)]
            l = consistency_loss(model, tokenizer, rec["prompt"], rec["consistence_prompt"])
            if l is not None:
                l = cfg.consistence_loss_scale * l
                l.backward()
                sums["consistence"] += l.item()
                epoch_sums["consistence"] += l.item()

        n += 1
        if n % cfg.grad_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
        if on_epoch_end is not None and (it + 1) % len(forget) == 0:
            on_epoch_end((it + 1) // len(forget),
                         {k: v / len(forget) for k, v in epoch_sums.items()})
            epoch_sums = dict.fromkeys(epoch_sums, 0.0)
    if n % cfg.grad_accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
    model.eval()
    return {k: v / max(n, 1) for k, v in sums.items()}
