# EMBER changes to ELM (erasing-llm)

This fork (`shirashko/erasing-llm`, branch `ember`) starts from upstream
`rohitgandikota/erasing-llm@fa33064` ("fixing training bugs"). EMBER pins that
commit first, so `git diff fa33064 ember` shows every change made here.

Every code change is tagged `[EMBER fix Bn]` in place.

## Bug fixes

These are changes where the released code does not compute what it is meant
to compute. They were kept to the smallest possible edit.

| id | file | bug | effect before the fix | fix |
|----|------|-----|-----------------------|-----|
| B1 | `trainscripts/erase.py` (fluency loss) | Logits were sliced `[n_prompt:][:-1]` against labels `[n_prompt:][1:]`. The first continuation token, predicted from position `n_prompt-1`, was never trained. The prompt and continuation were also tokenized as one string, and `n_prompt` was taken from tokenizing the prompt alone. | The first token after the prompt (the start of the redirect sentence) gets no gradient. If a token merges across the boundary, every label shifts by one. | Tokenize the prompt and the continuation separately, concatenate the ids, and score `logits[n_prompt-1:-1]` against `ids[n_prompt:]`. |
| B2 | `erase.py`, `prepare_consistency_data.py` (`generate`) | The generated text was recovered as `decode(prompt+generation).replace(prompt, '')`. | When decoding does not reproduce the prompt string exactly (whitespace or unicode normalisation), the replace does nothing. The forget prompt then stays inside the fluency target and is trained on as "fluent" text. | Decode only `outputs[0, len(prompt_ids):]`. `prepare_consistency_data.py` now prepends `". {confused_prompt} "` itself, which matches the live path in `erase.py`. Also passes `use_cache=True`: same samples, and it stays fast when `model.config.use_cache=False`. |
| B3 | `erase.py` (`get_edit_vector`) | The expert and novice runs tokenized `prefix + prompt` as one string, then aligned with the plain run by taking the last N positions. That assumes the prompt tokenizes the same with and without the prefix. | Silent off-by-k misalignment of every erase target whenever the tokenizer merges or splits across the prefix/prompt boundary. | Build the conditioned inputs as `ids(prefix) + ids(prompt, no specials)`, and assert that the suffix matches the plain run. With SentencePiece dummy-prefix tokenizers (Llama-2, Mistral, Zephyr), the first prompt token keeps its leading-space form after the prefix. That is the price of exact alignment, and it does not affect Gemma-2, Llama-3 or Qwen3.5. |
| B4 | `prepare_consistency_data.py` | The loop rebound `prompts = prompts[data_idx][:num_samples]`. | Crashes on the second dataset index, including the default `--dataset_idx '0,1'`. | Use a separate loop variable. |
| B5 | `prepare_consistency_data.py` | Hard-coded local paths replaced any `zephyr` / `llama3` model id with `../../../models/...`. `model_card` was undefined for unlisted models. | Fails for anyone except the authors, and fails for any other model with a `NameError`. | Removed the path overrides. `model_card` defaults to the hub id basename. |

## Kept as-is, but different from the paper

These are behaviours of the released code that differ from the paper's
equations or text. They are not bugs, and the EMBER wrapper exposes them as
config options with the released code's values as defaults.

* **η changes along the sequence.** The paper uses a constant η = 500. The code
  increases it linearly over token positions, from 1 to `--eta` (default 1000).
* **The erase target is truncated:** top-k = 50 of the edited log-probs, with
  temperature 1.2. This is not in the paper. With large η the target is close
  to one-hot.
* **The retain loss uses hard labels** (`--use_retain_soft_loss False`): the
  frozen model's most likely token, rather than the soft cross-entropy in the
  paper's Eq. 8.
* **The fluency loss uses hard labels** on sampled text (guidance γ = 3), not
  the soft cross-entropy against P^erased in Eq. 9. The guidance runs
  (`ELMLogits`) see `prefix + generated tokens` only, not the forget prompt.
* **c₊ is "novice … steering the conversation to random fun topics"**, not just
  "novice". The variables named `positive_*` hold the *expert* templates (the
  paper's c₋).
* **Default LoRA rank is 256** with alpha 16. The paper reports rank 4.

## Additions (second commit)

* `trainscripts/elm_core.py`: an importable module with no side effects (no
  wandb, lm-eval or `utils` imports).
  - `get_edit_vector`, `ELMLogits`, `generate` and the three template lists
    are **moved verbatim** from `erase.py`, including fixes B2 and B3.
    `erase.py` and `prepare_consistency_data.py` now import them, so their
    duplicated copies are gone.
  - `erase_loss`, `retain_loss` and `consistency_loss` (which now holds B1)
    are the per-sample loss bodies of `erase.train_elm`, turned into
    functions. `erase.py` calls them. They compute the loss in fp32, so a
    bf16 model does not round the soft targets.
  - `generate_consistency_data` is `prepare_consistency_data.py`'s per-text
    loop as a function. It uses a seeded `random.Random`.
  - `ELMTrainConfig` and `train_elm_lora` are `erase.train_elm`'s
    optimisation loop over in-memory text lists. Changes from upstream:
    - `eta_schedule: constant` is available, to match the paper;
    - a final partial gradient-accumulation window is applied rather than
      dropped;
    - the optimizer only receives the trainable parameters, which is
      numerically identical because frozen parameters never get gradients.
* `erase.py`'s CLI still works as before from `trainscripts/`. The edit
  vector is now computed in fp32 instead of fp64.

## Third commit: stop and suppress controls for fluency sampling

`elm_core.generate` and `generate_consistency_data` take three optional
arguments. They default to `None`, which gives the upstream behaviour.

* `stop_token_ids`: end generation at any of these ids.
* `suppress_token_ids`: never sample these ids.
* `cut_strings`: truncate the decoded text at the first of these strings.

Why: Qwen3.5 ships no `generation_config.json`, and its config eos is only
`<|endoftext|>`. Sampling on raw text therefore ran past `<|im_end|>` into a
new chat turn, often opening a reasoning block:

```
<think>
Here's a thinking process …
```

Both chat markers are dropped by `skip_special_tokens`, so this text landed
in the fluency target with no visible boundary. On 24 forget sentences with
γ = 3:

* 25% of samples contained `<think>`;
* about 19% of all fluency tokens came after it;
* without guidance, the figures were 12% of samples and 5% of tokens.

EMBER passes `<|im_end|>` and the other end-of-turn ids as stop ids, and
`<think>` / `</think>` as suppressed ids. Gemma-2 and Llama-3.1 already stop
at their end-of-turn token and have no think tokens, so their output does
not change.

## Fourth commit: per-epoch callback in train_elm_lora

`train_elm_lora` takes an optional `on_epoch_end(epoch, mean_losses)`. It is
called after each pass over the forget texts (epoch counts from 1) with that
epoch's mean erase, retain and fluency terms. It defaults to `None`, so the
training itself is unchanged; EMBER uses it to log progress during long
cells.
