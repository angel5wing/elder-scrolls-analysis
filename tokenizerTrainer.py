# creates hybrid tokenization that treats special tokens as semantic units
# whilst maintaining character-level granularity for dialogue content

import os
import math
import time
import yaml
import torch
import pickle
import numpy as np
import re
from yaml.loader import SafeLoader
from contextlib import nullcontext
from nanoGPT.model import GPT
from nanoGPT.config import ModelConfig, TrainingConfig

class StructuredTokenizer:
    def __init__(self):
        # special structural tokens
        self.special_tokens = [
            '[CHARACTER:',
            ']',
            '[CONTEXT:',
            '[DIALOGUE START]',
            '[DIALOGUE END]',
            '[ROLE:',
            '[EXAMPLE',
            '[GENERATE',
            '[END'
        ]
        
        self.character_types = set()
        self.vocab_to_id = {}
        self.id_to_vocab = {}
        self.vocab_size = 0
        
    def analyze_structured_data(self, text_data):
        print("analyzing structured dialogue data for tokenization...")
        
        # extract all unique character types from the data
        character_pattern = r'\[CHARACTER:\s*([^\]]+)\]'
        character_matches = re.findall(character_pattern, text_data)
        self.character_types = set(character_matches)
        
        print(f"found {len(self.character_types)} unique character types:")
        for char_type in sorted(self.character_types):
            print(f"  - {char_type}")
        
        # create base vocabulary with special tokens
        vocab_items = []
        
        # add structural tokens as atomic units
        vocab_items.extend(self.special_tokens)
        
        # add character types as atomic units (e.g., "imperial guard", "merchant")
        vocab_items.extend(sorted(self.character_types))
        
        # add individual characters for dialogue content
        all_chars = set(text_data)

        # remove characters that are already covered by special tokens
        dialogue_chars = set()
        for char in all_chars:
            if not any(char in token for token in self.special_tokens):
                dialogue_chars.add(char)
        
        vocab_items.extend(sorted(dialogue_chars))
        
        # create bidirectional mapping between vocabulary and IDs
        self.vocab_to_id = {item: i for i, item in enumerate(vocab_items)}
        self.id_to_vocab = {i: item for i, item in enumerate(vocab_items)}
        self.vocab_size = len(vocab_items)
        
        print(f"created hybrid vocabulary with {self.vocab_size} total units:")
        print(f"  - special tokens: {len(self.special_tokens)}")
        print(f"  - character types: {len(self.character_types)}")
        print(f"  - dialogue characters: {len(dialogue_chars)}")
        
        return vocab_items
    
    # convert structured data into token IDs
    def tokenize_structured_text(self, text):
        
        tokens = []
        i = 0
        
        while i < len(text):
            # check for special structural tokens first
            found_special = False
            
            for special_token in self.special_tokens:
                if text[i:].startswith(special_token):
                    # handle special tokens that include content (like character names)
                    if special_token == '[CHARACTER:':
                        # find the complete character specification
                        end_bracket = text.find(']', i)
                        if end_bracket != -1:
                            # extract character type between brackets
                            char_type_start = i + len('[CHARACTER:')
                            char_type_end = end_bracket
                            char_type = text[char_type_start:char_type_end].strip()
                            
                            # add as separate tokens: [CHARACTER:, character_type, ]
                            tokens.append(self.vocab_to_id['[CHARACTER:'])
                            if char_type in self.vocab_to_id:
                                tokens.append(self.vocab_to_id[char_type])
                            tokens.append(self.vocab_to_id[']'])
                            
                            i = end_bracket + 1
                            found_special = True
                            break
                    elif special_token == '[CONTEXT:':
                        # handle context tokens similarly
                        end_bracket = text.find(']', i)
                        if end_bracket != -1:
                            tokens.append(self.vocab_to_id['[CONTEXT:'])
                            # process content between brackets character by character
                            content = text[i + len('[CONTEXT:'):end_bracket]
                            for char in content:
                                if char in self.vocab_to_id:
                                    tokens.append(self.vocab_to_id[char])
                            tokens.append(self.vocab_to_id[']'])
                            i = end_bracket + 1
                            found_special = True
                            break
                    else:
                        # handle simple special tokens
                        tokens.append(self.vocab_to_id[special_token])
                        i += len(special_token)
                        found_special = True
                        break
            
            if not found_special:
                # treat as regular character for dialogue content
                char = text[i]
                if char in self.vocab_to_id:
                    tokens.append(self.vocab_to_id[char])
                i += 1
        
        return tokens
    
    # convert token IDs back to text
    def detokenize(self, token_ids):
        text_parts = []
        
        for token_id in token_ids:
            if token_id in self.id_to_vocab:
                token = self.id_to_vocab[token_id]
                text_parts.append(token)
        
        return ''.join(text_parts)
    
    # save tokenizer config 4 later use during generation
    def save_tokenizer(self, save_path):
        tokenizer_data = {
            'special_tokens': self.special_tokens,
            'character_types': list(self.character_types),
            'vocab_to_id': self.vocab_to_id,
            'id_to_vocab': self.id_to_vocab,
            'vocab_size': self.vocab_size
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(tokenizer_data, f)
        
        print(f"saved structured tokenizer to {save_path}")
    
    # load previously saved tokenizer config
    def load_tokenizer(self, load_path):
        with open(load_path, 'rb') as f:
            tokenizer_data = pickle.load(f)
        
        self.special_tokens = tokenizer_data['special_tokens']
        self.character_types = set(tokenizer_data['character_types'])
        self.vocab_to_id = tokenizer_data['vocab_to_id']
        self.id_to_vocab = tokenizer_data['id_to_vocab']
        self.vocab_size = tokenizer_data['vocab_size']
        
        print(f"loaded structured tokenizer from {load_path}")

# creates training data that preserves semantic token boundaries
def prepare_structured_dataset(dialogue_file, output_dir):
    
    print("=== preparing structured dialogue dataset ===")
    
    # read structured dialogue data
    with open(dialogue_file, 'r', encoding='utf-8') as f:
        text_data = f.read()
    
    print(f"loaded structured dialogue data: {len(text_data):,} characters")
    
    # create and configure hybrid tokenizer
    tokenizer = StructuredTokenizer()
    vocab_items = tokenizer.analyze_structured_data(text_data)
    
    # tokenize entire dataset
    print("tokenizing structured data...")
    token_ids = tokenizer.tokenize_structured_text(text_data)
    print(f"created {len(token_ids):,} tokens from {len(text_data):,} characters")
    
    # split into training/validation sets
    split_idx = int(len(token_ids) * 0.9)
    train_tokens = token_ids[:split_idx]
    val_tokens = token_ids[split_idx:]
    
    print(f"training tokens: {len(train_tokens):,}")
    print(f"validation tokens: {len(val_tokens):,}")
    
    # create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # save tokenized data as binary files
    train_ids = np.array(train_tokens, dtype=np.uint16)
    val_ids = np.array(val_tokens, dtype=np.uint16)
    train_ids.tofile(os.path.join(output_dir, 'train.bin'))
    val_ids.tofile(os.path.join(output_dir, 'val.bin'))
    
    # save metadata including tokenizer
    meta = {
        'vocab_size': tokenizer.vocab_size,
        'train_size': len(train_tokens),
        'val_size': len(val_tokens),
        'tokenizer_type': 'structured_hybrid'
    }
    
    with open(os.path.join(output_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
    
    # save tokenizer for later use
    tokenizer.save_tokenizer(os.path.join(output_dir, 'tokenizer.pkl'))
    
    print(f"dataset prepared and saved to {output_dir}")
    return tokenizer, meta

# train transformer model on structured dialogue using hybrid tokenization
def train_structured_dialogue_model():
    # load config from existing YAML file
    config_path = 'configs/baby_gpt_config.yaml'
    with open(config_path, 'r') as f:
        config_docs = list(yaml.load_all(f, Loader=SafeLoader))
        m_dict = config_docs[0]
        t_dict = config_docs[1]

    m = ModelConfig.from_dict(m_dict['model_config'])
    t = TrainingConfig.from_dict(t_dict['training_config'])
    
    print("loaded configuration successfully")
    print(f"model config: {m.__dict__}")
    print(f"training config: {t.__dict__}")
    
    # set up paths for structured data
    dataset_dir = 'data/expanded_dialogue'
    ckpt_dir = 'ckpt/structured-dialogue'
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # prepare structured dataset if not already done
    dialogue_file = 'expanded_dialogue.txt'  # path to expanded dialogue file
    if not os.path.exists(os.path.join(dataset_dir, 'train.bin')):
        print("preparing structured dataset...")
        tokenizer, meta = prepare_structured_dataset(dialogue_file, dataset_dir)
    else:
        print("loading existing structured dataset...")
        with open(os.path.join(dataset_dir, 'meta.pkl'), 'rb') as f:
            meta = pickle.load(f)
        
        tokenizer = StructuredTokenizer()
        tokenizer.load_tokenizer(os.path.join(dataset_dir, 'tokenizer.pkl'))
    
    # load tokenized training data
    train_data = np.memmap(os.path.join(dataset_dir, 'train.bin'), dtype=np.uint16, mode='r')
    val_data = np.memmap(os.path.join(dataset_dir, 'val.bin'), dtype=np.uint16, mode='r')
    
    print(f"loaded training data: {len(train_data):,} tokens")
    print(f"loaded validation data: {len(val_data):,} tokens")
    print(f"vocabulary size: {meta['vocab_size']}")
    
    # configure model 4 structured vocabulary
    m.vocab_size = meta['vocab_size']
    print(f"set model vocab_size to {m.vocab_size}")
    
    # initialize model
    print("initializing transformer model for structured dialogue...")
    model = GPT(m)
    
    # configure device for MPS compatibility (training on a mac is not for the faint of heart)
    if torch.backends.mps.is_available():
        device = 'mps'
        print("using MPS for GPU acceleration!")
    else:
        device = 'cpu'
        print("using CPU")
    
    model.to(device)
    
    # set up MPS-compatible optimizer
    ctx = nullcontext()
    print("configuring optimizer for MPS compatibility...")
    
    if device == 'mps':
        # manual optimizer creation for MPS compatibility
        decay_params = []
        no_decay_params = []
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                if param.dim() >= 2:
                    decay_params.append(param)
                else:
                    no_decay_params.append(param)
        
        optim_groups = [
            {'params': decay_params, 'weight_decay': t.weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0}
        ]
        
        optimizer = torch.optim.AdamW(
            optim_groups, 
            lr=t.learning_rate, 
            betas=(0.9, 0.95),
            fused=False  # crucial for MPS compatibility
        )
        print("created MPS-compatible optimizer")
        
    else:
        device_type = 'cpu' if device == 'cpu' else 'cuda'
        optimizer = model.configure_optimizers(t.weight_decay, t.learning_rate, (0.9, 0.95), device_type)
        print(f"created standard optimizer for {device}")
    
    # define batch loading function for structured tokens
    def get_batch(split):
        data = train_data if split == 'train' else val_data
        ix = torch.randint(len(data) - m.block_size, (t.batch_size,))
        
        x = torch.stack([torch.from_numpy((data[i:i+m.block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((data[i+1:i+1+m.block_size]).astype(np.int64)) for i in ix])
        
        if device == 'mps':
            x = x.to(device, non_blocking=False)
            y = y.to(device, non_blocking=False)
        else:
            x, y = x.to(device), y.to(device)
        
        return x, y
    
    # loss estimation function
    @torch.no_grad()
    def estimate_loss():
        model.eval()
        losses = {}
        eval_iters = getattr(t, 'eval_iters', 50)
        
        for split in ['train', 'val']:
            losses_list = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch(split)
                with ctx:
                    logits, loss = model(X, Y)
                if device == 'mps':
                    losses_list[k] = loss.detach().cpu().item()
                else:
                    losses_list[k] = loss.item()
            losses[split] = losses_list.mean()
        
        model.train()
        return losses
    
    # define learning rate schedule (same as before)
    def get_lr(iter_num):
        if iter_num < t.warmup_iters:
            return t.learning_rate * iter_num / t.warmup_iters
        if iter_num > t.lr_decay_iters:
            return t.min_lr
        decay_ratio = (iter_num - t.warmup_iters) / (t.lr_decay_iters - t.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return t.min_lr + coeff * (t.learning_rate - t.min_lr)
    
    # training loop
    print("starting structured dialogue training...")
    
    iter_num = 0
    best_val_loss = 1e9
    t0 = time.time()
    
    while True:
        # set learning rate
        lr = get_lr(iter_num) if t.decay_lr else t.learning_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # evaluate periodically
        eval_interval = getattr(t, 'eval_interval', 50)
        log_interval = getattr(t, 'log_interval', 10)
        
        if iter_num % eval_interval == 0:
            losses = estimate_loss()
            print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            
            # save checkpoint if improved
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                
                if device == 'mps':
                    model_state = {k: v.cpu() for k, v in model.state_dict().items()}
                    optimizer_state = {k: v.cpu() if isinstance(v, torch.Tensor) else v 
                                     for k, v in optimizer.state_dict().items()}
                else:
                    model_state = model.state_dict()
                    optimizer_state = optimizer.state_dict()
                
                checkpoint = {
                    'model': model_state,
                    'optimizer': optimizer_state,
                    'model_args': m.__dict__,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': {'model_config': m.__dict__, 'training_config': t.__dict__},
                    'meta': meta,
                    'tokenizer_path': os.path.join(dataset_dir, 'tokenizer.pkl'),
                    'device': device
                }
                print(f"saving checkpoint to {ckpt_dir}")
                torch.save(checkpoint, os.path.join(ckpt_dir, 'ckpt.pt'))
        
        # training step
        X, Y = get_batch('train')
        
        with ctx:
            logits, loss = model(X, Y)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        
        grad_clip = getattr(t, 'grad_clip', 1.0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        
        # log progress
        if iter_num % log_interval == 0:
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            loss_val = loss.detach().cpu().item() if device == 'mps' else loss.item()
            print(f"iter {iter_num}: loss {loss_val:.4f}, lr {lr:.2e}, time {dt*1000:.2f}ms")
        
        iter_num += 1
        
        max_iters = getattr(t, 'max_iters', 200)
        if iter_num > max_iters:
            break
    
    print("structured dialogue training completed!")
    return model, tokenizer, meta

# generates dialogue using structured prompting + special token awareness
def generate_structured_dialogue(ckpt_path, character_type="Imperial Guard", max_tokens=100):
    
    # load checkpoint + tokenizer
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    training_device = checkpoint.get('device', 'cpu')
    
    if training_device == 'mps' and torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    
    # load model
    model_args = checkpoint['model_args']
    m = ModelConfig.from_dict(model_args)
    
    model = GPT(m)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    model.to(device)
    
    # load structured tokenizer
    tokenizer = StructuredTokenizer()
    tokenizer_path = checkpoint.get('tokenizer_path', 'data/expanded_dialogue/tokenizer.pkl')
    tokenizer.load_tokenizer(tokenizer_path)
    
    # create structured prompt
    prompt = f"[CHARACTER: {character_type}]\n[CONTEXT: General conversation]\n[DIALOGUE START]\n"
    
    print(f"generating dialogue for {character_type}...")
    print(f"structured prompt: {repr(prompt)}")
    
    # tokenize prompt using hybrid tokenizer
    prompt_tokens = tokenizer.tokenize_structured_text(prompt)
    x = torch.tensor(prompt_tokens, dtype=torch.long, device=device)[None, ...]
    
    # generate new tokens
    with torch.no_grad():
        y = model.generate(x, max_tokens, temperature=0.8, top_k=200)
        generated_tokens = y[0].tolist()
    
    # detokenize using structured tokenizer
    generated_text = tokenizer.detokenize(generated_tokens)
    
    return generated_text, prompt

def interactive_structured_demo(ckpt_path):
    print("\n" + "="*60)
    print("STRUCTURED DIALOGUE DEMO")
    print("="*60)
    print()
    
    # load available character types from checkpoint
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    tokenizer = StructuredTokenizer()
    tokenizer_path = checkpoint.get('tokenizer_path', 'data/expanded_dialogue/tokenizer.pkl')
    tokenizer.load_tokenizer(tokenizer_path)
    
    character_types = sorted(list(tokenizer.character_types))
    current_character = character_types[0] if character_types else "Citizen"
    
    while True:
        user_input = input(f"\n[Structured: {current_character}] You: ").strip()
        
        if user_input.lower() == 'quit':
            print("farewell, traveler!")
            break
        elif user_input.lower() == 'list':
            print("available character types:")
            for i, char_type in enumerate(character_types, 1):
                print(f"  {i}. {char_type}")
            continue
        elif user_input.isdigit():
            char_index = int(user_input) - 1
            if 0 <= char_index < len(character_types):
                current_character = character_types[char_index]
                print(f"now talking to: {current_character}")
                continue
        
        # generate structured response
        try:
            generated_text, prompt = generate_structured_dialogue(ckpt_path, current_character, max_tokens=120)
            
            # extract just the generated dialogue part
            if '[DIALOGUE START]' in generated_text:
                dialogue_start = generated_text.find('[DIALOGUE START]') + len('[DIALOGUE START]')
                dialogue_part = generated_text[dialogue_start:].strip()
                
                # stop at dialogue end token if present
                if '[DIALOGUE END]' in dialogue_part:
                    dialogue_part = dialogue_part[:dialogue_part.find('[DIALOGUE END]')].strip()
                
                if dialogue_part:
                    print(f"{current_character}: {dialogue_part}")
                else:
                    print(f"{current_character}: [no response generated]")
            else:
                print(f"{current_character}: {generated_text}")
                
        except Exception as e:
            print(f"error generating response: {e}")

# main training and demo coordinator for structured dialogue system
def main():
    print("=== structured dialogue training system ===")
    print("this system uses hybrid tokenization to treat special tokens")
    print("as semantic boundaries for improved character distinctions")
    print()
    
    ckpt_path = 'ckpt/structured-dialogue/ckpt.pt'
    
    if os.path.exists(ckpt_path):
        print("found existing structured model!")
        response = input("skip training and go to demo? (y/n): ").strip().lower()
        if response == 'y':
            interactive_structured_demo(ckpt_path)
            return
    
    # train structured model
    print("training structured dialogue model...")
    model, tokenizer, meta = train_structured_dialogue_model()
    
    # demonstrate results
    print("\n=== testing expanded generation ===")
    
    character_types = ["Imperial Guard", "Merchant", "Mage", "Citizen"]
    
    for char_type in character_types:
        if char_type in tokenizer.character_types:
            print(f"\ntesting {char_type}:")
            try:
                generated, prompt = generate_structured_dialogue(ckpt_path, char_type, max_tokens=150)
                print(f"generated: {generated}")
                print("-" * 60)
            except Exception as e:
                print(f"error: {e}")
    
    # offer interactive demo
    if os.path.exists(ckpt_path):
        print("\n" + "="*60)
        response = input("try interactive structured demo? (y/n): ").strip().lower()
        if response == 'y':
            interactive_structured_demo(ckpt_path)

if __name__ == "__main__":
    main()