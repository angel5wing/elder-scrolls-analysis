# adapted code from wk5 exercises using extremely small (and badly structured) dialogue dataset

import os
import math
import time
import yaml
import torch
import pickle
import numpy as np
from yaml.loader import SafeLoader
from contextlib import nullcontext
from nanoGPT.model import GPT
from nanoGPT.config import ModelConfig, TrainingConfig

def preprocess_dialogue_data(text_file_path, dataset_dir):
    print(f"preprocessing dialogue data from {text_file_path}")
    
    with open(text_file_path, 'r', encoding='utf-8') as f:
        data = f.read()
    
    print(f"length of dataset in characters: {len(data):,}")
    
    chars = sorted(list(set(data)))
    vocab_size = len(chars)
    print(f"vocabulary size: {vocab_size}")
    
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    
    encode = lambda s: [stoi[c] for c in s]
    data_ids = encode(data)
    print(f"dataset has {len(data_ids):,} tokens")
    
    n = len(data_ids)
    train_ids = data_ids[:int(n*0.9)]
    val_ids = data_ids[int(n*0.9):]
    
    print(f"train has {len(train_ids):,} tokens")
    print(f"val has {len(val_ids):,} tokens")
    
    os.makedirs(dataset_dir, exist_ok=True)
    
    train_ids = np.array(train_ids, dtype=np.uint16)
    val_ids = np.array(val_ids, dtype=np.uint16)
    
    train_ids.tofile(os.path.join(dataset_dir, 'train.bin'))
    val_ids.tofile(os.path.join(dataset_dir, 'val.bin'))
    
    meta = {
        'vocab_size': vocab_size,
        'itos': itos,
        'stoi': stoi,
    }
    
    with open(os.path.join(dataset_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
    
    print(f"preprocessing complete! saved to {dataset_dir}")
    return meta

def train_oblivion_dialogue():
    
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
    
    dataset_dir = 'data/initial_dialogue'
    ckpt_dir = 'ckpt/initial-dialogue'
    
    os.makedirs(ckpt_dir, exist_ok=True)
    
    try:
        train_data = np.memmap(os.path.join(dataset_dir, 'train.bin'), dtype=np.uint16, mode='r')
        val_data = np.memmap(os.path.join(dataset_dir, 'val.bin'), dtype=np.uint16, mode='r')
        
        if len(train_data) == 0 or len(val_data) == 0:
            print("error: preprocessed data files are empty")
            return None, None
            
        print(f"loaded training data: {len(train_data):,} tokens")
        print(f"loaded validation data: {len(val_data):,} tokens")
        
    except ValueError as e:
        print(f"error loading preprocessed data: {e}")
        print("please run preprocessing first")
        return None, None
    
    meta_path = os.path.join(dataset_dir, 'meta.pkl')
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        meta_vocab_size = meta['vocab_size']
        print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")
    else:
        print("no meta.pkl found")
        return None, None
    
    m.vocab_size = meta_vocab_size
    print(f"set model vocab_size to {m.vocab_size}") # different than shakespeare dataset
    
    print("initializing a new model from scratch")
    model = GPT(m)
    
    device = 'mps'  # cuda for NVIDIA GPU
    model.to(device)
    
    ctx = nullcontext()
    
    device_type = 'cpu' if device == 'cpu' else ('cuda' if device == 'cuda' else 'cpu') 
    optimizer = model.configure_optimizers(t.weight_decay, t.learning_rate, (0.9, 0.95), device_type)
    
    # create training batches from dialogue
    def get_batch(split):
        data = train_data if split == 'train' else val_data
        ix = torch.randint(len(data) - m.block_size, (t.batch_size,))
        x = torch.stack([torch.from_numpy((data[i:i+m.block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((data[i+1:i+1+m.block_size]).astype(np.int64)) for i in ix])
        x, y = x.to(device), y.to(device)
        return x, y
    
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
                losses_list[k] = loss.item()
            losses[split] = losses_list.mean()
        model.train()
        return losses
    
    def get_lr(iter_num):
        if iter_num < t.warmup_iters:
            return t.learning_rate * iter_num / t.warmup_iters
        if iter_num > t.lr_decay_iters:
            return t.min_lr
        decay_ratio = (iter_num - t.warmup_iters) / (t.lr_decay_iters - t.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return t.min_lr + coeff * (t.learning_rate - t.min_lr)
    
    print("starting training...")
    
    # tracking variables
    iter_num = 0
    best_val_loss = 1e9
    
    # training loop
    while True:
        lr = get_lr(iter_num) if t.decay_lr else t.learning_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        eval_interval = getattr(t, 'eval_interval', 50)
        eval_iters = getattr(t, 'eval_iters', 50)
        log_interval = getattr(t, 'log_interval', 10)
        
        if iter_num % eval_interval == 0:
            losses = estimate_loss()
            print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                checkpoint = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': m.__dict__,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': {'model_config': m.__dict__, 'training_config': t.__dict__},
                    'meta': meta
                }
                print(f"saving checkpoint to {ckpt_dir}")
                torch.save(checkpoint, os.path.join(ckpt_dir, 'ckpt.pt'))
        
        X, Y = get_batch('train')
        
        with ctx:
            logits, loss = model(X, Y)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        
        grad_clip = getattr(t, 'grad_clip', 1.0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        
        if iter_num % log_interval == 0:
            print(f"iter {iter_num}: loss {loss.item():.4f}, lr {lr:.2e}")
        
        iter_num += 1
        
        max_iters = getattr(t, 'max_iters', 200)  # Default to 200 if not found
        if iter_num > max_iters:
            break
    
    print("training completed!")
    return model, meta

# load trained model + generates sample dialogue
def generate_dialogue_sample(ckpt_path, prompt="Class: Citizen Dialogue:", max_tokens=100):
    
    device = 'cpu'
    
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    model_args = checkpoint['model_args']
    m = ModelConfig.from_dict(model_args)
    
    model = GPT(m)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    model.to(device)
    
    meta = checkpoint['meta']
    stoi, itos = meta['stoi'], meta['itos']
    
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])
    
    start_ids = encode(prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
    
    with torch.no_grad():
        y = model.generate(x, max_tokens, temperature=0.8, top_k=200)
        generated_text = decode(y[0].tolist())
    
    return generated_text

# coordinate preprocessing, training + demo
def main():
    
    print("=== Oblivion Dialogue Model Training ===")
    print()
    
    text_file_path = 'initial_dialogue.txt'
    dataset_dir = 'data/initial_dialogue'
    ckpt_path = 'ckpt/initial-dialogue/ckpt.pt'
    
    # check if preprocessed data exists
    def check_preprocessed_data():
        required_files = ['train.bin', 'val.bin', 'meta.pkl']
        files_exist = all(os.path.exists(os.path.join(dataset_dir, f)) for f in required_files)
        
        if not files_exist:
            return False
            
        try:
            train_size = os.path.getsize(os.path.join(dataset_dir, 'train.bin'))
            val_size = os.path.getsize(os.path.join(dataset_dir, 'val.bin'))
            return train_size > 0 and val_size > 0
        except OSError:
            return False
    
    if not check_preprocessed_data():
        if os.path.exists(text_file_path):
            print("preprocessed data not found or invalid. starting preprocessing...")
            meta = preprocess_dialogue_data(text_file_path, dataset_dir)
        else:
            print(f"error: text file not found at {text_file_path}")
            return
    else:
        print("found valid preprocessed data files. skipping preprocessing.")
    
    print("starting training process...")
    model, meta = train_oblivion_dialogue()
    
    if model is None:
        return
    
    print("\n=== Generating Sample Dialogue ===")
    
    test_prompts = [
        "Class: Citizen Dialogue:",
        "Class: Imperial Guard Dialogue:", 
        "Class: Merchant Dialogue:",
        "Class: Mage Dialogue:"
    ]
    
    for prompt in test_prompts:
        if os.path.exists(ckpt_path):
            print(f"\ntesting: {prompt}")
            try:
                generated = generate_dialogue_sample(ckpt_path, prompt, max_tokens=150)
                print(f"generated: {generated}")
                print("-" * 60)
            except Exception as e:
                print(f"error generating dialogue: {e}")
        else:
            print(f"checkpoint not found at {ckpt_path}")
            break

if __name__ == "__main__":
    """
    to run:
    
    make sure dialogue text file is in project directory (initial_dialogue.txt)
    
    make sure configs/baby_gpt_config.yaml file exists
    
    """
    main()