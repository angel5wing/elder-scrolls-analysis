# simplified transfer learning approach

import os
import torch
import numpy as np
import re
import tiktoken
from nanoGPT.model import GPT
from nanoGPT.config import ModelConfig

def prepare_plain_dialogue():
    print("=== preparing plain dialogue data ===")
    
    with open('expanded_dialogue.txt', 'r') as f:
        raw_data = f.read()
    
    # extract simple character: dialogue pairs
    dialogue_pairs = []
    
    # find all dialogue entries
    entries = raw_data.strip().split('\n\n')
    
    for entry in entries:
        # extract character
        char_match = re.search(r'\[CHARACTER:\s*([^\]]+)\]', entry)
        if not char_match:
            continue
            
        character = char_match.group(1).strip()
        
        # extract dialogue content
        dialogue_match = re.search(r'\[DIALOGUE START\]\s*(.*?)\s*\[DIALOGUE END\]', entry, re.DOTALL)
        if not dialogue_match:
            continue
            
        dialogue_content = dialogue_match.group(1).strip()
        if not dialogue_content or len(dialogue_content) < 10:
            continue
            
        # create simple format: "Character: dialogue content"
        simple_entry = f"{character}: {dialogue_content}"
        dialogue_pairs.append(simple_entry)
    
    print(f"extracted {len(dialogue_pairs)} dialogue pairs")
    
    # show some examples
    print("examples:")
    for i, pair in enumerate(dialogue_pairs[:3]):
        print(f"  {i+1}. {pair}")
    
    # join with newlines for training
    training_text = '\n'.join(dialogue_pairs)
    
    # tokenize with plain GPT-2
    tokenizer = tiktoken.get_encoding("gpt2")
    tokens = tokenizer.encode(training_text)
    
    print(f"tokenized {len(training_text)} chars -> {len(tokens)} tokens")
    
    # split train/val
    split_idx = int(len(tokens) * 0.9)
    train_tokens = tokens[:split_idx]
    val_tokens = tokens[split_idx:]
    
    print(f"split: {len(train_tokens)} train, {len(val_tokens)} val")
    
    # save data
    os.makedirs('data/plain', exist_ok=True)
    np.array(train_tokens, dtype=np.uint16).tofile('data/plain/train.bin')
    np.array(val_tokens, dtype=np.uint16).tofile('data/plain/val.bin')
    
    return len(train_tokens), len(val_tokens), len(dialogue_pairs)

def train_plain():
    print("=== ULTRA SIMPLE TRANSFER TRAINER ===")
    
    # prepare data
    train_size, val_size, num_dialogues = prepare_plain_dialogue()
    print(f"dataset: {train_size} train, {val_size} val tokens from {num_dialogues} dialogues")
    
    # slightly larger model for better results
    config = ModelConfig(
        n_layer=4,        # one more layer
        n_head=4,         # one more head
        n_embd=256,       # bit more capacity
        block_size=64,    # smaller context to focus learning
        vocab_size=50257,
        dropout=0.0,      # no dropout for small dataset
        bias=False
    )
    
    model = GPT(config)
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"enhanced model: {param_count:.1f}M parameters")
    
    # load data
    train_data = np.memmap('data/plain/train.bin', dtype=np.uint16, mode='r')
    val_data = np.memmap('data/plain/val.bin', dtype=np.uint16, mode='r')
    
    # setup training
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model.to(device)
    
    # better optimizer settings
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    
    print(f"training on {device} for longer...")
    
    def get_batch(split):
        data = train_data if split == 'train' else val_data
        
        if len(data) > config.block_size:
            start = torch.randint(0, len(data) - config.block_size, (1,)).item()
            x = torch.from_numpy(data[start:start + config.block_size].astype(np.int64))[None, :].to(device)
            y = torch.from_numpy(data[start + 1:start + config.block_size + 1].astype(np.int64))[None, :].to(device)
        else:
            # repeat data to fill block
            repeated_data = np.tile(data, (config.block_size // len(data)) + 1)[:config.block_size + 1]
            x = torch.from_numpy(repeated_data[:config.block_size].astype(np.int64))[None, :].to(device)
            y = torch.from_numpy(repeated_data[1:config.block_size + 1].astype(np.int64))[None, :].to(device)
        
        return x, y
    
    # longer training for better results
    best_loss = float('inf')
    patience = 0
    
    for i in range(150):  # train longer
        X, Y = get_batch('train')
        
        # learning rate schedule
        lr = 3e-4 * (0.95 ** (i // 30))
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        logits, loss = model(X, Y)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        if i % 15 == 0:
            print(f"iter {i}: loss {loss.item():.4f}, lr {lr:.2e}")
            
        if i % 30 == 0 and i > 0:
            # validate
            with torch.no_grad():
                val_X, val_Y = get_batch('val')
                val_logits, val_loss = model(val_X, val_Y)
                
            print(f"iter {i}: train {loss.item():.4f}, val {val_loss.item():.4f}")
            
            if val_loss.item() < best_loss:
                best_loss = val_loss.item()
                patience = 0
                os.makedirs('ckpt/plain', exist_ok=True)
                torch.save({
                    'model': model.state_dict(),
                    'config': config.__dict__
                }, 'ckpt/plain/model.pt')
                print(f"saved best model (val loss: {best_loss:.4f})")
            else:
                patience += 1
                if patience >= 3:
                    print(f"early stopping (no improvement for {patience} checks)")
                    break
    
    print("training complete!")
    return model

def test_plain_generation():
    print("\n=== testing enhanced generation ===")
    
    # load model
    checkpoint = torch.load('ckpt/plain/model.pt', map_location='cpu')
    config = ModelConfig.from_dict(checkpoint['config'])
    model = GPT(config)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model.to(device)
    
    # use standard GPT-2 tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")
    
    print("generating character dialogues...")
    print("=" * 50)
    
    for char_type in ["Imperial Guard", "Merchant", "Mage", "Citizen"]:
        # try multiple generations and pick best
        best_response = ""
        best_score = 0
        
        for attempt in range(3):
            prompt = f"{char_type}:"
            
            tokens = tokenizer.encode(prompt)
            x = torch.tensor(tokens, dtype=torch.long, device=device)[None, ...]
            
            with torch.no_grad():
                # generate with different settings each attempt
                temp = 0.7 + (attempt * 0.1)
                y = model.generate(x, 25, temperature=temp, top_k=40)
                generated = tokenizer.decode(y[0].tolist())
                
            # extract response
            if f"{char_type}:" in generated:
                response = generated.split(f"{char_type}:", 1)[1].strip()
                if '\n' in response:
                    response = response.split('\n')[0].strip()
                    
                # score based on length and readability
                score = len(response.split()) if len(response) > 5 else 0
                
                if score > best_score and len(response) > 10:
                    best_score = score
                    best_response = response
        
        if not best_response:
            best_response = "[generated text unclear]"
            
        print(f"**{char_type}:**")
        print(f'"{best_response}"')
        print("-" * 30)

def main():
    if os.path.exists('ckpt/plain/model.pt'):
        response = input("plain model exists. skip training? (y/n): ")
        if response.lower() == 'y':
            test_plain_generation()
            return
    
    model = train_plain()
    test_plain_generation()

if __name__ == "__main__":
    main()