# optimised GRU model

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Tokenizer
import math
import os
from pathlib import Path

class OptimizedGRUModel(nn.Module):
    
    def __init__(self, vocab_size, n_embd=192, n_layer=3, dropout=0.1):
        super().__init__()
        
        # store config (for debugging)
        self.config = {
            'vocab_size': vocab_size,
            'n_embd': n_embd,
            'n_layer': n_layer,
            'dropout': dropout
        }
        
        # token embedding layer
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        
        # stack of GRU layers with residual connections
        self.gru_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        for i in range(n_layer):
            # first layer takes embedding size others take hidden size
            input_size = n_embd if i == 0 else n_embd
            self.gru_layers.append(nn.GRU(input_size, n_embd, batch_first=True))
            self.layer_norms.append(nn.LayerNorm(n_embd))
        
        # dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # output projection to vocabulary
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        
        # Initialize weights properly
        self.apply(self._init_weights)
        
        # count parameters
        self.n_params = sum(p.numel() for p in self.parameters())
        print(f"optimized GRU model: {self.n_params/1e6:.1f}M parameters")
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.GRU):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    torch.nn.init.orthogonal_(param)
                elif 'bias' in name:
                    torch.nn.init.zeros_(param)
    
    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        
        # token embeddings
        x = self.token_embedding(idx)  # (b, t, n_embd)
        x = self.dropout(x)
        
        # pass thru GRU layers with residual connections
        for i, (gru_layer, layer_norm) in enumerate(zip(self.gru_layers, self.layer_norms)):
            # store input for residual connection
            residual = x
            
            # forward pass
            gru_out, _ = gru_layer(x)
            
            # apply layer norm and dropout
            x = layer_norm(gru_out)
            x = self.dropout(x)
            
            # residual connection (skip connection)
            if i > 0: 
                x = x + residual
        
        # final layer norm and projection to vocabulary
        x = self.ln_f(x)
        logits = self.head(x)
        
        # calculate loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        return logits, loss

def load_dialogue_data():
    print("=== preparing optimized dialogue data ===")
    
    # use the same data loading as before but with better validation
    data_file = Path("expanded_dialogue.txt")
    if not data_file.exists():
        print(f"Error: {data_file} not found!")
        return None, None
    
    with open(data_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    dialogues = []
    for line in lines:
        line = line.strip()
        if line and ':' in line:
            parts = line.split(':', 1)
            if len(parts) == 2 and len(parts[1].strip()) > 0:
                dialogues.append(line)
    
    print(f"extracted {len(dialogues)} valid dialogue pairs")
    
    # show sample dialogues for verification
    for i, dialogue in enumerate(dialogues[:3]):
        print(f"  {i+1}. {dialogue}")
    
    return dialogues

def prepare_training_data(dialogues, tokenizer):
    
    # join all dialogues into one text
    text = '\n'.join(dialogues)
    print(f"tokenizing {len(text)} chars...")
    
    # tokenize the text
    tokens = tokenizer.encode(text)
    print(f"tokenized -> {len(tokens)} tokens")
    
    # create train/val split
    n_train = int(0.9 * len(tokens))
    train_tokens = tokens[:n_train]
    val_tokens = tokens[n_train:]
    
    print(f"split: {len(train_tokens)} train, {len(val_tokens)} val")
    print(f"dataset: {len(train_tokens)} train, {len(val_tokens)} val tokens from {len(dialogues)} dialogues")
    
    return torch.tensor(train_tokens, dtype=torch.long), torch.tensor(val_tokens, dtype=torch.long)

def get_batch(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

def generate_text_optimized(model, tokenizer, prompt, max_length=50, temperature=0.7, top_k=20, device='mps'):
    
    model.eval()
    
    # encode the prompt
    tokens = tokenizer.encode(prompt)
    x = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    
    generated = []
    
    with torch.no_grad():
        for i in range(max_length):
            # get model predictions
            logits, _ = model(x)
            
            # focus on the last token's predictions
            logits = logits[0, -1, :] / temperature
            
            # apply top-k filtering for more focused generation
            if top_k > 0:
                indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                logits[indices_to_remove] = float('-inf')
            
            # sample from the filtered distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # add to generated sequence
            generated.append(next_token.item())
            
            # update input sequence (keep only recent context to prevent drift)
            x = torch.cat([x, next_token.unsqueeze(0)], dim=1)
            
            # keep only last 100 tokens to prevent memory issues and context drift
            if x.size(1) > 100:
                x = x[:, -100:]
            
            # stop if it hits end of text or newline (dialogue end)
            if next_token.item() in [tokenizer.eos_token_id] or tokenizer.decode([next_token.item()]) == '\n':
                break
    
    # decode the generated tokens
    generated_text = tokenizer.decode(generated, skip_special_tokens=True)
    return generated_text

def train_optimized_gru():
    
    print("=== OPTIMIZED GRU DIALOGUE TRAINER ===")

    # setup
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"using device: {device}")
    
    # load tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # load and prepare data
    dialogues = load_dialogue_data()
    if dialogues is None:
        return
    
    train_data, val_data = prepare_training_data(dialogues, tokenizer)
    
    # model configuration (more conservative for better learning)
    config = {
        'vocab_size': tokenizer.vocab_size,
        'n_embd': 192,      # Smaller than before
        'n_layer': 3,       # Fewer layers
        'dropout': 0.1      # Light regularization
    }
    
    # create model
    model = OptimizedGRUModel(**config)
    model = model.to(device)
    
    # training parameters (more conservative)
    learning_rate = 1e-4    # Lower learning rate
    batch_size = 8          # Smaller batch size
    block_size = 64         # Shorter sequences
    max_iters = 200
    eval_interval = 20
    
    # optimizer with gradient clipping
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    # learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_iters)
    
    print(f"training optimized GRU on {device}...")
    print(f"config: {config}")
    print(f"batch_size: {batch_size}, block_size: {block_size}, max_iters: {max_iters}")
    
    # training loop with enhanced monitoring
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    for iter_num in range(max_iters):
        # training step
        model.train()
        xb, yb = get_batch(train_data, batch_size, block_size, device)
        
        logits, loss = model(xb, yb)
        
        # backward pass with gradient clipping
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        train_losses.append(loss.item())
        
        # evaluation and logging
        if iter_num % eval_interval == 0 or iter_num == max_iters - 1:
            model.eval()
            with torch.no_grad():
                # evaluate on validation set
                val_loss_sum = 0
                val_steps = 5
                for _ in range(val_steps):
                    xb_val, yb_val = get_batch(val_data, batch_size, block_size, device)
                    _, val_loss = model(xb_val, yb_val)
                    val_loss_sum += val_loss.item()
                avg_val_loss = val_loss_sum / val_steps
                val_losses.append(avg_val_loss)
                
                print(f"iter {iter_num}: train {loss.item():.4f}, val {avg_val_loss:.4f}, lr {scheduler.get_last_lr()[0]:.2e}")
                
                # save best model
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    torch.save(model.state_dict(), 'best_optimized_gru.pt')
                    print(f"saved best optimized GRU model (val loss: {avg_val_loss:.4f})")
                
                # generate sample text during training to monitor progress
                if iter_num % (eval_interval * 2) == 0:
                    sample = generate_text_optimized(model, tokenizer, "Imperial Guard:", 
                                                   max_length=30, temperature=0.8, device=device)
                    print(f"sample generation: '{sample}'")
    
    print("optimized GRU training complete!")
    
    # load best model for final testing
    model.load_state_dict(torch.load('best_optimized_gru.pt'))
    
    return model, tokenizer

def test_optimized_generation(model, tokenizer):
    """test generation with multiple parameter settings"""
    print("=== testing optimized GRU generation ===")
    
    device = next(model.parameters()).device
    character_types = ["Imperial Guard", "Merchant", "Mage", "Citizen"]
    
    # test with different parameter combinations
    test_configs = [
        {"temperature": 0.5, "top_k": 10, "name": "Conservative"},
        {"temperature": 0.8, "top_k": 20, "name": "Balanced"},
        {"temperature": 1.0, "top_k": 40, "name": "Creative"}
    ]
    
    for config in test_configs:
        print(f"\n=== {config['name']} Generation (temp={config['temperature']}, top_k={config['top_k']}) ===")
        
        for character in character_types:
            prompt = f"{character}:"
            
            # generate multiple attempts and pick the best
            best_result = ""
            for attempt in range(3):
                result = generate_text_optimized(
                    model, tokenizer, prompt,
                    max_length=40,
                    temperature=config['temperature'],
                    top_k=config['top_k'],
                    device=device
                )
                
                # simple quality check - prefer results with actual words
                if len(result.split()) > len(best_result.split()):
                    best_result = result
            
            print(f"**{character}:**")
            print(f'"{best_result}"')
            print("-" * 30)

# runs training
if __name__ == "__main__":
    print("starting optimized GRU training...")
    
    # train the optimized model
    model, tokenizer = train_optimized_gru()
    
    # test generation capabilities  
    if model is not None and tokenizer is not None:
        test_optimized_generation(model, tokenizer)
        
        print("\n=== training complete ===")
    else:
        print("training failed, check data file paths")