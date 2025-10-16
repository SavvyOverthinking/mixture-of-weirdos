"""
TRANSFORMER BASELINE TRAINER
Trains a simple Transformer on Knights/Knaves to determine if task is learnable

This is our critical decision point:
- If Transformer achieves >50%: Task IS learnable, we fix TRM
- If Transformer fails: Task is too hard, we pivot

Run with: python transformer_baseline.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import json
import time
from datetime import datetime
from collections import Counter

print("="*80)
print("TRANSFORMER BASELINE TRAINER - Knights/Knaves Task")
print("="*80)
print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'vocab_size': 22,
    'seq_length': 25,
    'embed_dim': 256,
    'num_layers': 4,
    'num_heads': 8,
    'ff_dim': 1024,
    'num_classes': 8,
    'batch_size': 32,
    'learning_rate': 0.001,
    'num_epochs': 100,
    'patience': 15,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

print("Configuration:")
for k, v in CONFIG.items():
    print(f"  {k:20} {v}")
print()

# ============================================================================
# DATASET CLASS
# ============================================================================

class KnightsKnavesDataset(Dataset):
    """Load Knights/Knaves logic puzzles.
    
    Data format:
    - Each row is one complete puzzle
    - Input: sequence of tokens representing the puzzle
    - Label: first 3 positions are True/False (token 9/8), rest is padding
    """
    
    def __init__(self, split: str = 'train'):
        data_dir = Path(f"data/logic-puzzles/{split}")
        
        # Load raw data
        self.inputs = torch.from_numpy(np.load(data_dir / "all__inputs.npy")).long()
        self.labels = np.load(data_dir / "all__labels.npy")
        
        print(f"Loaded {split} data:")
        print(f"  Inputs shape: {self.inputs.shape}")
        print(f"  Labels shape: {self.labels.shape}")
        
        # Extract class labels from first 3 positions
        # Token 9 = True (bit 1), Token 8 = False (bit 0)
        self.class_labels = []
        for i in range(len(self.labels)):
            label_bits = []
            for j in range(3):
                label_bits.append(1 if self.labels[i, j] == 9 else 0)
            
            # Convert 3 bits to class index (0-7)
            class_idx = label_bits[0] * 4 + label_bits[1] * 2 + label_bits[2]
            self.class_labels.append(class_idx)
        
        self.class_labels = torch.tensor(self.class_labels, dtype=torch.long)
        
        print(f"  Processed {len(self.class_labels)} puzzles")
        print(f"  Class distribution:")
        
        class_counts = Counter(self.class_labels.tolist())
        for cls, count in sorted(class_counts.items()):
            print(f"    Class {cls}: {count:4d} ({count/len(self.class_labels)*100:5.1f}%)")
    
    def __len__(self):
        return len(self.inputs)
    
    def __getitem__(self, idx):
        return self.inputs[idx], self.class_labels[idx]


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

class TransformerBaseline(nn.Module):
    """Simple Transformer for Knights/Knaves reasoning."""
    
    def __init__(self, config: dict):
        super().__init__()
        
        self.config = config
        self.embedding = nn.Embedding(config['vocab_size'], config['embed_dim'])
        
        # Positional encoding
        self.register_buffer('pos_encoding', self._create_positional_encoding(
            config['seq_length'], config['embed_dim']
        ))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config['embed_dim'],
            nhead=config['num_heads'],
            dim_feedforward=config['ff_dim'],
            batch_first=True,
            dropout=0.1,
            activation='relu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config['num_layers'])
        
        # Classification head
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(config['embed_dim'], config['ff_dim']),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(config['ff_dim'], config['ff_dim'] // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(config['ff_dim'] // 2, config['num_classes'])
        )
    
    def _create_positional_encoding(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            -(np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)
    
    def forward(self, x):
        batch_size, seq_len = x.shape
        x = self.embedding(x)
        x = x + self.pos_encoding[:, :seq_len, :]
        x = self.transformer_encoder(x)
        x = x.transpose(1, 2)
        x = self.pool(x)
        x = x.squeeze(-1)
        x = self.classifier(x)
        return x


# ============================================================================
# TRAINING FUNCTION
# ============================================================================

def train_epoch(model, train_loader, optimizer, scheduler, criterion, device, epoch, num_epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()
        
        if (batch_idx + 1) % 50 == 0:
            print(f"  Batch {batch_idx+1}/{len(train_loader)}: "
                  f"Loss={loss.item():.4f}, Acc={correct/total:.1%}")
    
    scheduler.step()
    avg_loss = total_loss / len(train_loader)
    avg_acc = correct / total
    
    return avg_loss, avg_acc


def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    
    avg_loss = total_loss / len(data_loader)
    avg_acc = correct / total
    
    return avg_loss, avg_acc


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def main():
    device = torch.device(CONFIG['device'])
    print(f"\nUsing device: {device}\n")
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = KnightsKnavesDataset('train')
    test_dataset = KnightsKnavesDataset('test')
    
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Test batches: {len(test_loader)}\n")
    
    # Create model
    print("Creating Transformer baseline...")
    model = TransformerBaseline(CONFIG).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {num_params:,}\n")
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['num_epochs'])
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    print("="*80)
    print("TRAINING")
    print("="*80 + "\n")
    
    best_test_acc = 0
    patience_counter = 0
    results = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': [],
        'best_test_acc': 0,
        'best_epoch': 0,
        'total_time': 0
    }
    
    start_time = time.time()
    
    for epoch in range(CONFIG['num_epochs']):
        print(f"Epoch {epoch+1}/{CONFIG['num_epochs']}")
        
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, 
                                            criterion, device, epoch, CONFIG['num_epochs'])
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        results['train_loss'].append(train_loss)
        results['train_acc'].append(train_acc)
        results['test_loss'].append(test_loss)
        results['test_acc'].append(test_acc)
        
        print(f"  Train: Loss={train_loss:.4f}, Acc={train_acc:.1%}")
        print(f"  Test:  Loss={test_loss:.4f}, Acc={test_acc:.1%}\n")
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            patience_counter = 0
            results['best_test_acc'] = best_test_acc
            results['best_epoch'] = epoch + 1
            
            torch.save(model.state_dict(), 'transformer_baseline_best.pt')
            print(f"  → New best test accuracy: {best_test_acc:.1%}\n")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG['patience']:
                print(f"  → Early stopping (patience={CONFIG['patience']} epochs)")
                break
    
    total_time = time.time() - start_time
    results['total_time'] = total_time
    
    # ========================================================================
    # RESULTS SUMMARY
    # ========================================================================
    
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80 + "\n")
    
    print(f"Best test accuracy: {best_test_acc:.1%} (epoch {results['best_epoch']})")
    print(f"Total training time: {total_time/60:.1f} minutes")
    print(f"Training completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Decision criteria
    print("-"*80)
    print("DECISION CRITERIA")
    print("-"*80)
    
    print(f"\nTransformer accuracy: {best_test_acc:.1%}")
    print(f"Random baseline (uniform): 12.5% (1/8 classes)")
    print(f"Random baseline (majority): 32.7% (always 'all False')")
    
    if best_test_acc > 0.50:
        print(f"\n✓ DECISION: TASK IS LEARNABLE")
        print(f"  Transformer achieved {best_test_acc:.1%} accuracy")
        print(f"  → Problem is NOT the task, it's the TRM setup")
        print(f"  → Action: Use Transformer as baseline for Phase 3c")
        print(f"  → Implement GNN as alternative representation")
        print(f"  → Expected timeline: 2 weeks to Phase 3c results")
        decision = "LEARNABLE"
    elif best_test_acc > 0.20:
        print(f"\n≈ DECISION: TASK IS DIFFICULT")
        print(f"  Transformer achieved {best_test_acc:.1%} accuracy")
        print(f"  → Task may be too hard or poorly specified")
        print(f"  → Action: Try larger model, more training, or simpler task")
        print(f"  → Expected timeline: 1-2 weeks to determine")
        decision = "DIFFICULT"
    else:
        print(f"\n✗ DECISION: TASK IS NOT LEARNABLE")
        print(f"  Transformer achieved {best_test_acc:.1%} accuracy")
        print(f"  → Even a proper model can't learn this task")
        print(f"  → Action: Pivot to simpler/different task")
        print(f"  → Expected timeline: 1 week to pivot")
        decision = "NOT_LEARNABLE"
    
    # Save results
    print(f"\n" + "-"*80)
    print("Saving results...")
    
    output_dir = Path("results/transformer_baseline")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "training_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    with open(output_dir / "decision_report.txt", 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("TRANSFORMER BASELINE - DECISION REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Training time: {total_time/60:.1f} minutes\n\n")
        f.write(f"Best Test Accuracy: {best_test_acc:.1%} (epoch {results['best_epoch']})\n")
        f.write(f"Final Decision: {decision}\n\n")
        
        if decision == "LEARNABLE":
            f.write("✓ PROCEED WITH PHASE 3c\n")
            f.write("  - Use Transformer as baseline\n")
            f.write("  - Implement Graph Neural Network\n")
            f.write("  - Test representational diversity\n")
        elif decision == "DIFFICULT":
            f.write("≈ INVESTIGATE FURTHER\n")
            f.write("  - Try larger model or longer training\n")
            f.write("  - Or consider simpler task\n")
        else:
            f.write("✗ PIVOT TO DIFFERENT TASK\n")
            f.write("  - Consider arithmetic reasoning\n")
            f.write("  - Or binary sequence classification\n")
    
    print(f"  ✓ Results saved to {output_dir}")
    print(f"    - training_results.json (for analysis)")
    print(f"    - decision_report.txt (for summary)")
    print(f"    - transformer_baseline_best.pt (model weights)\n")
    
    print("="*80)
    print("END OF TRANSFORMER BASELINE")
    print("="*80 + "\n")
    
    return decision, best_test_acc, results


if __name__ == "__main__":
    main()
