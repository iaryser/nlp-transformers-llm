from data_loading import load_data, collate_fn
from models.bert import TransformerClassifier
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch import nn
import wandb
import random
import numpy as np
import torch

import argparse

patience = 5
epochs = 30 #figure out how many make sense
lr_encoder = 1e-5
lr_classifier = 1e-4


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", default=42)
    return parser.parse_args()

def main(args):
    seed = args.seed
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    #initialize wandb run here
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = TransformerClassifier(
        pretrained=False,
        classifier_hidden_dim=256,
        classifier_dropout=0.2
    )
    model = model.to(device)
    
    train_loader = load_data(
        "Train",
        input_format="fully_connected",
        batch_size=256,
        collate_fn=collate_fn
    )
    
    valid_loader = load_data(
        "Validation",
        input_format="fully_connected",
        batch_size=256,
        collate_fn=collate_fn
    )
    
    optimizer = AdamW([
        {"params": model.encoder.parameters(), "lr": 1e-5},
        {"params": model.classifier.parameters(), "lr": 1e-4}
    ], weight_decay=0.01)
    
    scheduler = OneCycleLR(
        optimizer,
        max_lr=[1e-5, 1e-4],
        epochs=epochs, #what is a reasonable epoch number?
        steps_per_epoch=len(train_loader),
        pct_start=0.1
    )
    
    criterion = nn.CrossEntropyLoss()
    
    best_valid_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    
    for epoch in range(epochs):
        
        model.train()
        
        total_loss = 0
        correct = 0
        total = 0
        
        for batch in train_loader:
            
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            token_type_ids = batch["token_type_ids"]
            
            logits = model(input_ids, attention_mask, token_type_ids)
            labels = batch["labels"]
            
            loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
        
        train_loss = total_loss / total
        train_accuracy = correct / total
        
        model.eval()
        
        valid_loss = 0
        valid_correct = 0
        valid_total = 0
        
        with torch.no_grad():
            for batch in valid_loader:
                batch = {
                    key: value.to(device) if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }
                
                input_ids = batch["input_ids"].timeout
                attention_mask = batch["attention_mask"]
                token_type_ids = batch["token_type_ids"]
                
                logits = model(input_ids, attention_mask, token_type_ids)
                labels = batch["labels"]
                
                loss = criterion(logits, labels)
                
                valid_loss += loss.item() * labels.size(0)
                valid_correct = (logits.argmax(dim=1) == labels).sum().item()
                valid_total += labels.size(0)
        
        valid_loss = valid_loss / valid_total
        valid_accuracy = valid_correct / valid_total
        
        #log loss and accuracy to wandb
        
        
        if valid_accuracy > best_valid_accuracy:
            best_valid_accuracy = valid_accuracy
            valid_loss_best_accuracy = valid_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            
        print( 
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2%} | "
            f"Valid Loss: {valid_loss:.4f} | "
            f"Valid Acc: {valid_accuracy:.2%}"
        )
        
        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break
        
        #wandb summary of best metrics
        
        #best checkpoint upload to wandb

if __name__ == "__main__":
    args = parse_args()
    main(args)

        
        

        
    


if __name__ == "__main__":
    args = parse_args()
    main(args)