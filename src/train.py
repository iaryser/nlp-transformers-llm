from data_loading import load_data, collate_fn
from models.bert import TransformerClassifier
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch import nn
from tqdm.auto import tqdm
from pathlib import Path

import wandb
import random
import numpy as np
import torch

import argparse

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_id", type=str, default=None)

    parser.add_argument("--model_type", type=str, default="pretrained",
                        choices=["random", "pretrained"])
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--encoder_lr", type=float, default=1e-4)
    parser.add_argument("--classifier_lr", type=float, default=1e-4)
    parser.add_argument("--classifier_dropout", type=float, default=0.2)
    parser.add_argument("--classifier_hidden_dim", type=int, default=256)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--pct_start", type=float, default=0.1)
    parser.add_argument("--input_format", type=str, default="fully_connected")

    return parser.parse_args()


def main(args):
    seed = args.seed
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    run = wandb.init(
        id=args.run_id,
        config=vars(args)
    )
    
    config = wandb.config
    
    wandb.define_metric("batch_step")
    wandb.define_metric("lr/*", step_metric="batch_step")

    wandb.define_metric("epoch")
    wandb.define_metric("train/*", step_metric="epoch")
    wandb.define_metric("valid/*", step_metric="epoch")

    batch_step = 0
    
    if config.get("lr") is not None:
        config.update({
            "encoder_lr": config.lr,
            "classifier_lr": config.lr
        }, allow_val_change=True)
        
    run.name = (
        f"{config.model_type}"
        f"-input{config.input_format}"
        f"-lre{config.encoder_lr}"
        f"-lrc{config.classifier_lr}"
        f"-drop{config.classifier_dropout}"
        f"-hidden{config.classifier_hidden_dim}"
        f"-wd{config.weight_decay}"
        f"-ep{config.epochs}"
        f"-warmup{config.pct_start}"
        f"-seed{config.seed}"
    )

    checkpoint_path = checkpoint_dir / f"{run.id}.pt"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if config.model_type == "pretrained":
        model = TransformerClassifier(
            pretrained=True,
            classifier_hidden_dim=config.classifier_hidden_dim,
            classifier_dropout=config.classifier_dropout
        )
    elif config.model_type == "random":
        model = TransformerClassifier(
                pretrained=False,
                classifier_hidden_dim=config.classifier_hidden_dim,
                classifier_dropout=config.classifier_dropout
        )
        
    model = model.to(device)
    
    train_loader = load_data(
        "Train",
        input_format=config.input_format,
        batch_size=config.batch_size,
        collate_fn=collate_fn
    )
    
    valid_loader = load_data(
        "Validation",
        input_format=config.input_format,
        batch_size=config.batch_size,
        collate_fn=collate_fn
    )
    
    optimizer = AdamW([
        {"params": model.encoder.parameters(), "lr": config.encoder_lr},
        {"params": model.classifier.parameters(), "lr": config.classifier_lr}
    ], weight_decay=config.weight_decay)
    
    scheduler = OneCycleLR(
        optimizer,
        max_lr=[config.encoder_lr, config.classifier_lr],
        epochs=config.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=config.pct_start
    )
    
    criterion = nn.CrossEntropyLoss()
    
    best_valid_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    
    for epoch in range(config.epochs):
        
        model.train()
        
        total_loss = 0
        correct = 0
        total = 0
        
        for batch in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{config.epochs}"
        ):
            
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
            
            batch_step += 1

            wandb.log({
                "batch_step": batch_step,
                "lr/encoder": optimizer.param_groups[0]["lr"],
                "lr/classifier": optimizer.param_groups[1]["lr"]
            })
            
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
                
                input_ids = batch["input_ids"]
                attention_mask = batch["attention_mask"]
                token_type_ids = batch["token_type_ids"]
                
                logits = model(input_ids, attention_mask, token_type_ids)
                labels = batch["labels"]
                
                loss = criterion(logits, labels)
                
                valid_loss += loss.item() * labels.size(0)
                valid_correct += (logits.argmax(dim=1) == labels).sum().item()
                valid_total += labels.size(0)
        
        valid_loss = valid_loss / valid_total
        valid_accuracy = valid_correct / valid_total
        
        wandb.log({
            "epoch": epoch + 1,
            "train/loss": train_loss,
            "train/accuracy": train_accuracy,
            "valid/loss": valid_loss,
            "valid/accuracy": valid_accuracy,
            "train/accuracy_gap": train_accuracy - valid_accuracy
        })
        
        # Save model if validation accuracy improves
        if valid_accuracy > best_valid_accuracy:
            best_valid_accuracy = valid_accuracy
            valid_loss_best_accuracy = valid_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            torch.save(model.state_dict(), checkpoint_path)
            print(f"New best model saved (valid accuracy: {valid_accuracy:.2%})")

        else:
            epochs_without_improvement += 1
            
        print( 
            f"Epoch {epoch + 1}/{config.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2%} | "
            f"Valid Loss: {valid_loss:.4f} | "
            f"Valid Acc: {valid_accuracy:.2%}"
        )
        
        if epochs_without_improvement >= config.patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break
    
    wandb.summary["valid_loss_at_best_accuracy"] = valid_loss_best_accuracy
    wandb.summary["best_valid_accuracy"] = best_valid_accuracy
    wandb.summary["best_epoch"] = best_epoch
    
    # Upload best checkpoint to W&B
    artifact = wandb.Artifact(
        name=f"model-{run.id}",
        type="model",
        metadata={
            "best_valid_accuracy": best_valid_accuracy,
            "best_epoch": best_epoch,
            "seed": config.seed,
            "input_format": config.input_format,
        }
    )
    
    artifact.add_file(str(checkpoint_path))
    run.log_artifact(artifact)

    wandb.finish()

if __name__ == "__main__":
    args = parse_args()
    main(args)