import torch
from torch import nn
from transformers import BertModel, BertConfig


class CLassificationHead(nn.Module):
    
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        
        self._network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        return self._network(x)
        
class TransformerClassifier(nn.Module):
    
    def __init__(self, pretrained: bool, classifier_hidden_dim: int, classifier_dropout: float):
        super().__init__()
        
        model_name = "google-bert/bert-base-uncased"
        
        if pretrained:
            self.encoder = BertModel.from_pretrained(model_name)
        else:
            config = BertConfig.from_pretrained(model_name)
            self.encoder = BertModel(config)
            
        self.classifier = CLassificationHead(
            input_dim=self.encoder.config.hidden_size,
            hidden_dim=classifier_hidden_dim,
            dropout=classifier_dropout
        )
        
    def forward(self, input_ids, attention_mask, token_type_ids):
        batch_size, num_candidates, seq_len = input_ids.shape
        
        outputs = self.encoder(
            input_ids=input_ids.reshape(-1, seq_len),
            attention_mask=attention_mask.reshape(-1, seq_len),
            token_type_ids=token_type_ids.reshape(-1, seq_len)
        )
        
        cls_embeddings = outputs.last_hidden_state[:, 0, :] # [batch_size * 2, seq_len, bert_hidden_dim]
        
        scores = self.classifier(cls_embeddings)
        
        return scores.reshape(batch_size, num_candidates)
