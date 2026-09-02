import torch
import torch.nn as nn
from transformers import AutoModel
from torchcrf import CRF

#FASE 1: Estrazione di Aspetti e Opinioni (ACOS)
class ModernBertACOS_Extractor(nn.Module):
    """
    Estrattore multi-task ACOS basato su ModernBERT per lo Step 1 della pipeline.
    
    La classe combina tre sotto-task in un unico modello:
    1. Token classification con CRF per estrarre span di Aspetto/Opinione (tag BIO).
    2. Classificazione binaria della presenza di Aspetto implicito (testa su [CLS]).
    3. Classificazione binaria della presenza di Opinione implicita (testa su [CLS]).
    
    Architettura:
    - Encoder contestuale: ModernBERT (`AutoModel`).
    - Testa token-level: layer lineare che produce le emissions per il CRF.
    - Layer CRF: apprende vincoli di transizione tra tag e decodifica con Viterbi.
    - Due teste binarie indipendenti (Dropout + Linear) per impliciti aspetto/opinione.
    
    Forward:
    - In input riceve `input_ids` e `attention_mask`.
    - In training (se le label sono fornite) calcola una loss combinata:
      `loss = loss_crf + 1.5 * loss_asp + 2.0 * loss_opi`,
      con pesi di classe sugli impliciti per gestire lo sbilanciamento.
    - In inferenza (model.eval()) decodifica la sequenza migliore via CRF, la riporta
      a lunghezza fissa (padding) e restituisce:
      - `token_logits` (predizioni token-level decodificate; None in training),
      - `imp_asp_logits`,
      - `imp_opi_logits`,
      - `loss` (solo se calcolata).
    
    Scopo:
    fornire una rappresentazione unificata di elementi espliciti e impliciti,
    migliorando coerenza delle sequenze estratte e robustezza sui casi rari.
    """
    def __init__(self, model_name="answerdotai/ModernBERT-base", num_labels=5):
        super().__init__()
        # Carichiamo la "schiena" del modello (l'encoder base)
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        
        # Testa 1: Emette i "punteggi grezzi" per il CRF
        self.token_classifier = nn.Linear(hidden_size, num_labels)
        
        # IL LAYER CRF (Correttore Ortografico per Sequenze)
        self.crf = CRF(num_labels, batch_first=True)
        
        # Testa 2 e 3: Indovinano se ci sono impliciti di aspetto e opinione
        self.implicit_aspect_classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 2)
        )
        self.implicit_opinion_classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 2)
        )
        
    def forward(self, input_ids, attention_mask, labels=None, implicit_aspect_labels=None, implicit_opinion_labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state 
        
        # Prendiamo il token [CLS] (posizione 0) per i classificatori binari
        cls_output = sequence_output[:, 0, :] 
        
        # === PATCH 1: .float() sulle emissions ===============================
        # Il CRF calcola log-sum-exp: sotto torch.amp.autocast le emissions
        # arriverebbero in FP16, dove il calcolo puo' andare in overflow.
        # Il cast a FP32 ha costo trascurabile ed elimina una classe di
        # instabilita' numerica difficile da diagnosticare.
        emissions = self.token_classifier(sequence_output).float()
        
        # Le due teste calcolano i logit per gli impliciti
        imp_asp_logits = self.implicit_aspect_classifier(cls_output)
        imp_opi_logits = self.implicit_opinion_classifier(cls_output)
        
        loss = None
        
        # --- FASE DI ADDESTRAMENTO (Calcolo della Loss) ---
        if labels is not None and implicit_aspect_labels is not None and implicit_opinion_labels is not None:
            device = input_ids.device
            
            # --- LOSS DEL CRF ---
            # Il CRF non tollera le label "-100".
            # Creiamo una maschera valida e sostituiamo i -100 con 0 per sicurezza.
            valid_mask = (labels >= 0) & attention_mask.bool()
            safe_labels = torch.where(labels >= 0, labels, torch.zeros_like(labels))
            
            # Calcoliamo la loss negativa della log-likelihood del CRF
            loss_token = -self.crf(emissions, safe_labels, mask=valid_mask, reduction='mean')
            
            # --- Pesi per gli Impliciti (Intatti!) ---
            # Classe 0 (Esplicito) = 1.0. Classe 1 (Implicito) = 5.0.
            implicit_weights = torch.tensor([1.0, 5.0], device=device)
            loss_fct_implicit = nn.CrossEntropyLoss(weight=implicit_weights)
            
            loss_asp = loss_fct_implicit(imp_asp_logits, implicit_aspect_labels)
            loss_opi = loss_fct_implicit(imp_opi_logits, implicit_opinion_labels)
            
            # --- Moltiplicatori della Loss Multi-Task ---
            loss = loss_token + (1.5 * loss_asp) + (2.0 * loss_opi)
            
            
        # --- FASE DI INFERENZA (Decodifica) ---
        # === PATCH 2: Viterbi solo in eval ===================================
        # In training il risultato del decode veniva calcolato e poi buttato
        # (si usa solo la loss). Viterbi sull'intera sequenza + loop Python di
        # padding a OGNI batch costano il 30-40% del tempo di training.
        # Con model.train() / model.eval() gestiti correttamente, la condizione
        # si attiva da sola.
        token_preds_tensor = None
        if not self.training:
            mask_crf = attention_mask.bool()
            token_preds = self.crf.decode(emissions, mask=mask_crf)
            
            # Poiché il CRF restituisce liste di lunghezza variabile (taglia via il padding),
            # le ri-paddiamo con zeri per restituire un tensore uniforme
            batch_size = input_ids.shape[0]
            max_seq_length = input_ids.shape[1]
            padded_preds = []
            
            for i in range(batch_size):
                pred = token_preds[i]
                pad_len = max_seq_length - len(pred)
                padded_preds.append(pred + [0] * pad_len)
                
            token_preds_tensor = torch.tensor(padded_preds, device=input_ids.device)
            
        return {
            "loss": loss, 
            "token_logits": token_preds_tensor,
            "imp_asp_logits": imp_asp_logits, 
            "imp_opi_logits": imp_opi_logits
        }
        



#FASE 2: Classificazione di Categoria e Sentimento (ACOS)
class ModernBertACOSClassifier(nn.Module):
    """
    Classificatore ACOS per lo Step 2 (Categoria + Sentiment) basato su ModernBERT.
    
    Questa classe implementa il secondo stadio della pipeline:
    dato l'input Cross-Encoder (testo recensione + contesto "aspect: ... opinion: ..."),
    predice per ogni categoria una distribuzione su 4 classi:
    0=Negative, 1=Neutral, 2=Positive, 3=Invalid/Assente.
    
    Architettura:
    - Backbone: ModernBERT caricato da `path_to_best_model` (pesi trasferiti dallo Step 1).
    - Rappresentazione: vettore [CLS] dell'intera sequenza tokenizzata.
    - Regolarizzazione: Dropout(0.1) sul vettore [CLS].
    - Teste di output: una `Linear(hidden_size, 4)` per ciascuna categoria
      (`num_categories`), organizzate in `nn.ModuleList`.
    
    Forward:
    - Input: `input_ids`, `attention_mask`.
    - Estrae il vettore [CLS], applica dropout e lo passa in tutte le teste.
    - Restituisce un tensore di logit con shape:
      `[batch_size, num_categories, 4]`.
    
    Scopo:
    valutare simultaneamente tutte le categorie candidate per una coppia
    aspetto-opinione e assegnare il sentiment corretto oppure la classe "invalid".
    """
    def __init__(self, path_to_best_model, num_categories):
        super(ModernBertACOSClassifier, self).__init__()
        
        # Carichiamo il corpo dal modello Step 1
        self.modernbert = AutoModel.from_pretrained(path_to_best_model)
        hidden_size = self.modernbert.config.hidden_size 
        
        
        self.heads = nn.ModuleList([
            nn.Linear(hidden_size, 4) for _ in range(num_categories)
        ])
        
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask): 
        outputs = self.modernbert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Prendiamo semplicemente il token [CLS] dell'intera sequenza Cross-Encoder
        cls_output = outputs.last_hidden_state[:, 0, :] 
        cls_output = self.dropout(cls_output)

        # Passiamo il vettore nelle teste lineari
        logits = [head(cls_output) for head in self.heads]
        
        return torch.stack(logits, dim=1)