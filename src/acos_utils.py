import torch
import torch.nn as nn
from transformers import AutoModel
from torchcrf import CRF 
import random
import numpy as np
from torch.utils.data import Dataset
import torch.nn.functional as F


def set_seed(seed_value=42):
    ''''Imposta il seed per tutte le librerie coinvolte per garantire la riproducibilità.'''
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
   
   
    g = torch.Generator()
    g.manual_seed(seed_value)
    return g

def seed_worker(worker_id):
    '''imposta il seed per ogni worker del DataLoader per garantire la riproducibilità anche con shuffle=True'''
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)  
    

        
def get_spans(tags, b_tag, i_tag):
    """
    Estrae gli span continui da una sequenza di tag in schema BIO semplificato.
    
    La funzione scorre la lista `tags` e raccoglie gli intervalli associati a una
    specifica entita', identificata da:
    - `b_tag`: tag di inizio span (es. "B-ASP")
    - `i_tag`: tag di continuazione span (es. "I-ASP")
    
    Logica:
    - apre uno span quando trova `b_tag`;
    - continua lo span finche' trova `i_tag`;
    - chiude lo span quando incontra un tag diverso o la fine della sequenza;
    - se compare un nuovo `b_tag` mentre uno span e' aperto, chiude il precedente
      e ne apre uno nuovo.
    
    Parametri:
    - tags (list[str]): sequenza di etichette token-level.
    - b_tag (str): etichetta di inizio entita'.
    - i_tag (str): etichetta di continuazione entita'.
    
    Ritorna:
    - list[tuple[int, int]]: lista di span nel formato (start, end), con `end` escluso.
    """
    spans = []
    start = -1
    for i, tag in enumerate(tags):
        if tag == b_tag:
            if start != -1: spans.append((start, i))
            start = i
        elif tag == i_tag and start != -1: continue
        else:
            if start != -1:
                spans.append((start, i))
                start = -1
    if start != -1: spans.append((start, len(tags)))
    return spans


def predict_quadruples_e2e(text, model_1, model_2, tokenizer, cat_list, device, id2label, best_threshold):
    """
    Esegue l'inferenza end-to-end per l'estrazione di quadruple (aspetto, opinione, categoria, sentimento).
    
    La funzione implementa un'architettura a due fasi:
    
    **Fase 1 (Estrazione token-level):**
    - Utilizza il modello multi-task ModernBertACOS_Extractor per identificare span di aspetti e opinioni
    - Applica il modello CRF per ottenere sequence tagging in schema BIO
    - Predice anche se aspetto/opinione sono impliciti tramite classificatori binari dedicati
    - Converte i token-level predictions ai word-level tramite word_ids() del tokenizer
    - Estrae span continui usando get_spans() per tag B-ASP/I-ASP e B-OPI/I-OPI
    - Aggiunge lo span speciale (-1, -1) se l'elemento è implicito o non trovato
    
    **Fase 2 (Cross-Encoder classification):**
    - Per ogni combinazione (aspect_span, opinion_span), construisce il prompt "aspect: X opinion: Y"
    - Re-tokenizza il testo originale e il prompt come sequenza doppia per il ModernBertACOSClassifier
    - Produce distribuzioni di probabilità per ogni categoria (4 output: 3 sentimenti + 1 classe "invalido")
    - Filtra coppie invalide usando best_threshold sulla probabilità della classe invalido (index 3)
    - Estrae il sentimento migliore (argmax tra le 3 classi valide)
    
    Parametri:
    - text (str): testo della review da processare (parole separate da spazi)
    - model_1: ModernBertACOS_Extractor (Step 1), deve restituire {'token_logits', 'imp_asp_logits', 'imp_opi_logits'}
    - model_2: ModernBertACOSClassifier (Step 2), deve restituire dict con 'logits' o direttamente i logits
    - tokenizer: tokenizer HuggingFace (es. ModernBertTokenizer) compatibile con is_split_into_words
    - cat_list (list[str]): lista delle categorie (es. ['food', 'service', 'ambience'])
    - device (torch.device): device su cui eseguire i modelli (cuda/cpu/mps)
    - id2label (dict): mapping da classe token a label BIO (es. {0: 'O', 1: 'B-ASP', ...})
    - best_threshold (float): soglia di probabilità per filtrare quadruple invalide (es. 0.5)
    
    Ritorna:
    - list[dict]: lista di quadruple, ciascuna con chiavi:
      - 'aspect_span': tuple (start, end) con end escluso, o (-1, -1) se implicito
      - 'opinion_span': tuple (start, end) con end escluso, o (-1, -1) se implicito
      - 'category': str, nome della categoria assegnata
      - 'sentiment': int, indice di sentimento (0=Negative, 1=Neutral, 2=Positive)
    
    Nota: utilizza torch.amp.autocast() per inferenza FP16 se supportato dal device.
    """
    words = text.split()
    inputs = tokenizer(words, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=128, padding='max_length').to(device)
    
    # --- FASE 1 ---
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type):
            out1 = model_1(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
        
    token_preds = out1['token_logits'][0].cpu().numpy()
    imp_asp = torch.argmax(out1['imp_asp_logits'], dim=-1)[0].item()
    imp_opi = torch.argmax(out1['imp_opi_logits'], dim=-1)[0].item()
    
    word_ids = inputs.word_ids()
    word_tags = ["O"] * len(words)
    
    for idx, w_id in enumerate(word_ids):
        if w_id is not None and w_id < len(words) and word_tags[w_id] == "O":
            word_tags[w_id] = id2label[token_preds[idx]]
                
    asp_spans = get_spans(word_tags, "B-ASP", "I-ASP")
    opi_spans = get_spans(word_tags, "B-OPI", "I-OPI")
    
    if imp_asp == 1 or len(asp_spans) == 0: asp_spans.append((-1, -1))
    if imp_opi == 1 or len(opi_spans) == 0: opi_spans.append((-1, -1))
    
    asp_spans = list(set(asp_spans))
    opi_spans = list(set(opi_spans))
    quadruples = []
    
    # --- FASE 2 ---
    for a in asp_spans:
        for o in opi_spans:
            
            # Estraiamo le stringhe
            asp_str = " ".join(words[a[0]:a[1]]) if a != (-1, -1) else "null"
            opi_str = " ".join(words[o[0]:o[1]]) if o != (-1, -1) else "null"
            cross_text = f"aspect: {asp_str} opinion: {opi_str}"
            
            # Re-Tokenizziamo per il Cross-Encoder
            pair_inputs = tokenizer(
                text, cross_text, 
                return_tensors="pt", truncation=True, 
                max_length=128, padding='max_length'
            ).to(device)
            
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type):
                    out2 = model_2(
                        input_ids=pair_inputs['input_ids'], 
                        attention_mask=pair_inputs['attention_mask']
                    )
            
            logits = out2['logits'] if isinstance(out2, dict) else out2 
            probs = torch.softmax(logits[0], dim=-1) 
            
            for cat_idx, prob_dist in enumerate(probs):
                
                prob_invalido = prob_dist[3].item()
                
                if prob_invalido > best_threshold:
                    continue
                
                best_sentiment = torch.argmax(prob_dist[:3]).item()
                
                quadruples.append({
                    'aspect_span': a,
                    'opinion_span': o,
                    'category': cat_list[cat_idx],
                    'sentiment': best_sentiment
                })
                    
    return quadruples

# VERSIONE CORRETTA per il dataset SPACE CHE USA LE STRINGHE E NON LE COORDINATE
# La logica è la stessa, ma invece di restituire le coordinate degli span, restituisce direttamente le stringhe corrispondenti.
def predict_quadruples_space(text, model_1, model_2, tokenizer, cat_list, device, id2label, best_threshold):
    words = text.split()
    inputs = tokenizer(words, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=128, padding='max_length').to(device)
    
    # --- FASE 1 ---
    with torch.no_grad():
        # Aggiunta sicurezza per l'autocast se usi MPS (Mac)
        if device.type == 'cuda' or device.type == 'mps':
            with torch.amp.autocast(device_type=device.type):
                out1 = model_1(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
        else:
            out1 = model_1(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
        
    token_preds = out1['token_logits'][0].cpu().numpy()
    imp_asp = torch.argmax(out1['imp_asp_logits'], dim=-1)[0].item()
    imp_opi = torch.argmax(out1['imp_opi_logits'], dim=-1)[0].item()
    
    word_ids = inputs.word_ids()
    word_tags = ["O"] * len(words)
    
    for idx, w_id in enumerate(word_ids):
        if w_id is not None and w_id < len(words) and word_tags[w_id] == "O":
            word_tags[w_id] = id2label[token_preds[idx]]
                
    asp_spans = get_spans(word_tags, "B-ASP", "I-ASP")
    opi_spans = get_spans(word_tags, "B-OPI", "I-OPI")
    
    if imp_asp == 1 or len(asp_spans) == 0: asp_spans.append((-1, -1))
    if imp_opi == 1 or len(opi_spans) == 0: opi_spans.append((-1, -1))
    
    asp_spans = list(set(asp_spans))
    opi_spans = list(set(opi_spans))
    quadruples = []
    
    # --- FASE 2 ---
    for a in asp_spans:
        for o in opi_spans:
            
            # Estraiamo le stringhe
            asp_str = " ".join(words[a[0]:a[1]]) if a != (-1, -1) else "null"
            opi_str = " ".join(words[o[0]:o[1]]) if o != (-1, -1) else "null"
            cross_text = f"aspect: {asp_str} opinion: {opi_str}"
            
            # Re-Tokenizziamo al volo per il Cross-Encoder
            pair_inputs = tokenizer(
                text, cross_text, 
                return_tensors="pt", truncation=True, 
                max_length=128, padding='max_length'
            ).to(device)
            
            with torch.no_grad():
                if device.type == 'cuda' or device.type == 'mps':
                    with torch.amp.autocast(device_type=device.type):
                        out2 = model_2(
                            input_ids=pair_inputs['input_ids'], 
                            attention_mask=pair_inputs['attention_mask']
                        )
                else:
                    out2 = model_2(
                        input_ids=pair_inputs['input_ids'], 
                        attention_mask=pair_inputs['attention_mask']
                    )
            
            logits = out2['logits'] if isinstance(out2, dict) else out2 
            probs = torch.softmax(logits[0], dim=-1) 
            
            for cat_idx, prob_dist in enumerate(probs):
                
                prob_invalido = prob_dist[3].item()
                
                
                if prob_invalido > best_threshold:
                    continue
                
              
                best_sentiment = torch.argmax(prob_dist[:3]).item()
                
                quadruples.append({
                    'aspect_testo': asp_str,  
                    'opinion_testo': opi_str,
                    'category': cat_list[cat_idx],
                    'sentiment': best_sentiment
                })
                    
    return quadruples