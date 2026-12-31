#!/usr/bin/env python3
"""Fine-tune a token classifier from character-span JSONL annotations."""
import argparse
import json
import random
from pathlib import Path

TYPES=('SYMBOL','FILE_HINT','ENDPOINT','SECRET_CTX','PII_CTX')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--dataset',default='mlops/datasets/ner_guard.jsonl'); p.add_argument('--model',default='distilbert-base-multilingual-cased'); p.add_argument('--output-dir',default='mlops/checkpoints/ner_guard'); p.add_argument('--optuna-trials',type=int,default=12); p.add_argument('--epochs',type=int,default=5); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    import numpy as np
    import optuna
    from datasets import Dataset
    from transformers import AutoTokenizer,AutoModelForTokenClassification,Trainer,TrainingArguments,DataCollatorForTokenClassification
    random.seed(a.seed); np.random.seed(a.seed)
    rows=[json.loads(x) for x in Path(a.dataset).read_text(encoding='utf-8').splitlines() if x.strip()]
    names=['O']+[f'{prefix}-{kind}' for kind in TYPES for prefix in ('B','I')]; to_id={v:i for i,v in enumerate(names)}
    tokenizer=AutoTokenizer.from_pretrained(a.model); encoded=[]
    for row in rows:
        text=row['text']; spans=row.get('spans',[]); tokens=tokenizer(text,return_offsets_mapping=True,truncation=True)
        tags=[]
        for start,end in tokens['offset_mapping']:
            tag='O'
            for span in spans:
                s,e=int(span['start']),int(span['end']); kind=span['label']
                if start<end and start<e and end>s: tag=('B-' if start<=s<end else 'I-')+kind; break
            tags.append(to_id.get(tag,0))
        encoded.append({'input_ids':tokens['input_ids'],'attention_mask':tokens['attention_mask'],'labels':tags})
    split=max(1,int(len(encoded)*.8)); train=Dataset.from_list(encoded[:split]); valid=Dataset.from_list(encoded[split:] or encoded[-1:])
    model_args={'num_labels':len(names),'id2label':dict(enumerate(names)),'label2id':to_id}
    def objective(trial):
        model=AutoModelForTokenClassification.from_pretrained(a.model,**model_args)
        args=TrainingArguments(output_dir=a.output_dir+'/trial',num_train_epochs=a.epochs,learning_rate=trial.suggest_float('learning_rate',1e-6,5e-5,log=True),per_device_train_batch_size=trial.suggest_categorical('batch_size',[8,16,32]),seed=a.seed,eval_strategy='epoch',save_strategy='no',report_to=[])
        trainer=Trainer(model=model,args=args,train_dataset=train,eval_dataset=valid,data_collator=DataCollatorForTokenClassification(tokenizer)); trainer.train(); return -trainer.evaluate().get('eval_loss',1e9)
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=a.seed),pruner=optuna.pruners.MedianPruner()); study.optimize(objective,n_trials=a.optuna_trials)
    model=AutoModelForTokenClassification.from_pretrained(a.model,**model_args)
    trainer=Trainer(model=model,args=TrainingArguments(output_dir=a.output_dir+'/final',num_train_epochs=a.epochs,learning_rate=study.best_params['learning_rate'],per_device_train_batch_size=study.best_params['batch_size'],seed=a.seed,save_strategy='no',report_to=[]),train_dataset=train,data_collator=DataCollatorForTokenClassification(tokenizer))
    trainer.train(); trainer.save_model(a.output_dir); tokenizer.save_pretrained(a.output_dir)

if __name__=='__main__': main()
