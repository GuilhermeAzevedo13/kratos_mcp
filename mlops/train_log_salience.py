#!/usr/bin/env python3
"""Fine-tune a classifier for log-line salience."""
import argparse
import json
import random
from pathlib import Path

LABELS=['ERROR_CRITICAL','STACK_FRAME','CONTEXT','NOISE']

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--dataset',default='mlops/datasets/log_salience.jsonl'); p.add_argument('--model',default='distilbert-base-multilingual-cased'); p.add_argument('--output-dir',default='mlops/checkpoints/log_salience'); p.add_argument('--optuna-trials',type=int,default=12); p.add_argument('--epochs',type=int,default=4); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    import numpy as np
    import optuna
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score
    from datasets import Dataset
    from transformers import AutoTokenizer,AutoModelForSequenceClassification,Trainer,TrainingArguments
    random.seed(a.seed); np.random.seed(a.seed)
    rows=[json.loads(x) for x in Path(a.dataset).read_text(encoding='utf-8').splitlines() if x.strip()]
    label_field='label'; label_to_id={v:i for i,v in enumerate(LABELS)}
    if not rows or any('text' not in r or r.get(label_field) not in label_to_id for r in rows): raise ValueError('rows require text and one of '+', '.join(LABELS))
    train,valid=train_test_split(rows,test_size=.2,random_state=a.seed,stratify=[r[label_field] for r in rows]); tokenizer=AutoTokenizer.from_pretrained(a.model)
    def encode(part):
        ds=Dataset.from_list([{'text':r['text'],'labels':label_to_id[r[label_field]]} for r in part]); return ds.map(lambda b:tokenizer(b['text'],truncation=True),batched=True,remove_columns=['text'])
    tr,va=encode(train),encode(valid)
    def metrics(e): return {'macro_f1':f1_score(e.label_ids,e.predictions.argmax(-1),average='macro')}
    def objective(t):
        model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=len(LABELS),id2label=dict(enumerate(LABELS)),label2id=label_to_id)
        trainer=Trainer(model=model,args=TrainingArguments(output_dir=a.output_dir+'/trial',num_train_epochs=a.epochs,learning_rate=t.suggest_float('learning_rate',1e-6,5e-5,log=True),per_device_train_batch_size=t.suggest_categorical('batch_size',[8,16,32]),seed=a.seed,eval_strategy='epoch',save_strategy='no',report_to=[]),train_dataset=tr,eval_dataset=va,processing_class=tokenizer,compute_metrics=metrics)
        trainer.train(); return trainer.evaluate()['eval_macro_f1']
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=a.seed),pruner=optuna.pruners.MedianPruner()); study.optimize(objective,n_trials=a.optuna_trials)
    model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=len(LABELS),id2label=dict(enumerate(LABELS)),label2id=label_to_id)
    trainer=Trainer(model=model,args=TrainingArguments(output_dir=a.output_dir+'/final',num_train_epochs=a.epochs,learning_rate=study.best_params['learning_rate'],per_device_train_batch_size=study.best_params['batch_size'],seed=a.seed,save_strategy='no',report_to=[]),train_dataset=tr,processing_class=tokenizer,compute_metrics=metrics)
    trainer.train(); trainer.save_model(a.output_dir); tokenizer.save_pretrained(a.output_dir)

if __name__=='__main__': main()
