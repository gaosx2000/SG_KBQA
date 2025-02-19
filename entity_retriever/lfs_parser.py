import os
import pickle
import sys
sys.path.append('.')
from utils.grailqa_json_loader import GrailQAJsonLoader
from utils.webqsp_json_loader import WebQSPJsonLoader
import json
import re
from tqdm import tqdm
from transformers import T5ForConditionalGeneration, T5Tokenizer, Seq2SeqTrainingArguments, Seq2SeqTrainer, LogitsProcessorList, IntervalStrategy
from utils.sparql_executor import get_label
import argparse
import torch
from utils.file_util import read_list_file, read_json_file, pickle_save, dump_json, pickle_load
import time
from utils.hugging_face_dataset import HFDataset2

    

class LogicalFormSkeletonParser:

    def __init__(self, args):

        self.all_grailqa_relations = read_list_file('dataset/grailqa/grailqa_relations.txt')
        self.all_grailqa_classes = read_list_file('dataset/grailqa/grailqa_classes.txt')
        self.all_fb_relations = read_json_file('dataset/ontology/freebase_relations_filtered.json')
        self.model_name = args.model_name
        self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
        self.special_tokens = ['<class>', '<relation>', '<literal>']
        self.tokenizer.add_special_tokens({'additional_special_tokens': self.special_tokens})
        self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        self.device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'
        self.dataset = args.dataset
        self.max_source_length = 512
        self.max_target_length = 128
        self.output_dir = os.path.join(args.output_dir, f'{self.dataset}')
        self.model_dir = os.path.join(args.model_dir, f'{self.dataset}', 'lfs_parser' if not args.wo_relation else 'lfs_parser_wo_relation')
        self.model_eval(self.model_dir)
        self.train_batch_size = 8
        self.eval_batch_size = 32
        self.num_epochs = 10
        self.learning_rate = 3e-5
        self.relation_cutoff = 10
        self.num_beams = 3 if args.dataset == 'grailqa' else 4
        self.wo_relation = args.wo_relation
    

    def model_eval(self, model_dir):
        if os.path.isfile(model_dir + '/pytorch_model.bin'):
            self.model = T5ForConditionalGeneration.from_pretrained(model_dir)
            self.model.eval()
            self.model.resize_token_embeddings(len(self.tokenizer))
            self.model.to(self.device)

    def mask_entity_mention_in_skeleton(self, skeleton):
        res = re.sub(r'\[.*?\]', '<entity>', skeleton)         
        return res
    
    def get_logical_form_skeleton(self, lf, entity_label_map):
        skeleton = lf
        toks = skeleton.replace(')', ' ) ').replace('(', ' ( ').split()
        for tok in toks:
            
            #entity
            if tok.startswith('m.') or tok.startswith('g.'):
                if tok in entity_label_map and isinstance(entity_label_map, dict):
                    skeleton = skeleton.replace(tok, '[ ' + entity_label_map[tok].lower() + ' ]')
                else:
                    label = get_label(tok)
                    if label is not None:
                        skeleton = skeleton.replace(tok, '[ ' + label.lower() + ' ]')
            
            #class 
            if tok in self.all_grailqa_classes and len(tok.split('.')) == 2:
                #skeleton = skeleton.replace(tok, '<class>')
                skeleton = skeleton.replace(tok + ' ', '<class> ')
                skeleton = skeleton.replace(tok + ')', '<class>)')

            #literal
            elif 'XMLSchema' in tok:
                #format_pos = tok.find("^^")      
                skeleton = skeleton.replace(tok, '<literal>')
            
            if tok in self.all_grailqa_relations or tok in self.all_fb_relations:
                skeleton = skeleton.replace(tok, '<relation>')

            if len(tok.split('.')) == 3 and 'XMLSchema' not in tok:
                skeleton = skeleton.replace(tok, '<relation>')

            if len(tok.split('.')) == 4:
                skeleton = skeleton.replace(tok, '<relation>')

        #mask reverse relation
        skeleton = skeleton.replace('(R <relation>)', '<relation>')

        return skeleton
    
    def mask_entity_mention_in_skeleton(self, skeleton):
        res = re.sub(r'\[.*?\]', '<entity>', skeleton)         
        return res
    
    def normalize_relation(self, r):
        r = r.replace('_', ' ')
        r = r.replace('.', ' , ')
        return r
    
    def encode(self, dataloader:GrailQAJsonLoader, task_prefix='translate English to Lisp: '):
        
        if not os.path.exists(f'{self.model_dir}/feature_cache'):
            os.makedirs(f'{self.model_dir}/feature_cache')
        
        if self.wo_relation:
            examples_filepath = f'{self.model_dir}/feature_cache/{dataloader.get_dataset_split()}_examples_wo_relation.json'
            encodings_filepath = f'{self.model_dir}/feature_cache/{dataloader.get_dataset_split()}_encodings_wo_relation'
        else:
            examples_filepath = f'{self.model_dir}/feature_cache/{dataloader.get_dataset_split()}_examples.json'
            encodings_filepath = f'{self.model_dir}/feature_cache/{dataloader.get_dataset_split()}_encodings'


        if os.path.isfile(encodings_filepath):
            print(f'Loading encodings from {encodings_filepath}')
            return pickle_load(encodings_filepath)
        
        if os.path.isfile(examples_filepath):
            with open(examples_filepath, 'r') as f:
                print(f'Loading examples from {examples_filepath}')
                examples = json.load(f)
        else:
        
            fb_roles_file = f'dataset/ontology/fb_roles'
            with open(fb_roles_file, 'r') as f:
                content = f.readlines()
            
            relation_class_dict = {}
            for line in content:
                fields = line.split()
                if len(fields) != 3:
                    print('relation class dict error in line ', content.index(line))
                    
                relation_class_dict[fields[1]] = line

            reverse_properties_file = f'dataset/ontology/reverse_properties' 
            reverse_properties = {}
            with open(reverse_properties_file, 'r') as f:
                for line in f:
                    reverse_properties[line.split('\t')[0]] = line.split('\t')[1].replace('\n', '')
                    reverse_properties[line.split('\t')[1].replace('\n', '')] = line.split('\t')[0]

            relation_retrieval_results = read_json_file(f'relation_retriever/outputs/{self.dataset}/{dataloader.get_dataset_split()}_relations.json')
        
            examples = {}

            for idx in tqdm(range(dataloader.len), desc=f'Extracting examples from {self.dataset} {dataloader.get_dataset_split()}'):
                qid = dataloader.get_question_id_by_idx(idx)
                question = dataloader.get_question_by_idx(idx)
                gt_sexpr = dataloader.get_s_expression_by_idx(idx)
                if gt_sexpr is None or gt_sexpr == 'null':
                    print(f'[WARN] No S-expression for question {qid}')
                    continue
                golden_entity = dataloader.get_golden_entity_by_idx(idx)

                target_skeleton = self.get_logical_form_skeleton(gt_sexpr, golden_entity)
                if 'relations' in relation_retrieval_results[str(qid)]:
                    retrieved_relations = relation_retrieval_results[str(qid)]['relations'][:self.relation_cutoff]
                else:
                    retrieved_relations = relation_retrieval_results[str(qid)][:self.relation_cutoff]
                    
                input_seq = task_prefix + question
                if not self.wo_relation:
                    input_seq += ' <relation> ' + ' ; '.join([self.normalize_relation(r) for r in retrieved_relations])

                examples[str(qid)] = {'input': input_seq, 'output': target_skeleton}
            
            dump_json(examples, examples_filepath, indent=4)
            
        #encoding
        print(f'Encoding {len(examples)} examples...')
        res = {}
        input_sequences = [ins['input'] for ins in examples.values()]
        output_sequences = [ins['output'] for ins in examples.values()]
        input_encodings = self.tokenizer(input_sequences, max_length=self.max_source_length, padding='max_length', truncation=True)
        output_encodings = self.tokenizer(output_sequences, max_length=self.max_target_length, padding='max_length', truncation=True)
        labels = output_encodings['input_ids']
        labels = torch.tensor(labels)
        labels[labels == self.tokenizer.pad_token_id] = -100
        res = {'input_ids': input_encodings['input_ids'], 'attention_mask': input_encodings['attention_mask'], 'labels': labels}

        pickle_save(res, encodings_filepath)
        return res

    def train(self):
        
        if os.path.isfile(self.model_dir + '/pytorch_model.bin'):
            print('Model already exists in {}'.format(self.model_dir))
            return

        if self.dataset == 'grailqa':
            train_dataloader = GrailQAJsonLoader('dataset/grailqa/grailqa_v1.0_train.json')
            dev_dataloader = GrailQAJsonLoader('dataset/grailqa/grailqa_v1.0_dev.json')
        elif self.dataset == 'webqsp':
            train_dataloader = WebQSPJsonLoader('dataset/webqsp/WebQSP.ptrain.expr.json')
            dev_dataloader = WebQSPJsonLoader('dataset/webqsp/WebQSP.pdev.expr.json')

        train_encodings = self.encode(train_dataloader)
        dev_encodings = self.encode(dev_dataloader)

        train_dataset = HFDataset2(train_encodings)
        dev_dataset = HFDataset2(dev_encodings)


        self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        self.model.resize_token_embeddings(len(self.tokenizer))

        training_args = Seq2SeqTrainingArguments(output_dir=self.model_dir, do_train=True, do_eval=True,
                                                 # evaluation_strategy=IntervalStrategy.STEPS, save_strategy=IntervalStrategy.STEPS, eval_steps=500,
                                                 # eval_accumulation_steps=200,
                                                 evaluation_strategy=IntervalStrategy.EPOCH, save_strategy=IntervalStrategy.EPOCH,
                                                 per_device_train_batch_size=self.train_batch_size, per_device_eval_batch_size=self.eval_batch_size, num_train_epochs=self.num_epochs,
                                                 learning_rate=self.learning_rate,
                                                 save_total_limit=3,
                                                 load_best_model_at_end=True,
                                                 report_to="none")

        trainer = Seq2SeqTrainer(model=self.model, args=training_args, train_dataset=train_dataset, eval_dataset=dev_dataset)
        trainer.train()

        trainer.save_model(self.model_dir)

    def predict(self, split):

        if self.dataset == 'grailqa':
            if split != 'test':
                dataloader = GrailQAJsonLoader(f'dataset/grailqa/grailqa_v1.0_{split}.json')
            else:
                dataloader = GrailQAJsonLoader('dataset/grailqa/grailqa_v1.0_test_public.json')    
        elif self.dataset == 'webqsp':
            if split != 'test':
                dataloader = WebQSPJsonLoader(f'dataset/webqsp/WebQSP.p{split}.expr.json')
            else:
                dataloader = WebQSPJsonLoader('dataset/webqsp/WebQSP.test.expr.json')


        relation_retrieval_results = read_json_file(f'relation_retriever/outputs/{self.dataset}/{split}_relations.json')
        res = {}

        for idx in tqdm(range(dataloader.len)):
            qid = dataloader.get_question_id_by_idx(idx)
            question = dataloader.get_question_by_idx(idx)

            if 'relations' in relation_retrieval_results[str(qid)]:
                retrieved_relations = relation_retrieval_results[str(qid)]['relations'][:self.relation_cutoff]
            else:
                retrieved_relations = relation_retrieval_results[str(qid)][:self.relation_cutoff]

            input_seq = 'translate English to Lisp: ' + question + ' <relation> ' + ' ; '.join([self.normalize_relation(r) for r in retrieved_relations])
            input_ids = self.tokenizer(input_seq, return_tensors='pt', max_length=self.max_source_length, truncation=True, padding="max_length").input_ids
            outputs = self.model.generate(input_ids.to(self.device), max_length=self.max_target_length, num_beams=self.num_beams, num_return_sequences=self.num_beams,
                                       output_scores=True, return_dict_in_generate=True)
            pred_skeleton = []
            #pred_score = []
            for i in range(0, len(outputs['sequences'])):
                pred = self.tokenizer.decode(outputs['sequences'][i], skip_special_tokens=False)
                pred = pred.replace(self.tokenizer.eos_token, '').replace(self.tokenizer.unk_token, '').replace(self.tokenizer.pad_token, '').strip()
                pred = pred.replace('<literal> )', '<literal>)')
                pred = pred.replace('<relation> )', '<relation>)')
                pred_skeleton.append(pred)
                #pred_score.append(float(outputs['sequences_scores'][i]))  
            
            res[str(qid)] = {'question': question, 'pred_skeleton': pred_skeleton}
        
        if os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        dump_json(res, os.path.join(self.output_dir, f'lfs_{split}_preds.json' if not self.wo_relation else f'lfs_{split}_preds_wor.json'), indent=4)
        
        return 
            
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='grailqa', choices=['grailqa', 'webqsp'])
    parser.add_argument('--model_name', type=str, default='t5-base')
    parser.add_argument('--split', type=str, default='dev')
    parser.add_argument('--output_dir', type=str, default='entity_retriever/outputs')
    parser.add_argument('--model_dir', type=str, default='models')
    parser.add_argument('--wo_relation', action='store_true')
    args = parser.parse_args()

    lfs = LogicalFormSkeletonParser(args)
    lfs.train()

    lfs.predict(split=args.split)
