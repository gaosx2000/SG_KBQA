import os
from utils.webqsp_json_loader import WebQSPJsonLoader
from utils.grailqa_json_loader import GrailQAJsonLoader
from tqdm import tqdm
import json
from itertools import chain
import argparse
from utils.sparql_executor import get_label, get_types
from utils.file_util import read_json_file, dump_json
from utils.logic_form_util import get_mentioned_entities_from_sparql, extract_mentioned_relations_from_sparql

special_tokens = {
    'domain_class': '[D]',
    'name': '[N]',
    'range_class': '[R]',
    'id': '[ID]',
    'entity_class': '[C]'
}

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

def get_class_for_relation(r):

    result = {
        'domain_class': '',
        'range_class': '',
        'name': r
    }

    if r in relation_class_dict:
        line = relation_class_dict[r].replace('\n', '').split()
        if len(line) != 3:
            print(f'relation class dict error for {r} : ', line)
        result['domain_class'] = line[0]
        result['range_class'] = line[2]
    elif r in reverse_properties and reverse_properties[r] in relation_class_dict:
            print(f'Using reverse relation schema for {r}')
            line = relation_class_dict[reverse_properties[r]].replace('\n', '').split()
            result['domain_class'] = line[2]
            result['range_class'] = line[0]
    else:
        print(f'No valid schema for {r}')
    
    return result

    


def extract_examples(dataset_id, split_id, entity_cutoff, relation_cutoff, wo_class, wo_cer, wo_lfs): 


    if dataset_id == 'grailqa':
        if split_id == 'test':
            dataloader = GrailQAJsonLoader('dataset/grailqa/grailqa_v1.0_test_public.json')
        else:
            dataloader = GrailQAJsonLoader(f'dataset/grailqa/grailqa_v1.0_{split_id}.json')

    elif dataset_id == 'webqsp':
        if split_id != 'test':
            dataloader = WebQSPJsonLoader(f'dataset/webqsp/WebQSP.p{split_id}.expr.json')
        else:
            dataloader = WebQSPJsonLoader('dataset/webqsp/WebQSP.test.expr.json')

    all_entity_retrieval_results = {}

    if dataset_id == 'webqsp':
        entity_file_path = f'entity_retriever/outputs/{dataset_id}/merged_{split_id}_entities.json'
        
    elif dataset_id == 'grailqa':
        entity_file_path =  f'entity_retriever/outputs/{dataset_id}/ranked_pruned_facc1_{split_id}_entities.json'

    if wo_cer:
        entity_file_path = entity_file_path.replace('entities', 'entities_wo_cer')
    
    if wo_lfs:
        entity_file_path = entity_file_path.replace('entities', 'entities_wo_lfs')

    all_entity_retrieval_results = read_json_file(entity_file_path)
    print(f'Loaded {len(all_entity_retrieval_results)} entity retrieval results from {entity_file_path}')

    all_relation_retrieval_results = read_json_file(f'relation_retriever/outputs/{dataset_id}/{split_id}_relations.json')
    print(f'Loaded {len(all_relation_retrieval_results)} relation retrieval results from relation_retriever/outputs/{dataset_id}/{split_id}_relations.json')

    examples = []

    for idx in tqdm(range(dataloader.len), desc=f'Extracting {dataset_id} {split_id} examples'):

        qid = dataloader.get_question_id_by_idx(idx)
        question = dataloader.get_question_by_idx(idx)
        s_expr = dataloader.get_s_expression_by_idx(idx)

        if split_id != 'test' and (s_expr is None or s_expr == 'null'):
            print(f'Warning: empty s-expression for {qid} - Skipping')
            continue

        retrieved_relations = all_relation_retrieval_results[str(qid)].get('relations', [])
        all_relation_classes = []
        entity_mid_list = []

        #Relation
        relation_input = ''

        if wo_class:
            #w/o SG-LFG
            relation_input += '\nCandidate relations:\n'    
            relation_input += '\n'.join(retrieved_relations[:relation_cutoff])


        else:
            #w SG-LFG 
            relation_input += f'\nCandidate relations with their corresponding domain class {special_tokens["domain_class"]}, name {special_tokens["name"]}, range class {special_tokens["range_class"]}:\n'
            for r in retrieved_relations[:relation_cutoff]: 
                relation_with_class = get_class_for_relation(r)
                r_context = [special_tokens['domain_class'], relation_with_class['domain_class'], special_tokens['name'], relation_with_class['name'], special_tokens['range_class'], relation_with_class['range_class']]
                relation_input += ' '.join(r_context) + '\n'
                all_relation_classes.append(relation_with_class['domain_class'])
                all_relation_classes.append(relation_with_class['range_class'])

        #Entity
        entity_input = ''

        if wo_class:
            #w/o SG-LFG

            entity_input += f'\nCandidate entities with their corresponding id {special_tokens["id"]}, name {special_tokens["range_class"]}:\n'
            for candidate_entity_per_mention in all_entity_retrieval_results.get(str(qid), []):
                for cand_entity in candidate_entity_per_mention[:entity_cutoff]:
                    cand_entity_id = cand_entity['id'] if 'id' in cand_entity else cand_entity['mid']
                    cand_entity_name = cand_entity['label'] if cand_entity['label'] != None else cand_entity['mention']
                    entity_mid_list.append(cand_entity_id)
                    entity_context = [special_tokens['id'], cand_entity_id, special_tokens['name'], cand_entity_name]
                    entity_input += ' '.join(entity_context) + '\n'
                    entity_mid_list.append(cand_entity_id)

        else:
            #w SG-LFG
            entity_input += f'Candidate entities with their corresponding id {special_tokens["id"]}, name {special_tokens["name"]}, class {special_tokens["entity_class"]}:\n'
            for candidate_entity_per_mention in all_entity_retrieval_results.get(str(qid), []):
                for cand_entity in candidate_entity_per_mention[:entity_cutoff]:
                    cand_entity_id = cand_entity['id'] if 'id' in cand_entity else cand_entity['mid']
                    cand_entity_name = cand_entity['label'] if cand_entity['label'] != None else cand_entity['mention']
                    entity_classes = get_types(cand_entity_id)
                    sorted_classes = sorted([c for c in entity_classes if c in all_relation_classes],
                        key=lambda x: all_relation_classes.index(x))
                    entity_context = [special_tokens['id'], cand_entity_id, special_tokens['name'], cand_entity_name, special_tokens['entity_class'], ' ; '.join(sorted_classes)]
                    entity_input += ' '.join(entity_context) + '\n'
                    entity_mid_list.append(cand_entity_id)
  
        ex = {'qid': qid, 
                'instruction': 'Please translate the following question into logical form using the provided relations and entities.',
                'input': 'Question: ' + question + relation_input + entity_input, 
                'output': s_expr}
            


        examples.append(ex)

    print('-' * 50)
    print(f'finished extracting examples for {dataset_id} {split_id} dataset with {len(examples)} examples')
    print('showing the first example: ', qid)
    print('instruction:', examples[0]['instruction'])
    print('input:', examples[0]['input'])
    print('output:', examples[0]['output'])    

        
    output_dir = f'gen_dataset/{dataset_id}'
    output_dir += '_wo_class' if wo_class else ''
    output_dir += '_wo_ded' if entity_cutoff == 1 else ''
    output_dir += '_wo_cer' if wo_cer else ''
    output_dir += '_wo_lfs' if wo_lfs else ''
    if os.path.exists(output_dir) == False:
        os.makedirs(output_dir)
    output_file = os.path.join(output_dir, f'{split_id}_examples.json')

    dump_json(examples, output_file, indent=4)
    print(f'Saved {len(examples)} examples to {output_file}')

    return



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, choices=['webqsp', 'grailqa'])
    parser.add_argument('--split', type=str, required=True, choices=['train', 'dev', 'test'])
    parser.add_argument('--entity_cutoff', type=int, default=2)
    parser.add_argument('--relation_cutoff', type=int, default=20)
    parser.add_argument('--wo_class', action='store_true')
    parser.add_argument('--wo_cer', action='store_true')
    parser.add_argument('--wo_lfs', action='store_true')
    args = parser.parse_args()

    print(f'Extracting examples for {args.dataset} {args.split} dataset')
    print(f'Entity cutoff: {args.entity_cutoff}')
    print(f'Relation cutoff: {args.relation_cutoff}')
    print(f'Schema Guided: {not args.wo_class}')
           
    extract_examples(args.dataset, args.split, args.entity_cutoff, args.relation_cutoff, args.wo_class, args.wo_cer, args.wo_lfs)


