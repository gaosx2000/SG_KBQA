from itertools import chain
import json
import sys
sys.path.append('.')
from utils.logic_form_util import get_mentioned_entities_from_sparql, extract_mentioned_relations_from_sparql, extract_mentioned_entities_from_sexpr
from utils.file_util import load_json, read_jsonl_as_dict, pickle_load
from utils.webqsp_json_loader import WebQSPJsonLoader
from tqdm import tqdm


def merge_function(elq_entities, facc1_entities):
        
    facc1_entities_mid_set = set(chain(*[[e['id'] for e in sub] for sub in facc1_entities]))
    elq_entities_mid_set = set(chain(*[[e['mid'] for e in sub] for sub in elq_entities]))

    facc1_entities_mid_set = set([mid for mid in facc1_entities_mid_set if mid != 'null' and mid.startswith('m.')])
    elq_entities_mid_set = set([mid for mid in elq_entities_mid_set if mid != 'null' and mid.startswith('m.')])

    facc1_entity_mentions = [sub[0]['mention'] for sub in facc1_entities]
    elq_entity_mentions = [sub[0]['mention'] for sub in elq_entities]

    merged_entities = []
    merged_entities_mid_set = set()

    for elq_entities_per_mention in elq_entities:
        mention = elq_entities_per_mention[0]['mention']
        merged_entities_per_mention = []
        if mention in facc1_entity_mentions:
            facc1_entities_per_mention = facc1_entities[facc1_entity_mentions.index(mention)]
            
            e_idx = 0

            while True:

                if e_idx < len(elq_entities_per_mention) and elq_entities_per_mention[e_idx]['score'] > -5:
                    if elq_entities_per_mention[e_idx]['mid'] != 'null' and elq_entities_per_mention[e_idx]['mid'].startswith('m.'):
                        merged_entities_per_mention.append({'label': elq_entities_per_mention[e_idx]['label'], 'mid': elq_entities_per_mention[e_idx]['mid'], 'mention': mention})
                        merged_entities_mid_set.add(elq_entities_per_mention[e_idx]['mid'])
                
                if e_idx < len(facc1_entities_per_mention) and e_idx < 4:
                    if facc1_entities_per_mention[e_idx]['id'] != 'null' and \
                            facc1_entities_per_mention[e_idx]['id'].startswith('m.') and \
                            facc1_entities_per_mention[e_idx]['id'] not in [e['mid'] for e in merged_entities_per_mention]:
                        
                        merged_entities_per_mention.append({'label': facc1_entities_per_mention[e_idx]['label'], 'mid': facc1_entities_per_mention[e_idx]['id'], 'mention': mention})
                        merged_entities_mid_set.add(facc1_entities_per_mention[e_idx]['id'])
                
                e_idx += 1
                if e_idx >= len(elq_entities_per_mention) and e_idx >= min(3, len(facc1_entities_per_mention)):
                    break

            
        else:
            e_idx = 0
            while True:
                if e_idx < len(elq_entities_per_mention) and elq_entities_per_mention[e_idx]['score'] > -5:
                    if elq_entities_per_mention[e_idx]['mid'] != 'null' and elq_entities_per_mention[e_idx]['mid'].startswith('m.')  and elq_entities_per_mention[e_idx]['score'] > -5:
                        merged_entities_per_mention.append({'label': elq_entities_per_mention[e_idx]['label'], 'mid': elq_entities_per_mention[e_idx]['mid'], 'mention': mention})
                        merged_entities_mid_set.add(elq_entities_per_mention[e_idx]['mid'])
                else:
                    break
                e_idx += 1

        merged_entities.append(merged_entities_per_mention)
                
    
    for facc1_entities_per_mention in facc1_entities:
        mention = facc1_entities_per_mention[0]['mention']
        if mention not in elq_entity_mentions:
            merged_entities_per_mention = []
            e_idx = 0
            while len(merged_entities_per_mention) < 4:
                if e_idx < len(facc1_entities_per_mention):
                    if facc1_entities_per_mention[e_idx]['id'] != 'null' and \
                            facc1_entities_per_mention[e_idx]['id'].startswith('m.') and \
                            facc1_entities_per_mention[e_idx]['id'] not in merged_entities_mid_set:
                        merged_entities_per_mention.append({'label': facc1_entities_per_mention[e_idx]['label'], 'mid': facc1_entities_per_mention[e_idx]['id'], 'mention': mention})
                        merged_entities_mid_set.add(facc1_entities_per_mention[e_idx]['id'])
                else:
                    break
                e_idx += 1
            merged_entities.append(merged_entities_per_mention)
                  
    #elq_entity_cov += set(golden_entities).issubset(set(chain(*[list(map(lambda x: x['mid'], filter(lambda x: x['score'] > -5, entities))) for entities in all_elq_entities[str(qid)]])))
    return merged_entities  


def merge_entity_from_facc1_and_elq(split):
    
    if split != 'test':
        dataloader = WebQSPJsonLoader(f'dataset/webqsp/WebQSP.p{split}.expr.json')
    else:
        dataloader = WebQSPJsonLoader('dataset/webqsp/WebQSP.test.expr.json')

    all_elq_entities = load_json(f'dataset/webqsp/elq_entity_linking/elq_{split}_entities.json')
    all_facc1_entities = load_json(f'entity_retriever/outputs/webqsp/ranked_facc1_{split}_entities.json')
    all_relation_retrieval = load_json(f'relation_retriever/outputs/webqsp/{split}_relations.json')

    relation_cov = 0
    merged_entity_cov = 0
    facc1_entity_cov = 0
    elq_entity_cov = 0
    merged_entity_count= []
    merged_results = {}
    overall_cov = 0


    for idx in tqdm(range(dataloader.len)):

        qid = dataloader.get_question_id_by_idx(idx)
        question = dataloader.get_question_by_idx(idx)
        sparql = dataloader.get_sparql_by_idx(idx)
        sexpr = dataloader.get_s_expression_by_idx(idx)

        golden_entities = get_mentioned_entities_from_sparql(sparql)
        golden_relations = extract_mentioned_relations_from_sparql(sparql)  

        retrieved_relations = all_relation_retrieval.get(qid, []).get('relations', [])
        relation_cov += set(golden_relations).issubset(set(retrieved_relations[:10]))

        facc1_entities = all_facc1_entities.get(qid, [])
        elq_entities = all_elq_entities.get(qid, [])

        merged_entities = merge_function(elq_entities, facc1_entities)
        merged_entities_mids = [e['mid'] for sub in merged_entities for e in sub]

        merged_entity_cov += set(golden_entities).issubset(set(merged_entities_mids))

        elq_entities_mids =  set(chain(*[[e['id'] for e in sub] for sub in facc1_entities]))
        facc1_entities_mids = set(chain(*[[e['mid'] for e in sub] for sub in elq_entities]))
        facc1_entity_cov += set(golden_entities).issubset(facc1_entities_mids)  
        elq_entity_cov += set(golden_entities).issubset(elq_entities_mids)

        # elq_entities_ids = set(chain(*[[e['mid'] for e in sub if e['mid'] != 'null' and e['score'] >= -5 ] for sub in elq_entities]))
        # facc1_entities_ids = set(chain(*[[e['id'] for e in sub[:4] if e['id'] != 'null'] for sub in facc1_entities]))

        overall_cov += set(golden_entities).issubset(elq_entities_mids.union(facc1_entities_mids))

        merged_entity_count.append(len(merged_entities_mids))
        merged_results[qid] = merged_entities

  
    print(f'Relation coverage: {relation_cov / dataloader.len}')
    print(f'Merged entity coverage: {merged_entity_cov / dataloader.len}')
    print(f'FACC1 entity coverage: {facc1_entity_cov / dataloader.len}')
    print(f'ELQ entity coverage: {elq_entity_cov / dataloader.len}')
    print(f'Merged entity average: {sum(merged_entity_count) / dataloader.len}')
    print(f'Max merged entity average: {max(merged_entity_count)}')
    print(f'Overall coverage: {overall_cov / dataloader.len}')

    with open(f'entity_retriever/outputs/webqsp/merged_{split}_entities.json', 'w') as f:
        json.dump(merged_results, f, indent=4)


if __name__ == "__main__":
    merge_entity_from_facc1_and_elq('test')
    merge_entity_from_facc1_and_elq('train')
    merge_entity_from_facc1_and_elq('dev')


