import os
import sys, logging
sys.path.append('.')
from tqdm import tqdm
from utils.grailqa_json_loader import GrailQAJsonLoader
from utils.webqsp_json_loader import WebQSPJsonLoader
from utils.file_util import load_json, read_json_file, dump_json
from utils.cached_enumeration import CacheBackend, OntologyInfo
import argparse
from tqdm import tqdm
from itertools import chain
current_dir = os.path.dirname(os.path.abspath(__file__))

logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s - %(levelname)s - %(message)s",  
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

TOTAL = 10

def prune_candidate_entity_with_relations(dataset, split, all_candidate_entities, pop_num, rel_num=10):
    if dataset == 'grailqa':
        if split != 'test':
            dataloader = GrailQAJsonLoader(f'dataset/grailqa/grailqa_v1.0_{split}.json')
        else:
            dataloader = GrailQAJsonLoader('dataset/grailqa/grailqa_v1.0_test_public.json')    
    elif dataset == 'webqsp':
        if split != 'test':
            dataloader = WebQSPJsonLoader(f'dataset/webqsp/WebQSP.p{split}.expr.json')
        else:
            dataloader = WebQSPJsonLoader('dataset/webqsp/WebQSP.test.expr.json')

    relation_retrieval_results = read_json_file(f'relation_retriever/outputs/{dataset}/{split}_relations.json')

    res = {}
    before_prune_recall = 0
    pop_recall = 0
    comb_prune_recall = 0
    
    # Variables to track candidate entity counts
    total_mentions = 0
    total_entities_before_prune = 0
    total_entities_after_prune = 0

    for idx in tqdm(range(dataloader.len), desc=f'Pruning candidate entities for {dataset}_{split}'):
        qid = str(dataloader.get_question_id_by_idx(idx))
        candidate_entities = all_candidate_entities.get(qid, [])

        # Track the number of mentions and candidate entities before pruning
        total_mentions += len(candidate_entities)
        total_entities_before_prune += sum(len(entities_per_mention) for entities_per_mention in candidate_entities)

        if 'relations' in relation_retrieval_results[str(qid)]:
            pred_relations = relation_retrieval_results[str(qid)]['relations'][:rel_num]
        else:
            pred_relations = relation_retrieval_results[str(qid)][:rel_num]

        pruned_candidate_entities = []
        for entities_per_mention in candidate_entities:
            if len(entities_per_mention) == 0 or len(entities_per_mention) <= TOTAL:
                pruned_candidate_entities.append(entities_per_mention)  
                continue
            else:
                pruned_entities_per_mention = []
                for i, e in enumerate(entities_per_mention):
                    if i < pop_num:
                        pruned_entities_per_mention.append(e)
                    else:
                        in_relations, out_relations = CacheBackend.cache.query_relations(e['id'])
                        adjacent_relations = set(in_relations).union(set(out_relations))
                        if set(pred_relations).intersection(adjacent_relations):
                            pruned_entities_per_mention.append(e)
                        if len(pruned_entities_per_mention) == TOTAL:
                            break
                if len(pruned_entities_per_mention) < TOTAL:
                    for e in entities_per_mention:
                        if e['id'] not in [e['id'] for e in pruned_entities_per_mention]:
                            pruned_entities_per_mention.append(e)
                        if len(pruned_entities_per_mention) == TOTAL:
                            break
            pruned_candidate_entities.append(pruned_entities_per_mention)

        # Track the number of pruned entities after pruning
        total_entities_after_prune += sum(len(entities_per_mention) for entities_per_mention in pruned_candidate_entities)

        res[qid] = pruned_candidate_entities

        if dataset == 'grailqa':
            if split != 'test':
                gold_entity_ids = list(dataloader.get_golden_entity_by_idx(idx).keys())
            else:
                gold_entity_ids = []
        else:
            gold_entity_ids = dataloader.get_mentioned_entities_from_sparql(idx)

        before_prune_recall += set(gold_entity_ids).issubset(set(list(chain(*[list(map(lambda x: x['id'], entities)) for entities in candidate_entities]))))
        pop_recall += set(gold_entity_ids).issubset(set(list(chain(*[list(map(lambda x: x['id'], entities[:TOTAL])) for entities in candidate_entities]))))
        comb_prune_recall += set(gold_entity_ids).issubset(set(list(chain(*[list(map(lambda x: x['id'], entities[:TOTAL])) for entities in pruned_candidate_entities]))))

    # Compute average number of entities per mention before and after pruning
    avg_entities_before_prune = total_entities_before_prune / total_mentions if total_mentions > 0 else 0
    avg_entities_after_prune = total_entities_after_prune / total_mentions if total_mentions > 0 else 0

    if dataset != 'grailqa' or split != 'test':
        logger.info(f'popularity top: {pop_num}')
        logger.info(f'Before prune recall: {before_prune_recall / dataloader.len}')
        logger.info(f'popularity prune recall: {pop_recall / dataloader.len}')
        logger.info(f'popularity + relation prune recall: {comb_prune_recall / dataloader.len}')
        logger.info(f'Average number of candidates per mention before prune: {avg_entities_before_prune}')
        logger.info(f'Average number of candidates per mention after prune: {avg_entities_after_prune}')
   
    return comb_prune_recall / dataloader.len, res


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', type=str, required=True, choices=['train', 'dev', 'test'])
    parser.add_argument('--dataset', type=str, required=True, choices=['grailqa', 'webqsp'])
    parser.add_argument('--rel_num', type=int, default=10)
    parser.add_argument('--output_dir', type=str, default=os.path.join(current_dir, 'outputs'))
    args = parser.parse_args()

    logger.info(f'Pruning candidate entities for {args.dataset}_{args.split} set')

    CacheBackend.init_cache_backend(args.dataset)
    OntologyInfo.init_ontology_info()

    pop_num = 1 if args.dataset == 'grailqa' else 3

    all_candidate_entities = load_json(f'{args.output_dir}/{args.dataset}/facc1_{args.split}_entities.json')
    coverage, res = prune_candidate_entity_with_relations(args.dataset, args.split, all_candidate_entities, pop_num, args.rel_num)
    logger.info(f'Pruning candidate entities for {args.dataset}_{args.split} ({len(all_candidate_entities)} ins) with popularity top {pop_num}')
    #beam = WEBQSP_BEAM if args.dataset == 'webqsp' else GRAILQA_BEAM
    output_file = f'{args.output_dir}/{args.dataset}/pruned_facc1_{args.split}_entities.json'
    dump_json(res, output_file)
    logger.info(f'Pruned candidate entities are saved in {output_file}')

    CacheBackend.exit_cache_backend()