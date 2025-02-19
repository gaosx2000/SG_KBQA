from json import load 
import re, sys, os, json, logging
from tqdm import tqdm
import argparse
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))
sys.path.append('.')
import surface_index_memory
from utils.grailqa_json_loader import GrailQAJsonLoader
from utils.webqsp_json_loader import WebQSPJsonLoader
from utils.file_util import load_json
from utils.logic_form_util import get_mentioned_entities_from_sparql
from utils.mention_detect_util import mention_detection_evaluate

logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s - %(levelname)s - %(message)s",  
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ENTITY_LIST_FILE = os.path.join(current_dir, "data/entity_list_file_freebase_complete_all_mention")
SURFACE_MAP_FILE = os.path.join(current_dir, "data/surface_map_file_freebase_complete_all_mention")
FREEBASE_FILE = os.path.join(current_dir, "data/freebase_complete_all_mention")


def get_mentions_from_sketches(dataloader, gt_mention=False):

    all_mentions = {}
    if dataloader.get_dataset_name() == 'grailqa' and gt_mention:
        logger.info(f'Start entity linking for GrailQA train set with golden mentions')
        for idx in range(dataloader.len):
            qid = dataloader.get_question_id_by_idx(idx)
            gold_mentions = dataloader.get_golden_entity_by_idx(idx).values()
            all_mentions[str(qid)] = list(gold_mentions) 

    else:
        sketch_pred_file = os.path.join(current_dir, f'../outputs/{dataloader.get_dataset_name()}/lfs_{dataloader.get_dataset_split()}_preds.json')
        if not os.path.isfile(sketch_pred_file):
            raise ValueError(f"File {sketch_pred_file} does not exist")
        logger.info(f'Start entity linking for {dataloader.get_dataset_name()} {dataloader.get_dataset_split()} set with {sketch_pred_file} mention data from sketch')
        sketch_preds = load_json(sketch_pred_file)
        logger.info(f"Loaded predicted sketches for {len(sketch_preds)} questions")

        for qid, ins in sketch_preds.items():
            pred_sketches = ins.get('pred_skeleton', [])
            pred_mentions = []
            for ps in pred_sketches:
                pred_mentions.extend(re.findall(r'\[ .*?\ ]', ps))
            pred_mentions = [pm[2:-2].lower() for pm in pred_mentions]
            pred_mentions = sorted(list(set(pred_mentions)), key=lambda x: pred_mentions.count(x), reverse=True) 
            all_mentions[qid] = pred_mentions
        
        logger.info(f'Finished mention extraction for {len(all_mentions)} questions')

        if dataloader.get_dataset_name() == 'grailqa' and dataloader.get_dataset_split() != 'test':
            mention_detection_evaluate(all_mentions, dataloader)             
                
    return all_mentions

def facc1_entity_linking(dataloader, all_mentions, output_dir):

    logger.info(f"Start facc1 entity linking for {dataloader.get_dataset_name()} {dataloader.get_dataset_split()} set")

    surface_index = surface_index_memory.EntitySurfaceIndexMemory(ENTITY_LIST_FILE, SURFACE_MAP_FILE, FREEBASE_FILE) 

    el_results = {}
    coverage = 0
    mention_count = []
    unvalid_mention_count = []

    for idx in tqdm(range(dataloader.len)):
        qid = dataloader.get_question_id_by_idx(idx)
        mentions = all_mentions[str(qid)]
        question = dataloader.get_question_by_idx(idx)
        mids = set()
        all_entities = []
        for mention in mentions:
            entities_per_mention = []

            entities = surface_index.get_entities_for_surface(mention)

            if len(entities) == 0 and len(mention) > 3 and mention.split()[0] == 'the':
                mention = mention[3:].strip()
                entities = surface_index.get_entities_for_surface(mention)
            # logger.info('Removing the then Surface Entitis', len(entities), entities)
            elif len(entities) == 0 and f'the {mention}' in question:
                mention = f'the {mention}'
                entities = surface_index.get_entities_for_surface(mention)
            # logger.info('Adding the then Surface Entitis', len(entities), entities)

            if len(entities) == 0:
                continue

            entities = sorted(entities, key=lambda x:x[1], reverse=True)
            for i, (e, surface_score) in enumerate(entities):
                if e.id in mids:
                    continue
                mids.add(e.id)
                entities_per_mention.append({'label': e.name, 'mention': mention, 'pop_score':e.score, 'id': e.id, 'surface_score': surface_score})
            
            entities_per_mention = sorted(entities_per_mention, key=lambda x: x['surface_score'], reverse=True)
            all_entities.append(entities_per_mention)

        if dataloader.get_dataset_name() == 'grailqa':
            gold_entities = list(dataloader.get_golden_entity_by_idx(idx).keys())  
        else:
            sparql = dataloader.get_sparql_by_idx(idx)
            gold_entities = get_mentioned_entities_from_sparql(sparql)

        coverage += set(gold_entities).issubset(mids)
        mention_count.append(len(all_entities)) 
        unvalid_mention_count.append(len(all_entities)-len(gold_entities))

        el_results[str(qid)] = all_entities

    logger.info(f'Skeleton Cutoff: {min(args.sketches_cutoff, len(all_mentions[str(qid)]))}')
    logger.info(f'Coverage: {coverage/dataloader.len}')
    logger.info(f'Average Mention Count: {sum(mention_count)/len(mention_count)}')
    logger.info(f'Max Mention Count: {max(mention_count)}')
    logger.info(f'Avg Unvalid Mention Count: {sum(unvalid_mention_count)/len(unvalid_mention_count)}')
    logger.info(f'Max Unvalid Mention Count: {max(unvalid_mention_count)}')

    if not os.path.exists(f'{output_dir}/{dataloader.get_dataset_name()}'):
        os.makedirs(f'{output_dir}/{dataloader.get_dataset_name()}')

    with open(f'{output_dir}/{dataloader.get_dataset_name()}/facc1_{dataloader.get_dataset_split()}_entities_spanmd.json', 'w') as f:
        json.dump(el_results, f)

    logger.info(f"Finished facc1 entity linking for {dataloader.get_dataset_name()} {dataloader.get_dataset_split()} set")
    logger.info(f"Saved entity linking results to {output_dir}/{dataloader.get_dataset_name()}/{dataloader.get_dataset_split()}_facc1_entities.json")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', type=str, required=True, choices=['train', 'dev', 'test'])
    parser.add_argument('--dataset', type=str, required=True, choices=['grailqa', 'webqsp'])
    parser.add_argument('--output_dir', type=str, default=os.path.join(current_dir, 'outputs'))
    parser.add_argument('--gt_mention', action='store_true')
    parser.add_argument('--md_file', type=str, default=None)

    args = parser.parse_args()

    if args.dataset == 'grailqa':
        if args.split != 'test':
            dataloader = GrailQAJsonLoader(os.path.join(current_dir, f'../dataset/grailqa/grailqa_v1.0_{args.split}.json'))
        else:
            dataloader = GrailQAJsonLoader(os.path.join(current_dir, '../dataset/grailqa/grailqa_v1.0_test_public.json'))    
    elif args.dataset == 'webqsp':
        if args.split != 'test':
            dataloader = WebQSPJsonLoader(os.path.join(current_dir, f'../dataset/webqsp/WebQSP.p{args.split}.expr.json'))
        else:
            dataloader = WebQSPJsonLoader(os.path.join(current_dir, f'../dataset/webqsp/WebQSP.test.expr.json'))
    
    if args.md_file:
        all_mentions = load_json(args.md_file)
    else:    
        all_mentions = get_mentions_from_sketches(dataloader, args.gt_mention)
    facc1_entity_linking(dataloader, all_mentions, args.output_dir)
    



    
    


                


    
