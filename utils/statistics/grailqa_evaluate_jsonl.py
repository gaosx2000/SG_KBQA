import json
import argparse
import re
import networkx as nx
import sys
from tqdm import tqdm
#sys.path.append('..')
sys.path.append('.')

from collections import defaultdict
from typing import List, Set, Dict
from SPARQLWrapper import SPARQLWrapper, JSON
from utils.logic_form_util import lisp_to_sparql
from utils.sparql_executor import query_var
from tqdm import tqdm
from utils.statistics.grailqa_evaluate import process_ontology, SemanticMatcher


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('predict', type=str, default='predictions.json', help='The path to predictions')
    parser.add_argument('--data', type=str, help='The path to dataset file for evaluation (e.g., dev.json or test.json)',
                    default='dataset/grailqa/grailqa_v1.0_dev.json')

    parser.add_argument('--fb_roles', type=str, default='dataset/ontology/fb_roles', help='The path to ontology file')
    parser.add_argument('--fb_types', type=str, default='dataset/ontology/fb_types', help='The path to ontology file')
    parser.add_argument('--reverse_properties', type=str, default='dataset/ontology/reverse_properties',
                        help='The path to ontology file')

    args = parser.parse_args()

    reverse_properties, relation_dr, relations, upper_types, types = process_ontology(args.fb_roles, args.fb_types,
                                                                                      args.reverse_properties)
    matcher = SemanticMatcher(reverse_properties, relation_dr, relations, upper_types, types)

    #retriever = FreebaseRetriever(freebase_addr='localhost', freebase_port='3001')

    data_path = args.data
    with open(data_path) as f:
        data = json.load(f)
    #ranking_result = {}
    #ranking_result = json.load(open('cand_lf_retriever/outputs/grailqa_dev_top10_lf_cand_grail_bert_ranking.json', 'r'))
    #ranking_result = json.load(open('/data/gpfs/projects/punim2072/TIARA/dataset/GrailQA/dev_tiara_ranking_topk_results.json', 'r'))
    ranking_result = json.load(open('/data/gpfs/projects/punim2072/FTLLM-KBQA/retriever/outputs/grailqa_dev_top10_lf_cand.json', 'r'))
    #llama_data = json.load(open('/data/gpfs/projects/punim2072/LLaMA-Factory/data/grailqa_entity/llama3_dev_examples.json'))

    predictions = []
    with open(args.predict) as f:
        for line in f.readlines():
            predictions.append(json.loads(line.strip('\n')))

    em_sum, f1_sum = 0, 0
    level_count = defaultdict(lambda : 0)
    level_em_sum = defaultdict(lambda : 0)
    level_f1_sum = defaultdict(lambda : 0)

    result = {}
    none_valid = 0


    for idx, item in enumerate(tqdm(data)):

        qid = item['qid']
        level_count[item['level']] += 1

        answer = set()
        if item['answer'] != 'null':
            for a in item['answer']:
                answer.add(a['answer_argument'])

        #target = predictions[idx]['output']
        target = item['s_expression']
        predict = predictions[idx]['predict']

        predicted_ans = []
        valid_query = ''
        rank = 0
        for p in predict:
            rank += 1
            try:
                if '^^' not in p:
                    p = p.replace('http://www.w3.org/2001/XMLSchema#', '^^http://www.w3.org/2001/XMLSchema#')
                predicted_sparql = lisp_to_sparql(p)
                predicted_ans = query_var(predicted_sparql, 'x')
                if len(predicted_ans) == 0 or len(predicted_ans[0]) == 0:  # empty answer
                    continue
                valid_query = p # not empty answer
                break
            except:
                continue
        if valid_query == '' or len(predicted_ans) == 0 or predicted_ans[0] == '0':
            rank = -1
            none_valid += 1
            if str(qid) in ranking_result:
                for ranking_ins in ranking_result[str(qid)]:
                    try:
                        sparql = lisp_to_sparql(ranking_ins['logical_form'])
                        ans = query_var(sparql, 'x')
                        if len(ans) and ans[0] != '0':
                            valid_query = ranking_ins['logical_form']
                            predicted_ans = ans
                            break
                    except:
                            continue
        
        result[str(qid)] = {'logical_form': valid_query, "answer": list(predicted_ans), "rank": rank}

        # masked_target = re.sub(r'\[.*?\]', '<entity>', target)
        # masked_predict = re.sub(r'\[.*?\]', '<entity>', predict)

        #em = matcher.same_logical_form(masked_predict, masked_target)
        em = matcher.same_logical_form(valid_query, target)
        em_sum += em
        level_em_sum[item['level']] += em
        if em:
            f1_sum += 1
            level_f1_sum[item['level']] += 1
        else:
            predict_answer = set(predicted_ans)
            if len(predict_answer.intersection(answer)) != 0:
                precision = len(predict_answer.intersection(answer)) / len(predict_answer)
                recall = len(predict_answer.intersection(answer)) / len(answer)

                f1_sum += (2 * recall * precision / (recall + precision))
                level_f1_sum[item['level']] += (2 * recall * precision / (recall + precision))

    output_file = args.predict.replace('.jsonl', '_result.json')
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=4)

    # with open('../logs/error_list.json', 'w') as f:
    #     json.dump(error_list, f, indent=4)

    stats = {}
    stats['em'] = em_sum / len(data)
    stats['f1'] = f1_sum / len(data)
    stats['em_iid'] = level_em_sum['i.i.d.'] / level_count['i.i.d.']
    stats['f1_iid'] = level_f1_sum['i.i.d.'] / level_count['i.i.d.']
    stats['em_comp'] = level_em_sum['compositional'] / level_count['compositional']
    stats['f1_comp'] = level_f1_sum['compositional'] / level_count['compositional']
    stats['em_zero'] = level_em_sum['zero-shot'] / level_count['zero-shot']
    stats['f1_zero'] = level_f1_sum['zero-shot'] / level_count['zero-shot']

    print(stats)
    print(none_valid/len(data))

    #types = get_entity_types('m.0pm2fgf')
    #print(types)


