import argparse
import json
import sys
sys.path.append('..')
sys.path.append('.')

from tqdm import tqdm
from utils.logic_form_util import lisp_to_sparql
from utils.sparql_executor import execute_query
from utils.statistics.webqsp_legacy_eval import CalculatePRF1
from cand_lf_retriever.webqsp_cand_lf_enumerate import get_approx_s_expr
from utils.webqsp_eval_topk_prediction import get_time_macro_clause

def execute_s_expr(expr):
    if 'time_macro' in expr:
        try:
            approx_expr = get_approx_s_expr(expr)
        except:
            return 'null', []
        try:
            additional_clause = get_time_macro_clause(expr)
            approx_sparql = lisp_to_sparql(approx_expr)
            approx_sparql_end = approx_sparql.rfind('}')
            cat_sqarql = approx_sparql[:approx_sparql_end] + additional_clause + approx_sparql[approx_sparql_end:]

            cat_result = execute_query(cat_sqarql)

            return expr, cat_result
        except:
            return 'null', []
    else:
        # query_expr = expr.replace('( ', '(').replace(' )', ')')
        # return query_expr, []
        try:
            # print('parse', query_expr)
            sparql_query = lisp_to_sparql(expr)
            # print('sparql', sparql_query)
            denotation = execute_query(sparql_query)
        except:
            expr = 'null'
            denotation = []
        return expr, denotation


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="dataset/webqsp/WebQSP.test.json")
    parser.add_argument("predict", type=str)
    args = parser.parse_args()

    data = json.load(open(args.data, "r"))

    ranking_results = {}
    #ranking_results = json.load(open('/data/gpfs/projects/punim2072/TIARA/dataset/WebQSP/RnG/webqsp_test_rng_ranking_topk_results.json', 'r'))
    ranking_results = json.load(open('/data/gpfs/projects/punim2072/FTLLM-KBQA/retriever/outputs/webqsp_test_top10_lf_cand_13890_new.json', 'r'))
    #ranking_results = json.load(open('/data/gpfs/projects/punim2072/RG2-KBQA/cand_lf_retriever/outputs/webqsp_test_top10_lf_cand_13890_newer.json', 'r'))
    #ranking_results = json.load(open('/home/gaosx/FTLLM-KBQA/retriever/outputs/webqsp_test_skeleton_match_cand_lf.json', 'r'))

    predictions = []
    with open(args.predict) as f:
        for line in f.readlines():
            predictions.append(json.loads(line.strip('\n')))

    # unique_predictions = []
    # seen_inputs = set()
    # for pred in predictions:
    #     input_text = pred['input']
    #     if input_text not in seen_inputs:
    #         unique_predictions.append(pred)
    #         seen_inputs.add(input_text)
    #         with open(args.predict.replace('.jsonl','uniq.jsonl') , 'a') as f:
    #             f.write(json.dumps(pred) + '\n')
    # predictions = unique_predictions
    

    total = 0.0
    f1sum = 0.0
    recSum = 0.0
    precSum = 0.0
    hits1Sum = 0.0
    numCorrect = 0

    results = {}
    valid_count = 0

    for idx, entry in enumerate(tqdm(data["Questions"])):

        skip = True
        for pidx in range(0, len(entry["Parses"])):
            np = entry["Parses"][pidx]
            if np["AnnotatorComment"]["QuestionQuality"] == "Good" and np["AnnotatorComment"]["ParseQuality"] == "Complete":
                skip = False

        if (len(entry["Parses"]) == 0 or skip):
            continue

        valid_query = ''
        rank = 0
        predicted_ans = []
        for pred in predictions[idx]['predict']:
            rank += 1
            try:
                if '^^' not in pred:
                    pred = pred.replace('http://www.w3.org/2001/XMLSchema#', '^^http://www.w3.org/2001/XMLSchema#')

                pred_sepr, predicted_ans = execute_s_expr(pred)
                if len(predicted_ans) == 0 or len(predicted_ans[0]) == 0:
                    continue
                valid_query = pred
                if len(predicted_ans) > 0:  # there's answer
                    break
            except:
                continue

        if valid_query == '' or valid_query == 'null' or len(predicted_ans) == 0:
            if entry['QuestionId'] in ranking_results:
                if 'candidates' in ranking_results[entry['QuestionId']]:
                    candidate_lfs = ranking_results[entry['QuestionId']]['candidates']
                else:
                    candidate_lfs = ranking_results[entry['QuestionId']]
                    
                for ranking_ins in candidate_lfs :
                    try:
                        lf, ans = execute_s_expr(ranking_ins['logical_form'])
                        if len(ans) and ans[0] != '0':
                            valid_query = lf
                            predicted_ans = ans
                            break
                    except:
                        continue
            rank = -1
        else:
            valid_count += 1

        total += 1

        id = entry["QuestionId"]

        # if id not in PredAnswersById:
        #     print("The problem " + id + " is not in the prediction set")
        #     print("Continue to evaluate the other entries")
        #     continue

        if len(entry["Parses"]) == 0:
            print("Empty parses in the gold set. Breaking!!")
            break

        results[id] = {'logical_form':valid_query, 'answer':predicted_ans, 'rank':rank}

        bestf1 = -9999
        bestf1Rec = -9999
        bestf1Prec = -9999
        bestHits1 = -9999
        for pidx in range(0, len(entry["Parses"])):
            pidxAnswers = entry["Parses"][pidx]["Answers"]
            prec, rec, f1, hits1 = CalculatePRF1(pidxAnswers, predicted_ans)
            if f1 > bestf1:
                bestf1 = f1
                bestf1Rec = rec
                bestf1Prec = prec
                bestHits1 = hits1

        f1sum += bestf1
        recSum += bestf1Rec
        precSum += bestf1Prec
        hits1Sum +=  bestHits1
        if bestf1 == 1.0:
            numCorrect += 1

    output_file = args.predict.replace('.jsonl', '_result.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=4)

    print("Number of questions:", int(total))
    print("Average precision over questions: %.3f" % (precSum / total))
    print("Average recall over questions: %.3f" % (recSum / total))
    print("Average f1 over questions (accuracy): %.3f" % (f1sum / total))
    print("F1 of average recall and average precision: %.3f" % (2 * (recSum / total) * (precSum / total) / (recSum / total + precSum / total)))
    print("True accuracy (ratio of questions answered exactly correctly): %.3f" % (numCorrect / total))
    print("Random hits@1: %.3f" % (hits1Sum / total))
    print("Valid rate: %.3f" % (valid_count / total))

    