import json
from nltk.tokenize import word_tokenize
from utils.grailqa_json_loader import GrailQAJsonLoader
from collections import defaultdict
import re
from utils.metrics import get_precision, get_recall, get_f1_score_by_pr

def normalize_entity_name(name):
    name = name.lower()

    # the following is only for freebase_complete_all_mention
    name = ' '.join(word_tokenize(name))
    # word_tokenize from nltk will change the left " to ``, which is pretty weird. Fix it here
    name = name.replace('``', '"').replace("''", '"')

    return name

def remove_prefixes_from_name(name):
    if name.startswith('the'):
        name = name[3:]
    return name

def remove_suffixes_from_name(name):
    if '#' in name or '(' in name:
        name = remove_number_suffix(name)
        name = remove_bracket_suffix(name)
    return name

def remove_number_suffix(name):
    res = re.match(r'.*( #[0-9]+)$', name)
    if res:
        name = name[:res.start(1)]
        return name
    else:
        return name


def remove_bracket_suffix(name):
    res = re.match(r'.*( \([^\(\)]+\))$', name)
    if res:
        name = name[:res.start(1)]
        return name
    else:
        return name

def text_matches_main_name(entity, text):
    """
    Check if the entity name is a perfect match on the text.
    :param entity:
    :param text:
    :return:
    """
    text = normalize_entity_name(text)
    text = remove_prefixes_from_name(text)
    name = remove_suffixes_from_name(entity.name)
    name = normalize_entity_name(name)
    name = remove_prefixes_from_name(name)
    if name == text:
        return True
    return False

def finalize_entity_name(name):
    name = normalize_entity_name(name)
    name = remove_prefixes_from_name(name)
    name = remove_suffixes_from_name(name)
    return name

def mention_detection_evaluate(mentions, dataloader:GrailQAJsonLoader):

    stats = defaultdict(lambda: defaultdict(list))

    for idx in range(dataloader.len):
        qid = dataloader.get_question_id_by_idx(idx)
        gold_mentions = dataloader.get_golden_entity_by_idx(idx).values()
        gold_mentions = [finalize_entity_name(gm) for gm in gold_mentions]
        level = dataloader.get_level_by_idx(idx)
        pred_mentions = mentions.get(str(qid), [])
        pred_mentions = [finalize_entity_name(pm) for pm in pred_mentions]

        if len(gold_mentions) == 0 and len(pred_mentions) == 0:
            p = r = f1 = 1.0
        elif len(gold_mentions) == 0 and len(pred_mentions) != 0:
            p = 0.0
            r = 1.0
            f1 = 0.0
        elif len(gold_mentions) != 0 and len(pred_mentions) == 0:
            p = 1.0
            r = 0.0
            f1 = 0.0
        else:
            p = get_precision(gold_mentions, pred_mentions)
            r = get_recall(gold_mentions, pred_mentions)
            f1 = get_f1_score_by_pr(p, r)

        stats[level]['precision'].append(p)
        stats[level]['recall'].append(r)
        stats[level]['f1'].append(f1)
        stats['overall']['precision'].append(p)
        stats['overall']['recall'].append(r)
        stats['overall']['f1'].append(f1)

    levels = ['overall', 'i.i.d.', 'compositional', 'zero-shot']
    for level in levels:
        print(f'{level}:')
        for metric, values in stats[level].items():
            print(f'{metric}: {sum(values) / len(values)}')
        print('-' * 30)

if __name__ == "__main__":
    
    with open('/data/gpfs/projects/punim2072/TIARA/src/retriever/el_files/SpanMD_dev.json', 'r') as f:
        data = json.load(f)

    dataloader = GrailQAJsonLoader('/data/gpfs/projects/punim2072/TIARA/dataset/GrailQA/grailqa_v1.0_dev.json')

    metric_stats = mention_detection_evaluate(data, dataloader)