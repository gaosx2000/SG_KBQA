import json
import re, os

class GrailQAJsonLoader:

    def __init__(self, file_path: str):
        with open(file_path, 'r', encoding='UTF-8') as file:
            f = json.load(file)
            self.data = f
            self.len = len(self.data)
            self.file_path = file_path

        self.question_id_to_idx_dict = dict()  # question_id: str -> idx: int
        self.build_question_id_to_idx_dict()
    
    def build_question_id_to_idx_dict(self):
        for idx in range(0, self.len):
            question_id = self.get_question_id_by_idx(idx)
            self.question_id_to_idx_dict[str(question_id)] = idx

    def get_idx_by_question_id(self, question_id):
        """
        Get the index in the json file by the question id
        :param question_id: the GrailQA question id
        :return: if the question is in the file, return the index, otherwise -1
        """
        question_id = str(question_id)
        if self.question_id_to_idx_dict is None or len(self.question_id_to_idx_dict) == 0:
            self.build_question_id_to_idx_dict()
        return self.question_id_to_idx_dict.get(question_id, -1)
    
    def get_sparql_by_idx(self, idx):
            return self.data[idx]['sparql_query']
    
    def get_dataset_name(self):
        return 'grailqa'

    def get_s_expression_by_idx(self, idx):
        if 's_expression' not in self.data[idx]:
            return 'null'
        return self.data[idx]['s_expression']

    def get_function_by_idx(self, idx):
        return self.data[idx]['function']

    def get_domains_by_idx(self, idx):
        return self.data[idx]['domains']

    def get_level_by_idx(self, idx):
        if 'level' in self.data[idx]:
            return self.data[idx]['level']
        return 'n/a'

    def get_question_id_by_idx(self, idx, format='int'):
        qid = self.data[idx]['qid']
        if format == 'str':
            return str(qid)
        return qid

    def get_question_by_idx(self, idx):
        return self.data[idx]['question']

    def get_ans_list_by_idx(self, idx):
        return self.data[idx]['answer']

    def get_ans_arg_by_idx(self, idx):
        answers = self.data[idx]['answer']
        res = []
        for answer in answers:
            res.append(answer['answer_argument'])
        return res

    def get_graph_query(self, idx):
        return self.data[idx]['graph_query']
    
    def get_golden_entity_by_idx(self, idx, only_label=False, only_id=False):
        res = dict()
        if self.get_dataset_split() == 'test':
            return res
        graph_query = self.get_graph_query(idx)
        for node in graph_query['nodes']:
            if node['node_type'] == 'entity':
                res[node['id']] = node['friendly_name']
        return res

    def get_num_golden_entity_by_idx(self, idx):
        res = 0
        graph_query = self.get_graph_query(idx)
        for node in graph_query['nodes']:
            if node['node_type'] == 'entity':
                res += 1
        return res

    def get_golden_class_by_idx(self, idx, only_label=False):
        res = []
        graph_query = self.get_graph_query(idx)
        for node in graph_query['nodes']:
            if node['node_type'] == 'class':
                res.append(node)
        if only_label and len(res):
            return [node['id'] for node in res]
        return res

    def get_anchor_entity_class_by_idx(self, idx):
        res = set()
        graph_query = self.get_graph_query(idx)
        for node in graph_query['nodes']:
            if node['node_type'] == 'entity':
                res.add(node['class'])
        return res

    def get_golden_relation_by_idx(self, idx):
        res = set()
        graph_query = self.get_graph_query(idx)
        for edge in graph_query['edges']:
            e = edge['relation']
            res.add(e)
        return list(res)
    
    def get_golden_literal_by_idx(self, idx):
        res = []
        graph_query = self.get_graph_query(idx)
        for node in graph_query['nodes']:
            if node['node_type'] == 'literal':
                res.append(node['id'])
        return res
    
    def get_dataset_split(self):
        if 'train' in self.file_path:
            return 'train'
        elif 'dev' in self.file_path or 'val' in self.file_path:
            return 'dev'
        elif 'test' in self.file_path:
            return 'test'
        return ''
    
