# Beyond Seen Data: Improving KBQA Generalization Through Schema-Guided Logical Form Generation

This repository contains the open-source implementation of the paper.

## Requirements

The code is tested under the following environment setup

* python>=3.10.0
* pytorch==1.11.0
* other requirments please see `requirements.txt`

## Experiment Setup

**Freebase Setup**
- Please follow [Freebase Setup](https://github.com/dki-lab/Freebase-Setup) to set up a Virtuoso service.
  Note that at least 30G RAM and 53G+ disk space is needed for Freebase Virtuoso. The download may take some time. The default port of this service is `localhost:3001`.

**Conda Environment Setup**

```shell
conda create --name sg_kbqa python=3.10
conda activate sg_kbqa
pip install -r requirements.txt
```

**Dataset Setup**

- [GrailQA v1.0](https://dl.orangedox.com/WyaCpL/): train 44,337 / dev 6,763 / test 13,231 from [GrailQA leaderboard](https://dki-lab.github.io/GrailQA/)
- [WebQuestionsSP (WebQSP)](https://www.microsoft.com/en-us/download/details.aspx?id=52763): train 3,097 / test 1,638

Please download the datasets and put them under `dataset/[grailqa, webqsp]/`

Data preprocess for WebQSP (parsing Sparql to S-Expression)
```
python parse_sparql.py
```
It will augment original WebQSP dataset files with S-Expressions and save them in `dataset/webqsp` as `WebQSP.train.expr.json` and `WebQSP.test.expr.json`. Since there is no validation set, we further randomly select 200 examples from the training set for validation, yielding `ptrain` and `pdev` split.

## Runing

- Freebase ontology data and relations data for GrailQA and WebQSP are provided in [data](https://drive.google.com/drive/folders/1R8IcneQU0xf9b0lLXsg5niyF2p1OHw2j?usp=drive_link). Unzip and put them under `dataset/ontology` and `dataset/{dataset_name}/` directories.

- All model checkpoints and ontology data can be downloaded from [checkpoints](https://drive.google.com/drive/folders/1hEQQCqKms56MeOaPzKaonC_RUQC48lsR?usp=sharing). Unzip and put them under `models/{dataset_name}/` directory.

### 1. Relation Retrieval

```bash
python relation_retriever/grailqa_schema_dense_retriever.py --schema_type relation --split [train, dev, test]
python relation_retriever/webqsp_schema_dense_retriever.py --split [train, dev, test]
```

### 2. Entity Retrieval

#### 2.1 Logical Form Sketch Generation

```bash
python entity_retriever/lfs_paser.py --dataset grailqa[webqsp] --split dev[train, test]
```

#### 2.2 Candidate Entity Retrieval

```bash
python entity_retriever/detect_entity_from_mention --dataset grailqa[webqsp] --split dev[train, test]
python entity_retriever/prune_candidate_entity.py --dataset grailqa[webqsp]--split dev[train, test]
```

#### 2.3 Entity Ranking

```shell
#train
sh entity_retriever/run_entity_ranking.sh grailqa[webqsp] train
#evaluate
sh entity_retriever/run_entity_ranking.sh grailqa[webqsp] eval models/grailqa[webqsp]/entity_ranker dev
#predict
sh entity_retriever/run_entity_ranking.sh grailqa[webqsp] eval models/grailqa[webqsp]/entity_ranker dev[train, test]
```

For WebQSP, we also use retrieved entity from [ELQ](https://github.com/facebookresearch/BLINK/tree/main/elq). The entity linking results from ELQ are provided in [data](https://drive.google.com/drive/folders/1R8IcneQU0xf9b0lLXsg5niyF2p1OHw2j?usp=drive_link). Unzip and put them under `dataset/webqsp/elq_entity_linking/`. Merge the entities from ELQ and ranked FACC1 entities:

```bash
python entity_retriever/merge_webqsp_entity.py
```

### 3. Fallback Logical Form Retrieval

#### 3.1 Candidate Logical Form Enumeration 

```bash
#GrailQA
python cand_lf_retriever/grailqa_cand_lf_enumerate.py --split dev[train, test]
#WebQSP
python cand_lf_retriever/webqsp_cand_lf_enumerate.py --split dev[train, test]
```


#### 3.2 Candidate Logical Form Ranking
```shell
#train
sh cand_lf_retriever/run_cand_lf_ranking.sh grailqa[webqsp] train 
#evaluate or predict
sh cand_lf_retriever/run_cand_lf_ranking.sh grailqa[webqsp] eval[predict] models/grailqa[webqsp]/cand_lf_ranker dev[train, test]

```

### 4. Prepare generation dataset

```shell
#SG-KBQA (LLaMA-3.1-8B-Instruct)
python make_gen_dataset.py --dataset grailqa[WebQSP] --split train[dev, test]
#SG-KBQA w/o RG-EMD
python make_gen_dataset.py --dataset grailqa[WebQSP] --split train[dev, test] --wo_lfs
#SG-KBQA w/o RG-CER
python make_gen_dataset.py --dataset grailqa[WebQSP] --split train[dev, test] --wo_cer
#SG-KBQA w/o DED
python make_gen_dataset.py --dataset grailqa[WebQSP] --split train[dev, test] --entity_cutoff 1
#SG-KBQA w/o SC
python make_gen_dataset.py --dataset grailqa[WebQSP] --split train[dev, test] --w/o_class
```

The prepared logical form generation dataset will be under `gen_dataset/{dataset_name}/{split}_examples.json`

### 5. Logical Form Generation

Feel free to use any method or tool you prefer for fine-tuning the generation model. Here for `LLaMA-3.1-8B-Instruct`, we recommend [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory).

### 6. Evaluation with Official Scripts

```bash
# GrailQA evaluation for dev set
python utils/statistics/grailqa_evaluate.py ../dataset/GrailQA/grailqa_v1.0_dev.json <your_prediction_file_path>

# WebQSP evaluation
python utils/statistics/webqsp_legacy_eval.py ../dataset/WebQSP/WebQSP.test.json <your_prediction_file_path>
```

