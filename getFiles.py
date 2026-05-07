#import urllib.request
#from owlready2 import *
import numpy as np
import os

sd_path = os.path.join('data','train_hrt.npy')

#def download(url, tag):
#    urllib.request.urlretrieve(url, os.path.join(sd_path, tag))

dataType = ['Wikidata', 'FB15K', 'Nell10', 'Nell50', 'FB15K10', 'FB15K50', 'FB15K23750', 'WN18RR100', 'DBPEDIA',
            'YAGO2S', 'WN18', 'aircraft']
dataPNum = [430, 1345, 92, 407, 472, 815, 7, 2, 650, 37, 18, 75]
dataRF = ['d15', 'd19', 'd21', 'd22', 'd23', 'd24', 'd25', 'd26', 'd14', 'd12', 'd25', 'd30']
statistic = [[3085248, 430], [14951, 1345], [144, 92], [1098, 407], [974, 472], [3262, 815], [190, 7], [737, 2],
             [3102999, 650], [2260672, 37], [40943, 18], [202476, 75]]

if __name__ == '__main__':
    DATA = 0
    dt = dataType[DATA]
    PNum = dataPNum[DATA]

    dataset = np.load(sd_path)
    print(1)

    #读取源文件
    '''
    triples = []
    with open(os.path.join('data', dt, 'train2id.txt'), 'r', encoding='utf-8') as f1:
        for line in f1.readlines():
            triples.append(line.strip('\n').split())

    with open('train.txt', 'w', encoding="utf8") as f2:
        for ind in range(1, len(triples)):
            f2.write(triples[ind][0] + '\t' + triples[ind][2] + '\t' + triples[ind][1] + '\n')
            f2.write(triples[ind][1] + '\t' + '!' + triples[ind][2] + '\t' + triples[ind][0] + '\n')

    triples = []
    with open(os.path.join('data', dt, 'valid2id.txt'), 'r', encoding='utf-8') as f1:
        for line in f1.readlines():
            triples.append(line.strip('\n').split())

    with open('valid.txt', 'w', encoding="utf8") as f2:
        for ind in range(1, len(triples)):
            f2.write(triples[ind][0] + '\t' + triples[ind][2] + '\t' + triples[ind][1] + '\n')
            f2.write(triples[ind][1] + '\t' + '!' + triples[ind][2] + '\t' + triples[ind][0] + '\n')

    triples = []
    with open(os.path.join('data', dt, 'test2id.txt'), 'r', encoding='utf-8') as f1:
        for line in f1.readlines():
            triples.append(line.strip('\n').split())

    with open('test.txt', 'w', encoding="utf8") as f2:
        for ind in range(1, len(triples)):
            f2.write(triples[ind][0] + '\t' + triples[ind][2] + '\t' + triples[ind][1] + '\n')
            f2.write(triples[ind][1] + '\t' + '!' + triples[ind][2] + '\t' + triples[ind][0] + '\n')


    #下载源KG数据文件
    for i in range(1, 798):
        tag = ''
        if i in range(10):
            cou = 5 - 1
        elif i in range(10, 100):
            cou = 5 - 2
        else:
            cou = 5 - 3
        for j in range(cou):
            tag += '0'
        tag += str(i) + '.owl'
        url = 'http://krr-nas.cs.ox.ac.uk/ontologies/UID/' + tag
        print(url)
        download(url, tag)
    
    entities = {}
    relations = {}
    triples = []
    cu_en = 0
    cu_re = 0
    with open('instance-types_lang=en_transitive.ttl.bz2', 'r', encoding='utf-8') as f1:
        for line in f1.readlines():
            da = line.strip().split()
            if da[0] not in entities:
                sub = cu_en
                entities.setdefault(da[0], cu_en)
                cu_en += 1
            else:
                sub = entities[da[0]]
            if da[2] not in entities:
                obj = cu_en
                entities.setdefault(da[2], cu_en)
                cu_en += 1
            else:
                obj = entities[da[2]]
            if da[1] not in relations:
                rela = cu_re
                relations.setdefault(da[1], cu_re)
                cu_re += 1
            else:
                rela = relations[da[1]]
            triples.append([sub, rela, obj])

    with open('dbpedia_type.tsv', 'w') as f2:
        for tri in triples:
            f2.write(str(tri[0]) + '\t' + str(tri[1]) + '\t' + str(tri[2]) + '\n')

    with open('entities_type.txt', 'w', encoding="utf8") as f2:
        for en, ind in entities.items():
            f2.write(str(ind) + '\t' + en + '\n')

    with open('relation_type.txt', 'w', encoding="utf8") as f2:
        for re, ind in relations.items():
            f2.write(str(ind) + '\t' + re + '\n')

    print(len(entities))
    print(len(relations))
    print(1)
    '''