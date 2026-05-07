import os
import json
import ast
import pickle
from mapping import dataType, dataPNum, dataRF

relations = {}
rel = set()
entities = set()
ent = {}
entName = {}
entitiesType = {}
type = set()
length = 0

if __name__ == '__main__':
    DATA = 11

    targetType = dataType[DATA]
    targetPNum = dataPNum[DATA]
    TKG_idx = dataRF[DATA]
    method = ['amie', 'rlvlr', 'transferrl', 'AnyBURL']
    rules = []
    formFlag = 1
    counter = 0
    counter1 = 0
    counter2 = 0
    counter3 = 0
    teru = []
    head = set()
    rule_stas = {}
    temprules = {}
    htemprules = {}
    for pt in range(10):
        if formFlag == 1:
            # if os.path.exists(os.path.join('bigout', 'Frules_Ared_%s_%s' % (TKG_idx, str(pt)))):
            #if os.path.exists(os.path.join('rules', method[0], targetType, 'Frules_Ared_%s_%s' % (TKG_idx, str(pt)))):
            if os.path.exists(os.path.join('task', targetType, 'Frules_Ared_%s_%s' % (TKG_idx, str(pt)))):
            # if os.path.exists(os.path.join('local', targetType, 'Frules_Ared_%s_%s' % (TKG_idx, str(pt)))):
                #with open(os.path.join('bigout', 'Frules_Ared_%s_%s' % (str(TKG_idx), str(pt))), 'rb') as f:
                #with open(os.path.join('rules', method[0], targetType, 'Frules_Ared_%s_%s' % (str(TKG_idx), str(pt))),'rb') as f:
                with open(os.path.join('task', targetType, 'Frules_Ared_%s_%s' % (str(TKG_idx), str(pt))),'rb') as f:
                #with open(os.path.join('local', targetType, 'Frules_Ared_%s_%s' % (str(TKG_idx), str(pt))),'rb') as f:
                    targetRules = pickle.load(f, encoding='iso-8859-1')
                    cou = 0

                    zeros = 0
                    for tr in targetRules:
                        # if tr[4].shape[1] == 2:
                        #    temprules.append(tr)

                        if float(tr[1]) > 0.1 and float(tr[2]) > 0.01:
                            temprules.setdefault(tr[0], []).append(tr)
                            cou += 1
                            zeros += 1
                            counter += 1
                            head.add(tr[0])
                            if tr[4].shape[1] == 2:
                                counter1 = counter1 + 1
                                # temprules.append(tr)
                            if tr[4].shape[1] == 3:
                                counter2 = counter2 + 1
                            if tr[4].shape[1] == 4:
                                counter3 = counter3 + 1
                            if tr[1] > 0.7 and tr[2] > 0.7:
                                htemprules.setdefault(tr[0], []).append(tr)
                                teru.append(tr)
                    rule_stas.setdefault(tr[0], cou)
                    if zeros == 0:
                        print('谓词' + str(pt) + '谓词数为0')
        if formFlag == 2:
            pass
    print('规则总数为' + str(counter))
    print('高质量规则总数为' + str(len(teru)))
    print('谓词数为' + str(len(head)))
    print('长度为2的规则总数为' + str(counter1))
    print('长度为3的规则总数为' + str(counter2))
    print('长度为4的规则总数为' + str(counter3))

    #'''
    with open(os.path.join('data', 'YAGO2S', 'predindex.txt'), encoding='utf-8') as f1:
        for line in f1:
            relation = line.strip().split(',')
            relations.setdefault(relation[1][3:-3], int(relation[0][1:]))
    # for yago2s
    #with open(os.path.join('data', 'WIKIDATA', 'wikidata.2014.12.tsv'), encoding='utf-8') as f2:
    #    for line in f2:
    #        tri = line.strip().split()
    #        entities.add(tri[0])
    #        entities.add(tri[2])
    #with open(os.path.join('data', 'YAGO2S', 'yago2s_type.txt'), encoding='utf-8') as f3:
    #    for line in f3:
    #        tri = line.strip().split()
    #        if tri[1] == 'rdf:type':
    #            if tri[0] in entities:
    #                entitiesType.setdefault(tri[0], []).append(tri[2])
    #                type.add(tri[2])
    #for WIKIDATA
    #with open(os.path.join('data', 'WIKIDATA', 'wikidata.2014.12.tsv'), encoding='utf-8') as f2:
    #    for line in f2:
    #        tri = line.strip().split()
    #        ent.setdefault(tri[0].strip('<').strip('>').split('_')[-1], tri[0].strip('<').strip('>'))
    #        ent.setdefault(tri[2].strip('<').strip('>').split('_')[-1], tri[2].strip('<').strip('>'))
    #        rel.add(tri[1])
    #with open(os.path.join('data', 'WIKIDATA', 'wikidata_type0.txt'), encoding='utf-8') as f3:
    #    for line in f3:
    #        tri = line.strip().split('\t')
    #        entName.setdefault(tri[0], tri[1] + '_' + tri[0])
    #        if tri[0] in ent.keys():
    #            for i in range(2, len(tri)):
    #                entitiesType.setdefault(ent.get(tri[0]), []).append(tri[i])
    #                type.add(tri[i])
    #for DBpedia 3.8
    with open(os.path.join('data', 'DBPEDIA 3.8', 'dbpedia.3.8.tsv'), encoding='utf-8') as f1:
        for line in f1:
            tri = line.strip().split()
            if tri[0][1] == 'd':
                ent.setdefault(tri[0].strip('<').strip('>')[3:], tri[0].strip('<').strip('>'))
            if tri[2][1] == 'd':
                ent.setdefault(tri[2].strip('<').strip('>')[3:], tri[2].strip('<').strip('>'))
            if tri[0][1] == 'h':
                ent.setdefault(tri[0].strip('<').strip('>'), tri[0].strip('<').strip('>'))
            if tri[2][1] == 'h':
                ent.setdefault(tri[2].strip('<').strip('>'), tri[2].strip('<').strip('>'))
    with open(os.path.join('data', 'DBPEDIA 3.8', 'instance_types_en.nt'), encoding='utf-8') as f3:
        for line in f3:
            tri = line.strip().split()
            tmE = tri[0].strip('<').strip('>').split('/')[-1]
            if tmE in ent.keys():
                entitiesType.setdefault(ent.get(tmE), []).append(tri[2])
                type.add(tri[2])
    with open(os.path.join('data', 'DBPEDIA 3.8', 'entity2type.txt'), 'w', encoding='utf-8') as f2:
        for i, v in entitiesType.items():
            f2.write(i + '\t' + '\t'.join(v) + '\n')
    with open(os.path.join('data', 'DBPEDIA 3.8', 'type2id.txt'), 'w', encoding='utf-8') as f2:
        for t in type:
            #if t in entName.keys():
            #    f2.write(entName.get(t) + '\t' + t + '\n')
            f2.write(t + '\t' + str(length) + '\n')
            length = length + 1
    print(len(ent))
    print(len(entitiesType))
    print(length)
    '''
    with open(os.path.join('data', 'WIKIDATA', 'wikidata_type.txt'), 'w', encoding='utf-8') as f2:
        with open(os.path.join('data', 'WIKIDATA', '20141229.json'), encoding='utf-8') as f:
            for line in f:
                if line.startswith('{'):
                    dic = json.loads(line.rstrip(',\n'))
                    try:
                        en_label = dic["labels"]["en"]["value"]
                    except Exception as e:
                        en_label = 'null'
                    try:
                        if "P31" in dic["claims"]:
                            concepts = []
                            for r in dic["claims"]['P31']:
                                r_id = r["mainsnak"]["datavalue"]["value"]["numeric-id"]
                                concepts.append('Q' + str(r_id))
                            if len(concepts) != 0:
                                f2.write(dic["id"] + '\t' + en_label + '\t' + '\t'.join(concepts) +'\n')
                    except Exception as e:
                        f2.write(dic["id"] + '\t' + en_label +'\n')
                    length = length + 1
                #if len(line.strip().split('\t')) == 4:
                #    tri = line.strip().split('\t')
                #    if tri[1] in ['rdfs:domain','rdf:type','rdfs:range']:
                #        f2.write(str(tri[0]) + '\t' + str(tri[1]) + '\t' + str(tri[2]) + '\n')
                #        length = length + 1

    print(length)
    '''
