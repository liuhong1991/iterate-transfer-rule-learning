import time
import logging
from tqdm import tqdm
import tensorflow as tf
import numba as nb
#from utils import *
import json
import os
import pickle
from random import sample
from alignments import *

seed = 12345
#np.random.seed(seed)

#choose the GPU, "-1" represents using the CPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

logging.basicConfig(level=logging.INFO)
_log = logging.getLogger('TransferRL')

#get entity<->type
def getEntType(D):
    entType = {}
    tyEnt = {}
    with open(os.path.join('data', D, 'entity2type.txt'), encoding='utf-8') as f:
        for line in f:
            tri = line.strip().split()
            entType.setdefault(tri[0], []).extend(tri[1:])
            for ty in tri[1:]:
                tyEnt.setdefault(ty, []).append(tri[0])
    return entType, tyEnt

def getFacts(D):
    temp = []
    with open(os.path.join('data', D, 'train.txt'), encoding='utf-8') as f1:
        for line in f1:
            temp.append(line)
    with open(os.path.join('data', D, 'valid.txt'), encoding='utf-8') as f1:
        for line in f1:
            temp.append(line)
    with open(os.path.join('data', D, 'test.txt'), encoding='utf-8') as f1:
        for line in f1:
            temp.append(line)
    return temp

def load_triples(triples1, triples2, reverse=True):
    @nb.njit
    def reverse_triples(triples):
        reversed_triples = np.zeros_like(triples)
        for i in range(len(triples)):
            reversed_triples[i, 0] = triples[i, 2]
            reversed_triples[i, 2] = triples[i, 0]
            if reverse:
                reversed_triples[i, 1] = triples[i, 1] + rel_size
            else:
                reversed_triples[i, 1] = triples[i, 1]
        return reversed_triples

    triples = np.array([line.replace("\n", "").split("\t") for line in triples1 + triples2]).astype(np.int64)
    node_size = max([np.max(triples[:, 0]), np.max(triples[:, 2])]) + 1
    rel_size = np.max(triples[:, 1]) + 1

    all_triples = np.concatenate([triples, reverse_triples(triples)], axis=0)
    all_triples = np.unique(all_triples, axis=0)

    return all_triples, node_size, rel_size * 2 if reverse else rel_size

def generateNeededData(SD, TD):
    ssample_flag = 0
    tsample_flag = 0
    scoeffi = 2
    tcoeffi = 1
    _log.info("preparing data for source knowledge graph")
    sEntType, sTyEnt = getEntType(SD)
    _log.info("relation-type for source knowledge graph")
    sTemp = getFacts(SD)
    sRelType = {}
    already_s = set()
    already_t = set()
    sRelTypeTriple = {}
    sTempEn = set()
    sKG = {}
    if ssample_flag:
        for line in sTemp:
            tri = line.strip().split()
            if tri[2] in already_s:
                if tri[0] in sEntType.keys():
                    sRelType[tri[2]]['s'] = sRelType[tri[2]]['s'] & set(sEntType[tri[0]])
                    #for sty in sEntType[tri[0]]:
                    #    sRelTypeTriple.setdefault(tri[2], {}).setdefault(sty, []).append(line)
            else:
                if tri[0] in sEntType.keys():
                    sRelType.setdefault(tri[2], {}).setdefault('s', set(sEntType[tri[0]]))
                    already_s.add(tri[2])
                    #for sty in sEntType[tri[0]]:
                    #    sRelTypeTriple.setdefault(tri[2], {}).setdefault(sty, []).append(line)
            if tri[2] in already_t:
                if tri[1] in sEntType.keys():
                    sRelType[tri[2]]['t'] = sRelType[tri[2]]['t'] & set(sEntType[tri[1]])
                    #for sty in sEntType[tri[1]]:
                    #    sRelTypeTriple.setdefault(tri[2], {}).setdefault(sty, []).append(line)
            else:
                if tri[1] in sEntType.keys():
                    sRelType.setdefault(tri[2], {}).setdefault('t', set(sEntType[tri[1]]))
                    already_t.add(tri[2])
                    #for sty in sEntType[tri[1]]:
                    #    sRelTypeTriple.setdefault(tri[2], {}).setdefault(sty, []).append(line)
            if tri[0] in sEntType.keys() and tri[1] in sEntType.keys():
                #sKG.append(line)
                sKG.setdefault(tri[2], []).append(line)
                sTempEn.add(tri[0])
                sTempEn.add(tri[1])
    else:
        for line in sTemp:
            tri = line.strip().split()
            if tri[2] in already_s:
                if tri[0] in sEntType.keys():
                    sRelType[tri[2]]['s'] = sRelType[tri[2]]['s'] & set(sEntType[tri[0]])
            else:
                if tri[0] in sEntType.keys():
                    sRelType.setdefault(tri[2], {}).setdefault('s', set(sEntType[tri[0]]))
                    already_s.add(tri[2])
            if tri[2] in already_t:
                if tri[1] in sEntType.keys():
                    sRelType[tri[2]]['t'] = sRelType[tri[2]]['t'] & set(sEntType[tri[1]])
            else:
                if tri[1] in sEntType.keys():
                    sRelType.setdefault(tri[2], {}).setdefault('t', set(sEntType[tri[1]]))
                    already_t.add(tri[2])
            if tri[0] in sEntType.keys() and tri[1] in sEntType.keys():
                sTempEn.add(tri[0])
                sTempEn.add(tri[1])
    sTYPE = set()
    #BATCH_NUM = 0
    #relTypeDict = {}
    _log.info("source knowledge graph type for aligning")
    for re, stys in sRelType.items():
        if 's' in stys.keys():
            if 't' in stys.keys():
                sTYPE = sTYPE | stys['s'] | stys['t']
                #BATCH_NUM += len(stys['s']) + len(stys['t'])
                #relTypeDict.setdefault(re, []).extend(list(stys['s'] | stys['t']))
            else:
                sTYPE = sTYPE | stys['s']
                #BATCH_NUM += len(stys['s'])
                #relTypeDict.setdefault(re, []).extend(list(stys['s']))
        elif 't' in stys.keys():
            sTYPE = sTYPE | stys['t']
            #BATCH_NUM += len(stys['t'])
            #relTypeDict.setdefault(re, []).extend(list(stys['t']))
    #MAX_ENT = len(sTYPE) * coeffi
    sEntDic = {}
    _log.info("The entities related to type of source knowledge graph")
    already_e = set()
    for sty in sTYPE:
        tempEn = set(sTyEnt[sty]) & sTempEn
        if ssample_flag:
            te = tempEn - already_e
            if te:
                if len(te) < scoeffi:
                    already_e = already_e | te
                else:
                    already_e = already_e | set(sample(te, scoeffi))
        for sE in tempEn:
            sEntDic.setdefault(sE, {}).setdefault('type', []).append(sty)

    sTemp = []
    if ssample_flag:
        _log.info("start to sample from source knowledge graph")
        #BATCH_SIZE = int(50000 / BATCH_NUM)
        #MINIMUN_SIZE = int(50000 / len(sKG))
        for re, lines in sKG.items():
            for line in lines:
                tri = line.strip().split()
                if tri[0] in already_e and tri[1] in already_e:
                    sTemp.append(line)
        '''
        #the first method
        for re, lines in sKG.items():
            ttType = relTypeDict[re]
            ttemp = set()
            ttttr = []
            typeAll = 0
            if len(lines) < MINIMUN_SIZE:
                sTemp.extend(lines)
                continue
            for line in lines:
                if (len(ttttr) >= BATCH_SIZE * len(ttType)) and typeAll:
                    sTemp.extend(ttttr)
                    break
                if len(ttemp & set(ttType)) == len(ttType):
                    ttemp = set()
                    typeAll = 1
                tri = line.strip().split()
                curTy1 = set(sEntDic[tri[0]]['type'])
                curTy2 = set(sEntDic[tri[1]]['type'])
                ttemp = ttemp | curTy1 | curTy2
                ttttr.append(line)
        #the second method
        for re, stys in sRelType.items():
            if 's' in stys.keys():
                for sty in stys['s']:
                    sttt = set(sRelTypeTriple[re][sty]) & set(sKG) - sTemp
                    if len(sttt) < BATCH_SIZE:
                        sTemp = sTemp | sttt
                    else:
                        sTemp = sTemp | set(list(sttt)[:BATCH_SIZE])
            if 't' in stys.keys():
                for sty in stys['t']:
                    sttt = set(sRelTypeTriple[re][sty]) & set(sKG) - sTemp
                    if len(sttt) < BATCH_SIZE:
                        sTemp = sTemp | sttt
                    else:
                        sTemp = sTemp | set(list(sttt)[:BATCH_SIZE])
        '''
        with open(os.path.join('data', SD, 'sample.txt'), 'wb') as f:
            pickle.dump(sTemp, f)
        #del sRelTypeTriple
        del sKG
    else:
        _log.info("load source knowledge graph sample")
        with open(os.path.join('data', SD, 'sample.txt'), 'rb') as f:
            sTemp = pickle.load(f, encoding='iso-8859-1')

    _log.info("type->entities->facts for source knowledge graph")
    sTriples = []
    entEncode = {}
    entEncodeVersed = {}
    relEncode = {}
    for line in sTemp:
        tri = line.strip().split()
        if tri[0] in sEntDic.keys() and tri[1] in sEntDic.keys():
            sCurrF = len(entEncode)
            rCurrF = len(relEncode)
            if tri[2] not in relEncode.keys():
                relEncode.setdefault(tri[2], str(rCurrF))
            else:
                rCurrF = relEncode[tri[2]]
            if tri[0] in entEncode.keys():
                if tri[1] not in entEncode.keys():
                    sEntDic.setdefault(tri[1], {}).setdefault('id', str(sCurrF))
                    entEncode.setdefault(tri[1], str(sCurrF))
                    entEncodeVersed.setdefault(sCurrF, {}).setdefault(tri[1], 'S')
                    sTriples.append(entEncode[tri[0]] + '\t' + str(rCurrF) + '\t' + str(sCurrF))
                else:
                    sTriples.append(entEncode[tri[0]] + '\t' + str(rCurrF) + '\t' + entEncode[tri[1]])
            else:
                sEntDic.setdefault(tri[0], {}).setdefault('id', str(sCurrF))
                entEncode.setdefault(tri[0], str(sCurrF))
                entEncodeVersed.setdefault(sCurrF, {}).setdefault(tri[0], 'S')
                if tri[1] not in entEncode.keys():
                    ste = sCurrF + 1
                    sEntDic.setdefault(tri[1], {}).setdefault('id', str(ste))
                    entEncode.setdefault(tri[1], str(ste))
                    entEncodeVersed.setdefault(ste, {}).setdefault(tri[1], 'S')
                    sTriples.append(str(sCurrF) + '\t' + str(rCurrF) + '\t' + str(ste))
                else:
                    sTriples.append(str(sCurrF) + '\t' + str(rCurrF) + '\t' + entEncode[tri[1]])

    _log.info("preparing data for target knowledge graph")
    tEntType, tTyEnt = getEntType(TD)
    _log.info("relation-type for target knowledge graph")
    tRelType = {}
    already_s = set()
    already_t = set()
    tRelTriple = {}
    tTempEn = set()
    with open(os.path.join('data', TD, 'original.tsv'), encoding='utf-8') as f2:
        for line in f2:
            tri = line.strip().split()
            sub = tri[0].strip('<').strip('>')
            rel = tri[1].strip('<').strip('>')
            obj = tri[2].strip('<').strip('>')
            if rel in already_s:
                if sub in tEntType.keys():
                    tRelType[rel]['s'] = tRelType[rel]['s'] & set(tEntType[sub])
            else:
                if sub in tEntType.keys():
                    tRelType.setdefault(rel, {}).setdefault('s', set(tEntType[sub]))
                    already_s.add(rel)
            if rel in already_t:
                if obj in tEntType.keys():
                    tRelType[rel]['t'] = tRelType[rel]['t'] & set(tEntType[obj])
            else:
                if obj in tEntType.keys():
                    tRelType.setdefault(rel, {}).setdefault('t', set(tEntType[obj]))
                    already_t.add(rel)
            if sub in tEntType.keys() and obj in tEntType.keys():
                tRelTriple.setdefault(rel, []).append(sub + '\t' + rel + '\t' + obj)
                tTempEn.add(sub)
                tTempEn.add(obj)
    tTYPE = set()
    #BATCH_NUM = 0
    #relTypeDict = {}
    _log.info("target knowledge graph type for aligning")
    for re, ttys in tRelType.items():
        if 's' in ttys.keys():
            if 't' in ttys.keys():
                tTYPE = tTYPE | ttys['s'] | ttys['t']
                #BATCH_NUM += len(ttys['s']) + len(ttys['t'])
                #relTypeDict.setdefault(re, []).extend(list(ttys['s'] | ttys['t']))
            else:
                tTYPE = tTYPE | ttys['s']
                #BATCH_NUM += len(ttys['s'])
                #relTypeDict.setdefault(re, []).extend(list(ttys['s']))
        elif 't' in ttys.keys():
            tTYPE = tTYPE | ttys['t']
            #BATCH_NUM += len(ttys['t'])
            #relTypeDict.setdefault(re, []).extend(list(ttys['t']))

    tEntDic = {}
    already_e = set()
    #BATCH = int(MAX_ENT / len(tTYPE))
    _log.info("The entities related to type of target knowledge graph")
    for tty in tTYPE:
        tempEn = set(tTyEnt[tty]) & tTempEn
        if tsample_flag:
            te = tempEn - already_e
            if te:
                if len(te) < tcoeffi:
                    already_e = already_e | te
                else:
                    already_e = already_e | set(sample(te, tcoeffi))
        for tE in tempEn:
            tEntDic.setdefault(tE, {}).setdefault('type', []).append(tty)
    tReTyD = {}
    for re, trs in tRelType.items():
        if 's' in trs.keys():
            if 't' in trs.keys():
                tReTyD.setdefault(re, (trs['s'] | trs['t']) & tTYPE)
            else:
                tReTyD.setdefault(re, trs['s'] & tTYPE)
        elif 't' in trs.keys():
            tReTyD.setdefault(re, trs['t'] & tTYPE)

    tKG = []
    if tsample_flag:
        _log.info("start to sample from target knowledge graph")
        for re, lines in tRelTriple.items():
            for line in lines:
                tri = line.strip().split()
                if tri[0] in already_e or tri[2] in already_e:
                    tKG.append(line)
        '''
        BATCH_SIZE = int(50000 / BATCH_NUM)
        MINIMUN_SIZE = int(50000 / len(tRelTriple))
        for re, lines in tRelTriple.items():
            ttType = relTypeDict[re]
            ttemp = set()
            ttttr = []
            typeAll = 0
            if len(lines) < MINIMUN_SIZE:
                tKG.extend(lines)
                continue
            for line in lines:
                if (len(ttttr) >= BATCH_SIZE * len(ttType)) and typeAll:
                    tKG.extend(ttttr)
                    break
                if len(ttemp & set(ttType)) == len(ttType):
                    ttemp = set()
                    typeAll = 1
                tri = line.strip().split()
                curTy1 = set(tEntDic[tri[0]]['type'])
                curTy2 = set(tEntDic[tri[2]]['type'])
                ttemp = ttemp | curTy1 | curTy2
                ttttr.append(line)
        '''
        with open(os.path.join('data', TD, 'sample.txt'), 'wb') as f:
            pickle.dump(tKG, f)
        del tRelTriple
    else:
        _log.info("load target knowledge graph sample")
        with open(os.path.join('data', TD, 'sample.txt'), 'rb') as f:
            tKG = pickle.load(f, encoding='iso-8859-1')

    _log.info("type->entities->facts for target knowledge graph")
    tTriples = []
    for line in tKG:
        tri = line.strip().split()
        if tri[0] in tEntDic.keys() and tri[2] in tEntDic.keys():
            sCurrF = len(entEncode)
            rCurrF = len(relEncode)
            if tri[1] not in relEncode.keys():
                relEncode.setdefault(tri[1], str(rCurrF))
            else:
                rCurrF = relEncode[tri[1]]
            if tri[0] in entEncode.keys():
                if tri[2] not in entEncode.keys():
                    tEntDic.setdefault(tri[2], {}).setdefault('id', str(sCurrF))
                    entEncode.setdefault(tri[2], str(sCurrF))
                    entEncodeVersed.setdefault(sCurrF, {}).setdefault(tri[2], 'T')
                    tTriples.append(entEncode[tri[0]] + '\t' + str(rCurrF) + '\t' + str(sCurrF))
                else:
                    tTriples.append(entEncode[tri[0]] + '\t' + str(rCurrF) + '\t' + entEncode[tri[2]])
            else:
                tEntDic.setdefault(tri[0], {}).setdefault('id', str(sCurrF))
                entEncode.setdefault(tri[0], str(sCurrF))
                entEncodeVersed.setdefault(sCurrF, {}).setdefault(tri[0], 'T')
                if tri[2] not in entEncode.keys():
                    ste = sCurrF + 1
                    tEntDic.setdefault(tri[2], {}).setdefault('id', str(ste))
                    entEncode.setdefault(tri[2], str(ste))
                    entEncodeVersed.setdefault(ste, {}).setdefault(tri[2], 'T')
                    tTriples.append(str(sCurrF) + '\t' + str(rCurrF) + '\t' + str(ste))
                else:
                    tTriples.append(str(sCurrF) + '\t' + str(rCurrF) + '\t' + entEncode[tri[2]])
    ent_names = []
    sEnt = []
    _log.info("get the entity name")
    for i in range(len(entEncodeVersed)):
        currE = entEncodeVersed[i]
        for j, v in currE.items():
            if v == 'S':
                ent_names.append([i, j])
                sEnt.append(currE)
            if v == 'T':
                if ',' in j:
                    tname = j.strip('<').strip('>').replace('db:', '').replace(',', '_').replace(')', '').replace('(', '').split('_')
                else:
                    if '_' in j:
                        tname = j.strip('<').strip('>').replace('db:', '').replace(')', '').replace('(', '').split('_')
                    else:
                        tname = j.strip('<').strip('>').replace('db:', '').replace(')', '').replace('(', '')
                ent_names.append([i, tname])
    sEniTyD = {}
    tEniTyD = {}
    for re, dic in sEntDic.items():
        if 'id' in dic.keys():
            sEniTyD.setdefault(dic['id'], set(dic['type']) & sTYPE)
    for re, dic in tEntDic.items():
        if 'id' in dic.keys():
            tEniTyD.setdefault(dic['id'], set(dic['type']) & tTYPE)
    sReTyD = {}

    for re, trs in sRelType.items():
        if 's' in trs.keys():
            if 't' in trs.keys():
                sReTyD.setdefault(re, (trs['s'] | trs['t']) & sTYPE)
            else:
                sReTyD.setdefault(re, trs['s'] & sTYPE)
        elif 't' in trs.keys():
            sReTyD.setdefault(re, trs['t'] & sTYPE)

    tempResult = []
    tempResult.append(sEniTyD)
    tempResult.append(tEniTyD)
    tempResult.append(sReTyD)
    tempResult.append(tReTyD)
    with open(os.path.join('data', TD, 'tempResult.txt'), 'wb') as f:
        pickle.dump(tempResult, f)
    return len(sEnt), ent_names, sTriples, tTriples, sEniTyD, tEniTyD, sReTyD, tReTyD

def run(SDataType, TDataType):
    start = time.time()
    _log.info("start to align the type")
    _log.info("generate the needed data")
    sESize, ent_names, sTriples, tTriples, sEniTyD, tEniTyD, sRelType, tRelType = generateNeededData(SDataType, TDataType)
    all_triples, node_size, rel_size = load_triples(sTriples, tTriples, True)

    sRD = {}
    with open(os.path.join('data', SDataType, 'relation2id.txt'), encoding='utf-8') as f1:
        for line in f1:
            relation = line.strip().split()
            sRD.setdefault(relation[0], int(relation[1]))

    styD = {}
    for i, tys in sEniTyD.items():
        for ty in tys:
            styD.setdefault(ty, []).append(i)
    styL = list(styD.keys())

    sReTyId = {}
    for p, tys in sRelType.items():
        for ty in tys:
            sReTyId.setdefault(sRD[p], []).append(ty)

    ttyD = {}
    for i, tys in tEniTyD.items():
        for ty in tys:
            ttyD.setdefault(ty, []).append(i)
    ttyL = list(ttyD.keys())

    tRD = {}
    with open(os.path.join('data', TDataType, 'predindex.txt'), encoding='utf-8') as f1:
        for line in f1:
            relation = line.strip().split(',')
            tRD.setdefault(relation[1][3:-3], int(relation[0][1:]))

    tReTyId = {}
    for p, tys in tRelType.items():
        for ty in tys:
            tReTyId.setdefault(ty, []).append(tRD[p.strip('<').strip('>')])

    _log.info("generate the bigram dictionary")
    d = {}
    count = 0
    for _, name in ent_names:
        for word in name:
            word = word.lower()
            for idx in range(len(word) - 1):
                if word[idx:idx + 2] not in d:
                    d[word[idx:idx + 2]] = count
                    count += 1
    # generate the word-level features and char-level features
    ent_vec = np.zeros((node_size, 300))
    char_vec = np.zeros((node_size, len(d)))
    # load the pre-trained word embeddings
    # please download the zip file from "http://nlp.stanford.edu/data/glove.6B.zip" and choose "glove.6B.300d.txt" as the word vectors.
    word_vecs = {}
    with open(os.path.join('data', 'glove.6B.300d.txt'), encoding='UTF-8') as f:
        for line in tqdm(f.readlines()):
            line = line.split()
            word_vecs[line[0]] = np.array([float(x) for x in line[1:]])
    for i, name in ent_names:
        k = 0
        for word in name:
            word = word.lower()
            if word in word_vecs:
                ent_vec[i] += word_vecs[word]
                k += 1
            for idx in range(len(word) - 1):
                char_vec[i, d[word[idx:idx + 2]]] += 1
        if k:
            ent_vec[i] /= k
        else:
            ent_vec[i] = np.random.random(300) - 0.5

        if np.sum(char_vec[i]) == 0:
            char_vec[i] = np.random.random(len(d)) - 0.5
        ent_vec[i] = ent_vec[i] / np.linalg.norm(ent_vec[i])
        char_vec[i] = char_vec[i] / np.linalg.norm(char_vec[i])

        # build the relational adjacency matrix
        dr = {}
        for x, r, y in all_triples:
            if r not in dr:
                dr[r] = 0
            dr[r] += 1
        sparse_rel_matrix = []
        for i in range(node_size):
            sparse_rel_matrix.append([i, i, np.log(len(all_triples) / node_size)]);
        for h, r, t in all_triples:
            sparse_rel_matrix.append([h, t, np.log(len(all_triples) / dr[r])])
        sparse_rel_matrix = np.array(sorted(sparse_rel_matrix, key=lambda x: x[0]))
        sparse_rel_matrix = tf.SparseTensor(indices=sparse_rel_matrix[:, :2], values=sparse_rel_matrix[:, 2],
                                            dense_shape=(node_size, node_size))

        # feature selection
        mode = "hybrid-level"
        if mode == "word-level":
            feature = ent_vec
        if mode == "char-level":
            feature = char_vec
        if mode == "hybrid-level":
            feature = np.concatenate([ent_vec, char_vec], -1)
        feature = tf.nn.l2_normalize(feature, axis=-1)

        # choose the graph depth L and feature propagation
        depth = 2

        #def cal_sims(test_pair, feature):
        #    feature_a = tf.gather(indices=test_pair[:, 0], params=feature)
        #    feature_b = tf.gather(indices=test_pair[:, 1], params=feature)
        #    return tf.matmul(feature_a, tf.transpose(feature_b, [1, 0]))

        #sims = cal_sims(test_pair, feature)
        for i in range(depth):
            feature = tf.sparse.sparse_dense_matmul(sparse_rel_matrix, feature)
            feature = tf.nn.l2_normalize(feature, axis=-1)
            #sims += cal_sims(test_pair, feature)
        #sims /= depth + 1

        #feature = np.array(feature)
        #sTyEmb = []
        #for st in styL:
        #    np.average(feature[styD[st],:], axis=0)

        # solving by Hungarian algorithm, only for the CPU
        #result = optimize.linear_sum_assignment(sims, maximize=True)
        #test(result, "hungarian")

        # solving by Sinkhorn operation
        #sims = tf.exp(sims * 50)
        #for k in range(10):
        #    sims = sims / tf.reduce_sum(sims, axis=1, keepdims=True)
        #    sims = sims / tf.reduce_sum(sims, axis=0, keepdims=True)
        #test(sims, TDataType, "sinkhorn")

        alignment_matrix = get_embedding_similarities(np.array(feature)[:sESize], np.array(feature)[sESize:], num_top=None)
        resultList = score_alignment_matrix(alignment_matrix, topk=1, true_alignments=None)
        with open(os.path.join('data', TDataType, 'results.txt'), 'wb') as f:
            pickle.dump(resultList, f)

        scoreMatrix = np.zeros((len(styL), len(ttyL)))
        temp = len(sEniTyD)
        for sent in range(len(resultList)):
            for i in sEniTyD[str(sent)]:
                for tent in range(0, 1):
                    for j in tEniTyD[str(temp + resultList[sent, -tent])]:
                        scoreMatrix[styL.index(i), ttyL.index(j)] += 1

        toAligned = {}
        for i in range(len(scoreMatrix)):
            for j in range(len(scoreMatrix[0])):
                toAligned.setdefault(styL[i], {}).setdefault(ttyL[j], scoreMatrix[i, j])

        aligned = {}
        tempT = set()
        for st, tts in toAligned.items():
            temp = sorted(tts.items(), key=lambda x: x[1], reverse=True)
            for sr in temp:
                if sr[0] not in tempT:
                    aligned.setdefault(st, sr[0])
                    tempT.add(sr[0])
                    break
            if len(tempT) == len(ttyL):
                tempT = set()

        with open(os.path.join('task', TDataType, 'typeAlign.txt'), 'wb') as f:
            pickle.dump(aligned, f)

    _log.info("\nExecution time for processing = {0:.6f} min".format((time.time() - start) / 60))


if __name__ == '__main__':
    dataType = ['FB15K', 'YAGO2S', 'WIKIDATA', 'DBPEDIA']
    SDATA = 0
    TDATA = 2
    SDataType = dataType[SDATA]
    TDataType = dataType[TDATA]
    run(SDataType, TDataType)
