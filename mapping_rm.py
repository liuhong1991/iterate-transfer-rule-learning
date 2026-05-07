import numpy as np
import time
import logging
import os
from sklearn import preprocessing
import math
import pickle
import random
from copy import deepcopy
from alignments import *
from graph_classifier import GraphClassifier
from embedding import collate_dgl, move_batch_to_device_dgl, send_graph_to_device
import torch

dataType = ['Wikidata', 'FB15K', 'Nell10', 'Nell50', 'FB15K10', 'FB15K50', 'FB15K23750', 'WN18RR100', 'DBPEDIA',
            'YAGO2S', 'WN18', 'aircraft']
dataPNum = [430, 1345, 92, 407, 472, 815, 7, 2, 650, 37, 18, 75]
dataRF = ['d15', 'd19', 'd21', 'd22', 'd23', 'd24', 'd25', 'd26', 'd14', 'd12', 'd25', 'd30']
statistic = [[3085248, 430], [14951, 1345], [144, 92], [1098, 407], [974, 472], [3262, 815], [190, 7], [737, 2],
             [3102999, 650], [2260672, 37], [40943, 18], [202476, 75]]

logging.basicConfig(level=logging.INFO)
_log = logging.getLogger('TransferRL')

ALPHA = 0.5
BELTA = 0.5


def getPContent(dataType, pNum):
    predicates = {}
    pSubContent = {}
    for p in range(pNum):
        if os.path.exists(os.path.join('data', dataType, str(p) + '-relation2id.txt')):
            with open(os.path.join('data', dataType, str(p) + '-relation2id.txt'), 'r', encoding='utf-8') as f:
                predicatesD = np.array([l.strip('\n').split()[1] for l in f.readlines()], dtype='int32')
                for i in list(predicatesD):
                    pSubContent.setdefault(i, []).append([p, list(predicatesD).index(i)])
        predicates.setdefault(p, list(predicatesD))
    return predicates, pSubContent


def getP(dataType, pNum):
    predicates = {}
    for p in range(pNum):
        if os.path.exists(os.path.join('data', dataType, str(p) + '-relation2id.txt')):
            with open(os.path.join('data', dataType, str(p) + '-relation2id.txt'), 'r', encoding='utf-8') as f:
                predicatesD = np.array([l.strip('\n').split()[1] for l in f.readlines()], dtype='int32')
                predicates.setdefault(p, list(predicatesD))
    return predicates


def localGetP(dataTypeT, KG_idx, pi):
    predicates = []
    if os.path.exists(os.path.join('local', dataTypeT, 'Frules_Ared_%s_%s' % (KG_idx, str(pi)))):
        with open(os.path.join('local', dataTypeT, 'Frules_Ared_%s_%s' % (KG_idx, str(pi))), 'rb') as fp:
            sourceRules = pickle.load(fp, encoding='iso-8859-1')
            predicates.append(pi)
            for sr in sourceRules:
                for j in range(sr[3]):
                    T = sr[4:][j]
                    for i in range(1, T.shape[1]):
                        predicates.append(int(T[1, i]))
    return predicates


def getSP(dataTypeT, KG_idx, pNum):
    predicates = {}
    for pi in range(pNum):
        if os.path.exists(os.path.join('rules', 'rlvlr', dataTypeT, 'Frules_Ared_%s_%s' % (KG_idx, str(pi)))):
            with open(os.path.join('rules', 'rlvlr', dataTypeT, 'Frules_Ared_%s_%s' % (KG_idx, str(pi))), 'rb') as fp:
                sourceRules = pickle.load(fp, encoding='iso-8859-1')
                for sr in sourceRules:
                    for j in range(sr[3]):
                        T = sr[4:][j]
                        for i in range(1, T.shape[1]):
                            predicates.setdefault(pi, set()).add(int(T[1, i]))
    return predicates


def getMapping(scoreList, sourcePNum, targetPNum):
    tmpList = set()
    mappingResult = {}
    if targetPNum <= sourcePNum:
        for te in range(math.ceil(sourcePNum / targetPNum)):
            for p, list in scoreList.items():
                for k in np.array(list)[np.array(list)[:, 1].argsort()]:
                    if k[0] not in tmpList:
                        tmpList.add(k[0])
                        mappingResult.setdefault(str(int(p)), []).append(str(int(k[0])))
                        break
    else:
        cou = 0
        for p, list in scoreList.items():
            if cou == sourcePNum:
                tmpList = set()
                cou = 0
            for k in np.array(list)[np.array(list)[:, 1].argsort()]:
                if k[0] not in tmpList:
                    tmpList.add(k[0])
                    cou = cou + 1
                    mappingResult.setdefault(str(int(p)), []).append(str(int(k[0])))
                    break
    return mappingResult


def getGMapping(rankList, sPList, tPList):
    mappingResult = {}
    for p, list in rankList.items():
        if p in sPList:
            for k in list:
                if int(k[0]) in tPList:
                    mappingResult.setdefault(str(int(k[0])), []).append(str(int(p)))
                    break
    return mappingResult


def getLocalMappingG(rankList, sps, tPredicates, mapT):
    mappingResultAll = []
    for pt, psList in mapT.items():
        for ps in psList:
            mappingResultAll.append(getGMapping(rankList, sps.get(ps), tPredicates.get(pt)))
    return mappingResultAll


def map_headP_greedy(scoreList):
    mapT = {}
    rankList = {}
    for p, list in scoreList.items():
        tmpL = sorted(list, key=lambda x: (float(x[-1])))
        mapT.setdefault(tmpL[0][0], []).append(p)
        rankList.setdefault(p, tmpL)
    return mapT, rankList


def getGMapping1(rankList, sPList, tPList):
    tmpList = set()
    mappingResult = {}
    if len(tPList) <= len(sPList):
        max_size = math.ceil(len(sPList) / len(tPList))
        for p, list in rankList.items():
            if p in sPList:
                for k in list:
                    if k[0] in tPList:
                        if k[0] in mappingResult.keys() and len(mappingResult.get(k[0])) >= max_size:
                            pass
                        else:
                            mappingResult.setdefault(k[0], []).append(p)
                            break
    else:
        for te in range(math.ceil(len(tPList) / len(sPList))):
            for p, list in rankList.items():
                if p in sPList:
                    for k in list:
                        if k[0] in tPList:
                            if k[0] not in tmpList:
                                tmpList.add(k[0])
                                mappingResult.setdefault(k[0], []).append(p)
                                break
    return mappingResult


def getLocalMappingG1(rankList, sps, tPredicates, mapT):
    mappingResultAll = {}
    flag = 0
    for pt, psList in mapT.items():
        for ps in psList:
            if len(sps.get(ps)) >= len(tPredicates.get(pt)):
                flag = 0
            else:
                flag = 1
            mappingResultAll.setdefault(flag, []).append(getGMapping1(rankList, sps.get(ps), tPredicates.get(pt)))
    return mappingResultAll


def map_headP_greedy1(scoreList, sourcePNum, targetPNum):
    mapT = {}
    rankList = {}
    tmpList = set()
    cou = 0
    if targetPNum <= sourcePNum:
        max_size = math.floor(sourcePNum / targetPNum)
        for p, list in scoreList.items():
            tmpL = sorted(list, key=lambda x: (float(x[-1])))
            rankList.setdefault(p, tmpL)
            for k in tmpL:
                if k[0] in mapT.keys() and len(mapT.get(k[0])) >= max_size:
                    pass
                else:
                    mapT.setdefault(k[0], []).append(p)
                    break
    else:
        for p, list in scoreList.items():
            tmpL = sorted(list, key=lambda x: (float(x[-1])))
            rankList.setdefault(p, tmpL)
            for te in range(math.ceil(targetPNum / sourcePNum)):
                for k in tmpL:
                    if k[0] not in tmpList:
                        tmpList.add(k[0])
                        mapT.setdefault(k[0], []).append(p)
                        break
    return mapT, rankList


def getOMapping(rankList, sPList, tPList):
    tmpList = set()
    mappingResult = {}
    cou = 0
    for p, list in rankList.items():
        if cou == len(tPList):
            break
        else:
            if p in sPList:
                for k in list:
                    if k[0] in tPList:
                        if k[0] in tmpList:
                            pass
                        else:
                            tmpList.add(k[0])
                            mappingResult.setdefault(p, k[0])
                            cou += 1
                            break
    return mappingResult


def getLocalMappingO(rankList, sps, tPredicates, mapT):
    mappingResultAll = {}
    flag = 0
    for pt, psList in mapT.items():
        for ps in psList:
            mappingResultAll.setdefault(ps, []).append(getOMapping(rankList, sps.get(ps), tPredicates.get(pt)))
    return mappingResultAll


def getMMapping(rankList, sPList, tPList):
    tmpList = set()
    mappingResult = {}
    cou = 0
    if len(tPList) <= len(sPList):
        for p, list in rankList.items():
            if cou == targetPNum:
                tmpList = set()
                cou = 0
            if p in sPList:
                for k in list:
                    if k[0] in tPList:
                        if k[0] in tmpList:
                            pass
                        else:
                            tmpList.add(k[0])
                            mappingResult.setdefault(k[0], []).append(p)
                            cou += 1
                            break
    else:
        for te in range(math.ceil(len(tPList) / len(sPList))):
            for p, list in rankList.items():
                if p in sPList:
                    for k in list:
                        if k[0] in tPList:
                            if k[0] not in tmpList:
                                tmpList.add(k[0])
                                mappingResult.setdefault(k[0], []).append(p)
                                break
    return mappingResult


def getLocalMappingM(rankList, sps, tPredicates, mapT):
    mappingResultAll = {}
    flag = 0
    for pt, psList in mapT.items():
        for ps in psList:
            if len(sps.get(ps)) >= len(tPredicates.get(pt)):
                flag = 0
            else:
                flag = 1
            mappingResultAll.setdefault(flag, []).append(getMMapping(rankList, sps.get(ps), tPredicates.get(pt)))
    return mappingResultAll


def map_headP_mean(scoreList, sourcePNum, targetPNum):
    mapT = {}
    rankList = {}
    tmpList = set()
    cou = 0
    if targetPNum <= sourcePNum:
        for p, list in scoreList.items():
            tmpL = sorted(list, key=lambda x: (float(x[-1])))
            rankList.setdefault(p, tmpL)
            if cou == targetPNum:
                tmpList = set()
                cou = 0
            for k in tmpL:
                if k[0] in tmpList:
                    pass
                else:
                    tmpList.add(k[0])
                    mapT.setdefault(k[0], []).append(p)
                    cou += 1
                    break
    else:
        for p, list in scoreList.items():
            tmpL = sorted(list, key=lambda x: (float(x[-1])))
            rankList.setdefault(p, tmpL)
            for te in range(math.ceil(targetPNum / sourcePNum)):
                for k in tmpL:
                    if k[0] not in tmpList:
                        tmpList.add(k[0])
                        mapT.setdefault(k[0], []).append(p)
                        break
    return mapT, rankList


if __name__ == '__main__':
    start = time.time()
    _log.info("Start to mapping......")
    SDATA = 1
    TDATA = 11
    sourceDataType = dataType[SDATA]
    targetDataType = dataType[TDATA]
    sourcePNum = dataPNum[SDATA]
    targetPNum = dataPNum[TDATA]
    sPredicates = getP(sourceDataType, sourcePNum)
    tPredicates = getP(targetDataType, targetPNum)
    KG_idx = dataRF[SDATA]
    file_path = os.path.join('task', 'expri_save_models', 'default')
    ptM = []
    psM = []
    ptD = []
    psD = []
    ptsD = []
    pssD = []
    for pt in range(10):
        if os.path.exists(os.path.join(file_path, targetDataType + str(pt) + '_best_graph_classifier.pth')):
            model = torch.load(os.path.join(file_path, targetDataType + str(pt) + '_best_graph_classifier.pth'), map_location='cpu')
        elif os.path.exists(os.path.join(file_path, targetDataType + str(pt) + '_chk.pth')):
            model = torch.load(os.path.join(file_path, targetDataType + str(pt) + '_chk.pth'), map_location='cpu')
        else:
            continue
        ptM.append(model.rel_emb.weight.data.numpy()[tPredicates[pt].index(pt)])
        ptD.append(pt)
        ptsD.append(model.rel_emb.weight.data.numpy())
    for ps in range(sourcePNum):
        if os.path.exists(os.path.join(file_path, sourceDataType + str(ps) + '_best_graph_classifier.pth')):
            model = torch.load(os.path.join(file_path, sourceDataType + str(ps) + '_best_graph_classifier.pth'), map_location='cpu')
        elif os.path.exists(os.path.join(file_path, sourceDataType + str(ps) + '_chk.pth')):
            model = torch.load(os.path.join(file_path, sourceDataType + str(ps) + '_chk.pth'), map_location='cpu')
        else:
            continue
        psM.append(model.rel_emb.weight.data.numpy()[sPredicates[ps].index(ps)])
        psD.append(ps)
        pssD.append(model.rel_emb.weight.data.numpy())

    alignment_matrix_P = get_embedding_similarities(np.array(ptM), np.array(psM), num_top=None)
    sorted_indices_P = np.argsort(alignment_matrix_P)

    mappingResult = {}

    for node_index in range(10):
        node_sorted_indices = sorted_indices_P[node_index]
        for psi in list(node_sorted_indices[-2:]):
            alignment_matrix = get_embedding_similarities(ptsD[node_index], pssD[psi], num_top=None)
            sorted_indices = np.argsort(alignment_matrix)
            aligned_node = set()
            for p in range(alignment_matrix.shape[0]):
                if len(aligned_node) == alignment_matrix.shape[1]:
                    break
                for k in range(1, alignment_matrix.shape[1] + 1):
                    if sorted_indices[p][-k] not in aligned_node:
                        aligned_node.add(sorted_indices[p][-k])
                        mappingResult.setdefault(str(ptD[node_index]) + '_' + str(psD[psi]), {}).setdefault(
                            tPredicates[ptD[node_index]][p], []).append(sPredicates[psD[psi]][sorted_indices[p][-k]])
                        break

    with open(os.path.join('task', targetDataType, 'mappingResult.txt'), 'wb') as f:
        pickle.dump(mappingResult, f)

    _log.info("\nExecution time for processing = {0:.6f} min".format((time.time() - start) / 60))
