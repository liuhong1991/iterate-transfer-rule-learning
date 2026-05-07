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


def localGetPT(dataTypeT, KG_idx, pNum):
    predicates = []
    for i in range(pNum):
        if os.path.exists(os.path.join('local', dataTypeT, 'Frules_Ared_%s_%s' % (KG_idx, str(i)))):
            rNum = 0
            with open(os.path.join('local', dataTypeT, 'Frules_Ared_%s_%s' % (KG_idx, str(i))), 'rb') as fp:
                sourceRules = pickle.load(fp, encoding='iso-8859-1')
                for sr in sourceRules:
                    if float(sr[1]) >= 0.1 and float(sr[2]) >= 0.01:
                        rNum += 1
            if rNum > 0:
                predicates.append(i)
    return predicates


def close(before, after):
    return np.linalg.norm(before - after)


def computeSubGraph(DataType, subList):
    if subList == None:
        return np.zeros(73)
    else:
        pContent = []
        for content in subList:
            if os.path.exists(os.path.join('data', DataType, str(content[0]) + '-relation2id.txt')):
                pGDV = preprocessing.scale(getGDV(DataType, content[0]))
                pContent.append(pGDV[content[1]])
        return np.mean(np.array(pContent), axis=0)


def getGDV(dataType, p):
    with open(os.path.join('orca', dataType + '-out', str(p) + '-gdv.txt'), 'r', encoding='utf-8') as f:
        records = np.array([line.strip('\n').split() for line in f.readlines()], dtype='int32')
        if not len(records):
            with open(os.path.join('data', dataType, str(p) + '-relation2id.txt'), 'r', encoding='utf-8') as f1:
                n = len([line.strip('\n').split() for line in f1.readlines()])
                return np.zeros((n, 73))
        else:
            return records


def getA(p, dataType):
    with open(os.path.join('data', dataType, str(p) + '-A'), 'rb') as fp:
        return pickle.load(fp, encoding='iso-8859-1')


def padding(a, b):
    result = np.zeros(b.shape)
    result[:a.shape[0], :a.shape[1]] = a
    return result


def getSimilarityScore(ps, pt, sPList, tPList, sSubList, tSubList, sourceDataType, targetDataType):
    min_max_scaler = preprocessing.MinMaxScaler()
    psGDV = min_max_scaler.fit_transform(getGDV(sourceDataType, ps))
    ptGDV = min_max_scaler.fit_transform(getGDV(targetDataType, pt))
    part1 = close(psGDV[sPList.index(ps)], ptGDV[tPList.index(pt)])
    AS = min_max_scaler.fit_transform(getA(ps, sourceDataType))
    AT = min_max_scaler.fit_transform(getA(pt, targetDataType))
    # if AS.shape[0] != 50:
    # f    print(0)
    part2_1 = np.dot(AS, psGDV)
    part2_2 = np.dot(AT, ptGDV)
    if part2_1.shape[0] > part2_2.shape[0]:
        part2 = close(part2_1, padding(part2_2, part2_1))
    else:
        part2 = close(padding(part2_1, part2_2), part2_2)
    part3_1 = computeSubGraph(sourceDataType, sSubList)
    part3_2 = computeSubGraph(targetDataType, tSubList)
    part3 = close(part3_1, part3_2)
    return ALPHA * (part1 + part2) + BELTA * part3


def computeN(A, GDV, ind):
    neibour = list(np.flatnonzero(A.sum(axis=0)[ind]))
    neibour.extend(list(np.flatnonzero(A.sum(axis=0)[:, ind])))
    neibour = set(neibour)
    result = np.zeros((1, GDV.shape[1]))
    if len(neibour) != 0:
        for j in neibour:
            neibourV = np.zeros((1, GDV.shape[1]))
            for k in range(6):
                neibourV = neibourV + np.dot(A[k, :, j].reshape((A.shape[1], 1)),
                                             GDV[j].reshape((1, GDV.shape[1]))).sum(axis=0)
            try:
                result = result + (1 / (A[:, :, j].sum() + 1)) * neibourV
            except:
                result = result + np.zeros((1, GDV.shape[1]))
        result = (1 / len(neibour)) * result

    return result[0]


def computeNew(A, GDV, ind):
    neibourV = np.zeros((1, GDV.shape[1]))
    for k in range(6):
        beta_s = A[k, ind, :].sum()
        neibour = list(np.flatnonzero(A[k, ind, :]))
        if len(neibour) != 0:
            for j in neibour:
                try:
                    neibourV = neibourV + np.dot(A[k, ind, j] / beta_s, GDV[j])
                except Exception as e:
                    print(1)
    return neibourV[0]


def relu(x):
    return np.maximum(0, x)


def getSimilarityMatrix(p, pList, dataTypeM):
    min_max_scaler = preprocessing.MinMaxScaler()
    pGDV = min_max_scaler.fit_transform(getGDV(dataTypeM, p))
    A = getA(p, dataTypeM)
    newP = relu(np.concatenate((pGDV[pList.index(p)], computeNew(A, pGDV, pList.index(p)))))
    return list(newP)


def getSimilarityScore(ps, pt, sPList, tPList, sourceDataType, targetDataType):
    min_max_scaler = preprocessing.MinMaxScaler()
    psGDV = min_max_scaler.fit_transform(getGDV(sourceDataType, ps))
    ptGDV = min_max_scaler.fit_transform(getGDV(targetDataType, pt))
    AS = getA(ps, sourceDataType)
    AT = getA(pt, targetDataType)
    newPS = np.concatenate((psGDV[sPList.index(ps)], computeN(AS, psGDV, sPList.index(ps))))
    newPT = np.concatenate((ptGDV[tPList.index(pt)], computeN(AT, ptGDV, tPList.index(pt))))
    return close(newPS, newPT)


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


def getInnerMapping(scoreList, sourcePNum, targetPNum):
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
        rod = 0
        for p, list in scoreList.items():
            if cou == sourcePNum:
                tmpList = set()
                cou = 0
                rod += 1
            if rod == 3:
                break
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
    TDATA = 8
    sourceDataType = dataType[SDATA]
    targetDataType = dataType[TDATA]
    sourcePNum = dataPNum[SDATA]
    targetPNum = dataPNum[TDATA]
    sPredicates = getP(sourceDataType, sourcePNum)
    tPredicates = getP(targetDataType, targetPNum)
    KG_idx = dataRF[SDATA]
    scoreList = {}
    mappingResultAll = []
    mapping5 = {}
    innerF = 0
    if innerF == 1:
        DATA = 0
        DataType = dataType[DATA]
        KG_idx = dataRF[DATA]
        sPNum = dataPNum[DATA]
        sourcePT = [1, 56, 65]
        # sourcePT = localGetPT(DataType, KG_idx, sPNum)
        sourceP = []
        targetP = []
        tPTNum = dataPNum[DATA]
        # for spt in sourcePT:
        #    sourceP.extend(localGetP(DataType, KG_idx, spt))
        for i in range(sPNum):
            if os.path.exists(os.path.join('local', DataType, 'Frules_Ared_%s_%s' % (KG_idx, str(i)))):
                sourceP.append(i)
        sourceP = list(set(sourceP))
        sourceP.sort()
        predicatesA = getP(DataType, tPTNum)

        ptM = []
        psM = []
        for p in range(tPTNum):
            if os.path.exists(os.path.join('data', DataType, str(p) + '-relation2id.txt')):
                if p in sourceP:
                    psM.append(getSimilarityMatrix(p, predicatesA.get(p), DataType))
                else:
                    ptM.append(getSimilarityMatrix(p, predicatesA.get(p), DataType))
                    targetP.append(p)
        if len(sourceP) >= len(targetP):
            alignment_matrix = get_embedding_similarities(np.array(psM), np.array(ptM), num_top=None)
            resultList = score_alignment_matrix(alignment_matrix, topk=1, true_alignments=None)
            reD = {}
            tmpD = set()
            for resd in range(len(resultList)):
                if len(tmpD) == len(ptM):
                    tmpD = set()
                for tj in range(1, len(resultList[resd]) + 1):
                    if resultList[resd, -tj] not in tmpD:
                        reD.setdefault(targetP[resultList[resd, -tj]], []).append(sourceP[resd])
                        tmpD.add(resultList[resd, -tj])
                        break
        else:
            alignment_matrix = get_embedding_similarities(np.array(ptM), np.array(psM), num_top=None)
            resultList = score_alignment_matrix(alignment_matrix, topk=1, true_alignments=None)
            reD = {}
            tmpD = set()
            rod = 0
            for resd in range(len(resultList)):
                if len(tmpD) == len(psM):
                    tmpD = set()
                    rod += 1
                if rod == 3:
                    break
                for tj in range(1, len(resultList[resd]) + 1):
                    if resultList[resd, -tj] not in tmpD:
                        reD.setdefault(targetP[resd], []).append(sourceP[resultList[resd, -tj]])
                        tmpD.add(resultList[resd, -tj])
                        break
        '''
        tPNum = 0
        for pt in range(tPTNum):
            if pt not in sourceP and os.path.exists(os.path.join('data', DataType, str(pt) + '-relation2id.txt')):
                tPNum += 1
                for ps in sourceP:
                    if os.path.exists(os.path.join('data', DataType, str(ps) + '-relation2id.txt')):
                        # score = getSimilarityScore(ps, pt, sPredicates.get(ps), tPredicates.get(pt), sPSubContent.get(ps), tPSubContent.get(pt), sourceDataType, targetDataType)
                        score = getSimilarityScore(ps, pt, predicatesA.get(ps), predicatesA.get(pt), DataType,
                                                   DataType)
                        scoreList.setdefault(pt, []).append([ps, score])
        mappingResult = getInnerMapping(scoreList, len(sourceP), tPNum)
        '''
        with open(os.path.join('local', DataType, 'mappingResult.txt'), 'wb') as f:
            pickle.dump(reD, f)
    else:
        ptM = []
        psM = []
        psD = []
        for pt in range(targetPNum):
            if os.path.exists(os.path.join('data', targetDataType, str(pt) + '-relation2id.txt')):
                ptM.append(getSimilarityMatrix(pt, tPredicates.get(pt), targetDataType))
        for ps in range(sourcePNum):
            if os.path.exists(os.path.join('data', sourceDataType, str(ps) + '-relation2id.txt')):
                psM.append(getSimilarityMatrix(ps, sPredicates.get(ps), sourceDataType))
                psD.append(ps)
                # score = getSimilarityScore(ps, pt, sPredicates.get(ps), tPredicates.get(pt), sPSubContent.get(ps), tPSubContent.get(pt), sourceDataType, targetDataType)
                # score = getSimilarityScore(ps, pt, sPredicates.get(ps), tPredicates.get(pt), sourceDataType, targetDataType)
                # scoreList.setdefault(ps, []).append([pt, score])
                # scoreList.setdefault(pt, []).append([ps, score])
        # sps = getSP(sourceDataType, KG_idx, sourcePNum)
        # greedy search
        # mapT, rankList = map_headP_greedy(scoreList)
        # mappingResultAll = getLocalMappingG(rankList, sPredicates, tPredicates, mapT)
        # mean mapping
        # mapT, rankList = map_headP_mean(scoreList, sourcePNum, targetPNum)
        # mappingResultAll = getLocalMappingO(rankList, sPredicates, tPredicates, mapT)
        # with open(os.path.join('task', targetDataType, 'mappingResultAll.txt'), 'wb') as f:
        #    pickle.dump(mappingResultAll, f)
        # global mapping
        # mappingResult = getMapping(scoreList, sourcePNum, targetPNum)
        # with open(os.path.join('task', targetDataType, 'mappingResult.txt'), 'wb') as f:
        #    pickle.dump(mappingResult, f)
        alignment_matrix = get_embedding_similarities(np.array(psM), np.array(ptM), num_top=None)
        resultList = score_alignment_matrix(alignment_matrix, topk=1, true_alignments=None)

        '''
        tur = math.ceil(len(psM) / len(ptM))
        recordD = {}
        tmpD = set()
        for resd in range(len(resultList)):
            for tj in range(1, len(resultList[resd])):
                if resultList[resd,-tj] in recordD.keys():
                    if len(recordD.get(resultList[resd,-tj])) >= tur:
                        tmpD.add(resultList[resd,-tj])
                        continue
                recordD.setdefault(resultList[resd,-tj], []).append(1)
                reD.append(resultList[resd,-tj])
                break
        '''
        with open(os.path.join('data', targetDataType, 'tempResult.txt'), 'rb') as f:
            tempResult = pickle.load(f, encoding='iso-8859-1')
        sEniTyD = tempResult[0]
        tEniTyD = tempResult[1]
        sReTyD = tempResult[2]
        tReTyD = tempResult[3]

        tRD = {}
        with open(os.path.join('data', targetDataType, 'predindex.txt'), encoding='utf-8') as f1:
            for line in f1:
                relation = line.strip().split(',')
                tRD.setdefault(relation[1][3:-3], int(relation[0][1:]))

        tReTyId = {}
        for p, tys in tReTyD.items():
            for ty in tys:
                tReTyId.setdefault(ty, []).append(tRD[p.strip('<').strip('>')])

        sRD = {}
        with open(os.path.join('data', sourceDataType, 'relation2id.txt'), encoding='utf-8') as f1:
            for line in f1:
                relation = line.strip().split()
                sRD.setdefault(relation[0], int(relation[1]))
        sReTyId = {}
        for p, tys in sReTyD.items():
            for ty in tys:
                sReTyId.setdefault(sRD[p], []).append(ty)

        with open(os.path.join('task', targetDataType, 'typeAlign.txt'), 'rb') as f:
            aligned = pickle.load(f, encoding='iso-8859-1')

        pSToPt = {}
        for pi in range(len(sReTyD)):
            tempSet = set()
            for psTy in sReTyId[pi]:
                tempSet = tempSet | set(tReTyId[aligned[psTy]])
            pSToPt.setdefault(pi, []).extend(list(tempSet))
        #temp = sorted([[i, len(v)] for i, v in pSToPt.items()], key=lambda x: x[1])

        tmpD = set()
        reD = {}
        tempR = {}
        for te in range(len(resultList)):
            if len(tmpD) == len(ptM):
                tmpD = set()
            if len(set(pSToPt[psD[te]]) - tmpD) == 0:
                tempR.setdefault(te, resultList[te, :])
                continue
            for tj in range(1, len(resultList[0]) + 1):
                if resultList[te, -tj] not in tmpD and resultList[te, -tj] in pSToPt[psD[te]]:
                    reD.setdefault(te, resultList[te, -tj])
                    tmpD.add(resultList[te, -tj])
                    break

        resuD = deepcopy(tempR)
        already_D = []
        already_TP = deepcopy(tmpD)
        tmpD = set()
        count = 0
        while 1:
            if len(resuD) == 0:
                break
            before = len(resuD)
            for p, rl in tempR.items():
                if len(set(pSToPt[psD[p]]) - tmpD) == 0:
                    continue
                if p in already_D:
                    continue
                for tj in range(1, len(rl) + 1):
                    if rl[-tj] in pSToPt[psD[p]] and rl[-tj] not in tmpD:
                        tmpD.add(rl[-tj])
                        reD.setdefault(p, rl[-tj])
                        resuD.pop(p)
                        already_D.append(p)
                        break
            count += 1
            after = len(resuD)
            if count > 2 and before == after:
                tmpD = tmpD | already_TP
                if len(tmpD) == len(ptM):
                    tmpD = set()
                for p, rl in tempR.items():
                    if p in already_D:
                        continue
                    for tj in range(1, len(rl) + 1):
                        if rl[-tj] not in tmpD:
                            tmpD.add(rl[-tj])
                            reD.setdefault(p, rl[-tj])
                            resuD.pop(p)
                            already_D.append(p)
                            break

        with open(os.path.join('task', targetDataType, 'mappingResult.txt'), 'wb') as f:
            pickle.dump(reD, f)

    _log.info("\nExecution time for processing = {0:.6f} min".format((time.time() - start) / 60))
