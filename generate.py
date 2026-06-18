import time
import logging
import os
import numpy as np
import pickle
#from sklearn import preprocessing

logging.basicConfig(level=logging.INFO)
_log = logging.getLogger('TransferRL')

dataType = ['Wikidata', 'FB15K', 'Nell10', 'Nell50', 'FB15K10', 'FB15K50', 'FB15K23750', 'WN18RR100', 'DBPEDIA',
            'YAGO2S', 'WN18', 'aircraft', 'drkg', 'nell', 'ProteinKG25']
dataPNum = [430, 1345, 92, 407, 472, 815, 7, 2, 650, 37, 18, 75, 475, 833, 65]
dataRF = ['d15', 'd19', 'd21', 'd22', 'd23', 'd24', 'd25', 'd26', 'd14', 'd12', 'd25', 'd30', 'd12', 'd40', 'd50']
statistic = [[3085248, 430], [14951, 1345], [144, 92], [1098, 407], [974, 472], [3262, 815], [190, 7], [737, 2],
             [3102999, 650], [2260672, 37], [40943, 18], [202476, 75], [75329, 475], [508696, 833], [612483, 65]]



def getGraph(facts, p, DataType, predicatesD):
    edges = set()
    A = np.zeros((6, len(predicatesD), len(predicatesD)))
    for i in range(len(facts)):
        flag = 0
        for j in range(i, len(facts)):
            # edge from x to x are not allowed
            if i != j:
                if facts[i][2] == facts[j][0] and facts[i][0] != facts[j][2]:
                    if facts[i][1] != facts[j][1]:
                        A[0][predicatesD.index(facts[i][1])][predicatesD.index(facts[j][1])] += 1
                    flag = 1
                if facts[i][2] == facts[j][2] and facts[i][0] != facts[j][0]:
                    A[3][predicatesD.index(facts[i][1])][predicatesD.index(facts[j][1])] += 1
                    A[3][predicatesD.index(facts[j][1])][predicatesD.index(facts[i][1])] += 1
                    flag = 1
                if facts[i][0] == facts[j][0] and facts[i][2] != facts[j][2]:
                    A[2][predicatesD.index(facts[i][1])][predicatesD.index(facts[j][1])] += 1
                    A[2][predicatesD.index(facts[j][1])][predicatesD.index(facts[i][1])] += 1
                    flag = 1
                if facts[i][0] == facts[j][2] and facts[i][2] != facts[j][0]:
                    if facts[i][1] != facts[j][1]:
                        A[1][predicatesD.index(facts[j][1])][predicatesD.index(facts[i][1])] += 1
                    flag = 1
                if facts[i][2] == facts[j][0] and facts[i][0] == facts[j][2]:
                    A[4][predicatesD.index(facts[i][1])][predicatesD.index(facts[j][1])] += 1
                    flag = 1
                if facts[i][2] == facts[j][2] and facts[i][0] == facts[j][0]:
                    A[5][predicatesD.index(facts[i][1])][predicatesD.index(facts[j][1])] += 1
                    flag = 1
                if facts[i][1] != facts[j][1]:
                    if flag == 1 and (predicatesD.index(facts[i][1]), predicatesD.index(facts[j][1])) not in edges and (predicatesD.index(facts[j][1]), predicatesD.index(facts[i][1])) not in edges:
                        edges.add(tuple([predicatesD.index(facts[i][1]), predicatesD.index(facts[j][1])]))

    edges = list(edges)
    '''
    for i in range(len(edges)):
        for j in range(i + 1, len(edges)):
            if [edges[i][0], edges[i][1]] == [edges[j][0], edges[j][1]]:
                edges.discard(edges[j])
    '''
    with open(os.path.join('orca', DataType + '-in', str(p) + '-edges.txt'), 'w') as fr:
        fr.write(str(len(predicatesD)) + ' ' + str(len(edges)) + '\n')
        for line in edges:
            fr.write(str(line[0]) + ' ' + str(line[1]) + '\n')

    with open(os.path.join('data', DataType, str(p) + '-A'), 'wb') as fp:
        pickle.dump(A, fp)

if __name__ == '__main__':
    start = time.time()
    _log.info("Start to generate the ralation-node graph......")
    DATA = 14
    DataType = dataType[DATA]
    p_num = dataPNum[DATA]

    for p in range(p_num):
        if os.path.exists(os.path.join('data', DataType, str(p) + '-Fact.txt')):
            with open(os.path.join('data', DataType, str(p) + '-Fact.txt'), 'r', encoding='utf-8') as f:
                facts = np.array([l.strip().split() for l in f.readlines()], dtype='int32')
            with open(os.path.join('data', DataType, str(p) + '-relation2id.txt'), 'r', encoding='utf-8') as f:
                predicatesD = np.array([l.strip().split()[1] for l in f.readlines()], dtype='int32')
            getGraph(facts, p, DataType, list(predicatesD))

    _log.info("\nExecution time for processing = {0:.6f} min".format((time.time() - start) / 60))
