import time
import logging
import numpy as np
import os
import pickle
import math
from numpy import dot, array, zeros, setdiff1d
from scipy.sparse import csr_matrix,dok_matrix,lil_matrix
from scipy.io.matlab import loadmat
from generate import dataType, dataPNum, dataRF, statistic

logging.basicConfig(level=logging.INFO)
_log = logging.getLogger('TransRE')

relativeInc = 10

def pre_condst(GROUND_TRUTH, pNum):
    bad_pair = set()
    bad_head = set()
    bad_tail = set()
    pT = {}
    for t_p_0 in range(pNum):
        a0, b0 = GROUND_TRUTH[int(t_p_0)].nonzero()
        for t_p_1 in range(t_p_0, pNum):
            a1, b1 = GROUND_TRUTH[int(t_p_1)].nonzero()
            r1 = len(set(a0).intersection(set(a1)))
            r2 = len(set(a0).intersection(set(b1)))
            r3 = len(set(b0).intersection(set(a1)))
            r4 = len(set(b0).intersection(set(b1)))
            if r1 == 0:
                if (1, int(t_p_0), 0, int(t_p_1)) not in bad_pair:
                    bad_pair.add((1, int(t_p_0), 0, int(t_p_1)))
                    bad_pair.add((1, int(t_p_1), 0, int(t_p_0)))
                    bad_head.add((0, int(t_p_0), int(t_p_1)))
            else:
                pT.setdefault(t_p_0, {}).setdefault('s', set()).add(t_p_1)
                pT.setdefault(t_p_1, {}).setdefault('s', set()).add(t_p_0)
            if r2 == 0:
                if (1, int(t_p_0), 1, int(t_p_1)) not in bad_pair:
                    bad_pair.add((1, int(t_p_0), 1, int(t_p_1)))
                    bad_pair.add((0, int(t_p_1), 0, int(t_p_0)))
                    bad_tail.add((1, int(t_p_0), int(t_p_1)))
            if r3 == 0:
                if (0, int(t_p_0), 0, int(t_p_1)) not in bad_pair:
                    bad_pair.add((0, int(t_p_0), 0, int(t_p_1)))
                    bad_pair.add((1, int(t_p_1), 1, int(t_p_0)))
                    bad_head.add((1, int(t_p_0), int(t_p_1)))
            if r4  == 0:
                if (0, int(t_p_0), 1, int(t_p_1)) not in bad_pair:
                    bad_pair.add((0, int(t_p_0), 1, int(t_p_1)))
                    bad_pair.add((0, int(t_p_1), 1, int(t_p_0)))
                    bad_tail.add((0, int(t_p_0), int(t_p_1)))
            else:
                pT.setdefault(t_p_0, {}).setdefault('o', set()).add(t_p_1)
                pT.setdefault(t_p_1, {}).setdefault('o', set()).add(t_p_0)
        _log.info('\nNow complete the ' + str(t_p_0) + '-th predicates')
    return bad_pair, pT, bad_head, bad_tail

if __name__ == '__main__':
    start = time.time()
    DATA = 0
    targetType = dataType[DATA]
    logging.critical("Start to generate bad pair of......" + targetType)
    TKG_idx = dataRF[DATA]
    load_method = 1
    pNum = dataPNum[DATA]
    partof = math.ceil(pNum / 3)
    if load_method:
        n = statistic[DATA][0]
        k = statistic[DATA][1]
        TIn = [dok_matrix((n, n), dtype=np.int8) for i in range(k)]
        with open(os.path.join('data', targetType, 'train2id.txt'), 'r', encoding='utf-8') as f:
            for l in f.readlines():
                line = l.strip('\n').split()
                if len(line) != 3:
                    pass
                else:
                    TIn[int(line[2])][int(line[0]), int(line[1])] = 1
    else:
        mat = loadmat(os.path.join('data', 'tensor' + TKG_idx + '.mat'))
        si = array(mat['size'], np.int)
        sm = array(mat['subs'], np.int32)
        n = si[0][0]
        k = si[2][0]
        TIn = [dok_matrix((n, n), dtype=np.int8) for i in range(k)]
        for i in range(sm.shape[0]):
            i1 = sm[i][0] - 1
            i2 = sm[i][1] - 1
            i3 = sm[i][2] - 1
            TIn[i3][i1, i2] = 1
        del si
        del sm
    bad_pair, pT, bad_head, bad_tail = pre_condst(TIn, pNum)
    bad_list = []
    bad_list.append(bad_pair)
    bad_list.append(bad_head)
    bad_list.append(bad_tail)
    '''
    fir_A = {}
    for i in range(quantiA.shape[0]):
        fir_A.setdefault(i, set()).update(set(list(quantiA[1, :].argsort()[::-1])[:partof]).intersection(A[i]))
    sec_A = {}
    for i, j in fir_A.items():
        for k in j:
            sec_A.setdefault(i, set()).update(fir_A[k])
    '''
    with open(os.path.join('task', targetType, 'badpair'), 'wb') as f:
        pickle.dump(bad_list, f)
    with open(os.path.join('task', targetType, 'relativeP'), 'wb') as f:
        pickle.dump(pT, f)
    _log.info("Execution time for processing = {0:.6f} min".format((time.time() - start) / 60))