import numpy as np
from numpy import dot, array, zeros, setdiff1d
import os
import math
import time
import logging
import pickle
import sys
from scipy.sparse import csr_matrix,dok_matrix,lil_matrix
from scipy.io.matlab import loadmat
from mapping import dataType, dataPNum, dataRF, statistic
import signal
import threading, queue
from copy import deepcopy
#from contextlib import contextmanager

logging.basicConfig(level=logging.INFO)
_log = logging.getLogger('TransRE')

#class TimeoutException(Exception): pass

def mansign(T):
    T = (T != 0).astype(int)
    return T

'''
@contextmanager
def time_limit(seconds):
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")
    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
'''

def pre_condst(GROUND_TRUTH, this_p, bad_pair):
    for t_p_0 in this_p:
        a0, b0 = GROUND_TRUTH[int(t_p_0)].nonzero()
        for t_p_1 in this_p:
            a1, b1 = GROUND_TRUTH[int(t_p_1)].nonzero()
            if (1, int(t_p_0), 0, int(t_p_1)) not in bad_pair:
                if len(set(a0).intersection(set(a1))) == 0:
                    bad_pair.add((1, int(t_p_0), 0, int(t_p_1)))
                    bad_pair.add((1, int(t_p_1), 0, int(t_p_0)))
            if (1, int(t_p_0), 1, int(t_p_1)) not in bad_pair:
                if len(set(a0).intersection(set(b1))) == 0:
                    bad_pair.add((1, int(t_p_0), 1, int(t_p_1)))
                    bad_pair.add((0, int(t_p_1), 0, int(t_p_0)))
            if (0, int(t_p_0), 0, int(t_p_1)) not in bad_pair:
                if len(set(b0).intersection(set(a1))) == 0:
                    bad_pair.add((0, int(t_p_0), 0, int(t_p_1)))
                    bad_pair.add((1, int(t_p_1), 1, int(t_p_0)))
            if (0, int(t_p_0), 1, int(t_p_1)) not in bad_pair:
                if len(set(b0).intersection(set(b1))) == 0:
                    bad_pair.add((0, int(t_p_0), 1, int(t_p_1)))
                    bad_pair.add((0, int(t_p_1), 1, int(t_p_0)))
    return bad_pair

def condst_old(tp, GROUND_TRUTH, rList, targetType):
    total = len(rList)
    l = 0
    r_n = 0
    qr_n = 0
    #temp = []
    #va = ['A','B','C','D','E','F']
    tList = []
    for pr in rList:
        #ru = str(tp) + '(X,Y) <= '
        l += 1
        if int(pr[0]) == 0:
            tem = csr_matrix(GROUND_TRUTH[int(pr[1])])
            #if len(pr) > 2:
                #ru = ru + str(int(pr[1])) + '(X,A), '
            #else:
                #ru = ru + str(int(pr[1])) + '(X,Y), '
        else:
            tem = csr_matrix(GROUND_TRUTH[int(pr[1])].transpose())
            #if len(pr) > 2:
                #ru = ru + str(int(pr[1])) + '(A,X), '
            #else:
                #ru = ru + str(int(pr[1])) + '(Y,X), '
        #cou = 1
        for i in range(2, len(pr), 2):
            #cou += 1
            if int(pr[i]) == 0:
                try:
                    tem = csr_matrix(tem.dot(GROUND_TRUTH[int(pr[i + 1])]))
                    #if cou == int(len(pr) / 2):
                        #ru = ru + str(int(pr[i + 1])) + '(' + str(va[int(i / 2) - 1]) + ',Y)'
                    #else:
                        #ru = ru + str(int(pr[i + 1])) + '(' + str(va[int(i / 2) - 1]) + ',' + str(va[int(i / 2)]) + '), '
                except:
                    _log.info('overflow')
                    tem = dok_matrix((GROUND_TRUTH[1].shape[0], GROUND_TRUTH[1].shape[0]), dtype=np.int8)
            else:
                try:
                    tem = csr_matrix(tem.dot(GROUND_TRUTH[int(pr[i + 1])].transpose()))
                    #if cou == int(len(pr) / 2):
                        #ru = ru + str(int(pr[i + 1])) + '(Y,' + str(va[int(i / 2) - 1]) + ')'
                    #else:
                        #ru = ru + str(int(pr[i + 1])) + '(' + str(va[int(i / 2)]) + ',' + str(va[int(i / 2) - 1]) + '), '
                except:
                    _log.info('overflow')
                    tem = dok_matrix((GROUND_TRUTH[1].shape[0], GROUND_TRUTH[1].shape[0]), dtype=np.int8)
            try:
                tem = mansign(tem)
            except:
                _log.info('overflow')
                tem = dok_matrix((GROUND_TRUTH[1].shape[0], GROUND_TRUTH[1].shape[0]), dtype=np.int8)
        try:
            TP = csr_matrix(tem.multiply(GROUND_TRUTH[int(tp)])).sum()
            head = (csr_matrix(GROUND_TRUTH[int(tp)])).sum()
            body = csr_matrix(tem).sum()
            std_conf = TP / (body + 0.00000001)
            head_cov = TP / (head + 0.00000001)
            pr.append(std_conf)
            pr.append(head_cov)
            if std_conf >= 0.1 and head_cov >= 0.01:
                r_n += 1
            if std_conf >= 0.7 and head_cov >= 0.7:
                qr_n += 1
            _log.info('Now, the #R is ' + str(r_n) + ' and the #QR is' + str(qr_n))
            #temp.append([str(body), str(TP), str(std_conf), ru])
        except:
            _log.info('overflowcomputation')
            pr.append(0)
            pr.append(0)
            pass
        if pr[-1] >= 0 and pr[-2] >= 0:
            tList.append(pr)
        _log.info('There are ' + str(total) + ' rules need to be transfered, now the '+ str(l) + 'th is completed')
        #with open(os.path.join('task', targetType, str(tp) + '-rules.txt'), "w", encoding='utf-8') as f:
            #for rl in temp:
                #f.write('\t'.join(rl) + '\n')
    return tList

def comBody(pr, GROUND_TRUTH):
    if int(pr[0]) == 0:
        tem = csr_matrix(GROUND_TRUTH[int(pr[1])])
    else:
        tem = csr_matrix(GROUND_TRUTH[int(pr[1])].transpose())
    for i in range(2, len(pr), 2):
        if int(pr[i]) == 0:
            try:
                tem = csr_matrix(tem.dot(GROUND_TRUTH[int(pr[i + 1])]))
            except:
                _log.info('overflow')
                tem = dok_matrix((GROUND_TRUTH[1].shape[0], GROUND_TRUTH[1].shape[0]), dtype=np.int8)
        else:
            try:
                tem = csr_matrix(tem.dot(GROUND_TRUTH[int(pr[i + 1])].transpose()))
            except:
                _log.info('overflow')
                tem = dok_matrix((GROUND_TRUTH[1].shape[0], GROUND_TRUTH[1].shape[0]), dtype=np.int8)
        try:
            tem = mansign(tem)
        except:
            _log.info('overflow')
            tem = dok_matrix((GROUND_TRUTH[1].shape[0], GROUND_TRUTH[1].shape[0]), dtype=np.int8)
    return tem

def condst(tp, GROUND_TRUTH, rList, targetType):
    total = len(rList)
    l = 0
    r_n = 0
    qr_n = 0
    tList = []
    for pr in rList:
        l += 1
        #try:
            #with time_limit(10):
        tem = comBody(pr, GROUND_TRUTH)
        #except TimeoutException as e:
        #    _log.info("Timed out!")
        #    continue
        try:
            TP = csr_matrix(tem.multiply(GROUND_TRUTH[int(tp)])).sum()
            head = (csr_matrix(GROUND_TRUTH[int(tp)])).sum()
            body = csr_matrix(tem).sum()
            std_conf = TP / (body + 0.00000001)
            head_cov = TP / (head + 0.00000001)
            pr.append(std_conf)
            pr.append(head_cov)
            if std_conf >= 0.1 and head_cov >= 0.01:
                r_n += 1
            if std_conf >= 0.7 and head_cov >= 0.7:
                qr_n += 1
            _log.info('Now, the #R is ' + str(r_n) + ' and the #QR is' + str(qr_n))
        except:
            _log.info('overflowcomputation')
            pr.append(0)
            pr.append(0)
            pass
        if pr[-1] >= 0 and pr[-2] >= 0:
            tList.append(pr)
        _log.info('There are ' + str(total) + ' rules need to be transfered, now the '+ str(l) + 'th is completed')
    return tList

def group_condst(GROUND_TRUTH, body_heads):
    total = len(body_heads)
    l = 0
    r_n = 0
    qr_n = 0
    head_bodys = {}
    for pr, tps in body_heads.items():
        l += 1
        try:
            #with time_limit(10):
            tem = comBody(pr, GROUND_TRUTH)
        except:
            _log.info("Timed out!")
            #continue
        try:
            for tp in tps:
                TP = csr_matrix(tem.multiply(GROUND_TRUTH[int(tp)])).sum()
                head = (csr_matrix(GROUND_TRUTH[int(tp)])).sum()
                body = csr_matrix(tem).sum()
                std_conf = TP / (body + 0.00000001)
                head_cov = TP / (head + 0.00000001)
                tpr = deepcopy(pr)
                tpr = list(tpr)
                tpr.append(std_conf)
                tpr.append(head_cov)
                if std_conf >= 0.1 and head_cov >= 0.01:
                    r_n += 1
                if std_conf >= 0.7 and head_cov >= 0.7:
                    qr_n += 1
                _log.info('Now, the #R is ' + str(r_n) + ' and the #QR is' + str(qr_n))
                if tpr[-1] > 0 and tpr[-2] > 0:
                    head_bodys.setdefault(tp, []).append(tpr)
        except:
            _log.info('overflowcomputation')
            #pr.append(0)
            #pr.append(0)
            pass
        _log.info('There are ' + str(total) + ' rules need to be transfered, now the '+ str(l) + 'th is completed')
    return head_bodys

def convert(tp, targetType, rList, KG_idx):
    trRules = []
    for r in rList:
        rule = [tp, float(r[-2]), float(r[-1]), 1]
        a = [0]
        a.extend([int(i) for i in r[:-2][::2]])
        a.append(0)
        a.extend([int(i) for i in r[:-2][1::2]])
        T = np.array(a).reshape((2, int(len(r) / 2)))
        rule.append(T)
        trRules.append(rule)
    with open(os.path.join('task', targetType, 'Frules_Ared_%s_%s' % (str(KG_idx), str(tp))), 'wb') as f:
        pickle.dump(trRules, f)

def getArg(atom):
    tempA = atom.strip().split('(')
    pre = tempA[0]
    tempArg = tempA[1].strip().split(',')
    preS = tempArg[0]
    preO = tempArg[1][:-1]
    return pre, preS, preO

if __name__ == '__main__':
    start = time.time()
    logging.critical("Start to mapping......")
    SDATA = 1
    TDATA = 11
    sourceType = dataType[SDATA]
    targetType = dataType[TDATA]
    KG_idx = dataRF[SDATA]
    TKG_idx = dataRF[TDATA]
    sourcePNum = dataPNum[SDATA]
    targetRules = {}
    tmpdic = {}
    load_method = 1
    with open(os.path.join('task', targetType, 'mappingResult.txt'), 'rb') as fp:
        tmpdic = pickle.load(fp, encoding='iso-8859-1')
    for p_flag, tD in tmpdic.items():
        mpdic = {}
        for pt, ps in tD.items():
            mpdic.setdefault(int(ps[0]), int(pt))
        for ps in range(sourcePNum):
            if os.path.exists(os.path.join('rules', 'rlvlr', sourceType, 'Frules_Ared_%s_%s' % (KG_idx, str(ps)))):
                thisOne = time.time()
                with open(os.path.join('rules', 'rlvlr', sourceType, 'Frules_Ared_%s_%s' % (KG_idx, str(ps))),
                          'rb') as fp:
                    sourceRules = pickle.load(fp, encoding='iso-8859-1')
                for sr in sourceRules:
                    flag = 1
                    for j in range(sr[3]):
                        T = sr[4:][j]
                        ti = []
                        for i in range(1, T.shape[1]):
                            if int(T[0, i]) == 1:
                                ti.append(1)
                            else:
                                ti.append(0)
                            if int(T[1, i]) not in mpdic.keys():
                                flag = 0
                                break
                            else:
                                ti.append(mpdic.get(int(T[1, i])))
                        if flag == 1 and int(sr[0]) in mpdic.keys():
                            targetRules.setdefault(mpdic.get(int(sr[0])), set()).add(tuple(ti))

    logging.critical("Execution time for mapping = {0:.6f} min".format((time.time() - start) / 60))
    transfer_time = time.time()
    this_p = set()
    targetRules = {p: list(tRList) for p, tRList in targetRules.items()}

    this_pD = {}
    for p, trList in targetRules.items():
        for tr in trList:
            this_p = this_p.union(set(tr[1::2]))
        this_pD.setdefault(p, this_p)

    logging.critical("Start to transfer......")
    if load_method:
        n = statistic[TDATA][0]
        k = statistic[TDATA][1]
        TIn = [dok_matrix((n, n), dtype=np.int8) for i in range(k)]
        with open(os.path.join('data', targetType, 'train2id.txt'), 'r', encoding='utf-8') as f:
            for l in f.readlines():
                line = l.strip().split()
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

    bad_pair = set()
    #bad_pair = pre_condst(TIn, [pp for pp in range(len(TIn))], bad_pair)
    #with open(os.path.join('task', targetType, 'badpair'), 'wb') as f:
    #    pickle.dump(bad_pair, f)
    with open(os.path.join('task', targetType, 'badpair'), 'rb') as f:
        bad_pair = pickle.load(f, encoding='iso-8859-1')
    bodys_head = {}
    for tp, rList in targetRules.items():
        #_log.info('\nNow transfer the ' + str(tp) + '-th predicates')
        #tmplist, bad_pair = pre_condst(TIn, [list(i) for i in rList], this_pD.get(tp), bad_pair)
        #tmplist = []
        allList = set()
        for tr in [list(i) for i in rList]:
            flag1 = 0
            for i in range(0, int(len(tr) / 2 - 1) * 2, 2):
                tt = tuple([int(ind) for ind in tr[i:i + 4]])
                if tt in bad_pair:
                    flag1 = 1
            if flag1 == 0:
                #tmplist.append(tr)
                bodys_head.setdefault(tuple(tr), []).append(tp)
            else:
                continue
        #targetRules[tp] = condst(tp, TIn, tmplist, targetType)
        #convert(tp, targetType, targetRules.get(tp), TKG_idx)
    groupResult = group_condst(TIn, bodys_head)
    for tp, tmpList in groupResult.items():
        convert(tp, targetType, tmpList, TKG_idx)
    with open(os.path.join('task', targetType, 'targetRules.txt'), 'wb') as f:
        pickle.dump(targetRules, f)
    _log.info("transfer completed")
    _log.info("Execution time for transfer = {0:.6f} min".format((time.time() - transfer_time) / 60))
    _log.info("Execution time for processing = {0:.6f} min".format((time.time() - start) / 60))