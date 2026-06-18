import numpy as np
import time
import pickle
import os
from scipy.sparse import csr_matrix,dok_matrix
from scipy.io.matlab import loadmat
from copy import deepcopy
#from graph_classifier import GraphClassifier
#from embedding import collate_dgl, move_batch_to_device_dgl, send_graph_to_device
import torch
import dgl

from triples import Triples

dataType = ['Wikidata', 'FB15K', 'DBPEDIA', 'YAGO2S']
dataPNum = [430, 1345, 650, 37]
dataRF = ['d15', 'd19', 'd14', 'd12']
statistic = [[3085248, 430], [14951, 1345], [3102999, 650], [2260672, 37]]

def transfer(SD, TD, props1, props2, rule_length):
    start = time.time()
    print("Start to mapping......")
    targetRules = {}
    sourceType = dataType[SD]
    targetType = dataType[TD]
    KG_idx = dataRF[SD]
    TKG_idx = dataRF[TD]
    sourcePNum = dataPNum[SD]
    load_method = 1
    mpdic = {}
    for p in range(len(props1)):
        mpdic.setdefault(props1[p], props2[p])
    srNum = 0
    for ps in range(sourcePNum):
        if os.path.exists(
                os.path.join('rules', 'Frules_Ared_%s_%s' % (KG_idx, str(ps)))):
            thisOne = time.time()
            with open(os.path.join('rules', 'Frules_Ared_%s_%s' % (KG_idx, str(ps))),
                      'rb') as fp:
                sourceRules = pickle.load(fp, encoding='iso-8859-1')
            for sr in sourceRules:
                flag = 1
                srNum += 1
                for j in range(sr[3]):
                    T = sr[4:][j]
                    if rule_length + 1 != T.shape[1]:
                        continue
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

    print("Execution time for mapping = {0:.6f} min".format((time.time() - start) / 60))
    transfer_time = time.time()
    this_p = set()
    targetRules = {p: list(tRList) for p, tRList in targetRules.items()}

    this_pD = {}
    for p, trList in targetRules.items():
        for tr in trList:
            this_p = this_p.union(set(tr[1::2]))
        this_pD.setdefault(p, this_p)

    print("Start to transfer......")
    if load_method:
        n = statistic[TD][0]
        k = statistic[TD][1]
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
        si = np.array(mat['size'], np.int)
        sm = np.array(mat['subs'], np.int32)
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
    # bad_pair = pre_condst(TIn, [pp for pp in range(len(TIn))], bad_pair)
    with open(os.path.join('task', targetType, 'badpair'), 'rb') as f:
        bad_pair = pickle.load(f, encoding='iso-8859-1')
    bodys_head = {}
    for tp, rList in targetRules.items():
        # print('\nNow transfer the ' + str(tp) + '-th predicates')
        # tmplist, bad_pair = pre_condst(TIn, [list(i) for i in rList], this_pD.get(tp), bad_pair)
        # tmplist = []
        allList = set()
        for tr in [list(i) for i in rList]:
            flag1 = 0
            for i in range(0, int(len(tr) / 2 - 1) * 2, 2):
                tt = tuple([int(ind) for ind in tr[i:i + 4]])
                if tt in bad_pair:
                    flag1 = 1
            if flag1 == 0:
                # tmplist.append(tr)
                bodys_head.setdefault(tuple(tr), []).append(tp)
            else:
                continue
        # targetRules[tp] = condst(tp, TIn, tmplist, targetType)
        # convert(tp, targetType, targetRules.get(tp), TKG_idx)
    groupResult = group_condst(TIn, bodys_head)
    #for tp, tmpList in groupResult.items():
    #   convert(tp, targetType, tmpList)
    print("transfer completed")
    print("Execution time for transfer = {0:.6f} min".format((time.time() - transfer_time) / 60))
    print("Execution time for processing = {0:.6f} min".format((time.time() - start) / 60))
    return groupResult

def mansign(T):
    T = (T != 0).astype(int)
    return T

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

def getArg(atom):
    tempA = atom.strip().split('(')
    pre = tempA[0]
    tempArg = tempA[1].strip().split(',')
    preS = tempArg[0]
    preO = tempArg[1][:-1]
    return pre, preS, preO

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
                print('overflow')
                tem = dok_matrix((GROUND_TRUTH[1].shape[0], GROUND_TRUTH[1].shape[0]), dtype=np.int8)
        else:
            try:
                tem = csr_matrix(tem.dot(GROUND_TRUTH[int(pr[i + 1])].transpose()))
            except:
                print('overflow')
                tem = dok_matrix((GROUND_TRUTH[1].shape[0], GROUND_TRUTH[1].shape[0]), dtype=np.int8)
        try:
            tem = mansign(tem)
        except:
            print('overflow')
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
        tem = comBody(pr, GROUND_TRUTH)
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
            print('Now, the #R is ' + str(r_n) + ' and the #QR is' + str(qr_n))
        except:
            print('overflowcomputation')
            pr.append(0)
            pr.append(0)
            pass
        if pr[-1] >= 0 and pr[-2] >= 0:
            tList.append(pr)
        print('There are ' + str(total) + ' rules need to be transfered, now the '+ str(l) + 'th is completed')
    return tList

def group_condst(GROUND_TRUTH, body_heads):
    total = len(body_heads)
    l = 0
    r_n = 0
    qr_n = 0
    head_bodys = {}
    for pr, tps in body_heads.items():
        l += 1
        tem = comBody(pr, GROUND_TRUTH)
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
                #print('Now, the #R is ' + str(r_n) + ' and the #QR is' + str(qr_n))
                if tpr[-1] > 0 and tpr[-2] > 0:
                    head_bodys.setdefault(tp, []).append(tpr)
        except:
            print('overflowcomputation')
            #pr.append(0)
            #pr.append(0)
            pass
        #print('There are ' + str(total) + ' rules need to be transfered, now the '+ str(l) + 'th is completed')
    return head_bodys

def convert(tp, targetType, rList, iterate_i):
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
    with open(os.path.join('task', targetType, 'rules_%s' % (str(iterate_i))), 'wb') as f:
        pickle.dump(trRules, f)


def generate_sup_triples(triples1, triples2, ents1, ents2):
    def generate_newly_triples(ent1, ent2, rt_dict1, hr_dict1):
        newly_triples = set()
        for r, t in rt_dict1.get(ent1, set()):
            newly_triples.add((ent2, r, t))
        for h, r in hr_dict1.get(ent1, set()):
            newly_triples.add((h, r, ent2))
        return newly_triples

    assert len(ents1) == len(ents2)
    newly_triples1, newly_triples2 = set(), set()
    for i in range(len(ents1)):
        newly_triples1 |= (generate_newly_triples(ents1[i], ents2[i], triples1.rt_dict, triples1.hr_dict))
        newly_triples2 |= (generate_newly_triples(ents2[i], ents1[i], triples2.rt_dict, triples2.hr_dict))
    print("supervised triples: {}, {}".format(len(newly_triples1), len(newly_triples2)))
    return newly_triples1, newly_triples2


def add_sup_triples(triples1, triples2, sup_ent1, sup_ent2):
    if sup_ent1 is not None:
        newly_triples1, newly_triples2 = generate_sup_triples(triples1, triples2, sup_ent1, sup_ent2)
        triples1 = Triples(triples1.triples | newly_triples1, ori_triples=triples1.triples)
        triples2 = Triples(triples2.triples | newly_triples2, ori_triples=triples2.triples)
    else:
        triples1 = Triples(triples1.triples, ori_triples=triples1.triples)
        triples2 = Triples(triples2.triples, ori_triples=triples2.triples)
    print("now triples: {}, {}".format(len(triples1.triples), len(triples2.triples)))
    return triples1, triples2


def pair2file(file, pairs):
    with open(file, 'w', encoding='utf8') as f:
        for i, j in pairs:
            f.write(str(i) + '\t' + str(j) + '\n')
        f.close()


def read_triples(file):
    triples = set()
    with open(file, 'r', encoding='utf8') as f:
        for line in f:
            params = line.strip('\n').split('\t')
            assert len(params) == 3
            h = int(params[0])
            r = int(params[1])
            t = int(params[2])
            triples.add((h, r, t))
        f.close()
    return triples


def read_references(file):
    ref1, ref2 = list(), list()
    with open(file, 'r', encoding='utf8') as f:
        for line in f:
            params = line.strip('\n').split('\t')
            assert len(params) == 2
            e1 = int(params[0])
            e2 = int(params[1])
            ref1.append(e1)
            ref2.append(e2)
        f.close()
        assert len(ref1) == len(ref2)
    return ref1, ref2


def div_list(ls, n):
    ls_len = len(ls)
    if n <= 0 or 0 == ls_len:
        return []
    if n > ls_len:
        return []
    elif n == ls_len:
        return [[i] for i in ls]
    else:
        j = ls_len // n
        k = ls_len % n
        ls_return = []
        for i in range(0, (n - 1) * j, j):
            ls_return.append(ls[i:i + j])
        ls_return.append(ls[(n - 1) * j:])
        return ls_return


def triples2ht_set(triples):
    ht_set = set()
    for h, r, t in triples:
        ht_set.add((h, t))
    print("the number of ht: {}".format(len(ht_set)))
    return ht_set


def merge_dic(dic1, dic2):
    return {**dic1, **dic2}


def generate_adjacency_mat(triples1, triples2, ent_num, sup_ents):
    adj_mat = np.mat(np.zeros((ent_num, len(sup_ents)), dtype=np.int32))
    ht_set = triples2ht_set(triples1) | triples2ht_set(triples2)
    for i in range(ent_num):
        for j in sup_ents:
            if (i, j) in ht_set:
                adj_mat[i, sup_ents.index(j)] = 1
    print("shape of adj_mat: {}".format(adj_mat.shape))
    print("the number of 1 in adjacency matrix: {}".format(np.count_nonzero(adj_mat)))
    return adj_mat


def generate_adj_input_mat(adj_mat, d):
    W = np.random.randn(adj_mat.shape[1], d)
    M = np.matmul(adj_mat, W)
    print("shape of input adj_mat: {}".format(M.shape))
    return M


def generate_ent_attrs_sum(ent_num, ent_attrs1, ent_attrs2, attr_embeddings):
    t1 = time.time()
    ent_attrs_embeddings = None
    for i in range(ent_num):
        attrs_index = list(ent_attrs1.get(i, set()) | ent_attrs2.get(i, set()))
        assert len(attrs_index) > 0
        attrs_embeds = np.sum(attr_embeddings[attrs_index,], axis=0)
        if ent_attrs_embeddings is None:
            ent_attrs_embeddings = attrs_embeds
        else:
            ent_attrs_embeddings = np.row_stack((ent_attrs_embeddings, attrs_embeds))
    print("shape of ent_attr_embeds: {}".format(ent_attrs_embeddings.shape))
    print("generating ent features costs: {:.3f} s".format(time.time() - t1))
    return ent_attrs_embeddings

if __name__ == '__main__':
    model = torch.load(os.path.join('task', 'expri_save_models', 'default', 'graph_classifier_chk.pth'), map_location='cpu')
    print(1)
