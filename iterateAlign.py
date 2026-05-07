import os
import pickle
import sys
import time

from train_funcs import train_tris_k_epo, train_alignment_1epo
from train_bp import bootstrapping, likelihood
from model import P, KGE_Model
from initial import run
from triples import Triples

import utils as ut

alreadyPreprocess = 1

def train(S, T):
    SD = ut.dataType[S]
    TD = ut.dataType[T]
    osrd = []
    with open(os.path.join('data', SD, 'relation2id.txt'), encoding='utf-8') as f1:
        for line in f1:
            relation = line.strip().split()
            osrd.append(relation[0])
    otrd = []
    with open(os.path.join('data', TD, 'predindex.txt'), encoding='utf-8') as f1:
        for line in f1:
            relation = line.strip().split(',')
            otrd.append(relation[1][3:-3])
    if alreadyPreprocess:
        with open(os.path.join('task', TD, 'tempResult.txt'), 'rb') as fp:
            sTriples, tTriples, sEnt, tEnt, sRe, tRe = pickle.load(fp, encoding='iso-8859-1')
    else:
        sTriples, tTriples, sEnt, tEnt, sRe, tRe = run(SD, TD)
    ori_triples1 = Triples(sTriples)
    ori_triples2 = Triples(tTriples)
    ent_n = len(ori_triples1.ents | ori_triples2.ents)
    rel_n = len(ori_triples1.props | ori_triples2.props)
    total_triples_num = len(ori_triples1.triple_list) + len(ori_triples2.triple_list)
    ref1, ref2 = list(), list()
    for r1 in range(len(tRe)):
        ref1.append(sRe[r1][1])
        ref2.append(tRe[r1][1])
    assert len(ref1) == len(ref2)
    print('total ents:', ent_n)
    print('total rels:', len(ori_triples1.props), len(ori_triples2.props), rel_n)
    print('total triples: %d + %d = %d' % (len(ori_triples1.triples), len(ori_triples2.triples), total_triples_num))
    triples1, triples2 = ut.add_sup_triples(ori_triples1, ori_triples2, None, None)
    model = KGE_Model(ent_n, rel_n, None, None, ref1, ref2, ori_triples1.prop_list,
                      ori_triples2.prop_list, ori_triples1.ent_list,
                      ori_triples2.ent_list, len(ref1), P.embed_size, P.learning_rate)
    hits1 = None

    labeled_align = set()
    props1, props2 = None, None

    # related_mat = generate_related_mat(folder, triples1, triples2, model.ref_ent1, model.ref_ent2)
    related_mat = None
    rule_length = 1
    ostrd = {i: osrd.index(p) for p, i in sRe}
    ottrd = {i: otrd.index(p) for p, i in tRe}

    tosrd = {pt: ps for ps, pt in ostrd.items()}
    totrd = {pt: ps for ps, pt in ottrd.items()}

    if P.epsilon > 0:
        trunc_ent_num = int(len(ori_triples1.ent_list) * (1 - P.epsilon))
        assert trunc_ent_num > 0
        print("trunc prop num:", trunc_ent_num)
    else:
        trunc_ent_num = 0
        assert not trunc_ent_num > 0
    for t in range(1, 50 + 1):
        print("iteration ", t)
        train_tris_k_epo(model, triples1, triples2, 5, trunc_ent_num, None, None, is_test=False)
        train_alignment_1epo(model, triples1, triples2, props1, props2, 1)
        train_tris_k_epo(model, triples1, triples2, 5, trunc_ent_num, None, None, is_test=False)
        labeled_align, props1, props2 = bootstrapping(model, related_mat, labeled_align)
        temp_rules = ut.transfer(S, T, [ostrd[p] for p in props1], [ottrd[p] for p in props2], rule_length)
        tmpProp1, tmpProp2 = list(), list()
        for tp, tmpList in temp_rules.items():
            for pitem in tmpList:
                ori_triples2.rules.setdefault(tp, set()).add(tuple(pitem))
                if pitem[-2] >= 0.01:
                    if tp == pitem[1]:
                        tmpProp1.append(props1[props2.index(totrd[tp])]),
                        tmpProp2.append(totrd[tp])
                    else:
                        tmpProp1.append(props1[props2.index(totrd[tp])])
                        tmpProp2.append(totrd[tp])
                        tmpProp1.append(props1[props2.index(totrd[tp])])
                        tmpProp2.append(totrd[pitem[1]])
                        tmpProp1.append(props1[props2.index(totrd[pitem[1]])])
                        tmpProp2.append(totrd[tp])
                        tmpProp1.append(props1[props2.index(totrd[pitem[1]])])
                        tmpProp2.append(totrd[pitem[1]])
        train_alignment_1epo(model, triples1, triples2, tmpProp1, tmpProp2, 1)
    folder = os.path.join('task', TD)
    ut.pair2file(folder + "results_trunc" + str(P.epsilon), hits1)
    model.save(folder, "BootEA_trunc" + str(P.epsilon))


if __name__ == '__main__':
    t = time.time()
    SDATA = 1
    TDATA = 2
    train(SDATA, TDATA)
    print("total time = {:.3f} s".format(time.time() - t))
