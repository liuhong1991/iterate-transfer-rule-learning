import numpy as np
import os
import pickle
from numpy import dot, array, zeros, setdiff1d
from scipy.io.matlab import loadmat
from mapping import dataType, dataPNum, dataRF
import mapping as m

def getArg(atom):
    tempA = atom.strip().split('(')
    pre = tempA[0]
    tempArg = tempA[1].strip().split(',')
    preS = tempArg[0]
    preO = tempArg[1][:-1]
    return pre, preS, preO

if __name__ == '__main__':
    #'''
    DATA = 8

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
    head = set()
    rule_stas = {}
    teru = []
    for pt in range(targetPNum):
        if formFlag == 1:
            #if os.path.exists(os.path.join('bigout', 'Frules_Ared_%s_%s' % (TKG_idx, str(pt)))):
            #if os.path.exists(os.path.join('rules', method[1], targetType, 'Frules_Ared_%s_%s' % (TKG_idx, str(pt)))):
            if os.path.exists(os.path.join('task', targetType, 'Frules_Ared_%s_%s' % (TKG_idx, str(pt)))):
            #if os.path.exists(os.path.join('local', targetType, 'Frules_Ared_%s_%s' % (TKG_idx, str(pt)))):
                #with open(os.path.join('bigout', 'Frules_Ared_%s_%s' % (str(TKG_idx), str(pt))), 'rb') as f:
                #with open(os.path.join('rules', method[1], targetType, 'Frules_Ared_%s_%s' % (str(TKG_idx), str(pt))), 'rb') as f:
                with open(os.path.join('task', targetType, 'Frules_Ared_%s_%s' % (str(TKG_idx), str(pt))),'rb') as f:
                #with open(os.path.join('local', targetType, 'Frules_Ared_%s_%s' % (str(TKG_idx), str(pt))),'rb') as f:
                    targetRules = pickle.load(f, encoding='iso-8859-1')
                    cou = 0
                    zeros = 0
                    for tr in targetRules:
                        if float(tr[1]) >= 0.1 and float(tr[2]) >= 0.01:
                            cou += 1
                            zeros += 1
                            counter += 1
                            head.add(tr[0])
                            if tr[4].shape[1] == 2:
                                counter1 = counter1 + 1
                            if tr[4].shape[1] == 3:
                                counter2 = counter2 + 1
                            if tr[4].shape[1] == 4:
                                counter3 = counter3 + 1
                            if float(tr[1]) >= 0.7 and float(tr[2]) >= 0.7:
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

    '''
    alpha10 = []
    alpha50 = []
    al = []
    with open(os.path.join('rules', 'AnyBURL', 'alpha-100'), 'r') as fp:
        for sr0 in fp.readlines():
            fla = 1
            sr1 = sr0.strip().split('\t')
            sr2 = sr1[-1].strip().split('<=')
            if sr2[-1] != '':
                head, headS, headO = getArg(sr2[0])
                if headS in {'X', 'Y'} and headO in {'X', 'Y'}:
                    alpha10.append(sr0)
                    body = sr2[1].strip().split(' ')
                    body1, body1S, body1O = getArg(body[0][:-1])
                    if head != body1:
                        fla = 0
                    if len(body) > 2:
                        for bo in body[1:-1]:
                            boT, boTS, boTO = getArg(bo[:-1])
                            if head != boT:
                                fla = 0
                    if len(body) > 1:
                        body2, body2S, body2O = getArg(body[-1])
                        if head != body2:
                            fla = 0
                    if fla == 1:
                        al.append(sr0)
                else:
                    alpha50.append(sr0)
    for a in alpha50:
        sr1 = a.strip().split('\t')
        sr2 = sr1[-1].strip().split('<=')
        if len(sr2) > 1:
            print(0)

    with open(os.path.join('rules', 'AnyBURL', 'alpha-10'), "w", encoding='utf-8') as f:
        for rl in alpha10:
            f.write(rl)

    with open(os.path.join('rules', 'AnyBURL', 'alpha-50'), "w", encoding='utf-8') as f:
        for rl in alpha50:
            f.write(rl)


    temp = ['train','valid','test']
    for te in temp:
        data = []
        with open(os.path.join('data', 'wn18rr', te + '2id.txt'), 'r') as fp:
            for sr0 in fp.readlines()[1:]:
                data.append(sr0.strip().split())

        with open(os.path.join('data', 'wn18rr', te + '.txt'), "w", encoding='utf-8') as f:
            for rl in data:
                f.write(rl[0] + '\t' + rl[2] + '\t' + rl[1] + '\n')

    max = 0
    for i in range(1345):
        if os.path.exists(os.path.join('data', 'FB15K', '%s-Fact.txt' % (str(i)))):
            with open(os.path.join('data', 'FB15K', '%s-Fact.txt' % (str(i))), 'r') as f:
                for li in f.readlines():
                    fac = li.strip().split()
                    if max < int(fac[0]):
                        max = int(fac[0])
                    if max < int(fac[2]):
                        max = int(fac[2])
    print(max)
    '''

