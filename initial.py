import time
from scipy import optimize
import json
import os
import pickle
from random import sample

SAMPLE_SIZE = 500000

def getEntType(D):
    entType = {}
    tyEnt = {}
    with open(os.path.join('data', D, 'entity2type.txt'), encoding='utf-8') as f:
        for line in f:
            tri = line.strip().split()
            for ty in tri[1:]:
                entType.setdefault(tri[0].strip('<').strip('>'), []).append(ty.strip('<').strip('>'))
                tyEnt.setdefault(ty.strip('<').strip('>'), []).append(tri[0])
    return entType, tyEnt

def getFacts(D):
    temp = []
    with open(os.path.join('data', D, 'train.txt'), encoding='utf-8') as f1:
        for line in f1:
            tri = line.strip().split()
            temp.append([tri[0], tri[2], tri[1]])
    with open(os.path.join('data', D, 'valid.txt'), encoding='utf-8') as f1:
        for line in f1:
            tri = line.strip().split()
            temp.append([tri[0], tri[2], tri[1]])
    with open(os.path.join('data', D, 'test.txt'), encoding='utf-8') as f1:
        for line in f1:
            tri = line.strip().split()
            temp.append([tri[0], tri[2], tri[1]])
    return temp


def generateNeededData(SD, TD):
    print("preparing data for source knowledge graph")
    sTemp = getFacts(SD)
    sEntType, sTyEnt = getEntType(SD)
    already_s = set()
    already_t = set()
    sRelType = {}
    sTempT = []
    for line in sTemp:
        tri = line.strip().split()
        if tri[0] in sEntType.keys() and tri[1] in sEntType.keys():
            sTempT.append(line)
    for line in sTempT:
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

    sTYPE = set()
    for re, stys in sRelType.items():
        if 's' in stys.keys():
            if 't' in stys.keys():
                sTYPE = sTYPE | stys['s'] | stys['t']
            else:
                sTYPE = sTYPE | stys['s']
        elif 't' in stys.keys():
            sTYPE = sTYPE | stys['t']
    sTypeTri = set()
    for re, stys in sRelType.items():
        subTy = stys['s'] & sTYPE
        objTy = stys['t'] & sTYPE
        for st in subTy:
            for ot in objTy:
                sTypeTri.add((st, re, ot))

    print("preparing data for target knowledge graph")
    tEntType, tTyEnt = getEntType(TD)
    tTempT = []
    with open(os.path.join('data', TD, 'original.tsv'), encoding='utf-8') as f2:
        for line in f2:
            tri = line.strip().split()
            sub = tri[0].strip('<').strip('>')
            rel = tri[1].strip('<').strip('>')
            obj = tri[2].strip('<').strip('>')
            if sub in tEntType.keys() and obj in tEntType.keys():
                tTempT.append(line)
    tRelTriple = {}
    already_s = set()
    already_t = set()
    tRelType = {}
    for line in tTempT:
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
        tRelTriple.setdefault(rel, []).append([sub, rel, obj])
    tTYPE = set()
    for re, ttys in tRelType.items():
        if 's' in ttys.keys():
            if 't' in ttys.keys():
                tTYPE = tTYPE | ttys['s'] | ttys['t']
            else:
                tTYPE = tTYPE | ttys['s']
        elif 't' in ttys.keys():
            tTYPE = tTYPE | ttys['t']
    BATCH_SIZE = int(SAMPLE_SIZE / len(tRelTriple))
    tSample = []
    for re, tris in tRelTriple.items():
        if len(tris) < BATCH_SIZE:
            tSample.extend(tris)
        else:
            while 1:
                ttemp = sample(tris, BATCH_SIZE)
                tsty = set()
                toty = set()
                for tt in ttemp:
                    tsty = tsty | set(tEntType[tt[0]])
                    toty = toty | set(tEntType[tt[2]])
                if len(tRelType[re]['s'] - tsty) == 0 and len(tRelType[re]['t'] - toty) == 0:
                    tSample.extend(ttemp)
                    break
    entEncode = {}
    relEncode = {}
    sTriples = []
    for line in sTempT:
        tri = line.strip().split()
        sCurrF = len(entEncode)
        rCurrF = len(relEncode)
        if tri[2] not in relEncode.keys():
            relEncode.setdefault(tri[2], str(rCurrF))
        else:
            rCurrF = relEncode[tri[2]]
        if tri[0] in entEncode.keys():
            if tri[1] not in entEncode.keys():
                entEncode.setdefault(tri[1], str(sCurrF))
                sTriples.append(entEncode[tri[0]] + '\t' + str(rCurrF) + '\t' + str(sCurrF))
            else:
                sTriples.append(entEncode[tri[0]] + '\t' + str(rCurrF) + '\t' + entEncode[tri[1]])
        else:
            entEncode.setdefault(tri[0], str(sCurrF))
            if tri[1] not in entEncode.keys():
                ste = sCurrF + 1
                entEncode.setdefault(tri[1], str(ste))
                sTriples.append(str(sCurrF) + '\t' + str(rCurrF) + '\t' + str(ste))
            else:
                sTriples.append(str(sCurrF) + '\t' + str(rCurrF) + '\t' + entEncode[tri[1]])

    tTriples = []
    for tri in tSample:
        sCurrF = len(entEncode)
        rCurrF = len(relEncode)
        if tri[1] not in relEncode.keys():
            relEncode.setdefault(tri[1], str(rCurrF))
        else:
            rCurrF = relEncode[tri[1]]
        if tri[0] in entEncode.keys():
            if tri[2] not in entEncode.keys():
                entEncode.setdefault(tri[2], str(sCurrF))
                tTriples.append(entEncode[tri[0]] + '\t' + str(rCurrF) + '\t' + str(sCurrF))
            else:
                tTriples.append(entEncode[tri[0]] + '\t' + str(rCurrF) + '\t' + entEncode[tri[2]])
        else:
            entEncode.setdefault(tri[0], str(sCurrF))
            if tri[2] not in entEncode.keys():
                ste = sCurrF + 1
                entEncode.setdefault(tri[2], str(ste))
                tTriples.append(str(sCurrF) + '\t' + str(rCurrF) + '\t' + str(ste))
            else:
                tTriples.append(str(sCurrF) + '\t' + str(rCurrF) + '\t' + entEncode[tri[2]])

    return sTriples, tTriples

def generateTarData(TD):
    entCounter = {}
    relCounter = {}
    with open(os.path.join('data', TD, 'original.tsv'), encoding='utf-8') as f2:
        for line in f2:
            tri = line.strip().split()
            sub = tri[0].strip('<').strip('>')
            rel = tri[1].strip('<').strip('>')
            obj = tri[2].strip('<').strip('>')
            #entCounter.setdefault(sub, set()).add(rel)
            #entCounter.setdefault(obj, set()).add(rel)
            relCounter.setdefault(rel, []).append(tri)
            entCounter.setdefault(rel, set()).add(sub)
            entCounter.setdefault(rel, set()).add(obj)
    mulReEnt = []
    for re, tris in relCounter.items():
        if len(tris) / len(entCounter[re]) > 0.95:
            a = len(tris)
            b = len(entCounter[re])
            c = a / b
            mulReEnt.append([re, len(tris), len(entCounter[re]), len(tris) / len(entCounter[re])])
    for ent, rels in entCounter.items():
        if len(rels) > 10:
            mulReEnt.append(ent)

def getRelArg(D, temp):
    entType, tyEnt = getEntType(D)
    relType = {}
    relCount = {}
    for tri in temp:
        if tri[1] not in relCount.keys():
            relCount.setdefault(tri[1], 1)
        else:
            relCount[tri[1]] += 1
        if tri[1] not in relType.keys():
            relType.setdefault(tri[1], {}).setdefault('s', {})
            relType.setdefault(tri[1], {}).setdefault('t', {})
        if tri[0] in entType.keys():
            for sTy in entType[tri[0]]:
                if sTy in relType[tri[1]]['s'].keys():
                    relType[tri[1]]['s'][sTy] += 1
                else:
                    relType[tri[1]]['s'].setdefault(sTy, 1)
        else:
            if D == 'DBPEDIA':
                if 'http://www.w3.org/2002/07/owl#Thing' in relType[tri[1]]['s'].keys():
                    relType[tri[1]]['s']['http://www.w3.org/2002/07/owl#Thing'] += 1
                else:
                    relType[tri[1]]['s'].setdefault('http://www.w3.org/2002/07/owl#Thing', 1)
            else:
                if 'owl#Thing' in relType[tri[1]]['s'].keys():
                    relType[tri[1]]['s']['owl#Thing'] += 1
                else:
                    relType[tri[1]]['s'].setdefault('owl#Thing', 1)
        if tri[2] in entType.keys():
            for sTy in entType[tri[2]]:
                if sTy in relType[tri[1]]['t'].keys():
                    relType[tri[1]]['t'][sTy] += 1
                else:
                    relType[tri[1]]['t'].setdefault(sTy, 1)
        else:
            if D == 'DBPEDIA':
                if 'http://www.w3.org/2002/07/owl#Thing' in relType[tri[1]]['t'].keys():
                    relType[tri[1]]['t']['http://www.w3.org/2002/07/owl#Thing'] += 1
                else:
                    relType[tri[1]]['t'].setdefault('http://www.w3.org/2002/07/owl#Thing', 1)
            else:
                if 'owl#Thing' in relType[tri[1]]['t'].keys():
                    relType[tri[1]]['t']['owl#Thing'] += 1
                else:
                    relType[tri[1]]['t'].setdefault('owl#Thing', 1)
    relArg = {}
    MAXARG = 3
    for re, args in relType.items():
        if 's' in args.keys():
            if len(args['s']) > MAXARG:
                result = sorted(args['s'].items(), key=lambda d: d[1], reverse=True)[:MAXARG]
                for sArg in result:
                    relArg.setdefault(re, {}).setdefault('s', []).append(sArg[0])
            else:
                relArg.setdefault(re, {}).setdefault('s', []).extend(list(relType[re]['s'].keys()))
        #else:
        #    relArg.setdefault(re, {}).setdefault('s', []).append('owl#Thing')
        if 't' in args.keys():
            if len(args['t']) > MAXARG:
                result = sorted(args['t'].items(), key=lambda d: d[1], reverse=True)[:MAXARG]
                for sArg in result:
                    relArg.setdefault(re, {}).setdefault('t', []).append(sArg[0])
            else:
                relArg.setdefault(re, {}).setdefault('t', []).extend(list(relType[re]['t'].keys()))
        #else:
        #    if D == 'DBPEDIA':
        #        relArg.setdefault(re, {}).setdefault('t', []).append('http://www.w3.org/2002/07/owl#Thing')
        #    else:
        #        relArg.setdefault(re, {}).setdefault('t', []).append('owl#Thing')
    typeTri = {}
    for re, stys in relArg.items():
        subTy = stys['s']
        objTy = stys['t']
        for st in subTy:
            for ot in objTy:
                typeTri.setdefault((st, re, ot), 0)
    for tri in temp:
        sReArg = relArg[tri[1]]['s']
        tReArg = relArg[tri[1]]['t']
        if tri[0] in entType.keys():
            currST = entType[tri[0]]
        #else:
        #    if D == 'DBPEDIA':
        #        currST = ['http://www.w3.org/2002/07/owl#Thing']
        #    else:
        #        currST = ['owl#Thing']
        if tri[2] in entType.keys():
            currTT = entType[tri[2]]
        #else:
        #    if D == 'DBPEDIA':
        #        currTT = ['http://www.w3.org/2002/07/owl#Thing']
        #    else:
        #        currTT = ['owl#Thing']
        for sTy in currST:
            if sTy in sReArg:
                for tTy in currTT:
                    if tTy in tReArg:
                        if (sTy, tri[1], tTy) in typeTri.keys():
                            typeTri[(sTy, tri[1], tTy)] += 1
    for tt, cou in typeTri.items():
        typeTri[tt] = cou / relCount[tt[1]]
    return typeTri

def run(SDataType, TDataType):
    #
    generateTarData(TDataType)
    start = time.time()
    print("preparing data for source knowledge graph")
    sTemp = getFacts(SDataType)
    sTypeTri = getRelArg(SDataType, sTemp)
    print("preparing data for target knowledge graph")
    tTempT = []
    with open(os.path.join('data', TDataType, 'original.tsv'), encoding='utf-8') as f2:
        for line in f2:
            tri = line.strip().split()
            sub = tri[0].strip('<').strip('>')
            rel = tri[1].strip('<').strip('>')
            obj = tri[2].strip('<').strip('>')
            tTempT.append([sub, rel, obj])
    tTypeTri = getRelArg(TDataType, tTempT)
    print("Execution data preprocess time = {0:.6f} min".format((time.time() - start) / 60))

    entEncode = {}
    relEncode = {}
    sTriples = []
    sEnt = []
    sRe = []
    for tri, conf in sTypeTri.items():
        sCurrF = len(entEncode)
        rCurrF = len(relEncode)
        if tri[1] not in relEncode.keys():
            relEncode.setdefault(tri[1], rCurrF)
            sRe.append([tri[1], rCurrF])
        else:
            rCurrF = relEncode[tri[1]]
        if tri[0] in entEncode.keys():
            if tri[2] not in entEncode.keys():
                entEncode.setdefault(tri[2], sCurrF)
                sEnt.append([tri[2], sCurrF])
                sTriples.append((entEncode[tri[0]], rCurrF, sCurrF, conf))
            else:
                sTriples.append((entEncode[tri[0]], rCurrF, entEncode[tri[2]], conf))
        else:
            entEncode.setdefault(tri[0], sCurrF)
            sEnt.append([tri[0], sCurrF])
            if tri[2] not in entEncode.keys():
                ste = sCurrF + 1
                entEncode.setdefault(tri[2], ste)
                sEnt.append([tri[2], ste])
                sTriples.append((sCurrF, rCurrF, ste, conf))
            else:
                sTriples.append((sCurrF, rCurrF, entEncode[tri[2]], conf))
    tTriples = []
    tEnt = []
    tRe = []
    for tri, conf in tTypeTri.items():
        sCurrF = len(entEncode)
        rCurrF = len(relEncode)
        if tri[1] not in relEncode.keys():
            relEncode.setdefault(tri[1], rCurrF)
            tRe.append([tri[1], rCurrF])
        else:
            rCurrF = relEncode[tri[1]]
        if tri[0] in entEncode.keys():
            if tri[2] not in entEncode.keys():
                entEncode.setdefault(tri[2], sCurrF)
                tEnt.append([tri[2], sCurrF])
                tTriples.append((entEncode[tri[0]], rCurrF, sCurrF, conf))
            else:
                tTriples.append((entEncode[tri[0]], rCurrF, entEncode[tri[2]], conf))
        else:
            entEncode.setdefault(tri[0], sCurrF)
            tEnt.append([tri[0], sCurrF])
            if tri[2] not in entEncode.keys():
                ste = sCurrF + 1
                entEncode.setdefault(tri[2], ste)
                tEnt.append([tri[2], ste])
                tTriples.append((sCurrF, rCurrF, ste, conf))
            else:
                tTriples.append((sCurrF, rCurrF, entEncode[tri[2]], conf))
    return sTriples, tTriples, sEnt, tEnt, sRe, tRe
    #sTriples, tTriples = generateNeededData(SDataType, TDataType)
    #generateTarData(TDataType)

if __name__ == '__main__':
    dataType = ['FB15K', 'YAGO2S', 'WIKIDATA', 'DBPEDIA']
    SDATA = 0
    TDATA = 3
    SDataType = dataType[SDATA]
    TDataType = dataType[TDATA]
    sTriples, tTriples, sEnt, tEnt, sRe, tRe = run(SDataType, TDataType)
    with open(os.path.join('task', TDataType, 'tempResult.txt'), 'wb') as f:
        pickle.dump([sTriples, tTriples, sEnt, tEnt, sRe, tRe], f)