import os
import json
import ast
import pickle
import numpy as np



if __name__ == '__main__':
    SD = 'FB15K'
    TD = 'YAGO2S'
    tempResult = []
    with open(os.path.join('data', TD, 'tempResult.txt'), 'rb') as f:
        tempResult = pickle.load(f, encoding='iso-8859-1')
    sEniTyD = tempResult[0]
    tEniTyD = tempResult[1]
    sReTyD = tempResult[2]
    tReTyD = tempResult[3]

    with open(os.path.join('task', TD, 'typeAlign.txt'), 'rb') as f:
        aligned = pickle.load(f, encoding='iso-8859-1')

    tyID = {}
    with open(os.path.join('data', TD, 'type2id.txt'), encoding='utf-8') as f1:
        for line in f1:
            type = line.strip().split()
            tyID.setdefault(type[1], type[0])

    nameAl ={}
    for s, ts in aligned.items():
        nameAl.setdefault(tyID[ts], []).append(s)

    with open(os.path.join('data', 'TD', 'results.txt'), 'rb') as f:
        tKG = pickle.load(f, encoding='iso-8859-1')

    styD = {}
    for i, tys in sEniTyD.items():
        for ty in tys:
            styD.setdefault(ty, []).append(i)
    styL = list(styD.keys())

    ttyD = {}
    for i, tys in tEniTyD.items():
        for ty in tys:
            ttyD.setdefault(ty, []).append(i)
    ttyL = list(ttyD.keys())

    scoreMatrix = np.zeros((len(styL), len(ttyL)))
    already_t = set()
    temp = len(sEniTyD)
    for ind in range(1,3):
        for ent in range(len(tKG)):
            for i in sEniTyD[str(ent)]:
                for j in tEniTyD[str(temp + tKG[ent,-ind])]:
                    scoreMatrix[styL.index(i),ttyL.index(j)] += 1

    '''
    tempT = set()
    tempC = []
    cout = 0
    aligned = {}
    while 1:
        if len(tempT) == len(ttyL):
            tempT = set()
            cout += 1
            for buff in tempC:
                if buff[1] not in tempT:
                    tempT.add(buff[1])
                    aligned.setdefault(styL[buff[0]], []).append(ttyL[buff[1]])
                    tempC.remove(buff)
        coord = np.where(scoreMatrix == scoreMatrix.max())
        scoreMatrix[coord] = 0
        tempT.add(coord[1][0])
        aligned.setdefault(styL[coord[0][0]], []).append(ttyL[coord[1][0]])
        for i in range(1, len(coord[0])):
            if coord[0][i] in tempT:
                tempC.append([coord[0][i], coord[1][i]])
            else:
                tempT.add(coord[1][i])
                aligned.setdefault(styL[coord[0][i]], []).append(ttyL[coord[1][i]])
    '''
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

    print(1)


    '''
    with open(os.path.join('dbp_ja_en.json'), encoding='utf-8') as f1:
        for line in f1:
            ty = line.strip().split()
            entitiesType.setdefault(ty[0], ty[1])

    with open(os.path.join('data', 'YAGO2S', 'entity2type.txt'), encoding='utf-8') as f1:
        for line in f1:
            tri = line.strip().split()
            dic.setdefault(tri[0], []).extend(tri[1:])
    with open(os.path.join('data', 'YAGO2S', 'entity2type0.txt'), 'w', encoding='utf-8') as f2:
        for i, v in dic.items():
            f2.write(i + '\t' + '\t'.join(v) + '\n')

    with open('dbpedia.txt', encoding='utf-8') as f1:
        for line in f1.readlines():
            rel.add(line.strip())
    with open('fma2nci.small.owl', encoding='utf-8') as f1:
        for line in f1:
            if flag == 0 and "owl:Class rdf:about" in line:
                temp.append(line)
                flag = 1
            if "<rdfs:label xml:lang" in line:
                temp.append(line)
                break
    for ty in rel:
        content.append(temp[0][:26] + prefix + ty + temp[0][temp[0].index(">") - 1:])
        content.append(temp[1][:34] + ty + temp[1][temp[1].index('</'):])
        content.append('    </owl:Class>' + '\n')
        content.append('\n')
    with open('tempp', 'w', encoding='utf-8') as f2:
        for con in content:
            f2.write(con)
    '''
    print(1)
