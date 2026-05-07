import logging

logging.basicConfig(level=logging.INFO)
_log = logging.getLogger('TransOn')

def find_obj(f1, f2, f3):
    objects = set()
    obj_dic = {}
    have_en = []
    with open(f2, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            da = line.strip().split()
            have_en.append(da[0])
    with open(f1, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            da = line.strip().split()
            obj_dic.setdefault(da[0], da[1])
    with open(f3, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            da = line.strip().split()
            if da[0] in have_en:
                objects.add(obj_dic[da[2]])
            if da[2] in have_en:
                objects.add(obj_dic[da[0]])
    return objects

if __name__ == '__main__':
    #a1 = find_obj('entities.txt', 'list2.txt', 'dbpedia.tsv')
    #a2 = find_obj('entities_type.txt', 'list1.txt', 'dbpedia_type.tsv')
    #a = a1.union(a2)
    #with open('objects.txt', 'w', encoding="utf8") as f2:
    #    for tri in a:
    #        f2.write(str(tri) + '\n')
    objects = set()
    with open('objects.txt', 'r', encoding="utf8") as f2:
        for line in f2.readlines():
            da = line.strip().split()
            objects.add(da[0])
    tempTriple = []
    #with open('infobox-properties_lang=en.ttl', 'r', encoding='utf-8') as f1:
    #    for line in f1.readlines():
    #        da = line.strip().split()
    #        if da[0] in objects or da[1] in objects or da[2] in objects:
    #
    tempTriple.append(line)
    with open('instance-types_lang=en_transitive.ttl', 'r', encoding='utf-8') as f1:
        for line in f1.readlines():
            da = line.strip().split()
            if da[0] in objects or da[1] in objects or da[2] in objects:
                tempTriple.append(line)
    with open('instance-types_lang=en_specific.ttl', 'r', encoding='utf-8') as f1:
        for line in f1.readlines():
            da = line.strip().split()
            if da[0] in objects or da[1] in objects or da[2] in objects:
                tempTriple.append(line)
    print(len(tempTriple))
    entities = {}
    relations = {}
    triples = []
    cu_en = 0
    cu_re = 0
    for line in tempTriple:
        da = line.strip().split()
        if da[0] not in entities:
            sub = cu_en
            entities.setdefault(da[0], cu_en)
            cu_en += 1
        else:
            sub = entities[da[0]]
        if da[2] not in entities:
            obj = cu_en
            entities.setdefault(da[2], cu_en)
            cu_en += 1
        else:
            obj = entities[da[2]]
        if da[1] not in relations:
            rela = cu_re
            relations.setdefault(da[1], cu_re)
            cu_re += 1
        else:
            rela = relations[da[1]]
        triples.append([sub, rela, obj])

    with open('Fact.txt', 'w') as f2:
        for tri in triples:
            f2.write(str(tri[0]) + '\t' + str(tri[1]) + '\t' + str(tri[2]) + '\n')

    with open('entity2id.txt', 'w', encoding="utf8") as f2:
        for en, ind in entities.items():
            f2.write(str(ind) + '\t' + en + '\n')

    with open('relation2id.txt', 'w', encoding="utf8") as f2:
        for re, ind in relations.items():
            f2.write(str(ind) + '\t' + re + '\n')

    print(len(entities))
    print(len(relations))
    print(1)



