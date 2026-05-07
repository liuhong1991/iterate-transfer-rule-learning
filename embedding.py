import os
import shutil

import torch
import random
import numpy as np
import dgl
import pickle
import lmdb
import networkx as nx
import multiprocessing as mp
import scipy.sparse as ssp

from scipy.special import softmax
from tqdm import tqdm
from torch.utils.data import Dataset
from graph_classifier import GraphClassifier as dgl_model
from evaluator import Evaluator
from trainer import Trainer

from warnings import simplefilter

def collate_dgl(samples):
    # The input `samples` is a list of pairs
    en_graphs_pos, dis_graphs_pos, g_labels_pos, r_labels_pos, en_graphs_negs, dis_graphs_negs, g_labels_negs, r_labels_negs = map(list, zip(*samples))
    batched_en_graph_pos = dgl.batch(en_graphs_pos)
    batched_dis_graph_pos = dgl.batch(dis_graphs_pos)

    en_graphs_neg = [item for sublist in en_graphs_negs for item in sublist]
    dis_graphs_neg = [item for sublist in dis_graphs_negs for item in sublist]
    g_labels_neg = [item for sublist in g_labels_negs for item in sublist]
    r_labels_neg = [item for sublist in r_labels_negs for item in sublist]

    batched_en_graph_neg = dgl.batch(en_graphs_neg)
    batched_dis_graph_neg = dgl.batch(dis_graphs_neg)
    return (batched_en_graph_pos, batched_dis_graph_pos, r_labels_pos), g_labels_pos, (batched_en_graph_neg, batched_dis_graph_neg, r_labels_neg), g_labels_neg

def move_batch_to_device_dgl(batch, device):
    ((en_g_dgl_pos, dis_g_dgl_pos, r_labels_pos), targets_pos, (en_g_dgl_neg, dis_g_dgl_neg, r_labels_neg), targets_neg) = batch

    targets_pos = torch.LongTensor(targets_pos).to(device=device)
    r_labels_pos = torch.LongTensor(r_labels_pos).to(device=device)

    targets_neg = torch.LongTensor(targets_neg).to(device=device)
    r_labels_neg = torch.LongTensor(r_labels_neg).to(device=device)

    en_g_dgl_pos = send_graph_to_device(en_g_dgl_pos, device)
    en_g_dgl_neg = send_graph_to_device(en_g_dgl_neg, device)
    dis_g_dgl_pos = send_graph_to_device(dis_g_dgl_pos, device)
    dis_g_dgl_neg = send_graph_to_device(dis_g_dgl_neg, device)

    return ((en_g_dgl_pos, dis_g_dgl_pos, r_labels_pos), targets_pos, (en_g_dgl_neg, dis_g_dgl_neg, r_labels_neg), targets_neg)

def send_graph_to_device(g, device):
    # nodes
    labels = g.node_attr_schemes()
    for l in labels.keys():
        g.ndata[l] = g.ndata.pop(l).to(device)

    # edges
    labels = g.edge_attr_schemes()
    for l in labels.keys():
        g.edata[l] = g.edata.pop(l).to(device)
    return g

def process_files(files):
    '''
    files: Dictionary map of file paths to read the triplets from.
    '''
    entity2id = {}

    triplets = {}
    ent = 0

    adj_list_dic = {}

    for file_type, file_path in files.items():
        for fpth in file_path:
            data = []
            with open(fpth + '-Fact.txt') as f:
                file_data = [line.split() for line in f.read().split('\n')[:-1]]

            with open(fpth + '-relation2id.txt') as f:
                relation2id = {line.split()[1] : line.split()[0] for line in f.read().split('\n')[:-1]}

            for triplet in file_data:
                if triplet[0] not in entity2id:
                    entity2id[triplet[0]] = ent
                    ent += 1
                if triplet[2] not in entity2id:
                    entity2id[triplet[2]] = ent
                    ent += 1

                # Save the triplets corresponding to only the known relations
                if triplet[1] in relation2id:
                    data.append([entity2id[triplet[0]], entity2id[triplet[2]], int(relation2id[triplet[1]])])

            triplets[file_type] = np.array(data)

            adj_list = []
            for i in range(len(relation2id)):
                idx = np.argwhere(np.array(data)[:, 2] == i)
                adj_list.append(ssp.csc_matrix((np.ones(len(idx), dtype=np.uint8), (
                np.array(data)[:, 0][idx].squeeze(1), np.array(data)[:, 1][idx].squeeze(1))),
                                           shape=(len(entity2id), len(entity2id))))
            adj_list_dic.setdefault(file_type, adj_list)

    id2entity = {v: k for k, v in entity2id.items()}
    id2relation = {v: k for k, v in relation2id.items()}

    return adj_list_dic, triplets, entity2id, relation2id, id2entity, id2relation

def get_edge_count(adj_list):
    count = []
    for adj in adj_list:
        count.append(len(adj.tocoo().row.tolist()))
    return np.array(count)

def sample_neg(adj_list, edges, num_neg_samples_per_link=1, max_size=1000000, constrained_neg_prob=0):
    pos_edges = edges
    neg_edges = []

    # if max_size is set, randomly sample train links
    if max_size < len(pos_edges):
        perm = np.random.permutation(len(pos_edges))[:max_size]
        pos_edges = pos_edges[perm]

    # sample negative links for train/test
    n, r = adj_list[0].shape[0], len(adj_list)

    # distribution of edges across reelations
    theta = 0.001
    edge_count = get_edge_count(adj_list)
    rel_dist = np.zeros(edge_count.shape)
    idx = np.nonzero(edge_count)
    rel_dist[idx] = softmax(theta * edge_count[idx])

    # possible head and tails for each relation
    valid_heads = [adj.tocoo().row.tolist() for adj in adj_list]
    valid_tails = [adj.tocoo().col.tolist() for adj in adj_list]

    pbar = tqdm(total=len(pos_edges))
    while len(neg_edges) < num_neg_samples_per_link * len(pos_edges):
        neg_head, neg_tail, rel = pos_edges[pbar.n % len(pos_edges)][0], pos_edges[pbar.n % len(pos_edges)][1], pos_edges[pbar.n % len(pos_edges)][2]
        if np.random.uniform() < constrained_neg_prob:
            if np.random.uniform() < 0.5:
                neg_head = np.random.choice(valid_heads[rel])
            else:
                neg_tail = np.random.choice(valid_tails[rel])
        else:
            if np.random.uniform() < 0.5:
                neg_head = np.random.choice(n)
            else:
                neg_tail = np.random.choice(n)

        if neg_head != neg_tail and adj_list[rel][neg_head, neg_tail] == 0:
            neg_edges.append([neg_head, neg_tail, rel])
            pbar.update(1)

    pbar.close()

    neg_edges = np.array(neg_edges)
    return pos_edges, neg_edges

def incidence_matrix(adj_list):
    '''
    adj_list: List of sparse adjacency matrices
    '''

    rows, cols, dats = [], [], []
    dim = adj_list[0].shape
    for adj in adj_list:
        adjcoo = adj.tocoo()
        rows += adjcoo.row.tolist()
        cols += adjcoo.col.tolist()
        dats += adjcoo.data.tolist()
    row = np.array(rows)
    col = np.array(cols)
    data = np.array(dats)
    return ssp.csc_matrix((data, (row, col)), shape=dim)

def _sp_row_vec_from_idx_list(idx_list, dim):
    """Create sparse vector of dimensionality dim from a list of indices."""
    shape = (1, dim)
    data = np.ones(len(idx_list))
    row_ind = np.zeros(len(idx_list))
    col_ind = list(idx_list)
    return ssp.csr_matrix((data, (row_ind, col_ind)), shape=shape)

def _get_neighbors(adj, nodes):
    """Takes a set of nodes and a graph adjacency matrix and returns a set of neighbors.
    Directly copied from dgl.contrib.data.knowledge_graph"""
    sp_nodes = _sp_row_vec_from_idx_list(list(nodes), adj.shape[1])
    sp_neighbors = sp_nodes.dot(adj)
    neighbors = set(ssp.find(sp_neighbors)[1])  # convert to set of indices
    return neighbors

def _bfs_relational(adj, roots, max_nodes_per_hop=None):
    """
    BFS for graphs.
    Modified from dgl.contrib.data.knowledge_graph to accomodate node sampling
    """
    visited = set()
    current_lvl = set(roots)

    next_lvl = set()

    while current_lvl:

        for v in current_lvl:
            visited.add(v)

        next_lvl = _get_neighbors(adj, current_lvl)
        next_lvl -= visited  # set difference

        if max_nodes_per_hop and max_nodes_per_hop < len(next_lvl):
            next_lvl = set(random.sample(next_lvl, max_nodes_per_hop))

        yield next_lvl

        current_lvl = set.union(next_lvl)

def get_neighbor_nodes(roots, adj, h=1, max_nodes_per_hop=None):
    bfs_generator = _bfs_relational(adj, roots, max_nodes_per_hop)
    lvls = list()
    for _ in range(h):
        try:
            lvls.append(next(bfs_generator))
        except StopIteration:
            pass
    return set().union(*lvls)

def remove_nodes(A_incidence, nodes):
    idxs_wo_nodes = list(set(range(A_incidence.shape[1])) - set(nodes))
    return A_incidence[idxs_wo_nodes, :][:, idxs_wo_nodes]

def node_label(subgraph, max_distance=1, enclosing_flag=False):
    # implementation of the node labeling scheme described in the paper
    roots = [0, 1]
    sgs_single_root = [remove_nodes(subgraph, [root]) for root in roots]
    dist_to_roots = [np.clip(ssp.csgraph.dijkstra(sg, indices=[0], directed=False, unweighted=True, limit=1e6)[:, 1:], 0, 1e7) for r, sg in enumerate(sgs_single_root)]
    dist_to_roots = np.array(list(zip(dist_to_roots[0][0], dist_to_roots[1][0])), dtype=int)

    target_node_labels = np.array([[0, 1], [1, 0]])
    labels = np.concatenate((target_node_labels, dist_to_roots)) if dist_to_roots.size else target_node_labels
    # print(dist_to_roots)
    if enclosing_flag:

        enclosing_subgraph_nodes = np.where(np.max(labels, axis=1) <= max_distance)[0]
    else:
        # enclosing_subgraph_nodes = np.where(np.max(labels, axis=1) < 1e6)[0]
        # process the unconnected node (neg samples)
        indices_dim0, indices_dim1 = np.where(labels == 1e7)

        indices_dim1_convert = indices_dim1 + 1
        indices_dim1_convert[indices_dim1_convert == 2] = 0
        new_indices = [indices_dim0.tolist(), indices_dim1_convert.tolist()]
        ori_indices = [indices_dim0.tolist(), indices_dim1.tolist()]

        values = labels[tuple(new_indices)] + 1
        labels[tuple(ori_indices)] = values
        # process the unconnected node (neg samples)

        # print(labels)
        enclosing_subgraph_nodes = np.where(np.max(labels, axis=1) <= max_distance)[0]

    return labels, enclosing_subgraph_nodes

def subgraph_extraction_labeling(ind, rel, A_list, h=1, enclosing_sub_graph=False, max_nodes_per_hop=None, max_node_label_value=None):
    # extract the h-hop enclosing subgraphs around link 'ind'
    A_incidence = incidence_matrix(A_list)
    A_incidence += A_incidence.T

    root1_nei = get_neighbor_nodes(set([ind[0]]), A_incidence, h, max_nodes_per_hop)
    root2_nei = get_neighbor_nodes(set([ind[1]]), A_incidence, h, max_nodes_per_hop)

    subgraph_nei_nodes_int = root1_nei.intersection(root2_nei)
    subgraph_nei_nodes_un = root1_nei.union(root2_nei)

    # Extract subgraph | Roots being in the front is essential for labelling and the model to work properly.
    enclosing_subgraph_nodes = list(ind) + list(subgraph_nei_nodes_int)
    disclosing_subgraph_nodes = list(ind) + list(subgraph_nei_nodes_un)


    enclosing_subgraph = [adj[enclosing_subgraph_nodes, :][:, enclosing_subgraph_nodes] for adj in A_list]
    disclosing_subgraph = [adj[disclosing_subgraph_nodes, :][:, disclosing_subgraph_nodes] for adj in A_list]

    enclosing_labels, enclosing_subgraph_nodes_labeled = node_label(incidence_matrix(enclosing_subgraph), max_distance=h, enclosing_flag=True)
    disclosing_labels, disclosing_subgraph_nodes_labeled = node_label(incidence_matrix(disclosing_subgraph), max_distance=h, enclosing_flag=False)

    pruned_enclosing_subgraph_nodes = np.array(enclosing_subgraph_nodes)[enclosing_subgraph_nodes_labeled].tolist()
    pruned_enclosing_labels = enclosing_labels[enclosing_subgraph_nodes_labeled]

    pruned_disclosing_subgraph_nodes = np.array(disclosing_subgraph_nodes)[disclosing_subgraph_nodes_labeled].tolist()
    pruned_disclosing_labels = disclosing_labels[disclosing_subgraph_nodes_labeled]


    if max_node_label_value is not None:
        pruned_enclosing_labels = np.array([np.minimum(label, max_node_label_value).tolist() for label in pruned_enclosing_labels])
        pruned_disclosing_labels = np.array([np.minimum(label, max_node_label_value).tolist() for label in pruned_disclosing_labels])

    return pruned_enclosing_subgraph_nodes, pruned_enclosing_labels, pruned_disclosing_subgraph_nodes, pruned_disclosing_labels

def serialize(data):
    data_tuple = tuple(data.values())
    return pickle.dumps(data_tuple)

def get_average_subgraph_size(sample_size, links, A, params):
    total_size = 0
    for (n1, n2, r_label) in links[np.random.choice(len(links), sample_size)]:
        en_nodes, en_n_labels, dis_nodes, dis_n_labels = subgraph_extraction_labeling((n1, n2), r_label, A, params.hop, params.enclosing_sub_graph, params.max_nodes_per_hop)
        datum = {'en_nodes': en_nodes, 'r_label': r_label, 'g_label': 0, 'en_n_labels': en_n_labels, 'dis_nodes':dis_nodes, 'dis_n_labels':dis_n_labels}
        total_size += len(serialize(datum))
        # print(total_size)
    return total_size / sample_size

def intialize_worker(A, params, max_label_value):
    global A_, params_, max_label_value_
    A_, params_, max_label_value_ = A, params, max_label_value

def extract_save_subgraph(args_):
    idx, (n1, n2, r_label), g_label = args_
    en_nodes, en_n_labels, dis_nodes, dis_n_labels = subgraph_extraction_labeling((n1, n2), r_label, A_, params_.hop, params_.enclosing_sub_graph, params_.max_nodes_per_hop)

    # max_label_value_ is to set the maximum possible value of node label while doing double-radius labelling.
    if max_label_value_ is not None:
        en_n_labels = np.array([np.minimum(label, max_label_value_).tolist() for label in en_n_labels])
        dis_n_labels = np.array([np.minimum(label, max_label_value_).tolist() for label in dis_n_labels])

    datum = {'en_nodes': en_nodes, 'r_label': r_label, 'g_label': g_label, 'en_n_labels': en_n_labels, 'dis_nodes':dis_nodes, 'dis_n_labels':dis_n_labels}
    str_id = '{:08}'.format(idx).encode('ascii')

    return (str_id, datum)

def links2subgraphs(A, graphs, params, max_label_value=None):
    '''
    extract enclosing subgraphs, write map mode + named dbs
    '''
    max_n_label = {'value': np.array([0, 0])}
    subgraph_sizes = []
    enc_ratios = []
    num_pruned_nodes = []

    BYTES_PER_DATUM = get_average_subgraph_size(100, list(graphs.values())[0]['pos'], list(A.values())[0], params) * 10
    links_length = 0
    for split_name, split in graphs.items():
        links_length += (len(split['pos']) + len(split['neg'])) * 2
    map_size = links_length * BYTES_PER_DATUM

    env = lmdb.open(params.db_path, map_size=map_size, max_dbs=20)

    def extraction_helper(Al, links, g_labels, split_env):

        with env.begin(write=True, db=split_env) as txn:
            txn.put('num_graphs'.encode(), (len(links)).to_bytes(int.bit_length(len(links)), byteorder='little'))

        with mp.Pool(processes=None, initializer=intialize_worker, initargs=(Al, params, max_label_value)) as p:
            args_ = zip(range(len(links)), links, g_labels)
            for (str_id, datum) in tqdm(p.imap(extract_save_subgraph, args_), total=len(links)):
                # print(datum)
                max_n_label['value'] = np.maximum(np.max(datum['en_n_labels'], axis=0), max_n_label['value'])
                # subgraph_sizes.append(datum['subgraph_size'])
                # enc_ratios.append(datum['enc_ratio'])
                # num_pruned_nodes.append(datum['num_pruned_nodes'])

                with env.begin(write=True, db=split_env) as txn:
                    txn.put(str_id, serialize(datum))

    for split_name, split in graphs.items():
        print(f"Extracting enclosing subgraphs for positive links in {split_name} set")
        labels = np.ones(len(split['pos']))
        db_name_pos = split_name + '_pos'
        split_env = env.open_db(db_name_pos.encode())
        extraction_helper(A[split_name], split['pos'], labels, split_env)

        print(f"Extracting enclosing subgraphs for negative links in {split_name} set")
        labels = np.zeros(len(split['neg']))
        db_name_neg = split_name + '_neg'
        split_env = env.open_db(db_name_neg.encode())
        extraction_helper(A[split_name], split['neg'], labels, split_env)

    max_n_label['value'] = max_label_value if max_label_value is not None else max_n_label['value']

    with env.begin(write=True) as txn:
        bit_len_label_sub = int.bit_length(int(max_n_label['value'][0]))
        bit_len_label_obj = int.bit_length(int(max_n_label['value'][1]))
        txn.put('max_n_label_sub'.encode(), (int(max_n_label['value'][0])).to_bytes(bit_len_label_sub, byteorder='little'))
        txn.put('max_n_label_obj'.encode(), (int(max_n_label['value'][1])).to_bytes(bit_len_label_obj, byteorder='little'))

def generate_subgraph_datasets(params, max_label_value=None):

    adj_list, triplets, entity2id, relation2id, id2entity, id2relation = process_files(params.file_paths)

    # plot_rel_dist(adj_list, os.path.join(params.main_dir, f'data/{params.dataset}/rel_dist.png'))

    graphs = {}

    for file_type, _ in params.file_paths.items():
        graphs[file_type] = {'triplets': triplets[file_type], 'max_size': params.max_links}

    for split_name, split in graphs.items():
        print(f"Sampling negative links for {split_name}")
        split['pos'], split['neg'] = sample_neg(adj_list[split_name], split['triplets'], params.num_neg_samples_per_link, max_size=split['max_size'], constrained_neg_prob=params.constrained_neg_prob)

    links2subgraphs(adj_list, graphs, params, max_label_value)

def ssp_multigraph_to_dgl(graph, n_feats=None):
    """
    Converting ssp multigraph (i.e. list of adjs) to dgl multigraph.
    """

    g_nx = nx.MultiDiGraph()
    g_nx.add_nodes_from(list(range(graph[0].shape[0])))
    # Add edges
    for rel, adj in enumerate(graph):
        # Convert adjacency matrix to tuples for nx0
        nx_triplets = []
        for src, dst in list(zip(adj.tocoo().row, adj.tocoo().col)):
            nx_triplets.append((src, dst, {'type': rel}))
        g_nx.add_edges_from(nx_triplets)

    # make dgl graph
    g_dgl = dgl.DGLGraph(multigraph=True)
    g_dgl.from_networkx(g_nx, edge_attrs=['type'])
    # add node features
    if n_feats is not None:
        g_dgl.ndata['feat'] = torch.tensor(n_feats)

    return g_dgl

def deserialize(data):
    data_tuple = pickle.loads(data)
    # keys = ('nodes', 'r_label', 'g_label', 'n_label')
    keys = ('en_nodes', 'r_label', 'g_label', 'en_n_labels', 'dis_nodes', 'dis_n_labels')

    return dict(zip(keys, data_tuple))

class SubgraphDataset(Dataset):
    """Extracted, labeled, subgraph dataset -- DGL Only"""

    def __init__(self, db_path, db_name_pos, db_name_neg, raw_data_paths, add_traspose_rels=False, num_neg_samples_per_link=1):

        self.main_env = lmdb.open(db_path, readonly=True, max_dbs=5, lock=False)
        self.db_pos = self.main_env.open_db(db_name_pos.encode())
        self.db_neg = self.main_env.open_db(db_name_neg.encode())
        self.num_neg_samples_per_link = num_neg_samples_per_link

        ssp_graph, __, __, __, id2entity, id2relation = process_files(raw_data_paths)
        ssp_graph = ssp_graph[db_name_pos.split('_')[0]]
        self.num_rels = len(ssp_graph)

        # Add transpose matrices to handle both directions of relations.
        if add_traspose_rels:
            ssp_graph_t = [adj.T for adj in ssp_graph]
            ssp_graph += ssp_graph_t

        # the effective number of relations after adding symmetric adjacency matrices and/or self connections
        self.aug_num_rels = len(ssp_graph)
        self.graph = ssp_multigraph_to_dgl(ssp_graph)
        self.ssp_graph = ssp_graph


        self.max_n_label = np.array([0, 0])
        with self.main_env.begin() as txn:
            self.max_n_label[0] = int.from_bytes(txn.get('max_n_label_sub'.encode()), byteorder='little')
            self.max_n_label[1] = int.from_bytes(txn.get('max_n_label_obj'.encode()), byteorder='little')

            # self.avg_subgraph_size = struct.unpack('f', txn.get('avg_subgraph_size'.encode()))
            # self.min_subgraph_size = struct.unpack('f', txn.get('min_subgraph_size'.encode()))
            # self.max_subgraph_size = struct.unpack('f', txn.get('max_subgraph_size'.encode()))
            # self.std_subgraph_size = struct.unpack('f', txn.get('std_subgraph_size'.encode()))
            #
            # self.avg_enc_ratio = struct.unpack('f', txn.get('avg_enc_ratio'.encode()))
            # self.min_enc_ratio = struct.unpack('f', txn.get('min_enc_ratio'.encode()))
            # self.max_enc_ratio = struct.unpack('f', txn.get('max_enc_ratio'.encode()))
            # self.std_enc_ratio = struct.unpack('f', txn.get('std_enc_ratio'.encode()))
            #
            # self.avg_num_pruned_nodes = struct.unpack('f', txn.get('avg_num_pruned_nodes'.encode()))
            # self.min_num_pruned_nodes = struct.unpack('f', txn.get('min_num_pruned_nodes'.encode()))
            # self.max_num_pruned_nodes = struct.unpack('f', txn.get('max_num_pruned_nodes'.encode()))
            # self.std_num_pruned_nodes = struct.unpack('f', txn.get('std_num_pruned_nodes'.encode()))

        print(f"Max distance from sub : {self.max_n_label[0]}, Max distance from obj : {self.max_n_label[1]}")


        with self.main_env.begin(db=self.db_pos) as txn:
            self.num_graphs_pos = int.from_bytes(txn.get('num_graphs'.encode()), byteorder='little')
        with self.main_env.begin(db=self.db_neg) as txn:
            self.num_graphs_neg = int.from_bytes(txn.get('num_graphs'.encode()), byteorder='little')

        self.__getitem__(0)

    def __getitem__(self, index):
        with self.main_env.begin(db=self.db_pos) as txn:
            str_id = '{:08}'.format(index).encode('ascii')
            en_nodes_pos, r_label_pos, g_label_pos, en_n_labels_pos, dis_nodes_pos, dis_n_labels_pos = deserialize(txn.get(str_id)).values()
            en_subgraph_pos = self._prepare_subgraphs(en_nodes_pos, r_label_pos, en_n_labels_pos)
            dis_subgraph_pos = self._prepare_subgraphs(dis_nodes_pos, r_label_pos, dis_n_labels_pos)
        en_subgraphs_neg = []
        dis_subgraphs_neg = []
        r_labels_neg = []
        g_labels_neg = []
        with self.main_env.begin(db=self.db_neg) as txn:
            for i in range(self.num_neg_samples_per_link):
                str_id = '{:08}'.format(index + i * (self.num_graphs_pos)).encode('ascii')
                en_nodes_neg, r_label_neg, g_label_neg, en_n_labels_neg, dis_nodes_neg, dis_n_labels_neg = deserialize(txn.get(str_id)).values()
                en_subgraphs_neg.append(self._prepare_subgraphs(en_nodes_neg, r_label_neg, en_n_labels_neg))
                dis_subgraphs_neg.append(self._prepare_subgraphs(dis_nodes_neg, r_label_neg, dis_n_labels_neg))
                r_labels_neg.append(r_label_neg)
                g_labels_neg.append(g_label_neg)

        return en_subgraph_pos, dis_subgraph_pos, g_label_pos, r_label_pos, en_subgraphs_neg, dis_subgraphs_neg, g_labels_neg, r_labels_neg

    def __len__(self):
        return self.num_graphs_pos

    def _prepare_subgraphs(self, nodes, r_label, n_labels):
        subgraph = dgl.DGLGraph(self.graph.subgraph(nodes))
        subgraph.edata['type'] = self.graph.edata['type'][self.graph.subgraph(nodes).parent_eid]
        subgraph.edata['label'] = torch.tensor(r_label * np.ones(subgraph.edata['type'].shape), dtype=torch.long)

        edges_btw_roots = subgraph.edge_id(0, 1)
        rel_link = np.nonzero(subgraph.edata['type'][edges_btw_roots] == r_label)

        if rel_link.squeeze().nelement() == 0:
            subgraph.add_edge(0, 1)
            subgraph.edata['type'][-1] = torch.tensor(r_label).type(torch.LongTensor)
            subgraph.edata['label'][-1] = torch.tensor(r_label).type(torch.LongTensor)
            e_ids = np.zeros(subgraph.number_of_edges())
            e_ids[-1] = 1  # target edge
        else:
            e_ids = np.zeros(subgraph.number_of_edges())
            e_ids[edges_btw_roots] = 1  # target edge

        subgraph.edata['id'] = torch.FloatTensor(e_ids)
        subgraph = self._prepare_features_new(subgraph, n_labels)


        return subgraph

    def _prepare_features(self, subgraph, n_labels, n_feats=None):
        # One hot encode the node label feature and concat to n_featsure
        n_nodes = subgraph.number_of_nodes()
        label_feats = np.zeros((n_nodes, self.max_n_label[0] + 1))
        label_feats[np.arange(n_nodes), n_labels] = 1
        label_feats[np.arange(n_nodes), self.max_n_label[0] + 1 + n_labels[:, 1]] = 1
        n_feats = np.concatenate((label_feats, n_feats), axis=1) if n_feats else label_feats
        subgraph.ndata['feat'] = torch.FloatTensor(n_feats)
        self.n_feat_dim = n_feats.shape[1]  # Find cleaner way to do this -- i.e. set the n_feat_dim
        return subgraph

    def _prepare_features_new(self, subgraph, n_labels):
        # One hot encode the node label feature and concat to n_featsure
        n_nodes = subgraph.number_of_nodes()
        label_feats = np.zeros((n_nodes, self.max_n_label[0] + 1 + self.max_n_label[1] + 1))
        label_feats[np.arange(n_nodes), n_labels[:, 0]] = 1
        label_feats[np.arange(n_nodes), self.max_n_label[0] + 1 + n_labels[:, 1]] = 1

        n_feats = label_feats
        subgraph.ndata['feat'] = torch.FloatTensor(n_feats)

        head_id = np.argwhere([label[0] == 0 and label[1] == 1 for label in n_labels])
        tail_id = np.argwhere([label[0] == 1 and label[1] == 0 for label in n_labels])
        n_ids = np.zeros(n_nodes)
        n_ids[head_id] = 1  # head
        n_ids[tail_id] = 2  # tail
        subgraph.ndata['id'] = torch.FloatTensor(n_ids)

        self.n_feat_dim = n_feats.shape[1]  # Find cleaner way to do this -- i.e. set the n_feat_dim
        return subgraph

def main(params):
    simplefilter(action='ignore', category=UserWarning)
    simplefilter(action='ignore', category=ssp.SparseEfficiencyWarning)

    params.db_path = os.path.join(params.main_dir, f'task/subgraphs_{params.model}_neg_{params.num_neg_samples_per_link}_hop_{params.hop}')

    if os.path.isdir(params.db_path):
        shutil.rmtree(params.db_path)
    generate_subgraph_datasets(params)
    for file_type, _ in params.file_paths.items():
        params.curr_model = file_type
        train = SubgraphDataset(params.db_path, file_type + '_pos', file_type + '_neg', params.file_paths,
                                add_traspose_rels=False,
                                num_neg_samples_per_link=params.num_neg_samples_per_link)

        params.num_rels = train.num_rels
        params.aug_num_rels = train.aug_num_rels
        params.inp_dim = train.n_feat_dim

        # Log the max label value to save it in the model. This will be used to cap the labels generated on test set.
        params.max_label_value = train.max_n_label

        load_model = params.load_model
        '''
            relation2id: the relation to id mapping, this is stored in the model and used when testing
            model: the type of model to initialize/load
            load_model: flag which decide to initialize the model or load a saved model
            '''
        if load_model and os.path.exists(os.path.join(params.exp_dir, 'best_graph_classifier.pth')):
            print('Loading existing model from %s' % os.path.join(params.exp_dir, 'best_graph_classifier.pth'))
            graph_classifier = torch.load(os.path.join(params.exp_dir, 'best_graph_classifier.pth')).to(
                device=params.device)
        else:
            relation2id_path = os.path.join(params.file_paths[file_type][0] + '-relation2id.txt')
            with open(relation2id_path) as f:
                relation2id = {line.split()[1] : line.split()[0] for line in f.read().split('\n')[:-1]}

            print('No existing model found. Initializing new model..')
            graph_classifier = dgl_model(params, relation2id).to(device=params.device)

        print(f"Device: {params.device}")
        print(f"Current running dataset: {params.curr_model}")
        print(f"Input dim : {params.inp_dim}, # Relations : {params.num_rels}, # Augmented relations : {params.aug_num_rels}")

        valid_evaluator = Evaluator(params, graph_classifier, train)
        trainer = Trainer(params, graph_classifier, train, valid_evaluator)

        print('Starting training with full batch...')

        trainer.train()