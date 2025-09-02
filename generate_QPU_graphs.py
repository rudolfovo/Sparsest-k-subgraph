import numpy as np
from algorithms import greedy
import joblib
import os
import networkx as nx
import dwave_networkx as dnx
import ast


def load_qpu_graph(qubits_file, couplers_file):
    with open(qubits_file, 'r') as f:
        data_qubits = f.readlines()

    full_str = ''
    for i in range(len(data_qubits)):
        full_str += data_qubits[i]

    full_str = full_str.replace('\n','')
    qpu_qubits = ast.literal_eval(full_str)

    with open(couplers_file, 'r') as f:
        data_couplers = f.readlines()

    full_str = ''
    for i in range(len(data_couplers)):
        full_str += data_couplers[i]

    full_str = full_str.replace('\n','')
    qpu_edges = ast.literal_eval(full_str)

    qpu_graph = dnx.zephyr_graph(m=12, node_list=qpu_qubits, edge_list=qpu_edges)
    
    return qpu_graph


if __name__ == '__main__':

    qubits_file = "QPU_properties/Advantage2_system_1_4_qubits.txt"
    couplers_file = "QPU_properties/Advantage2_system_1_4_couplers.txt"

    qpu_graph = load_qpu_graph(qubits_file=qubits_file, couplers_file=couplers_file)
    qpu_graph_complement = nx.complement(qpu_graph)

    ks = [100*i for i in range(1,11)] + [500*i for i in range(3,7)]
    ks = [1000]

    foldername = "QPU_graphs2"
    os.makedirs(foldername, exist_ok=True)

    for k in ks:
        #    print(f"Processing for {k = }")
        G, _, _ =  greedy(qpu_graph_complement, k)
        G = nx.complement(G)
        # print(G.number_of_nodes(), G.number_of_edges())
        zg = dnx.zephyr_graph(m=12, node_list=G.nodes, edge_list=G.edges)
        
        filename = f"QPU_graph_{k}.pkl"

        with open(os.path.join(foldername,filename), 'wb') as f:
            joblib.dump(zg,f)