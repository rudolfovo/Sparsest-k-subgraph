import minorminer
import minorminer.busclique
import dwave_networkx as dnx
import ast
import os
import json
import networkx as nx
from algorithms import get_A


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


def get_clique_embedding(n, qpu_graph):
    emb_clique_qpu = minorminer.busclique.find_clique_embedding(n, qpu_graph)

    # Embedding from find_clique_embedding is stored in tuples. Converting them to list
    for i in emb_clique_qpu:
        emb_clique_qpu[i] = list(emb_clique_qpu[i])

    return emb_clique_qpu

    


if __name__ == '__main__':

    qubits_file = "QPU_properties/Advantage2_system_1_3_qubits.txt"
    couplers_file = "QPU_properties/Advantage2_system_1_3_couplers.txt"
    embedding_folder = "Embedding_ER_Advantage2"
    os.makedirs(embedding_folder,exist_ok=True)

    qpu_graph = load_qpu_graph(qubits_file=qubits_file, couplers_file=couplers_file)
    

    # Getting clique embeddings

    clique_folder = f"{embedding_folder}/cliques"
    os.makedirs(clique_folder, exist_ok=True)

    for n in [40,80,100]:
        emb_clique_qpu = get_clique_embedding(n, qpu_graph)

        with open(f"{clique_folder}/embedding_clique_{n}.json",'w') as f:
            json.dump(emb_clique_qpu,f)
    


    # Getting embeddings for the ER graphs

    for size in [40,80,100,120,140,160]:
        # print(size)
        files_folder = f"ER_graphs/k-cluster_{size}"
        instances = os.listdir(files_folder)
        instances = sorted([file for file in instances if ".dat" in file])

        size_folder = f"{embedding_folder}/{size}"
        os.makedirs(size_folder, exist_ok=True)

        for instance in instances:
            instance_name = instance.replace(".dat","")
            A_raw, A, k = get_A(f"{files_folder}/{instance}")
            g = nx.from_numpy_array(A)                
            g_complement = nx.complement(g)
            embedding = minorminer.find_embedding(S=g_complement, T=qpu_graph)
               
            with open(f"{size_folder}/{instance_name}.json", 'w') as f:
                json.dump(embedding,f) 
    
    
    
    
