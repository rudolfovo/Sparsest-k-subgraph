# Solving the Sparsest $k$-subgraph problem

This project explores QUBO approaches for sparsest-k-subgraph problem.
---

## Project Structure
Python verison >= 3.12

### Data Files and Folders
- **`ER_graphs/`** – Erdos Renyi Benchmark datasets for densest-k-subgraph  
- **`ER_results/`** – Results of ER graphs 
- **`ER_dks_exact_solutions.json`** – Contains the optimum densest-k-subgraph values  
- **`QPU_graphs/`** – Generated Zephyr topology graphs   
- **`QPU_results/`** – Results of QPU graphs
- **`true_mis_QPU_graphs.json`** – Contains the maximum independent set number of QPU graphs  
- **`true_sks_QPU_graphs.json`** – Contains the SkS number of QPU graphs for $k = \alpha + 1$  
- **`All_outputs_biqbin/`** – Results for selected ER instances with the exact (BiqBin) solver for QP and ALM approaches
- **`Embedding_ER_Advantage2/`** – Embeddings of the ER instances on Zephyr topology graphs.
- **`QPU_properties/`** – Contains the qubits and the couplers of the D-Wave Advantage2 processor (Zephyr topology)
- **`Figs/`** – Figures generated during analysis  
- **`bipartite_QPU_exact_data_for_LR.pkl`** – Contains the generated bipartite graphs, QPU graphs, and its optimum MIS ($\alpha$), $\text{diff}_{\alpha+1}$ and $\text{diff}_{\alpha+2}$ for the LR approach.

---

### Code Files
- **`algorithms.py`** – Contains the algorithms for all the iterative methods. This code is written by Roman Kužel. (email: roman.kuzel@rudolfovo.eu)
- **`generate_QPU_graphs.py`** - Generate the Zephyr topology graphs
- **`get_embedding_ER_graphs.py`**  Getting the embeddings (clique embeddings for non-zero quadratic terms and standard embeddings for zero quadratic terms) for the ER graphs. 
- **`run_experiment_new_topology_QPU_graphs.py`** – Computing the solutions with the iterative methods for QPU graphs
- **`run_experiment_new_topology_ER_graphs.py`** – Computing the solutions with the iterative methods for ER graphs

---

### Analysis Files
- **`analysis_ER_graphs_iterative.ipynb`** – Analysis of the iterative methods for the ER graphs
- **`analysis_QPU_graphs_iterative.ipynb`** – Analysis of the iterative methods for the QPU graphs
- **`analysis_exact_QP_ALM_biqbin.ipynb`** – Analysis of the exact solutions for QP and ALM approaches obtained from the BiqBin solver.
- **`for_exact_LR.ipynb`** – Contains the code to compute the exact solutions for the LR approach.   


## Notes

1. The results of ER graphs from the D-Wave QPU is with Advantage2 processor system 1.3  
2. The results of QPU graphs from the D-Wave QPU is with Advantage2 processor system 1.4  
3. The iterative methods are defined in algorithms.py. Their names corresponds as:
    - AugumentedLagrangian: Augmented Lagrangian Iterative Algorithm (ALIA)
    - Linear: Lagrangian Relaxation Iterative Algorithm (LRIA)
    - QuadraticPenalty: Quadratic Penalty Iterative Algorithm (QPIA)
4. The graphs in QPU_graphs are stored in .pkl format. These are Networkx graphs.
5. The Latex tables are constructed in the analysis files. Latex table for exact LR approach is constructed in the "for_exact_LR.ipynb" file.
6. The figures are generated in the analysis files.
