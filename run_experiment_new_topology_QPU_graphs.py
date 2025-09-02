import logging
from algorithms import logger, get_A, greedy, Algorithm, Linear, \
                       AugumentedLagrangian, Sampler, Result, relabel_subgraph_nodes, \
                       MaxIndependentSet, DidNotConverge, QuadraticPenalty

import minorminer
import numpy as np
import dimod
from dwave.system import DWaveSampler, EmbeddingComposite,FixedEmbeddingComposite
import neal

import pandas as pd
import networkx as nx
from termcolor import colored
import os
import joblib
import json

class AlgorithmWithFirstIteration(Algorithm):
    
    def __init__(self, *args, **kwargs):
        self.iteration_info = []
        self.first_iteration = True
        super().__init__(*args, **kwargs)

    
    def add_iter_info(self, computed_cardinality, sampler_response, lambdai, mui):
        self.iteration_info.append({
            'computed_cardinality': computed_cardinality,
            'sampler_response': sampler_response,
            'lambda': lambdai,
            'mu': mui,
        })

    
    def compute(self) -> Result:
        while self.computed_cardinality != self.k and self.update_lambda_mu(self.computed_cardinality):
            Q = self.qubo.update(l=self.lambdai, mu=self.mui, k=self.k)
            sampler_response = self.method.compute(Q)
            self.computed_cardinality = sampler_response['cardinality']

            self.print_debug(f'k = {self.k}, computed_k = {self.computed_cardinality}, lam = {self.lambdai}, mu = {self.mui}')

            if self.first_iteration:
                self.add_iter_info(computed_cardinality=self.computed_cardinality, sampler_response=sampler_response, lambdai=self.lambdai, mui=self.mui)
                self.first_iteration = False

            if (self.best_computed_cardinality is None) and (self.computed_cardinality >= self.k):
                self.best_computed_cardinality = self.computed_cardinality
                self.best_computed_cardinality_x = sampler_response['x']
                self.best_sampler_response = sampler_response

            if (self.computed_cardinality >= self.k) and (self.computed_cardinality < self.best_computed_cardinality):
                self.best_computed_cardinality = self.computed_cardinality
                self.best_computed_cardinality_x = sampler_response['x']
                self.best_sampler_response = sampler_response

        if self.best_computed_cardinality is None:
            raise DidNotConverge(self.did_not_converge_message())

        g = nx.induced_subgraph(self.g, np.argwhere(self.best_computed_cardinality_x == 1).flatten()).copy()

        return self.result(sampler_response=self.best_sampler_response, g=g, algorithm=str(self))

    def summary(self) -> dict:
        summary = super().summary()
        summary['iteration_info'] = self.iteration_info
        return summary
        
#------------------------------------------------------------------------------------


#-------------Below classes works on SimulatedAnnealingSampler---------------

class AlgoLinear(Linear, AlgorithmWithFirstIteration):
    def __init__(self, g, k, initial_lambda, method = Sampler(neal.SimulatedAnnealingSampler(), num_reads=10)):
        super().__init__(
            g=g, k=k,
            method=method,
            result=Result,
            initial_lambda=initial_lambda, lambda_max_iterations=100,
            lambda_step=0.1
        )


class AlgoAugementedLagrangian(AugumentedLagrangian, AlgorithmWithFirstIteration):
    def __init__(self, g, k, initial_lambda, method = Sampler(neal.SimulatedAnnealingSampler(), num_reads=10)):
        super().__init__(
            g=g, k=k,
            method=method,
            result=Result,
            initial_lambda=initial_lambda, initial_mu=0.1, step=1.1, max_iterations=100
        )


class AlgoMaxIndependentSet(MaxIndependentSet):
    def __init__(self, g, method = Sampler(neal.SimulatedAnnealingSampler(), num_reads=10)):
        super().__init__(
            g=g,
            method=method,
            result=Result,
            lambda_max_iterations=10
        )


class AlgoQuadraticPenalty(QuadraticPenalty, AlgorithmWithFirstIteration):
    def __init__(self, g, k, initial_mu, step=1, mu_max_iterations=100,  method = Sampler(neal.SimulatedAnnealingSampler(), num_reads=100)):
        super().__init__(g=g, k=k, initial_mu=initial_mu, 
                         step=step, 
                         mu_max_iterations=mu_max_iterations,
                         method = method)


#-------------Below classes works on FixedEmbeddingComposite-----------------------------------------

class EmbeddingGetter:

    def __init__(self, primary_embedding_file: str, secondary_embedding_file: str = None):
        
        self._primary_emb = self._load_embedding(primary_embedding_file)
        self._secondary_emb = self._load_embedding(secondary_embedding_file) if secondary_embedding_file is not None else None
    
    def _load_embedding(self, path: str):
        try:
            with open(path, 'r') as f:
                embedding_data = json.load(f)
            embedding_data = {
            int(k): v if isinstance(v, list) else [v]
            for k, v in embedding_data.items()
        } 
        except:
            embedding_data = {}
        return embedding_data

    def primary_embedding(self):
        return self._primary_emb
    
    def secondary_embedding(self):
        return self._secondary_emb

    def summary(self):
        return {
            "primary_emb": self._primary_emb ,
            "secondary_emb": self._secondary_emb
        }


class EmbeddingGetterDirect(EmbeddingGetter):
    def __init__(self, primary_embedding: dict, secondary_embedding = None):
        super().__init__(primary_embedding_file = None, secondary_embedding_file = None)
        self._primary_emb = primary_embedding
        self._secondary_emb = secondary_embedding

class SamplerDWave(Sampler):

    def __init__(self, token, emb: EmbeddingGetter, num_reads: int):

        self.dwave_sampler = DWaveSampler(profile='defaults', solver='Advantage2_system1.4')
        # self.dwave_sampler = neal.SimulatedAnnealingSampler()  #Test with SA sampler
        self.emb = emb
        self.used_embeddings = [] 
        self.current_embedding = self.emb.primary_embedding()
        super().__init__(sampler = FixedEmbeddingComposite(self.dwave_sampler, embedding = self.emb.primary_embedding()), num_reads = num_reads)
        # super().__init__(sampler = self.dwave_sampler, num_reads = num_reads)  #Test with SA sampler

    def restart_sampler(self):
        self.current_embedding = self.emb.secondary_embedding()
        self.used_embeddings.append(self.current_embedding)
        self.sampler = FixedEmbeddingComposite(self.dwave_sampler, embedding = self.emb.secondary_embedding())
        # self.sampler = self.dwave_sampler  #Test with SA sampler
    
    def compute(self, Q):
        
        result = super().compute(Q)
        if not self.used_embeddings or self.used_embeddings[-1] != self.current_embedding:
            self.used_embeddings.append(self.current_embedding)
        
        return result

    def summary(self):
        summary =  super().summary()
        summary['provided_embedding_summary'] = self.emb.summary()
        summary['embedding_list'] = self.used_embeddings
        summary['num_reads'] = self.num_reads
        return summary

    
class DwaveAlgoLinear(AlgoLinear):
    def __init__(self, g, k, initial_lambda, token, emb:EmbeddingGetter, num_reads=10):
        method = SamplerDWave(token=token, emb=emb, num_reads=num_reads)
        super().__init__(
            g=g, k=k,
            initial_lambda=initial_lambda,
            method=method,
        )

class DWaveAlgoQuadraticPenalty(AlgoQuadraticPenalty):
    def __init__(self, g, k, initial_mu, token, emb: EmbeddingGetter, step=1, mu_max_iterations=100, num_reads=100):
        method = SamplerDWave(token=token, emb=emb, num_reads=num_reads)
        method.restart_sampler()
        super().__init__(
        g=g, k=k,
        initial_mu=initial_mu,
        step=step,
        mu_max_iterations=mu_max_iterations,
        method=method
        )


class DwaveAlgoAugementedLagrangian(AlgoAugementedLagrangian):
    def __init__(self, g, k, initial_lambda, token, emb: EmbeddingGetter, num_reads=100):
        method = SamplerDWave(token, emb, num_reads=num_reads)
        method.restart_sampler()
        super().__init__(
            g=g, k=k,
            initial_lambda=initial_lambda,
            method=method
        )

class DwaveAlgoMaxIndependentSet(AlgoMaxIndependentSet):
    def __init__(self,g, token, emb: EmbeddingGetterDirect, num_reads=10):
        method = SamplerDWave(token, emb, num_reads=num_reads)
        super().__init__(
            g=g,
            method=method
            )

# -----------------------------------To compute the instances--------------------------------------
def load_embedding(path: str):
        try:
            with open(path, 'r') as f:
                embedding_data = json.load(f)
            embedding_data = {int(k): v for k,v in embedding_data.items()}
        except:
            embedding_data = {}
        return embedding_data

def compute_benchmark_instances(get_algorithm, sizes=[50,75,100,200,300,400,500]):
    
    with open("true_mis_QPU_graphs.json", "r") as f:
        true_mis_qpu = json.load(f) 

    summary = {}
    
    for n in sizes:
        
        instance = f"QPU_graph_{n}"
        g = joblib.load(f"QPU_graphs/{instance}.pkl")
        primary_embedding = {i: [node] for i, node in enumerate(g.nodes)}
        node_labels = {v[0]: k for k,v in primary_embedding.items()}
        g = nx.relabel_nodes(g, mapping=node_labels, copy=True)

        secondary_embedding = load_embedding(f"embedding_Advantage2/cliques/embedding_clique_{n}.json")

        emb = EmbeddingGetterDirect(primary_embedding=primary_embedding, secondary_embedding=secondary_embedding)
        alpha = true_mis_qpu.get(f"{instance}")
        k = alpha + 1

        print(f'\nSolving instance = {instance} ...')
    
        G_greedy, dmax, davg = greedy(g, k)
        initial_mu = 2*min(G_greedy.number_of_edges(), k-1) + 1
        greedy_edges = G_greedy.number_of_edges()
            
        algorithm = get_algorithm(g=g, k=k, initial_lambda=dmax, initial_mu=initial_mu, emb=emb)

        try:
            result = algorithm.compute()
        except DidNotConverge as err:
            print(err)
            print(colored('Skipping.', 'red'))
            summary[instance] = {"successful": False,
                                    "edges_greedy": greedy_edges,
                                    "error":err,
                                    "algo_summary": algorithm.summary()
}
            continue
        except Exception as err:
            print(err)
            print(colored('Skipping.', 'red'))
            summary[instance] = {"successful": False,
                                    "edges_greedy": greedy_edges,
                                    "error": f"General exception was occurred. Message: {err}",
                                    "algo_summary": algorithm.summary()
}
            continue
            

        target_cardinality_reached =  result['g'].number_of_nodes() == algorithm.k
        if target_cardinality_reached:
            print_color = 'green'
        else:
            print_color = 'red'
        
        print('Result summary:')
        print(colored(f'Is target cardinality: {target_cardinality_reached}', print_color))
        print(colored(f'{result}', print_color))
        
        
        algo_edges = result['g'].number_of_edges()
        print(f'G_greedy: {greedy_edges}, G_algo: {algo_edges}')

        summary[instance] = {"successful":True,
                                "target_cardinality_reached": target_cardinality_reached,
                                "edges_greedy": greedy_edges,
                                "edges_algo": algo_edges,
                                "summary": result.summary()}
        
    return summary


def mis_compute_benchmark_instances(get_algorithm, sizes=[50,75,100,200,300,400,500]):
    summary = {}
    for n in sizes:

        instance = f"QPU_graph_{n}"
        g = joblib.load(f"QPU_graphs/{instance}.pkl")
        
        primary_embedding = {i: [node] for i, node in enumerate(g.nodes)}
        node_labels = {v[0]: k for k,v in primary_embedding.items()}
        g = nx.relabel_nodes(g, mapping=node_labels, copy=True)

        emb = EmbeddingGetterDirect(primary_embedding=primary_embedding)
        
        print(f'\nSolving instance={instance} ...')
    
        algorithm = get_algorithm(g=g, emb=emb)

        try:
            result = algorithm.compute()
        except Exception as err:
            print(err)
            print(colored('Skipping.', 'red'))
            summary[instance] = {"successful": False,
                                 "error": err,
                                 "algo_summary": algorithm.summary()}
            continue

        # summary.append((algorithm.summary(), result.summary()))
        summary[instance] = {"successful": True,
                                "summary": result.summary()}
        print_color = 'yellow'    
        
        print('Result summary:')
        print(colored(f'{result}', print_color))
        print()
        print(f'G_algo: ({result['g'].number_of_nodes()}, {result['g'].number_of_edges()})')

        # break

    return summary


# ---------------------------------------Main function--------------------------------------------
if __name__ == "__main__":

    # D-Wave token  and num_reads
    token = None
    num_reads = 10
    mu_num_reads = 100


    class DwaveAlgoLinearToken(DwaveAlgoLinear):
        def __init__(self, g, k, initial_lambda, emb, token=token, num_reads=num_reads, initial_mu = None):
            super().__init__(g=g, k=k, initial_lambda=initial_lambda, emb=emb, token=token, num_reads=num_reads)
    
    class DwaveAlgoAugementedLagrangianToken(DwaveAlgoAugementedLagrangian):
        def __init__(self, g, k, initial_lambda, emb, token=token, num_reads=mu_num_reads, initial_mu = None):
            super().__init__(g=g, k=k, initial_lambda=initial_lambda, emb=emb, token=token, num_reads=num_reads)
    
    class DwaveQuadraticPenaltyToken(DWaveAlgoQuadraticPenalty):
        def __init__(self, g, k, initial_mu, emb, token=token, num_reads=mu_num_reads, initial_lambda=None):
            super().__init__(g=g, k=k, initial_mu=initial_mu, emb=emb, token=token, num_reads= num_reads)

    class DwaveAlgoMaxIndependentSetToken(DwaveAlgoMaxIndependentSet):
        def __init__(self, g, emb, token=token, num_reads=num_reads):
            super().__init__(g=g, emb=emb, token=token, num_reads=num_reads)

    class SAAlgoLinear(AlgoLinear):
        def __init__(self, g, k, initial_lambda, method=Sampler(neal.SimulatedAnnealingSampler(), num_reads=num_reads), initial_mu = None, emb=None):
            super().__init__(g=g, k=k, initial_lambda=initial_lambda, method=method)
    
    class SAAlgoAugementedLagrangian(AlgoAugementedLagrangian):
        def __init__(self, g, k, initial_lambda, method=Sampler(neal.SimulatedAnnealingSampler(), num_reads=mu_num_reads), initial_mu = None, emb = None):
            super().__init__(g=g, k=k, initial_lambda=initial_lambda, method=method)

    class SAAlgoQuadraticPenalty(AlgoQuadraticPenalty):
        def __init__(self, g, k, initial_mu, method=Sampler(neal.SimulatedAnnealingSampler(), num_reads=mu_num_reads), initial_lambda=None, emb=None):
            super().__init__(g=g, k=k, initial_mu=initial_mu, method=method)

    class SAAlgoMaxIndependentSet(AlgoMaxIndependentSet):
        def __init__(self, g, method=Sampler(neal.SimulatedAnnealingSampler(), num_reads=num_reads), emb = None):
            super().__init__(g=g, method=method)

    # sizes = [50,75,100]  # can be [50,75,100,200,300,400,500,600,700,800,900,1000,1500,2000,2500,3000]
    # algorithms = [DwaveAlgoLinearToken, DwaveAlgoAugementedLagrangianToken, DwaveQuadraticPenaltyToken]  # Can be [DwaveAlgoLinearToken, DwaveAlgoAugementedLagrangianToken, DwaveQuadraticPenaltyToken]
    # algorithms = [SAAlgoLinear,SAAlgoAugementedLagrangian,SAAlgoQuadraticPenalty]  #Can be [SAAlgoLinear,SAAlgoAugementedLagrangian,SAAlgoQuadraticPenalty]
    logger.setLevel(logging.INFO)


    for algorithm in [SAAlgoAugementedLagrangian, SAAlgoQuadraticPenalty]:
        summary = compute_benchmark_instances(algorithm, sizes=[50,75,100,200,300,400,500])

        results_folder = f"QPU_graphs_results/results_SA/"
        os.makedirs(results_folder,exist_ok=True)

        with open(os.path.join(results_folder,algorithm.__name__), 'wb') as f:
            joblib.dump(summary,f)

    # for algorithm in [DwaveAlgoLinear]:
    #     summary = compute_benchmark_instances(algorithm, sizes=[50,75,100,200,300,400,500])

    #     results_folder = f"QPU_graphs_results/results_Advantage2/"
    #     os.makedirs(results_folder,exist_ok=True)

    #     with open(os.path.join(results_folder,algorithm.__name__), 'wb') as f:
    #         joblib.dump(summary,f)

    # for algorithm in [SAAlgoMaxIndependentSet]:
    #     summary = mis_compute_benchmark_instances(algorithm, sizes=[700,800,900,1000])

    #     results_folder = f"MIS_results_QPU_graphs/"
    #     os.makedirs(results_folder,exist_ok=True)

    #     with open(os.path.join(results_folder,algorithm.__name__), 'wb') as f:
    #         joblib.dump(summary,f)