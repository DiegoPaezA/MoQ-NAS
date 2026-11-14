"""Random Search baseline for categorical search spaces.

Samples genotypes uniformly at random, in batches, and evaluates them with
the same ``eval_func`` contract as the other engines. It keeps no population
and no archive: the non-dominated set is obtained from the evaluation trace,
exactly as for every other algorithm.
"""
import numpy as np


class RandomSearch:
    def __init__(self, eval_func, num_genes: int, alphabet, batch_size: int, num_batches: int):
        self.eval_func = eval_func
        self.num_genes = int(num_genes)
        self.alphabet = list(alphabet)
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.total_eval = 0
        self.current_gen = 0

    def evolve(self):
        for gen in range(self.num_batches):
            self.current_gen = gen
            pop = np.random.randint(0, len(self.alphabet), size=(self.batch_size, self.num_genes))
            decoded_nets = [[self.alphabet[g] for g in row] for row in pop]
            decoded_params = [{"candidate_id": i} for i in range(self.batch_size)]
            results = self.eval_func(decoded_params, decoded_nets, generation=gen)
            if len(results) != self.batch_size:
                raise RuntimeError("evaluator returned an incomplete batch")
            self.total_eval += self.batch_size
        return None
