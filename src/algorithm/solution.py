import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from benchmark.functions import TARGET_FUNCTIONS
from utils import BOUNDS, MCCORMICK


def limits(target_fnc):
    bounds = BOUNDS[target_fnc]
    if target_fnc == MCCORMICK:
        return np.asarray(bounds).T
    return bounds


class Solution:
    """
        Solution representation for the functions

        AKA Individual, Chromosome
    """


    def __init__(self, genes: list[float|int]) -> None:
        self.__chromosome = np.array(genes, dtype=float)
        self.__fitness_value = float("inf")
        self.__target = None
        

    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
    # --- Evaluation ---

    def calc_fitness(self, fnc_repr: int, *, fast: bool=True) -> None:
        """
            Evaluate Solution based on the target function.

        Args:
            fnc_repr (int): Target function representation.
            fast (bool, optional): Whether to perform the faster version or the safe version of the selected function. Defaults to True.
        """
        value = TARGET_FUNCTIONS[fnc_repr](self.__chromosome, fast=fast)
        self.__fitness_value = value
        self.__target = fnc_repr

    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
    # --- Fitness getter ---

    def get_fitness(self) -> float:
        """
            Return the fitness value of the Solution.

        """

        return self.__fitness_value


    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
    # --- Genes getter ---

    def get_genes(self) -> list[float]:
        """
            Return the array of genes of the solution.

        Returns:
            Chromosome array.
        """
        return self.__chromosome.copy()
    
    
    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
    # --- Mutation function ---

    def mutate(self, mutation_strength: float = 0.5, *, target_fnc=None) -> None:
        """Apply Gaussian noise and refresh fitness when the benchmark is known."""
        target = self.__target if target_fnc is None else target_fnc
        genes = self.__chromosome + np.random.normal(0, mutation_strength, len(self))
        if target is None:
            self.__chromosome = genes
            return
        self.__chromosome = np.clip(genes, *limits(target))
        self.calc_fitness(target)

    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
    # --- Class info + Dunder methods ---

    @staticmethod
    def info() -> str:
        return "Class representation of the solution for the benchmark optimization problems"
    

    def __repr__(self) -> str:
        return f'Solution(Chromosome="{self.__chromosome}", fitness_value="{self.__fitness_value:.10f}")'
    

    def __str__(self) -> str:
        return f'Chromosome = {self.__chromosome}, Fitness = {self.__fitness_value:.15f}'
    

    def __lt__(self, other):
        return self.__fitness_value < other.get_fitness()
    

    def __len__(self) -> int:
        """
            Return the number of dimensions of a Solution.
        """
        return len(self.__chromosome)
