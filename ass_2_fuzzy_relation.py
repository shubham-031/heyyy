# =============================================================================
# ASSIGNMENT 2: RELATIONAL FUZZY OPERATIONS
# Real-life Example: Student–Course Matching System
# =============================================================================

import numpy as np
import pandas as pd
from typing import List

# -----------------------------------------------------------------------------
# CLASS: FuzzyRelation                   
# -----------------------------------------------------------------------------
class FuzzyRelation:
    """Class to represent fuzzy relations"""
    
    def __init__(self, name: str, matrix: np.ndarray, row_labels: List[str], col_labels: List[str]):
        self.name = name
        self.matrix = np.clip(matrix, 0, 1)
        self.row_labels = row_labels
        self.col_labels = col_labels
    
    def __str__(self):
        """Nicely formatted relation as a table"""
        df = pd.DataFrame(self.matrix, index=self.row_labels, columns=self.col_labels)
        return f"{self.name}:\n{df.round(2)}"
    
    def composition(self, other):
        """Max-min composition of two fuzzy relations"""
        if len(self.col_labels) != len(other.row_labels):
            raise ValueError("Incompatible dimensions for composition")
        
        result_matrix = np.zeros((len(self.row_labels), len(other.col_labels)))
        
        for i in range(len(self.row_labels)):
            for j in range(len(other.col_labels)):
                values = []
                for k in range(len(self.col_labels)):
                    values.append(min(self.matrix[i][k], other.matrix[k][j]))
                result_matrix[i][j] = max(values)
        
        return FuzzyRelation(
            f"{self.name} o {other.name}",
            result_matrix,
            self.row_labels,
            other.col_labels
        )
    
    def transpose(self):
        """Transpose of fuzzy relation"""
        return FuzzyRelation(
            f"{self.name} Transpose",
            self.matrix.T,
            self.col_labels,
            self.row_labels
        )
    
    def union(self, other):
        """Union of two fuzzy relations (max of each element)"""
        if self.matrix.shape != other.matrix.shape:
            raise ValueError("Relations must have same dimensions")
        
        result_matrix = np.maximum(self.matrix, other.matrix)
        return FuzzyRelation(
            f"{self.name} Union {other.name}",
            result_matrix,
            self.row_labels,
            self.col_labels
        )
    
    def intersection(self, other):
        """Intersection of two fuzzy relations (min of each element)"""
        if self.matrix.shape != other.matrix.shape:
            raise ValueError("Relations must have same dimensions")
        
        result_matrix = np.minimum(self.matrix, other.matrix)
        return FuzzyRelation(
            f"{self.name} Intersection {other.name}",
            result_matrix,
            self.row_labels,
            self.col_labels
        )

# -----------------------------------------------------------------------------
# FUNCTION: assignment_2_demo
# -----------------------------------------------------------------------------
def assignment_2_demo():
    """Main demo for Student–Course fuzzy matching"""
    
    # Step 1: Define sets
    students = ["Alice", "Bob", "Charlie", "Diana", "Eve"]
    skills = ["Math", "Programming", "Communication", "Creativity", "Analytics"]
    courses = ["Data Science", "Web Development", "Digital Marketing", "Game Design", "Business Analytics"]
    
    # Step 2: Fuzzy relation between Students and Skills (Class A)
    student_skill_matrix_A = np.array([
        [0.9, 0.8, 0.7, 0.6, 0.8],
        [0.7, 0.9, 0.5, 0.4, 0.7],
        [0.6, 0.6, 0.9, 0.8, 0.6],
        [0.8, 0.5, 0.8, 0.9, 0.7],
        [0.9, 0.7, 0.6, 0.5, 0.9]
    ])
    
    # Another class (Class B) with slightly different skills
    student_skill_matrix_B = np.array([
        [0.8, 0.7, 0.6, 0.5, 0.7],
        [0.6, 0.8, 0.4, 0.3, 0.6],
        [0.5, 0.5, 0.8, 0.7, 0.5],
        [0.7, 0.4, 0.7, 0.8, 0.6],
        [0.8, 0.6, 0.5, 0.4, 0.8]
    ])
    
    # Step 3: Fuzzy relation between Skills and Courses
    skill_course_matrix = np.array([
        [0.9, 0.5, 0.3, 0.4, 0.8],
        [0.8, 0.9, 0.4, 0.8, 0.7],
        [0.6, 0.6, 0.9, 0.7, 0.8],
        [0.4, 0.7, 0.8, 0.9, 0.5],
        [0.9, 0.4, 0.7, 0.3, 0.9]
    ])
    
    # Step 4: Create FuzzyRelation objects
    rel_A = FuzzyRelation("Student-Skill (Class A)", student_skill_matrix_A, students, skills)
    rel_B = FuzzyRelation("Student-Skill (Class B)", student_skill_matrix_B, students, skills)
    skill_course_rel = FuzzyRelation("Skill-Course", skill_course_matrix, skills, courses)
    
    print("1. ORIGINAL FUZZY RELATIONS:\n")
    print(rel_A)
    print()
    print(rel_B)
    print()
    print(skill_course_rel)
    
    print("\n2. RELATIONAL OPERATIONS:\n")
    
    # Composition (Student–Course)
    student_course_rel = rel_A.composition(skill_course_rel)
    print("a) Composition (Student–Course Suitability):")
    print(student_course_rel)
    
    # Transpose
    transposed_rel = rel_A.transpose()
    print("\nb) Transpose of Student–Skill Relation:")
    print(transposed_rel)   
    
    # Union and Intersection of two student-skill relations
    union_rel = rel_A.union(rel_B)
    intersection_rel = rel_A.intersection(rel_B)
    
    print("\nc) Union of Student-Skill Relations (Class A ∪ Class B):")
    print(union_rel)
    
    print("\nd) Intersection of Student-Skill Relations (Class A ∩ Class B):")
    print(intersection_rel)


# -----------------------------------------------------------------------------
# MAIN DRIVER CODE
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    assignment_2_demo()
