# Type-Aware-Heterogeneous-Graph-Neural-Networks

## Neighborhood generation

- given meta-paths: P = { A -> P -> A , A -> P -> T -> P -> A , A -> P -> C -> P -> A }
- given a target node i of type t_i

- A: {} # set of node i neighbors of type t_A
- P: {} # set of node i neighbors of type t_P
- T: {} # set of node i neighbors of type t_T
- C: {} # set of node i neighbors of type t_C

- for each meta-path p in P:
  - collect all meta-path based neighbors of different types for node i: N_i = { N_i_p1 U N_i_p2 U ... U N_i_pn }

- Apply a type-based linear transformation for each node in the het graph: h'_i = M_t_i . h_i
- For each type-specific neighborhood set calculate a type-specific represenattion by attentding to each neighbor of the type-sepcific sets.
- Now we have 4-representations: { h_i_A, h_i_P, h_i_T, h_i_C }
- We will next calculate a type-aware representation of the given node i, by attending to each of the type-specific represenattaion of node i
- we will do this for each target node of our heterogensous garph
- calculate the loss and do the training procedure